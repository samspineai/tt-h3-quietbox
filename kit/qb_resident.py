"""QuietBox 12-20 test 1: keep every stage on the chips between clips, so no clip pays the
weight reloads (text encoder about 2.5 s + transformer about 3.3 s per clip). Nothing in tt-metal is edited.

Why it did not fit before: per chip the 8-bit DiT is about 12.7 GB, denoise working memory about 5 GB, the video
decoder about 6 GB and the bf16 text encoder 16.7 GB, against 34.2 GB of DRAM. With the text encoder's matmul
weights also in TT's 8-bit block float (about 8.4 GB) everything fits on paper.

  QB_CORESIDENT=1   TT's own coresident=True (nothing is evicted), no warm-up request at construction.
  QB_TE8=1          the text encoder's Linear weights -> bfloat8_b right after they load.
  QB_VAE_RESIDENCY  optional TT vae_residency_mode ("keep" / "deallocate").

The casts are hooked on the pipeline CLASS, so they run inside construction right after each load: the bf16 DiT
(16.6 GB) and the bf16 text encoder (16.7 GB) never sit on a chip together.
"""
import os

import ttnn

ON = os.environ.get("QB_CORESIDENT") == "1"
TE8 = os.environ.get("QB_TE8") == "1"
STATS = {}
_LOG = [print]


def pipeline_kwargs() -> dict:
    if not ON:
        return {}
    kw = {"coresident": True, "warmup": False}
    if os.environ.get("QB_VAE_RESIDENCY"):
        kw["vae_residency_mode"] = os.environ["QB_VAE_RESIDENCY"]
    return kw


def _cast(params) -> int:
    n = 0
    for p in params:
        d = getattr(p, "_data", None)
        if d is not None and d.dtype == ttnn.bfloat16:
            p._data = ttnn.typecast(d, ttnn.bfloat8_b)
            ttnn.deallocate(d)
            p.dtype = ttnn.bfloat8_b
            n += 1
    return n


def _report(label: str) -> None:
    from models.tt_dit.utils import dram_probe
    dram_probe.report(label)


def install_class(base, log) -> None:
    """`base` = MiniMaxH3Pipeline. Call before the pipeline is created."""
    if not (ON or TE8):
        return
    import qb_quant
    _LOG[0] = log
    orig_tr, orig_te = base._prepare_transformer, base._prepare_text_encoder

    def prepare_transformer(self):
        out = orig_tr(self)
        if ON and qb_quant.MODE:  # same weights qb_quant casts, but straight after the load
            layers = os.environ.get("QB_Q8_LAYERS", "to_qkv,ff1,ff2").split(",")
            where = {"to_qkv": lambda b: b.attn.to_qkv, "ff1": lambda b: b.ff.ff1, "ff2": lambda b: b.ff.ff2}
            n = _cast(where[k](b).weight for b in self._transformer.transformer_blocks for k in layers)
            if n:
                STATS["dit_cast"] = n
                log(f"resident: {n} DiT weight tensors -> bfloat8_b right after the load")
                _report("qb after DiT load + 8-bit cast")
        return out

    def prepare_text_encoder(self):
        out = orig_te(self)
        if TE8:
            lin = [m for m in self._text_encoder._all_modules() if "Linear" in type(m).__name__ and getattr(m, "weight", None) is not None]
            n = _cast(m.weight for m in lin)
            if n:
                STATS["te_cast"] = n
                log(f"resident: {n} of {len(lin)} text encoder Linear weights -> bfloat8_b")
                _report("qb after text encoder load + 8-bit cast")
        return out

    base._prepare_transformer = prepare_transformer
    base._prepare_text_encoder = prepare_text_encoder
    log(f"resident hooks installed: coresident {ON}, text encoder 8-bit {TE8}")


def install_pipe(pipe, log) -> None:
    """Memory probe after the big stages (only prints with MINIMAX_H3_DRAM_PROBE=1)."""
    if not (ON or TE8):
        return
    for name in ("_denoise", "_decode_video"):
        inner = getattr(pipe, name)

        def wrapped(*a, _inner=inner, _name=name, **kw):
            out = _inner(*a, **kw)
            _report(f"qb after {_name}")
            return out

        setattr(pipe, name, wrapped)
    STATS.update(coresident=ON, te8=TE8)

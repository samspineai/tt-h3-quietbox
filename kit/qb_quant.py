"""QuietBox 8-bit H3 test (12-17). Imported by qb_h3_bench.py.

Nothing in tt-metal is edited: after each transformer load we typecast the big matmul weights on the chips, the
same way tt-metal's own weight quantizer does (_quantize_weight in its pipeline quant configs).

  QB_QUANT=w8         the big matmuls of every block keep their weights in bfloat8_b (TT's 8-bit block float);
                      math unchanged (HiFi2). Biases stay bf16. Which matmuls: QB_Q8_LAYERS (default to_qkv,ff1,ff2).
                      to_out stays bf16: its fused all-gather matmul + gated residual needs the residual and the
                      weight in the same tile format (TT_FATAL ternary_a_tile_size == in1_tile_size; tt-metal keeps it
                      bf16 for the same reason). It still gets the LoFi compute config below.
  QB_QUANT=w8lofi     same, plus those matmuls run at LoFi (one math pass in place of two): the real speed lever.
  QB_QUANT=w8lofi_a8  same, plus H3's own ff1_output_dtype=bfloat8_b (the wide ff1 -> ff2 activation in 8-bit).
"""
import os

import ttnn

MODE = os.environ.get("QB_QUANT", "")
STATS = {}


def pipeline_kwargs() -> dict:
    return {"ff1_output_dtype": ttnn.bfloat8_b} if MODE.endswith("_a8") else {}


def install(pipe, log) -> None:
    if not MODE:
        return
    assert MODE in ("w8", "w8lofi", "w8lofi_a8"), MODE
    model = pipe._transformer
    layers = os.environ.get("QB_Q8_LAYERS", "to_qkv,ff1,ff2").split(",")
    where = {"to_qkv": lambda b: b.attn.to_qkv, "to_out": lambda b: b.attn.to_out, "ff1": lambda b: b.ff.ff1, "ff2": lambda b: b.ff.ff2}
    linears, all_linears = [], []
    for b in model.transformer_blocks:
        linears += [where[n](b) for n in layers]
        all_linears += [where[n](b) for n in where]
    weights = [lin.weight for lin in linears]
    if "lofi" in MODE:
        lofi = ttnn.init_device_compute_kernel_config(
            pipe.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
            fp32_dest_acc_en=True, packer_l1_acc=True)
        for b in model.transformer_blocks:
            b.attn.mm_compute_kernel_config = lofi  # handed to to_qkv / to_out on the unfused path
            b.mm_compute_kernel_config = lofi
            for name in list(vars(b.ff)):
                if "compute_kernel_config" in name:
                    setattr(b.ff, name, lofi)
        for lin in all_linears:
            lin.compute_config = lofi
    original = pipe._prepare_transformer

    def prepare(*a, **kw):
        for p in weights:  # a reload from the weight cache checks against the cached (bf16) dtype
            p.dtype = ttnn.bfloat16
        out = original(*a, **kw)
        n = 0
        for p in weights:
            if p._data is not None and p._data.dtype != ttnn.bfloat8_b:
                old = p._data
                p._data = ttnn.typecast(old, ttnn.bfloat8_b)
                ttnn.deallocate(old)
                n += 1
            p.dtype = ttnn.bfloat8_b
        if n:
            STATS["typecast_weights"] = n
            log(f"8-bit: {n} weight tensors -> bfloat8_b ({MODE})")
        return out

    pipe._prepare_transformer = prepare
    STATS.update(mode=MODE, linears=len(linears), layers=layers)
    log(f"8-bit installed: {MODE}, {len(linears)} linears in {len(model.transformer_blocks)} blocks")

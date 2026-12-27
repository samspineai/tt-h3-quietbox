"""Per-op time breakdown for one H3 request on TT (12-18).
Imported by qb_h3_bench.py; nothing in tt-metal is edited.

  QB_PROF_REP=n   profile repeat n of every case (n=1 is the first warm run). Off by default.

Every ttnn operation reachable as a module attribute (ttnn.*, ttnn.experimental.*, ttnn.transformer.*, ...) is wrapped:
when profiling is on, the device is synchronized before and after the call and the wall time is added to that op's
total, keyed by the pipeline phase (denoise / video decode / audio decode / prompt). Only the outermost op is timed, so a
Python-level op that calls other ops is not counted twice. Syncing after every op removes the overlap the pipeline
normally gets, so the profiled request is slower than a normal one; the useful number is each op family's SHARE.
install() must run before qb_local.install_sdpa(), so the neighbour-only attention's inner calls hit the wrapped ops.
"""
import collections
import os
import time
import types

REP = os.environ.get("QB_PROF_REP")
STATS = {}
_on = {"on": False, "phase": "other", "depth": 0}
_tot = collections.defaultdict(lambda: [0.0, 0])
_mesh = {"dev": None}


def _is_op(obj) -> bool:
    return callable(obj) and "Operation" in type(obj).__name__


def _wrap(name, op):
    import ttnn

    def timed(*a, **kw):
        if not _on["on"] or _on["depth"]:
            return op(*a, **kw)
        _on["depth"] += 1
        try:
            ttnn.synchronize_device(_mesh["dev"])
            t = time.perf_counter()
            out = op(*a, **kw)
            ttnn.synchronize_device(_mesh["dev"])
            cell = _tot[(_on["phase"], _on.get("sub", "") + name)]
            cell[0] += time.perf_counter() - t
            cell[1] += 1
            return out
        finally:
            _on["depth"] -= 1

    timed.__name__ = getattr(op, "__name__", name)
    return timed


def install() -> None:
    if REP is None:
        return
    import ttnn

    seen, count = set(), 0

    def walk(mod, prefix, depth):
        nonlocal count
        if id(mod) in seen or depth > 3:
            return
        seen.add(id(mod))
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            try:
                obj = getattr(mod, attr)
            except Exception:
                continue
            if isinstance(obj, types.ModuleType) and obj.__name__.startswith("ttnn"):
                walk(obj, f"{prefix}{attr}.", depth + 1)
            elif _is_op(obj):
                setattr(mod, attr, _wrap(f"{prefix}{attr}", obj))
                count += 1

    walk(ttnn, "", 0)
    STATS["wrapped_ops"] = count


def install_pipe(pipe, log) -> None:
    if REP is None:
        return
    _mesh["dev"] = pipe.mesh_device
    for name, phase in (("_denoise", "denoise"), ("_decode_video", "video_decode"), ("_decode_audio", "audio_decode"),
                        ("encode_prompt", "prompt")):
        inner = getattr(pipe, name)

        def phased(*a, _inner=inner, _phase=phase, **kw):
            prev, _on["phase"] = _on["phase"], _phase
            try:
                return _inner(*a, **kw)
            finally:
                _on["phase"] = prev

        setattr(pipe, name, phased)
    import ttnn

    attn = ttnn.transformer.scaled_dot_product_attention  # qb_local's windowed attention, installed before this

    def attention(*a, **kw):  # ops inside the windowed attention are keyed "attn/<op>"
        prev, _on["sub"] = _on.get("sub", ""), "attn/"
        try:
            return attn(*a, **kw)
        finally:
            _on["sub"] = prev

    ttnn.transformer.scaled_dot_product_attention = attention
    log(f"op profiler ready: {STATS.get('wrapped_ops')} ttnn ops wrapped, profiling repeat {REP}")


def start(rep: int) -> bool:
    on = REP is not None and rep == int(REP)
    _on["on"] = on
    _tot.clear()
    return on


def stop() -> dict:
    _on["on"] = False
    out = collections.defaultdict(dict)
    for (phase, name), (secs, calls) in _tot.items():
        out[phase][name] = [round(secs, 4), calls]
    return dict(out)

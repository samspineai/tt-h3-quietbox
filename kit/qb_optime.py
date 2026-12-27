"""QuietBox 12-19: where does a chip's time go?

QB_OPTIME=1  wraps every registered TT op (ttnn FastOperation in ttnn, ttnn.experimental, ttnn.transformer) with a
             device sync before and after, only while a denoise runs, and sums the time per op name (outermost op only).
             Matmuls also get their FLOPs from the input shapes, so each matmul shape reports its own TFLOPS.
             Syncing every op removes host/device overlap, so the total is a bit above the real denoise time; the
             split between op types is what this is for. Read-only: changes no TT code, results land in STATS + log.
"""

import math
import os
import sys
import time
from collections import defaultdict

ON = os.environ.get("QB_OPTIME", "") == "1"
BY_CALLER = os.environ.get("QB_OPTIME_CALLER", "1") == "1"  # key ops by the tt_dit / qb_ line that called them
STATS: dict = {}
_T = {"on": False, "depth": 0, "dev": None}
_ACC = defaultdict(lambda: [0, 0.0, 0.0])  # key -> [calls, seconds, flops]
MM = {"linear", "matmul", "minimal_matmul", "minimal_matmul_split", "all_gather_matmul_async", "matmul_reduce_scatter_async", "dit_minimal_matmul_addcmul_fused"}


def _shape(t):
    try:
        return tuple(int(x) for x in t.shape)
    except Exception:
        return None


def _mm_flops(args, kw=None):
    ts = [x for x in list(args) + list((kw or {}).values()) if _shape(x)]
    if len(ts) < 2:
        return 0.0, ""
    a, b = _shape(ts[0]), _shape(ts[1])
    if not a or not b or len(b) < 2:
        return 0.0, ""
    m = math.prod(a[:-1])
    k = a[-1]
    n = b[-1] if b[-2] == k else b[-2]
    return 2.0 * m * k * n, f"{m}x{k}x{n}"


def _caller():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename
        if ("tt_dit" in fn or "/qb_" in fn) and "qb_optime" not in fn:
            return f"{os.path.basename(fn)}:{f.f_code.co_name}:{f.f_lineno}"
        f = f.f_back
    return "?"


def _wrap(name, op):
    import ttnn

    def timed(*args, **kw):
        if not _T["on"] or _T["depth"]:
            return op(*args, **kw)
        _T["depth"] += 1
        try:
            ttnn.synchronize_device(_T["dev"])
            t0 = time.perf_counter()
            out = op(*args, **kw)
            ttnn.synchronize_device(_T["dev"])
            dt = time.perf_counter() - t0
        finally:
            _T["depth"] -= 1
        key = name
        if BY_CALLER:
            key = f"{name} @ {_caller()}"
        fl = 0.0
        if name.split(".")[-1] in MM:
            fl, shp = _mm_flops(args, kw)
            key = f"{name} {shp}"
        acc = _ACC[key]
        acc[0] += 1
        acc[1] += dt
        acc[2] += fl
        return out

    timed.__wrapped__ = op
    return timed


def install(log) -> None:
    if not ON:
        return
    import ttnn

    n = 0
    for prefix, mod in (("", ttnn), ("experimental.", ttnn.experimental), ("transformer.", ttnn.transformer)):
        for k in dir(mod):
            v = getattr(mod, k, None)
            if type(v).__name__ == "FastOperation" or (prefix == "transformer." and "scaled_dot_product_attention" in k and callable(v)):
                setattr(mod, k, _wrap(prefix + k, v))
                n += 1
    log(f"optime: {n} TT ops wrapped (timed only inside denoise)")


def _report(stage, total, log, top=30):
    rows = sorted(_ACC.items(), key=lambda kv: -kv[1][1])
    timed = sum(v[1] for v in _ACC.values())
    mm = sum(v[1] for k, v in _ACC.items() if v[2])
    mmf = sum(v[2] for v in _ACC.values())
    by_op = defaultdict(float)
    for k, v in _ACC.items():
        by_op[k.split(" ")[0]] += v[1]
    STATS[stage] = dict(total_s=round(total, 3), op_s=round(timed, 3), gap_s=round(total - timed, 3), matmul_s=round(mm, 3),
                        matmul_tflops_per_chip=round(mmf / max(mm, 1e-9) / 1e12, 1),
                        by_op={k: round(v, 4) for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])},
                        top=[[k, v[0], round(v[1], 4), round(v[2] / max(v[1], 1e-9) / 1e12, 1) if v[2] else None] for k, v in rows[:80]])
    log(f"optime {stage}: total {total:.2f} s, inside ops {timed:.2f} s, host gap {total - timed:.2f} s, matmuls {mm:.2f} s at "
        f"{STATS[stage]['matmul_tflops_per_chip']} TFLOPS per chip")
    for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])[:16]:
        log(f"optime {stage} op:   {v:7.3f} s {100 * v / max(total, 1e-9):5.1f}%  {k}")
    for k, v in rows[:top]:
        tf = f", {v[2] / v[1] / 1e12:.0f} TFLOPS per chip" if v[2] else ""
        log(f"optime {stage} at: {v[1]:7.3f} s {100 * v[1] / max(total, 1e-9):5.1f}%  {v[0]:5d} calls  {k}{tf}")


def _timed_stage(stage, inner, log):
    def run(*a, **kw):
        _ACC.clear()
        _T["on"] = True
        t0 = time.perf_counter()
        try:
            return inner(*a, **kw)
        finally:
            _T["on"] = False
            _report(stage, time.perf_counter() - t0, log)

    return run


def install_pipe(pipe, log) -> None:
    if not ON:
        return
    _T["dev"] = pipe.mesh_device
    pipe._denoise = _timed_stage("denoise", pipe._denoise, log)
    if os.environ.get("QB_OPTIME_DECODE", "1") == "1":
        pipe._decode_video = _timed_stage("decode", pipe._decode_video, log)

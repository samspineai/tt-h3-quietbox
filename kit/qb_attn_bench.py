"""Attention kill test (12-18) (see docs/NOTEBOOK.md).

One Blackhole chip, the exact per-chip attention shape of a 30.7 s 640x384 H3 Turbo request under our 4x1 TP=4 layout:
14 heads x 54,784 packed rows x 128, bf16, H3's own program config (q 256 / k 512, full grid, HiFi2, fp32 acc off),
and our neighbour-only window (chunk 31 / context +-31 latent frames, from qb_local._plan).

Variants, each timed per call (one layer's attention), x400 = one clip (50 layers x 8 forwards):
  patch       today's path: per piece, slice + concat K/V, stock SDPA, concat outputs (qb_local)
  precut      the same 8 SDPA calls on K/V cut beforehand (the floor if copying were free)
  mask        ONE stock SDPA call with a bfp4 mask of our exact pattern + attn_mask_block_map, so blocks outside the
              window are neither read nor computed (no copies, one program)
  slide       stock sliding_window_size, non-causal, video rows only, +-31 frames (speed reference: it cannot keep
              the prompt + soundtrack rows global, so it is not a drop-in)
  dense       one full SDPA call (reference)
plus chunk-size sweeps and bfp8 K/V / LoFi on the best exact variant. Output agreement vs patch is reported as PCC.
Kill rule (report): build the windowed program only if the best exact variant is >= 1.5x faster than patch.
"""
import json
import os
import sys
import time

import torch

os.environ.setdefault("QB_LOCAL_CHUNK", "31")
os.environ.setdefault("QB_LOCAL_CTX", "31")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qb_local  # noqa: E402  (plan only; nothing installed)
import ttnn  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else __import__("os").path.join(__import__("os").environ.get("QB_H3_HOME", "."), "runs", "attn_bench.json")
H, E = 14, 128
VIDEO_START, RPF, FRAMES = 2702, 240, 217
SEQ = VIDEO_START + RPF * FRAMES
N = -(-SEQ // 32) * 32
PLAN = qb_local._plan(N, VIDEO_START, RPF, FRAMES)
PAIRS = sum((q1 - q0) * sum(b - a for a, b in spans) for q0, q1, spans in PLAN)
CALLS_PER_CLIP = 50 * 8
res = {"N": N, "heads": H, "head_dim": E, "pieces": len(PLAN), "work_vs_dense": PAIRS / N / N, "variants": {}, "errors": {}}


def log(msg):
    print(f"[attn {time.strftime('%H:%M:%S')}] {msg}", flush=True)


dev = ttnn.open_device(device_id=0)
grid = dev.compute_with_storage_grid_size()
log(f"device grid {grid.x}x{grid.y}, N={N}, pieces={len(PLAN)}, window work {PAIRS / N / N:.1%} of dense")


def cfg(q=256, k=512):
    return ttnn.SDPAProgramConfig(compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y), q_chunk_size=q,
                                  k_chunk_size=k, exp_approx_mode=False, min_blocked_pack_tiles=2)


def kcfg(fid=ttnn.MathFidelity.HiFi2):
    return ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=False)


def dev_t(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


torch.manual_seed(0)
qh, kh, vh = (torch.randn(1, H, N, E, dtype=torch.bfloat16) for _ in range(3))
Q, K, V = dev_t(qh), dev_t(kh), dev_t(vh)
REF = {}


def free(x):
    for t in x if isinstance(x, (list, tuple)) else [x]:
        ttnn.deallocate(t)


def pcc(out, ref_key="patch"):
    a = ttnn.to_torch(out).float()[:, :2].flatten()
    if ref_key not in REF:
        REF[ref_key] = a
        return 1.0
    b = REF[ref_key]
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def bench(name, fn, pairs, reps=4, warm=1, check=True, note=""):
    try:
        out = fn()
        p = pcc(out) if check else None
        free(out)
        for _ in range(warm - 1):
            free(fn())
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for _ in range(reps):
            free(fn())
        ttnn.synchronize_device(dev)
        sec = (time.perf_counter() - t) / reps
        tflops = 4 * pairs * E * H / sec / 1e12
        res["variants"][name] = {"ms_per_call": round(sec * 1e3, 2), "s_per_clip": round(sec * CALLS_PER_CLIP, 1),
                                 "tflops_chip": round(tflops, 1), "pcc_vs_patch": None if p is None else round(p, 5), "note": note}
        log(f"{name:28s} {sec * 1e3:8.2f} ms/call  {sec * CALLS_PER_CLIP:6.1f} s/clip  {tflops:6.1f} TFLOPS  pcc {p}")
    except Exception as e:  # noqa: BLE001
        res["errors"][name] = f"{type(e).__name__}: {str(e)[:400]}"
        log(f"{name}: FAILED {type(e).__name__}: {str(e)[:300]}")
    json.dump(res, open(OUT, "w"), indent=1)


def cut(t, a, b):
    return ttnn.slice(t, [0, 0, a, 0], [1, H, b, E])


def patch_fn(c=None, kc=None):
    c, kc = c or cfg(), kc or kcfg()

    def run():
        outs = []
        for q0, q1, spans in PLAN:
            qc = cut(Q, q0, q1)
            if len(spans) == 1 and spans[0] == (0, N):
                kk, vv, own = K, V, False
            else:
                ks, vs = [cut(K, a, b) for a, b in spans], [cut(V, a, b) for a, b in spans]
                kk = ttnn.concat(ks, dim=2) if len(ks) > 1 else ks[0]
                vv = ttnn.concat(vs, dim=2) if len(vs) > 1 else vs[0]
                if len(ks) > 1:
                    free(ks + vs)
                own = True
            outs.append(ttnn.transformer.scaled_dot_product_attention(qc, kk, vv, is_causal=False, program_config=c, compute_kernel_config=kc))
            free(qc)
            if own:
                free([kk, vv])
        out = ttnn.concat(outs, dim=2)
        free(outs)
        return out
    return run


bench("patch (today)", patch_fn(), PAIRS, note="slice + concat K/V per piece, 8 SDPA calls, concat outputs")

# precut: K/V (and Q) cut once, outside the timing
PRE = []
for q0, q1, spans in PLAN:
    ks, vs = [cut(K, a, b) for a, b in spans], [cut(V, a, b) for a, b in spans]
    PRE.append((cut(Q, q0, q1), ttnn.concat(ks, dim=2) if len(ks) > 1 else ks[0], ttnn.concat(vs, dim=2) if len(vs) > 1 else vs[0]))


def precut_fn(c=None, kc=None, kv_dtype=None):
    c, kc = c or cfg(), kc or kcfg()
    pre = PRE if kv_dtype is None else [(q, ttnn.typecast(k, kv_dtype), ttnn.typecast(v, kv_dtype)) for q, k, v in PRE]

    def run():
        outs = [ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, program_config=c, compute_kernel_config=kc) for q, k, v in pre]
        out = ttnn.concat(outs, dim=2)
        free(outs)
        return out
    return run


bench("precut q256 k512", precut_fn(), PAIRS, note="same 8 calls, copies done beforehand (incl. output concat)")
for q, k in ((128, 512), (256, 256), (320, 384), (512, 256), (128, 1024)):
    bench(f"precut q{q} k{k}", precut_fn(cfg(q, k)), PAIRS)

# mask: one call, exact pattern, bfp4 mask + block map
t0 = time.perf_counter()
mh = torch.full((N, N), -1e9, dtype=torch.bfloat16)  # finite: -inf can break bfp4 shared exponents
for q0, q1, spans in PLAN:
    for a, b in spans:
        mh[q0:q1, a:b] = 0
try:
    MASK = dev_t(mh.view(1, 1, N, N), dtype=ttnn.bfloat4_b)
    del mh
    res["mask_build_s"] = round(time.perf_counter() - t0, 1)
    log(f"mask built on device in {res['mask_build_s']} s")
except Exception as e:  # noqa: BLE001
    MASK = None
    res["errors"]["mask build"] = f"{type(e).__name__}: {str(e)[:400]}"
    log(f"mask build FAILED {e}")


def block_map(q, k):
    """(q chunk, k chunk) blocks holding any visible entry, straight from the plan's rectangles."""
    nq, nk = -(-N // q), -(-N // k)
    vis = torch.zeros(nq, nk, dtype=torch.bool)
    for q0, q1, spans in PLAN:
        for a, b in spans:
            vis[q0 // q:-(-q1 // q), a // k:-(-b // k)] = True
    return vis, ttnn.from_torch(vis.to(torch.int32).view(1, 1, nq, nk), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)


def mask_fn(q=256, k=512, kc=None, kv=None):
    kc = kc or kcfg()
    vis, bm = block_map(q, k)
    res.setdefault("block_kept", {})[f"q{q}k{k}"] = round(float(vis.float().mean()), 3)
    kk, vv = kv or (K, V)

    def run():
        return ttnn.transformer.scaled_dot_product_attention(Q, kk, vv, is_causal=False, attn_mask=MASK, attn_mask_block_map=bm,
                                                             program_config=cfg(q, k), compute_kernel_config=kc)
    return run


if MASK is not None:
    for q, k in ((256, 512), (256, 256), (128, 512), (320, 384), (512, 256)):
        bench(f"mask q{q} k{k}", mask_fn(q, k), PAIRS, note="one call, blocks outside the window skipped")

# sliding window, video rows only (speed reference)
NV = RPF * FRAMES // 32 * 32
W = 63 * RPF // 32 * 32
QV, KV_, VV = (cut(t, VIDEO_START // 32 * 32, VIDEO_START // 32 * 32 + NV) for t in (Q, K, V))
bench("slide video-only +-31f", lambda: ttnn.transformer.scaled_dot_product_attention(
    QV, KV_, VV, is_causal=False, sliding_window_size=W, program_config=cfg(), compute_kernel_config=kcfg()),
    NV * W, check=False, note="native sliding window; no global prompt/soundtrack rows, so not a drop-in")
bench("dense (no window)", lambda: ttnn.transformer.scaled_dot_product_attention(
    Q, K, V, is_causal=False, program_config=cfg(), compute_kernel_config=kcfg()), N * N, check=False, note="full attention reference")

# precision levers on the best exact variant
exact = {k: v for k, v in res["variants"].items() if k.startswith(("precut", "mask")) and v["pcc_vs_patch"] and v["pcc_vs_patch"] > 0.999}
if exact:
    best = min(exact, key=lambda k: exact[k]["ms_per_call"])
    res["best_exact"] = best
    q, k = (int(x[1:]) for x in best.split()[1:3])
    if best.startswith("mask"):
        kv8 = (ttnn.typecast(K, ttnn.bfloat8_b), ttnn.typecast(V, ttnn.bfloat8_b))
        bench(f"{best} + bfp8 K/V", mask_fn(q, k, kv=kv8), PAIRS)
        bench(f"{best} + LoFi", mask_fn(q, k, kc=kcfg(ttnn.MathFidelity.LoFi)), PAIRS)
    else:
        bench(f"{best} + bfp8 K/V", precut_fn(cfg(q, k), kv_dtype=ttnn.bfloat8_b), PAIRS)
        bench(f"{best} + LoFi", precut_fn(cfg(q, k), kc=kcfg(ttnn.MathFidelity.LoFi)), PAIRS)
    base = res["variants"]["patch (today)"]["ms_per_call"]
    res["speedup_best_exact_vs_patch"] = round(base / res["variants"][best]["ms_per_call"], 2)
    res["verdict"] = "BUILD (>= 1.5x)" if res["speedup_best_exact_vs_patch"] >= 1.5 else "KILL (< 1.5x)"
    log(f"best exact: {best}, {res['speedup_best_exact_vs_patch']}x vs patch -> {res['verdict']}")
json.dump(res, open(OUT, "w"), indent=1)
ttnn.close_device(dev)
log("ATTN_BENCH_DONE")

"""Neighbour-only attention for MiniMax-H3 on TT, training-free (12-17).

Built from TT's regular attention op (ttnn.transformer.scaled_dot_product_attention, the path our 4x1 TP=4 SP=1
layout uses), so it needs no sparse kernel and no layout change. Nothing in tt-metal is edited.

The packed H3 sequence is [text | audio | video frames in time order | pad]. For the DiT's self-attention only:
  * text + audio rows (the "prefix", plus the first partial video tile) attend the whole sequence, as before;
  * video rows are cut into chunks of QB_LOCAL_CHUNK latent frames; each chunk attends the prefix (prompt and the
    whole soundtrack) plus the video frames within QB_LOCAL_CTX latent frames before and after the chunk.
A latent frame is about 0.14 s of video at 24 fps. All cuts are on 32-row tile boundaries, so a cut can be off
by at most one tile (32 of a frame's 256 rows). With QB_LOCAL_CTX >= the clip length every chunk sees every key
and the result equals dense attention (the equivalence check).
"""
import os

import ttnn

CHUNK = int(os.environ.get("QB_LOCAL_CHUNK", "0"))
CTX = int(os.environ.get("QB_LOCAL_CTX", "0"))
# 12-18 anchor frames: every video chunk also
# attends the first QB_LOCAL_ANCHOR latent frames, like the prompt and soundtrack rows, so the whole clip sees the opening
# room as a fixed reference. 0 = off (exactly the old plan).
ANCHOR = int(os.environ.get("QB_LOCAL_ANCHOR", "0"))
# 12-18: the first QB_LOCAL_DENSE_STEPS denoising forwards use full attention (the room's layout is set at high noise),
# the rest the neighbour-only window. Steps are counted from the windowed-attention calls: one per transformer layer.
DENSE_STEPS = int(os.environ.get("QB_LOCAL_DENSE_STEPS", "1"))  # DEFAULT 1 since 12-18
# 12-19 QB_LOCAL_CAUSAL=1 (option 3 toward the streaming engine): look back only, exactly what a conveyor can see.
# Text + soundtrack rows attend only each other (never video), so their keys do not depend on any video and every chip
# could compute them alone; a video chunk attends text + soundtrack, the anchor frames that are already in its past (or
# itself), the CTX frames before it and itself, never later frames. With this mask a whole-clip run at step s gives
# exactly the video a conveyor would (chunk k at step s only ever meets chunks <= k at step s), so it answers "does H3
# make watchable video conveyor-style, untrained?" without building the conveyor. Use with QB_LOCAL_DENSE_STEPS=0.
CAUSAL = os.environ.get("QB_LOCAL_CAUSAL", "") == "1"
# 12-20 cheaper first step: QB_LOCAL_MEM_STRIDE=S turns the full-attention forwards (the first
# QB_LOCAL_DENSE_STEPS) into: every video chunk attends prompt + soundtrack, its own window of QB_LOCAL_MEM_CTX frames
# each side, plus a thin "memory" of the whole clip: one block of 256 rows (8 tiles, a little over one frame) out of
# every S frames. The memory is cut once per layer (slice, reshape, slice, reshape), not once per chunk. 0 = off.
MEM_STRIDE = int(os.environ.get("QB_LOCAL_MEM_STRIDE", "0"))
MEM_CTX = int(os.environ.get("QB_LOCAL_MEM_CTX", str(CTX)))
MEM_BLOCK = 256
STATE = {}
STATS = {}
T = 32


def _down(x):
    return x // T * T


def _up(x):
    return -(-x // T) * T


def _plan(n, video_start, rows_per_frame, frames):
    """[(q_start, q_end, [(k_start, k_end), ...]), ...] covering rows [0, n)."""
    vs = _up(video_start)
    glob = _up(video_start + ANCHOR * rows_per_frame) if ANCHOR else vs  # rows every chunk sees: prompt, soundtrack, anchors
    plan = [(0, vs, [(0, vs)] if CAUSAL else [(0, n)])]
    q0 = vs
    for f0 in range(0, frames, CHUNK):
        f1 = min(frames, f0 + CHUNK)
        q1 = n if f1 == frames else _down(video_start + f1 * rows_per_frame)
        if q1 <= q0:
            continue
        ka = max(vs, _down(video_start + (f0 - CTX) * rows_per_frame))
        if CAUSAL:
            kb = q1  # own chunk is the newest key
            g = min(glob, ka)  # anchor frames, only the part already in the past
            plan.append((q0, q1, [(0, g), (ka, kb)] if ka > g else [(0, kb)]))
            q0 = q1
            continue
        kb = n if f1 + CTX >= frames else min(n, _up(video_start + (f1 + CTX) * rows_per_frame))
        plan.append((q0, q1, [(0, glob), (ka, kb)] if ka > glob else [(0, kb)]))
        q0 = q1
    assert q0 == n, (q0, n)
    return plan


def _mem_geom(n, video_start, rows_per_frame):
    """(first video tile row, rows per period, blocks) of the clip memory, or None when it cannot be tile-aligned."""
    vs = _up(video_start)
    period = MEM_STRIDE * rows_per_frame
    if not MEM_STRIDE or period % T or period <= MEM_BLOCK:
        return None
    nblk = (n - vs) // period
    return (vs, period, nblk) if nblk >= 2 else None


def _plan_mem(n, video_start, rows_per_frame, frames, geom):
    """Like _plan with context MEM_CTX, plus per chunk the memory block ranges [(j0, j1), ...] it adds (the blocks
    that do not overlap rows the chunk already sees)."""
    vs, period, nblk = geom
    glob = _up(video_start + ANCHOR * rows_per_frame) if ANCHOR else vs
    j_min = -(-(glob - vs) // period)  # blocks starting inside the anchor rows are already seen
    plan = [(0, vs, [(0, n)], [])]
    q0 = vs
    for f0 in range(0, frames, CHUNK):
        f1 = min(frames, f0 + CHUNK)
        q1 = n if f1 == frames else _down(video_start + f1 * rows_per_frame)
        if q1 <= q0:
            continue
        ka = max(vs, _down(video_start + (f0 - MEM_CTX) * rows_per_frame))
        kb = n if f1 + MEM_CTX >= frames else min(n, _up(video_start + (f1 + MEM_CTX) * rows_per_frame))
        spans = [(0, glob), (ka, kb)] if ka > glob else [(0, kb)]
        j_lo = max(j_min, min(nblk, (ka - vs - MEM_BLOCK) // period + 1)) if ka - vs >= MEM_BLOCK else j_min
        j_hi = max(j_lo, min(nblk, -(-(kb - vs) // period)))
        plan.append((q0, q1, spans, [r for r in ((j_min, j_lo), (j_hi, nblk)) if r[1] > r[0]]))
        q0 = q1
    assert q0 == n, (q0, n)
    return plan


def _mem(t, geom):
    """[B=1, H, N, E] -> [1, H, blocks * MEM_BLOCK, E]: the first MEM_BLOCK rows of every period of the video rows."""
    vs, period, nblk = geom
    B, H, N, E = (t.shape[i] for i in range(4))
    vid = ttnn.slice(t, [0, 0, vs, 0], [B, H, vs + nblk * period, E])
    blocks = ttnn.slice(ttnn.reshape(vid, (H, nblk, period, E)), [0, 0, 0, 0], [H, nblk, MEM_BLOCK, E])
    return ttnn.reshape(blocks, (B, H, nblk * MEM_BLOCK, E))


def install_sdpa() -> None:
    if not CHUNK:
        return
    orig = ttnn.transformer.scaled_dot_product_attention

    def sdpa(q, k, v, *args, **kw):
        plan = STATE.get("plan")
        # 12-20: qb_fis sets "bypass" while it runs a block on its own (shorter, reordered) sequence: plain full attention there
        if plan is None or args or kw.get("cu_window_seqlens") is not None or q.shape[2] != STATE["n"] or STATE.get("bypass"):
            return orig(q, k, v, *args, **kw)
        idx = STATE["calls"]
        STATE["calls"] = idx + 1
        memk = memv = None
        if idx // STATE["layers"] < DENSE_STEPS:
            if STATE.get("plan_mem") is None:
                return orig(q, k, v, **kw)
            plan = STATE["plan_mem"]  # 12-20: window + thin whole-clip memory in place of full attention
            memk, memv = _mem(k, STATE["geom"]), _mem(v, STATE["geom"])
        B, H, N, E = (q.shape[i] for i in range(4))
        cut = lambda t, a, b: ttnn.slice(t, [0, 0, a, 0], [B, H, b, E])
        outs = []
        for q0, q1, spans, *rest in plan:
            if len(spans) == 1 and spans[0] == (0, N) and (q0, q1) == (0, N):
                return orig(q, k, v, **kw)
            qc = cut(q, q0, q1)
            if len(spans) == 1 and spans[0] == (0, N):
                kc, vc, own = k, v, False
            else:
                ks = [cut(k, a, b) for a, b in spans]
                vs = [cut(v, a, b) for a, b in spans]
                if memk is not None:
                    for j0, j1 in rest[0]:
                        ks.append(cut(memk, j0 * MEM_BLOCK, j1 * MEM_BLOCK))
                        vs.append(cut(memv, j0 * MEM_BLOCK, j1 * MEM_BLOCK))
                kc = ttnn.concat(ks, dim=2) if len(ks) > 1 else ks[0]
                vc = ttnn.concat(vs, dim=2) if len(vs) > 1 else vs[0]
                if len(ks) > 1:
                    for t in ks + vs:
                        ttnn.deallocate(t)
                own = True
            outs.append(orig(qc, kc, vc, **kw))
            ttnn.deallocate(qc)
            if own:
                ttnn.deallocate(kc)
                ttnn.deallocate(vc)
        out = ttnn.concat(outs, dim=2)
        for t in outs:
            ttnn.deallocate(t)
        if memk is not None:
            ttnn.deallocate(memk)
            ttnn.deallocate(memv)
        return out

    ttnn.transformer.scaled_dot_product_attention = sdpa


def install_pipe(pipe, log) -> None:
    if not CHUNK:
        return
    inner = pipe._denoise

    def denoise(transformer, layout, *a, **kw):
        n = pipe._padded_length(layout.sequence_length)
        video_start = int(layout.video_indices[layout.num_condition_video_rows])
        t = layout.position_ids[video_start:, 0]
        rows_per_frame = int((t == t[0]).sum())
        frames = (layout.sequence_length - video_start) // rows_per_frame
        assert frames * rows_per_frame == layout.sequence_length - video_start, "video rows are not whole frames"
        plan = _plan(n, video_start, rows_per_frame, frames)
        dense = n * n
        work = sum((q1 - q0) * sum(b - a for a, b in spans) for q0, q1, spans in plan)
        STATE.update(plan=plan, n=n, calls=0, layers=int(pipe.transformer_config["num_layers"]))
        geom = _mem_geom(n, video_start, rows_per_frame) if (MEM_STRIDE and DENSE_STEPS and not CAUSAL) else None
        if geom:
            pm = _plan_mem(n, video_start, rows_per_frame, frames, geom)
            wm = sum((q1 - q0) * (sum(b - a for a, b in sp) + MEM_BLOCK * sum(j1 - j0 for j0, j1 in mj)) for q0, q1, sp, mj in pm)
            STATE.update(plan_mem=pm, geom=geom)
            STATS.update(mem_stride=MEM_STRIDE, mem_ctx=MEM_CTX, mem_blocks=geom[2], first_step_work_vs_dense=round(wm / dense, 3))
            log(f"local attention: first {DENSE_STEPS} forward(s) use window +-{MEM_CTX} + clip memory ({geom[2]} blocks of {MEM_BLOCK} rows, "
                f"one per {MEM_STRIDE} frames): {wm / dense:.0%} of dense attention work")
        elif MEM_STRIDE:
            log(f"local attention: clip memory NOT used (stride {MEM_STRIDE} x {rows_per_frame} rows is not tile-aligned, or causal/dense off)")
        STATS.update(chunk=CHUNK, ctx=CTX, anchor=ANCHOR, causal=CAUSAL, dense_steps=DENSE_STEPS, frames=frames, rows_per_frame=rows_per_frame, video_start=video_start,
                     pieces=len(plan), attention_work_vs_dense=round(work / dense, 3))
        log(f"local attention: {frames} latent frames, chunk {CHUNK}, context {'back ' if CAUSAL else '+-'}{CTX}, anchor {ANCHOR}, dense steps {DENSE_STEPS}, {len(plan)} pieces, "
            f"{work / dense:.0%} of dense attention work")
        try:
            return inner(transformer, layout, *a, **kw)
        finally:
            STATS["attention_calls"] = STATE.get("calls")
            log(f"local attention: {STATE.get('calls')} layer calls ({STATE.get('calls', 0) / max(1, STATE.get('layers', 1)):.1f} forwards), "
                f"first {DENSE_STEPS} forward(s) full attention")
            STATE.clear()

    pipe._denoise = denoise
    log(f"local attention installed: chunk {CHUNK} latent frames, context +-{CTX}")

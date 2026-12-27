"""Frame skipping inside the denoiser for MiniMax-H3 on TT, training-free (12-20).

After FIS-DiT (arXiv 2605.11869, "frame interleaved sparsity"): in the middle transformer blocks of the early denoising
steps only every QB_FIS-th latent video frame is computed. The frames that are computed change from block to block
(phase = block number mod stride), and the frames a block skips get that block's update by straight-line interpolation in
time between the two nearest computed frames. Text, soundtrack and the clip's last frame(s) are computed in every block;
the first QB_FIS_HEAD and last QB_FIS_TAIL blocks and the last QB_FIS_DENSE_LAST denoising steps run as usual.

How it is laid out for the chips (nothing in tt-metal is edited, run_blocks is replaced from outside):
  * The video state is kept split by phase: Z[q] is a complete, shorter packed sequence holding the frames of phase q
    plus the always-computed rows. A block of phase r simply runs on Z[r] with TT's own block code (full attention over
    the short sequence, original rotary positions gathered per row).
  * Row order inside Z[q] is [frame pairs | leftover frames | text + soundtrack | pad]. Attention does not care about row
    order, and a frame is 240 rows = 7.5 tiles, so frames are stored as pairs (anchor j, anchor j + A/2) = 15 tiles.
    "The next anchor in time" is then one pair (480 rows) further on, and every per-block copy is tile-aligned; only the
    one pair at the seam needs a tiny row gather.
  * After a block of phase r: D = out - in; Z[r] = out; every other phase q gets Z[q] += lerp(D, D shifted by one anchor).
    On the always-computed rows the shifted copy equals D, so those rows get the full update in every phase.

Switches: QB_FIS=3 (stride; 0 = off; 1 = same maths as dense but in the split row order, the equivalence check),
QB_FIS_HEAD (2), QB_FIS_TAIL (3), QB_FIS_DENSE_LAST (1), QB_FIS_STEPS (which forwards), QB_FIS_TIME=1 (per-part timings, adds device syncs),
QB_FIS_PROBE=1 (dense run that measures how well block updates can be interpolated over time; changes nothing).
"""
import os
import time

import torch
import ttnn

STRIDE = int(os.environ.get("QB_FIS", "0"))
HEAD = int(os.environ.get("QB_FIS_HEAD", "2"))
TAIL = int(os.environ.get("QB_FIS_TAIL", "3"))
DENSE_LAST = int(os.environ.get("QB_FIS_DENSE_LAST", "1"))
# QB_FIS_STEPS="1" or "0,1": exactly which denoising forwards (0-based) skip frames; empty = all but the last QB_FIS_DENSE_LAST
STEPS = [int(x) for x in os.environ.get("QB_FIS_STEPS", "").split(",") if x != ""]
TIME = os.environ.get("QB_FIS_TIME", "") == "1"
PROBE = os.environ.get("QB_FIS_PROBE", "") == "1"
PROBE_BLOCKS = [int(x) for x in os.environ.get("QB_FIS_PROBE_BLOCKS", "1,5,12,20,28,36,44,48").split(",")]
T = 32
STATE = {}
STATS = {}
_ROPE = {}


class Geom:
    """Row bookkeeping for one packed-sequence shape and one stride."""

    def __init__(self, n_pad, logical, vs, rpf, frames, stride):
        self.N, self.logical, self.vs, self.rpf, self.F, self.n = n_pad, logical, vs, rpf, frames, stride
        self.pr = 2 * rpf  # rows of a frame pair
        if self.pr % T:
            raise ValueError(f"a frame pair is {self.pr} rows, not tile-aligned")
        self.A = A = (frames // stride) // 2 * 2  # anchors per phase (even, so they pair up)
        if A < 4:
            raise ValueError("clip too short for this stride")
        self.L = frames - stride * A  # leftover frames at the end: computed in every block
        self.vrows = A * rpf
        self.tail = self.L * rpf + vs + (n_pad - logical)
        self.Np = self.vrows + self.tail
        self.Lup = -(-(self.L * rpf) // T) * T
        if self.Np % T or self.vrows + self.Lup > self.Np:
            raise ValueError(f"short sequence of {self.Np} rows is not tile-aligned")
        half = A // 2
        frame = lambda f: torch.arange(vs + f * rpf, vs + (f + 1) * rpf)
        tail_rows = torch.cat([frame(f) for f in range(stride * A, frames)] + [torch.arange(0, vs), torch.arange(logical, n_pad)])
        self.idx = []
        for q in range(stride):
            rows = [frame(stride * i + q) for j in range(half) for i in (j, j + half)]
            self.idx.append(torch.cat(rows + [tail_rows]))
        if stride == 1 and os.environ.get("QB_FIS_IDENTITY") == "1":  # debug: my code path, rows left in the model's own order
            self.idx = [torch.arange(n_pad)]
            tail_rows = torch.arange(self.vrows, n_pad)
        back = torch.full((n_pad,), -1, dtype=torch.long)
        for q in range(stride):
            back[self.idx[q][: self.vrows]] = q * self.Np + torch.arange(self.vrows)
        back[tail_rows] = torch.arange(self.vrows, self.Np)  # always-computed rows: any phase holds them, take phase 0
        assert int(back.min()) >= 0
        self.back = back
        # Seam pairs, as rows of the small table [pair 0 | last pair | leftover frames (tile-rounded)]:
        # S+ needs (next of anchor A/2-1 = anchor A/2, next of anchor A-1 = a leftover frame, else itself);
        # S- needs (previous of anchor 0 = itself, previous of anchor A/2 = anchor A/2-1).
        r240 = lambda a: torch.arange(a, a + rpf)
        self.up = []
        for r in range(stride):
            nxt = r240(2 * self.pr + min(r, self.L - 1) * rpf) if self.L else r240(self.pr + rpf)
            self.up.append(torch.cat([r240(rpf), nxt]))
        self.um = torch.cat([r240(0), r240(self.pr)])

    def key(self):
        return (self.N, self.logical, self.vs, self.rpf, self.F, self.n)

    def to_device(self, mesh):
        if getattr(self, "dev", None) is None:
            self.dev = dict(idx=[dev_idx(mesh, i) for i in self.idx], back=dev_idx(mesh, self.back), up=[dev_idx(mesh, i) for i in self.up], um=dev_idx(mesh, self.um))
        return self.dev


def dev_idx(mesh, idx):
    return ttnn.from_torch(idx.reshape(1, -1).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def gather(table, idx):
    """Rows `idx` ([1, M] uint32) of `table` ([1, 1, rows, C]) -> [1, 1, M, C], tile layout."""
    return ttnn.unsqueeze(ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT), 0)


def _rows(t, a, b):
    return ttnn.slice(t, [0, 0, a, 0], [1, 1, b, t.shape[3]])


def _seam(D, g):
    """Small table [pair 0 | last pair | leftover frames] of D."""
    a, b = _rows(D, 0, g.pr), _rows(D, g.vrows - g.pr, g.vrows + g.Lup)
    tbl = ttnn.concat([a, b], dim=2)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return tbl


def shift_plus(D, g, dev, r, seam):
    """D with every anchor replaced by the next anchor in time (always-computed rows unchanged)."""
    u = gather(seam, dev["up"][r])
    body, tail = _rows(D, g.pr, g.vrows), _rows(D, g.vrows, g.Np)
    out = ttnn.concat([body, u, tail], dim=2)
    for t in (u, body, tail):
        ttnn.deallocate(t)
    return out


def shift_minus(D, g, dev, seam):
    """D with every anchor replaced by the previous anchor in time."""
    u = gather(seam, dev["um"])
    body, tail = _rows(D, 0, g.vrows - g.pr), _rows(D, g.vrows, g.Np)
    out = ttnn.concat([u, body, tail], dim=2)
    for t in (u, body, tail):
        ttnn.deallocate(t)
    return out


def spread(Z, r, Y, g, dev):
    """After a block of phase r turned Z[r] into Y: give every other phase the interpolated update. Z is changed in place."""
    n = g.n
    if n == 1:
        ttnn.deallocate(Z[r])
        Z[r] = Y
        return
    D = ttnn.subtract(Y, Z[r])
    ttnn.deallocate(Z[r])
    Z[r] = Y
    seam = _seam(D, g)
    Sp = shift_plus(D, g, dev, r, seam) if r < n - 1 else None
    Sm = shift_minus(D, g, dev, seam) if r > 0 else None
    ttnn.deallocate(seam)
    for q in range(n):
        if q == r:
            continue
        w = ((q - r) % n) / n
        up = ttnn.lerp(D, Sp, w) if q > r else ttnn.lerp(Sm, D, w)
        ttnn.add_(Z[q], up)
        ttnn.deallocate(up)
    for t in (D, Sp, Sm):
        if t is not None:
            ttnn.deallocate(t)


def split(hidden, g, dev):
    rm = ttnn.to_layout(hidden, ttnn.ROW_MAJOR_LAYOUT)  # one untilize for all phases
    Z = [gather(rm, dev["idx"][q]) for q in range(g.n)]
    ttnn.deallocate(rm)
    return Z


def merge(Z, g, dev):
    cat = ttnn.concat(Z, dim=2) if len(Z) > 1 else Z[0]
    rm = ttnn.to_layout(cat, ttnn.ROW_MAJOR_LAYOUT)
    out = gather(rm, dev["back"])
    ttnn.deallocate(rm)
    for z in Z:
        ttnn.deallocate(z)
    if len(Z) > 1:
        ttnn.deallocate(cat)
    return out


def reference(x, deltas, g):
    """Host maths the device code must reproduce. x: [N, C] start state; deltas: per block a full [N, C] tensor whose
    rows at that block's computed frames / always-computed rows are the block's update. Returns the final [N, C]."""
    n, A, rpf, vs = g.n, g.A, g.rpf, g.vs
    x = x.clone()
    for l, R in enumerate(deltas):
        r = l % n
        fr = lambda f: R[vs + f * rpf: vs + (f + 1) * rpf]
        anchor = lambda i: fr(n * i + r)
        nxt_last = fr(n * A + min(r, g.L - 1)) if g.L else anchor(A - 1)
        up = R.clone()  # always-computed rows and the anchors take R as is
        for q in range(n):
            if q == r:
                continue
            w = ((q - r) % n) / n
            for i in range(A):
                if q > r:
                    a, b = anchor(i), (anchor(i + 1) if i + 1 < A else nxt_last)
                else:
                    a, b = (anchor(i - 1) if i > 0 else anchor(0)), anchor(i)
                f = n * i + q
                up[vs + f * rpf: vs + (f + 1) * rpf] = a + w * (b - a)
        x += up
    return x


# ---------------------------------------------------------------------------------------------- model hook


def _sync(mesh):
    if TIME:
        ttnn.synchronize_device(mesh)
    return time.perf_counter()


def _phase_rope(mesh, g, rope_cos, rope_sin):
    """Rotary tables in each phase's row order (built on the host once per sequence shape)."""
    key = g.key()
    if key not in _ROPE:
        out = []
        host = [ttnn.to_torch(ttnn.get_device_tensors(t)[0]) for t in (rope_cos, rope_sin)]
        for q in range(g.n):
            out.append(tuple(
ttnn.from_torch(h.reshape(1, 1, h.shape[-2], h.shape[-1])[:, :, g.idx[q], :].contiguous(), dtype=t.dtype, layout=t.layout, device=mesh,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                for h, t in zip(host, (rope_cos, rope_sin))))
        _ROPE.clear()
        _ROPE[key] = out
    return _ROPE[key]


def _probe(mesh, g, fwd, l, before, after, log):
    """How well can this block's update be rebuilt from every n-th frame? (host maths on a dense run)"""
    comp = ttnn.ConcatMeshToTensor(mesh, dim=3)
    a = ttnn.to_torch(before, mesh_composer=comp).float()[0, 0]
    b = ttnn.to_torch(after, mesh_composer=comp).float()[0, 0]
    F, rpf, vs = g.F, g.rpf, g.vs
    h = a[vs: vs + F * rpf].reshape(F, rpf, -1)
    d = (b - a)[vs: vs + F * rpf].reshape(F, rpf, -1)
    row = dict(step=fwd, block=l, update_vs_state=float(d.norm() / h.norm()), state_change_per_frame=float((h[1:] - h[:-1]).norm() / h[:-1].norm()),
               update_change_per_frame=float((d[1:] - d[:-1]).norm() / d[:-1].norm()))
    for n in (2, 3, 5):
        num = den = near = 0.0
        for r in range(n):
            anchors = list(range(r, F, n))
            for i in range(len(anchors) - 1):
                fa, fb = anchors[i], anchors[i + 1]
                for f in range(fa + 1, fb):
                    w = (f - fa) / (fb - fa)
                    est = d[fa] + w * (d[fb] - d[fa])
                    num += float((est - d[f]).pow(2).sum())
                    near += float(((d[fa] if w < 0.5 else d[fb]) - d[f]).pow(2).sum())
                    den += float(d[f].pow(2).sum())
        row[f"lerp_err_n{n}"] = (num / den) ** 0.5
        row[f"nearest_err_n{n}"] = (near / den) ** 0.5
    STATS.setdefault("probe", []).append(row)
    log("fis probe: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))


def install(log) -> None:
    if not (STRIDE or PROBE):
        return
    import qb_local
    from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel as Model

    orig = Model.run_blocks

    def run_blocks(self, hidden, logical_n, temb, adaln_indices, rope_cos, rope_sin, eye=None, adaln_tile_map=None, adaln_expanded_indices=None,
                   modulation_row_indices=None, **kw):
        g = STATE.get("geom")
        fwd = STATE.get("fwd", 0)
        if g is not None:
            STATE["fwd"] = fwd + 1
        blocks = self.transformer_blocks
        nb = len(blocks)
        sparse = g is not None and STRIDE and hidden.shape[2] == g.N and (fwd in STEPS if STEPS else fwd < STATE.get("forwards", 0) - DENSE_LAST)
        if "calls" in qb_local.STATE:
            qb_local.STATE["calls"] = fwd * nb  # keep the window add-on's step count right whatever ran sparse before
        if g is not None and kw.get("traced") and not STATE.get("warned"):
            STATE["warned"] = True
            log("fis NOT used: this run replays a recorded denoise program")
        if g is None or kw.get("traced") or not (sparse or PROBE):
            return orig(self, hidden, logical_n, temb, adaln_indices, rope_cos, rope_sin, eye=eye, adaln_tile_map=adaln_tile_map,
                        adaln_expanded_indices=adaln_expanded_indices, modulation_row_indices=modulation_row_indices, **kw)
        mesh = self.mesh_device
        if not STATE.get("seen"):
            STATE["seen"] = True
            desc = lambda t: None if t is None else f"{tuple(t.shape)} {t.dtype} {t.layout}"
            log(f"fis inputs: hidden {desc(hidden)}, rope {desc(rope_cos)}, adaln {desc(adaln_indices)}, temb {desc(temb)}, tile map {adaln_tile_map is not None}, "
                f"modulation rows {modulation_row_indices is not None}, dynamic {getattr(self, 'dynamic_length', None)}, kwargs {sorted(kw)}")
        onehot = blocks[0].onehot_table(adaln_indices, temb.shape[2], eye)
        tilerow = blocks[0].tilerow_tables(adaln_tile_map, adaln_expanded_indices, temb.shape[2], eye)
        common = dict(temb=temb if modulation_row_indices is None else None, adaln_indices=adaln_indices, modulation_row_indices=modulation_row_indices)

        def dense(i, x):
            if "calls" in qb_local.STATE:
                qb_local.STATE["calls"] = fwd * nb + i
            return blocks[i](x, logical_n, rope_cos=rope_cos, rope_sin=rope_sin, onehot=onehot, tilerow=tilerow, **common)

        if not sparse:  # probe: the usual dense blocks, with a look at some of them
            for i in range(nb):
                out = dense(i, hidden)
                if i in PROBE_BLOCKS:
                    _probe(mesh, g, fwd, i, hidden, out, log)
                hidden = out
        else:
            tm = dict(dense=0.0, split=0.0, block=0.0, spread=0.0, merge=0.0)
            dev = g.to_device(mesh)
            rope = _phase_rope(mesh, g, rope_cos, rope_sin)
            t0 = _sync(mesh)
            for i in range(HEAD):
                hidden = dense(i, hidden)
            t1 = _sync(mesh)
            tm["dense"] += t1 - t0
            Z = split(hidden, g, dev)
            ttnn.deallocate(hidden)
            if "adaln" not in STATE:  # row roles in the short order: the same for every phase, built once per clip
                host = ttnn.to_torch(ttnn.get_device_tensors(adaln_indices)[0]).reshape(-1).long()
                STATE["adaln"] = dev_idx(mesh, host[g.idx[0]])
            oh = blocks[0].onehot_table(STATE["adaln"], temb.shape[2], eye)
            t0 = _sync(mesh)
            tm["split"] += t0 - t1
            qb_local.STATE["bypass"] = True
            # TT caches a pair of chip-to-chip buffers per tensor shape and never frees them. The short sequence brings new
            # shapes, and with all weights resident there is no room to keep them (out of memory on the second clip, 12-20):
            # free what this section added when it ends. The sync lands the last block's traffic before the pairs go.
            mgr = blocks[0].ccl_manager
            known = set(mgr._ping_pong_buffer_cache)
            try:
                with mgr.transient_ping_pong_buffers():
                    for l in range(HEAD, nb - TAIL):
                        r = (l - HEAD) % g.n
                        Y = blocks[l](Z[r], logical_n, rope_cos=rope[r][0], rope_sin=rope[r][1], onehot=oh, tilerow=None,
                                      **{**common, "adaln_indices": STATE["adaln"]})
                        t1 = _sync(mesh)
                        tm["block"] += t1 - t0
                        spread(Z, r, Y, g, dev)
                        t0 = _sync(mesh)
                        tm["spread"] += t0 - t1
                    ttnn.synchronize_device(mesh)
                    if not STATE.get("told_buffers"):
                        STATE["told_buffers"] = True
                        added = [k for k in mgr._ping_pong_buffer_cache if k not in known]
                        log(f"fis: {len(added)} buffer pair(s) made for the short sequence, freed after each skipped forward: {[(k[0], k[1]) for k in added]}")
            finally:
                qb_local.STATE.pop("bypass", None)
            ttnn.deallocate(oh)
            hidden = merge(Z, g, dev)
            t1 = _sync(mesh)
            tm["merge"] += t1 - t0
            for i in range(nb - TAIL, nb):
                hidden = dense(i, hidden)
            tm["dense"] += _sync(mesh) - t1
            STATS["sparse_forwards"] = STATS.get("sparse_forwards", 0) + 1
            if TIME:
                STATS.setdefault("times", []).append({k: round(v, 3) for k, v in tm.items()})
                log(f"fis forward {fwd}: " + ", ".join(f"{k} {v:.2f} s" for k, v in tm.items()))
        ttnn.deallocate(onehot)
        if tilerow is not None:
            ttnn.deallocate(tilerow[1])
        if "calls" in qb_local.STATE:
            qb_local.STATE["calls"] = (fwd + 1) * nb
        return hidden

    Model.run_blocks = run_blocks
    log(f"fis installed: stride {STRIDE}, dense head {HEAD} / tail {TAIL} blocks, last {DENSE_LAST} step(s) dense, probe {PROBE}")


def install_pipe(pipe, log) -> None:
    if not (STRIDE or PROBE):
        return
    inner_sched = pipe._build_schedulers

    def build_schedulers(n):
        out = inner_sched(n)
        STATE["forwards"] = len(out[0].sigmas) - 1
        return out

    pipe._build_schedulers = build_schedulers
    inner = pipe._denoise

    def denoise(transformer, layout, *a, **kw):
        n = pipe._padded_length(layout.sequence_length)
        video_start = int(layout.video_indices[layout.num_condition_video_rows])
        t = layout.position_ids[video_start:, 0]
        rpf = int((t == t[0]).sum())
        frames = (layout.sequence_length - video_start) // rpf
        forwards = STATE.get("forwards", 0)
        STATE.clear()
        STATS.clear()
        try:
            g = Geom(n, layout.sequence_length, video_start, rpf, frames, max(STRIDE, 1))
            old = _GEOMS.get(g.key())
            g = old or g
            _GEOMS[g.key()] = g
            STATE.update(geom=g, fwd=0, forwards=forwards)
            STATS.update(stride=STRIDE, head=HEAD, tail=TAIL, dense_last=DENSE_LAST, steps=STEPS, anchors=g.A, leftover_frames=g.L, rows=g.Np, rows_dense=g.N, forwards=forwards)
            log(f"fis: stride {g.n}, {g.A} of {frames} frames per block (+{g.L} always), short sequence {g.Np} of {g.N} rows, {forwards} forwards, "
                f"frame skipping on {('forwards ' + str(STEPS)) if STEPS else ('the first ' + str(max(0, forwards - DENSE_LAST) if STRIDE else 0))}")
        except ValueError as err:
            log(f"fis NOT used for this request: {err}")
        try:
            return inner(transformer, layout, *a, **kw)
        finally:
            STATE.pop("geom", None)

    pipe._denoise = denoise


_GEOMS = {}

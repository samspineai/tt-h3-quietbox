"""12-19: H3 video-decoder tile size (env QB_VAE_TILE / QB_VAE_OVERLAP, pixels). Imported by qb_h3_bench.py;
a no-op unless QB_VAE_TILE is set. Nothing in tt-metal is edited.

TT's default decodes 256 px squares with 64 px overlap: 6 squares per 640x384 frame (about 1.6x the frame area), and
its on-chip stitch (yuv420) refuses more squares than chips. 384 px squares with 64 px overlap need 2 squares per
frame. The decoder is a ViT with RoPE positions (no fixed position table), so other square sizes are allowed; whether
the picture stays the same is checked by decoding the same clip both ways.
"""
import os

TILE = int(os.environ.get("QB_VAE_TILE", "0"))
OVERLAP = int(os.environ.get("QB_VAE_OVERLAP", "64"))
STATS = {}


def install(log) -> None:
    install_axis(log)
    install_local(log)
    if not TILE:
        return
    from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae

    init = MiniMaxH3Vae.__init__

    def __init__(self, *a, **kw):
        kw.setdefault("tile_size", TILE)
        kw.setdefault("tile_overlap", OVERLAP)
        init(self, *a, **kw)

    MiniMaxH3Vae.__init__ = __init__
    STATS.update(tile=TILE, overlap=OVERLAP)
    log(f"video decoder squares: {TILE} px, overlap {OVERLAP} px")


# QB_VAE_AXIS=1: TT's on-chip stitch (yuv420) all-gathers its tiles on mesh axis 1 (the Galaxy's 8-wide axis). Our
# 4x1 ring has its 4 chips on axis 0, so that gather sees 1 device and aborts. Redirect gathers aimed at a size-1 axis
# to the other axis. Checked by comparing the stitched video with the host-stitched (uint8) decode of the same clip.
AXIS = os.environ.get("QB_VAE_AXIS") == "1"


def install_axis(log) -> None:
    if not AXIS:
        return
    import ttnn

    gather = ttnn.all_gather

    def all_gather(t, *a, **kw):
        ax = kw.get("cluster_axis")
        if ax is not None:
            shape = tuple(t.device().shape)
            if len(shape) == 2 and shape[ax] == 1 and shape[1 - ax] > 1:
                kw["cluster_axis"] = 1 - ax
                STATS["axis_redirects"] = STATS.get("axis_redirects", 0) + 1
        return gather(t, *a, **kw)

    ttnn.all_gather = all_gather
    STATS["axis_fix"] = True
    log("video decoder: gathers on a size-1 mesh axis redirected to the 4-chip axis")


# QB_VAE_LOCAL=1 (12-19, option 3 step 1): every chip decodes, stitches and colour-converts its OWN
# time chunk. TT's on-chip stitches (gather / strips / neighbour) all want one chip per tile (written for the 32-chip
# Galaxy); 640x384 is 6 tiles against our 4 chips, so the box fell back to reading overlapping tiles back and
# stitching them on the CPU (about 3 s of a 30 s clip). Here a wave is 4 chunks x 6 tiles, sharded so chip d holds
# chunk d's 6 tiles; the SPMD stitch then builds each chip's own canvas with no chip-to-chip traffic, rgb_to_yuv runs
# on each chip, and only planar yuv420 bytes (1.5 B/pixel, no overlaps) cross PCIe. Needs QB_VAE_OUT=yuv420.
LOCAL = os.environ.get("QB_VAE_LOCAL") == "1"


def install_local(log) -> None:
    if not LOCAL:
        return
    import time

    import torch
    import ttnn
    from models.tt_dit.models.vae.minimax_h3 import vae_minimax_h3 as V
    from models.tt_dit.models.vae.minimax_h3.stitch_device_minimax_h3 import DeviceTileStitcher

    orig = V.MiniMaxH3Vae._decode_clips_device_stitched

    def read_planes(Y, Cb, Cr, count, H, W, T):
        ys, cbs, crs = (ttnn.get_device_tensors(t) for t in (Y, Cb, Cr))
        out = []
        for d in range(count):
            y = ttnn.to_torch(ys[d]).reshape(H, W, T).permute(2, 0, 1).reshape(T, H * W)
            cb = ttnn.to_torch(cbs[d]).reshape(H // 2, W // 2, T).permute(2, 0, 1).reshape(T, H * W // 4)
            cr = ttnn.to_torch(crs[d]).reshape(H // 2, W // 2, T).permute(2, 0, 1).reshape(T, H * W // 4)
            out.append(torch.cat([y, cb, cr], dim=1).contiguous().reshape(T, H * 3 // 2, W).numpy())
        return out

    def local(self, chunk_latents, output_type="float"):
        if output_type != "yuv420" or not chunk_latents:
            return orig(self, chunk_latents, output_type)
        prof = self._profile
        (ys_, yl, yo), (xs_, xl, xo) = self._decode_tile_grid(chunk_latents[0].shape[-2], chunk_latents[0].shape[-1])
        grid_rows, grid_cols = len(yl), len(xl)
        per = grid_rows * grid_cols
        ndev = self.mesh_device.get_num_devices()
        if self._stitcher is None:
            self._stitcher = DeviceTileStitcher(self.mesh_device)
            self._stitcher.bind_ramps(V.TILE_BLEND_EXTENTS, self.tile_size)
        coeff = ttnn.experimental.yuv_bt601_coefficients()
        canvases, pending = [], []
        for g in range(0, len(chunk_latents), ndev):
            group = chunk_latents[g : g + ndev]
            mark = time.perf_counter()
            units = [t for lat in group for t in self._latent_tiles(lat)]
            _, _, nf, hh, ww = units[0].shape
            wave = [u.permute(0, 2, 3, 4, 1).reshape(1, nf * hh * ww, -1) for u in units]
            wave += wave[-per:] * (ndev - len(group))  # pad the last wave with copies of its last chunk
            batch = torch.cat(wave, dim=0)
            prof["host_prep"] += time.perf_counter() - mark
            mark = time.perf_counter()
            tokens = ttnn.from_torch(batch, dtype=ttnn.bfloat16, device=self.mesh_device, layout=ttnn.TILE_LAYOUT,
                                     mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0))
            prof["upload"] += time.perf_counter() - mark
            mark = time.perf_counter()
            decoded = self.decoder(tokens)
            ttnn.deallocate(tokens)
            shp = list(decoded.shape)
            tiles = []
            for k in range(per):
                tok = ttnn.slice(decoded, [k] + [0] * (len(shp) - 1), [k + 1] + shp[1:])
                px = self._unpatchify(tok, nf, hh, ww)
                ttnn.deallocate(tok)
                tiles.append(ttnn.typecast(px, ttnn.float32))
                ttnn.deallocate(px)
            ttnn.deallocate(decoded)
            canvas = self._stitcher.stitch([[tiles[i * grid_cols + j] for j in range(grid_cols)] for i in range(grid_rows)], yo, xo)
            for t in tiles:
                ttnn.deallocate(t)
            c = ttnn.clamp(canvas, min=-1.0, max=1.0)
            ttnn.deallocate(canvas)
            c = ttnn.to_layout(ttnn.typecast(c, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
            _, C, T, H, W = (int(x) for x in c.shape)
            c = ttnn.reshape(ttnn.permute(c, (0, 1, 3, 4, 2)), (C, H, W, T))
            Y, Cb, Cr = ttnn.experimental.rgb_to_yuv(c, coefficients=coeff, wide_rows=T <= 32)
            ttnn.deallocate(c)
            prof["device"] += time.perf_counter() - mark
            prof["waves"] += 1
            prof["units"] += len(units)
            mark = time.perf_counter()
            planes = read_planes(Y, Cb, Cr, len(group), H, W, T)
            for t in (Y, Cb, Cr):
                ttnn.deallocate(t)
            canvases.extend(planes)
            prof["readback"] += time.perf_counter() - mark
            prof["readback_mb"] += sum(p.nbytes for p in planes) / 1e6
            prof["shape"] = (T, H, W)
        STATS.update(local_stitch=True, chunks=len(chunk_latents), tiles_per_chunk=per, waves=-(-len(chunk_latents) // ndev))
        return canvases

    V.MiniMaxH3Vae._decode_clips_device_stitched = local
    STATS["local_stitch"] = True
    log("video decoder: each chip decodes, stitches and colour-converts its own time chunk (QB_VAE_LOCAL)")

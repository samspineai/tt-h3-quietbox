"""QuietBox attention experiments for MiniMax-H3 (12-17).

Imported by qb_h3_bench.py. Nothing here changes tt-metal's files; it patches classes in this process only.

  QB_TIME_ATTN=1    time every attention op of the denoiser (device sync before and after) for cases whose id
                    starts with "a"; the bench adds attn_seconds / attn_calls to the result row.
  QB_LOCAL_TILES=k  needs a VSA config (QB_VSA_SPARSITY, any value): replace VSA's learned-free top-k pick by a
                    fixed window. Each video tile attends the video tiles within k tile-frames of its own (a tile-
                    frame is 4 latent frames, about 0.57 s of video) plus every prefix tile (text, audio); prefix
                    tiles still attend everything. No coarse branch (its gate weights are zero without training).
"""
import math
import os
import time

import torch
import ttnn

ATTN = {"seconds": 0.0, "calls": 0, "on": False}
LOCAL = {}
_OPS = ("exp_ring_joint_scaled_dot_product_attention", "ring_joint_scaled_dot_product_attention",
        "scaled_dot_product_attention", "joint_scaled_dot_product_attention", "sparse_ring_sdpa")


def _device_of(args, kwargs):
    if kwargs.get("mesh_device") is not None:
        return kwargs["mesh_device"]
    t = args[0] if args else kwargs.get("input_tensor_q")
    return t.device()


def _timed(fn):
    def wrapper(*args, **kwargs):
        if not ATTN["on"]:
            return fn(*args, **kwargs)
        dev = _device_of(args, kwargs)
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        ttnn.synchronize_device(dev)
        ATTN["seconds"] += time.perf_counter() - t
        ATTN["calls"] += 1
        return out
    return wrapper


def local_mask(geometry, nb_pad: int, k: int) -> torch.Tensor:
    """[nb_pad, nb_pad] 0/1 block mask for one shard (SP = 1): rows = query tiles, columns = key tiles."""
    assert geometry.sp_factor == 1, "the fixed window is written for SP = 1 (our 4x1 mesh)"
    n_pre, n_vid = geometry.n_prefix_tiles, geometry.n_video_tiles
    assert bool(geometry.is_exempt[:n_pre].all()) and bool(geometry.is_candidate[n_pre:n_pre + n_vid].all())
    _, h, w = geometry.video_grid
    per_tile_frame = math.ceil(h / 4) * math.ceil(w / 4)
    tile_frame = torch.arange(n_vid) // per_tile_frame
    near = ((tile_frame[:, None] - tile_frame[None, :]).abs() <= k).to(torch.int32)
    m = torch.zeros(nb_pad, nb_pad, dtype=torch.int32)
    real = n_pre + n_vid
    m[:n_pre, :real] = 1
    m[n_pre:real, :n_pre] = 1
    m[n_pre:real, n_pre:real] = near
    LOCAL.update(k=k, video_tiles=n_vid, tile_frames=int(tile_frame.max()) + 1, video_density=float(near.float().mean()))
    return m


def _install_local(k: int) -> None:
    from models.tt_dit.models.transformers.minimax_h3 import vsa_prepass as vp
    from models.tt_dit.utils.tensor import from_torch
    from models.tt_dit.utils.tracing import StateTensor

    orig_update = vp.VSAPrepass.update

    def update(self, geometry, *, traced):
        orig_update(self, geometry, traced=traced)  # keeps block_counts right
        m = local_mask(geometry, self.nb_pad, k)
        assert self.n_blocks_pad == self.nb_pad
        full = m.reshape(1, 1, self.nb_pad, self.nb_pad).expand(1, self.num_heads, -1, -1).contiguous()
        if not hasattr(self, "_qb_mask"):
            self._qb_mask = StateTensor()
        self._qb_mask.update(from_torch(full, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
                             traced=traced)

    def call(self, q, k_, v, *, coarse=True):
        # The attention layer deallocates block_mask after use, so hand it a copy of the fixed mask.
        return {"block_mask": ttnn.clone(self._qb_mask.value), "block_counts": self.routing.block_counts.value,
                "coarse_out": None}

    vp.VSAPrepass.update = update
    vp.VSAPrepass.__call__ = call


def install() -> None:
    if os.environ.get("QB_TIME_ATTN") == "1":
        for name in _OPS:
            if hasattr(ttnn.transformer, name):
                setattr(ttnn.transformer, name, _timed(getattr(ttnn.transformer, name)))
    if os.environ.get("QB_LOCAL_TILES"):
        _install_local(int(os.environ["QB_LOCAL_TILES"]))

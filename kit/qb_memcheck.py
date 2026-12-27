"""12-20: check qb_local._mem (slice, reshape, slice, reshape on a 4-chip tensor) against torch, at the real 30 s size."""
import os
import sys
import time

os.environ.update(QB_LOCAL_CHUNK="31", QB_LOCAL_MEM_STRIDE="4")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import torch
import ttnn

import qb_local

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.STRICT_INIT)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 1), l1_small_size=65536)
ok = False
try:
    H, N, E = 56, 54912, 128
    vs, period = 2848, 960
    nblk = (N - vs) // period
    torch.manual_seed(0)
    x = torch.randn(1, H, N, E).to(torch.bfloat16)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
    ttnn.synchronize_device(mesh)
    for rep in range(3):
        t0 = time.perf_counter()
        m = qb_local._mem(t, (vs, period, nblk))
        ttnn.synchronize_device(mesh)
        dt = time.perf_counter() - t0
        print(f"memcheck: _mem rep {rep} {dt * 1000:.1f} ms, shape {tuple(m.shape)}", flush=True)
        if rep < 2:
            ttnn.deallocate(m)
    out = ttnn.to_torch(m, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1)).float()
    ref = x[:, :, vs:vs + nblk * period].reshape(1, H, nblk, period, E)[:, :, :, :qb_local.MEM_BLOCK].reshape(1, H, nblk * qb_local.MEM_BLOCK, E).float()
    err = (out - ref).abs().max().item()
    ok = tuple(out.shape) == tuple(ref.shape) and err == 0.0
    print(f"memcheck: out {tuple(out.shape)} ref {tuple(ref.shape)} max abs err {err} -> {'OK' if ok else 'MISMATCH'}", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(0 if ok else 1)

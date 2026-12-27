"""12-20: check qb_fis's split / spread / merge on the 4 chips against host maths, at the real 30 s size, and time spread()."""
import sys
import time

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import torch
import ttnn

import qb_fis

N, LOGICAL, VS, RPF, F = 54784, 54782, 2702, 240, 217
C_CHIP = int(sys.argv[1]) if len(sys.argv) > 1 else 1344
BLOCKS = 7

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, ttnn.FabricReliabilityMode.STRICT_INIT)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(4, 1), l1_small_size=65536)
ok = True
try:
    C = 4 * C_CHIP
    up = lambda t: ttnn.from_torch(t.reshape(1, 1, t.shape[0], C).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3))
    down = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=3)).float()[0, 0]
    for stride in (3, 1, 5, 2):
        g = qb_fis.Geom(N, LOGICAL, VS, RPF, F, stride)
        dev = g.to_device(mesh)
        gen = torch.Generator().manual_seed(stride)
        x = torch.randint(-4, 5, (N, C), generator=gen).float()
        deltas = [torch.randint(-4, 5, (N, C), generator=gen).float() for _ in range(BLOCKS)]
        hidden = up(x)
        t0 = time.perf_counter()
        Z = qb_fis.split(hidden, g, dev)
        ttnn.synchronize_device(mesh)
        t_split = time.perf_counter() - t0
        ttnn.deallocate(hidden)
        t_spread = []
        for l, R in enumerate(deltas):
            r = l % stride
            d = up(R[g.idx[r]])
            Y = ttnn.add(Z[r], d)
            ttnn.deallocate(d)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            qb_fis.spread(Z, r, Y, g, dev)
            ttnn.synchronize_device(mesh)
            t_spread.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out_dev = qb_fis.merge(Z, g, dev)
        ttnn.synchronize_device(mesh)
        t_merge = time.perf_counter() - t0
        out = down(out_dev)
        ttnn.deallocate(out_dev)
        ref = qb_fis.reference(x, deltas, g)
        err = (out - ref).abs()
        good = tuple(out.shape) == tuple(ref.shape) and err.max().item() < 0.5 and err.mean().item() < 0.03
        ok = ok and good
        print(f"fischeck: stride {stride}: anchors {g.A}, leftover {g.L}, short rows {g.Np} of {g.N}; max abs err {err.max().item():.3f}, mean {err.mean().item():.5f} "
              f"(values up to {ref.abs().max().item():.0f}) -> {'OK' if good else 'MISMATCH'}", flush=True)
        print(f"fischeck: stride {stride}: split {t_split * 1000:.0f} ms, merge {t_merge * 1000:.0f} ms, spread per block (ms) {[round(t * 1000) for t in t_spread]}", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
print("FISCHECK", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)

"""Direct check of qb_local's chunked attention against TT's dense attention op, one chip, random q/k/v.
  QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=999 python3 qb_local_test.py
Reports max error and correlation of (chunked vs dense) next to (dense vs a float32 torch reference on sampled rows),
so rounding noise and a real bug can be told apart."""
import os, sys, time
import torch
import ttnn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qb_local as L

text, audio, frames, rpf, H, E = 76, 1150, 102, 256, 14, 128  # 14.4 s teddy shape (27338 rows -> 27360)
vs = text + audio
seq = vs + frames * rpf
n = L._up(seq)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=65536)
try:
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, H, n, E) for _ in range(3))
    k[:, :, seq:] = 0; v[:, :, seq:] = 0; q[:, :, seq:] = 0
    up = lambda t: ttnn.from_torch(t.bfloat16(), layout=ttnn.TILE_LAYOUT, device=mesh, dtype=ttnn.bfloat16)
    tq, tk, tv = up(q), up(k), up(v)
    grid = mesh.compute_with_storage_grid_size()
    cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(grid.x - 1, grid.y), q_chunk_size=256, k_chunk_size=512, exp_approx_mode=False)
    ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False)
    orig = ttnn.transformer.scaled_dot_product_attention
    kw = dict(is_causal=False, program_config=cfg, compute_kernel_config=ck)
    t0 = time.time(); d = orig(tq, tk, tv, **kw); ttnn.synchronize_device(mesh); t_dense = time.time() - t0
    t0 = time.time(); d = orig(tq, tk, tv, **kw); ttnn.synchronize_device(mesh); t_dense = time.time() - t0
    L.install_sdpa()
    L.STATE.update(plan=L._plan(n, vs, rpf, frames), n=n)
    c = ttnn.transformer.scaled_dot_product_attention(tq, tk, tv, **kw); ttnn.synchronize_device(mesh)
    t0 = time.time(); c = ttnn.transformer.scaled_dot_product_attention(tq, tk, tv, **kw); ttnn.synchronize_device(mesh); t_chunk = time.time() - t0
    D = ttnn.to_torch(d).float()[:, :, :seq]; C = ttnn.to_torch(c).float()[:, :, :seq]
    rows = torch.cat([torch.arange(0, 64), torch.randint(vs, seq, (192,))])
    qb, kb, vb = (t.bfloat16().float() for t in (q, k, v))
    att = torch.softmax(qb[:, :, rows] @ kb.transpose(-1, -2) / E ** 0.5, -1) @ vb  # dense reference incl. pad keys like the op
    pcc = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()
    print(f"plan pieces {len(L.STATE['plan'])}, CTX {L.CTX}")
    print(f"chunked vs dense : max err {(C - D).abs().max():.4f}  mean err {(C - D).abs().mean():.5f}  pcc {pcc(C, D):.6f}")
    print(f"dense vs fp32 ref: max err {(D[:, :, rows] - att).abs().max():.4f}  mean err {(D[:, :, rows] - att).abs().mean():.5f}  pcc {pcc(D[:, :, rows], att):.6f}")
    print(f"chunk vs fp32 ref: max err {(C[:, :, rows] - att).abs().max():.4f}  mean err {(C[:, :, rows] - att).abs().mean():.5f}")
    print(f"time dense {t_dense:.3f} s, chunked {t_chunk:.3f} s (one chip, one call)")
finally:
    ttnn.close_mesh_device(mesh)

"""Fast z-buffer depth render of the CAD mesh (drop-in for depth_refine.render_depth on CUDA).

Same rasterisation as depth_refine.render_depth_torch (pixel-centre sampling, edge-function barycentrics in float64,
1/z interpolation, back-face culling, z-min), but:
  * one Triton kernel does the per-pixel work: one program per triangle walks its bounding box and writes with an
    atomic min on the depth's bit pattern (positive float64 orders like int64), instead of materialising every
    (triangle, pixel) pair with repeat_interleave;
  * no host synchronisation inside a render (no data-dependent shapes): only the final copy to the CPU;
  * the projection, culling and bounding boxes are computed inside the same kernel, so a render is 3 launches
    (clear, raster, copy) and needs no CUDA graph.
Depths match render_depth_torch to ~1e-13 mm (FMA contraction can change the last bits; a pixel exactly on a triangle
edge can, rarely, flip). tools/bench_render.py checks this on many real poses."""
import numpy as np
import torch
import triton
import triton.language as tl

import depth_refine as DR


@triton.jit
def _raster_kernel(v_ptr, f_ptr, pose_ptr, zbuf_ptr, flag_ptr, W, H, front, WW, WH, BLOCK: tl.constexpr):
    # flag_ptr: int32[5] = [any vertex z<=1, min u, min v, max u, max v of the kept faces' pixel boxes]
    """one program per face: project its 3 vertices (pose = R row-major 9, t 3, fx, fy, cx, cy, K01, window x0, y0),
    cull, walk the bounding box (clipped to the WW x WH window at x0, y0) in BLOCK-pixel chunks, atomic-min the depth
    bits into zbuf (window-sized, row-major). Full image: window 0, 0, W, H."""
    i = tl.program_id(0)
    r00 = tl.load(pose_ptr + 0); r01 = tl.load(pose_ptr + 1); r02 = tl.load(pose_ptr + 2)
    r10 = tl.load(pose_ptr + 3); r11 = tl.load(pose_ptr + 4); r12 = tl.load(pose_ptr + 5)
    r20 = tl.load(pose_ptr + 6); r21 = tl.load(pose_ptr + 7); r22 = tl.load(pose_ptr + 8)
    t0 = tl.load(pose_ptr + 9); t1 = tl.load(pose_ptr + 10); t2 = tl.load(pose_ptr + 11)
    fx = tl.load(pose_ptr + 12); fy = tl.load(pose_ptr + 13); cx0 = tl.load(pose_ptr + 14); cy0 = tl.load(pose_ptr + 15)
    k01 = tl.load(pose_ptr + 16)
    ox = tl.load(pose_ptr + 17).to(tl.int32)
    oy = tl.load(pose_ptr + 18).to(tl.int32)
    ia = tl.load(f_ptr + i * 3 + 0); ib = tl.load(f_ptr + i * 3 + 1); ic = tl.load(f_ptr + i * 3 + 2)
    # vertex a
    x = tl.load(v_ptr + ia * 3 + 0); y = tl.load(v_ptr + ia * 3 + 1); z = tl.load(v_ptr + ia * 3 + 2)
    pax = x * r00 + y * r01 + z * r02 + t0; pay = x * r10 + y * r11 + z * r12 + t1; za = x * r20 + y * r21 + z * r22 + t2
    x = tl.load(v_ptr + ib * 3 + 0); y = tl.load(v_ptr + ib * 3 + 1); z = tl.load(v_ptr + ib * 3 + 2)
    pbx = x * r00 + y * r01 + z * r02 + t0; pby = x * r10 + y * r11 + z * r12 + t1; zb = x * r20 + y * r21 + z * r22 + t2
    x = tl.load(v_ptr + ic * 3 + 0); y = tl.load(v_ptr + ic * 3 + 1); z = tl.load(v_ptr + ic * 3 + 2)
    pcx = x * r00 + y * r01 + z * r02 + t0; pcy = x * r10 + y * r11 + z * r12 + t1; zc = x * r20 + y * r21 + z * r22 + t2
    if (za <= 1) | (zb <= 1) | (zc <= 1):
        tl.atomic_max(flag_ptr, 1)
    ax = (fx * pax + k01 * pay + cx0 * za) / za; ay = (fy * pay + cy0 * za) / za
    bx = (fx * pbx + k01 * pby + cx0 * zb) / zb; by = (fy * pby + cy0 * zb) / zb
    cx = (fx * pcx + k01 * pcy + cx0 * zc) / zc; cy = (fy * pcy + cy0 * zc) / zc
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    u0 = tl.minimum(tl.maximum(tl.ceil(tl.minimum(tl.minimum(ax, bx), cx)), 0.0), W * 1.0).to(tl.int32)
    u1 = tl.minimum(tl.maximum(tl.floor(tl.maximum(tl.maximum(ax, bx), cx)), -1.0), W - 1.0).to(tl.int32)
    v0 = tl.minimum(tl.maximum(tl.ceil(tl.minimum(tl.minimum(ay, by), cy)), 0.0), H * 1.0).to(tl.int32)
    v1 = tl.minimum(tl.maximum(tl.floor(tl.maximum(tl.maximum(ay, by), cy)), -1.0), H - 1.0).to(tl.int32)
    u0 = tl.maximum(u0, ox); v0 = tl.maximum(v0, oy)
    u1 = tl.minimum(u1, ox + WW - 1); v1 = tl.minimum(v1, oy + WH - 1)
    nu = u1 - u0 + 1
    nv = v1 - v0 + 1
    keep = (nu > 0) & (nv > 0) & (area * front > 0)
    n = tl.where(keep, nu * nv, 0)
    if n > 0:
        tl.atomic_min(flag_ptr + 1, u0)
        tl.atomic_min(flag_ptr + 2, v0)
        tl.atomic_max(flag_ptr + 3, u1)
        tl.atomic_max(flag_ptr + 4, v1)
    good = tl.abs(area) > 1e-12
    area = tl.where(good, area, 1.0)
    for s in range(0, n, BLOCK):
        idx = s + tl.arange(0, BLOCK)
        m = idx < n
        pxi = u0 + idx % nu
        pyi = v0 + idx // nu
        px = pxi.to(tl.float64)
        py = pyi.to(tl.float64)
        w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
        w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
        w2 = 1 - w0 - w1
        inside = m & good & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        zi = 1.0 / (w0 / za + w1 / zb + w2 / zc)
        bits = zi.to(tl.int64, bitcast=True)
        tl.atomic_min(zbuf_ptr + ((pyi - oy) * WW + (pxi - ox)), bits, mask=inside)


_INF_BITS = int(np.array([np.inf]).view(np.int64)[0])


class FastRenderer:
    def __init__(self, dev, graphs=True, block=32, warps=1):
        self.dev, self.graphs, self.block, self.warps = torch.device(dev), graphs, block, warps
        self.meshes, self.cache = {}, {}

    def _mesh(self, mesh):
        k = id(mesh)
        if k not in self.meshes or self.meshes[k][0] is not mesh:
            v = torch.as_tensor(np.ascontiguousarray(mesh[0]), dtype=torch.float64, device=self.dev).contiguous()
            f = torch.as_tensor(np.ascontiguousarray(mesh[1]), dtype=torch.int64, device=self.dev).contiguous()
            a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            n = torch.linalg.cross(b - a, c - a, dim=1)
            front = 1.0 if float((n[:, 2] < 0).float().mean()) >= 0.5 else -1.0   # same rule as depth_refine._mesh_t
            self.meshes[k] = (mesh, v, f, front)
        return self.meshes[k][1:]

    def render(self, R, t, K, mesh, W=480, H=270):
        v, f, front = self._mesh(mesh)
        K = np.asarray(K, np.float64); R = np.asarray(R, np.float64)
        pose = np.concatenate([R.reshape(9), np.asarray(t, np.float64).reshape(3), [K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1], 0.0, 0.0]])
        key = (W, H)
        if key not in self.cache:
            self.cache[key] = (torch.empty(H * W, dtype=torch.int64, device=self.dev),
                               torch.tensor([0, W, H, -1, -1], dtype=torch.int32, device=self.dev),
                               torch.tensor([0, W, H, -1, -1], dtype=torch.int32, device=self.dev),
                               torch.empty(19, dtype=torch.float64, pin_memory=True), torch.empty(19, dtype=torch.float64, device=self.dev))
        zbuf, flag, flag0, pose_h, pose_d = self.cache[key]
        pose_h.numpy()[:] = pose
        pose_d.copy_(pose_h, non_blocking=True)
        zbuf.fill_(_INF_BITS); flag.copy_(flag0)
        _raster_kernel[(f.shape[0],)](v, f, pose_d, zbuf, flag, W, H, front, W, H, BLOCK=self.block, num_warps=self.warps)
        behind, u0, v0, u1, v1 = flag.tolist()                # one sync
        out = np.zeros((H, W))
        if behind or u1 < u0 or v1 < v0:                      # a vertex at z <= 1 mm (same as the reference: all zeros) / empty
            return out
        crop = zbuf.view(H, W)[v0:v1 + 1, u0:u1 + 1].cpu().numpy().view(np.float64)   # only the silhouette's box
        crop = np.where(np.isfinite(crop), crop, 0.0)
        out[v0:v1 + 1, u0:u1 + 1] = crop
        return out


_RENDERERS = {}          # device index -> FastRenderer (one per GPU; picked by the calling thread's current device)
_ORIG = [None]


def install(est, graphs=True):
    """route depth_refine.render_depth (used by refine_peak and SmmtPose._verify_feats) through a FastRenderer on the
    current CUDA device. Several estimators on different GPUs (threads) are fine: each call uses the renderer of
    torch.cuda.current_device(), and accelerate() makes est.run() switch to the estimator's device."""
    import threading
    if est.dev.type != "cuda":
        return
    di = est.dev.index if est.dev.index is not None else torch.cuda.current_device()
    if di not in _RENDERERS:
        _RENDERERS[di] = (FastRenderer(torch.device("cuda", di), graphs=graphs), threading.Lock())
    if _ORIG[0] is None:
        _ORIG[0] = orig = DR.render_depth

        def render_depth(R, t, K, mesh, W=480, H=270, backend=None):
            if backend not in (None, "auto", "torch"):
                return orig(R, t, K, mesh, W, H, backend)
            r, lock = _RENDERERS.get(torch.cuda.current_device()) or next(iter(_RENDERERS.values()))
            with lock:
                return r.render(R, t, K, mesh, W, H)
        render_depth._orig = orig
        DR.render_depth = render_depth
    est._fast_renderer = _RENDERERS[di][0]

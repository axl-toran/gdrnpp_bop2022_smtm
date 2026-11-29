"""Batched z-buffer render: many (mesh, pose, window) jobs in ONE kernel launch and ONE copy to the CPU.
Same rasterisation as the package's render_fast._raster_kernel (pixel-centre sampling, float64 edge functions, 1/z
interpolation, back-face culling, atomic z-min); only the indexing differs: program (face i, job j). Each job renders
into its own window (ox, oy, w, h) of the full image, so a crop costs the same as the package's windowed render.
   BatchRenderer("cuda:0").render([(mesh, R, t, (ox, oy, w, h)), ...], K, W, H) -> [float32 (h, w) depth, 0 = empty]"""
import numpy as np, torch, triton, triton.language as tl


@triton.jit
def _raster_batch(v_ptr, f_ptr, job_ptr, jobi_ptr, zbuf_ptr, flag_ptr, W, H, BLOCK: tl.constexpr):
    # job_ptr: float64[J, 20] = R (9), t (3), fx, fy, cx, cy, k01, front, 0, 0
    # jobi_ptr: int64[J, 8] = face start, n faces, window x0, y0, w, h, zbuf offset, unused
    i = tl.program_id(0); j = tl.program_id(1)
    fs = tl.load(jobi_ptr + j * 8 + 0); nf = tl.load(jobi_ptr + j * 8 + 1)
    if i < nf:
        ox = tl.load(jobi_ptr + j * 8 + 2).to(tl.int32); oy = tl.load(jobi_ptr + j * 8 + 3).to(tl.int32)
        WW = tl.load(jobi_ptr + j * 8 + 4).to(tl.int32); WH = tl.load(jobi_ptr + j * 8 + 5).to(tl.int32)
        zoff = tl.load(jobi_ptr + j * 8 + 6)
        p = job_ptr + j * 20
        r00 = tl.load(p + 0); r01 = tl.load(p + 1); r02 = tl.load(p + 2)
        r10 = tl.load(p + 3); r11 = tl.load(p + 4); r12 = tl.load(p + 5)
        r20 = tl.load(p + 6); r21 = tl.load(p + 7); r22 = tl.load(p + 8)
        t0 = tl.load(p + 9); t1 = tl.load(p + 10); t2 = tl.load(p + 11)
        fx = tl.load(p + 12); fy = tl.load(p + 13); cx0 = tl.load(p + 14); cy0 = tl.load(p + 15); k01 = tl.load(p + 16)
        front = tl.load(p + 17)
        fi = fs + i
        ia = tl.load(f_ptr + fi * 3 + 0); ib = tl.load(f_ptr + fi * 3 + 1); ic = tl.load(f_ptr + fi * 3 + 2)
        x = tl.load(v_ptr + ia * 3 + 0); y = tl.load(v_ptr + ia * 3 + 1); z = tl.load(v_ptr + ia * 3 + 2)
        pax = x * r00 + y * r01 + z * r02 + t0; pay = x * r10 + y * r11 + z * r12 + t1; za = x * r20 + y * r21 + z * r22 + t2
        x = tl.load(v_ptr + ib * 3 + 0); y = tl.load(v_ptr + ib * 3 + 1); z = tl.load(v_ptr + ib * 3 + 2)
        pbx = x * r00 + y * r01 + z * r02 + t0; pby = x * r10 + y * r11 + z * r12 + t1; zb = x * r20 + y * r21 + z * r22 + t2
        x = tl.load(v_ptr + ic * 3 + 0); y = tl.load(v_ptr + ic * 3 + 1); z = tl.load(v_ptr + ic * 3 + 2)
        pcx = x * r00 + y * r01 + z * r02 + t0; pcy = x * r10 + y * r11 + z * r12 + t1; zc = x * r20 + y * r21 + z * r22 + t2
        if (za <= 1) | (zb <= 1) | (zc <= 1):
            tl.atomic_max(flag_ptr + j, 1)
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
            tl.atomic_min(zbuf_ptr + zoff + ((pyi - oy) * WW + (pxi - ox)), bits, mask=inside)


_INF_BITS = int(np.array([np.inf]).view(np.int64)[0])


class BatchRenderer:
    def __init__(s, dev="cuda:0", block=32, warps=1):
        s.dev, s.block, s.warps = torch.device(dev), block, warps
        s.meshes = {}      # id(mesh) -> (mesh, face start, n faces, front)
        s.v = torch.zeros((0, 3), dtype=torch.float64, device=s.dev); s.f = torch.zeros((0, 3), dtype=torch.int64, device=s.dev)

    def _mesh(s, mesh):
        k = id(mesh)
        if k not in s.meshes or s.meshes[k][0] is not mesh:     # append to one shared vertex/face buffer
            v = torch.as_tensor(np.ascontiguousarray(mesh[0]), dtype=torch.float64, device=s.dev)
            f = torch.as_tensor(np.ascontiguousarray(mesh[1]), dtype=torch.int64, device=s.dev)
            a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            front = 1.0 if float((torch.linalg.cross(b - a, c - a, dim=1)[:, 2] < 0).float().mean()) >= 0.5 else -1.0  # = render_fast
            fs = s.f.shape[0]
            s.f = torch.cat([s.f, f + s.v.shape[0]]).contiguous(); s.v = torch.cat([s.v, v]).contiguous()
            s.meshes[k] = (mesh, fs, f.shape[0], front)
        return s.meshes[k][1:]

    def render_gpu(s, jobs, K, W, H):
        """same jobs, but every window must have the same (w, h): -> float64 GPU tensor (J, h, w), 0 = nothing; no host
        copy and no sync (the behind-camera flag is applied on the GPU)."""
        K = np.asarray(K, np.float64); J = len(jobs); w, h = jobs[0][3][2], jobs[0][3][3]
        jf = np.zeros((J, 20)); ji = np.zeros((J, 8), np.int64); maxf = 0
        for j, (mesh, R, t, (ox, oy, w_, h_)) in enumerate(jobs):
            assert (w_, h_) == (w, h)
            fs, nf, front = s._mesh(mesh)
            jf[j, :9] = np.asarray(R, np.float64).reshape(9); jf[j, 9:12] = np.asarray(t, np.float64).reshape(3)
            jf[j, 12:17] = K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1]; jf[j, 17] = front
            ji[j] = fs, nf, ox, oy, w, h, j * w * h, 0; maxf = max(maxf, nf)
        jf_d = torch.as_tensor(jf).to(s.dev, non_blocking=True); ji_d = torch.as_tensor(ji).to(s.dev, non_blocking=True)
        zbuf = torch.full((J * w * h,), _INF_BITS, dtype=torch.int64, device=s.dev); flag = torch.zeros(J, dtype=torch.int32, device=s.dev)
        _raster_batch[(maxf, J)](s.v, s.f, jf_d, ji_d, zbuf, flag, W, H, BLOCK=s.block, num_warps=s.warps)
        z = zbuf.view(torch.float64).view(J, h, w)
        return torch.where(torch.isfinite(z) & (flag == 0)[:, None, None], z, torch.zeros_like(z))

    def render(s, jobs, K, W, H):
        """jobs: [(mesh, R, t, (ox, oy, w, h))] -> list of float32 (h, w) depth crops (0 = nothing). A job with a vertex at
        z <= 1 mm returns all zeros (same rule as the package)."""
        if not jobs: return []
        K = np.asarray(K, np.float64); J = len(jobs)
        jf = np.zeros((J, 20)); ji = np.zeros((J, 8), np.int64); zoff = 0; maxf = 0
        for j, (mesh, R, t, (ox, oy, w, h)) in enumerate(jobs):
            fs, nf, front = s._mesh(mesh)
            jf[j, :9] = np.asarray(R, np.float64).reshape(9); jf[j, 9:12] = np.asarray(t, np.float64).reshape(3)
            jf[j, 12:17] = K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1]; jf[j, 17] = front
            ji[j] = fs, nf, ox, oy, w, h, zoff, 0; zoff += w * h; maxf = max(maxf, nf)
        jf_d = torch.as_tensor(jf, device=s.dev); ji_d = torch.as_tensor(ji, device=s.dev)
        zbuf = torch.full((zoff,), _INF_BITS, dtype=torch.int64, device=s.dev); flag = torch.zeros(J, dtype=torch.int32, device=s.dev)
        _raster_batch[(maxf, J)](s.v, s.f, jf_d, ji_d, zbuf, flag, W, H, BLOCK=s.block, num_warps=s.warps)
        z = zbuf.view(torch.float64); z = torch.where(torch.isfinite(z), z, torch.zeros_like(z)).float().cpu().numpy()   # one copy
        fl = flag.cpu().numpy(); out = []
        for j, (_, _, _, (ox, oy, w, h)) in enumerate(jobs):
            zj = z[ji[j, 6]:ji[j, 6] + w * h].reshape(h, w)
            out.append(np.zeros_like(zj) if fl[j] else zj)
        return out

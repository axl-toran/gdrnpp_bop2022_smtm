"""GPU version of refine6d.refine_batch: same maths (damped Gauss-Newton, depth point-to-plane + colour-edge chamfer,
covered-pixel mask, accept check), but all parts of a frame are processed as one tensor batch on the GPU:
  * renders stay on the GPU (BatchRenderer.render_gpu, one launch per iteration for all parts);
  * depth is uploaded once per frame; the colour edge map (Canny + distance + gradient) is computed ONCE per frame on
    the CPU over the region all parts cover, then uploaded;
  * per pixel work (erode, normals, residuals, rows) and the 6x6 normal equations are reduced on the GPU; only
    (J, 6, 6) + (J, 6) numbers come back per iteration; the 6x6 solve + damping runs on the CPU (tiny).
All parts share one window size (the largest padded box), so every step is one batched op whatever the number of parts.
   refine_batch_gpu(parts, bgr, dmm, K, renderer, iters=2, stride=3) -> ([(R, t, accepted)], launches)"""
import numpy as np, cv2, torch
import torch.nn.functional as F


def _skew(w): return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def rv2R(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3) + _skew(w)
    k = _skew(w / th); return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k
def R2rv(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / 2 if th < 1e-6 else v * th / (2 * np.sin(th))


def _erode3(m):   # cv2.erode 3x3, default border (outside = 1)
    return ~(F.max_pool2d((~m)[:, None].double(), 3, 1, 1)[:, 0] > 0)
def _dilate(m, k):
    return F.max_pool2d(m[:, None].double(), k, 1, k // 2)[:, 0] > 0


def _scores_t(Zc, D, DT):
    S = Zc > 0; m = S & (D > 0); e = S & ~_erode3(S)
    ns = S.sum((1, 2)).double(); nm = m.sum((1, 2)).double(); ne = e.sum((1, 2)).double()
    fit = ((torch.abs(D - Zc) < 2.5) & m).sum((1, 2)).double() / nm.clamp(min=1)
    ed = (torch.clamp(DT, max=8) * e).sum((1, 2)).double() / ne.clamp(min=1)
    return torch.stack([fit, ed, nm / ns.clamp(min=1), ns], 1)


def _normal_eq_t(Zc, T, D, DT, GX, GY, U, V, OC, OCd, grid, fx: float, fy: float, wd: float, lam_e: float, gate: float):
    """per-pixel rows of refine6d._gn_step for all parts at once, reduced to (J, 36 AtA + 6 Atb + 1 n_sil)"""
    n = Zc.shape[0]
    S = Zc > 0; inner = _erode3(S); edge = S & ~inner
    inner = inner & ~OC; edge = edge & ~OCd
    sel = inner & grid & (D > 0) & (torch.abs(D - Zc) < gate)
    zp = F.pad(Zc[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    zx = (zp[:, 1:-1, 2:] - zp[:, 1:-1, :-2]) * 0.5; zy = (zp[:, 2:, 1:-1] - zp[:, :-2, 1:-1]) * 0.5
    Px = torch.stack([Zc / fx + U * zx, V * zx, zx], -1); Py = torch.stack([U * zy, Zc / fy + V * zy, zy], -1)
    N = torch.linalg.cross(Px, Py); N = N / (N.norm(dim=-1, keepdim=True) + 1e-9)
    X = torch.stack([U * Zc, V * Zc, Zc], -1); r_d = ((torch.stack([U * D, V * D, D], -1) - X) * N).sum(-1)
    Tt = T[:, None, None, :]
    A = torch.cat([torch.linalg.cross(X - Tt, N) / 50.0, N], -1) * (wd * sel)[..., None]          # (J,wh,ww,6)
    b = wd * r_d * sel
    es = edge & (DT < 6)                                                                         # edge rows
    ne = es.sum((1, 2)); es = es & (ne > 20)[:, None, None]
    zc = Zc.clamp(min=1e-6)
    a = torch.stack([GX * fx / zc, GY * fy / zc, -(GX * fx * U + GY * fy * V) / zc], -1)
    wt = (lam_e * Zc / fx) * es
    Ae = torch.cat([torch.linalg.cross(X - Tt, a) / 50.0, a], -1) * wt[..., None]; be = -wt * DT
    A = torch.cat([A.reshape(n, -1, 6), Ae.reshape(n, -1, 6)], 1).double(); b = torch.cat([b.reshape(n, -1), be.reshape(n, -1)], 1).double()
    AtA = (A[..., :, None] * A[..., None, :]).sum(1); Atb = (A * b[..., None]).sum(1)   # not einsum: batched fp64 GEMM is ~14 ms here
    return torch.cat([AtA.reshape(n, 36), Atb, S.sum((1, 2))[:, None].double()], 1)


_SCORES, _NEQ = _scores_t, _normal_eq_t
def use_compile(on=True):
    """fuse the ~300 small per-pixel ops into a few kernels (launch overhead dominated). First call per new shape class
    compiles (seconds); dynamic shapes avoid recompiling for every window size."""
    global _SCORES, _NEQ
    if on:
        try:                                   # mmcv leaves a stray torch.ops entry that crashes torch.compile (package fix)
            from smmt_pose.fast import fix_torch_compile; fix_torch_compile()
        except ImportError: pass
        _SCORES = torch.compile(_scores_t, dynamic=True); _NEQ = torch.compile(_normal_eq_t, dynamic=True)
    else:
        _SCORES, _NEQ = _scores_t, _normal_eq_t


def refine_batch_gpu(parts, bgr, dmm, K, renderer, iters=2, stride=3, lam_e=2.0, damp=0.05, gate=3.0, occlusion=True, pad=12, dtype=torch.float32):
    """per-pixel maths in dtype (fp32: consumer GPUs run fp64 at 1/64 speed); the 6x6 sums are accumulated in fp64"""
    n = len(parts)
    if not n: return [], 0
    dev = renderer.dev; H, W = dmm.shape; K = np.asarray(K, np.float64); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # ---- windows: the padded box of each part (as refine6d.edge_maps), all enlarged to the largest size
    bx = []
    for p in parts:
        x0, y0, x1, y1 = [int(v) for v in p["box"]]; x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0); x1, y1 = min(x1 + pad, W), min(y1 + pad, H)
        bx.append((x0, y0, x1, y1))
    ww = max(b[2] - b[0] for b in bx); wh = max(b[3] - b[1] for b in bx)
    win = [(b[0], b[1], ww, wh) for b in bx]
    # ---- edge map once over the union of the windows (clipped to the image), on a padded canvas
    ux0, uy0 = min(b[0] for b in bx), min(b[1] for b in bx); ux1, uy1 = max(b[0] + ww for b in bx), max(b[1] + wh for b in bx)
    cx1, cy1 = min(ux1, W), min(uy1, H)
    g = cv2.cvtColor(bgr[uy0:cy1, ux0:cx1], cv2.COLOR_BGR2GRAY); e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 30, 90)
    dt = cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)
    CAN = np.zeros((4, uy1 - uy0, ux1 - ux0), np.float32); CAN[0] = 99.0                     # dt, gx, gy, depth (pad: far edge, no depth)
    CAN[0, :cy1 - uy0, :cx1 - ux0] = dt
    CAN[1, :cy1 - uy0, :cx1 - ux0] = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=3) / 8
    CAN[2, :cy1 - uy0, :cx1 - ux0] = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=3) / 8
    CAN[3, :cy1 - uy0, :cx1 - ux0] = dmm[uy0:cy1, ux0:cx1]
    CANt = torch.from_numpy(CAN).to(dev, non_blocking=True).to(dtype)
    C = torch.stack([CANt[:, y - uy0:y - uy0 + wh, x - ux0:x - ux0 + ww] for x, y, _, _ in win], 1)   # (4, J, wh, ww)
    DT, GX, GY, D = C[0], C[1], C[2], C[3]
    xs = torch.arange(ww, device=dev, dtype=torch.float64); ys = torch.arange(wh, device=dev, dtype=torch.float64)   # coordinates in fp64, then cast
    U = ((xs[None, None, :] + torch.tensor([w_[0] for w_ in win], device=dev, dtype=torch.float64)[:, None, None]) - cx) / fx   # (J,1,ww)
    V = ((ys[None, :, None] + torch.tensor([w_[1] for w_ in win], device=dev, dtype=torch.float64)[:, None, None]) - cy) / fy   # (J,wh,1)
    U = U.to(dtype).expand(n, wh, ww); V = V.to(dtype).expand(n, wh, ww)
    grid = torch.zeros((wh, ww), dtype=torch.bool, device=dev); grid[::stride, ::stride] = True
    # ---- launch 1: every part at its start pose + overlapping neighbours in its window (covered-pixel mask)
    def ov(a, b): return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    nj = [(i, j) for i in range(n) for j in range(n) if occlusion and j != i and ov(parts[i]["box"], parts[j]["box"])]
    jobs = [(p["mesh"], p["R"], p["t"], win[i]) for i, p in enumerate(parts)] + [(parts[j]["mesh"], parts[j]["R"], parts[j]["t"], win[i]) for i, j in nj]
    Z = renderer.render_gpu(jobs, K, W, H).to(dtype); launches = 1
    Z0 = Z[:n]; OC = torch.zeros((n, wh, ww), dtype=torch.bool, device=dev)
    for k, (i, j) in enumerate(nj):
        zj = Z[n + k]; OC[i] |= (zj > 0) & ((Z0[i] == 0) | (zj < Z0[i]))
    OCd = _dilate(OC, 5)

    def scores(Zc):   # = refine6d.fit_scores per part -> (J, 3) on the CPU
        out = _SCORES(Zc, D, DT).cpu().numpy()
        out[out[:, 3] < 50, :3] = (0.0, 9.0, 0.0); return out[:, :3]

    def normal_eq(Zc, T):   # (J,6,6), (J,6), n_sil  for the current renders Zc at translations T (J,3)
        out = _NEQ(Zc, T, D, DT, GX, GY, U, V, OC, OCd, grid, float(fx), float(fy), stride / 3.0, float(lam_e), float(gate)).cpu().numpy()   # one sync
        return out[:, :36].reshape(n, 6, 6), out[:, 36:42], out[:, 42]

    f0 = scores(Z0)
    R0 = [np.asarray(p["R"], np.float64) for p in parts]; t0 = [np.asarray(p["t"], np.float64) for p in parts]
    R = [r.copy() for r in R0]; t = [v.copy() for v in t0]; ok = np.ones(n, bool); done = np.zeros(n, bool)
    Zc = Z0.clone()
    for it in range(iters):
        act = ok & ~done
        if not act.any(): break
        if it > 0:
            Zc = renderer.render_gpu([(parts[i]["mesh"], R[i], t[i], win[i]) for i in range(n)], K, W, H).to(dtype); launches += 1
        AtA, Atb, nsil = normal_eq(Zc, torch.as_tensor(np.stack(t), device=dev, dtype=dtype))
        for i in np.nonzero(act)[0]:
            if nsil[i] < 200: ok[i] = False; R[i], t[i] = R0[i].copy(), t0[i].copy(); continue
            lam = damp ** 2 * np.trace(AtA[i]) / 6
            dev_ = np.r_[R2rv(R[i] @ R0[i].T) * 50.0, t[i] - t0[i]]
            try:   # no usable samples (e.g. every pixel covered by a part in front) -> AtA = 0, singular
                if not np.isfinite(AtA[i]).all() or np.trace(AtA[i]) < 1e-9: raise np.linalg.LinAlgError
                x = np.linalg.solve(AtA[i] + lam * np.eye(6), Atb[i] - lam * dev_); x[:3] /= 50.0
            except np.linalg.LinAlgError:
                ok[i] = False; R[i], t[i] = R0[i].copy(), t0[i].copy(); continue
            R[i] = rv2R(x[:3]) @ R[i]; t[i] = t[i] + x[3:]
            done[i] = np.linalg.norm(x[:3]) < 2e-4 and np.linalg.norm(x[3:]) < 0.02
    out = [(p["R"], p["t"], False) for p in parts]
    if ok.any():
        Zf = renderer.render_gpu([(parts[i]["mesh"], R[i], t[i], win[i]) for i in range(n)], K, W, H).to(dtype); launches += 1
        f1 = scores(Zf)
        for i in np.nonzero(ok)[0]:
            if f1[i][0] >= f0[i][0] - 0.005 and f1[i][1] <= f0[i][1] + 0.05: out[i] = (R[i], t[i], True)
    return out, launches


def warmup(renderer, mesh, K, W, H, verbose=True):
    """compile ahead of the live loop: synthetic part at 110 mm, windows of two sizes, 1 / 2 / 3 parts (size-1 batch is
    a separate graph). Returns seconds spent."""
    import time
    t0 = time.time(); K = np.asarray(K, np.float64)
    R = np.diag([1.0, -1.0, -1.0]); t = np.array([0.0, 0.0, 110.0])
    z = renderer.render_gpu([(mesh, R, t, (0, 0, W, H))], K, W, H)[0].float().cpu().numpy()
    ys, xs = np.nonzero(z > 0)
    box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else [W / 3, H / 3, W / 2, H / 2]
    bgr = np.full((H, W, 3), 60, np.uint8); bgr[z > 0] = 200
    for grow in (0, 30):
        b = [box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow]
        for n in (1, 2, 3):
            refine_batch_gpu([dict(mesh=mesh, R=R, t=t, box=b)] * n, bgr, z.astype(np.float32), K, renderer, occlusion=False)
    if verbose: print(f"refine6d GPU warm-up (torch.compile): {time.time() - t0:.1f} s")
    return time.time() - t0

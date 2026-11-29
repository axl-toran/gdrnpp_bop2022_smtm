"""D405 depth refinement of an RGB (GDRN + PnP) pose -- "peak" mode.

Copied verbatim from gdrnpp_bop2022/core/gdrn_modeling/tools/smmt/smmt_14_depth_refine.py (render_depth_torch,
render_depth_numpy, _peak, refine_peak); only the mesh loader is new. All units: mm.

refine_peak(R, t_mm, K, depth_mm, mesh) renders the CAD depth at the RGB pose, takes the depth-residual peak nearest
the RGB depth (band width from the D405 noise model, so a blocker in front cannot drag it) and shifts the part along
its viewing ray. Rotation is never changed. Returns (R, t_mm, info); info["ok"] False -> the RGB pose is kept.

depth_mm must already include the D405 scale correction (x1.01626 for the rig camera, see settings.yaml).
"""
import numpy as np


def load_ply_mesh(path):
    """(verts float64 mm, faces int64) from a BOP-style ascii/binary PLY"""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gdrnpp"))
    from lib.pysixd import inout
    m = inout.load_ply(path, vertex_scale=1.0)
    return m["pts"].astype(np.float64), m["faces"].astype(np.int64)


_TORCH = [None]
_MESH_CACHE = {}


def _torch():
    global _TORCH
    if _TORCH[0] is None:
        try:
            import torch  # already a hard dependency of the pose net; CPU only unless asked
            _TORCH[0] = torch
        except Exception:  # noqa: BLE001
            _TORCH[0] = False
    return _TORCH[0]


def _mesh_t(mesh, th, dev):
    """cache verts/faces/normal-sign as torch tensors; `front` is the image-space winding sign of the outward faces"""
    key = (id(mesh), str(dev))
    c = _MESH_CACHE.get(key)
    if c is None or c[0] is not mesh:
        # float64: with float32 the projected pixel centres drift by ~1e-4 px, which flips the barycentric test on a
        # silhouette pixel now and then and lets a far triangle win there (max |dz| vs the numpy reference 19 mm ->
        # 5 mm, and exactly 0 on the male); the extra 0.4 ms buys bit-identical depths on the common poses
        v = th.as_tensor(np.asarray(mesh[0]), dtype=th.float64, device=dev)
        f = th.as_tensor(np.asarray(mesh[1]), dtype=th.int64, device=dev)
        # winding of the outward faces: one consistent sign for a closed mesh; pick the majority so an
        # inconsistently-wound or open mesh degrades gracefully instead of losing half its surface
        a = v[f[:, 0]]; b = v[f[:, 1]]; c3 = v[f[:, 2]]
        n = th.linalg.cross(b - a, c3 - a, dim=1)
        front = 1.0 if float((n[:, 2] < 0).float().mean()) >= 0.5 else -1.0
        c = (mesh, v, f, front)
        _MESH_CACHE[key] = c
    return c[1], c[2], c[3]


def render_depth_torch(R, t, K, mesh, W=480, H=270, cull=True, device="cpu"):
    """same output as render_depth() but vectorised with torch (CPU by default, multi-threaded, ~10x faster).

    Differences from the numpy path: back-face culling (a closed mesh's rear surface can never win the z-buffer)
    and no 20k-triangle chunking. Rasterisation itself is unchanged: pixel-centre sampling, 1/z interpolation,
    z-min, float64 throughout, so depths agree bit-for-bit except on ~0.5 silhouette pixel per pose.
    """
    th = _torch()
    if th is False:
        return render_depth(R, t, K, mesh, W, H)
    v, f, front = _mesh_t(mesh, th, device)
    Rt = th.as_tensor(R, dtype=th.float64, device=device)
    tt = th.as_tensor(t, dtype=th.float64, device=device)
    Kt = th.as_tensor(K, dtype=th.float64, device=device)
    P = v @ Rt.T + tt
    z = P[:, 2]
    if bool((z <= 1).any()):
        return np.zeros((H, W))
    uv = (P @ Kt.T)[:, :2] / z[:, None]
    tri, tz = uv[f], z[f]
    a2 = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) \
        - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
    u0 = th.clamp(th.ceil(tri[..., 0].min(1).values), 0, W).long()
    u1 = th.clamp(th.floor(tri[..., 0].max(1).values), -1, W - 1).long()
    v0 = th.clamp(th.ceil(tri[..., 1].min(1).values), 0, H).long()
    v1 = th.clamp(th.floor(tri[..., 1].max(1).values), -1, H - 1).long()
    nu, nv = u1 - u0 + 1, v1 - v0 + 1
    keep = (nu > 0) & (nv > 0)
    if cull:
        keep = keep & (a2 * front > 0)
    tri, tz, u0, v0, nu, nv, a2 = tri[keep], tz[keep], u0[keep], v0[keep], nu[keep], nv[keep], a2[keep]
    c = nu * nv
    ti = th.repeat_interleave(th.arange(len(c), device=device), c)
    loc = th.arange(int(c.sum()), device=device) - th.repeat_interleave(th.cumsum(c, 0) - c, c)
    px = u0[ti] + loc % nu[ti]
    py = v0[ti] + loc // nu[ti]
    a, b, cc = tri[ti, 0], tri[ti, 1], tri[ti, 2]
    area = a2[ti]
    good = area.abs() > 1e-12
    area = th.where(good, area, th.ones_like(area))
    w0 = ((b[:, 0] - px) * (cc[:, 1] - py) - (b[:, 1] - py) * (cc[:, 0] - px)) / area
    w1 = ((cc[:, 0] - px) * (a[:, 1] - py) - (cc[:, 1] - py) * (a[:, 0] - px)) / area
    w2 = 1 - w0 - w1
    inside = good & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    zt = tz[ti]
    zi = 1.0 / (w0 / zt[:, 0] + w1 / zt[:, 1] + w2 / zt[:, 2])
    zb = th.full((H * W,), float("inf"), dtype=th.float64, device=device)
    zb.scatter_reduce_(0, (py * W + px)[inside], zi[inside], reduce="amin")
    out = zb.reshape(H, W).cpu().numpy().astype(np.float64)
    out[~np.isfinite(out)] = 0.0
    return out


def render_depth_numpy(R, t, K, mesh, W=480, H=270):
    """reference implementation (pure numpy); kept for cross-checking render_depth_torch"""
    v, f = mesh
    P = v @ R.T + t
    z = P[:, 2]
    if (z <= 1).any():
        return np.zeros((H, W))
    uv = (P @ K.T)[:, :2] / z[:, None]
    tri, tz = uv[f], z[f]
    u0 = np.clip(np.ceil(tri[..., 0].min(1)), 0, W).astype(np.int64)
    u1 = np.clip(np.floor(tri[..., 0].max(1)), -1, W - 1).astype(np.int64)
    v0 = np.clip(np.ceil(tri[..., 1].min(1)), 0, H).astype(np.int64)
    v1 = np.clip(np.floor(tri[..., 1].max(1)), -1, H - 1).astype(np.int64)
    nu, nv = u1 - u0 + 1, v1 - v0 + 1
    ok = (nu > 0) & (nv > 0)
    tri, tz, u0, v0, nu, nv = tri[ok], tz[ok], u0[ok], v0[ok], nu[ok], nv[ok]
    zbuf = np.full(H * W, np.inf)
    cnt = nu * nv
    for lo in range(0, len(cnt), 20000):
        sl = slice(lo, lo + 20000)
        c = cnt[sl]
        ti = np.repeat(np.arange(len(c)), c)
        loc = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        px = u0[sl][ti] + loc % nu[sl][ti]
        py = v0[sl][ti] + loc // nu[sl][ti]
        a, b, cc = tri[sl][ti, 0], tri[sl][ti, 1], tri[sl][ti, 2]
        area = (b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])
        good = np.abs(area) > 1e-12
        area = np.where(good, area, 1.0)
        w0 = ((b[:, 0] - px) * (cc[:, 1] - py) - (b[:, 1] - py) * (cc[:, 0] - px)) / area
        w1 = ((cc[:, 0] - px) * (a[:, 1] - py) - (cc[:, 1] - py) * (a[:, 0] - px)) / area
        w2 = 1 - w0 - w1
        inside = good & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        zt = tz[sl][ti]
        zi = 1.0 / (w0 / zt[:, 0] + w1 / zt[:, 1] + w2 / zt[:, 2])
        idx = py * W + px
        np.minimum.at(zbuf, idx[inside], zi[inside])
    zbuf[~np.isfinite(zbuf)] = 0
    return zbuf.reshape(H, W)


# default rasteriser: "torch" (CPU, ~10x faster, numerically identical) unless the env has no torch
RENDER_BACKEND = "auto"
# device for the torch raster. "cuda" is 3.4x (1 obj) / 5.7x (10 obj) faster than the CPU and bit-identical
# (max |dz| 3e-13 mm, 0 pixel disagreements over 50 real poses), but needs a GPU box; falls back to CPU.
RENDER_DEVICE = "cpu"


def render_depth(R, t, K, mesh, W=480, H=270, backend=None):
    """z-buffer depth (mm, 0 = background) of the mesh at pose (R, t mm); pixel-centre sampling, 1/z interpolation"""
    b = backend or RENDER_BACKEND
    if b == "auto":
        b = "torch" if _torch() else "numpy"
    if b == "numpy":
        return render_depth_numpy(R, t, K, mesh, W, H)
    dev = "cuda" if (RENDER_DEVICE == "cuda" and _torch() and _torch().cuda.is_available()) else "cpu"
    return render_depth_torch(R, t, K, mesh, W, H, cull=(b != "torch_nocull"), device=dev)


def backproject(K, us, vs, z):
    return np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)


def _inliers(zr, zo, gate, win=10.0):
    """pixels where both depths exist and the measured depth is within gate mm of the render after a common shift.
    The shift is the median of the residuals within +-win mm only: after the first (coarse) step the part is near,
    and a blocker in front (often most of the silhouette) must not pull the median onto itself."""
    m = (zr > 0) & (zo > 0)
    if m.sum() < 20:
        return m & False, 0.0
    r = zo[m] - zr[m]
    rw = r[np.abs(r) < win]
    if len(rw) < 20:
        return m & False, 0.0
    med = np.median(rw)
    mad = 1.4826 * np.median(np.abs(rw - med)) + 0.3
    keep = np.abs(r - med) < max(gate, 2.5 * mad)
    out = np.zeros_like(m)
    out[m] = keep
    return out, med


def _peak(r, z_mm, prior_c=0.0, prior_sd=5.0, span=25.0):
    """depth-residual peak that is the part: the band position with the most pixels, weighted by how plausible that
    RGB depth error is (Gaussian prior around prior_c). The band width comes from the D405 noise at this distance,
    not from the data, so a blocker 10-20 mm in front cannot widen it and drag the estimate in between."""
    sigma = float(np.clip(2.4e-5 * z_mm ** 2, 0.3, 1.5))
    band = max(2.5, 3 * sigma)
    rs = np.sort(r)
    cs = np.arange(-span, span + 1e-9, 0.25)
    counts = np.searchsorted(rs, cs + band) - np.searchsorted(rs, cs - band)
    score = counts * np.exp(-0.5 * ((cs - prior_c) / prior_sd) ** 2)
    c = cs[int(np.argmax(score))]
    inl = np.abs(r - c) < band
    return (float(np.median(r[inl])) if inl.any() else 0.0), inl, band


def refine_peak(R, t, K, depth_mm, mesh, n_iter=3, min_frac=0.15, min_px=30, max_shift=25.0, rerenders=3):
    """shift along the ray to the depth peak nearest the RGB pose (see _peak); keeps the RGB pose (ok=False) when
    too few silhouette pixels agree with any peak (mostly blocked / no depth).

    rerenders (1..n_iter) caps the number of z-buffer passes, which are ~85% of the cost. After the last fresh
    render the following iterations re-use it with the rendered depths scaled by the accumulated factor s
    (r = depth_meas - s * zr). That is an approximation: the pose update scales only t, so points become
    R v + s t, not s (R v + t); the silhouette therefore drifts a little (<0.5 px per step) and s * zr is only
    close to the exact render. Measured on the paired real-take frames (detector box, 154 + 50 frames):
    rerenders=3 vs 2 vs 1 -> te med 1.083 / 1.083 / 1.075 mm (female), 1.900 / 1.899 / 1.952 (male); identical
    accept/reject; refine 22.9 / 17.8 / 10.3 ms (female), 10.8 / 7.7 / 4.2 (male). rerenders=1 is 2.2x faster
    for <=0.05 mm; rerenders=2 is free but saves only ~20%."""
    H, W = depth_mm.shape
    t = t.astype(np.float64).copy()
    t0 = t.copy()
    info = dict(ok=False, n_px=0, shift=0.0, resid_before=np.nan, resid_after=np.nan)
    zr = render_depth(R, t, K, mesh, W, H)
    s = 1.0  # accumulated scale since the last fresh render
    for it in range(n_iter):
        m = (zr > 0) & (depth_mm > 0)
        if m.sum() < min_px:
            return R, t0, info
        r = depth_mm[m] - s * zr[m]
        if it == 0:
            info["resid_before"] = float(np.median(np.abs(r)))
        # prior: the original RGB depth (in this pass's residual coordinates)
        dz, inl, band = _peak(r, t[2], prior_sd=5.0 if it == 0 else 2.0)  # later passes: the part is near 0
        if inl.sum() < max(min_px, min_frac * m.sum()):
            return R, t0, info
        f = 1 + dz / t[2]
        t = t * f
        if abs(dz) < 0.02 or it + 1 == n_iter:
            break
        if it + 1 < rerenders:
            zr = render_depth(R, t, K, mesh, W, H)
            s = 1.0
        else:
            s *= f
    if np.linalg.norm(t - t0) > max_shift:
        return R, t0, info
    info.update(ok=True, n_px=int(inl.sum()), shift=float(np.linalg.norm(t - t0)))
    return R, t, info



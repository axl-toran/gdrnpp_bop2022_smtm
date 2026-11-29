"""Occlusion-aware re-check for a part hidden behind an accepted part (e.g. female under the male):
   pixels covered by the part in front are left out; depth refine + the depth/RGB check run on the visible pixels only."""
import numpy as np
def reverify(est, r, accepted, K, dmm, R=None):
    """occlusion-aware re-check of a rejected candidate: pixels where an accepted part's rendered surface is in front
    of r's rendered surface are 'covered' and left out; valid/fit/behind/mask/box are recomputed on the rest."""
    import depth_refine as DR
    H, W = dmm.shape
    zr = DR.render_depth(r["R"], r["t_mm"], K, est.mesh[r["obj_id"]], W, H); sil = zr > 0
    cov = np.zeros((H, W), bool)
    for k in accepted:
        if k is r: continue
        zk = DR.render_depth(k["R"], k["t_mm"], K, est.mesh[k["obj_id"]], W, H)
        cov |= (zk > 0) & sil & (zk < zr - 1.0)
    vis = sil & ~cov; n_sil, n_vis = int(sil.sum()), int(vis.sum())
    f = dict(n_sil=n_sil, n_vis=n_vis, vis_frac=n_vis / max(n_sil, 1))
    if n_vis < 200: return False, f
    zo, zrs = dmm[vis], zr[vis]; v = zo > 0; d = zo - zrs
    sigma = float(np.clip(2.4e-5 * r["t_mm"][2] ** 2, 0.3, 1.5)); band = max(2.5, 3 * sigma)
    m = r["mask"]
    f.update(valid=float(v.mean()), fit=float((v & (np.abs(d) < band)).mean()),
             behind=float((v & (d > est.S["verify"]["behind_mm"])).sum() / max(v.sum(), 1)),
             mask=float((m & vis).sum() / max((m | vis).sum(), 1)))
    ru = est.S["verify"]["rules"]
    ok = f["behind"] <= ru["behind_max"] and f["fit"] >= ru["fit_min"] and f["valid"] >= ru["valid_min"] and f["mask"] >= ru["mask_min"]
    return bool(ok), f

def covered_mask(est, r, accepted, K, shape):
    import depth_refine as DR
    H, W = shape
    zr = DR.render_depth(r["R"], r["t_mm"], K, est.mesh[r["obj_id"]], W, H); cov = np.zeros((H, W), bool)
    for k in accepted:
        if k is r: continue
        zk = DR.render_depth(k["R"], k["t_mm"], K, est.mesh[k["obj_id"]], W, H)
        cov |= (zk > 0) & (zr > 0) & (zk < zr - 1.0)
    return cov

def rescue(est, r, accepted, K, dmm):
    """occluded candidate: depth refine on its visible pixels only, then the visible-only check"""
    import depth_refine as DR
    c = est.S["depth_refine"]
    cov = covered_mask(est, r, accepted, K, dmm.shape)
    d2 = dmm.copy(); d2[cov] = 0                                   # covered pixels = no depth for the refine
    R, t, info = DR.refine_peak(r["R"], r["t_mm"], K, d2, est.mesh_refine[r["obj_id"]], n_iter=c["n_iter"],
                                min_frac=c["min_frac"], min_px=c["min_px"], max_shift=c["max_shift_mm"], rerenders=c.get("rerenders", 3))
    r2 = dict(r, R=R, t_mm=t, refined=bool(info["ok"]), refine_info=info)
    ok, f = reverify(est, r2, accepted, K, dmm)
    r2["accepted"], r2["feats_occl"], r2["occluded"] = ok, f, True
    return r2


def _iou(p, q):
    x0, y0, x1, y1 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i + 1e-9)


TRACK_RULES = dict(mask_min=0.35, behind_max=0.35)   # hysteresis: looser mask/behind for a part already tracked at this pose


def rescue_batch(est, cands, accepted, K, dmm, renderer, pad=12, debug=None, tracked=None, track_mm=15.0):
    """= rescue() for all candidates at once, on the GPU batch renderer: ONE render launch (each candidate + every
    accepted part overlapping it, in the candidate's padded box window, 2000-face mesh), then on the visible pixels:
    the package's ray-only depth step (refine_peak with rerenders=1: later passes rescale the same render) and the
    visible-only check (reverify rules). Returns the accepted ones (occluded=True).
    tracked: [(obj, t_mm)] predicted poses of existing tracks; a candidate within track_mm of one (same part) only needs
    TRACK_RULES for mask/behind (a new part still needs the full rules)."""
    import depth_refine as DR
    if not cands: return []
    c = est.S["depth_refine"]; ru = est.S["verify"]["rules"]; bm = est.S["verify"]["behind_mm"]
    H, W = dmm.shape; jobs = []; meta = []
    for x in cands:
        x0, y0, x1, y1 = [int(v) for v in x["bbox_xyxy"]]
        x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
        if x1 - x0 < 8 or y1 - y0 < 8: meta.append(None); continue
        win = (x0, y0, x1 - x0, y1 - y0); nb = [k for k in accepted if _iou(x["bbox_xyxy"], k["bbox_xyxy"]) > 0.0]
        meta.append((len(jobs), win, len(nb)))
        jobs.append((est.mesh_refine[x["obj_id"]], x["R"], x["t_mm"], win))
        jobs += [(est.mesh_refine[k["obj_id"]], k["R"], k["t_mm"], win) for k in nb]
    Z = renderer.render(jobs, K, W, H); out = []
    for x, mt in zip(cands, meta):
        if mt is None: continue
        j, (ox, oy, w, h), nn = mt; zr = Z[j]; sil = zr > 0; cov = np.zeros_like(sil)
        for zk in Z[j + 1:j + 1 + nn]: cov |= (zk > 0) & sil & (zk < zr - 1.0)
        vis = sil & ~cov; n_sil, n_vis = int(sil.sum()), int(vis.sum())
        if n_vis < 200:
            if debug is not None: debug.append(dict(obj=x["obj_id"], box=x["bbox_xyxy"], n_vis=n_vis, why="n_vis"))
            continue
        zo = dmm[oy:oy + h, ox:ox + w]
        # ---- package depth step on the visible pixels (refine_peak, rerenders=1)
        t0 = np.asarray(x["t_mm"], np.float64); t = t0.copy(); s = 1.0; ok = False
        m = vis & (zo > 0)
        if m.sum() >= c["min_px"]:
            for it in range(c["n_iter"]):
                r = zo[m] - s * zr[m]
                dz, inl, _ = DR._peak(r, t[2], prior_sd=5.0 if it == 0 else 2.0)
                if inl.sum() < max(c["min_px"], c["min_frac"] * m.sum()): t = t0.copy(); s = 1.0; break
                f = 1 + dz / t[2]; t = t * f; s *= f; ok = True
                if abs(dz) < 0.02: break
            if np.linalg.norm(t - t0) > c["max_shift_mm"]: t = t0.copy(); s = 1.0; ok = False
        # ---- visible-only check (= reverify)
        zv, zrv = zo[vis], s * zr[vis]; v = zv > 0; d = zv - zrv
        sigma = float(np.clip(2.4e-5 * t[2] ** 2, 0.3, 1.5)); band = max(2.5, 3 * sigma)
        mk = x["mask"]; mc = mk[oy:oy + h, ox:ox + w]; inter = int((mc & vis).sum())
        f = dict(n_sil=n_sil, n_vis=n_vis, vis_frac=n_vis / max(n_sil, 1), valid=float(v.mean()),
                 fit=float((v & (np.abs(d) < band)).mean()), behind=float((v & (d > bm)).sum() / max(v.sum(), 1)),
                 mask=inter / max(int(mk.sum()) + n_vis - inter, 1))
        trk = any(o == x["obj_id"] and np.linalg.norm(np.asarray(tt) - t) < track_mm for o, tt in (tracked or []))
        mmin, bmax = (TRACK_RULES["mask_min"], TRACK_RULES["behind_max"]) if trk else (ru["mask_min"], ru["behind_max"])
        f["tracked"] = trk
        acc = f["behind"] <= bmax and f["fit"] >= ru["fit_min"] and f["valid"] >= ru["valid_min"] and f["mask"] >= mmin
        if debug is not None: debug.append(dict(obj=x["obj_id"], box=x["bbox_xyxy"], acc=acc, refined=ok, t=t, **f))
        if acc:
            ys, xs = np.nonzero(vis)   # box of the visible pixels = what the detector sees -> use it to track this part
            out.append(dict(x, t_mm=t, refined=ok, accepted=True, feats_occl=f, occluded=True,
                            vis_box=[float(xs.min() + ox), float(ys.min() + oy), float(xs.max() + ox + 1), float(ys.max() + oy + 1)]))
    return out

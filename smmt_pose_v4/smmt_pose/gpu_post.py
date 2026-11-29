"""Depth refinement + verification of all candidates of a frame on the GPU, batched and CUDA-graphed (drop-in for the
per-candidate SmmtPose.refine_verify loop).

Same maths as depth_refine.refine_peak / _peak and SmmtPose._verify_feats, in float64:
  * renders: render_fast._raster_kernel, one launch per candidate, the pose read from a GPU buffer;
  * the residual peak: residuals sorted per candidate and counted with searchsorted exactly like _peak
    (np.searchsorted side='left' == torch.searchsorted side='left'), same Gaussian prior, first argmax;
  * the inlier median uses numpy's convention (mean of the two middle values for an even count);
  * the per-candidate control flow (early stop at |dz| < 0.02 mm, min_px / min_frac failure, max_shift, rerenders)
    is done with masks, so all candidates advance together with a fixed sequence of GPU ops. That sequence is
    captured once per (candidate object ids, image size) as a CUDA graph (~380 launches -> 1) and replayed;
  * one device->host copy at the end.
Results match the CPU path exactly on the bundled test frames (tools/compare_fast.py)."""
import numpy as np
import torch

import render_fast as RF

_INF_BITS = RF._INF_BITS


class GpuPost:
    SIZES = (64, 96, 128, 192, 256, 384, 512)   # window side lengths (px); larger -> the whole image

    Graphed = None   # set by fast.accelerate (its _Graphed: one capture lock per process)

    def __init__(self, est, graphs=True, window=True):
        self.est, self.dev, self.graphs, self.window = est, est.dev, graphs, window
        self.mesh_t, self.cache, self._aabb = {}, {}, {}
        c = est.S["depth_refine"]
        self.cfg = (c["n_iter"], c["rerenders"], c["min_frac"], c["min_px"], c["max_shift_mm"], bool(c["enabled"]),
                    bool(est.S["verify"]["enabled"]), float(est.S["verify"]["behind_mm"]))

    def _mesh(self, mesh):
        k = id(mesh)
        if k not in self.mesh_t or self.mesh_t[k][0] is not mesh:
            v, f, front = RF.FastRenderer(self.dev)._mesh(mesh)
            self.mesh_t[k] = (mesh, v, f, front)
        return self.mesh_t[k][1:]

    # ------------------------------------------------------------------ pure-GPU pieces (capturable)
    def _render(self, meshes, R, t, Kf, W, H, oxy, WW, WH):
        """render each candidate into its WW x WH window at oxy[p] = (x0, y0) of the W x H image -> (P, WH, WW)"""
        P = len(meshes)
        pose = torch.cat([R.reshape(P, 9), t, Kf.expand(P, 5), oxy.to(torch.float64)], 1).contiguous()   # (P, 19)
        zbuf = torch.full((P, WH * WW), _INF_BITS, dtype=torch.int64, device=self.dev)
        flag = torch.empty((P, 5), dtype=torch.int32, device=self.dev)
        flag[:, 0] = 0; flag[:, 1] = W; flag[:, 2] = H; flag[:, 3] = -1; flag[:, 4] = -1
        for p, m in enumerate(meshes):
            v, f, front = m
            RF._raster_kernel[(f.shape[0],)](v, f, pose[p], zbuf[p], flag[p], W, H, front, WW, WH, BLOCK=32, num_warps=1)
        z = zbuf.view(torch.float64).view(P, WH, WW)
        return torch.where(torch.isfinite(z) & (flag[:, 0] == 0)[:, None, None], z, torch.zeros_like(z))

    @staticmethod
    def _np_median(vals, valid):
        n = valid.sum(1)
        s = torch.sort(torch.where(valid, vals, torch.full_like(vals, float("inf"))), 1).values
        lo = torch.clamp((n - 1) // 2, min=0); hi = torch.clamp(n // 2, min=0)
        a = s.gather(1, lo[:, None])[:, 0]; b = s.gather(1, hi[:, None])[:, 0]
        med = torch.where(n % 2 == 1, a, (a + b) / 2)
        return torch.where(n > 0, med, torch.zeros_like(med)), n

    def _core(self, mref, mver, WW, WH, R, t0, Kf, dmm, masks, oxy):
        """all candidates: refine (= refine_peak) then verify features (= _verify_feats), each candidate only inside its
        WW x WH window at oxy (a window that provably contains every pixel the part can cover, see _windows).
        Returns t_out (P,3), ok (P,), shift (P,), feats (P,10) int64 [n, nv, fit, behind, inter, union, x0, y0, x1, y1]."""
        n_iter, rerenders, min_frac, min_px, max_shift, do_ref, do_ver, bmm = self.cfg
        P = R.shape[0]; H, W = dmm.shape; dev = self.dev
        rows = oxy[:, 1:2] + torch.arange(WH, device=dev)[None]; cols = oxy[:, 0:1] + torch.arange(WW, device=dev)[None]   # (P,WH), (P,WW)
        dflat = dmm[rows[:, :, None], cols[:, None, :]].reshape(P, -1)                                   # depth windows
        mwin = masks[torch.arange(P, device=dev)[:, None, None], rows[:, :, None], cols[:, None, :]].reshape(P, -1)
        mfull = masks.reshape(P, -1).sum(1)
        W0, H0 = W, H
        t = t0.clone()
        ok = torch.zeros(P, dtype=torch.bool, device=dev); shift = torch.zeros(P, dtype=torch.float64, device=dev)
        if do_ref:
            zr = self._render(mref, R, t, Kf, W0, H0, oxy, WW, WH).reshape(P, -1)
            s = torch.ones(P, dtype=torch.float64, device=dev)
            active = torch.ones(P, dtype=torch.bool, device=dev); failed = torch.zeros(P, dtype=torch.bool, device=dev)
            cs = -25.0 + 0.25 * torch.arange(201, dtype=torch.float64, device=dev)     # = np.arange(-25, 25 + 1e-9, 0.25)
            for it in range(n_iter):
                m = (zr > 0) & (dflat > 0)
                msum = m.sum(1)
                f1 = active & (msum < min_px)
                failed = failed | f1; active = active & ~f1
                r = dflat - s[:, None] * zr
                sigma = torch.clamp(2.4e-5 * t[:, 2] ** 2, 0.3, 1.5)
                band = torch.clamp(3 * sigma, min=2.5)
                rs = torch.sort(torch.where(m, r, torch.full_like(r, float("inf"))), 1).values
                cnt = torch.searchsorted(rs, (cs[None] + band[:, None]).contiguous()) - torch.searchsorted(rs, (cs[None] - band[:, None]).contiguous())
                sd = 5.0 if it == 0 else 2.0
                score = cnt.to(torch.float64) * torch.exp(-0.5 * (cs / sd) ** 2)[None]
                cpk = cs[torch.argmax(score, 1)]
                inl = m & ((r - cpk[:, None]).abs() < band[:, None])
                dz, ninl = self._np_median(r, inl)
                f2 = active & (ninl.to(torch.float64) < torch.clamp(min_frac * msum.to(torch.float64), min=float(min_px)))
                failed = failed | f2; active = active & ~f2
                f = 1 + dz / t[:, 2]
                t = torch.where(active[:, None], t * f[:, None], t)
                if it + 1 == n_iter:
                    break
                active = active & ~(dz.abs() < 0.02)
                if it + 1 < rerenders:
                    zr = torch.where(active[:, None], self._render(mref, R, t, Kf, W0, H0, oxy, WW, WH).reshape(P, -1), zr)
                    s = torch.where(active, torch.ones_like(s), s)
                else:
                    s = torch.where(active, s * f, s)
            d_t = (t - t0).norm(dim=1)
            ok = ~failed & ~(d_t > max_shift)
            t = torch.where(ok[:, None], t, t0)
            shift = torch.where(ok, d_t, torch.zeros_like(d_t))
        feats = torch.zeros((P, 10), dtype=torch.int64, device=dev)
        if do_ver:
            zr = self._render(mver, R, t, Kf, W0, H0, oxy, WW, WH).reshape(P, -1)
            sil = zr > 0
            v = sil & (dflat > 0)
            sigma = torch.clamp(2.4e-5 * t[:, 2] ** 2, 0.3, 1.5); band = torch.clamp(3 * sigma, min=2.5)
            d = dflat - zr
            nsil = sil.sum(1); inter = (mwin & sil).sum(1)
            S2 = sil.view(P, WH, WW); cany = S2.any(1); rany = S2.any(2)
            ar_w = torch.arange(WW, device=dev)[None] + oxy[:, 0:1]; ar_h = torch.arange(WH, device=dev)[None] + oxy[:, 1:2]
            feats = torch.stack([nsil, v.sum(1), (v & (d.abs() < band[:, None])).sum(1), (v & (d > bmm)).sum(1),
                                 inter, mfull + nsil - inter,      # |mask & sil|, |mask | sil| (the mask outside the window counts too)
                                 torch.where(cany, ar_w, W0).min(1).values, torch.where(rany, ar_h, H0).min(1).values,
                                 torch.where(cany, ar_w, -1).max(1).values, torch.where(rany, ar_h, -1).max(1).values], 1)
        return t, ok, shift, feats

    # ------------------------------------------------------------------ windows
    def _windows(self, cands, K, W, H):
        """per candidate a pixel box that contains every pixel any of its renders can cover: the 8 corners of the CAD
        bounding box (both meshes) projected at t * f for the extreme scale factors f the refinement can reach (the
        image of a box under a projection is the convex hull of its projected corners, and u(f) is monotonic in f).
        Returns the common window size (WW, WH) rounded up to 16 px and one (x0, y0) per candidate (np.int64)."""
        n_iter, rerenders, _, _, max_shift, do_ref, _, _ = self.cfg
        D = max(max_shift, 30.0 * (min(rerenders, n_iter) - 1)) if do_ref else 0.0     # one peak step moves <= 25 + 4.5 mm
        boxes = []
        for r in cands:
            o = r["obj_id"]
            if o not in self._aabb:
                v = np.concatenate([self.est.mesh[o][0], self.est.mesh_refine[o][0]])
                lo, hi = v.min(0), v.max(0)
                self._aabb[o] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            C = self._aabb[o] @ np.asarray(r["R"]).T
            t = np.asarray(r["t_mm"], np.float64); tz = abs(t[2]) + 1e-9
            pts = np.concatenate([C + f * t for f in (max(0.0, 1 - 1.2 * D / tz), 1.0, 1 + 1.5 * D / tz)])
            if (pts[:, 2] <= 1).any():
                boxes.append((0, 0, W - 1, H - 1)); continue
            u = (K[0, 0] * pts[:, 0] + K[0, 1] * pts[:, 1] + K[0, 2] * pts[:, 2]) / pts[:, 2]
            v_ = (K[1, 1] * pts[:, 1] + K[1, 2] * pts[:, 2]) / pts[:, 2]
            boxes.append((max(0, int(np.floor(u.min())) - 2), max(0, int(np.floor(v_.min())) - 2),
                          min(W - 1, int(np.ceil(u.max())) + 2), min(H - 1, int(np.ceil(v_.max())) + 2)))
        need = max(max(b[2] - b[0] + 1 for b in boxes), max(b[3] - b[1] + 1 for b in boxes))
        S = next((x for x in self.SIZES if x >= need), max(W, H))     # few square window sizes -> few CUDA graphs
        WW, WH = min(W, S), min(H, S)
        oxy = np.array([[min(max(b[0], 0), W - WW), min(max(b[1], 0), H - WH)] for b in boxes], np.int64)
        return WW, WH, oxy

    def warm(self, W, H, ids_list=None):
        """capture the graphs for single candidates of each object at every window size now (startup), not mid-run"""
        K = np.array(self.est.S["camera"]["K"], np.float64)
        dmm = torch.zeros((H, W), dtype=torch.float64, device=self.dev)
        for ids in (ids_list or [(o,) for o in self.est.obj_ids]):
            for S in self.SIZES + (max(W, H),):
                WW, WH = min(W, S), min(H, S)
                key = (tuple(ids), W, H, WW, WH)
                if key in self.cache:
                    continue
                P = len(ids)
                mref = [self._mesh(self.est.mesh_refine[o]) for o in ids]; mver = [self._mesh(self.est.mesh[o]) for o in ids]
                R = torch.eye(3, dtype=torch.float64, device=self.dev).repeat(P, 1, 1); t0 = torch.tensor([[0, 0, 300.0]] * P, dtype=torch.float64, device=self.dev)
                Kf = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1]], dtype=torch.float64, device=self.dev)
                masks = torch.zeros((P, H, W), dtype=torch.bool, device=self.dev); oxy = torch.zeros((P, 2), dtype=torch.int64, device=self.dev)
                fn = lambda R_, t_, K_, d_, m_, o_, mref=mref, mver=mver, WW=WW, WH=WH: self._core(mref, mver, WW, WH, R_, t_, K_, d_, m_, o_)  # noqa: E731
                self.cache[key] = self.Graphed(fn, [R, t0, Kf, dmm, masks, oxy], self.dev, warmup=1)

    # ------------------------------------------------------------------ frame entry
    def refine_verify_all(self, cands, K, dmm, masks):
        """cands: dicts from pose_rgb (R, t_mm, bbox_xyxy, obj_id); dmm: (H,W) float64 GPU; masks: (P,H,W) bool GPU.
        Fills the same keys as SmmtPose.refine_verify."""
        if not cands:
            return cands
        order = sorted(range(len(cands)), key=lambda i: int(cands[i]["obj_id"]))   # graph key independent of candidate order
        if order != list(range(len(cands))):
            self.refine_verify_all([cands[i] for i in order], K, dmm, masks[torch.as_tensor(order, device=masks.device)])
            return cands
        S = self.est.S; H, W = dmm.shape; P = len(cands); dev = self.dev
        K = np.asarray(K, np.float64)
        ids = tuple(int(r["obj_id"]) for r in cands)
        mref = [self._mesh(self.est.mesh_refine[o]) for o in ids]; mver = [self._mesh(self.est.mesh[o]) for o in ids]
        R = torch.as_tensor(np.stack([r["R"] for r in cands]), dtype=torch.float64).to(dev, non_blocking=True)
        t0 = torch.as_tensor(np.stack([np.asarray(r["t_mm"], np.float64) for r in cands])).to(dev, non_blocking=True)
        Kf = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1]], dtype=torch.float64).to(dev, non_blocking=True)
        WW, WH, oxy_np = self._windows(cands, K, W, H) if self.window else (W, H, np.zeros((P, 2), np.int64))
        oxy = torch.from_numpy(oxy_np).to(dev, non_blocking=True)
        fn = lambda R_, t_, K_, d_, m_, o_: self._core(mref, mver, WW, WH, R_, t_, K_, d_, m_, o_)  # noqa: E731
        if self.graphs:
            key = (ids, W, H, WW, WH)
            if key not in self.cache:
                self.cache[key] = self.Graphed(fn, [R, t0, Kf, dmm, masks, oxy], dev, warmup=2)
            out = self.cache[key](R, t0, Kf, dmm, masks, oxy)
        else:
            out = fn(R, t0, Kf, dmm, masks, oxy)
        t_np, ok_np, sh_np, ft = [x.cpu().numpy() for x in out]            # the only sync
        import sys as _sys
        _iou_xyxy = _sys.modules[type(self.est).__module__]._iou_xyxy     # same helper as the CPU path
        ru = S["verify"]["rules"]
        for i, r in enumerate(cands):
            r["t_rgb_mm"] = np.asarray(r["t_mm"], np.float64).copy(); r["refined"] = False
            if S["depth_refine"]["enabled"]:
                r["t_mm"] = t_np[i].copy(); r["refined"] = bool(ok_np[i]); r["refine_shift_mm"] = float(sh_np[i])
            r["accepted"] = True
            if S["verify"]["enabled"]:
                n, nv, fit, behind, inter, union, x0, y0, x1, y1 = (int(x) for x in ft[i])
                if n < 20:
                    f = dict(valid=0.0, fit=0.0, behind=1.0, mask=0.0, box=0.0, n_sil=n)
                else:
                    f = dict(valid=nv / n, fit=fit / n, behind=behind / max(nv, 1), mask=inter / max(union, 1),
                             box=_iou_xyxy(r["bbox_xyxy"], [x0, y0, x1 + 1, y1 + 1]), n_sil=n)
                r["feats"] = f
                r["accepted"] = bool(f["behind"] <= ru["behind_max"] and f["fit"] >= ru["fit_min"] and f["valid"] >= ru["valid_min"]
                                     and f["mask"] >= ru["mask_min"] and f["box"] >= ru["box_min"])
        return cands

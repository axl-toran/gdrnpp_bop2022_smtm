"""SMMT connector 6DoF pose: YOLOX-S -> GDRN -> RANSAC-PnP (SQPnP) -> D405 depth peak refine -> depth/RGB verification.

Library:
    from smmt_pose.infer import SmmtPose
    est = SmmtPose("path/to/smmt_pose_deploy_v4")             # reads settings.yaml
    dets = est.run(bgr, depth_raw, K)                          # cold start: detector + pose for every part
    dets = est.run(bgr, depth_raw, K, boxes=[(obj_id, xyxy)])  # tracking: boxes from est.box_from_pose(...)
Every result: obj_id, name, R (3x3), t_mm (3,), score, bbox_xyxy, accepted (verification), refined, feats, t_rgb_mm.

All preprocessing is copied from gdrnpp_bop2022 test-time code (data_loader.read_data_test, gdrn_evaluator
get_pnp_ransac_pose / paste_masks_in_image) so results match the offline evaluation.
"""
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch
import yaml

PKG = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(PKG, "gdrnpp"))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import depth_refine as DR  # noqa: E402


def get_out_coor(cfg, coor_x, coor_y, coor_z):
    """= core.gdrn_modeling.engine.engine_utils.get_out_coor (inlined: that module imports the compiled EGL renderer)"""
    if coor_x.shape[1] == 1 and coor_y.shape[1] == 1 and coor_z.shape[1] == 1:
        return torch.cat([coor_x, coor_y, coor_z], dim=1)
    bins = cfg.MODEL.POSE_NET.GEO_HEAD.XYZ_BIN
    c = torch.stack([torch.argmax(coor_x, 1), torch.argmax(coor_y, 1), torch.argmax(coor_z, 1)], 1)
    c[c == bins] = 0
    return c / float(bins - 1)


def get_out_mask(cfg, pred_mask):
    """= engine_utils.get_out_mask"""
    t = cfg.MODEL.POSE_NET.LOSS_CFG.MASK_LOSS_TYPE
    bs = pred_mask.shape[0]
    if t == "L1":
        mx = torch.max(pred_mask.view(bs, -1), dim=-1)[0].view(bs, 1, 1, 1)
        mn = torch.min(pred_mask.view(bs, -1), dim=-1)[0].view(bs, 1, 1, 1)
        return (pred_mask - mn) / (mx - mn)
    if t in ("BCE", "RW_BCE", "dice"):
        return torch.sigmoid(pred_mask)
    if t == "CE":
        return torch.argmax(pred_mask, dim=1, keepdim=True)
    raise NotImplementedError(t)


def _iou_xyxy(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class SmmtPose:
    def __init__(self, pkg_dir=PKG, settings="settings.yaml", device=None, **overrides):
        self.pkg = pkg_dir
        self.pnp_fallbacks = {"sqpnp_all_points": 0, "epnp": 0}  # v4: how often RANSAC-SQPnP needed a fallback
        p = settings if osp.isabs(settings) else osp.join(pkg_dir, settings)
        self.S = S = yaml.safe_load(open(p))
        for k, v in overrides.items():  # e.g. depth_refine={"rerenders": 1}
            S[k].update(v) if isinstance(v, dict) else S.__setitem__(k, v)
        self.dev = torch.device(device or (S["device"] if torch.cuda.is_available() else "cpu"))
        if self.dev.type == "cuda" and self.dev.index is None:  # "cuda" -> "cuda:N" (torch.cuda.set_device needs an index)
            self.dev = torch.device("cuda", torch.cuda.current_device())
        self.obj_ids = sorted(int(k) for k in S["objects"])
        self.names = {int(k): v["name"] for k, v in S["objects"].items()}
        # meshes (mm) for refine / verify / box_from_pose; extents in metres for GDRN
        self.mesh, self.mesh_refine, self.extent = {}, {}, {}
        for o in self.obj_ids:
            path = osp.join(pkg_dir, S["objects"][o]["model"])
            self.mesh[o] = DR.load_ply_mesh(path)
            v = self.mesh[o][0]
            self.extent[o] = ((v.max(0) - v.min(0)) / 1000.0).astype(np.float32)
            nf = int(S["depth_refine"].get("decimated_faces", 0) or 0)
            dp = path.replace(".ply", f"_{nf}f.ply")
            self.mesh_refine[o] = DR.load_ply_mesh(dp) if nf and osp.exists(dp) else self.mesh[o]
        DR.RENDER_DEVICE = S["depth_refine"]["render_device"] if self.dev.type == "cuda" else "cpu"
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)  # YOLOX / GDRN create some tensors on the current device
        self._load_yolox()
        self._load_gdrn()
        rt = S.get("runtime") or {}
        if rt.get("accelerate") and self.dev.type == "cuda":
            from fast import accelerate  # noqa: E402  (smmt_pose/fast.py, ported from the local v3 speed-ups)
            eng = rt.get("trt_engine") or None
            accelerate(self, fp16=bool(rt.get("fp16")), compile_gdrn=bool(rt.get("compile")),
                       trt_engine=self._abs(eng) if eng else None, trt_path=rt.get("trt_path") or None)

    # ------------------------------------------------------------------ models
    def _abs(self, p):
        return p if osp.isabs(p) else osp.join(self.pkg, p)

    def _load_yolox(self):
        from detectron2.config import LazyConfig, instantiate
        c = self.S["detector"]
        cfg = LazyConfig.load(self._abs(c["config"]))
        self.ymodel = instantiate(cfg.model)
        sd = torch.load(self._abs(c["weights"]), map_location="cpu", weights_only=False)["model"]
        missing, unexpected = self.ymodel.load_state_dict(sd, strict=False)
        assert not [k for k in missing if "num_batches_tracked" not in k], missing
        self.ymodel.to(self.dev).eval()
        if c.get("fp16"):
            self.ymodel.half()
        self.ynum = int(cfg.model.head.num_classes)

    def _load_gdrn(self):
        from mmcv import Config
        from core.gdrn_modeling.models import GDRN_double_mask
        c = self.S["pose"]
        cfg = Config.fromfile(self._abs(c["config"]))
        cfg.MODEL.DEVICE = str(self.dev)
        cfg.MODEL.POSE_NET.BACKBONE.INIT_CFG.pretrained = False
        cfg.SOLVER.BASE_LR = 0.0  # build_model_optimizer reads it for param groups even at test time
        cfg.TEST.USE_PNP = True  # makes forward() return the xyz maps + mask (needed for PnP and verification)
        cfg.TEST.PNP_TYPE = "ransac_pnp"
        model, _ = GDRN_double_mask.build_model_optimizer(cfg, is_test=True)
        sd = torch.load(self._abs(c["weights"]), map_location="cpu", weights_only=False)["model"]
        sd = {k.replace("_module.", ""): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        self.gmodel = model.to(self.dev).eval()
        if c.get("fp16"):
            self.gmodel.half()
        self.gcfg = cfg

    # ------------------------------------------------------------------ helpers
    def depth_mm(self, depth_raw, depth_scale_mm=None):
        """raw D405 uint16 -> mm, with the scale correction"""
        cs = self.S["camera"]
        ds = cs["depth_scale_mm"] if depth_scale_mm is None else depth_scale_mm
        return depth_raw.astype(np.float64) * ds * cs["depth_gain"]

    def box_from_pose(self, obj_id, R, t_mm, K, W=None, H=None):
        """xyxy box of the projected CAD model (tracking mode: pose from the robot joint encoders)"""
        W = W or self.S["camera"]["width"]; H = H or self.S["camera"]["height"]
        P = self.mesh[obj_id][0] @ np.asarray(R).T + np.asarray(t_mm)
        uv = (P @ np.asarray(K).T)[:, :2] / P[:, 2:3]
        x1, y1 = np.clip(uv.min(0), 0, [W - 1, H - 1]); x2, y2 = np.clip(uv.max(0), 0, [W - 1, H - 1])
        return [float(x1), float(y1), float(x2), float(y2)]

    # ------------------------------------------------------------------ stage 1: detector
    @torch.no_grad()
    def detect(self, bgr):
        from det.yolox.data.data_augment import preproc
        from det.yolox.utils import postprocess
        c = self.S["detector"]
        x, r = preproc(bgr, tuple(c["input_size"]))
        x = torch.from_numpy(x)[None].to(self.dev)
        if c.get("fp16"):
            x = x.half()
        out = self.ymodel(x)
        det = postprocess(out["det_preds"], self.ynum, c["conf_thr"], c["nms_thr"])[0]
        res = []
        if det is not None:
            for d in det.float().cpu().numpy():
                s = float(d[4] * d[5])
                if s >= c["score_thr"]:
                    res.append(dict(obj_id=int(d[6]) + 1, bbox_xyxy=(d[:4] / r).tolist(), score=s))
        keep = []
        for o in self.obj_ids:
            keep += sorted([d for d in res if d["obj_id"] == o], key=lambda d: -d["score"])[: c["top_k_per_obj"]]
        return keep

    # ------------------------------------------------------------------ stage 2: GDRN + PnP
    @torch.no_grad()
    def pose_rgb(self, bgr, K, dets):
        """dets: [{obj_id, bbox_xyxy, score}] -> adds R, t_mm (RGB-only), mask (HxW bool)"""
        from core.utils.data_utils import crop_resize_by_warp_affine, get_2d_coord_np
        from detectron2.layers import paste_masks_in_image
        from lib.pysixd import misc
        if not dets:
            return []
        cfg, net = self.gcfg, self.gcfg.MODEL.POSE_NET
        H, W = bgr.shape[:2]
        K = np.asarray(K, np.float32)
        in_res, out_res = net.INPUT_RES, net.OUTPUT_RES
        coord_2d = get_2d_coord_np(W, H, low=0, high=1).transpose(1, 2, 0)
        mean = np.array(cfg.MODEL.PIXEL_MEAN).reshape(-1, 1, 1); std = np.array(cfg.MODEL.PIXEL_STD).reshape(-1, 1, 1)
        rois = dict(img=[], c2d=[], cls=[], wh=[], ctr=[], scale=[], ratio=[], ext=[])
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            ctr = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
            bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
            scale = min(max(bh, bw) * cfg.INPUT.DZI_PAD_SCALE, max(H, W)) * 1.0
            img = crop_resize_by_warp_affine(bgr, ctr, scale, in_res, interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
            rois["img"].append(((img - mean) / std).astype("float32"))
            rois["c2d"].append(crop_resize_by_warp_affine(coord_2d, ctr, scale, out_res, interpolation=cv2.INTER_LINEAR)
                               .transpose(2, 0, 1).astype("float32"))
            rois["cls"].append(self.obj_ids.index(d["obj_id"]))
            rois["wh"].append([bw, bh]); rois["ctr"].append(ctr); rois["scale"].append(scale)
            rois["ratio"].append(out_res / scale); rois["ext"].append(self.extent[d["obj_id"]])
        T = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt, device=self.dev)  # noqa: E731
        n = len(dets)
        inp = T(rois["img"])
        if self.S["pose"].get("fp16"):
            inp = inp.half()
        out = self.gmodel(inp, roi_classes=T(rois["cls"], torch.long), roi_cams=T([K] * n), roi_whs=T(rois["wh"]),
                          roi_centers=T(rois["ctr"]), resize_ratios=T(rois["ratio"]), roi_coord_2d=T(rois["c2d"]),
                          roi_coord_2d_rel=None, roi_extents=T(rois["ext"]))
        xyz = get_out_coor(cfg, out["coor_x"].float(), out["coor_y"].float(), out["coor_z"].float()).cpu().numpy()
        mprob = get_out_mask(cfg, out["mask"].float())
        sc = T(rois["scale"]).view(n, 1); ct = T(rois["ctr"])
        masks = paste_masks_in_image(mprob[:, 0], torch.cat([ct - sc / 2, ct + sc / 2], 1), image_shape=(H, W),
                                     threshold=net.GEO_HEAD.MASK_THR_TEST).cpu().numpy().astype(bool)
        mprob = mprob.cpu().numpy()
        res = []
        for i, d in enumerate(dets):
            r = dict(d, name=self.names[d["obj_id"]], mask=masks[i])
            if self.S["pose"]["solver"] == "net":
                R, t = out["rot"][i].float().cpu().numpy(), out["trans"][i].float().cpu().numpy()
            else:
                ext = rois["ext"][i]
                x = xyz[i].transpose(1, 2, 0).copy()
                for a in range(3):
                    x[:, :, a] = (x[:, :, a] - 0.5) * ext[a]
                c2 = rois["c2d"][i].transpose(1, 2, 0).copy(); c2[:, :, 0] *= W; c2[:, :, 1] *= H
                m = np.squeeze(mprob[i])
                sel = (m > net.GEO_HEAD.MASK_THR_TEST) & (np.abs(x[:, :, 0]) > 1e-4 * ext[0]) \
                    & (np.abs(x[:, :, 1]) > 1e-4 * ext[1]) & (np.abs(x[:, :, 2]) > 1e-4 * ext[2])
                if sel.sum() < 4:
                    continue
                R, t = self._solve_pnp(np.ascontiguousarray(x[sel].reshape(-1, 3), np.float64),
                                       np.ascontiguousarray(c2[sel].reshape(-1, 2), np.float64), K.astype(np.float64))
            if not np.isfinite(t).all() or t[2] <= 0:
                continue
            r.update(R=np.asarray(R, np.float64), t_mm=np.asarray(t, np.float64).reshape(3) * 1000.0)
            res.append(r)
        return res

    def _solve_pnp(self, p3, p2, Kd):
        """v4 RANSAC-PnP (SQPnP, fallbacks) on float64 contiguous 3D/2D points; shared by run() and smmt_pose/fast.py."""
        P = self.S["pose"]
        if P.get("pnp_seed") is not None:  # cv2 RANSAC uses a global RNG -> fix it per call
            cv2.setRNGSeed(int(P["pnp_seed"]))
        ok = False
        if P.get("pnp_method", "epnp") == "sqpnp":
            # v4: RANSAC with SQPnP (minimises pixel error). EPnP (v3) is badly conditioned on the near-flat
            # visible face of the male and returned poses rolled 20-50 deg about its long axis (README "v4").
            # OpenCV's SQPnP can throw (assertion in computeOmega) on degenerate samples instead of failing:
            # fall back to SQPnP on all points, then to the v3 solver, so run() never raises here.
            try:
                ok, rv, tv, _ = cv2.solvePnPRansac(p3, p2, Kd, None, flags=cv2.SOLVEPNP_SQPNP,
                                                   reprojectionError=P["pnp_reproj_err_px"],
                                                   iterationsCount=P["pnp_iters"])
            except cv2.error:
                ok = False
            if not ok:
                self.pnp_fallbacks["sqpnp_all_points"] += 1
                try:
                    ok, rv, tv = cv2.solvePnP(p3, p2, Kd, None, flags=cv2.SOLVEPNP_SQPNP)
                except cv2.error:
                    ok = False
            if ok:
                R, t = cv2.Rodrigues(rv)[0], tv.reshape(3)
            else:
                self.pnp_fallbacks["epnp"] += 1
        if not ok:  # v3 behaviour (pnp_method: epnp), or last resort for sqpnp
            pose = misc.pnp_v2(p3, p2, Kd, method=cv2.SOLVEPNP_EPNP, ransac=True,
                               ransac_reprojErr=P["pnp_reproj_err_px"], ransac_iter=P["pnp_iters"])
            R, t = pose[:3, :3], pose[:3, 3]
        return R, t

    # ------------------------------------------------------------------ stage 3 + 4: depth refine, verification
    def refine_verify(self, r, K, depth_mm):
        S = self.S
        K = np.asarray(K, np.float64)
        r["t_rgb_mm"] = r["t_mm"].copy()
        R, t = r["R"], r["t_mm"]
        r["refined"] = False
        if S["depth_refine"]["enabled"] and depth_mm is not None:
            c = S["depth_refine"]
            R, t, info = DR.refine_peak(R, t, K, depth_mm, self.mesh_refine[r["obj_id"]], n_iter=c["n_iter"],
                                        min_frac=c["min_frac"], min_px=c["min_px"], max_shift=c["max_shift_mm"],
                                        rerenders=c["rerenders"])
            r["t_mm"], r["refined"], r["refine_shift_mm"] = t, bool(info["ok"]), float(info["shift"])
        r["accepted"] = True
        if S["verify"]["enabled"] and depth_mm is not None:
            f = self._verify_feats(r, K, depth_mm)
            r["feats"] = f
            ru = S["verify"]["rules"]
            r["accepted"] = bool(f["behind"] <= ru["behind_max"] and f["fit"] >= ru["fit_min"]
                                 and f["valid"] >= ru["valid_min"] and f["mask"] >= ru["mask_min"]
                                 and f["box"] >= ru["box_min"])
        return r

    def _verify_feats(self, r, K, depth_mm):
        """same features as smmt_25_det_verify.verify_feats (rendered with the full mesh at the refined pose)"""
        H, W = depth_mm.shape
        zr = DR.render_depth(r["R"], r["t_mm"], K, self.mesh[r["obj_id"]], W, H)
        sil = zr > 0
        n = int(sil.sum())
        if n < 20:
            return dict(valid=0.0, fit=0.0, behind=1.0, mask=0.0, box=0.0, n_sil=n)
        zo, zrs = depth_mm[sil], zr[sil]
        v = zo > 0
        sigma = float(np.clip(2.4e-5 * r["t_mm"][2] ** 2, 0.3, 1.5))
        band = max(2.5, 3 * sigma)
        d = zo - zrs
        m = r["mask"]
        ys, xs = np.nonzero(sil)
        return dict(valid=float(v.mean()), fit=float((v & (np.abs(d) < band)).mean()),
                    behind=float((v & (d > self.S["verify"]["behind_mm"])).sum() / max(v.sum(), 1)),
                    mask=float((m & sil).sum() / max((m | sil).sum(), 1)),
                    box=_iou_xyxy(r["bbox_xyxy"], [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]), n_sil=n)

    # ------------------------------------------------------------------ full pipeline
    def run(self, bgr, depth_raw=None, K=None, boxes=None, depth_scale_mm=None, depth_is_mm=False, timing=False):
        """bgr: HxWx3 uint8 (OpenCV BGR, 480x270). depth_raw: HxW uint16 D405 depth aligned to RGB (or mm with
        depth_is_mm=True; the gain is applied either way). K: 3x3 (default from settings).
        boxes: None -> run the detector; else [(obj_id, xyxy[, score])] -> skip it (tracking).
        Returns accepted results (best max_per_obj per object) unless verify is disabled; all candidates in .last_all"""
        tm = {}
        sync = (lambda: torch.cuda.synchronize()) if self.dev.type == "cuda" else (lambda: None)  # noqa: E731
        K = np.asarray(K if K is not None else self.S["camera"]["K"], np.float64)
        dmm = None
        if depth_raw is not None:
            dmm = (depth_raw.astype(np.float64) * self.S["camera"]["depth_gain"]) if depth_is_mm \
                else self.depth_mm(depth_raw, depth_scale_mm)
        t0 = time.perf_counter()
        if boxes is None:
            dets = self.detect(bgr)
        else:
            dets = [dict(obj_id=int(b[0]), bbox_xyxy=list(map(float, b[1])), score=float(b[2]) if len(b) > 2 else 1.0)
                    for b in boxes]
        sync(); tm["detect_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        res = self.pose_rgb(bgr, K, dets)
        sync(); tm["gdrn_pnp_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        res = [self.refine_verify(r, K, dmm) for r in res]
        tm["refine_verify_ms"] = (time.perf_counter() - t0) * 1e3
        self.last_all, self.last_timing = res, tm
        out = []
        for o in self.obj_ids:
            ok = sorted([r for r in res if r["obj_id"] == o and r["accepted"]], key=lambda r: -r["score"])
            out += ok[: self.S["verify"]["max_per_obj"]]
        return (out, tm) if timing else out

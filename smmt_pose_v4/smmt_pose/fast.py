"""Runtime speed-ups for SmmtPose, applied to an existing instance (the package code itself is not changed):

    from smmt_pose.infer import SmmtPose
    from smmt_pose.fast import accelerate
    est = accelerate(SmmtPose(pkg, device="cuda:0"))      # same API, same results (see tools/check_install.py --fast)

What it does (all measured on RTX 4060 Ti + i9-9900; the networks were launch-bound, not compute-bound):
  * YOLOX: anchor grids cached on the GPU (the original rebuilds them on the CPU and copies them every frame), then the
    fixed-shape 512x512 forward is captured once as a CUDA graph and replayed (862 kernel launches -> 1).
  * GDRN: a lean forward = backbone + neck + geometry head + class selection on the GPU. The direct rot/trans head is
    skipped when settings pose.solver == ransac_pnp (its output is not used then). One CUDA graph per batch size
    (number of candidate boxes); batches are padded up to the next captured size.
  * optional fp16 autocast for both networks (settings detector.fp16 / pose.fp16 or accelerate(..., fp16=True)).
  * the depth renderer is replaced by a faster one (render_fast in this module): see its docstring.
Everything falls back to the original code path when CUDA is not used."""
import types

import numpy as np
import torch


# ---------------------------------------------------------------------------------------------------------- helpers
def fix_torch_compile():
    """mmcv (device/npu/data_parallel.py) sets `_check_balance` on every module in sys.modules, torch.ops included;
    torch.compile then iterates torch.ops._dir and crashes on that function. Remove the stray entry."""
    d = getattr(torch.ops, "_dir", None)
    if d is not None and "_check_balance" in d:
        d.remove("_check_balance") if isinstance(d, list) else d.discard("_check_balance")

import threading as _threading
_CAPTURE_LOCK = _threading.RLock()   # one CUDA-graph capture at a time per process (several estimators / threads / GPUs)


class _Graphed:
    """CUDA-graph a function of fixed-shape tensors. call(*tensors) copies them into static inputs and replays.
    Captures are serialised process-wide and use thread-local capture mode: another thread's estimator keeps running
    (and may capture its own graphs afterwards) while this one captures."""

    def __init__(self, fn, example, dev, warmup=3):
        with _CAPTURE_LOCK:
            torch.cuda.synchronize(dev)
            self.static_in = [t.clone() for t in example]
            s = torch.cuda.Stream(dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(warmup):
                    fn(*self.static_in)
            torch.cuda.current_stream(dev).wait_stream(s)
            torch.cuda.synchronize(dev)
            self.g = torch.cuda.CUDAGraph()
            # explicit capture stream on this device: torch.cuda.graph's default capture stream is created once, on the
            # device that captured first, which breaks capturing on a second GPU in the same process
            with torch.cuda.graph(self.g, stream=s, capture_error_mode="thread_local"), torch.no_grad():
                self.static_out = fn(*self.static_in)
            torch.cuda.synchronize(dev)

    def __call__(self, *tensors):
        for dst, src in zip(self.static_in, tensors):
            dst.copy_(src, non_blocking=True)
        self.g.replay()
        return self.static_out


def _yolox_decode_cached(self, outputs, dtype):
    """= YOLOXHead.decode_outputs with the grids built once per (shape, dtype, device) and kept on the GPU"""
    key = (tuple(map(tuple, self.hw)), outputs.dtype, outputs.device)
    cache = self.__dict__.setdefault("_smmt_grid_cache", {})
    if key not in cache:
        grids, strides = [], []
        for (hs, ws), st in zip(self.hw, self.strides):
            yv, xv = torch.meshgrid([torch.arange(hs), torch.arange(ws)], indexing="ij")
            g = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(g)
            strides.append(torch.full((*g.shape[:2], 1), st))
        cache[key] = (torch.cat(grids, 1).to(outputs.device, outputs.dtype), torch.cat(strides, 1).to(outputs.device, outputs.dtype))
    grids, strides = cache[key]
    outputs[..., :2] = (outputs[..., :2] + grids) * strides
    outputs[..., 2:4] = torch.exp(outputs[..., 2:4]) * strides
    return outputs


# ---------------------------------------------------------------------------------------------------------- YOLOX
class FastYolox(torch.nn.Module):
    def __init__(self, model, dev, fp16=False, graphs=True, compile=False):
        super().__init__()
        self.m, self.dev, self.fp16, self.graphs = model, dev, fp16, graphs
        model.head.decode_outputs = types.MethodType(_yolox_decode_cached, model.head)
        self.cache = {}
        self.fwd = torch.compile(self._fwd, mode="max-autotune-no-cudagraphs", dynamic=False) if compile else self._fwd

    def _fwd(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            return self.m(x)["det_preds"].float()

    @torch.no_grad()
    def forward(self, x):
        x = x.float()
        if not self.graphs:
            return {"det_preds": self.fwd(x)}
        k = tuple(x.shape)
        if k not in self.cache:
            self.cache[k] = _Graphed(self.fwd, [x], self.dev)
        return {"det_preds": self.cache[k](x).clone()}


# ---------------------------------------------------------------------------------------------------------- TensorRT
class TrtGeo:
    """TensorRT engine of the GDRN geometry network (backbone + neck + geo head; built by tools/trt_build.py) run on
    PyTorch CUDA tensors. Returns the same (cx, cy, cz, vis_mask) as the PyTorch modules, class maps unselected."""

    def __init__(self, engine_path, dev, trt_path=None):
        import sys as _sys
        if trt_path and trt_path not in _sys.path:
            _sys.path.append(trt_path)
        import tensorrt as trt
        self.dev = dev
        self.log = trt.Logger(trt.Logger.ERROR)
        with torch.cuda.device(dev):
            self.rt = trt.Runtime(self.log)
            self.eng = self.rt.deserialize_cuda_engine(open(engine_path, "rb").read())
            self.ctx = self.eng.create_execution_context()
        self.outs = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors) if self.eng.get_tensor_name(i) != "x"]

    def __call__(self, x):
        x = x.contiguous().float()
        self.ctx.set_input_shape("x", tuple(x.shape)); self.ctx.set_tensor_address("x", x.data_ptr())
        out = {}
        for n in self.outs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=torch.float32, device=self.dev); out[n] = o
            self.ctx.set_tensor_address(n, o.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream(self.dev).cuda_stream)
        return out["cx"], out["cy"], out["cz"], out["mask"]


# ---------------------------------------------------------------------------------------------------------- GDRN
class FastGdrn(torch.nn.Module):
    """drop-in for est.gmodel in SmmtPose.pose_rgb (same keyword interface, returns coor_x/y/z + mask [+ rot/trans])"""

    def __init__(self, model, cfg, dev, fp16=False, graphs=True, need_rot=False, buckets=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16), compile=False):
        super().__init__()
        self.m, self.cfg, self.dev, self.fp16, self.graphs, self.need_rot = model, cfg, dev, fp16, graphs, need_rot
        self.trt = None
        self.geo = torch.compile(self._geo, mode="max-autotune-no-cudagraphs", dynamic=False) if compile else self._geo
        self.buckets = buckets
        self.cache = {}
        n = cfg.MODEL.POSE_NET
        self.nc, self.res = n.NUM_CLASSES, n.OUTPUT_RES
        assert n.GEO_HEAD.XYZ_CLASS_AWARE and n.GEO_HEAD.MASK_CLASS_AWARE, "fast path assumes class-aware heads"

    def _geo(self, x, cls):
        m = self.m
        if self.trt is not None:
            cx, cy, cz, vis_mask = self.trt(x)
            bs, ar = x.shape[0], torch.arange(x.shape[0], device=x.device)
            sel = lambda t, d: t.float().view(bs, self.nc, d, self.res, self.res)[ar, cls]  # noqa: E731
            return (sel(cx, m.xyz_out_dim // 3), sel(cy, m.xyz_out_dim // 3), sel(cz, m.xyz_out_dim // 3), sel(vis_mask, m.mask_out_dim // 2))
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            f = m.backbone(x)
            if m.neck is not None:
                f = m.neck(f)
            vis_mask, full_mask, cx, cy, cz, region = m.geo_head_net(f)
        bs, ar = x.shape[0], torch.arange(x.shape[0], device=x.device)
        sel = lambda t, d: t.float().view(bs, self.nc, d, self.res, self.res)[ar, cls]  # noqa: E731
        return (sel(cx, m.xyz_out_dim // 3), sel(cy, m.xyz_out_dim // 3), sel(cz, m.xyz_out_dim // 3), sel(vis_mask, m.mask_out_dim // 2))

    @torch.no_grad()
    def forward(self, x, roi_classes=None, **kw):
        if self.need_rot:  # direct rot/trans head requested (pose.solver == net): original forward
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                return self.m(x, roi_classes=roi_classes, **kw)
        n = x.shape[0]
        x = x.float(); cls = roi_classes.long()
        if not self.graphs or self.trt is not None:   # TensorRT: no CUDA graph (its enqueue is already one C++ call)
            o = self.geo(x, cls)
        else:
            b = next((b for b in self.buckets if b >= n), n)
            if b > n:  # pad with copies of the first roi; padded rows are dropped below
                x = torch.cat([x, x[:1].expand(b - n, -1, -1, -1)]); cls = torch.cat([cls, cls[:1].expand(b - n)])
            if b not in self.cache:
                self.cache[b] = _Graphed(self.geo, [x, cls], self.dev)
            o = [t[:n].clone() for t in self.cache[b](x, cls)]
        return dict(coor_x=o[0], coor_y=o[1], coor_z=o[2], mask=o[3])


# ---------------------------------------------------------------------------------------------------------- pose_rgb
def _pose_rgb_fast(self, bgr, K, dets):
    """= SmmtPose.pose_rgb with less host work: cached 2-D coordinate grid, uint8 crops normalised on the GPU (the
    config's mean is 0 and std 255), one upload for all per-roi scalars, one download for xyz / mask prob / pasted
    masks. Same crops, same network, same RANSAC-PnP call."""
    import cv2
    from core.utils.data_utils import crop_resize_by_warp_affine, get_2d_coord_np
    from detectron2.layers import paste_masks_in_image
    from lib.pysixd import misc
    if not dets:
        return []
    cfg, net = self.gcfg, self.gcfg.MODEL.POSE_NET
    H, W = bgr.shape[:2]
    K = np.asarray(K, np.float32)
    in_res, out_res = net.INPUT_RES, net.OUTPUT_RES
    cache = self.__dict__.setdefault("_fast_c2d", {})
    if (W, H) not in cache:
        cache[(W, H)] = np.ascontiguousarray(get_2d_coord_np(W, H, low=0, high=1).transpose(1, 2, 0))
    coord_2d = cache[(W, H)]
    n = len(dets)
    meta = np.zeros((n, 18), np.float32)      # cls, wh(2), ctr(2), ratio, ext(3), K(9)
    scales, ctrs, exts = [], [], []
    gpu_crop = getattr(self, "_gpu_crop", False)
    if gpu_crop:
        from core.utils.data_utils import get_affine_transform
        A = np.zeros((n, 2, 2, 3), np.float64)  # inverse affine (dst -> src) for the 256 image crop and the 64 coord crop
    else:
        imgs = np.empty((n, in_res, in_res, 3), np.uint8)
        c2d = np.empty((n, 2, out_res, out_res), np.float32)
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["bbox_xyxy"]
        ctr = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
        bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        scale = min(max(bh, bw) * cfg.INPUT.DZI_PAD_SCALE, max(H, W)) * 1.0
        if gpu_crop:
            for j, res_ in enumerate((in_res, out_res)):
                A[i, j] = cv2.invertAffineTransform(get_affine_transform(ctr, (scale, scale), 0, (res_, res_)))
        else:
            imgs[i] = crop_resize_by_warp_affine(bgr, ctr, scale, in_res, interpolation=cv2.INTER_LINEAR)
            c2d[i] = crop_resize_by_warp_affine(coord_2d, ctr, scale, out_res, interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
        ext = self.extent[d["obj_id"]]
        meta[i, 0] = self.obj_ids.index(d["obj_id"]); meta[i, 1:3] = (bw, bh); meta[i, 3:5] = ctr
        meta[i, 5] = out_res / scale; meta[i, 6:9] = ext; meta[i, 9:18] = K.reshape(9)
        scales.append(scale); ctrs.append(ctr); exts.append(ext)
    dev = self.dev
    mean = torch.as_tensor(cfg.MODEL.PIXEL_MEAN, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std = torch.as_tensor(cfg.MODEL.PIXEL_STD, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    m = torch.from_numpy(meta).to(dev)
    if gpu_crop:
        At = torch.from_numpy(A).to(dev)
        img_t = torch.from_numpy(np.ascontiguousarray(bgr)).to(dev).permute(2, 0, 1)[None].float()          # 1x3xHxW
        def warp(src, Ai, res_):   # = cv2.warpAffine(src, M, (res_, res_), INTER_LINEAR, BORDER_CONSTANT 0)
            ys, xs = torch.meshgrid(torch.arange(res_, dtype=torch.float64, device=dev), torch.arange(res_, dtype=torch.float64, device=dev), indexing="ij")
            sx = Ai[:, 0, 0, None, None] * xs + Ai[:, 0, 1, None, None] * ys + Ai[:, 0, 2, None, None]
            sy = Ai[:, 1, 0, None, None] * xs + Ai[:, 1, 1, None, None] * ys + Ai[:, 1, 2, None, None]
            g = torch.stack([(2 * sx + 1) / src.shape[-1] - 1, (2 * sy + 1) / src.shape[-2] - 1], -1).float()
            return torch.nn.functional.grid_sample(src.expand(Ai.shape[0], -1, -1, -1), g, mode="bilinear", padding_mode="zeros", align_corners=False)
        crop = torch.round(warp(img_t, At[:, 0], in_res)).clamp_(0, 255)                                     # uint8 rounding like cv2
        inp = (crop - mean) / std
        if (W, H) not in cache or not isinstance(cache.get(("t", W, H)), torch.Tensor):
            cache[("t", W, H)] = torch.from_numpy(coord_2d).to(dev).permute(2, 0, 1)[None]
        c2d_t = warp(cache[("t", W, H)], At[:, 1], out_res).contiguous()
        c2d = None
    else:
        inp = (torch.from_numpy(imgs).to(dev, non_blocking=False).permute(0, 3, 1, 2).float() - mean) / std
        c2d_t = torch.from_numpy(c2d).to(dev)
    out = self.gmodel(inp, roi_classes=m[:, 0].long(), roi_cams=m[:, 9:18].view(n, 3, 3), roi_whs=m[:, 1:3], roi_centers=m[:, 3:5],
                      resize_ratios=m[:, 5], roi_coord_2d=c2d_t, roi_coord_2d_rel=None, roi_extents=m[:, 6:9])
    import sys as _sys
    _inf = _sys.modules[type(self).__module__]       # the module SmmtPose came from (infer / smmt_pose.infer)
    get_out_coor, get_out_mask = _inf.get_out_coor, _inf.get_out_mask
    xyz = get_out_coor(cfg, out["coor_x"].float(), out["coor_y"].float(), out["coor_z"].float())
    mprob = get_out_mask(cfg, out["mask"].float())
    sc = torch.as_tensor(np.array(scales, np.float32), device=dev).view(n, 1); ct = torch.as_tensor(np.array(ctrs, np.float32), device=dev)
    masks = paste_masks_in_image(mprob[:, 0], torch.cat([ct - sc / 2, ct + sc / 2], 1), image_shape=(H, W), threshold=net.GEO_HEAD.MASK_THR_TEST)
    masks_t = masks.bool()
    xyz, mprob, masks = xyz.cpu().numpy(), mprob.cpu().numpy(), masks_t.cpu().numpy()
    if c2d is None:
        c2d = c2d_t.cpu().numpy()
    seed = self.S["pose"].get("pnp_seed")
    thr = self.S["pose"]["pnp_reproj_err_px"]; iters = self.S["pose"]["pnp_iters"]; mthr = net.GEO_HEAD.MASK_THR_TEST
    Kd = K.astype(np.float64)

    def pnp(i):   # one candidate; OpenCV releases the GIL and its RNG is per thread -> same result in any thread
        ext = exts[i]
        x = xyz[i].transpose(1, 2, 0).copy()
        for a_ in range(3):
            x[:, :, a_] = (x[:, :, a_] - 0.5) * ext[a_]
        c2 = c2d[i].transpose(1, 2, 0).copy(); c2[:, :, 0] *= W; c2[:, :, 1] *= H
        mp = np.squeeze(mprob[i])
        sel = (mp > mthr) & (np.abs(x[:, :, 0]) > 1e-4 * ext[0]) & (np.abs(x[:, :, 1]) > 1e-4 * ext[1]) & (np.abs(x[:, :, 2]) > 1e-4 * ext[2])
        if sel.sum() < 4:
            return None
        # v4: same solver as SmmtPose.run (RANSAC-SQPnP + fallbacks, seed handled inside); was hardcoded EPnP in v3
        return self._solve_pnp(np.ascontiguousarray(x[sel].reshape(-1, 3), np.float64), np.ascontiguousarray(c2[sel].reshape(-1, 2), np.float64), Kd)

    if self.S["pose"]["solver"] == "net":
        poses = [(out["rot"][i].float().cpu().numpy(), out["trans"][i].float().cpu().numpy()) for i in range(n)]
    elif n > 1 and getattr(self, "_pnp_pool", None) is not None:
        poses = list(self._pnp_pool.map(pnp, range(n)))
    else:
        poses = [pnp(i) for i in range(n)]
    res = []
    for i, d in enumerate(dets):
        if poses[i] is None:
            continue
        R, t = poses[i]
        if not np.isfinite(t).all() or t[2] <= 0:
            continue
        r = dict(d, name=self.names[d["obj_id"]], mask=masks[i], mask_t=masks_t[i])
        r.update(R=np.asarray(R, np.float64), t_mm=np.asarray(t, np.float64).reshape(3) * 1000.0)
        res.append(r)
    return res


# ---------------------------------------------------------------------------------------------------------- run on GPU
def _run_gpu(self, bgr, depth_raw=None, K=None, boxes=None, depth_scale_mm=None, depth_is_mm=False, timing=False):
    """= SmmtPose.run, with the depth converted on the GPU once and refine + verify of all candidates batched there
    (gpu_post.GpuPost). Same results, same return values."""
    import time as _t
    tm = {}
    sync = lambda: torch.cuda.synchronize(self.dev)  # noqa: E731
    K = np.asarray(K if K is not None else self.S["camera"]["K"], np.float64)
    dmm = None
    if depth_raw is not None:
        d = torch.from_numpy(np.ascontiguousarray(depth_raw)).to(self.dev, non_blocking=True)
        if depth_is_mm:
            dmm = d.to(torch.float64) * self.S["camera"]["depth_gain"]
        else:
            cs = self.S["camera"]; ds = cs["depth_scale_mm"] if depth_scale_mm is None else depth_scale_mm
            dmm = d.to(torch.float64) * ds * cs["depth_gain"]
    t0 = _t.perf_counter()
    if boxes is None:
        dets = self.detect(bgr)
    else:
        dets = [dict(obj_id=int(b[0]), bbox_xyxy=list(map(float, b[1])), score=float(b[2]) if len(b) > 2 else 1.0) for b in boxes]
    if timing: sync()
    tm["detect_ms"] = (_t.perf_counter() - t0) * 1e3
    t0 = _t.perf_counter()
    res = self.pose_rgb(bgr, K, dets)
    if timing: sync()
    tm["gdrn_pnp_ms"] = (_t.perf_counter() - t0) * 1e3
    t0 = _t.perf_counter()
    if res and dmm is not None:
        masks = torch.stack([r["mask_t"] if "mask_t" in r else torch.from_numpy(r["mask"]).to(self.dev) for r in res])
        self._gpu_post.refine_verify_all(res, K, dmm, masks)
    else:
        for r in res:
            r["t_rgb_mm"] = r["t_mm"].copy(); r["refined"] = False; r["accepted"] = True
    for r in res:
        r.pop("mask_t", None)
    tm["refine_verify_ms"] = (_t.perf_counter() - t0) * 1e3
    self.last_all, self.last_timing = res, tm
    out = []
    for o in self.obj_ids:
        ok = sorted([r for r in res if r["obj_id"] == o and r["accepted"]], key=lambda r: -r["score"])
        out += ok[: self.S["verify"]["max_per_obj"]]
    return (out, tm) if timing else out


# ---------------------------------------------------------------------------------------------------------- entry
def accelerate(est, graphs=True, fp16=None, fast_render=True, fast_pre=True, compile_gdrn=False, gpu_post=True, gpu_crop=False,
               trt_engine=None, trt_path=None, warm=True):
    """patch an SmmtPose instance in place and return it. fp16=None -> take detector.fp16 / pose.fp16 from settings."""
    if est.dev.type != "cuda" or getattr(est, "accelerated", None):
        return est
    # cudnn.benchmark stays off: its per-process autotuning picks different conv algorithms from run to run, which
    # changes the last bits and so some RANSAC-PnP poses; with the default heuristics results are reproducible.
    dev = est.dev
    with torch.cuda.device(dev):
        yfp = est.S["detector"].get("fp16", False) if fp16 is None else fp16
        gfp = est.S["pose"].get("fp16", False) if fp16 is None else fp16
        # the original loaders .half() the weights when detector/pose fp16 is set; autocast wants fp32 weights
        est.ymodel.float(); est.gmodel.float()
        est.S["detector"]["fp16"] = est.S["pose"]["fp16"] = False   # inputs stay fp32; autocast does the rest
        if compile_gdrn:
            fix_torch_compile()
        est.ymodel = FastYolox(est.ymodel, dev, fp16=yfp, graphs=graphs, compile=compile_gdrn)
        est.gmodel = FastGdrn(est.gmodel, est.gcfg, dev, fp16=gfp, graphs=graphs, need_rot=est.S["pose"]["solver"] == "net", compile=compile_gdrn)
        if trt_engine:
            est.gmodel.trt = TrtGeo(trt_engine, dev, trt_path)
        if fast_pre:
            est.pose_rgb = types.MethodType(_pose_rgb_fast, est)
            est._gpu_crop = gpu_crop
            from concurrent.futures import ThreadPoolExecutor
            est._pnp_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pnp")   # several candidates: PnP in parallel
        if gpu_post:
            import gpu_post as _gp  # smmt_pose/gpu_post.py
            _gp.GpuPost.Graphed = _Graphed
            est._gpu_post = _gp.GpuPost(est)
            est.run = types.MethodType(_run_gpu, est)
        if fast_render:
            import render_fast  # smmt_pose/ is on sys.path (infer.py puts it there)
            render_fast.install(est)
        if warm and graphs:  # capture the common shapes now, not on the first real frame
            h, w = est.S["camera"]["height"], est.S["camera"]["width"]
            est.detect(np.zeros((h, w, 3), np.uint8))
            if gpu_post:
                est._gpu_post.warm(w, h)
            for b in ((1, 2, 3) if not est.gmodel.need_rot else ()):   # the full-forward (solver: net) path is not graphed
                est.gmodel(torch.zeros(b, 3, est.gcfg.MODEL.POSE_NET.INPUT_RES, est.gcfg.MODEL.POSE_NET.INPUT_RES, device=dev),
                           roi_classes=torch.zeros(b, dtype=torch.long, device=dev))
    run0 = est.run

    def run(*x, **k):   # always on the estimator's own GPU (several estimators / threads / GPUs in one process)
        with torch.cuda.device(dev):
            return run0(*x, **k)
    est.run = run
    est.accelerated = dict(trt=bool(trt_engine), gpu_crop=gpu_crop, gpu_post=gpu_post, compile=compile_gdrn, graphs=graphs, fp16_det=yfp, fp16_pose=gfp, fast_render=fast_render, fast_pre=fast_pre)
    return est

"""End-to-end check of the package on a BOP-format take with ground truth (or on the bundled test_data/).

    python tools/validate_take.py --take test_data/take122347_female [--obj 1] [--every 1] [--realtime]

Runs the full cold pipeline per frame (YOLOX -> GDRN+PnP -> depth peak -> verify, no history), compares the accepted
pose of --obj with scene_gt.json and prints translation / rotation error, detection rate, ms per stage and peak VRAM.
--realtime uses the realtime settings (refine rerenders=1, 2000-face mesh).
--tracking feeds GDRN the box projected from the GT pose (stand-in for the joint-encoder pose; no detector).
Expected on take 12:23 (female, every frame): te median ~1.1 mm, re ~4 deg (see README).
"""
import argparse
import json
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch

PKG = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, PKG)
from smmt_pose.infer import SmmtPose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True, help="folder with rgb/ depth/ scene_camera.json scene_gt.json")
    ap.add_argument("--obj", type=int, default=1)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--tracking", action="store_true")
    ap.add_argument("--gt-z-offset", type=float, default=0.0,
                    help="mm added along the model z axis to the GT (male 08:46 rig mount: 1.67)")
    ap.add_argument("--gt-is-female-mount", action="store_true",
                    help="scene_gt holds the female (rig mount) pose; GT for --obj 2 = GT @ configs/female_male_assembly.json")
    a = ap.parse_args()
    ov = dict(depth_refine={"rerenders": 1, "decimated_faces": 2000}) if a.realtime else {}
    est = SmmtPose(PKG, **ov)
    cam = json.load(open(osp.join(a.take, "scene_camera.json")))
    gt = json.load(open(osp.join(a.take, "scene_gt.json")))
    F2M = np.array(json.load(open(osp.join(PKG, "configs/female_male_assembly.json")))["T_female_from_male_mated"])
    ims = sorted(int(k) for k in gt)[:: a.every]
    te, re, te_rgb, found, tms = [], [], [], 0, []
    n = 0
    if est.dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i, im in enumerate(ims):
        g = [x for x in gt[str(im)] if x["obj_id"] == (1 if a.gt_is_female_mount else a.obj)]
        if not g:
            continue
        n += 1
        T = np.eye(4)
        T[:3, :3] = np.array(g[0]["cam_R_m2c"]).reshape(3, 3); T[:3, 3] = g[0]["cam_t_m2c"]
        if a.gt_is_female_mount:
            T = T @ F2M
        T[:3, 3] += T[:3, :3] @ np.array([0, 0, a.gt_z_offset])
        gR, gt_t = T[:3, :3], T[:3, 3]
        bgr = cv2.imread(osp.join(a.take, "rgb", f"{im:06d}.png"))
        depth = cv2.imread(osp.join(a.take, "depth", f"{im:06d}.png"), cv2.IMREAD_UNCHANGED)
        K = np.array(cam[str(im)]["cam_K"]).reshape(3, 3)
        ds = cam[str(im)].get("depth_scale", None)
        boxes = [(a.obj, est.box_from_pose(a.obj, gR, gt_t, K))] if a.tracking else None
        t0 = time.perf_counter()
        res, tm = est.run(bgr, depth, K, boxes=boxes, depth_scale_mm=ds, timing=True)
        tm["total_ms"] = (time.perf_counter() - t0) * 1e3
        if i >= 3:  # warm-up
            tms.append(tm)
        r = [x for x in res if x["obj_id"] == a.obj]
        if not r:
            continue
        found += 1
        r = r[0]
        te.append(np.linalg.norm(r["t_mm"] - gt_t))
        te_rgb.append(np.linalg.norm(r["t_rgb_mm"] - gt_t))
        re.append(np.degrees(np.arccos(np.clip((np.trace(r["R"].T @ gR) - 1) / 2, -1, 1))))
    te, re, te_rgb = map(np.array, (te, re, te_rgb))
    print(f"take {a.take}  obj {a.obj}  frames with GT {n}  accepted {found} ({found / max(n, 1):.1%})"
          f"  mode {'tracking' if a.tracking else 'cold'}{' realtime' if a.realtime else ''}")
    if len(te):
        print(f"  te  median {np.median(te):.2f} mm  p90 {np.percentile(te, 90):.2f}  (RGB-only {np.median(te_rgb):.2f})")
        print(f"  re  median {np.median(re):.2f} deg p90 {np.percentile(re, 90):.2f}")
    for k in tms[0] if tms else []:
        print(f"  {k:18s} median {np.median([t[k] for t in tms]):6.1f} ms")
    if est.dev.type == "cuda":
        print(f"  peak VRAM allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved "
              f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB (+ ~300-500 MiB CUDA context)")


if __name__ == "__main__":
    main()

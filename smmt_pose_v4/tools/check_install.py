"""Install check on the bundled real frames (test_data/): accuracy vs AprilTag GT, per-frame agreement with the poses
recorded on the reference machine (RTX 5090), speed and VRAM.

    python tools/check_install.py            # PASS / FAIL summary
    python tools/check_install.py --write-expected   (reference machine only: rewrites test_data/expected.json)

Different GPUs / cuDNN versions change the network output in the last bits, which moves a few PnP poses slightly, so
the check compares statistics (median te within 0.15 mm of the reference, same accept rate within 3 %), not bits.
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

SETS = [  # name, folder, obj, gt is the female rig mount, GT z offset (mm)
    ("female_122347", "test_data/take122347_female", 1, False, 0.0),
    ("male_084638", "test_data/take084638_male", 2, True, 1.67),
]


def gt_pose(g, F2M, female_mount, zoff):
    T = np.eye(4)
    T[:3, :3] = np.array(g["cam_R_m2c"]).reshape(3, 3); T[:3, 3] = g["cam_t_m2c"]
    if female_mount:
        T = T @ F2M
    T[:3, 3] += T[:3, :3] @ np.array([0, 0, zoff])
    return T[:3, :3], T[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-expected", action="store_true")
    a = ap.parse_args()
    est = SmmtPose(PKG)
    dev = torch.cuda.get_device_name(0) if est.dev.type == "cuda" else "cpu"
    print(f"device: {dev} | torch {torch.__version__} | cudnn {torch.backends.cudnn.version()}")
    F2M = np.array(json.load(open(osp.join(PKG, "configs/female_male_assembly.json")))["T_female_from_male_mated"])
    exp_path = osp.join(PKG, "test_data/expected.json")
    expected = json.load(open(exp_path)) if osp.exists(exp_path) and not a.write_expected else None
    out, ok_all = {"device": dev}, True
    if est.dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for name, folder, obj, fm, zoff in SETS:
        root = osp.join(PKG, folder)
        cam = json.load(open(osp.join(root, "scene_camera.json")))
        gt = json.load(open(osp.join(root, "scene_gt.json")))
        frames, te, re, tms = {}, [], [], []
        for i, k in enumerate(sorted(gt, key=int)):
            g = [x for x in gt[k] if x["obj_id"] == (1 if fm else obj)]
            if not g:
                continue
            gR, gt_t = gt_pose(g[0], F2M, fm, zoff)
            bgr = cv2.imread(osp.join(root, "rgb", f"{int(k):06d}.png"))
            depth = cv2.imread(osp.join(root, "depth", f"{int(k):06d}.png"), cv2.IMREAD_UNCHANGED)
            K = np.array(cam[k]["cam_K"]).reshape(3, 3)
            t0 = time.perf_counter()
            res = est.run(bgr, depth, K, depth_scale_mm=cam[k].get("depth_scale"))
            if i >= 3:
                tms.append((time.perf_counter() - t0) * 1e3)
            r = [x for x in res if x["obj_id"] == obj]
            if r:
                r = r[0]
                te.append(float(np.linalg.norm(r["t_mm"] - gt_t)))
                re.append(float(np.degrees(np.arccos(np.clip((np.trace(r["R"].T @ gR) - 1) / 2, -1, 1)))))
                frames[k] = dict(R=r["R"].tolist(), t_mm=r["t_mm"].tolist())
            else:
                frames[k] = None
        s = dict(n=len(frames), accepted=sum(v is not None for v in frames.values()), te_med=float(np.median(te)),
                 re_med=float(np.median(re)), ms_med=float(np.median(tms)), frames=frames)
        line = (f"{name:14s} accepted {s['accepted']}/{s['n']}  te median {s['te_med']:.2f} mm  "
                f"re median {s['re_med']:.2f} deg  {s['ms_med']:.1f} ms/frame (cold, 1 part)")
        if expected:
            e = expected[name]
            both = [k for k in frames if frames[k] and e["frames"].get(k)]
            dt = [np.linalg.norm(np.array(frames[k]["t_mm"]) - e["frames"][k]["t_mm"]) for k in both]
            ok = abs(s["te_med"] - e["te_med"]) <= 0.15 and abs(s["accepted"] - e["accepted"]) <= 0.03 * s["n"]
            ok_all &= ok
            line += (f"\n{'':14s} reference {e['te_med']:.2f} mm, {e['accepted']}/{e['n']} | per-frame |dt| vs reference "
                     f"median {np.median(dt):.3f} mm, max {np.max(dt):.2f} -> {'PASS' if ok else 'FAIL'}")
        print(line)
        out[name] = s
    if est.dev.type == "cuda":
        print(f"peak VRAM (PyTorch) {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB reserved; "
              "whole process incl. CUDA context: see nvidia-smi (~1.3-1.6 GB)")
    if a.write_expected:
        json.dump(out, open(exp_path, "w"))
        print("wrote", exp_path)
    elif expected:
        print("RESULT:", "PASS" if ok_all else "FAIL")
        sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

"""Pose of every SMMT part in one RGB(+depth) frame, printed and drawn.

    python tools/demo.py --rgb test_data/take122347_female/rgb/000100.png \
                         --depth test_data/take122347_female/depth/000100.png [--K fx fy cx cy] [--out overlay.png]
    # tracking (no detector): box from a known pose, e.g. the robot joint encoders
    python tools/demo.py --rgb ... --depth ... --track-obj 1 --track-R r11 r12 ... r33 --track-t x y z
"""
import argparse
import os.path as osp
import sys

import cv2
import numpy as np

PKG = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, PKG)
from smmt_pose.infer import SmmtPose  # noqa: E402

COL = {1: (0, 200, 255), 2: (255, 120, 0)}


def draw(bgr, est, res, K):
    im = bgr.copy()
    for r in res:
        v, f = est.mesh_refine[r["obj_id"]] if len(est.mesh_refine[r["obj_id"]][1]) < 5000 else est.mesh[r["obj_id"]]
        P = v @ r["R"].T + r["t_mm"]
        uv = (P @ K.T)[:, :2] / P[:, 2:3]
        for tri in f[:: max(1, len(f) // 3000)]:
            cv2.polylines(im, [np.round(uv[tri]).astype(np.int32)], True, COL[r["obj_id"]], 1, cv2.LINE_AA)
        x1, y1, x2, y2 = map(int, r["bbox_xyxy"])
        cv2.rectangle(im, (x1, y1), (x2, y2), COL[r["obj_id"]], 1)
        cv2.putText(im, f"{r['name']} z={r['t_mm'][2]:.1f}mm", (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    COL[r["obj_id"]], 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--depth", help="uint16 D405 depth png aligned to the RGB (optional: RGB-only without it)")
    ap.add_argument("--depth-scale", type=float, default=None, help="mm per LSB (default from settings.yaml)")
    ap.add_argument("--K", type=float, nargs=4, metavar=("fx", "fy", "cx", "cy"))
    ap.add_argument("--out", default="overlay.png")
    ap.add_argument("--track-obj", type=int)
    ap.add_argument("--track-R", type=float, nargs=9)
    ap.add_argument("--track-t", type=float, nargs=3, help="mm")
    a = ap.parse_args()
    est = SmmtPose(PKG)
    bgr = cv2.imread(a.rgb)
    depth = cv2.imread(a.depth, cv2.IMREAD_UNCHANGED) if a.depth else None
    K = np.array(est.S["camera"]["K"], float)
    if a.K:
        K = np.array([[a.K[0], 0, a.K[2]], [0, a.K[1], a.K[3]], [0, 0, 1]], float)
    boxes = None
    if a.track_obj:
        boxes = [(a.track_obj, est.box_from_pose(a.track_obj, np.reshape(a.track_R, (3, 3)), a.track_t, K))]
    est.run(bgr, depth, K, boxes=boxes, depth_scale_mm=a.depth_scale)  # warm-up (first call builds CUDA kernels)
    res, tm = est.run(bgr, depth, K, boxes=boxes, depth_scale_mm=a.depth_scale, timing=True)
    print("timing:", {k: round(v, 1) for k, v in tm.items()})
    for r in est.last_all:
        np.set_printoptions(precision=4, suppress=True)
        print(f"{r['name']:6s} score {r['score']:.2f} accepted {r['accepted']} refined {r['refined']}  t_mm {r['t_mm']}"
              f"\n       R {r['R'].reshape(-1)}")
    cv2.imwrite(a.out, draw(bgr, est, res, K))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

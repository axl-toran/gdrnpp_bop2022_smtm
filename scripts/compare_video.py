"""4-way comparison video: raw detections | v3 EKF | v4 EKF | v4 adapted EKF, each in its own colour (2x2 grid, left),
plus all four silhouettes as outlines on one 2x-size frame (right).  Output 2560x960 @ 15 fps.
   python live/four_way_video.py OUT.mp4 [--frames 100,2350 --jpg DIR]"""
import os, sys, argparse, subprocess, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--rec", default=os.path.join(REPO, "data/session_20261126_201852"))
ap.add_argument("--root", default=os.path.join(REPO, "smmt_pose_v4")); ap.add_argument("--frames", default=""); ap.add_argument("--jpg")
ap.add_argument("--variants", help="JSON list of [name, [B,G,R], run dir, ekf npz or null]; default = the 4 below")
ap.add_argument("--segments", help="JSON file: [{f0, f1, ...}] -> only these frames (+-pad), with a segment caption")
ap.add_argument("--info", help="final ekf_poses npz (with collision/force_n/cam_bias): draw a force + collision tile"); ap.add_argument("--pad", type=int, default=10); ap.add_argument("--alpha", type=float, default=0.08)
a = ap.parse_args()
sys.path[:0] = [a.root, f"{a.root}/smmt_pose", HERE]
from smmt_pose.infer import SmmtPose
from render_batch import BatchRenderer
R_ = a.rec
# name, colour (BGR), dir with poses.npz, ekf_poses.npz path (None = raw detections); paths relative to the repo or absolute
RES = "results/session_20261126_201852"
V = [("v4 raw detection (no filter)", (60, 60, 255), f"{RES}/v4_raw", None),
     ("v4 EKF, kinematics only", (255, 150, 40), f"{RES}/v4_raw", f"{RES}/v4_ekf_kinematic/ekf_poses.npz"),
     ("v4 EKF, force-gated camera correction", (80, 220, 80), f"{RES}/v4_raw", f"{RES}/v4_ekf_force/ekf_poses.npz")]
if a.variants:
    import json as _j; V = [(n, tuple(c), d, e) for n, c, d, e in _j.loads(a.variants)]

def load(d, ekf):
    """-> {frame: [(obj, R_cam, t_cam_mm)]}"""
    out = {}
    d = os.path.join(REPO, d)
    if ekf is None:
        P = np.load(f"{d}/poses.npz")
        for i in np.where(P["miss"] == 0)[0]: out.setdefault(int(P["frame"][i]), []).append((int(P["obj"][i]), P["R_raw"][i], P["t_raw"][i]))
        return out
    E = np.load(os.path.join(REPO, ekf)); TCW = np.linalg.inv(E["T_wc"])
    for f, Rc, tc in zip(E["frame"], E["R_cam"], E["t_cam"]): out.setdefault(int(f), []).append((2, Rc, tc))
    for f, T in zip(E["lm_frame"], E["lm_T"]):
        Tc = TCW[f] @ T; out.setdefault(int(f), []).append((1, Tc[:3, :3], Tc[:3, 3]))
    return out
D = [load(d, e) for _, _, d, e in V]
K = np.load(os.path.join(REPO, V[0][2], "poses.npz"))["K"]; W, H = 640, 480
NF = int(max(max(x) for x in D if x)) + 1
est = SmmtPose(a.root, device="cuda:0"); BR = BatchRenderer("cuda:0")

def masks(f):
    """-> per variant: list of uint8 masks (one per part)"""
    jobs, own = [], []
    for v, dd in enumerate(D):
        for o, Rm, t in dd.get(f, []):
            if t[2] < 30: continue
            jobs.append((est.mesh_refine[o], Rm, t, (0, 0, W, H))); own.append(v)
    Z = BR.render(jobs, K, W, H) if jobs else []
    M = [[] for _ in V]
    for v, z in zip(own, Z):
        z = z.cpu().numpy() if hasattr(z, "cpu") else z; mk = (z > 0).astype(np.uint8) * 255
        if mk.any(): M[v].append(mk)
    return M

def bar(im, txt, col, y, h=28, s=0.6):
    cv2.rectangle(im, (0, y), (im.shape[1], y + h), (0, 0, 0), -1)
    cv2.rectangle(im, (6, y + 7), (20, y + h - 7), col, -1); cv2.putText(im, txt, (28, y + h - 9), 0, s, (255, 255, 255), 1, cv2.LINE_AA)

CAP = {}
INFO = None
if a.info:
    _I = np.load(a.info); INFO = dict(F=_I["force_n"], C=_I["collision"].astype(bool), B=np.linalg.norm(_I["cam_bias"], axis=1))
def info_tile(f):
    t = np.zeros((H, W, 3), np.uint8); F, C, B = INFO["F"], INFO["C"], INFO["B"]
    st = "COLLISION (camera correction on)" if C[f] else "free (kinematics trusted)"
    cv2.putText(t, f"frame {f}   t = {f / 15:.1f} s", (16, 34), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(t, f"gripper force {F[f]:5.1f} N", (16, 66), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(t, st, (16, 98), 0, 0.65, (0, 0, 255) if C[f] else (120, 220, 120), 2 if C[f] else 1, cv2.LINE_AA)
    cv2.putText(t, f"camera correction {B[f]:4.1f} mm", (16, 130), 0, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
    x0, x1, y0, y1 = 16, W - 16, 170, H - 40; span = 300   # +-10 s window
    fs = np.arange(f - span, f + span + 1); ok = (fs >= 0) & (fs < len(F)); xs = x0 + (fs - fs[0]) * (x1 - x0) / (2 * span)
    for i in np.where(ok & np.r_[C, False][np.clip(fs, 0, len(F))])[0]: cv2.line(t, (int(xs[i]), y0), (int(xs[i]), y1), (0, 0, 110), 2)
    fmax = 70.0; ys = lambda v: int(y1 - min(v, fmax) / fmax * (y1 - y0))
    for v in (20, 40, 60): cv2.line(t, (x0, ys(v)), (x1, ys(v)), (60, 60, 60), 1); cv2.putText(t, f"{v} N", (x1 - 44, ys(v) - 4), 0, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    pts = np.array([(int(xs[i]), ys(F[fs[i]])) for i in np.where(ok)[0]], np.int32)
    if len(pts) > 1: cv2.polylines(t, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
    bp = np.array([(int(xs[i]), ys(B[fs[i]] * 4)) for i in np.where(ok)[0]], np.int32)
    if len(bp) > 1: cv2.polylines(t, [bp], False, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.line(t, ((x0 + x1) // 2, y0), ((x0 + x1) // 2, y1), (255, 255, 0), 1)
    cv2.putText(t, "force N (white), camera correction x4 (yellow), red = collision, +-10 s", (16, H - 16), 0, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return t
def frame(f):
    img = cv2.imread(f"{R_}/cam0_rgb/{f:06d}.jpg")[:H]; M = masks(f); tiles = []
    for (nm, col, _, _), ms in zip(V, M):
        t = img.copy()
        for mk in ms:
            s = mk > 0; t[s] = ((1 - a.alpha) * t[s] + a.alpha * np.array(col)).astype(np.uint8)
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(t, cs, -1, col, 2, cv2.LINE_AA)
        bar(t, nm, col, H - 28); tiles.append(t)
    if INFO is not None and len(tiles) < 4: tiles.append(info_tile(f))
    while len(tiles) < 4:
        t = np.zeros((H, W, 3), np.uint8)
        for i, line in enumerate(CAP.get(f, "").split("\n")): cv2.putText(t, line, (16, 40 + 30 * i), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    big = cv2.resize(img, (2 * W, 2 * H), interpolation=cv2.INTER_LINEAR)
    big = (big * 0.75).astype(np.uint8)   # darken a bit so the outlines stand out
    for (nm, col, _, _), ms in zip(V, M):
        for mk in ms:
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(big, [c * 2 for c in cs], -1, col, 2, cv2.LINE_AA)
    cv2.rectangle(big, (0, 0), (2 * W, 34 + 26 * len(V)), (0, 0, 0), -1)
    cv2.putText(big, f"frame {f}   all silhouettes (outline)", (10, 26), 0, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    for i, (nm, col, _, _) in enumerate(V):
        y = 36 + 26 * i; cv2.rectangle(big, (12, y + 4), (40, y + 18), col, -1); cv2.putText(big, nm, (50, y + 17), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([grid, big])

if a.jpg:
    os.makedirs(a.jpg, exist_ok=True)
    for f in map(int, a.frames.split(",")): cv2.imwrite(f"{a.jpg}/four_{f:05d}.jpg", frame(f), [cv2.IMWRITE_JPEG_QUALITY, 88])
    sys.exit()
FR = list(range(NF))
if a.segments:
    import json as _j; FR = []
    for k, sg in enumerate(_j.load(open(a.segments))):
        for f in range(max(0, sg["f0"] - a.pad), min(NF, sg["f1"] + a.pad + 1)):
            FR.append(f); inside = sg["f0"] <= f <= sg["f1"]
            CAP[f] = (f"segment {k + 1}: frames {sg['f0']}-{sg['f1']}  ({sg['obj']})\n" + ("OFFSET SEGMENT (before fix)" if inside else "(context, +-%d frames)" % a.pad)
                      + f"\nbefore fix: EKF vs raw {sg['px_med']} px = {sg['mm_med']} mm\ncamera speed {sg['cam_speed']} mm/s")
VW = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{4 * W}x{2 * H}", "-r", "15", "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "veryfast", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
for f in FR:
    VW.stdin.write(frame(f).tobytes())
    if f % 500 == 0: print(f, flush=True)
VW.stdin.close(); VW.wait()

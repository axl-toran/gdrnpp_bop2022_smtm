"""Run the live wrist pipeline OFFLINE on a rec_session.py recording (cam0 = RIGHT wrist), every frame, same steps as
wrist_live.py defaults: detector every --detect-every frames (+ when nothing is tracked), else boxes from the tracked
poses -> GDRN + package checks -> occlusion re-check (rescue_batch) -> dedupe -> refine6d (2 iters, GPU) ->
tracking (gate 20 mm, max_miss 5) -> shown pose = weighted avg of the last 10 raw poses.
   python live/sess_detect.py REC [--cam 0] [--first 0] [--last -1] [--out DIR] [--no-video]
Writes DIR/poses.npz (one row per track per frame: frame, capture_ns, track id, obj, raw R/t, shown R/t, score,
occluded, detector-frame flag, miss count), DIR/frames.csv (per-frame mode, ms, n accepted), DIR/detect.mp4 (H.264)."""
import os, sys, time, argparse, subprocess, numpy as np, cv2
from collections import deque
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("rec", nargs="?", default=os.path.join(REPO, "data/session_20261126_201852")); ap.add_argument("--root", default=os.path.join(REPO, "smmt_pose_v4"))
ap.add_argument("--cam", type=int, default=0); ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=-1)
ap.add_argument("--out"); ap.add_argument("--no-video", action="store_true"); ap.add_argument("--detect-every", type=int, default=15)
ap.add_argument("--avg-n", type=int, default=10); ap.add_argument("--gate-mm", type=float, default=20.0)
ap.add_argument("--max-miss", type=int, default=5); ap.add_argument("--reset-deg", type=float, default=30.0)
ap.add_argument("--max-per-obj", type=int, default=3); ap.add_argument("--refine6d", type=int, default=2)
ap.add_argument("--K", type=float, nargs=4, default=[392.76715087890625, 392.2668151855469, 321.14630126953125, 241.7111358642578])   # cam0 = right wrist, robot camera_info
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [a.root, f"{a.root}/smmt_pose", HERE]
from depth_codec import decode_depth
from smmt_pose.infer import SmmtPose
from render_batch import BatchRenderer
import refine6d_gpu as G
from occlusion import rescue_batch, _iou
from scipy.spatial.transform import Rotation as Rot

R_ = a.rec; c = a.cam
fr = np.genfromtxt(f"{R_}/cam{c}_frames.csv", delimiter=",", names=True)
dc = np.genfromtxt(f"{R_}/cam{c}_depth.csv", delimiter=",", names=True)
OUT = a.out or f"{R_}/detect_cam{c}"; os.makedirs(OUT, exist_ok=True)
K = np.array([[a.K[0], 0, a.K[2]], [0, a.K[1], a.K[3]], [0, 0, 1.0]])
est = SmmtPose(a.root, device="cuda:0", verify={"max_per_obj": a.max_per_obj}, detector={"top_k_per_obj": max(3, a.max_per_obj)},
               depth_refine={"rerenders": 1, "decimated_faces": 2000})
BR = BatchRenderer("cuda:0")
if a.refine6d: G.use_compile(True); G.warmup(BR, est.mesh_refine[est.obj_ids[0]], K, 640, 480)
est.run(np.zeros((480, 640, 3), np.uint8), np.zeros((480, 640), np.uint16), K)
CAD_C = {1: np.array([0.0, 9.0075, -0.0888]), 2: np.array([0.0, 14.15, 4.45])}
COL = {1: (255, 160, 0), 2: (0, 200, 255)}; NM = {1: "female", 2: "male"}
W_ = np.linspace(0.1, 1.0, max(a.avg_n, 1))

class Track:
    _next = 1
    def __init__(t, r):
        t.id, Track._next = Track._next, Track._next + 1
        t.obj, t.hist, t.miss = r["obj_id"], deque(maxlen=max(a.avg_n, 1)), 0; t.add(r)
    def add(t, r):
        if t.hist and np.degrees(Rot.from_matrix(t.hist[-1][0].T @ r["R"]).magnitude()) > a.reset_deg: t.hist.clear()
        t.hist.append((r["R"], r["t_mm"].copy())); t.miss, t.score, t.occl = 0, r["score"], bool(r.get("occluded"))
    def last(t): return t.hist[-1]
    def avg(t):
        w = W_[-len(t.hist):]
        return (Rot.from_matrix(np.array([h[0] for h in t.hist])).mean(weights=w).as_matrix(),
                (w[:, None] * np.array([h[1] for h in t.hist])).sum(0) / w.sum())

def track_update(tracks, res):
    pairs = sorted((np.linalg.norm(tr.last()[1] - r["t_mm"]), i, j) for i, tr in enumerate(tracks) for j, r in enumerate(res) if tr.obj == r["obj_id"])
    ut, ur = set(), set()
    for d, i, j in pairs:
        if d > a.gate_mm or i in ut or j in ur: continue
        tracks[i].add(res[j]); ut.add(i); ur.add(j)
    for i, tr in enumerate(tracks):
        if i not in ut: tr.miss += 1
    return [tr for tr in tracks if tr.miss <= a.max_miss] + [Track(r) for j, r in enumerate(res) if j not in ur]

def draw(img, o, R, t, col, fill):
    z = BR.render([(est.mesh_refine[o], R, t, (0, 0, img.shape[1], img.shape[0]))], K, img.shape[1], img.shape[0])[0]
    z = z.cpu().numpy() if hasattr(z, "cpu") else z
    m = (z > 0).astype(np.uint8) * 255; sel = m > 0
    if fill: img[sel] = ((1 - fill) * img[sel] + fill * np.array(col)).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)

last = len(fr) - 1 if a.last < 0 else min(a.last, len(fr) - 1)
tracks, state, LOG, FLOG, VW = [], [], [], [], None
if not a.no_video:
    VW = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x480", "-r", "15",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", f"{OUT}/detect.mp4"], stdin=subprocess.PIPE)
T0 = time.time()
for n, fi in enumerate(range(a.first, last + 1)):
    bgr = cv2.imread(f"{R_}/cam{c}_rgb/{fi:06d}.jpg")
    di = int(fr["depth_idx"][fi]) if fr["depth_idx"][fi] == fr["depth_idx"][fi] else -1
    if bgr is None or di < 0: FLOG.append((fi, "SKIP", 0, 0)); continue
    bgr = bgr[:480]
    dep = decode_depth(open(f"{R_}/cam{c}_depth/{di:06d}.zst", "rb").read(), int(dc["w"][di]), int(dc["h"][di]), int(dc["codec"][di]))
    ds = float(dc["depth_scale_m"][di]) * 1000; H, W = dep.shape
    tq = time.perf_counter()
    run_det = n % max(a.detect_every, 1) == 0 or not state
    if run_det:
        dets = [(d["obj_id"], d["bbox_xyxy"], d["score"]) for d in est.detect(bgr)]
        for o, R, t in state:
            bb = est.box_from_pose(o, R, t, K, W, H)
            if not any(o2 == o and _iou(bb, b2) > 0.5 for o2, b2, _ in dets): dets.append((o, bb, 0.5))
        res = est.run(bgr, dep, K, boxes=dets, depth_scale_mm=ds) if dets else []; mode = "DET"
    else:
        res = est.run(bgr, dep, K, boxes=[(o, est.box_from_pose(o, R, t, K, W, H)) for o, R, t in state], depth_scale_mm=ds); mode = "TRACK"
    dmm = est.depth_mm(dep, ds)
    if res:
        cands = [x for x in est.last_all if not x["accepted"] and any(_iou(x["bbox_xyxy"], r["bbox_xyxy"]) > 0.05 for r in res)]
        if cands: res += rescue_batch(est, cands, res, K, dmm, BR)
    keep = []
    for r in sorted(res, key=lambda r: -r["score"]):
        if not any(q["obj_id"] == r["obj_id"] and (_iou(q["bbox_xyxy"], r["bbox_xyxy"]) > 0.5 or np.linalg.norm(q["t_mm"] - r["t_mm"]) < 10) for q in keep): keep.append(r)
    res = keep
    if a.refine6d and res:
        out, _ = G.refine_batch_gpu([dict(mesh=est.mesh_refine[r["obj_id"]], R=r["R"], t=r["t_mm"], box=r["bbox_xyxy"]) for r in res],
                                    bgr, dmm.astype(np.float32), K, BR, iters=a.refine6d, stride=3)
        for r, (R2, t2, ok) in zip(res, out):
            if ok: r["R"], r["t_mm"] = R2, t2
    tracks = track_update(tracks, res); state = [(tk.obj, *tk.last()) for tk in tracks]
    ms = (time.perf_counter() - tq) * 1e3
    cap = int(fr["rgb_capture_ns"][fi])
    for tk in tracks:
        Rr, tr_ = tk.last(); Rs, ts = tk.avg()
        LOG.append((fi, cap, tk.id, tk.obj, Rr, tr_, Rs, ts, tk.score, tk.occl, run_det, tk.miss))
    FLOG.append((fi, mode, ms, len(res)))
    if VW:
        v = bgr.copy()
        for tk in tracks:
            if tk.miss: continue
            Rs, ts = tk.avg(); draw(v, tk.obj, *tk.last(), (200, 200, 200), 0); draw(v, tk.obj, Rs, ts, COL[tk.obj], 0.4)
            ax = ((np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0], [0, 0, 20]]) - CAD_C[tk.obj]) @ Rs.T + ts) @ K.T; ax = ax[:, :2] / ax[:, 2:3]
            for kk, cc in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))): cv2.line(v, tuple(np.int32(ax[0])), tuple(np.int32(ax[kk])), cc, 2, cv2.LINE_AA)
            p = (ts @ K.T)[:2] / ts[2]
            cv2.putText(v, f"#{tk.id} {NM[tk.obj]}{' occl' if tk.occl else ''}", (int(p[0]) - 30, int(p[1]) - 60), 0, 0.45, COL[tk.obj], 1, cv2.LINE_AA)
        missing = [f"#{tk.id}" for tk in tracks if tk.miss]
        cv2.putText(v, f"frame {fi}  {mode}  {ms:.0f} ms  seen {len(res)}" + (f"  coasting {' '.join(missing)}" if missing else ""), (8, 20), 0, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"RIGHT wrist (cam{c})  t={(cap - int(fr['rgb_capture_ns'][a.first])) / 1e9:6.2f} s", (8, 20), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        VW.stdin.write(np.hstack([bgr, v]).tobytes())
    if n % 150 == 0:
        print(f"{fi}/{last}  {mode:5s} {ms:5.1f} ms  seen {len(res)}  tracks {[(tk.id, NM[tk.obj], tk.miss) for tk in tracks]}  {(time.time() - T0) / (n + 1) * 1e3:.0f} ms/frame wall", flush=True)
if VW: VW.stdin.close(); VW.wait()
f_, cap_, id_, ob_, Rr, tr_, Rs, ts, sc, oc, dt, mi = map(np.array, zip(*LOG))
np.savez(f"{OUT}/poses.npz", frame=f_, capture_ns=cap_, track=id_, obj=ob_, R_raw=Rr, t_raw=tr_, R_show=Rs, t_show=ts, score=sc,
         occluded=oc, det_frame=dt, miss=mi, K=K)
with open(f"{OUT}/frames.csv", "w") as g:
    g.write("frame,mode,ms,n_seen\n"); g.writelines(f"{x[0]},{x[1]},{x[2]:.2f},{x[3]}\n" for x in FLOG)
ms = np.array([x[2] for x in FLOG if x[1] != "SKIP"]); ns = np.array([x[3] for x in FLOG if x[1] != "SKIP"])
print(f"\ndone {len(FLOG)} frames in {time.time() - T0:.0f} s -> {OUT}")
print(f"pipeline ms: median {np.median(ms):.1f}  p95 {np.percentile(ms, 95):.1f}   parts seen per frame: " +
      "  ".join(f"{k}:{(ns == k).sum()}" for k in np.unique(ns)))
for tid in np.unique(id_):
    s = id_ == tid; seen = s & (mi == 0)
    print(f"track #{tid} {NM[int(ob_[s][0])]:6s} frames {f_[s].min()}-{f_[s].max()}  seen {seen.sum()}  coasting {(s & (mi > 0)).sum()}  occluded {(seen & oc).sum()}")

"""MuJoCo joint-state playback next to the real wrist video, with the world-frame EKF result placed in the scene.
Run ekf_world.py on RUN_DIR first (needs RUN_DIR/ekf_poses.npz with landmark history, and the EKF video for the overlay).
Panels (1280x960):  real + EKF overlay (from --ekf-video)   | MuJoCo wrist_cam_r: robot + EKF parts (solid) + raw dets (red ghost)
                    MuJoCo outside view of the right arm     | 50/50 blend real / MuJoCo wrist view
   python live/ekf_mujoco_video.py RUN_DIR --ekf-video ekf_v4.mp4 --out mj_v4.mp4 [--label v4] [--start 0 --end N]"""
import os, sys, math, argparse, subprocess, numpy as np, cv2
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
ap = argparse.ArgumentParser(); ap.add_argument("run", help="dir with ekf_poses.npz"); ap.add_argument("--poses", help="dir with poses.npz (default: RUN)"); ap.add_argument("--ekf-video", required=True); ap.add_argument("--out", required=True)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--rec", default=os.path.join(REPO, "data/session_20261126_201852")); ap.add_argument("--label", default="")
ap.add_argument("--models", default=os.path.join(REPO, "smmt_pose_v4/models")); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--xml", default=os.path.join(REPO, "model/sg2_mujoco_calib/ffw_bg2_smtm.xml"))
ap.add_argument("--jpg", help="write single frames to this folder instead of a video (comma list in --frames)"); ap.add_argument("--frames", default="")
a = ap.parse_args()
CACHE = os.path.expanduser("~/.cache/smmt_mj"); os.makedirs(CACHE, exist_ok=True)

def ply_to_stl(src, dst):
    with open(src, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"): hdr += f.readline()
        h = hdr.decode().split("\n"); nv = int(next(l for l in h if l.startswith("element vertex")).split()[-1])
        nf = int(next(l for l in h if l.startswith("element face")).split()[-1]); nprop = sum(1 for l in h if l.startswith("property float"))
        V = np.frombuffer(f.read(nv * nprop * 4), np.float32).reshape(nv, nprop)[:, :3]
        F = np.frombuffer(f.read(nf * 13), dtype=np.dtype([("n", "u1"), ("i", "<i4", 3)]))["i"]
    T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])); rec["n"], rec["v"] = n, T
    with open(dst, "wb") as g: g.write(b"\0" * 80); g.write(np.uint32(len(F)).tobytes()); g.write(rec.tobytes())
for o in (1, 2):
    if not os.path.exists(f"{CACHE}/obj_{o}.stl"): ply_to_stl(f"{a.models}/obj_{o:06d}.ply", f"{CACHE}/obj_{o}.stl")

E = np.load(f"{a.run}/ekf_poses.npz"); P = np.load(f"{a.poses or a.run}/poses.npz"); K = E["K"]; TWC = E["T_wc"]; NF = len(TWC)
male = {int(f): T for f, T in zip(E["frame"], E["T_world"])}; mstat = {int(f): s for f, s in zip(E["frame"], E["status"])}
lms = {}
for f, T, s in zip(E["lm_frame"], E["lm_T"], E["lm_seen"]): lms.setdefault(int(f), []).append((T, bool(s)))
raw = {}
for i in np.where(P["miss"] == 0)[0]:
    f = int(P["frame"][i]); T = np.eye(4); T[:3, :3] = P["R_raw"][i]; T[:3, 3] = P["t_raw"][i]; raw.setdefault(f, []).append((int(P["obj"][i]), TWC[f] @ T))
J = np.load(f"{a.rec}/cam0_joints_at_rgb.npz"); names = list(J["names"]); pos = J["position"]; valid = J["valid"]; fv = int(np.argmax(valid))

spec = mujoco.MjSpec.from_file(a.xml)
spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
SLOTS = {"ekf1": (1, 4, [0.15, 0.5, 1.0, 1]), "ekf2": (2, 1, [1.0, 0.8, 0.1, 1]),
         "raw1": (1, 4, [1.0, 0.15, 0.15, 0.35]), "raw2": (2, 2, [1.0, 0.15, 0.15, 0.35])}
for o in (1, 2): spec.add_mesh(name=f"smmt{o}", file=f"{CACHE}/obj_{o}.stl", scale=[0.001] * 3)
for key, (o, n, rgba) in SLOTS.items():
    for k in range(n):
        b = spec.worldbody.add_body(name=f"{key}_{k}", mocap=True, pos=[0, 0, -10])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"smmt{o}", rgba=rgba, contype=0, conaffinity=0)
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
spec.worldbody.add_light(pos=[1.5, 0, 2], dir=[-1, 0, -1], diffuse=[0.4, 0.4, 0.4])
m = spec.compile(); d = mujoco.MjData(m)
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam_r")
m.cam_fovy[cam] = math.degrees(2 * math.atan(240 / K[1, 1]))   # D405 vertical FOV from K
m.vis.map.znear = 0.005 / m.stat.extent
jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper_r_joint1"); jlo, jhi = m.jnt_range[jaw]
jad = [(i, nm, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)) for i, nm in enumerate(names)]
jad = [(i, nm, j) for i, nm, j in jad if j >= 0]
mid = {f"{key}_{k}": m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{key}_{k}")] for key, (_, n, _) in SLOTS.items() for k in range(n)}
r = mujoco.Renderer(m, 480, 640); OPT = mujoco.MjvOption(); OPT.sitegroup[:] = 0
CV = np.diag([1.0, -1.0, -1.0])
# outside view: free camera looking at the female map centre from the robot's right-front, above
ctr = np.mean([T[:3, 3] for T, _ in lms[max(lms)]], 0) / 1000
FREE = mujoco.MjvCamera(); FREE.type = mujoco.mjtCamera.mjCAMERA_FREE; FREE.lookat[:] = ctr; FREE.distance = 0.5; FREE.azimuth = 160; FREE.elevation = -25

def place(key, k, T):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, T[:3, :3].reshape(-1)); d.mocap_pos[mid[f"{key}_{k}"]] = T[:3, 3] / 1000; d.mocap_quat[mid[f"{key}_{k}"]] = q
def label(im, txt, y=0, h=26, s=0.55):
    cv2.rectangle(im, (0, y), (640, y + h), (0, 0, 0), -1); cv2.putText(im, txt, (8, y + h - 7), 0, s, (255, 255, 255), 1, cv2.LINE_AA)

def frame(f, ekf_img):
    q = pos[f if valid[f] else fv]
    for i, nm, j in jad:
        v = q[i]
        if nm == "gripper_r_joint1": v = np.clip(0.7858 * v - 0.7602, jlo, jhi)   # real -> model jaw map (calibrated model README)
        d.qpos[m.jnt_qposadr[j]] = v
    d.mocap_pos[:] = [0, 0, -10]
    for k, (T, _) in enumerate(lms.get(f, [])[:4]): place("ekf1", k, T)
    if f in male: place("ekf2", 0, male[f])
    c = {1: 0, 2: 0}
    for o, T in raw.get(f, []):
        key = f"raw{o}"
        if c[o] < SLOTS[key][1]: place(key, c[o], T); c[o] += 1
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam, scene_option=OPT); sim = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    r.update_scene(d, camera=FREE, scene_option=OPT); out = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    real = cv2.imread(f"{a.rec}/cam0_rgb/{f:06d}.jpg")[:480]
    blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
    t = (int(J["rgb_capture_ns"][f]) - int(J["rgb_capture_ns"][0])) / 1e9
    label(sim, f"MuJoCo wrist_cam_r, joint states  t={t:.1f}s  male: {mstat.get(f, '-')}")
    cv2.putText(sim, "solid = EKF (blue female map, yellow male)   red ghost = raw detection", (8, 44), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    label(out, "MuJoCo outside view (same joint states, same parts)"); label(blend, "50/50 blend real / MuJoCo wrist view")
    jt = "arm_r " + " ".join(f"{q[names.index(f'arm_r_joint{k}')]:+.2f}" for k in range(1, 8)) + f"  grip {q[names.index('gripper_r_joint1')]:.2f}" + ("" if valid[f] else "  (no joints yet)")
    label(out, jt, 454, 26, 0.42)
    return np.vstack([np.hstack([ekf_img, sim]), np.hstack([out, blend])])

cap = cv2.VideoCapture(a.ekf_video)
def ekf_at(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f) if f != int(cap.get(cv2.CAP_PROP_POS_FRAMES)) else None
    ok, both = cap.read(); return both[:, 640:].copy() if ok else np.zeros((480, 640, 3), np.uint8)
if a.jpg:
    os.makedirs(a.jpg, exist_ok=True)
    for f in map(int, a.frames.split(",")): cv2.imwrite(f"{a.jpg}/mj_{f:05d}.jpg", frame(f, ekf_at(f)), [cv2.IMWRITE_JPEG_QUALITY, 88])
    sys.exit()
end = NF if a.end < 0 else a.end
VW = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x960", "-r", "15", "-i", "-",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "veryfast", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
for f in range(a.start, end):
    VW.stdin.write(frame(f, ekf_at(f)).tobytes())
    if f % 500 == 0: print(f, flush=True)
VW.stdin.close(); VW.wait()

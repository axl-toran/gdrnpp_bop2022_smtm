"""World-frame filtering of a sess_detect.py run (offline), camera pose from MuJoCo FK of ffw_bg2_smtm.xml + /joint_states.

* Camera pose T_wc per colour frame: wrist_cam_r of the MuJoCo model at the joint positions interpolated to the frame's
  capture time (cam0_joints_at_rgb.npz). Before the first joint message the first valid pose is used.
* Females: static landmarks in the world. Each detection (camera -> world) updates the nearest landmark (gate 30 mm and
  Mahalanobis); unmatched detections start a tentative landmark; 5 recent detections that agree with each other but sit
  > 6 mm from the landmark move it there in one step (female pushed, no slow creep); confirmed after 30 hits (gated from the 3rd hit; dropped if it rejects more detections than it accepts). Confirmed landmarks are drawn
  every frame they project into the image, detected or not.
* Distance weighting (--zscale 1, --zref 100 mm): s = camera z / zref, clamped 0.6..2. Detection noise std x s (depth x s^2),
  kinematic/process noise std / s: the closer the camera, the more the detection is trusted over the prediction.
* Camera offset (--cambias 1): kinematics error, which comes from physical collisions. Fitted ONLY inside collision windows:
  --force right_ee_force_est.npz (gripper force, hysteresis) and/or --collision [[f0, f1], ...]. Without either, the kinematics
  are always trusted.
* Male: error-state EKF on SE(3) in the world, no velocity state (no 10-frame lag). Two motion hypotheses per frame:
    held  : moves with right_gripper_site (T_ws(k) T_ws(k-1)^-1), process noise 1 mm / 1 deg per frame
    mated : static in the world (sits in a female), process noise 0.3 mm / 0.3 deg
  With a measurement the hypothesis with the smaller Mahalanobis distance is used; without one, mated if the male is
  within 15 mm of a confirmed female, else held. Measurements outside the chi2 gate (6 dof, 99.9 %) are rejected;
  5 rejected frames in a row that agree with each other (< 8 mm, < 8 deg) re-initialise the filter.
   python live/ekf_world.py RUN_DIR [--rec REC] [--root DEPLOY] [--label TEXT] [--video OUT.mp4]
Writes RUN_DIR/ekf_poses.npz and the video: left = pipeline avg-10 (from RUN_DIR/detect.mp4), right = EKF / world map."""
import os, sys, argparse, subprocess, json, numpy as np, cv2
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
from scipy.spatial.transform import Rotation as Rot
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("run", help="dir with poses.npz (+ detect.mp4 for --video)"); ap.add_argument("--rec", default=os.path.join(REPO, "data/session_20261126_201852"))
ap.add_argument("--out", help="output dir for ekf_poses.npz / ekf_stats.json (default: RUN)")
ap.add_argument("--root", default=os.path.join(REPO, "smmt_pose_v4")); ap.add_argument("--label", default="")
ap.add_argument("--zref", type=float, default=100.0); ap.add_argument("--zscale", type=int, default=0)
ap.add_argument("--cambias", type=int, default=1); ap.add_argument("--cb-q", type=float, default=1.0); ap.add_argument("--cb-gate", type=float, default=8.0)
ap.add_argument("--cb-tau", type=float, default=45.0)   # frames
ap.add_argument("--cb-rot", type=float, default=180.0)   # deg: only detections whose rotation agrees with the map feed the offset
ap.add_argument("--cb-speed", type=float, default=0.0)  # mm/s: only fit while the camera moves slower than this (0 = no limit)
ap.add_argument("--force", help="right_ee_force_est.npz: per-frame collision flag from the gripper force (hysteresis), gates --cambias")
ap.add_argument("--f-on", type=float, default=1.0); ap.add_argument("--f-abs", type=float, default=40.0)   # on: > median + f_on*sigma or > f_abs N
ap.add_argument("--f-off", type=float, default=0.3); ap.add_argument("--f-hold", type=int, default=45)    # off: < median + f_off*sigma for f_hold frames
ap.add_argument("--f-pre", type=int, default=20); ap.add_argument("--f-post", type=int, default=10)       # pad windows (frames)
ap.add_argument("--collision", help="JSON [[f0, f1], ...]: frames where the arm is in physical collision (kinematics unreliable).\n  With --cambias 1 the camera offset is only fitted inside these windows (and decays to 0 outside); without it, everywhere.")
ap.add_argument("--video"); ap.add_argument("--xml", default=os.path.join(REPO, "model/sg2_mujoco_calib/ffw_bg2_smtm.xml"))
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [a.root, f"{a.root}/smmt_pose", HERE]

# ---------- camera + gripper-site poses from MuJoCo FK ----------
P = np.load(f"{a.run}/poses.npz"); K = P["K"]; NF = int(P["frame"].max()) + 1
J = np.load(f"{a.rec}/cam0_joints_at_rgb.npz"); names = list(J["names"]); valid = J["valid"]
m = mujoco.MjModel.from_xml_path(a.xml); d = mujoco.MjData(m)
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam_r"); site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_gripper_site")
jad = [(i, m.jnt_qposadr[j]) for i, n in enumerate(names) if (j := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)) >= 0]
CV = np.diag([1.0, -1.0, -1.0])
TWC = np.zeros((NF, 4, 4)); TWS = np.zeros((NF, 4, 4)); fv = int(np.argmax(valid))
for f in range(NF):
    q = J["position"][f if valid[f] else fv]
    for i, adr in jad: d.qpos[adr] = q[i]
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    TWC[f] = np.eye(4); TWC[f, :3, :3] = d.cam_xmat[cam].reshape(3, 3) @ CV; TWC[f, :3, 3] = d.cam_xpos[cam] * 1000
    TWS[f] = np.eye(4); TWS[f, :3, :3] = d.site_xmat[site].reshape(3, 3); TWS[f, :3, 3] = d.site_xpos[site] * 1000

# ---------- measurements per frame (world) ----------
meas = {}   # f -> list of (obj, T_camera); converted to the world in the main loop (after the camera-offset correction)
for i in np.where(P["miss"] == 0)[0]:
    f = int(P["frame"][i]); T = np.eye(4); T[:3, :3] = P["R_raw"][i]; T[:3, 3] = P["t_raw"][i]
    meas.setdefault(f, []).append((int(P["obj"][i]), T))
TWC_FK = TWC.copy(); BIAS = np.zeros((NF, 3))

def deg(x): return np.radians(x)
def boxminus(Tm, Te):   # innovation [rot (rad, world left), pos (mm)]
    return np.r_[Rot.from_matrix(Tm[:3, :3] @ Te[:3, :3].T).as_rotvec(), Tm[:3, 3] - Te[:3, 3]]
def boxplus(T, dx):
    T = T.copy(); T[:3, :3] = Rot.from_rotvec(dx[:3]).as_matrix() @ T[:3, :3]; T[:3, 3] += dx[3:]; return T
TCW = np.linalg.inv(TWC)
def zs(f, T):   # distance scale s = camera-frame z / ZREF (1 at --zref mm), clamped; 1 everywhere with --zscale 0
    return float(np.clip((TCW[f] @ T)[2, 3] / a.zref, 0.6, 2.0)) if a.zscale else 1.0
def Rmeas(f, T):   # detection noise at ZREF: camera frame 3 deg rot, 2/2/3 mm pos (x, y, z), rotated into the world.
    # Closer = trust the detection more: rot and x/y std ~ s, depth std ~ s^2 (stereo depth error grows with z^2)
    s = zs(f, T); Rwc = TWC[f, :3, :3]; S = np.zeros((6, 6))
    S[:3, :3] = Rwc @ np.diag([deg(3 * s)] * 3) ** 2 @ Rwc.T; S[3:, 3:] = Rwc @ np.diag([2.0 * s, 2.0 * s, 3.0 * s * s]) ** 2 @ Rwc.T; return S
def Q(r_deg, p_mm, s=1.0):   # process (kinematic prediction) noise; std / s: closer = trust the kinematics less
    return np.diag([deg(r_deg / s) ** 2] * 3 + [(p_mm / s) ** 2] * 3)
GATE = 22.46   # chi2(6) 99.9 %
def maha(nu, S): return float(nu @ np.linalg.solve(S, nu))
def update(T, Pc, Tm, Rm):
    nu = boxminus(Tm, T); S = Pc + Rm; Kg = Pc @ np.linalg.inv(S)
    return boxplus(T, Kg @ nu), (np.eye(6) - Kg) @ Pc

# ---------- female landmarks ----------
class LM:
    _n = 0
    def __init__(s, T, f): LM._n += 1; s.uid = LM._n; s.T, s.P, s.hits, s.rej, s.last, s.recent, s.snaps = T.copy(), Rmeas(f, T) * 4, 1, 0, f, [], 0
    def ok(s): return s.hits >= 30 and s.rej < s.hits and not any(   # confirmed, consistent, and not a
        l is not s and l.hits > s.hits and np.linalg.norm(l.T[:3, 3] - s.T[:3, 3]) < 25 for l in LMS)  # split copy of a stronger one
LMS = []
SNAP_N, SNAP_MM = 5, 6.0
def fem_step(f, dets):
    used = []
    for T in dets:
        best, bd = None, 1e9
        for l in LMS:
            if l in used: continue
            dp = np.linalg.norm(T[:3, 3] - l.T[:3, 3])
            if dp < 30 and dp < bd: best, bd = l, dp
        if best is None: LMS.append(LM(T, f)); used.append(LMS[-1]); continue
        best.recent = (best.recent + [(f, T)])[-SNAP_N:]   # female moved (pushed) or map is off: once the last SNAP_N
        rs = [r for g, r in best.recent if f - g < 3 * SNAP_N]   # detections agree with each other but not with the map,
        if best.hits >= 30 and len(rs) == SNAP_N:            # move the landmark there in one step instead of creeping
            pm = np.mean([r[:3, 3] for r in rs], 0)
            if np.linalg.norm(pm - best.T[:3, 3]) > SNAP_MM and max(np.linalg.norm(r[:3, 3] - pm) for r in rs) < SNAP_MM / 2:
                best.T = rs[-1].copy(); best.T[:3, 3] = pm; best.P = Rmeas(f, best.T); best.recent = []; best.snaps += 1
                best.last = f; used.append(best); continue
        Rf = Rmeas(f, T); Pp = best.P + Q(0.05, 0.05, zs(f, T)); S = Pp + Rf
        if best.hits >= 3 and maha(boxminus(T, best.T), S) > GATE: best.rej += 1; used.append(best); continue   # outlier: keep the map
        best.T, best.P = update(best.T, Pp, T, Rf); best.hits += 1; best.last = f; used.append(best)
    return used

# ---------- male EKF ----------
mT, mP, mode, rej = None, None, "held", []
OUT = []   # per frame: (male T or None, mode, status, [(lmT, seen)])
COLL = None; FORCE_N = None
def force_collision(path):
    """collision flag per camera frame from the gripper force estimate: on when |F| (2 Hz LP) > 20 s median + f_on*sigma or
    > f_abs N; stays on until it has been < median + f_off*sigma for f_hold frames; padded by f_pre / f_post frames."""
    from scipy.ndimage import median_filter
    Fz = np.load(path); tc = J["rgb_capture_ns"]; ft = Fz["stamp_ns"]; fn = Fz["F_obs_lp2hz_norm"]; sg = Fz["sigma_obs"]
    base = median_filter(fn, size=2001, mode="nearest")
    fF, fB, fS = (np.interp(tc, ft, x) for x in (fn, base, sg))
    on_ = (fF > fB + a.f_on * fS) | (fF > a.f_abs); low = fF < fB + a.f_off * fS
    c = np.zeros(len(tc), bool); state, quiet = False, 0
    for f in range(len(tc)):
        if on_[f]: state, quiet = True, 0
        elif state: quiet = quiet + 1 if low[f] else 0; state = quiet < a.f_hold
        c[f] = state
    out = c.copy()
    for f in np.where(c)[0]: out[max(0, f - a.f_pre):f + a.f_post + 1] = True
    return out[:NF], fF[:NF]
if a.force:
    COLL, FORCE_N = force_collision(a.force)
if a.collision:
    COLL = np.zeros(NF, bool)
    for f0, f1 in json.load(open(a.collision)): COLL[max(0, f0):min(NF, f1 + 1)] = True
cb, cP = np.zeros(3), np.eye(3) * 4.0   # camera offset (camera frame, mm) and its covariance
CB_R = np.diag([2.0, 2.0, 3.0]) ** 2
for f in range(NF):
    if a.cambias:   # kinematics error: the static females seen consistently offset -> shift the camera, not the map
        cb = cb * np.exp(-1.0 / a.cb_tau)   # decays to 0: only short-lived kinematics error, the map keeps the long-term position
        cP = cP + np.eye(3) * a.cb_q ** 2
        slow = a.cb_speed <= 0 or (f > 0 and np.linalg.norm(TWC_FK[f, :3, 3] - TWC_FK[f - 1, :3, 3]) * 15 < a.cb_speed)
        conf0 = [l for l in LMS if l.ok()] if COLL is not None and COLL[f] and slow else []; TCWf = np.linalg.inv(TWC_FK[f])   # only in collision windows
        for o, Tc in meas.get(f, []):
            if o != 1 or not conf0: continue
            c = [(TCWf @ l.T)[:3, 3] + cb for l in conf0]; j = int(np.argmin([np.linalg.norm(x - Tc[:3, 3]) for x in c]))
            r = Tc[:3, 3] - c[j]
            drot = np.degrees(Rot.from_matrix((TCWf[:3, :3] @ conf0[j].T[:3, :3]).T @ Tc[:3, :3]).magnitude())
            if np.linalg.norm(r) < a.cb_gate and drot < a.cb_rot:
                Kb = cP @ np.linalg.inv(cP + CB_R); cb = cb + Kb @ r; cP = (np.eye(3) - Kb) @ cP
        Tb = np.eye(4); Tb[:3, 3] = cb; TCW[f] = Tb @ TCWf; TWC[f] = np.linalg.inv(TCW[f]); BIAS[f] = cb
    fd = [(o, TWC[f] @ Tc) for o, Tc in meas.get(f, [])]; fem = [T for o, T in fd if o == 1]; mal = [T for o, T in fd if o == 2]
    seen = fem_step(f, fem)
    conf = [l for l in LMS if l.ok()]
    status = "none"
    if mT is None:
        if mal: mT, mP, status = mal[0].copy(), Rmeas(f, mal[0]) * 2, "init"
    else:
        # held: moves with right_gripper_site; site and camera are both on arm_r_link7, so this equals the (offset-corrected) camera motion
        dS = (TWC[f] @ TCW[f - 1] if a.cambias else TWS[f] @ np.linalg.inv(TWS[f - 1])) if f else np.eye(4)
        sm = zs(f, mT)
        hyp = {"held": (dS @ mT, mP + Q(1.0, 1.0, sm)), "mated": (mT.copy(), mP + Q(0.3, 0.3, sm))}
        if mal:
            cand = [(maha(boxminus(Tm, Th), Ph + Rmeas(f, Tm)), hn, Tm) for Tm in mal for hn, (Th, Ph) in hyp.items()]
            md, mode, Tm = min(cand, key=lambda x: x[0]); Th, Ph = hyp[mode]; Rm = Rmeas(f, Tm)
            if md <= GATE:
                mT, mP = update(Th, Ph, Tm, Rm); rej = []; status = "upd"
            else:
                mT, mP = Th, Ph; rej.append(Tm); status = "rej"
                if len(rej) >= 5 and all(np.linalg.norm(r[:3, 3] - rej[-1][:3, 3]) < 8 and
                                         np.degrees(Rot.from_matrix(r[:3, :3] @ rej[-1][:3, :3].T).magnitude()) < 8 for r in rej[-5:]):
                    mT, mP, rej, status = rej[-1].copy(), Rmeas(f, rej[-1]) * 2, [], "reinit"
        else:
            near = any(np.linalg.norm(l.T[:3, 3] - mT[:3, 3]) < 15 for l in conf)
            mode = "mated" if near else "held"; mT, mP = hyp[mode]; status = "pred"
    OUT.append((None if mT is None else mT.copy(), mode, status, [(l.T.copy(), l in seen, l.uid) for l in conf]))

# ---------- save + stats ----------
fm = [f for f in range(NF) if OUT[f][0] is not None]
Rc = np.array([(np.linalg.inv(TWC[f]) @ OUT[f][0])[:3, :3] for f in fm]); tc = np.array([(np.linalg.inv(TWC[f]) @ OUT[f][0])[:3, 3] for f in fm])
OUTD = a.out or a.run; os.makedirs(OUTD, exist_ok=True)
np.savez(f"{OUTD}/ekf_poses.npz", frame=np.array(fm), R_cam=Rc, t_cam=tc, T_world=np.array([OUT[f][0] for f in fm]),
         mode=np.array([OUT[f][1] for f in fm]), status=np.array([OUT[f][2] for f in fm]), T_wc=TWC, T_wc_fk=TWC_FK, cam_bias=BIAS, K=K, collision=(COLL if COLL is not None else np.zeros(NF, bool)), force_n=(FORCE_N if FORCE_N is not None else np.zeros(NF)),
         lm_frame=np.array([f for f in range(NF) for _ in OUT[f][3]], int), lm_id=np.array([i for f in range(NF) for _, _, i in OUT[f][3]], np.int64),
         lm_T=np.array([T for f in range(NF) for T, _, _ in OUT[f][3]]).reshape(-1, 4, 4), lm_seen=np.array([s for f in range(NF) for _, s, _ in OUT[f][3]], bool))
jump = np.degrees(Rot.from_matrix(np.transpose(Rc[:-1], (0, 2, 1)) @ Rc[1:]).magnitude())
st = [OUT[f][2] for f in fm]
S = dict(male_jumps_gt5=int((jump > 5).sum()), male_jumps_gt10=int((jump > 10).sum()), male_jump_p99=round(float(np.percentile(jump, 99)), 2),
         male_rejected=st.count("rej"), male_reinit=st.count("reinit"), male_predicted_only=st.count("pred"),
         mated_frames=sum(OUT[f][1] == "mated" for f in fm), female_landmarks=len([l for l in LMS if l.ok()]),
         female_landmark_world_mm=[np.round(l.T[:3, 3], 1).tolist() for l in LMS if l.ok()],
         female_landmark_hits=[l.hits for l in LMS if l.ok()], female_snaps=[l.snaps for l in LMS if l.ok()], zscale=a.zscale, zref=a.zref, cambias=a.cambias, collision_frames=int(COLL.sum()) if COLL is not None else 0,
         collision_windows=[[int(x[0]), int(x[-1])] for x in np.split(np.where(COLL)[0], np.where(np.diff(np.where(COLL)[0]) > 1)[0] + 1)] if COLL is not None and COLL.any() else [],
         cam_bias_mm_p50=round(float(np.median(np.linalg.norm(BIAS, axis=1))), 2), cam_bias_mm_p95=round(float(np.percentile(np.linalg.norm(BIAS, axis=1), 95)), 2))
json.dump(S, open(f"{OUTD}/ekf_stats.json", "w"), indent=1); print(json.dumps(S))

# ---------- video ----------
if a.video:
    from smmt_pose.infer import SmmtPose
    from render_batch import BatchRenderer
    est = SmmtPose(a.root, device="cuda:0"); BR = BatchRenderer("cuda:0")
    CAD_C = {1: np.array([0.0, 9.0075, -0.0888]), 2: np.array([0.0, 14.15, 4.45])}
    def draw(img, o, T, col, fill, thick=1):
        R, t = T[:3, :3], T[:3, 3]
        if t[2] < 30: return False
        z = BR.render([(est.mesh_refine[o], R, t, (0, 0, 640, 480))], K, 640, 480)[0]; z = z.cpu().numpy() if hasattr(z, "cpu") else z
        mk = (z > 0).astype(np.uint8) * 255; sel = mk > 0
        if not sel.any(): return False
        if fill: img[sel] = ((1 - fill) * img[sel] + fill * np.array(col)).astype(np.uint8)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cs, -1, col, thick, cv2.LINE_AA)
        ax = ((np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0], [0, 0, 20]]) - CAD_C[o]) @ R.T + t) @ K.T; ax = ax[:, :2] / ax[:, 2:3]
        for kk, cc in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))): cv2.line(img, tuple(np.int32(ax[0])), tuple(np.int32(ax[kk])), cc, 2, cv2.LINE_AA)
        return True
    cap = cv2.VideoCapture(f"{a.run}/detect.mp4")
    VW = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x480", "-r", "15", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", a.video], stdin=subprocess.PIPE)
    fr = np.genfromtxt(f"{a.rec}/cam0_frames.csv", delimiter=",", names=True)
    for f in range(NF):
        ok, both = cap.read(); left = both[:, 640:].copy() if ok else np.zeros((480, 640, 3), np.uint8)
        v = cv2.imread(f"{a.rec}/cam0_rgb/{f:06d}.jpg")[:480]; Tcw = np.linalg.inv(TWC[f])
        mT, mode, status, lms = OUT[f]; nmap = 0
        for lT, sn, _ in lms:
            if sn: draw(v, 1, Tcw @ lT, (255, 160, 0), 0.4)
            elif draw(v, 1, Tcw @ lT, (255, 210, 120), 0, 2): nmap += 1
        if mT is not None:
            col = (0, 200, 255) if status in ("upd", "init", "reinit") else (0, 140, 255)
            draw(v, 2, Tcw @ mT, col, 0.4 if status != "pred" else 0.15)
        txt = f"frame {f}  EKF  male: {mode} / {({'upd': 'measured', 'rej': 'REJECTED det', 'pred': 'no det, predicted', 'init': 'init', 'reinit': 're-init', 'none': '-'})[status]}"
        cv2.putText(v, txt, (8, 20), 0, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(v, f"females from world map: {len(lms)}  (outline only = not detected this frame: {nmap})", (8, 42), 0, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        for im, t in ((left, f"{a.label} pipeline avg-10"), (v, f"{a.label} EKF, world frame (MuJoCo FK camera)")):
            cv2.rectangle(im, (0, 452), (640, 480), (0, 0, 0), -1); cv2.putText(im, t, (8, 471), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        VW.stdin.write(np.hstack([left, v]).tobytes())
        if f % 500 == 0: print(f, flush=True)
    VW.stdin.close(); VW.wait()

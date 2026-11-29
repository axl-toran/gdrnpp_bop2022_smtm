"""Evaluate EKF variants against the raw detections of the same run.

Per variant:
  male    : shown frame-to-frame jumps (>5 / >10 deg, p99), rejected / predicted-only frames, distance from raw (p90)
  female  : map vs raw detection in pixels (median, p90, frames > 15 px)
  offset segments: >= 10 frames where the shown pose sits consistently (same direction, median > 8 px over 15 frames)
            off the raw detection - i.e. kinematics and detection disagree
  force   : (optional) for each offset segment, the gripper force above its 20 s median, in sigma
Also writes a plot of force vs the female disagreement (with --plot).

   python scripts/evaluate.py                      # repo defaults: v4_raw + v4_ekf_kinematic + v4_ekf_force
   python scripts/evaluate.py --ekf name=path/to/ekf_poses.npz ... --out results/.../summary.json --plot fig.png
"""
import os, sys, json, argparse, numpy as np
from scipy.spatial.transform import Rotation as Rot
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results/session_20261126_201852")
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=f"{RES}/v4_raw", help="dir with poses.npz (raw detections)")
ap.add_argument("--ekf", nargs="*", default=[f"kinematic={RES}/v4_ekf_kinematic/ekf_poses.npz", f"force={RES}/v4_ekf_force/ekf_poses.npz"])
ap.add_argument("--rec", default=os.path.join(REPO, "data/session_20261126_201852"))
ap.add_argument("--out", default=f"{RES}/summary.json"); ap.add_argument("--plot", default=f"{RES}/force_vs_kinematics.png")
a = ap.parse_args()
P = np.load(f"{a.raw}/poses.npz"); K = P["K"]
px = lambda p: (K @ p)[:2] / (K @ p)[2]
ang = lambda A, B: np.degrees(Rot.from_matrix(np.transpose(A, (0, 2, 1)) @ B).magnitude())

# gripper force on camera frames (optional)
FORCE = None
fpath = f"{a.rec}/right_ee_force_est.npz"
if os.path.exists(fpath):
    from scipy.ndimage import median_filter
    Fz = np.load(fpath); tc = np.load(f"{a.rec}/cam0_joints_at_rgb.npz")["rgb_capture_ns"]
    fn = Fz["F_obs_lp2hz_norm"]; base = median_filter(fn, size=2001, mode="nearest")
    FORCE = dict(F=np.interp(tc, Fz["stamp_ns"], fn), dev=np.interp(tc, Fz["stamp_ns"], fn - base), sig=np.interp(tc, Fz["stamp_ns"], Fz["sigma_obs"]),
                 t=(tc - Fz["stamp_ns"][0]) / 1e9, ft=(Fz["stamp_ns"] - Fz["stamp_ns"][0]) / 1e9, fn=fn, base=base, fsig=Fz["sigma_obs"])

def evaluate(path):
    E = np.load(path); TWC = E["T_wc"]; TCW = np.linalg.inv(TWC); NF = len(TWC); out = {}
    # male
    Rc = E["R_cam"]; jump = ang(Rc[:-1], Rc[1:]); st = list(E["status"])
    idx = {int(f): i for i, f in enumerate(E["frame"])}; dt = []
    for i in np.where((P["obj"] == 2) & (P["miss"] == 0))[0]:
        f = int(P["frame"][i])
        if f in idx: dt.append(np.linalg.norm(E["t_cam"][idx[f]] - P["t_raw"][i]))
    out["male"] = dict(jumps_gt5=int((jump > 5).sum()), jumps_gt10=int((jump > 10).sum()), jump_p99_deg=round(float(np.percentile(jump, 99)), 2),
                       rejected=st.count("rej"), predicted_only=st.count("pred"), dist_from_raw_p90_mm=round(float(np.percentile(dt, 90)), 2))
    # female + offset vectors per frame (male and female)
    lmf = {}
    for f, T in zip(E["lm_frame"], E["lm_T"]): lmf.setdefault(int(f), []).append(T)
    rows = {1: {}, 2: {}}
    for k in np.where(P["miss"] == 0)[0]:
        f = int(P["frame"][k]); o = int(P["obj"][k]); tr = P["t_raw"][k]
        if o == 2:
            if f not in idx: continue
            te = E["t_cam"][idx[f]]
        else:
            c = [(TCW[f] @ T)[:3, 3] for T in lmf.get(f, [])]
            if not c: continue
            j = int(np.argmin([np.linalg.norm(x - tr) for x in c]))
            if np.linalg.norm(c[j] - tr) > 30: continue
            te = c[j]
        v = px(tr) - px(te)
        if f not in rows[o] or np.linalg.norm(v) < np.linalg.norm(rows[o][f][0]): rows[o][f] = (v, np.linalg.norm(tr - te))
    fpx = np.array([np.linalg.norm(v) for v, _ in rows[1].values()])
    out["female"] = dict(px_median=round(float(np.median(fpx)), 2), px_p90=round(float(np.percentile(fpx, 90)), 2), frames_gt15px=int((fpx > 15).sum()))
    segs = []
    for o, nm in ((2, "male"), (1, "female")):
        fr = np.array(sorted(rows[o])); V = np.array([rows[o][f][0] for f in fr]); n = np.linalg.norm(V, axis=1); bad = np.zeros(len(fr), bool)
        for i in range(len(fr)):
            vv = V[max(0, i - 7):i + 8]
            if len(vv) >= 8 and np.median(np.linalg.norm(vv, axis=1)) > 8 and np.linalg.norm(vv.mean(0)) / np.linalg.norm(vv, axis=1).mean() > 0.8: bad[i] = True
        i = 0
        while i < len(fr):
            if not bad[i]: i += 1; continue
            j = i
            while j + 1 < len(fr) and bad[j + 1] and fr[j + 1] - fr[j] <= 5: j += 1
            if fr[j] - fr[i] >= 9:
                f0, f1 = int(fr[i]), int(fr[j]); sg = dict(obj=nm, f0=f0, f1=f1, px_median=round(float(np.median(n[i:j + 1])), 1),
                                                          mm_median=round(float(np.median([rows[o][int(f)][1] for f in fr[i:j + 1]])), 1))
                if FORCE is not None:
                    sg["force_dev_sigma"] = round(float(FORCE["dev"][f0:f1 + 1].max() / FORCE["sig"][f0:f1 + 1].mean()), 1)
                    sg["force_max_N"] = round(float(FORCE["F"][f0:f1 + 1].max()), 1)
                segs.append(sg)
            i = j + 1
    out["offset_segments"] = segs; out["offset_segment_frames"] = int(sum(s["f1"] - s["f0"] + 1 for s in segs))
    if "collision" in E.files and E["collision"].any():
        c = np.where(E["collision"])[0]; out["collision_windows"] = [[int(x[0]), int(x[-1])] for x in np.split(c, np.where(np.diff(c) > 1)[0] + 1)]
    out["_fres"] = (np.array(sorted(rows[1])), fpx_by_frame(rows[1], NF))
    return out

def fpx_by_frame(r, NF):
    x = np.full(NF, np.nan)
    for f, (v, _) in r.items(): x[f] = np.linalg.norm(v)
    return x

S = {}
for spec in a.ekf:
    name, path = spec.split("=", 1); S[name] = evaluate(path)
print(f"{'variant':12s} {'male >5/>10 deg':>16s} {'p99':>6s} {'rej':>5s} {'pred':>5s} {'raw p90 mm':>10s} | {'female px med/p90':>18s} {'>15px':>6s} | offset segs (frames)")
for n, s in S.items():
    m, fe = s["male"], s["female"]
    print(f"{n:12s} {m['jumps_gt5']:>8d} / {m['jumps_gt10']:<5d} {m['jump_p99_deg']:6.2f} {m['rejected']:5d} {m['predicted_only']:5d} {m['dist_from_raw_p90_mm']:10.2f} | "
          f"{fe['px_median']:8.1f} / {fe['px_p90']:<7.1f} {fe['frames_gt15px']:6d} | {len(s['offset_segments'])} ({s['offset_segment_frames']})")
    for sg in s["offset_segments"]: print("      ", sg)
if a.out:
    json.dump({n: {k: v for k, v in s.items() if not k.startswith("_")} for n, s in S.items()}, open(a.out, "w"), indent=1); print("->", a.out)
if a.plot and FORCE is not None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1 + len(S), 1, figsize=(15, 3 + 2.5 * len(S)), sharex=True)
    ax[0].plot(FORCE["ft"], FORCE["fn"], "k", lw=.7, label="|F| 2 Hz LP"); ax[0].plot(FORCE["ft"], FORCE["base"], "C0", lw=1, label="20 s median")
    ax[0].fill_between(FORCE["ft"], FORCE["base"], FORCE["base"] + FORCE["fsig"], color="C0", alpha=.2, label="+1 sigma"); ax[0].set_ylabel("gripper force N"); ax[0].legend(fontsize=8)
    for x, (n, s) in zip(ax[1:], S.items()):
        x.plot(FORCE["t"], s["_fres"][1], ".", ms=2); x.set_ylim(0, 50); x.set_ylabel(f"{n}\nfemale vs raw px")
        for sg in s["offset_segments"]: x.axvspan(FORCE["t"][sg["f0"]], FORCE["t"][sg["f1"]], color="C1", alpha=.3)
        for w in s.get("collision_windows", []): [y.axvspan(FORCE["t"][w[0]], FORCE["t"][w[1]], color="r", alpha=.08) for y in (ax[0], x)]
    ax[-1].set_xlabel("t (s)"); ax[0].set_title("orange = offset segments, red = collision windows (force-gated variant)", loc="left", fontsize=10)
    plt.tight_layout(); plt.savefig(a.plot, dpi=72); print("->", a.plot)

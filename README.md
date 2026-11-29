# SMMT connector pose — v4 release + single-session test bench

6-DoF pose of the SMMT male / female connector from the right-wrist D405, plus a world-frame EKF that combines the
detections with the robot kinematics (MuJoCo FK) and the gripper force estimate. Everything needed to re-run and
evaluate the 2026-11-26 test session is in this repo; raw images, depth and weights are fetched separately.

```
SMMT_BUNDLE_URL=<bundle url> bash fetch_large_files.sh   # raw RGB + depth + weights (1.13 GB tar, SHA256-checked), not in git
                               # or: --tar <downloaded tar>  /  --local <recording dir> <weights dir>
bash run_all.sh                # EKF variants + evaluation (CPU, ~1 min, works without the large files)
bash run_all.sh --videos       # + comparison video (GPU)
bash run_all.sh --detect       # + re-run v4 detection on all 4503 frames first (GPU)
```

## Result (session 2026-11-26, 4503 frames @ 15 fps, male held in the right gripper, 3 females)

Three variants of v4, all in `results/session_20261126_201852/`:

| | `v4_raw` | `v4_ekf_kinematic` | `v4_ekf_force` (**final**) |
|---|---|---|---|
| what | detector + tracker, no filter | world EKF, kinematics always trusted | same, camera corrected inside force-detected collisions |
| male shown jumps > 10° / > 5° | (raw: 89 spikes > 10°, 14 > 20°) | 0 / 5 | 0 / 5 |
| male distance from raw, p90 | – | 0.48 mm | 0.47 mm |
| female vs raw detection, median / p90 | – | 1.9 / 6.1 px | **1.7 / 4.5 px** |
| female frames > 15 px off the raw detection | – | 76 | **15** |
| segments where EKF and detection disagree consistently | – | 10 (217 frames) | **3 (40 frames)** |

(female px: per frame, best-matching female; `scripts/evaluate.py`, `summary.json`.)

The 3 segments left in the final variant (frames 2120–2132, 2787–2796, 3644–3660) have no force (≤ 0.4 σ): there the
detection is wrong and the kinematics are right, so not correcting is intended. The other 7 coincide with the
insertions, where the force estimate shows 39–64 N and the arm deflects (kinematics off by 2.5–4.3 mm).
`force_vs_kinematics.png` shows both over time.

## Layout

```
smmt_pose_v4/          detector + pose package: v4 (SQPnP) + local speed-ups (see smmt_pose_v4/LOCAL_CHANGES.md)
                       README.md = the package manual; env/install.sh = inference env; weights/ fetched
                       (training-only gdrnpp tools/smmt scripts are not included)
model/sg2_mujoco_calib/  FFW SG2 SMTM MuJoCo model, real-camera calibrated 2026-11-27 (README_CALIB.md):
                       ffw_bg2_smtm.xml (+ assets/), camera_r_final_v3.json, jaw_boot.json, render_wrist_cam.py
data/session_20261126_201852/
  meta.json            recording summary (clock, rates, latencies)
  cam0_rgb.csv         per colour frame: idx, capture_ns (robot clock), recv_ns, bytes
  cam0_depth.csv       per depth frame: idx, stamp_ns, w, h, codec, depth_scale_m (1e-4 m / unit)
  cam0_frames.csv      colour <-> depth pairing (depth_idx, depth_minus_rgb_ms)
  cam0_rgb/ cam0_depth/  (fetched) 000000.jpg ... / 000000.zst ...; decode depth with scripts/depth_codec.py
  joint_states/states.npz  all 29,781 /joint_states msgs @ 100 Hz: stamp_ns, recv_ns, position/velocity/effort [N, 25], names
  joint_states/index.json  joint names, row layout, latency stats
  cam0_joints_at_rgb.npz   joint positions interpolated to each colour frame (rgb_capture_ns, position [4503, 25], valid)
  right_ee_force_est.{csv,npz,json}  external force on the right gripper from joint efforts (load-cell calibrated
                       model, weak direction dropped), per joint_states msg; *_lp2hz = zero-phase 2 Hz (offline);
                       sigma_obs ~13 N 1σ. Frame / sign / method / caveats in the .json.
results/session_20261126_201852/
  v4_raw/              poses.npz (per accepted part per frame: frame, track, obj 1=female 2=male, R_raw, t_raw [mm],
                       R_show/t_show = avg-10, score, occluded, miss), frames.csv (mode DET/TRACK, ms, n_seen)
  v4_ekf_kinematic/    ekf_poses.npz + ekf_stats.json
  v4_ekf_force/        ekf_poses.npz + ekf_stats.json (+ collision flag, force, camera correction per frame)
  summary.json, force_vs_kinematics.png
scripts/
  sess_detect.py       v4 detection + tracking replay of a session -> poses.npz, frames.csv, detect.mp4
  ekf_world.py         world-frame EKF (below) -> ekf_poses.npz, ekf_stats.json [, --video]
  evaluate.py          metrics + offset segments + force correlation -> summary.json, plot
  compare_video.py     side-by-side video: variants in colour + all outlines overlaid + force/collision panel
  ekf_mujoco_video.py  MuJoCo joint-state playback (wrist cam + outside view) with the EKF parts placed in the scene
  depth_codec.py, render_batch.py (Triton silhouette renderer), refine6d_gpu.py, occlusion.py  (helpers)
```

`ekf_poses.npz`: `frame, R_cam, t_cam` (male in the camera frame, mm), `T_world, mode (held/mated), status
(upd/rej/pred/init)`, `T_wc` (camera pose used, mm, OpenCV axes), `T_wc_fk` (raw FK), `cam_bias` (camera correction,
mm), `collision, force_n`, `lm_frame, lm_id, lm_T, lm_seen` (female map per frame), `K`.

## The EKF (`scripts/ekf_world.py`)

- **Camera pose** per frame: MuJoCo FK of `model/sg2_mujoco_calib/ffw_bg2_smtm.xml` (`wrist_cam_r`) at the joint
  positions interpolated to the image capture time. Detections are moved to the world with it.
  Detection noise 3° / 2, 2, 3 mm (camera x, y, z); gate χ²(6) 99.9 % = 22.46.
- **Females**: static world landmarks. Nearest within 30 mm is updated (gated from the 3rd hit); shown after 30 hits
  if consistent; a landmark within 25 mm of a stronger one is dropped as a duplicate; if 5 recent detections agree
  (< 3 mm) but sit > 6 mm from the map, it jumps there (no slow creep).
- **Male**: SE(3) EKF, no velocity state. Per frame the better of two motions: *held* (moves with the camera /
  gripper, both on arm_r_link7; 1 mm / 1° per frame) or *mated* (static in the world; 0.3 / 0.3). Outliers are
  rejected; 5 agreeing rejections in a row re-initialise.
- **Camera correction** (`--cambias 1`, default) — only inside **collision windows**: `--force right_ee_force_est.npz`
  (|F| 2 Hz > 20 s median + 1σ or > 40 N; ends after 3 s back below median + 0.3σ; padded −20 / +10 frames) or
  `--collision [[f0, f1], ...]`. There a 3-dof camera offset (≤ 1 mm/frame, decays over 45 frames) is fitted to the
  confirmed females (< 8 mm off), so the overlay follows the detection instead of the deflected arm. Without force /
  collision input the kinematics are trusted everywhere (= `v4_ekf_kinematic`).
- Off by default, kept for experiments: `--zscale 1` (distance-weighted noise; measured worse here).

## Environment

`smmt_pose_v4/env/install.sh` (conda, torch 2.7.1 cu128) + `requirements_scripts.txt` (mujoco 3.17, scipy, matplotlib,
triton) + system libzstd, ffmpeg. Committed results were made with python 3.10.22 / torch 2.7.1+cu128 / mujoco 3.17.0 on
an RTX 4060 Ti. `ekf_world.py` and `evaluate.py` need no GPU; detection and the videos do.

## Provenance and caveats

- `v4_raw` was produced with the plain v4 package (`runtime.accelerate` off). Re-running with this repo's package
  (accelerated) gives equivalent results, not bit-identical (RANSAC sampling): 13 vs 14 male spikes > 20°.
- MuJoCo model: calibrated SG2 bundle 2026-11-27 (camera mount ±1 mm / 1° vs CAD, fovy 62.886°, jaw map
  `model = 0.7858·real − 0.7602`); see `model/sg2_mujoco_calib/README_CALIB.md`.
- Force estimate: noise ~13 N 1σ; the 2 Hz columns are zero-phase (offline). A live version needs a causal filter.
- The EKF runs offline on recorded detections; the live pipeline does not use its prediction yet.
- ~13 mm shift of the mating-spot female during insertion (frames 2250–2450, 4423–4503) coincides with the force
  peaks: most likely arm deflection under load, handled by the camera correction.

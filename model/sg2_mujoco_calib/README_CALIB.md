# FFW SG2 SMTM MuJoCo model - real-camera calibrated (2026-11-27)

`ffw_bg2_smtm.xml` = the v3 bundle model with the real-footage calibration applied, mirroring the Isaac assets
(`camera_r_final.json` + `FFW_SG2_SMTM_v3b.usd`). Original: `ffw_bg2_smtm.before_calib.xml`; changes: `ffw_bg2_smtm.diff`.

| Item | Before | After |
|---|---|---|
| `camera_r_link` pose (wrist D405 colour) | CAD mount | `rgb_cam_in_link7` of `camera_r_final_v3.json` (depth ICP + RGB fit + user roll -1.75 deg): t (0.68,-0.06,0.75) mm, rot (-0.71,0.84,1.15) deg vs CAD |
| `wrist_cam_r` fovy | 58 | 62.886 (640x480, mean f 392.52, centred = Isaac K_EFF) |
| `r_grip_top_visual` | CAD | visual mesh shifted -1.308 mm along the hinge axis (`jaw_boot.json`); collision/joint/inertia unchanged, as in the USD |
| `gripper_r_joint1` range / ctrlrange | -0.56898 .. 0.16598 | -0.75 .. 0.16598 (real jaw opens past the CAD stop) |

Real -> model jaw: `gripper_r_joint1_model = 0.7858 * gripper_r_joint1_real - 0.7602` (used in `render_wrist_cam.py`).
Check vs 20 real frames (gripper silhouette edge distance): old 7.07 px -> new 4.15 px (clipped at 8 px: 4.64 -> 2.84), see `verify.json`.
Load from any directory with MjSpec and an absolute meshdir, or run from this folder (meshdir="assets").

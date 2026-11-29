#!/usr/bin/env bash
# Reproduce the v4 results of the test session.
#   bash run_all.sh            # EKF variants + evaluation (CPU only, no large files needed)
#   bash run_all.sh --videos   # + comparison video (needs fetch_large_files.sh and a CUDA GPU)
#   bash run_all.sh --detect   # + re-run detection v4 on all 4503 frames first (needs large files + GPU, ~3.5 min)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}   # e.g. PY=~/miniconda3/envs/smmt_pose/bin/python bash run_all.sh
SES=data/session_20261126_201852; RES=results/session_20261126_201852; RAW=$RES/v4_raw
if [[ " $* " == *" --detect "* ]]; then
  RAW=$RES/v4_raw_rerun
  $PY scripts/sess_detect.py $SES --out $RAW                                    # v4 raw detection (+ avg-10 tracking video)
fi
$PY scripts/ekf_world.py $RAW --out $RES/v4_ekf_kinematic                       # EKF, kinematics trusted everywhere
$PY scripts/ekf_world.py $RAW --force $SES/right_ee_force_est.npz --out $RES/v4_ekf_force   # EKF, camera correction in force-detected collisions
$PY scripts/evaluate.py --raw $RAW                                              # table + summary.json + force_vs_kinematics.png
if [[ " $* " == *" --videos "* || " $* " == *" --detect "* ]]; then
  $PY scripts/compare_video.py $RES/compare_v4.mp4 --info $RES/v4_ekf_force/ekf_poses.npz
fi

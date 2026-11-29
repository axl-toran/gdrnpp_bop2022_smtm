# smmt_pose_v4 in this repo = smmt_pose_deploy_v4 + the local speed-ups

Base: `smmt_pose_deploy_v4.tar` (sha256 014a8cfda92e33537a3811fc94d5a578b769e39dac3a841846e5ae5c52b43614): v3 weights
(byte-identical) with RANSAC-SQPnP instead of RANSAC-EPnP. Weights are not in git (`fetch_large_files.sh`).

Added (from the local v3 tree, 2026-11-21 profiling work):
- `smmt_pose/fast.py`, `gpu_post.py`, `render_fast.py`: CUDA graphs for YOLOX + GDRN, Triton depth renderer, GPU
  post-processing; `settings.yaml` gets the `runtime:` section (`accelerate: true`).
- `infer.py`: the v4 PnP block moved into `SmmtPose._solve_pnp()` and used by both the plain path and `fast.py`.
  (`fast.py` from v3 hard-coded EPnP; it now calls the same SQPnP + fallbacks.) Plus the v3 device fixes
  (`cuda` -> `cuda:N`, `torch.cuda.set_device`) and the `accelerate()` hook.

Measured (60 real frames, ~2.7 parts each, RTX 4060 Ti): est.run median 67.6 ms (v4 as shipped) -> 29.7 ms (this);
PnP 2.9 ms. Full session replay: 90.7 -> 42.9 ms/frame. Accuracy equal to v4 (male spikes > 20 deg 14 vs 13,
jitter 0.88 deg both; differences = RANSAC sampling). Set `runtime.accelerate: false` for the plain v4 path.

#!/usr/bin/env bash
# Create the inference environment for smmt_pose_deploy_v4.
#   bash env/install.sh [ENV_NAME]        (default smmt_pose)
# Needs: conda/miniconda, NVIDIA driver >= 570 (CUDA 12.8 wheels; works on RTX 30xx/40xx/50xx), gcc/g++ for detectron2.
# No compiled GDRNPP extensions are needed for inference (EGL renderer, uncertainty PnP, etc. are training/eval only).
set -euo pipefail
ENV=${1:-smmt_pose}
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "$ENV" python=3.10
conda activate "$ENV"
unset PYTHONPATH  # ROS / other Pythons leak packages into the env
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r "$HERE/requirements_infer.txt"
# mmcv 1.x without compiled ops (only Config / file utils are used)
MMCV_WITH_OPS=0 pip install --no-build-isolation mmcv==1.7.2
# detectron2 at the exact commit used here (pure-Python parts are enough; the build compiles a few CUDA/C++ layers)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363'
python -c "import torch, detectron2, mmcv, timm; print('torch', torch.__version__, 'cuda ok' if torch.cuda.is_available() else 'NO CUDA', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "done: conda activate $ENV && python tools/check_install.py"

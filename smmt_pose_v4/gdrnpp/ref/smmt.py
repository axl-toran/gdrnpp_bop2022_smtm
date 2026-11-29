# encoding: utf-8
"""SMMT connector dataset (synthetic, rendered with smmt_scene/pose_pipeline.py in BOP format).

datasets/BOP_DATASETS/smmt -> the pose_pipeline.py output directory (models/, camera.json, train_pbr/).
"""
import os
import os.path as osp

import mmcv
import numpy as np

# ---------------------------------------------------------------- #
# ROOT PATH INFO
# ---------------------------------------------------------------- #
cur_dir = osp.abspath(osp.dirname(__file__))
root_dir = osp.normpath(osp.join(cur_dir, ".."))
output_dir = osp.join(root_dir, "output")

data_root = osp.join(root_dir, "datasets")
bop_root = osp.join(data_root, "BOP_DATASETS/")

# --------------------------------------------------------- #
# SMMT DATASET
# ---------------------------------------------------------------- #
dataset_root = os.path.join(bop_root, "smmt")

train_pbr_dir = os.path.join(dataset_root, "train_pbr")
train_dir = train_pbr_dir
test_dir = os.path.join(dataset_root, "test")  # no real test images yet

# 3D models (mm, origin at the bounding-box centre)
model_dir = os.path.join(dataset_root, "models")
model_eval_dir = model_dir

id2obj = {1: "female", 2: "male"}  # female = base connector, male = plug (without its flexible cord)

objects = list(id2obj.values())
obj_num = len(id2obj)
obj2id = {_name: _id for _id, _name in id2obj.items()}

model_paths = [osp.join(model_dir, "obj_{:06d}.ply").format(_id) for _id in id2obj]
texture_paths = None
model_colors = [((i + 1) * 10, (i + 1) * 10, (i + 1) * 10) for i in range(obj_num)]  # for renderer

# from models/models_info.json (mm)
diameters = np.array([72.573, 52.985]) / 1000.0

# Camera info: Intel RealSense D405 at 480x270 (pose_pipeline.py renders with these intrinsics)
width = 480
height = 270
zNear = 0.01
zFar = 2.0
center = (height / 2, width / 2)

camera_matrix = np.array([[248.264, 0.0, 240.084], [0.0, 248.379, 136.959], [0, 0, 1]])
vertex_scale = 0.001


def get_models_info():
    """key is str(obj_id)"""
    models_info_path = osp.join(model_dir, "models_info.json")
    assert osp.exists(models_info_path), models_info_path
    models_info = mmcv.load(models_info_path)  # key is str(obj_id)
    return models_info


# ref core/gdrn_modeling/tools/smmt/smmt_1_compute_fps.py
def get_fps_points():
    fps_points_path = osp.join(model_dir, "fps_points.pkl")
    assert osp.exists(fps_points_path), fps_points_path
    fps_dict = mmcv.load(fps_points_path)
    return fps_dict

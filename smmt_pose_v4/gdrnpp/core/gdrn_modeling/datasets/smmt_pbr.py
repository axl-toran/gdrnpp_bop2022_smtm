"""SMMT connector dataset rendered by smmt_scene/pose_pipeline.py (BOP format, PNG RGB).

Differences to the BOP PBR loaders (e.g. tudl_pbr.py):
  - RGB images are PNG, not JPG
  - the scene (chunk) folders are found on disk instead of a fixed range
  - scenes are loaded in parallel (the full set has ~211 scenes / 3.8M mask files)
  - splits: train = every scene except the last, val = the last scene
  - smmt_ds3_*: Isaac Lab robot-aware set (flat background -> "scene_mask_file", always replaced in the loader)
  - supplement splits smmt_supp_* (close range + assembly states, 10-15 cm) and smmt_supp1520_* (assembly states,
    15-20 cm), from smmt_scene/pose_pipeline.py --assembly
"""
import hashlib
import logging
import os
import os.path as osp
import sys
import time
from collections import OrderedDict
from multiprocessing import Pool

import mmcv
import numpy as np
from tqdm import tqdm
from transforms3d.quaternions import mat2quat, quat2mat
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

cur_dir = osp.dirname(osp.abspath(__file__))
PROJ_ROOT = osp.normpath(osp.join(cur_dir, "../../.."))
sys.path.insert(0, PROJ_ROOT)

import ref
from lib.pysixd import inout, misc
from lib.utils.mask_utils import binary_mask_to_rle, cocosegm2mask
from lib.utils.utils import dprint, iprint, lazy_property


logger = logging.getLogger(__name__)
DATASETS_ROOT = osp.normpath(osp.join(PROJ_ROOT, "datasets"))


def _load_scene(args):
    """Annotations of one scene (chunk); module level so that it can run in a worker process."""
    scene_root, name, cat_ids, cat2label, filter_invalid, num_to_load = args[:6]
    allow_empty = len(args) > 6 and args[6]  # unlabeled recordings: keep images without annotations (dets at test)
    scene_id = int(osp.basename(scene_root))
    gt_dict = mmcv.load(osp.join(scene_root, "scene_gt.json"))
    gt_info_dict = mmcv.load(osp.join(scene_root, "scene_gt_info.json"))
    cam_dict = mmcv.load(osp.join(scene_root, "scene_camera.json"))
    dicts, n_no_box, n_no_segm = [], 0, 0
    for str_im_id in gt_dict:
        if 0 < num_to_load <= len(dicts):
            break
        int_im_id = int(str_im_id)
        rgb_path = osp.join(scene_root, "rgb/{:06d}.png".format(int_im_id))
        depth_path = osp.join(scene_root, "depth/{:06d}.png".format(int_im_id))
        K = np.array(cam_dict[str_im_id]["cam_K"], dtype=np.float32).reshape(3, 3)
        depth_factor = 1000.0 / cam_dict[str_im_id]["depth_scale"]  # 10000
        record = {
            "dataset_name": name,
            "file_name": osp.relpath(rgb_path, PROJ_ROOT),
            "depth_file": osp.relpath(depth_path, PROJ_ROOT),
            "height": ref.smmt.height,
            "width": ref.smmt.width,
            "image_id": int_im_id,
            "scene_im_id": f"{scene_id}/{int_im_id}",  # for evaluation
            "cam": K,
            "depth_factor": depth_factor,
            "img_type": "syn_pbr",  # NOTE: has background
        }
        scene_mask = osp.join(scene_root, "mask_scene/{:06d}.png".format(int_im_id))
        if osp.lexists(scene_mask):  # ds3 (Isaac): flat grey background, replaced in the loader around this mask
            record["scene_mask_file"] = osp.relpath(scene_mask, PROJ_ROOT)
        insts = []
        for anno_i, anno in enumerate(gt_dict[str_im_id]):
            obj_id = anno["obj_id"]
            if obj_id not in cat_ids:
                continue
            R = np.array(anno["cam_R_m2c"], dtype="float32").reshape(3, 3)
            t = np.array(anno["cam_t_m2c"], dtype="float32") / 1000.0
            proj = (K @ t.T).T
            proj = proj[:2] / proj[2]
            info = gt_info_dict[str_im_id][anno_i]
            x1, y1, w, h = info["bbox_visib"]
            if filter_invalid and (h <= 1 or w <= 1):
                n_no_box += 1
                continue
            mask_visib = mmcv.imread(osp.join(scene_root, f"mask_visib/{int_im_id:06d}_{anno_i:06d}.png"), "unchanged")
            mask_visib = mask_visib.astype("bool")
            if mask_visib.sum() < 30:  # too small or nearly invisible
                n_no_segm += 1
                continue
            mask_full = mmcv.imread(osp.join(scene_root, f"mask/{int_im_id:06d}_{anno_i:06d}.png"), "unchanged")
            insts.append(
                {
                    "category_id": cat2label[obj_id],  # 0-based label
                    "bbox": info["bbox_visib"],
                    "bbox_obj": info["bbox_obj"],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "pose": np.hstack([R, t.reshape(3, 1)]),
                    "quat": mat2quat(R).astype("float32"),
                    "trans": t,
                    "centroid_2d": proj,  # absolute (cx, cy)
                    "segmentation": binary_mask_to_rle(mask_visib, compressed=True),
                    "mask_full": binary_mask_to_rle(mask_full.astype("bool"), compressed=True),
                    "visib_fract": info.get("visib_fract", 1.0),
                    "obj_id": obj_id,  # added after the loop
                }
            )
        if insts or allow_empty:
            record["annotations"] = insts
            dicts.append(record)
    return dicts, n_no_box, n_no_segm


class SMMT_PBR_Dataset:
    def __init__(self, data_cfg):
        self.name = data_cfg["name"]
        self.data_cfg = data_cfg
        self.objs = data_cfg["objs"]  # selected objects
        self.dataset_root = data_cfg["dataset_root"]
        assert osp.exists(self.dataset_root), self.dataset_root
        self.models_root = data_cfg["models_root"]
        self.scale_to_meter = data_cfg["scale_to_meter"]  # 0.001
        self.with_masks = data_cfg["with_masks"]
        self.with_depth = data_cfg["with_depth"]
        self.height = data_cfg["height"]
        self.width = data_cfg["width"]
        self.cache_dir = data_cfg.get("cache_dir", osp.join(PROJ_ROOT, ".cache"))
        self.use_cache = data_cfg.get("use_cache", True)
        self.num_to_load = data_cfg["num_to_load"]  # -1: all
        self.num_per_scene = data_cfg.get("num_per_scene", -1)  # -1: all images of each scene
        self.filter_invalid = data_cfg.get("filter_invalid", True)
        self.num_workers = data_cfg.get("num_workers", 16)

        self.cat_ids = [cat_id for cat_id, obj_name in ref.smmt.id2obj.items() if obj_name in self.objs]
        self.cat2label = {v: i for i, v in enumerate(self.cat_ids)}
        self.label2cat = {label: cat for cat, label in self.cat2label.items()}
        self.obj2label = OrderedDict((obj, obj_id) for obj_id, obj in enumerate(self.objs))

        # scene folders that are complete (have annotations); select by "scenes": "train" | "val" | list of ints
        all_scenes = sorted(
            d for d in os.listdir(self.dataset_root)
            if d.isdigit() and osp.exists(osp.join(self.dataset_root, d, "scene_gt.json"))
        )
        sel = data_cfg.get("scenes", "train")
        if sel == "train":
            self.scenes = all_scenes[:-1]
        elif sel == "val":
            self.scenes = all_scenes[-1:]
        elif sel == "all":
            self.scenes = all_scenes
        else:
            self.scenes = [f"{i:06d}" for i in sel]

    def __call__(self):
        """Load light-weight instance annotations of all images into a list of dicts in Detectron2 format."""
        hashed_file_name = hashlib.md5(
            (
                "".join([str(fn) for fn in self.objs])
                + "dataset_dicts_{}_{}_{}_{}_{}_{}_{}".format(
                    self.name, self.dataset_root, self.with_masks, self.with_depth,
                    ",".join(self.scenes), self.num_per_scene, __name__,
                )
            ).encode("utf-8")
        ).hexdigest()
        cache_path = osp.join(self.cache_dir, "dataset_dicts_{}_{}.pkl".format(self.name, hashed_file_name))

        if osp.exists(cache_path) and self.use_cache:
            logger.info("load cached dataset dicts from {}".format(cache_path))
            return self._det_boxes(mmcv.load(cache_path))

        t_start = time.perf_counter()
        logger.info("loading dataset dicts: {} ({} scenes)".format(self.name, len(self.scenes)))
        jobs = [
            (osp.join(self.dataset_root, s), self.name, self.cat_ids, self.cat2label, self.filter_invalid,
             self.num_per_scene, self.data_cfg.get("allow_empty", False))
            for s in self.scenes
        ]
        dataset_dicts, n_no_box, n_no_segm = [], 0, 0
        with Pool(min(self.num_workers, len(jobs))) as pool:
            for dicts, nb, ns in tqdm(pool.imap(_load_scene, jobs), total=len(jobs)):
                dataset_dicts += dicts
                n_no_box += nb
                n_no_segm += ns
        for record in dataset_dicts:
            for inst in record["annotations"]:
                obj_id = inst.pop("obj_id")
                inst["model_info"] = self.models_info[str(obj_id)]
                inst["bbox3d_and_center"] = self.models[self.cat2label[obj_id]]["bbox3d_and_center"]
        if n_no_segm > 0:
            logger.warning("Filtered out {} instances with less than 30 visible pixels.".format(n_no_segm))
        if n_no_box > 0:
            logger.warning("Filtered out {} instances without valid box.".format(n_no_box))

        if self.num_to_load > 0:
            dataset_dicts = dataset_dicts[: min(int(self.num_to_load), len(dataset_dicts))]
        logger.info("loaded {} dataset dicts, using {}s".format(len(dataset_dicts), time.perf_counter() - t_start))

        mmcv.mkdir_or_exist(osp.dirname(cache_path))
        mmcv.dump(dataset_dicts, cache_path, protocol=4)
        logger.info("Dumped dataset_dicts to {}".format(cache_path))
        return self._det_boxes(dataset_dicts)

    def _det_boxes(self, dataset_dicts):
        """det_bbox="amodal_clip": "bbox" := full (amodal) box clipped to the image, the box GDRN crops by
        (BBOX_TYPE AMODAL_CLIP), for training the detector; the default keeps the visible box"""
        if self.data_cfg.get("det_bbox") != "amodal_clip":
            return dataset_dicts
        for rec in dataset_dicts:
            W, H = rec["width"], rec["height"]
            for inst in rec["annotations"]:
                x, y, w, h = inst["bbox_obj"]
                x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                inst["bbox"] = [x1, y1, max(x2 - x1, 1), max(y2 - y1, 1)]
        return dataset_dicts

    @lazy_property
    def models_info(self):
        models_info_path = osp.join(self.models_root, "models_info.json")
        assert osp.exists(models_info_path), models_info_path
        return mmcv.load(models_info_path)  # key is str(obj_id)

    @lazy_property
    def models(self):
        """Load models into a list."""
        cache_path = osp.join(self.models_root, "models_{}.pkl".format("_".join(self.objs)))
        if osp.exists(cache_path) and self.use_cache:
            return mmcv.load(cache_path)
        models = []
        for obj_name in self.objs:
            model = inout.load_ply(
                osp.join(self.models_root, f"obj_{ref.smmt.obj2id[obj_name]:06d}.ply"),
                vertex_scale=self.scale_to_meter,
            )
            model["bbox3d_and_center"] = misc.get_bbox3d_and_center(model["pts"])
            models.append(model)
        logger.info("cache models to {}".format(cache_path))
        mmcv.dump(models, cache_path, protocol=4)
        return models

    def __len__(self):
        return self.num_to_load

    def image_aspect_ratio(self):
        return self.width / self.height  # 16/9


########### register datasets ############################################################


def get_smmt_metadata(obj_names, ref_key):
    """task specific metadata."""
    data_ref = ref.__dict__[ref_key]
    cur_sym_infos = {}  # label based key
    loaded_models_info = data_ref.get_models_info()
    for i, obj_name in enumerate(obj_names):
        obj_id = data_ref.obj2id[obj_name]
        model_info = loaded_models_info[str(obj_id)]
        if "symmetries_discrete" in model_info or "symmetries_continuous" in model_info:
            sym_transforms = misc.get_symmetry_transformations(model_info, max_sym_disc_step=0.01)
            sym_info = np.array([sym["R"] for sym in sym_transforms], dtype=np.float32)
        else:
            sym_info = None  # neither part has a rotational symmetry
        cur_sym_infos[i] = sym_info
    return {"thing_classes": obj_names, "sym_infos": cur_sym_infos}


SMMT_OBJECTS = ["female", "male"]
SMMT_ROOT = osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt")


# supplement datasets (same models): close range + assembly states at 10-15 cm, assembly states at 15-20 cm
SMMT_SUPP_ROOTS = dict(supp=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_supp"),
                       supp1520=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_supp1520"))


def _split(name, scenes, objs=SMMT_OBJECTS, num_to_load=-1, num_per_scene=-1, root=SMMT_ROOT):
    return dict(
        name=name,
        objs=objs,
        dataset_root=osp.join(root, "train_pbr"),
        models_root=osp.join(SMMT_ROOT, "models"),
        scenes=scenes,
        scale_to_meter=0.001,
        with_masks=True,  # (load masks but may not use it)
        with_depth=True,  # (load depth path here, but may not use it)
        height=ref.smmt.height,
        width=ref.smmt.width,
        cache_dir=osp.join(PROJ_ROOT, ".cache"),
        use_cache=True,
        num_to_load=num_to_load,
        num_per_scene=num_per_scene,
        filter_invalid=True,
        ref_key="smmt",
    )


SPLITS_SMMT_PBR = dict(
    smmt_train_pbr=_split("smmt_train_pbr", "train"),  # every scene except the last
    smmt_val_pbr=_split("smmt_val_pbr", "val"),  # the last scene
    # small splits for quick tests
    smmt_train_pbr_smoke=_split("smmt_train_pbr_smoke", [0, 1]),
    smmt_val_pbr_smoke=_split("smmt_val_pbr_smoke", "val", num_per_scene=200),
)
for key, root in SMMT_SUPP_ROOTS.items():
    SPLITS_SMMT_PBR[f"smmt_{key}_train_pbr"] = _split(f"smmt_{key}_train_pbr", "train", root=root)
    SPLITS_SMMT_PBR[f"smmt_{key}_val_pbr"] = _split(f"smmt_{key}_val_pbr", "val", root=root)
# ds3_v1 (Isaac Lab, robot + 3 robot cameras, tools/smmt/ds3/ds3_to_bop.py): the last chunk (batch 15, frames 20-24) is val
SPLITS_SMMT_PBR["smmt_ds3_train_pbr"] = _split("smmt_ds3_train_pbr", "train", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_ds3"))
SPLITS_SMMT_PBR["smmt_ds3_val_pbr"] = _split("smmt_ds3_val_pbr", "val", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_ds3"),
                                             num_per_scene=600)  # 200 scenes x 3 cameras
# ds3_v2 (2-3 parts per cluster, close-weighted depth, no same-category overlap in the wrist view); same layout/val split
SPLITS_SMMT_PBR["smmt_ds3v2_train_pbr"] = _split("smmt_ds3v2_train_pbr", "train", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_ds3v2"))
SPLITS_SMMT_PBR["smmt_ds3v2_val_pbr"] = _split("smmt_ds3v2_val_pbr", "val", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_ds3v2"),
                                               num_per_scene=600)
# real D405 recordings on the AprilTag rig (smmt_5_real_take.py): the female only, ground truth from the rig
for key in ("real021955", "real000201", "real122347"):  # 122347: 2026-11-09 take with D405 depth
    SPLITS_SMMT_PBR[f"smmt_{key}_val_pbr"] = _split(f"smmt_{key}_val_pbr", "val", objs=["female"],
                                                    root=osp.join(DATASETS_ROOT, f"BOP_DATASETS/smmt_{key}"))
# detector training: same images, box = amodal box clipped to the image (what GDRN crops by)
for base in ("smmt_train_pbr", "smmt_val_pbr", "smmt_supp_train_pbr", "smmt_supp1520_train_pbr",
             "smmt_real021955_val_pbr", "smmt_real000201_val_pbr", "smmt_real122347_val_pbr",  # real rig takes: boxes from the tags
             "smmt_ds3_train_pbr", "smmt_ds3_val_pbr", "smmt_ds3v2_train_pbr", "smmt_ds3v2_val_pbr"):  # Isaac robot-aware sets
    # objs: both classes for every detector split (the real takes only label the female, but YOLOX needs one class list)
    SPLITS_SMMT_PBR[base + "_det"] = dict(SPLITS_SMMT_PBR[base], det_bbox="amodal_clip", objs=SMMT_OBJECTS)
# unlabeled two-camera D405 take 2026-11-09 09:31 (camera 1, every 5th frame): no ground truth, boxes from YOLOX
SPLITS_SMMT_PBR["smmt_take093154_test"] = dict(
    _split("smmt_take093154_test", "all", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_take093154")),
    dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_take093154/test"), allow_empty=True)
# 2026-11-12 08:46 rig take, male MATED into the female (marker GT for the female; male GT = female GT x CAD assembly):
# both classes, for detection files (SAVE_RESULTS_ONLY); frames = those with a rig pose (1,298 of 1,414)
SPLITS_SMMT_PBR["smmt_real084638_test"] = dict(
    _split("smmt_real084638_test", "all", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_real084638")),
    dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_real084638/train_pbr"), allow_empty=True)
# same 08:46 take, every camera frame (1,414; im_id = camera frame; no annotations where the rig pose is missing)
SPLITS_SMMT_PBR["smmt_real084638full_test"] = dict(
    _split("smmt_real084638full_test", "all", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_real084638full")),
    dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_real084638full/train_pbr"), allow_empty=True)
# same take, every camera frame (4,500 at 15 fps)
SPLITS_SMMT_PBR["smmt_take093154full_test"] = dict(
    _split("smmt_take093154full_test", "all", root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_take093154full")),
    dataset_root=osp.join(DATASETS_ROOT, "BOP_DATASETS/smmt_take093154full/test"), allow_empty=True)
# single obj splits
for obj in SMMT_OBJECTS:
    for split, scenes in (("train_pbr", "train"), ("val_pbr", "val")):
        name = f"smmt_{obj}_{split}"
        SPLITS_SMMT_PBR[name] = _split(name, scenes, objs=[obj])


def register_with_name_cfg(name, data_cfg=None):
    """Assume pre-defined datasets live in `./datasets`.

    Args:
        name: datasnet_name,
        data_cfg: if name is in existing SPLITS, use pre-defined data_cfg
            otherwise requires data_cfg
            data_cfg can be set in cfg.DATA_CFG.name
    """
    dprint("register dataset: {}".format(name))
    if name in SPLITS_SMMT_PBR:
        used_cfg = SPLITS_SMMT_PBR[name]
    else:
        assert data_cfg is not None, f"dataset name {name} is not registered"
        used_cfg = data_cfg
    DatasetCatalog.register(name, SMMT_PBR_Dataset(used_cfg))
    MetadataCatalog.get(name).set(
        ref_key=used_cfg["ref_key"],
        objs=used_cfg["objs"],
        eval_error_types=["ad", "rete", "proj"],
        evaluator_type="bop",
        **get_smmt_metadata(obj_names=used_cfg["objs"], ref_key=used_cfg["ref_key"]),
    )


def get_available_datasets():
    return list(SPLITS_SMMT_PBR.keys())


#### tests ###############################################
def test_vis():
    dset_name = sys.argv[1]
    assert dset_name in DatasetCatalog.list()
    meta = MetadataCatalog.get(dset_name)
    objs = meta.objs
    t_start = time.perf_counter()
    dicts = DatasetCatalog.get(dset_name)
    logger.info("Done loading {} samples with {:.3f}s.".format(len(dicts), time.perf_counter() - t_start))

    dirname = "output/{}-data-vis".format(dset_name)
    os.makedirs(dirname, exist_ok=True)
    for d in dicts[:4]:
        img = read_image_mmcv(d["file_name"], format="BGR")
        imH, imW = img.shape[:2]
        annos = d["annotations"]
        masks = [cocosegm2mask(anno["segmentation"], imH, imW) for anno in annos]
        bboxes = [anno["bbox_obj"] for anno in annos]  # use amodal bbox
        bboxes_xyxy = np.array(
            [BoxMode.convert(box, anno["bbox_mode"], BoxMode.XYXY_ABS) for box, anno in zip(bboxes, annos)]
        )
        Rs = [quat2mat(anno["quat"]) for anno in annos]
        kpts_2d = [
            misc.project_pts(anno["bbox3d_and_center"], d["cam"], R, anno["trans"]) for anno, R in zip(annos, Rs)
        ]
        labels = [objs[anno["category_id"]] for anno in annos]
        img_vis = vis_image_mask_bbox_cv2(img, masks, bboxes=bboxes_xyxy, labels=labels)
        for k2d in kpts_2d:
            img_vis = misc.draw_projected_box3d(img_vis, k2d)
        out = osp.join(dirname, "{}.jpg".format(d["scene_im_id"].replace("/", "_")))
        mmcv.imwrite(img_vis, out)
        logger.info("wrote {}".format(out))


if __name__ == "__main__":
    """Test the dataset loader.

    Usage:
        python -m core.gdrn_modeling.datasets.smmt_pbr dataset_name
    """
    from lib.utils.setup_logger import setup_my_logger
    import detectron2.data.datasets  # noqa # add pre-defined metadata
    from lib.vis_utils.image import vis_image_mask_bbox_cv2
    from core.utils.data_utils import read_image_mmcv

    print("sys.argv:", sys.argv)
    logger = setup_my_logger(name="core")
    register_with_name_cfg(sys.argv[1])
    print("dataset catalog: ", DatasetCatalog.list())
    test_vis()

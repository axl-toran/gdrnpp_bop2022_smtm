# SMMT connector 6DoF pose — deployment package v4

**v4 = v3 with one change: the PnP solver.** RANSAC now uses **SQPnP** instead of EPnP (`pose.pnp_method: sqpnp`, 30 RANSAC
rounds). The networks and weights are **unchanged from v3** (YOLOX-S sg2grip + GDRN v2 sg2grip, same files and checksums).
This fixes the male "rotation flips" seen with the male held in the gripper (client recording 2026-11-26): single frames where the
male's pose jumped 20–50° about its long axis, often with a sideways jump of up to ~5 mm. v1–v3 stay available as `smmt_pose_deploy_v1..v3`.

6DoF pose (camera ← model, mm) of the SMMT connector **female base (obj 1)** and **male plug (obj 2)** from one
Intel RealSense **D405** RGB-D frame at **480×270**. This is the current best GDRNPP flow, packaged with everything
needed to run it on another machine. v1 packaged 2026-11-18, v2 2026-11-20, v3 2026-11-24, v4 2026-11-27.

```
RGB ─► YOLOX-S (sg2grip)     ─► GDRN v2 (ConvNeXt-base, 64×64 xyz maps) ─► RANSAC-SQPnP ─► D405 depth peak refine ─► depth/RGB verify ─► pose
       cold start only;          all boxes in one batch                     (RGB pose)        (translation along the     (rejects ghosts on gripper,
       tracking uses the box                                                                   viewing ray, ×1.01626      wall socket, white plastic)
       projected from the joint-encoder pose                                                   depth scale fix)
```

## v4: what changed and why

GDRN predicts, for every pixel of the part, the 3D point on the CAD model that the pixel shows; PnP turns these
2D–3D pairs into the pose. On the male in the gripper these predictions were **correct** (they fit the true pose to
~1–4 px), but **EPnP**, the solver used up to v3, returned poses rolled 20–50° about the male's long axis that fit the same
pixels ~8× worse. EPnP solves a linear (algebraic) problem that is badly conditioned when the points lie almost on one
plane, which is what the male's visible face is (thickness ~6 % of its length); a few imperfect pixels then tip it to the
wrong pose, with or without RANSAC. **SQPnP minimises the actual pixel error** and does not flip on the same points.
More training data did not help (an sg2grip3 640×480 retrain gave no improvement), because the network was not the problem.

Client recording, male in the gripper (bundle `smmt_male_in_gripper_flips_20261126`), same frames, v3 → v4:

| Test | v3 | v4 |
|---|---|---|
| Box-shift test (`box_shift_test.py`), 131 spike frames: rotation spread over 9 boxes 4–8 px apart > 20° | 53 % | **3 %** |
| Same, 60 normal frames | 23 % | **7 %** |
| Same, rotation error with the centred box, median (spike / normal frames) | 15.0° / 6.5° | **7.5° / 5.7°** |
| Full pipeline, ~680 consecutive frame pairs (detector, then tracking box, depth refine, verify): rotation jumps > 20° | 140 | **2** |
| Same: rotation jumps > 10° / median jump | 238 / 6.1° | **29 / 2.8°** |
| Same: sideways (image-plane) jumps > 2 mm / > 3 mm | 16 / 4 | **7 / 2** |
| Same: sideways jump p90 | 1.38 mm | **0.72 mm** |

No ground truth exists for that recording; the reference is the client pipeline's depth-refined pose on the previous frame.

Solver survey on identical GDRN output (GT boxes; client bundle, both rig takes, Isaac sg2grip3 val in-gripper set):
RANSAC-SQPnP, RANSAC with Levenberg–Marquardt, and RANSAC-EPnP followed by an LM refit were equally accurate; RANSAC-SQPnP is
the cheapest. SQPnP *without* RANSAC is fast but has bad tails on occluded parts (no outlier rejection). More RANSAC rounds
with EPnP made it worse, not better. 30 rounds with SQPnP gave the same accuracy as 100 and caps the worst case at ~1 ms per part.

**Robustness:** OpenCV's SQPnP can raise an internal assertion on degenerate inputs instead of returning "failed". v4 catches
it and falls back to SQPnP on all points (no RANSAC), then to the v3 solver, so `run()` never raises there. Counter:
`est.pnp_fallbacks`. In the validation runs the first fallback was used 10 times in ~1,370 pipeline runs on the client recording
and never on the rig takes; the v3-solver fallback was never needed.

**To get v3 behaviour back:** `pose.pnp_method: epnp` and `pose.pnp_iters: 100` (verified bit-identical to v3).

## Results (v4, re-measured with this package, RTX 5090)

Real rig takes, AprilTag ground truth, full cold pipeline on every frame (no history, no GT help):

| Take | Frames accepted | Translation error, median (p90) | Rotation error, median (p90) | RGB-only translation |
|---|---|---|---|---|
| 12:23 female, all 2119 frames | 97.5 % | **1.08 mm** (2.12) | 4.76° (6.22) | 2.82 mm |
| 08:46 male, all 1298 frames, height-corrected GT¹ | 73.5 % | **1.31 mm** (2.50) | 4.21° (6.98) | 2.11 mm |

v3 on the same frames: female 97.5 % / 1.08 mm (2.10) / 4.47° (6.38) / RGB-only 2.55 mm; male 73.4 % / 1.31 mm (2.50) /
4.33° (7.08) / 2.13 mm. Rotation errors > 20°: 0 % for both versions on both takes (these rig views at 16–28 cm never showed
the flips). **The one cost of v4:** on the female take the rotation median is 0.3° higher and the RGB-only translation (before
the depth refine) 0.27 mm higher; after the depth refine, translation is identical. Earlier packages: v2 female 97.6 % /
1.08 mm / 4.50°, male 78.4 % / 1.31 mm / 4.28°; v1 female 97.8 % / 1.05 mm / 4.04°, male 78.7 % / 1.30 mm / 3.96°.

<details><summary>Detector (unchanged since v3): why the sg2grip YOLOX</summary>

On the far rig views the sg2grip YOLOX gives a male box in fewer frames than v2's (70 % vs 77 %), so the male accept rate is
~5 points lower than v2. On take 09:31 (no female in view) it accepted 2 false females in 900 frames (v2: 0). It was chosen for
hidden parts close up. Synthetic val sets, detection recall (score ≥ 0.3, IoU ≥ 0.5) of a **female covered by the male in front of it**:

| Female visible | sg2grip val (in gripper, ~9 cm): v2 det → v3 det | ds3v2 val (rig distance, ~20 cm): v2 → v3 |
|---|---|---|
| 0–10 % | 86.7 % → **100 %** (n = 15) | 25 % → 25 % (n = 4) |
| 10–20 % | 97.1 % → **100 %** (n = 35) | 60 % → 60 % (n = 5) |
| 20 %+ | 98 % → 100 % (n = 201) | 100 % → 100 % (n = 51) |

Box AP: sg2grip val 79.3 → 92.2; Blender val 91.0 → 89.2; ds3v2 val 85.6 → 84.3; real 12:23 85.6 → 81.8 (AP50 the same).
The GDRN (unchanged since v2) was trained mostly on close-range in-gripper views (sg2grip median 88 mm), which costs ~0.4°
rotation at rig distance vs v1. On the synthetic in-gripper val set it is much better: ADD-10 79.5 → 90.8.
</details>

¹ The 08:46 male sits 1.67 mm along its model z from the CAD mating depth on the rig mount, so its GT is corrected by
that amount. The mount is uncertain, so only corrected male numbers are reported. Most of the male frames that aren't
accepted are when the male is hidden behind the gripper or seen edge-on from far away.

## Speed and memory (RTX 5090 + i9-14900KF, measured with this package)

| Mode | ms per frame | Hz |
|---|---|---|
| Cold start, 1 part (detect 3.5 + GDRN/PnP 7.3 + refine/verify 5.9) | 16.9 | 59 |
| Tracking, 1 part (default / realtime settings) | 13.3 / 11.1 | 75 / 90 |
| Tracking, 2 parts (mated pair) | 21.7 / 17.3 | 46 / 58 |
| Tracking, 4 parts | 40.5 / 31.5 | 25 / 32 |
| Tracking, 10 parts | 100.1 / 77.6 | 10 / 13 |

Same speed as v3 (v3 in the same session: 13.3 / 21.7 / 40.8 / 101.0 ms default, 11.2 / 17.4 / 31.9 / 78.7 ms realtime).
RANSAC-SQPnP takes 0.1–0.4 ms per part, at most ~1 ms on heavily occluded parts. With many parts, the time goes to the depth
refine (6–13 ms per part, serial), not PnP.

**VRAM: about 1.3 GB for the whole process** (CUDA context + 410 MB GDRN + 36 MB YOLOX + activations; PyTorch peak
reserved 670–830 MB). Any GPU with ≥ 4 GB works. With more parts, most of the extra GDRN+PnP time is CPU work
(RANSAC, mask pasting), not GPU.

**Other GPUs (estimate, not measured):** on an RTX 4060 Ti (8 or 16 GB, both fine) expect the GDRN part to be about
2–3× slower (≈15–25 ms per frame for 1–2 parts) and the CPU parts to depend on the CPU. That puts 1 part at roughly
30–45 Hz and a mated pair at roughly 20–30 Hz. Run `tools/check_install.py` and `tools/validate_take.py --tracking
--realtime` on the target machine for real numbers. The CUDA 12.8 build of this GDRNPP fork was previously run on an
RTX 4060 Ti (sm_89).

## Contents

| Path | What |
|---|---|
| `settings.yaml` | **all runtime settings** (thresholds, depth gain, refine/verify parameters, realtime switches) |
| `weights/gdrn_v2_sg2grip.pth` (410 MB) | GDRN v2 = v1 (Blender `smmt_supp_lr1e-4` → Isaac ds3_v1) fine-tuned on Isaac sg2grip; weights only |
| `weights/yolox_s_smmt_sg2grip.pth` (36 MB) | YOLOX-S robot-aware (Blender + ds3_v1 + ds3_v2 + October real takes) fine-tuned on Isaac sg2grip; weights only |
| `configs/gdrn_resolved.py` | GDRN config with the whole `_base_` chain resolved into one file (same architecture as v1) |
| `configs/yolox_s_smmt_sg2grip.yaml` | YOLOX config (only `model:` is used at inference) |
| `configs/female_male_assembly.json` | CAD transform female ← male when fully mated, plus the 08:46 rig mount offset |
| `models/obj_00000{1,2}.ply` | CAD models (mm, origin at the bounding-box centre); `*_2000f.ply` = decimated meshes for realtime refine |
| `smmt_pose/infer.py` | `SmmtPose` class: the whole pipeline |
| `smmt_pose/depth_refine.py` | depth peak refinement + torch rasteriser (copied from `smmt_14_depth_refine.py`) |
| `gdrnpp/` | the needed part of the GDRNPP code (`core lib det ref`), commit `bf72c5a` + local SMMT changes, no compiled extensions |
| `tools/check_install.py` | install check: accuracy, agreement with reference poses, speed, VRAM → PASS/FAIL |
| `tools/validate_take.py` | end-to-end accuracy and timing on any BOP-format take with GT |
| `tools/demo.py` | one frame → printed poses + wireframe overlay |
| `test_data/` | every 20th frame of take 12:23 (female, 106 frames) and 08:46 (male, 65 frames) + `expected.json` |
| `env/` | `install.sh`, `requirements_infer.txt`; full `pip freeze` / `conda env export` of the reference env |

## Install

Requirements: Linux, NVIDIA driver ≥ 570 (CUDA 12.8 wheels; RTX 30xx/40xx/50xx), conda, gcc/g++ (detectron2 build).
No GDRNPP C++/CUDA extensions are needed for inference.

```bash
tar xf smmt_pose_deploy_v4.tar && cd smmt_pose_deploy_v4
sha256sum -c SHA256SUMS                       # weights intact
bash env/install.sh smmt_pose                 # same env as v1; ~10 min: python 3.10, torch 2.7.1+cu128, mmcv 1.7.2 (no ops), detectron2 @247691a
conda activate smmt_pose
python tools/check_install.py                 # expect: RESULT: PASS
```

`check_install.py` compares statistics, not bits. A different GPU or cuDNN changes the network output in the last
bits, so the median translation error must be within 0.15 mm of the reference and the accept rate within 3 %. On the
same machine the poses are bit-identical from run to run, because the RANSAC seed is fixed.

## Usage

```python
import sys; sys.path.insert(0, "/path/to/smmt_pose_deploy_v4")
from smmt_pose.infer import SmmtPose

est = SmmtPose("/path/to/smmt_pose_deploy_v4")          # or SmmtPose(..., depth_refine={"rerenders": 1, "decimated_faces": 2000})

# cold start: detector finds the parts
results = est.run(bgr, depth_u16, K)                     # bgr 270x480x3 uint8 (OpenCV), depth uint16 aligned to colour
for r in results:                                         # only verified results, best one per object id
    r["obj_id"], r["name"], r["R"], r["t_mm"], r["score"], r["refined"]

# tracking: no detector; the box comes from the CAD model projected at the joint-encoder pose
box = est.box_from_pose(obj_id=1, R=R_enc, t_mm=t_enc, K=K)
results = est.run(bgr, depth_u16, K, boxes=[(1, box)])   # several parts → one batched GDRN pass

est.last_all      # every candidate, including rejected ones, with verification features in r["feats"]
```

* **Pose convention:** `X_cam = R @ X_model + t_mm`, model frames as in `models/*.ply` (mm, origin at the bbox centre).
  For a mated pair: `T_cam_male = T_cam_female @ T_female_from_male_mated` (`configs/female_male_assembly.json`).
* **Inputs:** 480×270 D405 colour (the training resolution; resize other sizes and scale K the same way), depth aligned
  to colour, `K` per frame. Depth in raw D405 units (`depth_scale_mm`, default 0.1) or mm with `depth_is_mm=True`.
  Without depth you get the RGB-only pose (about 2 mm), and the verification step is skipped.
* **Command line:** `python tools/demo.py --rgb X.png --depth Y.png --out overlay.png`.

## Settings that matter (`settings.yaml`)

| Setting | Default | Notes |
|---|---|---|
| `camera.depth_gain` | 1.01626 | **Specific to our D405.** It reads 1.5 % short. Without the gain, depth makes results *worse* than RGB-only. Re-measure per camera (below). |
| `detector.score_thr`, `top_k_per_obj` | 0.3, 3 | low threshold is safe only because `verify` removes ghosts |
| `pose.solver` | ransac_pnp | `net` = direct rotation/translation head; worse (translation ~30 mm off at 640×480), do not use |
| `pose.pnp_method` | sqpnp | **v4.** `epnp` = v3 solver (male roll flips in the gripper); keep `sqpnp` |
| `pose.pnp_iters` | 30 | RANSAC rounds. 30 = same accuracy as 100 with SQPnP, worst case ~1 ms/part. v3: 100 (with `epnp`) |
| `depth_refine.rerenders`, `decimated_faces` | 3, 0 | **realtime: 1, 2000** → refine 2× faster, accuracy unchanged (1.06 vs 1.05 mm) |
| `depth_refine.render_device` | cuda | identical result to cpu, 3–6× faster |
| `verify.rules` | calibrated | calibrated on takes 12:23 (true) and 09:31 (all ghosts): keeps 2071/2076 true, 0/692 false |
| `verify.max_per_obj` | 1 | raise it for several identical parts in view |
| `pose.fp16`, `detector.fp16` | false | **not validated**. Check accuracy with `validate_take.py` before using |

### Calibrating `depth_gain` for a new camera
Place an AprilTag (or any object of known size) in view. Compare the depth-derived distance with the tag-pose distance
over many frames: `gain = median(z_tag / z_depth)`. Our D405 gave 1.01626, confirmed with calipers on the tag edge
(29.8 mm). Alternatively, run `validate_take.py` on a rig take with gains around 1.0–1.03 and keep the gain with the
lowest median translation error.

## Known limits
* Trained for the D405 at 480×270 and 15–35 cm range. The D405 colour stream has a cyan cast and tends to overexpose,
  so fixing white balance and exposure on the camera helps.
* No real mated-pair take has been recorded yet. Mated pairs are covered only by the synthetic sets.
* Male in the gripper (client recording 2026-11-26) with v4: box-shift spread > 20° on 3 % of the former spike frames,
  2 rotation jumps > 20° in ~680 frame pairs. The rest are frames where GDRN's own prediction is wrong; fine-tuning on
  real in-gripper frames (robot joint states as labels) is the next step for those.
* Rotation error is about 4° (depth refines only translation). The robot joint-encoder warm start hasn't been tested
  on a real take yet. `tools/validate_take.py --tracking` uses the GT pose as a stand-in.
* More than about 4 parts per frame: the serial per-part depth refine (6–13 ms each) dominates; PnP is now ≤ ~1 ms per part.
  Batch or parallelise the refine if 10 parts at 15 Hz is required.

## Provenance
* GDRN: `gdrnpp_bop2022/output/gdrn/smmt/convnext_a6_AugCosyAAEGray_mlL1_DMask_amodalClipBox_classAware_smmt_sg2grip/model_final.pth`
  (iteration 13226, 1 epoch from v1; optimizer state removed). Config `configs/gdrn/smmt/..._smmt_sg2grip.py`
  (`DATALOADER.DATASET_FRACTIONS`); dataset: Isaac sg2grip ds1 converted by `tools/smmt/ds3/ds3_to_bop.py --cams wr,lf --clip-visib`; `BACKBONE.INIT_CFG.pretrained=False`
  so no ImageNet weights are downloaded.
* YOLOX: `gdrnpp_bop2022/output/yolox/smmt/yolox_s_512_augCozyAAEhsv_ranger_3_epochs_smmt_sg2grip/model_final.pth`
  (iteration 13173, 3 epochs from the robot-aware YOLOX-S; only the `model` state is kept, the same weights used in all evaluations).
* v4 change: `smmt_pose/infer.py` `pose_rgb()` PnP block (RANSAC-SQPnP + fallbacks, `pnp_fallbacks` counter) and
  `settings.yaml` `pose.pnp_method` / `pose.pnp_iters`; `test_data/expected.json` regenerated with v4. Nothing else changed.
* Code: `gdrnpp_bop2022` fork, branch cuda128 @ `bf72c5a` + uncommitted SMMT changes (dataset registration, loaders),
  copied as they stood on 2026-11-18. The pipeline logic is in `smmt_pose/` and mirrors the evaluation code, so its
  outputs match the offline `test_gdrn.sh` + `smmt_14` + `smmt_25` chain (median 0.04 mm on real detections).

"""Apply the 2026-11-27 real-footage calibration (RGB + depth ICP / silhouette fit, user roll -1.75) to ffw_bg2_smtm.xml."""
import json, math, re, numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
W = "/opt/mjlab4/work/smmt_flips_20261126/v3"
SRC = f"{W}/xml_fix/ffw_bg2_smtm.orig.xml"; DST = f"{W}/x/smmt_male_in_gripper_flips_20261126/mujoco/ffw_bg2_smtm.xml"
J = json.load(open(f"{W}/camera_r_final_v3.json"))
# camera: optical frame (x right, y down, z fwd) in link7 -> camera_r_link body pose (camera xyaxes "0 -1 0 0 0 1" at body origin)
R_opt = Rot.from_matrix(np.array(J["rgb_cam_in_link7"]["R"])).as_matrix()          # re-orthonormalise the 6-digit matrix
t = np.array(J["rgb_cam_in_link7"]["t_m"])
R_mjcam_in_body = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
R_body = R_opt @ np.diag([1, -1, -1]) @ R_mjcam_in_body.T
q = Rot.from_matrix(R_body).as_quat()[[3, 0, 1, 2]]; q *= np.sign(q[0])
f_eff = 0.5 * (392.76715087890625 + 392.2668151855469); fovy = math.degrees(2 * math.atan(240 / f_eff))   # Isaac K_EFF: centred, mean f
ax = np.array([-0.003387, 0.999994, -0.000015]); ax /= np.linalg.norm(ax); jaw_shift = -1.308e-3 * ax   # jaw_boot.json median
lo, hi = J["jaw_joint_limits_recommended"]
s = open(SRC).read(); n0 = len(s)
def sub(pat, rep, s):
    s2, k = re.subn(pat, rep, s); assert k == 1, (pat, k); return s2
f = lambda v: " ".join(f"{x:.6f}" for x in v)
s = sub(r'<body name="camera_r_link" pos="[^"]*" quat="[^"]*">',
        f'<!-- 2026-11-27 calibrated to the real D405 colour camera (depth ICP + RGB silhouette fit on the flips bundle, user roll -1.75 deg;\n'
        f'                         camera_r_final_v3.json): vs CAD mount t (0.68, -0.06, 0.75) mm, rotvec (-0.71, 0.84, 1.15) deg in the optical frame.\n'
        f'                         CAD mount was pos="0.106251 -0.000017 -0.107109" quat="0.238971 -0.238915 0.665488 0.665536" -->\n'
        f'                    <body name="camera_r_link" pos="{f(t)}" quat="{f(q)}">', s)
s = sub(r'<camera name="wrist_cam_r" xyaxes="0 -1 0 0 0 1" fovy="58"/>',
        f'<camera name="wrist_cam_r" xyaxes="0 -1 0 0 0 1" fovy="{fovy:.3f}"/>  <!-- 640x480, mean f 392.52 = Isaac K_EFF (was 58) -->', s)
s = sub(r'<geom name="r_grip_top_visual" type="mesh"',
        f'<!-- 2026-11-27 real-footage fit, same as Isaac FFW_SG2_SMTM_v3b.usd: top-jaw VISUAL mesh shifted {jaw_shift[1]*1e3:.3f} mm along the hinge\n'
        f'                           axis (jaw_boot.json); collision boxes, joint and inertia unchanged, as in the USD -->\n'
        f'                      <geom name="r_grip_top_visual" pos="{" ".join(f"{x:.7f}" for x in jaw_shift)}" type="mesh"', s)
s = sub(r'(name="gripper_r_joint1" class="gripper" pos="[^"]*" axis="[^"]*") range="-0.56898 0.16598"',
        rf'\1 range="{lo:.5f} {hi:.5f}"', s)
s = sub(r'(<position name="1RG_actuator_gripper_r_joint1" joint="gripper_r_joint1" ctrlrange=)"-0.56898 0.16598"',
        rf'\1"{lo:.5f} {hi:.5f}"', s)
s = sub(r'(<!-- smtm: right gripper is a single hinge \(gripper_r_joint1\), no mimic joints -->)',
        r'\1\n    <!-- 2026-11-27 jaw range opened to -0.75 (real gripper opens past the CAD stop); real->model jaw map from RGB fit:\n'
        r'         gripper_r_joint1(model) = 0.7858 * gripper_r_joint1(real) - 0.7602 -->', s)
open(DST, "w").write(s); print("wrote", DST, n0, "->", len(s))
# verify
m = mujoco.MjModel.from_xml_path(DST); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
b = m.body("arm_r_link7").id; c = m.camera("wrist_cam_r").id; Rl = d.xmat[b].reshape(3, 3)
Ro = Rl.T @ d.cam_xmat[c].reshape(3, 3) @ np.diag([1, -1, -1]); to = Rl.T @ (d.cam_xpos[c] - d.xpos[b])
print("cam err vs calib: %.4f mm, %.4f deg" % (np.linalg.norm(to - t) * 1e3, np.degrees(Rot.from_matrix(R_opt.T @ Ro).magnitude())))
print("fovy", m.cam_fovy[c], "jaw range", m.jnt_range[m.joint("gripper_r_joint1").id], "ctrl", m.actuator_ctrlrange[m.actuator("1RG_actuator_gripper_r_joint1").id])
print("top jaw visual geom pos mm", (m.geom_pos[m.geom("r_grip_top_visual").id] * 1e3).round(4), "body pos", m.body_pos[m.body("gripper_r_top_smtm").id])
# contacts at full open / closed (no new penetration from the shift / wider range)
jq = m.jnt_qposadr[m.joint("gripper_r_joint1").id]
for v in (lo, -0.569, 0.0, hi):
    d.qpos[:] = m.qpos0; d.qpos[jq] = v; mujoco.mj_forward(m, d)
    pr = [(m.geom(d.contact[i].geom1).name, m.geom(d.contact[i].geom2).name, round(d.contact[i].dist * 1e3, 2)) for i in range(d.ncon)]
    print(f"jaw {v:+.3f}: {d.ncon} contacts", [p for p in pr if "grip" in p[0] + p[1] or "pad" in p[0] + p[1]])

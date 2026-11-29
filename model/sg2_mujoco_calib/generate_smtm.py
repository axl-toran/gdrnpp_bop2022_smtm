#!/usr/bin/env python3
"""ffw_bg2_smtm.xml: ffw_bg2.xml with the right wrist replaced (2026-11-02).

Right arm_r_link7: merged mesh arm_r_link7_smtm.stl (arm7 base + arm base + gripper base +
XM540 + bottom jaw + 45 deg slanted extender + D405 holder), the RH-P12 parallel gripper
removed, the top jaw arm_r_gripper_top_smtm.stl on a hinge (gripper_r_joint1) along the
XM540 axis, camera_r_link moved to the slanted mount. Left side unchanged.
Numbers: assets/ffw_bg2/arm_r_link7_smtm.json (FreeCAD fit to arm_r_link7.stl).
Re-run after ffw_bg2.xml changes:  python3 generate_smtm.py
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "ffw_bg2.xml").read_text()
# --preview DIR: write a copy with the flex pads drawn as plain boxes (used by smtm_collision_editor.py)
PREVIEW = Path(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else None
# --softpad: build the soft-pad variant (ffw_bg2_smtm_softpad.xml / scene_smtm_softpad.xml) instead of the rigid one.
# A plain run builds the rigid model and then calls itself with --softpad, so both stay in sync.
SOFTPAD = "--softpad" in sys.argv
# --female-base: also draw the SMTM female base (base + hardware + latch) welded at right_gripper_site.
# Off by default: the part is a task object, not robot hardware, and its placement is not settled
# (CAD orientation, overlaps the right jaw). The conn origin sites do not depend on it.
FEMALE_BASE = "--female-base" in sys.argv
# right-wrist inertials (mass, com, full inertia) from smtm_wrist_inertia.py (CAD parts + datasheet masses)
WRIST_INERTIA = json.loads((HERE / "assets/ffw_bg2/arm_r_link7_smtm_inertia.json").read_text())
def inertial_xml(key):
    e = WRIST_INERTIA[key]
    return (f'<inertial pos="{" ".join(f"{x:.7f}" for x in e["pos"])}" mass="{e["mass"]:.6f}" '
            f'fullinertia="{" ".join(f"{x:.6e}" for x in e["fullinertia"])}"/>')

# collision shapes / pads / tips: smtm_collision.json (mm / deg, in each item's body frame; edit with
# smtm_collision_editor.py). An entry with "mirror_of" is a copy of another one turned 180 deg about the body z
# axis (the two left fingers are such mirror images): centre/ends (-x, -y, z), tilt_y and rot_x negated,
# pinned x/y face flipped. Its own keys (body, mesh) are kept.
_doc = json.loads((HERE / "smtm_collision.json").read_text())
def mirrored(base, own):
    out = {**base, **{k: v for k, v in own.items() if k != "mirror_of"}}
    flip = lambda p: [-p[0], -p[1], p[2]]
    for k in ("center", "a", "b"):
        if k in base: out[k] = flip(base[k])
    for k in ("tilt_y", "rot_x"):
        if k in base: out[k] = -base[k]
    if "pin" in base and base["pin"][1] in "xy":
        out["pin"] = ("+" if base["pin"][0] == "-" else "-") + base["pin"][1]
    return out
def resolve(section):
    raw = _doc.get(section, {})
    def one(n):
        e = raw[n]
        return mirrored(one(e["mirror_of"]), e) if "mirror_of" in e else dict(e)
    return {n: one(n) for n in raw}
SHAPES, PADS, TIPS = resolve("shapes"), resolve("pads"), resolve("tips")
JAW = _doc.get("jaw", {"open_deg": -90.0, "closed_deg": 90.0})                  # top-jaw range, deg
JAW_RANGE = f'{math.radians(JAW["open_deg"]):.5f} {math.radians(JAW["closed_deg"]):.5f}'
def flex_box_xml(name, p, indent, contype, conaffinity):
    """Soft box: flexcomp grid (dim 3, trilinear), pinned on one face; or a plain box geom in preview mode.
    The grid always has 2 vertices along the pinned axis: with more, trilinear mode pins only some of that face's nodes."""
    mm = lambda v: " ".join(f"{x / 1000:.5f}" for x in v)
    h = math.radians(p.get("tilt_y", 0.0)) / 2
    q_tilt = (math.cos(h), 0.0, math.sin(h), 0.0)
    fq = lambda q: " ".join(f"{c:.7f}" for c in q)
    rgba = " ".join(f"{c:g}" for c in p["rgba"])
    if PREVIEW:
        return f'{indent}<geom name="{name}" type="box" size="{mm(p["half"])}" pos="{mm(p["center"])}" quat="{fq(q_tilt)}" rgba="{rgba}" contype="0" conaffinity="0"/>\n'
    # Trilinear puts its 8 nodes on the bounding box aligned with the PARENT BODY's axes, so a flexcomp pos/quat
    # (tilt, axis swap) moves the nodes off the pad and pins the wrong ones. The pad therefore sits unrotated in a
    # static child body "frame_<name>" that carries the pose; inside it local z IS the pinned axis.
    ax = "xyz".index(p["pin"][1])
    s = math.sqrt(0.5)
    perm, q_perm = {2: ((0, 1, 2), (1.0, 0.0, 0.0, 0.0)),     # local x,y,z = box x,y,z
                    1: ((0, 2, 1), (s, -s, 0.0, 0.0)),      # -90 deg about x: local z -> box y, local y -> box -z
                    0: ((2, 1, 0), (s, 0.0, s, 0.0))}[ax]   # +90 deg about y: local z -> box x, local x -> box -z
    def qmul(a, b):
        return (a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3], a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
                a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1], a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0])
    quat = qmul(q_tilt, q_perm)
    half = [p["half"][perm[i]] for i in range(3)]
    cnt = [max(2, int(p["count"][perm[i]])) for i in range(3)]; cnt[2] = 2       # 2 vertices across the pinned axis
    spacing = [2 * half[i] / (cnt[i] - 1) for i in range(3)]
    # which local z side is the pinned one: the box axis maps to +local z for z and y (see the rotations above),
    # and to +local z for x as well
    zside = 0 if p["pin"][0] == "-" else 1
    lo, hi = [0, 0, zside], [cnt[0] - 1, cnt[1] - 1, zside]
    return (f'{indent}<body name="frame_{name}" pos="{mm(p["center"])}" quat="{fq(quat)}">\n'
            f'{indent}  <flexcomp name="{name}" type="grid" dim="3" dof="trilinear" count="{" ".join(map(str, cnt))}" '
            f'spacing="{mm(spacing)}" radius="0.0005" rgba="{rgba}" mass="{p["mass"]:g}" '
            f'group="3">\n'                       # collision only: hidden like the other collision shapes (viewer: Flex groups 3)
            f'{indent}    <elasticity young="{p["young"]:g}" poisson="{p["poisson"]:g}" damping="{p["damping"]:g}"/>\n'
            f'{indent}    <contact contype="{contype}" conaffinity="{conaffinity}" selfcollide="none" condim="3"/>\n'
            f'{indent}    <pin gridrange="{" ".join(map(str, lo))}  {" ".join(map(str, hi))}"/>\n'
            f'{indent}  </flexcomp>\n'
            f'{indent}</body>\n')
PADS_AS_FLEX = SOFTPAD                       # rigid model: pads are boxes; soft-pad model: flex
def pad_xml(name, p, indent):
    left = p["body"].startswith(("gripper_l_", "arm_l_"))
    masks = (32, 343) if left else (64, 303)                    # the arm's lower-arm group
    if PADS_AS_FLEX or PREVIEW:
        return flex_box_xml(name, p, indent, *masks)
    # rigid for now: a collision box of the same size and place (hidden like the other collision shapes)
    mm = lambda v: " ".join(f"{x / 1000:.5f}" for x in v)
    h = math.radians(p.get("tilt_y", 0.0)) / 2
    return (f'{indent}<geom name="{name}" type="box" size="{mm(p["half"])}" pos="{mm(p["center"])}" '
            f'quat="{math.cos(h):.7f} 0 {math.sin(h):.7f} 0" rgba="0.95 0.95 0.95 0.4" contype="{masks[0]}" conaffinity="{masks[1]}"/>\n')
def pads_xml(body, indent):
    return "".join(pad_xml(n, p, indent) for n, p in PADS.items() if p["body"] == body)
def shape_geom(name, s, rgba):
    m = lambda v: " ".join(f"{x / 1000:.5f}" for x in v)
    if s["type"] == "capsule":
        geo = f'type="capsule" size="{s["r"] / 1000:.5f}" fromto="{m(s["a"])} {m(s["b"])}"'
    else:
        h = math.radians(s.get("tilt_y", 0.0)) / 2
        geo = f'type="box" size="{m(s["half"])}" pos="{m(s["center"])}" quat="{math.cos(h):.7f} 0 {math.sin(h):.7f} 0"'
    return f'<geom name="{name}" {geo} rgba="{rgba}" contype="64" conaffinity="303"/>'
def shapes_xml(body, indent, rgba):
    return "".join(f"{indent}{shape_geom(n, s, rgba)}\n" for n, s in SHAPES.items() if s["body"] == body)

def once(text, old, new):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"expected exactly one match, found {n}: {old[:80]!r}")
    return text.replace(old, new)

t = once(src, '<mujoco model="ffw_bg2">', '<mujoco model="ffw_bg2_smtm">')

t = once(t, '    <mesh name="arm_r_link7" file="ffw_bg2/arm_r_link7.stl" scale="0.001 0.001 0.001"/>\n',
         '    <mesh name="arm_r_link7" file="ffw_bg2/arm_r_link7.stl" scale="0.001 0.001 0.001"/>\n'
         '    <mesh name="arm_r_link7_smtm_nojaw" file="ffw_bg2/arm_r_link7_smtm_nojaw.stl" scale="0.001 0.001 0.001"/>\n'
         '    <mesh name="arm_r_gripper_bot_smtm" file="ffw_bg2/arm_r_gripper_bot_smtm.stl" scale="0.001 0.001 0.001"/>\n'
         '    <mesh name="arm_r_gripper_top_smtm" file="ffw_bg2/arm_r_gripper_top_smtm.stl" scale="0.001 0.001 0.001"/>\n')
# base visual = the real SG2 (meshes from ffw_description/meshes/ffw_sg2_rev1_follower, layout as the SG2 URDF and
# ROBOTIS robotis_mujoco_menagerie ffw_sg2.xml): mobile base + lift column + 3 swerve modules (steer + wheel), fixed.
# Heights are the same as ffw_bg2 (arm_base_link 1.4316 m, wheels on the ground at z 0). Visual only: collision unchanged.
# lighter visual meshes for batch rendering (originals kept next to them): base_mobile_assy_opt.stl = Blender
# decimate to 25 % (120404 -> 30100 faces), deviation mean 0.31 mm / 99 % 1.7 mm / max 3.1 mm (2026-11-11)
_SG2_FILE = {"base_mobile_assy": "base_mobile_assy_opt"}
_sg2 = ["base_mobile_assy", "lift_link"] + [f"{w}_wheel_{k}_link" for w in ("left", "right", "rear") for k in ("steer", "drive")]
t = once(t, '    <mesh name="body_arm_assy" file="ffw_bg2/body_arm_assy.stl" scale="0.001 0.001 0.001"/>\n',
         '    <mesh name="body_arm_assy" file="ffw_bg2/body_arm_assy.stl" scale="0.001 0.001 0.001"/>\n'
         + "".join(f'    <mesh name="sg2_{_m}" file="ffw_sg2/{_SG2_FILE.get(_m, _m)}.stl" scale="0.001 0.001 0.001"/>\n' for _m in _sg2))
_steer = {"left": "0.1371 0.2554 0.27555", "right": "0.1371 -0.2554 0.27555", "rear": "-0.2899 0 0.27555"}
_v = 'contype="0" conaffinity="0"'
t = once(t, f'    <geom type="mesh" rgba="0.2 0.2 0.2 0.5" mesh="base_mobile_assy" {_v}/>\n',
         f'    <!-- SG2 base (visual only) -->\n'
         f'    <geom name="sg2_base_visual" type="mesh" rgba="0.2 0.2 0.2 1" mesh="sg2_base_mobile_assy" {_v}/>\n'
         f'    <geom name="sg2_lift_visual" type="mesh" rgba="0.7 0.7 0.7 1" mesh="sg2_lift_link" {_v}/>\n'
         + "".join(f'    <geom name="sg2_{w}_steer_visual" type="mesh" rgba="0.2 0.2 0.2 1" mesh="sg2_{w}_wheel_steer_link" pos="{_steer[w]}" {_v}/>\n'
                   f'    <geom name="sg2_{w}_wheel_visual" type="mesh" rgba="0.2 0.2 0.2 1" mesh="sg2_{w}_wheel_drive_link" '
                   f'pos="{" ".join(f"{float(a) + float(b):g}" for a, b in zip(_steer[w].split(), ("0", "0", "-0.18905")))}" {_v}/>\n'
                   for w in ("left", "right", "rear")))

# torso on the lift rail: ffw_bg2.xml (and ROBOTIS menagerie ffw_sg2.xml) mount arm_base_link at x +0.0055, which
# leaves a ~25 mm gap between the torso's back plate and the SG2 lift rail. The real robot (ffw_sg2_smtm URDF,
# body origin -0.0199) sits 25.4 mm further back -> use the URDF value; moves torso, head and both arms together.
t = once(t, '<body name="arm_base_link" pos="0.0055 0 1.4316">', '<body name="arm_base_link" pos="-0.0199 0 1.4316">')

# left RH-P12 finger tips (only the left gripper uses r2/l2 here): soft, sharp, narrow tips (same finger frame)
t = once(t, '<mesh name="r2" file="rh_p12_rn/r2.stl"', '<mesh name="r2" file="rh_p12_rn/r2_soft_tip_sharp_narrow.stl"')
t = once(t, '<mesh name="l2" file="rh_p12_rn/l2.stl"', '<mesh name="l2" file="rh_p12_rn/l2_soft_tip_sharp_narrow.stl"')
# tip visuals from FreeCAD soft_tip_gripper.FCStd (SoftTip_top_white, TipMount_SoftPad_black): visual only
for _m in ("r2", "l2"):
    _line = f'    <mesh name="{_m}" file="rh_p12_rn/{_m}_soft_tip_sharp_narrow.stl" scale="0.001 0.001 0.001"/>\n'
    t = once(t, _line, _line + f'    <mesh name="{_m}_mount" file="rh_p12_rn/{_m}_soft_tip_mount.stl" scale="0.001 0.001 0.001"/>\n')
# {r2,l2}_soft_tip_sharp_narrow.stl = soft tip top part only (white);
# {r2,l2}_soft_tip_mount.stl = TipMount + traced finger bottom + 2 mm soft pad, one solid (black)

I = " " * 20
t = once(t, f'{I}<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="arm_r_link7" contype="0" conaffinity="0"/>\n',
f'''{I}<!-- smtm: wrist mesh (link7 frame) replacing arm_r_link7.stl: everything rigid except the bottom jaw
{I}     (arm_r_link7_smtm.stl minus the jaw), plus the bottom jaw on its own, drawn white -->
{I}<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="arm_r_link7_smtm_nojaw" contype="0" conaffinity="0"/>
{I}<geom name="r_grip_bot_visual" type="mesh" rgba="0.95 0.95 0.95 1" mesh="arm_r_gripper_bot_smtm" contype="0" conaffinity="0"/>
{I}<!-- smtm collision shapes (link7 frame) from smtm_collision.json: XM540 capsule, bottom jaw (plate box,
{I}     2 capsules along the hook, tip box parallel to the top jaw's closing face), slanted extender, D405 holder -->
''' + shapes_xml("link7", I, "0.3 0.3 0.8 0.3") + pads_xml("link7", I) + f'''{I}<!-- smtm added hardware, welded: XH540-V270-R 165 g (datasheet) + PETG 90 % fill extender and bottom jaw
{I}     + aluminium camera bracket; inertia from the CAD parts (smtm_wrist_inertia.py, rough estimate) -->
{I}<body name="gripper_r_mount_smtm">
{I}  {inertial_xml("gripper_r_mount_smtm")}
{I}</body>
''')

t = once(t, f'{I}<body name="camera_r_link" pos="0.09823751 4.406892e-14 -0.07248944" quat="0.4754351 -0.4754351 0.5234133 0.5234133">\n',
f'''{I}<!-- smtm: slanted mount = old pose moved by the holder delta (exactly 45 deg about link7 y);
{I}     2026-11-27 extender flipped (wide end on CBASE, narrow end to the D405): +(3.852, -0.016, 9.194) mm, no rotation -->
{I}<body name="camera_r_link" pos="0.106251 -0.000017 -0.107109" quat="0.238971 -0.238915 0.665488 0.665536">
{I}  <!-- render camera: looks along camera_r_link +x, image up = +z -->
{I}  <camera name="wrist_cam_r" xyaxes="0 -1 0 0 0 1" fovy="58"/>
''')

# right link7: ffw_bg2's 384.4 g included the RH-P12 base the smtm wrist removed -> link7 alone; camera = D405 60 g
t = once(t, '<inertial pos="-0.00242011 -0.00201564 -0.0911446" quat="0.703942 -0.0528198 -0.0236914 0.707894" mass="0.384359" diaginertia="0.00125471 0.0011001 0.000310982"/>',
         inertial_xml("arm_r_link7"))
_c0 = t.index('<body name="camera_r_link"'); _c1 = t.index("</body>", _c0)
_seg = t[_c0:_c1]
_old_cam = '<inertial pos="-0.007609413 -0.009082697 8.461038e-05" mass="0.072" fullinertia="2.01358e-05 1.31924e-05 1.32026e-05 -2.80123e-08 1.97452e-08 -7.53839e-10"/>'
assert _seg.count(_old_cam) == 1, "camera_r_link inertial"
t = t[:_c0] + _seg.replace(_old_cam, inertial_xml("camera_r_link")) + t[_c1:]
# drop the RH-P12 right gripper (commented base + 4 finger bodies) -> the hinged top jaw
start = t.index(f"{I}<!-- Right hand base -->")
l1 = t.index('<body name="gripper_r_rh_p12_rn_l1"')
end = t.index("</body>", t.index("</body>", l1) + 1) + len("</body>\n")   # closes l2, then l1
t = t[:start] + f'''{I}<!-- smtm gripper: top jaw on the XM540 axis; 0 = the jaw pose of the CAD assembly. Range from
{I}     smtm_collision.json "jaw": open {JAW["open_deg"]:g} deg = top jaw flat to the link7 XOY plane,
{I}     closed {JAW["closed_deg"]:g} deg = the two pads just touch. -->
{I}<body name="gripper_r_top_smtm">
{I}  {inertial_xml("gripper_r_top_smtm")}
{I}  <joint name="gripper_r_joint1" class="gripper" pos="0.0060662 -0.0245411 -0.13275" axis="-0.003387 0.999994 -0.000015" range="{JAW_RANGE}"/>
{I}  <geom name="r_grip_top_visual" type="mesh" rgba="0.95 0.95 0.95 1" mesh="arm_r_gripper_top_smtm" contype="0" conaffinity="0"/>
{I}  <!-- top-jaw collision shapes from smtm_collision.json (body frame = link7 frame at jaw angle 0) -->
''' + shapes_xml("top", I + "  ", "0.8 0.3 0.3 0.3") + pads_xml("top", I + "  ") + f'''{I}</body>
''' + t[end:]

t = once(t, '''    <!-- Right gripper: slave joints mimic gripper_r_joint1 with gearing = 1 -->
    <joint joint1="gripper_r_joint2" joint2="gripper_r_joint1" polycoef="0 1 0 0 0"/>
    <joint joint1="gripper_r_joint3" joint2="gripper_r_joint1" polycoef="0 1 0 0 0"/>
    <joint joint1="gripper_r_joint4" joint2="gripper_r_joint1" polycoef="0 1 0 0 0"/>
''', "    <!-- smtm: right gripper is a single hinge (gripper_r_joint1), no mimic joints -->\n")

t = once(t, '<position name="1RG_actuator_gripper_r_joint1" joint="gripper_r_joint1" ctrlrange="0.000 1.12500" class="gripper"/>',
         f'<position name="1RG_actuator_gripper_r_joint1" joint="gripper_r_joint1" ctrlrange="{JAW_RANGE}" class="gripper"/>')

# visuals as in the peg-hole sim model: grey right link6, left hand base shown (visual only),
# collision primitives in geom group 3 (not drawn by default; viewer: Group enable -> Geom 3)
t = once(t, '<geom type="mesh" rgba="1.0 0.2 0.2 1" mesh="arm_r_link6"', '<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="arm_r_link6"')
t = once(t, '<!-- <geom pos="0 0 -0.078" quat="0 0 1 0" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base" contype="0" conaffinity="0"/> -->',
         '<geom pos="0 0 -0.078" quat="0 0 1 0" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base" contype="0" conaffinity="0"/>')
# left RH-P12 gripper turned 90 deg about link7 z (its approach axis): it opens vertically instead of
# horizontally. Fingers wrapped in a welded body; hand-base visual and left TCP site turned the same way.
I20 = " " * 20
t = once(t, '<geom pos="0 0 -0.078" quat="0 0 1 0" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base"',
         '<geom pos="0 0 -0.078" quat="0 -0.7071068 0.7071068 0" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base"')

# 2026-11-11 left link7 + gripper from STEP (FreeCAD ~/Documents/FreeCAD/soft_tip_gripper.FCStd):
#   ffw_bg2/arm_l_link7_from_step.stl    = CBASE + C405 camera mount (STEP_PKG), link7 frame
#   ffw_bg2/arm_l_arm_base_from_step.stl = Arm_base (STEP_PKG), link7 frame, separate geom
#   (gripper base mesh: original rh_p12_rn/base.stl, same frame; only its pose changes)
# The gripper (base geom + gripper_l_rot90 subtree) is moved by the FreeCAD alignment (gripper top square
# coplanar/concentric with the Arm_base square): 6.0 mm along link7 x, 0.35 deg (the Assembly's tilt).
# Set L7_FROM_STEP = False to go back to the original meshes and pose.
L7_FROM_STEP = True
if L7_FROM_STEP:
    _l7 = '    <mesh name="arm_l_link7" file="ffw_bg2/arm_l_link7.stl" scale="0.001 0.001 0.001"/>\n'
    t = once(t, _l7, '    <mesh name="arm_l_link7" file="ffw_bg2/arm_l_link7_from_step.stl" scale="0.001 0.001 0.001"/>\n'
                     '    <mesh name="arm_l_arm_base" file="ffw_bg2/arm_l_arm_base_from_step.stl" scale="0.001 0.001 0.001"/>\n')
    # gripper base: original rh_p12_rn/base.stl kept (base_from_step.stl, 498 facets, looked blocky); pose below still applies
    _g = '<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="arm_l_link7" contype="0" conaffinity="0"/>'
    _i = t.index(_g); _ind = t[t.rindex("\n", 0, _i) + 1:_i]
    t = once(t, _g, _g + f'\n{_ind}<geom name="arm_l_arm_base_visual" type="mesh" rgba="0.6 0.6 0.6 1" mesh="arm_l_arm_base" contype="0" conaffinity="0"/>')
    t = once(t, '<geom pos="0 0 -0.078" quat="0 -0.7071068 0.7071068 0" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base"',
                '<geom pos="0.005684 -0.000045 -0.078024" quat="0.0015110 0.7054594 -0.7087475 -0.0013502" type="mesh" rgba="0.2 0.2 0.2 1" mesh="base"')
GRIP_L_ROT90 = ('pos="0.006000 -0.000028 -0.000024" quat="0.7087475 0.0013502 0.0015110 0.7054594"' if L7_FROM_STEP
                else 'quat="0.7071068 0 0 0.7071068"')
t = once(t, '<site name="left_gripper_site" type="sphere" size="0.02" pos="0 0 -0.235" quat="0.7071068 0 0.7071068 0"',
         '<site name="left_gripper_site" type="sphere" size="0.02" pos="0 0 -0.235" quat="0.5 -0.5 0.5 0.5"')
gs = t.index(f"{I20}<!-- Left hand gripper -->")
l1 = t.index('<body name="gripper_l_rh_p12_rn_l1"')
ge = t.index("</body>", t.index("</body>", l1) + 1) + len("</body>\n")          # closes l2, then l1
t = (t[:gs] + f'{I20}<!-- smtm: left gripper turned 90 deg about link7 z (opens vertically) -->\n'
     f'{I20}<body name="gripper_l_rot90" {GRIP_L_ROT90}>\n'
     + t[gs:ge] + f"{I20}</body>\n" + t[ge:])

# left soft tips (rigid): in each tip body the old finger collision box goes; the tip mesh is turned rot_x deg
# about the finger x axis (contact face parallel to the collision box) and named; the body's collision shapes
# and slim flex layer from smtm_collision.json go in
for name, tp in TIPS.items():
    body, mesh = tp["body"], tp["mesh"]
    b0 = t.index(f'<body name="{body}"'); b1 = t.index("</body>", b0)
    seg = t[b0:b1]
    seg, nbox = re.subn(r'\s*<geom type="box" size="0\.0125 0\.0075 0\.024"[^>]*contype="32" conaffinity="343"/>', "", seg)
    if nbox != 1:
        raise SystemExit(f"{body}: expected one finger collision box, found {nbox}")
    mesh_geom = f'<geom type="mesh" rgba="0.2 0.2 0.2 1" mesh="{mesh}" contype="0" conaffinity="0"/>'
    if seg.count(mesh_geom) != 1:
        raise SystemExit(f"{body}: expected one {mesh} mesh geom")
    h = math.radians(tp["rot_x"]) / 2
    ind = " " * 24
    new = (f'<geom name="{name}_visual" type="mesh" quat="{math.cos(h):.7f} {math.sin(h):.7f} 0 0" rgba="0.95 0.95 0.95 1" '
           f'mesh="{mesh}" contype="0" conaffinity="0"/>\n'
           f'{ind}<geom name="{name}_mount_visual" type="mesh" quat="{math.cos(h):.7f} {math.sin(h):.7f} 0 0" rgba="0.2 0.2 0.2 1" '
           f'mesh="{mesh}_mount" contype="0" conaffinity="0"/>\n'
           f'{ind}<!-- tip collision (smtm_collision.json): rigid box + slim flex layer on the contact face -->\n'
           + shapes_xml(body, ind, "0.3 0.3 0.8 0.3") + pads_xml(body, ind)).rstrip("\n")
    seg = seg.replace(mesh_geom, new)
    t = t[:b0] + seg + t[b1:]

t, n = re.subn(r'<geom (?![^>]*contype="0")(?=[^>]*contype=")', '<geom group="3" ', t)
print(f"collision geoms moved to group 3: {n}")

# margin 0 + gap 0 (2026-11-10: tolerance band disabled; it was gap 0.1, then 0.025 -- too many far contacts
# reported in the viewer). Only real touching is detected. To get distance reports again use gap > 0 with
# margin 0: MuJoCo adds both geoms' values, so a pair is DETECTED below 2*gap, but a contact only pushes when the
# geoms really touch -> same physics as margin 0. (margin 0.1 + gap 0 pushed every pair closer than
# 0.2 m apart, e.g. arm_base_link-link4 at 113 mm in the home pose.)
t = once(t, '<geom margin="0.30" gap="0.0" />', '<geom margin="0.0" gap="0.0" />')

# Collision masks: the ffw_bg2.xml groups unchanged, except link3. link3 never touches its own link5 /
# link6 / link7 / gripper (closest 153 / 158 / 53 / 164 mm, joint6 limited) and those pairs only made
# ghost contacts, so link3 collides ONLY with the other arm's link4..gripper: contype 0 (nothing
# targets it) and conaffinity = the other arm's link4 bit + lower-arm bit. link1/2 keep colliding with
# their own link5/6/7 (link2-link6 really touches when the elbow folds). No new bits, no <exclude>s.
B, UL, UR, L4, R4, LL, LR = 1, 2, 4, 8, 16, 32, 64
MASK = {B: (B, 376), UL: (UL, 368), UR: (UR, 360), L4: (L4, 337), R4: (R4, 297), LL: (LL, 343), LR: (LR, 303),
        "L3": (0, R4 + LR + 256), "R3": (0, L4 + LL + 256)}           # ffw_bg2.xml values + link3
GROUP = {"pole": B, "drive": B, "arm_base_link": B, "head_link2": B,
         "arm_l_link1": UL, "arm_l_link2": UL, "arm_r_link1": UR, "arm_r_link2": UR,
         "arm_l_link3": "L3", "arm_r_link3": "R3", "arm_l_link4": L4, "arm_r_link4": R4,
         "arm_l_link5": LL, "arm_l_link6": LL, "arm_l_link7": LL,
         "arm_r_link5": LR, "arm_r_link6": LR, "arm_r_link7": LR}
def group_of(body):
    if body in GROUP:
        return GROUP[body]
    if body.startswith("gripper_l_"):
        return LL
    if body.startswith("gripper_r_"):
        return LR
    raise SystemExit(f"collision geom on body {body!r} has no group")

# walk the tags in order with a body stack, so a geom is assigned to the body that really contains it
# (a geom can come AFTER a child body, e.g. arm_r_link7's capsule after gripper_r_mount_smtm)
out, pos, n, stack = [], 0, 0, []
for mt in re.finditer(r'<!--.*?-->|<body\b[^>]*?(/?)>|</body>|<geom\b[^>]*>', t, re.S):
    tok = mt.group(0)
    if tok.startswith("<!--"):
        continue
    if tok.startswith("<body"):
        if not mt.group(1):
            stack.append(re.search(r'name="([^"]+)"', tok).group(1))
        continue
    if tok == "</body>":
        stack.pop()
        continue
    if 'contype="0"' in tok or "contype=" not in tok or not stack:
        continue
    ct, ca = MASK[group_of(stack[-1])]; n += 1
    new = re.sub(r'contype="\d+"', f'contype="{ct}"', tok)
    new = re.sub(r'conaffinity="\d+"', f'conaffinity="{ca}"', new)
    out.append(t[pos:mt.start()]); out.append(new); pos = mt.end()
out.append(t[pos:]); t = "".join(out)
assert not stack, stack
print(f"collision geoms regrouped: {n}")

# drop mesh assets no geom uses any more (e.g. the BG2 base_mobile_assy and the old arm_r_link7 the smtm parts replaced)
_used = set(re.findall(r'<geom [^>]*mesh="([^"]+)"', t))
_unused = [nm for nm in re.findall(r'<mesh name="([^"]+)"', t) if nm not in _used]
t = re.sub(r'\s*<mesh name="(' + "|".join(map(re.escape, _unused)) + r')" [^>]*/>', "", t) if _unused else t
print(f"unused meshes dropped: {_unused}")

# ---- end-effector frames ----------------------------------------------------
# The gripper TCPs live on arm_<l|r>_link7 -- the last link both arms share, since
# the grippers get swapped.  ../../sg2_ee_gui.py edits ee_frames.json (pos [m] and
# quat [w x y z] in that link) and re-runs this script, so the frames survive a
# rebuild; without the file the values below stay as generated.
_EE_JSON = HERE / "ee_frames.json"
if _EE_JSON.exists():
    _ee = json.loads(_EE_JSON.read_text())
    for _side, _site in (("left", "left_gripper_site"), ("right", "right_gripper_site")):
        _e = _ee[_side]
        _pos = " ".join(f"{x:.7g}" for x in _e["pos"])
        _quat = " ".join(f"{x:.7g}" for x in _e["quat"])
        _pat = re.compile(r'(<site name="' + re.escape(_site) + r'"[^>]*?)pos="[^"]*"([^>]*?)quat="[^"]*"')
        def _sub(mo, _pos=_pos, _quat=_quat):
            return mo.group(1) + f'pos="{_pos}"' + mo.group(2) + f'quat="{_quat}"'
        t, _n = _pat.subn(_sub, t)
        if _n != 1:
            raise SystemExit(f"ee_frames.json: {_site} matched {_n} site lines")
        print(f"ee frame {_site}: pos {_pos}  quat {_quat}")

    # ---- SMTM female base carried by the right gripper ----------------------
    if FEMALE_BASE:
        # The female half of the SMTM connector (base + hardware + latch) rides on
        # the right TCP: a welded body at the right EE frame, orientation aligned
        # with that frame (same pos/quat as right_gripper_site), so it follows the
        # frame when the GUI moves it.  Visual only for now -- mass 0 geoms with no
        # contact -- so it cannot disturb the robot until the placement is settled.
        _latch_off, _latch_quat = (0, 0.00965, -0.01295), (1, 0, 0, 0)   # closed, base frame
        _m = re.search(r'\n( *)(<site name="right_gripper_site"[^>]*/>)\n', t)
        if not _m:
            raise SystemExit("smtm base: right_gripper_site line not found")
        _ind = _m.group(1)
        _lo = " ".join(f"{x:.6g}" for x in _latch_off)
        _pos_r = " ".join(f"{x:.7g}" for x in _ee["right"]["pos"])
        _quat_r = " ".join(f"{x:.7g}" for x in _ee["right"]["quat"])
        _block = (
            f'\n{_ind}<!-- SMTM female base carried on the right TCP: base + hardware + latch,\n'
            f'{_ind}     welded at the right EE frame with its orientation (right_gripper_site in\n'
            f'{_ind}     ee_frames.json).  Visual only: no mass, no contact. -->\n'
            f'{_ind}<body name="smtm_base_ee" pos="{_pos_r}" quat="{_quat_r}">\n'
            f'{_ind}  <geom name="smtm_base_ee_base" type="mesh" mesh="smtm_base" rgba="0.05 0.05 0.05 1" contype="0" conaffinity="0" mass="0"/>\n'
            f'{_ind}  <geom name="smtm_base_ee_hardware" type="mesh" mesh="smtm_base_hardware" rgba="0.72 0.74 0.78 1" contype="0" conaffinity="0" mass="0"/>\n'
            f'{_ind}  <geom name="smtm_base_ee_latch" type="mesh" mesh="smtm_latch" pos="{_lo}" rgba="0.30 0.30 0.32 1" contype="0" conaffinity="0" mass="0"/>\n'
            f'{_ind}</body>\n')
        t = t.replace(_m.group(0), _m.group(0) + _block, 1)
        t = t.replace("  </asset>",
                      f'\n    <mesh name="smtm_base" file="smtm/base.stl" scale="0.001 0.001 0.001"/>'
                      f'\n    <mesh name="smtm_base_hardware" file="smtm/base_hardware.stl" scale="0.001 0.001 0.001"/>'
                      f'\n    <mesh name="smtm_latch" file="smtm/latch.stl" scale="0.001 0.001 0.001"/>'
                      '\n  </asset>', 1)
        print(f"smtm base on the right TCP: pos {_pos_r}  quat {_quat_r}")

# ---- SMTM connector origin sites (assembly task) ------------------------------
# The connector origin (centre of the female base's bottom face in the mated pose,
# shared by the male plug) at the middle of the connector-pose sampling range,
# fixed in each gripper-site frame (CONN_ORIGIN_SITES.md, 2026-11-24): xyz [m] and
# rpy [deg] (R = Rz(yaw) Ry(pitch) Rx(roll)) relative to <side>_gripper_site, so
# the sites follow the TCPs when ee_frames.json moves them.
CONN_SITES = {
    "left":  ((0.0, -0.016, -0.0115), (0.0, 0.0, 90.0)),
    "right": ((0.025, 0.0, -0.016), (0.0, 0.0, 0.0)),
}
def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2)
def _qrot(q, v):
    w, x, y, z = _qmul(_qmul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)
def _rpy_quat(r, p, y):
    r, p, y = (math.radians(a) / 2 for a in (r, p, y))
    qx = (math.cos(r), math.sin(r), 0.0, 0.0)
    qy = (math.cos(p), 0.0, math.sin(p), 0.0)
    qz = (math.cos(y), 0.0, 0.0, math.sin(y))
    return _qmul(_qmul(qz, qy), qx)
for _side, (_off, _rpy) in CONN_SITES.items():
    _m = re.search(r'\n( *)(<site name="' + _side + r'_gripper_site"[^>]*pos="([^"]*)"[^>]*quat="([^"]*)"[^>]*/>)\n', t)
    if not _m:
        raise SystemExit(f"conn site: {_side}_gripper_site line not found")
    _ind = _m.group(1)
    _gp = [float(x) for x in _m.group(3).split()]
    _gq = [float(x) for x in _m.group(4).split()]
    _n = math.sqrt(sum(x * x for x in _gq)); _gq = [x / _n for x in _gq]
    _cp = [a + b for a, b in zip(_gp, _qrot(_gq, _off))]
    _cq = _qmul(_gq, _rpy_quat(*_rpy))
    _site = (f'\n{_ind}<!-- SMTM connector origin (female bottom-face centre, shared by male) at the sampling mid pose: '
             f'{_side}_gripper_site * mid of sg2_conn_ranges.json -->\n'
             f'{_ind}<site name="{_side}_conn_origin_site" type="sphere" size="0.003" '
             f'pos="{" ".join(f"{x:.7g}" for x in _cp)}" quat="{" ".join(f"{x:.7g}" for x in _cq)}" '
             f'rgba="1.0 0.5 0.0 0.6"/>\n')
    t = t.replace(_m.group(0), "\n" + _ind + _m.group(2) + _site, 1)
    print(f"conn site {_side}_conn_origin_site: pos {_cp}")

t = t.replace("<mujoco", "<!-- GENERATED by generate_smtm.py from ffw_bg2.xml -- edit the generator, not this file -->\n<mujoco", 1)
if PREVIEW:                                  # editor preview: pads as boxes, absolute mesh dir, written elsewhere
    PREVIEW.mkdir(parents=True, exist_ok=True)
    tp = once(t, 'meshdir="assets"', f'meshdir="{HERE / "assets"}"')
    (PREVIEW / "ffw_bg2_smtm_preview.xml").write_text(tp)
    sp = once((HERE / "scene.xml").read_text(), '<include file="ffw_bg2.xml"/>', '<include file="ffw_bg2_smtm_preview.xml"/>')
    (PREVIEW / "scene_smtm_preview.xml").write_text(sp)
    print(f"wrote preview to {PREVIEW}")
    sys.exit(0)
if SOFTPAD:
    # soft-pad variant (tested 2026-11-10, Euler + Newton at 2 ms):
    # 1. the two left fingers may touch each other (their tip box + pad only): r2 gets a spare bit in contype,
    #    l2 the same bit in conaffinity, so each finger still ignores its own parts
    used = 0
    for x in re.findall(r'(?:contype|conaffinity)="(\d+)"', t):
        used |= int(x)
    BIT = next(1 << i for i in range(31) if not used & (1 << i))
    # 2. stiffer contact on the tip parts (default solref 0.02 lets them sink ~1.5 mm into each other)
    TIPC = 'solref="0.004 1" solimp="0.95 0.99 0.001"'
    def _tip(tag, side):
        ct, ca = (int(x) for x in re.search(r'contype="(\d+)" conaffinity="(\d+)"', tag).groups())
        ct, ca = (ct | BIT, ca) if side == "r2" else (ct, ca | BIT)
        return re.sub(r'contype="\d+" conaffinity="\d+"', f'contype="{ct}" conaffinity="{ca}" {TIPC}', tag)
    t, k1 = re.subn(r'<geom [^>]*name="l_tip_(r2|l2)_box"[^>]*/>', lambda mo: _tip(mo.group(0), mo.group(1)), t)
    t, k2 = re.subn(r'<flexcomp name="l_tip_(r2|l2)_pad".*?</flexcomp>',
                    lambda mo: re.sub(r'<contact [^>]*/>', lambda c: _tip(c.group(0), mo.group(1)), mo.group(0)), t, flags=re.S)
    assert (k1, k2) == (2, 2), (k1, k2)
    t = t.replace("GENERATED by generate_smtm.py from ffw_bg2.xml", "GENERATED by generate_smtm.py --softpad from ffw_bg2.xml (soft-pad variant)", 1)
    (HERE / "ffw_bg2_smtm_softpad.xml").write_text(t)
    scene = once((HERE / "scene.xml").read_text(), '<include file="ffw_bg2.xml"/>', '<include file="ffw_bg2_smtm_softpad.xml"/>')
    scene = once(scene, '<mujoco model="ffw scene alx6186">', '<mujoco model="ffw scene smtm softpad">')
    (HERE / "scene_smtm_softpad.xml").write_text(scene)
    print(f"wrote ffw_bg2_smtm_softpad.xml, scene_smtm_softpad.xml (left fingers touch via bit {BIT})")
    sys.exit(0)
(HERE / "ffw_bg2_smtm.xml").write_text(t)
scene = once((HERE / "scene.xml").read_text(), '<include file="ffw_bg2.xml"/>', '<include file="ffw_bg2_smtm.xml"/>')
scene = once(scene, '<mujoco model="ffw scene alx6186">', '<mujoco model="ffw scene smtm">')
(HERE / "scene_smtm.xml").write_text(scene)
print("wrote ffw_bg2_smtm.xml, scene_smtm.xml")
import subprocess
subprocess.run([sys.executable, __file__, "--softpad"] + (["--female-base"] if FEMALE_BASE else []), check=True)

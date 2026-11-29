"""Render the right wrist camera (wrist_cam_r) of ffw_bg2_smtm.xml from the recorded joint states at a bundle frame,
place the detected parts (calibrated-K pipeline, smoothed avg-10 poses) in the scene, and save
real | MuJoCo | 50/50 blend | real + MuJoCo edges.   Needs: mujoco >= 3.2, numpy, opencv.
   MUJOCO_GL=egl python mujoco/render_wrist_cam.py --frames 600 2700 4400 [--out sim_out]
Camera: vertical FOV from the robot camera_info fy, principal point applied as an image shift. Gripper: real
gripper_r_joint1 -> model = 0.7858*real - 0.7602 (RGB fit on this bundle, 2026-11-27), clipped to the model range."""
import os, json, math, argparse, numpy as np, cv2
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(H)
ap = argparse.ArgumentParser(); ap.add_argument("--frames", type=int, nargs="+", default=[600, 1000, 1981, 2700, 3376, 4200, 4400]); ap.add_argument("--out", default=f"{B}/sim_out")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
K = np.array([[392.76715087890625, 0, 321.14630126953125], [0, 392.2668151855469, 241.7111358642578], [0, 0, 1]])
J = np.load(f"{B}/joint_states/cam0_joints_at_rgb.npz"); names = list(J["names"]); pos = J["position"]
P = np.load(f"{B}/pipeline_poses_all_frames_calK.npz")
spec = mujoco.MjSpec.from_file(f"{H}/ffw_bg2_smtm.xml"); spec.meshdir = f"{H}/assets"
for o, f, rgba in ((1, "smmt_female_obj1.stl", [0.2, 0.55, 1.0, 1]), (2, "smmt_male_obj2.stl", [1.0, 0.75, 0.1, 1])):
    spec.add_mesh(name=f"smmt{o}", file=f"{H}/{f}", scale=[0.001] * 3)      # deploy meshes, mm, model frame of the poses
    for k in range(4):
        b = spec.worldbody.add_body(name=f"part{o}_{k}", mocap=True, pos=[0, 0, -10])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"smmt{o}", rgba=rgba, contype=0, conaffinity=0)
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.7] * 3); spec.worldbody.add_light(pos=[1.5, 0, 2], dir=[-1, 0, -1], diffuse=[0.4] * 3)
m = spec.compile(); d = mujoco.MjData(m)
cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam_r"); m.cam_fovy[cam] = math.degrees(2 * math.atan(240 / K[1, 1]))
m.vis.map.znear = 0.005 / m.stat.extent
jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper_r_joint1"); jlo, jhi = m.jnt_range[jaw]
r = mujoco.Renderer(m, 480, 640); OPT = mujoco.MjvOption(); OPT.sitegroup[:] = 0
CV = np.diag([1.0, -1.0, -1.0])
for fi in a.frames:
    q = pos[fi]
    for i, n in enumerate(names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0: continue
        v = q[i]
        if n == "gripper_r_joint1": v = np.clip(0.7858 * v - 0.7602, jlo, jhi)
        d.qpos[m.jnt_qposadr[jid]] = v
    mujoco.mj_forward(m, d); Rwc = d.cam_xmat[cam].reshape(3, 3) @ CV; pwc = d.cam_xpos[cam].copy()
    used = {1: 0, 2: 0}; d.mocap_pos[:] = [0, 0, -10]
    for j in np.where((P["frame"] == fi) & (P["miss"] == 0))[0]:
        o = int(P["obj"][j]); k = used[o]; used[o] += 1
        if k >= 4: continue
        mid = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"part{o}_{k}")]
        qt = np.zeros(4); mujoco.mju_mat2Quat(qt, (Rwc @ P["R_show"][j]).reshape(-1))
        d.mocap_pos[mid], d.mocap_quat[mid] = Rwc @ (P["t_show"][j] / 1000) + pwc, qt
        print(f"frame {fi} obj{o} track {P['track'][j]} world {np.round((Rwc @ (P['t_show'][j] / 1000) + pwc) * 1000, 1)} mm")
    mujoco.mj_forward(m, d); r.update_scene(d, camera=cam, scene_option=OPT)
    sim = cv2.warpAffine(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR), np.float32([[1, 0, K[0, 2] - 319.5], [0, 1, K[1, 2] - 239.5]]), (640, 480))
    real = cv2.imread(f"{B}/rgb/{fi:06d}.jpg")[:480]; blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
    e = cv2.dilate(cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY), (3, 3), 0), 30, 90), np.ones((2, 2), np.uint8)); edg = real.copy(); edg[e > 0] = (0, 0, 255)
    cv2.imwrite(f"{a.out}/sim_{fi:06d}.jpg", np.vstack([np.hstack([real, sim]), np.hstack([blend, edg])]))
print("->", a.out)

"""Walking-policy hybrid: Unitree's pretrained G1 leg policy (motion.pt) walks and turns from velocity commands taken from the video,
while the arms and waist follow the video through ordinary position servos (menagerie 29-DoF G1, free base, gravity, contacts).

The policy only sees base angular velocity, gravity, the command (vx, vy, yaw rate), its 12 leg joints and a gait clock, so the arms/waist reach it
only as disturbances.  Legs are NOT copied from the video: footfalls are the policy's generic gait.
"""
import os, sys
import numpy as np, mujoco, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_policy_body import PolicyG1  # noqa: E402

# TWIST 25-DoF index -> menagerie joint name (arms + waist; the legs belong to the policy)
JN = {12: "waist_yaw_joint", 13: "waist_roll_joint", 14: "waist_pitch_joint"}
for si, side in ((15, "left"), (20, "right")):
    for k, j in enumerate(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")): JN[si + k] = f"{side}_{j}_joint"


def run(dof, cmd50, lead, track, render=None, cam=None, seconds=None, kp=0.0, ki=0.0):
    """dof: (n50,25) reference (arm/waist columns used); cmd50: (n50,3) vx, vy, yaw rate (body frame).
    track: {'left'|'right': (n50,3) torso-frame wrist target}; render: None or (w,h); cam: fn(k,t,pelvis_xy)->(azimuth, distance).
    Returns dict(fell, tilt_deg, pel (n,4: x,y,yaw,z), vel (n,3 body-frame vx,vy,wz), rec [(t,img,gap)], gaps)."""
    g = PolicyG1(); m, d = g.m, g.d
    for gi in range(m.ngeom):   # the defence demo's mocap 'fist' sphere is not part of this scene
        if "fist" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or "") or "fist" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi]) or ""): m.geom_rgba[gi, 3] = 0; m.geom_contype[gi] = 0; m.geom_conaffinity[gi] = 0
    if m.nmocap: d.mocap_pos[:] = [0, 0, -5]
    act = {}
    for ti, name in JN.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        a_ = int(np.where(m.actuator_trnid[:, 0] == jid)[0][0]); act[ti] = (a_, int(m.jnt_qposadr[jid]))
    for ti, (a_, qa) in act.items(): d.qpos[qa] = dof[0, ti]; d.ctrl[a_] = dof[0, ti]
    mujoco.mj_forward(m, d)
    pel = m.body("pelvis").id; tor = m.body("torso_link").id
    ids = {s: tuple(m.body(f"{s}_{n}").id for n in ("shoulder_pitch_link", "elbow_link", "wrist_roll_link")) for s in ("left", "right")}
    n50 = len(dof) if seconds is None else int(seconds * 50); R = {}; rec = []; pel_log = []; vel_log = []; tilt_log = []; gaps = []; dirs = {'left': [], 'right': []}; fell = None; tmax = 0.0
    yaw_prev = None; vf = np.zeros(3); ie = np.zeros(3)
    if render:
        m.vis.global_.offwidth, m.vis.global_.offheight = render[0], render[1]; R["r"] = mujoco.Renderer(m, render[1], render[0]); R["c"] = mujoco.MjvCamera(); R["c"].elevation = -8
    for k in range(n50):
        t = k * 0.02
        for ti, (a_, qa) in act.items(): d.ctrl[a_] = dof[k, ti]
        c0 = cmd50[k] if k * 0.02 >= lead else np.zeros(3)
        err = c0 - vf; ie = np.clip(ie + err * 0.02, -0.4, 0.4) if k * 0.02 >= lead else ie * 0
        g.pol.cmd[:] = np.clip(c0 + kp * err + ki * ie, [-0.6, -0.4, -1.0], [0.8, 0.4, 1.0])   # outer velocity loop: the arms/waist push the policy around, this cancels the drift
        g.step_policy(10)
        qw = d.qpos[3:7]; Rb = d.xmat[pel].reshape(3, 3)
        yaw = np.arctan2(Rb[1, 0], Rb[0, 0]); vw = d.qvel[:3].copy(); vb = Rb.T @ vw
        pel_log.append((d.xpos[pel][0], d.xpos[pel][1], yaw, d.xpos[pel][2])); vel_log.append((vb[0], vb[1], d.qvel[5])); vf = vf + 0.1 * (np.array([vb[0], vb[1], d.qvel[5]]) - vf)
        Rt_ = d.xmat[tor].reshape(3, 3).T
        for s_, (sb, eb, wb) in ids.items():
            u_ = Rt_ @ (d.xpos[eb] - d.xpos[sb]); v_ = Rt_ @ (d.xpos[wb] - d.xpos[eb]); dirs[s_].append((u_ / np.linalg.norm(u_), v_ / np.linalg.norm(v_)))
        gx, gy = Rb[2, 0], Rb[2, 1]; tilt = float(np.arccos(np.clip(Rb[2, 2], -1, 1))); tmax = max(tmax, tilt); tilt_log.append(tilt)
        if fell is None and (d.xpos[pel][2] < 0.45 or tilt > 1.0): fell = round(t, 2)
        if fell is not None: break
        if k % 2 == 0 or k == 0:
            Rt = d.xmat[tor].reshape(3, 3).T; gap = {}
            for s, (sb, eb, wb) in ids.items():
                if t >= lead: gap[s] = float(np.linalg.norm(Rt @ (d.xpos[wb] - d.xpos[sb]) - track[s][k]))
            gaps += list(gap.values()); img = None
            if render:
                az, dist = cam(k, t, d.xpos[pel][:2]); R["c"].azimuth, R["c"].distance = az, dist; R["c"].lookat[:] = [d.xpos[pel][0], d.xpos[pel][1], 0.85]
                R["r"].update_scene(d, camera=R["c"]); img = cv2.cvtColor(R["r"].render(), cv2.COLOR_RGB2BGR).copy()
            rec.append((t, img, gap))
    return dict(dirs={k: np.array(v) for k, v in dirs.items()}, tilt=np.degrees(np.array(tilt_log)), fell=fell, tilt_deg=float(np.degrees(tmax)), pel=np.array(pel_log), vel=np.array(vel_log), rec=rec, gaps=np.array(gaps))

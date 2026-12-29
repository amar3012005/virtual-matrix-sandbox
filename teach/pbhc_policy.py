"""Run KungfuBot's own pretrained per-motion policy (horse_stance_pose/model_50000.onnx, CC BY-NC 4.0, research test) in plain MuJoCo on the menagerie G1.

Obs contract read from third_party/pbhc_examples/horse_stance_pose/config.yaml (actor_obs, 380 = 76 + 4 x 76 history):
  current 76 = base_ang_vel*0.25 (3, pelvis frame) | projected_gravity (3) | dof_pos - default (23) | dof_vel*0.05 (23) | last action (23) | motion phase t/T (1)
  history  = for each of those six keys, the previous 4 steps (key-major), most recent first (variants tried below)
Action: target = default + 0.25 * action (clip +-100), PD tau = kp (target - q) - kd dq with the config's gains, policy 50 Hz (fps 200, decimation 4).
23 DoF = legs 12, waist 3, left arm 4, right arm 4 (wrists locked: held at 0 here).
Run: .venv/bin/python -m teach.pbhc_policy [--hist recent|oldest] [--phase on|off] [--secs N]"""
import os, sys, argparse
import numpy as np, mujoco, onnxruntime as ort
from scipy.spatial.transform import Rotation as R
from teach.safe_pickle import load_joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "third_party", "pbhc_examples")
XML = os.path.join(ROOT, "third_party", "menagerie_extra", "unitree_g1", "scene.xml")
DEF23 = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0, 0.2, 0.2, 0, 0.9, 0.2, -0.2, 0, 0.9])
KP = np.array([100, 100, 100, 150, 40, 40] * 2 + [400, 400, 400] + [100, 100, 50, 50] * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5, 5, 5] + [2, 2, 2, 2] * 2, float)
IDX23 = list(range(0, 15)) + list(range(15, 19)) + list(range(22, 26))        # menagerie 29-DoF indices of the 23 policy joints
WRIST = [19, 20, 21, 26, 27, 28]
TAU = np.array([88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25] * 8, float)   # config dof_effort_limit_list (Nm)


def load_motion(name):
    d = load_joblib(os.path.join(EX, "motion", name + ".pkl")); return d[list(d.keys())[0]]


def main(argv=None, hook=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--motion", default="Horse-stance_pose"); ap.add_argument("--policy", default="horse_stance_pose")
    ap.add_argument("--hist", choices=["recent", "oldest"], default="recent"); ap.add_argument("--phase", choices=["on", "off"], default="on")
    ap.add_argument("--secs", type=float, default=0); ap.add_argument("--sim", choices=["config", "xml", "xmlfloor"], default="config", help="joint/contact parameters: config lists (IsaacGym values), or the MuJoCo XML the PBHC deploy actually uses (armature .01, damping .001, frictionloss .1; +stiff floor solref .005)"); ap.add_argument("--quiet", action="store_true"); a = ap.parse_args(argv)
    m = mujoco.MjModel.from_xml_path(XML); m.opt.timestep = 0.005; d = mujoco.MjData(m)
    m.jnt_stiffness[:] = 0; m.dof_damping[:] = 0; m.dof_frictionloss[:] = 0
    for i in range(m.nu): m.actuator_gainprm[i, :] = 0; m.actuator_biasprm[i, :] = 0; m.actuator_ctrllimited[i] = 0; m.actuator_forcelimited[i] = 0
    kp29 = np.zeros(29); kd29 = np.zeros(29); kp29[IDX23] = KP; kd29[IDX23] = KD; kp29[WRIST] = 20; kd29[WRIST] = 1.0
    for i in range(29): m.dof_armature[6 + i] = 0.03
    if a.sim != "config":
        m.dof_armature[6:] = 0.01; m.dof_damping[6:] = 0.001; m.dof_frictionloss[6:] = 0.1
    if a.sim == "xmlfloor":
        m.geom_solref[:] = [0.005, 1]; m.geom_solimp[:, :3] = [0.95, 0.95, 0.001]
    for j, i in enumerate(IDX23): m.actuator_forcerange[i] = [-TAU[j], TAU[j]]; m.actuator_forcelimited[i] = 1
    for i in WRIST: m.actuator_forcerange[i] = [-5, 5]; m.actuator_forcelimited[i] = 1
    for i in range(29): m.actuator_gainprm[i, 0] = kp29[i]; m.actuator_biasprm[i, 1] = -kp29[i]; m.actuator_biasprm[i, 2] = -kd29[i]
    sess = ort.InferenceSession(os.path.join(EX, a.policy, ("model_50000.onnx" if os.path.exists(os.path.join(EX, a.policy, "model_50000.onnx")) else "model_33000.onnx")), providers=["CPUExecutionProvider"])
    mo = load_motion(a.motion); fps = float(mo["fps"]); n_ref = len(mo["dof"]); T = n_ref / fps; steps = int((a.secs or T) * 50)
    t_ref = np.arange(n_ref) / fps; ref23 = lambda t: np.array([np.interp(t, t_ref, mo["dof"][:, j]) for j in range(23)])
    pel = m.body("pelvis").id; Lb, Rb = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
    # reset on the reference's first frame
    q0 = DEF23.copy(); d.qpos[:] = 0; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7 + np.array(IDX23)] = q0
    mujoco.mj_kinematics(m, d); low = min(d.geom_xpos[g, 2] - (m.geom_size[g, 0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else 0) for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] > 0)
    d.qpos[2] = -low + 0.005; mujoco.mj_forward(m, d)
    KEYS = ["actions", "base_ang_vel", "dof_pos", "dof_vel", "projected_gravity", "ref_motion_phase"]   # sorted, as URCIRobot does
    DIM = dict(actions=23, base_ang_vel=3, dof_pos=23, dof_vel=23, projected_gravity=3, ref_motion_phase=1)
    hist = {k: np.zeros((4, DIM[k])) for k in KEYS}; act = np.zeros(23); log = dict(q=[], pel=[], tilt=[], t=[], lf=[], rf=[], ref=[])
    def cur_obs(k):
        Rm = d.xmat[pel].reshape(3, 3); q = d.qpos[7:][IDX23]; qd = d.qvel[6:][IDX23]
        ph = (k / 50.0) / T if a.phase == "on" else 0.0
        return dict(actions=act.copy(), base_ang_vel=d.qvel[3:6] * 0.25, dof_pos=q - DEF23, dof_vel=qd * 0.05, projected_gravity=Rm.T @ np.array([0, 0, -1.0]), ref_motion_phase=np.array([ph]))
    fell = None
    for k in range(steps):
        c = cur_obs(k)
        h = np.concatenate([(hist[x] if a.hist == "recent" else hist[x][::-1]).reshape(-1) for x in KEYS])
        obs = np.concatenate([c["actions"], c["base_ang_vel"], c["dof_pos"], c["dof_vel"], h, c["projected_gravity"], c["ref_motion_phase"]]).astype(np.float32)[None]
        assert obs.shape[1] == 380
        act = np.clip(sess.run(None, {"actor_obs": obs})[0][0], -100, 100)
        for x in KEYS: hist[x] = np.vstack([c[x][None], hist[x][:-1]])
        tgt = np.zeros(29); tgt[IDX23] = DEF23 + 0.25 * act; d.ctrl[:] = tgt
        for _ in range(4): mujoco.mj_step(m, d)
        Rm = d.xmat[pel].reshape(3, 3); tilt = float(np.degrees(np.arccos(np.clip(Rm[2, 2], -1, 1))))
        log["q"].append(d.qpos[7:][IDX23].copy()); log["pel"].append(d.xpos[pel].copy()); log["tilt"].append(tilt); log["ref"].append(ref23((k + 1) / 50.0))
        log["lf"].append(d.xpos[Lb][2]); log["rf"].append(d.xpos[Rb][2])
        if hook: hook(k, m, d)
        if fell is None and (d.xpos[pel][2] < 0.35 or tilt > 60): fell = round(k * 0.02, 2); break
    Q, RF = np.array(log["q"]), np.array(log["ref"]); n = len(Q); err = np.degrees(np.abs(Q - RF)); legs, arms = list(range(12)), list(range(15, 23))
    kn = np.degrees(np.abs(Q[:, [3, 9]] - RF[:, [3, 9]])).mean()
    refz = np.array(mo["root_trans_offset"])[:, 2]; pz = np.array(log["pel"])[:, 2]
    print("%s hist=%s phase=%s | %.1fs fell=%s | tilt max %.0f deg | joint err legs %.1f arms %.1f waist %.1f deg | knee flex err %.1f deg | pelvis z actual %.3f (ref %.3f, min/max ref %.2f..%.2f) | pelvis drift %.2f m" % (
        a.motion, a.hist, a.phase, n * 0.02, fell, max(log["tilt"]), err[:, legs].mean(), err[:, arms].mean(), err[:, 12:15].mean(), kn, pz.mean(), refz.mean(), refz.min(), refz.max(), np.linalg.norm(np.array(log["pel"])[-1, :2] - np.array(log["pel"])[0, :2])))
    return dict(fell=fell, err=err, Q=Q, RF=RF)


if __name__ == "__main__": main()

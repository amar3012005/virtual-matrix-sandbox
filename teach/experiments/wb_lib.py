"""Experiment harness around teach/whole_body.py (imports it, edits nothing). Extended rollout logs waist, pelvis rpy, torso-frame wrist."""
import json, os, sys
from collections import deque
import numpy as np, mujoco, torch
from scipy.spatial.transform import Rotation as R

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from teach import whole_body as W  # noqa: E402
T = W.T
WAIST = [12, 13, 14]
SKILL = json.load(open(os.path.join(ROOT, "teach/skills_db/robots/g1/punch_v1.json")))
SIDE = SKILL["side"]; ARM = W.ARM_IDX[SIDE]
M0 = mujoco.MjModel.from_xml_path(W.XML)
ARM_LEN = None


def arm_len():
    global ARM_LEN
    if ARM_LEN is None:
        from teach.sandbox import load_robot
        ARM_LEN = float(load_robot("g1").arms[SIDE].arm_len_m)
    return ARM_LEN


def fk(q25s, frame="pelvis"):
    """wrist position in pelvis/torso frame for rows of 25-dof joint vectors (legs from whatever is given)."""
    d = mujoco.MjData(M0); b = M0.body(W.wrist_name(SIDE)).id; fr = M0.body("pelvis" if frame == "pelvis" else "torso_link").id
    out = np.zeros((len(q25s), 3))
    for k, q in enumerate(q25s):
        d.qpos[:] = T.MJ_DEFAULT_QPOS; d.qpos[7:] = q; mujoco.mj_kinematics(M0, d)
        out[k] = d.xmat[fr].reshape(3, 3).T @ (d.xpos[b] - d.xpos[fr])
    return out


def base_reference():
    mot, win, dur = W.build_reference(SKILL)
    return mot, win, dur


def ref_arrays(mot, win, dur):
    ts = (np.arange(int(dur / 0.02)) + 1) * 0.02; Mo = T.Motion(mot)
    dof = np.array([Mo.frame(t)[4] for t in ts])           # (n,25) original reference
    ref_p = W.fk_ref(M0, SIDE, dof[:, ARM]); ref_t = fk(dof, "torso")
    w = (ts >= win[0]) & (ts <= win[1]); reach = float(np.max(ref_p[w][:, 0] - ref_p[0, 0]))
    return dict(ts=ts, dof=dof, ref_p=ref_p, ref_t=ref_t, w=w, reach=reach)


def rollout(mot, dur, win, push_n=0.0, push_t=None, payload=0.0, fric=1.0, delay=0, seed=0, jitter=0.0, gravcomp=True,
            arm_kp=1.0, arm_kd=1.0, waist_ff=False, tau_scale=1.0):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(W.XML); m.opt.timestep = T.SIM_DT
    pel = m.body("pelvis").id; wb = m.body(W.wrist_name(SIDE)).id; torso = m.body("torso_link").id
    m.geom_friction[:, 0] *= fric; m.body_mass[torso] += payload
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[:] = T.MJ_DEFAULT_QPOS
    if jitter:
        d.qpos[7:] += rng.normal(0, jitter, 25); d.qpos[0:2] += rng.normal(0, 0.03, 2)
    mujoco.mj_forward(m, d)
    KP = T.KP.copy(); KD = T.KD.copy(); ai = W.ARM_IDX["left"] + W.ARM_IDX["right"]
    KP[ai] *= arm_kp; KD[ai] *= arm_kd
    TL = T.TLIM.copy()
    M = T.Motion(mot)
    last = np.zeros(T.NUM_ACTIONS, np.float32); hist = deque([np.zeros(T.N_PROPRIO) for _ in range(T.HIST)], maxlen=T.HIST)
    pending = deque([np.zeros(25)] * max(delay, 0), maxlen=max(delay, 0) or None)
    push_dir = rng.normal(size=2); push_dir /= np.linalg.norm(push_dir)
    n_ctrl = int(dur / (T.SIM_DT * T.DECIM)); log = {k: [] for k in ("ts", "wp", "wt", "q", "rpy", "pz")}
    tmax, fell, zmin = 0.0, None, 9
    for k in range(n_ctrl):
        t = k * T.SIM_DT * T.DECIM
        q25, dq25 = d.qpos[7:].copy(), d.qvel[6:].copy()
        quat = d.sensor("orientation").data.copy(); gyro = d.sensor("angular-velocity").data.copy(); rpy = T.quat_to_rpy(quat)
        dq_obs = dq25[T.BODY].copy(); dq_obs[T.ANKLE_IDX] = 0.0
        proprio = np.concatenate([gyro * 0.25, rpy[:2], q25[T.BODY] - T.DEFAULT_DOF, dq_obs * 0.05, last])
        mimic, wrist_tgt, _ = M.mimic_obs((k + 1) * T.SIM_DT * T.DECIM)
        obs_full = np.concatenate([mimic, proprio]); obs = np.concatenate([obs_full, np.array(hist).flatten()]); hist.append(obs_full)
        with torch.no_grad():
            act = W.POLICY(torch.from_numpy(obs).float().unsqueeze(0)).numpy().squeeze()
        last = act
        tgt = np.zeros(25); tgt[T.BODY] = np.clip(act, -10, 10) * T.ACTION_SCALE + T.DEFAULT_DOF; tgt[T.WRIST] = wrist_tgt
        if gravcomp:
            tgt[ai] += np.clip(d.qfrc_bias[6:][ai] / KP[ai], -0.5, 0.5)
        if waist_ff:
            tgt[WAIST] += np.clip(d.qfrc_bias[6:][WAIST] / KP[WAIST], -0.3, 0.3)
        if delay: pending.append(tgt); tgt = pending[0]
        for _ in range(T.DECIM):
            d.xfrc_applied[pel, :] = 0
            if push_n and push_t is not None and push_t <= t < push_t + 0.1: d.xfrc_applied[pel, :2] = push_n * push_dir
            tau = (tgt - d.qpos[7:]) * KP - d.qvel[6:] * KD
            d.ctrl[:] = np.clip(tau, -TL, TL); mujoco.mj_step(m, d)
        Rp = d.xmat[pel].reshape(3, 3); Rt = d.xmat[torso].reshape(3, 3)
        log["ts"].append(t + 0.02); log["wp"].append(Rp.T @ (d.xpos[wb] - d.xpos[pel])); log["wt"].append(Rt.T @ (d.xpos[wb] - d.xpos[torso]))
        log["q"].append(d.qpos[7:].copy()); log["rpy"].append(T.quat_to_rpy(d.sensor("orientation").data)); log["pz"].append(d.xpos[pel][2])
        z = d.xpos[pel][2]; zmin = min(zmin, z)
        r_, p_ = log["rpy"][-1][:2]; tmax = max(tmax, abs(r_), abs(p_))
        if fell is None and (z < 0.45 or tmax > 1.0): fell = round(t + 0.02, 2)
    out = {k: np.array(v) for k, v in log.items()}; out.update(fell=fell, tilt=float(np.degrees(tmax)))
    return out


def metrics(r, ra):
    w = ra["w"]; n = min(len(r["ts"]), len(ra["ts"]))
    e_p = np.linalg.norm(r["wp"][:n] - ra["ref_p"][:n], axis=1)[w[:n]]
    e_t = np.linalg.norm(r["wt"][:n] - ra["ref_t"][:n], axis=1)[w[:n]]
    fwd = float(np.max(r["wp"][:n][w[:n]][:, 0] - r["wp"][0, 0]))
    return dict(fell=r["fell"], p95=float(np.percentile(e_p, 95)), p95_torso=float(np.percentile(e_t, 95)), tilt=r["tilt"], reach=fwd / ra["reach"])


def decompose(r, ra):
    """Counterfactual FK (pelvis frame): replace one chain part by the reference. Returns p95 of each isolated contribution."""
    n = min(len(r["ts"]), len(ra["ts"])); w = ra["w"][:n]; qa = r["q"][:n]; qr = ra["dof"][:n]
    base = ra["ref_p"][:n]
    def p95(q): return float(np.percentile(np.linalg.norm(fk(q) - base, axis=1)[w], 95))
    q_w = qr.copy(); q_w[:, WAIST] = qa[:, WAIST]               # actual waist, reference arm
    q_a = qr.copy(); q_a[:, ARM] = qa[:, ARM]                   # actual arm, reference waist
    q_all = qr.copy(); q_all[:, WAIST] = qa[:, WAIST]; q_all[:, ARM] = qa[:, ARM]
    q_wi = [qr.copy() for _ in range(3)]
    for i, j in enumerate(WAIST): q_wi[i][:, j] = qa[:, j]
    return dict(waist_only=p95(q_w), arm_only=p95(q_a), both=p95(q_all), yaw=p95(q_wi[0]), roll=p95(q_wi[1]), pitch=p95(q_wi[2]),
                waist_dev_deg=[float(np.degrees(np.abs(qa[w][:, j] - qr[w][:, j]).max())) for j in WAIST],
                arm_dev_deg=float(np.degrees(np.abs(qa[w][:, ARM] - qr[w][:, ARM]).mean())),
                pelvis_rpy_dev_deg=[float(np.degrees(np.abs(r["rpy"][:n][w][:, i]).max())) for i in range(2)])

"""Experiment library: whole-body boxing reference vs arm-only, impact targets, stance variants for the TWIST tracker.
New file only; reuses third_party/twist_work/run_tracker_headless (T) unchanged. Thresholds of teach/whole_body.py are NOT touched:
survive = pelvis z >= 0.45 m and tilt <= 1.0 rad (same fall test)."""
import os, sys, pickle
from collections import deque
import numpy as np, mujoco, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "third_party", "twist_work"))
import run_tracker_headless as T  # noqa: E402

XML = os.path.join(T.REPO, "assets/g1/g1_sim2sim_with_wrist_roll.xml")
CLIP = os.path.join(ROOT, "third_party", "twist_work", "g1_boxing_twist.pkl")
torch.set_num_threads(1)
POLICY = torch.jit.load(os.path.join(T.REPO, "assets/twist_general_motion_tracker.pt"), map_location="cpu").eval()
ARM = {"left": [15, 16, 17, 18, 19], "right": [20, 21, 22, 23, 24]}
LEG_L, LEG_R, WAIST = list(range(0, 6)), list(range(6, 12)), [12, 13, 14]


def load_clip():
    return pickle.load(open(CLIP, "rb"))   # our own GMR output (trusted local file)


def to25(dof):
    dof = np.asarray(dof, float)
    return dof[:, list(range(20)) + list(range(22, 27))] if dof.shape[1] == 29 else dof


STAND25 = np.zeros(25); STAND25[T.BODY] = T.DEFAULT_DOF


def mot_from(md, dof25, root_z=None, root_rot=None):
    n = len(dof25); rp = np.asarray(md["root_pos"], float).copy(); rr = np.asarray(md["root_rot"], float).copy()
    return dict(fps=md["fps"], root_pos=rp if root_z is None else root_z, root_rot=rr if root_rot is None else root_rot,
                dof_pos=dof25, local_body_pos=np.zeros((n, 1, 3)), link_body_list=["pelvis"])


def variant(md, kind):
    """kind: full | arms_waist | arms_only. arms_only = clip arms, everything else = standing default, root pinned upright at 0.793."""
    dof = to25(md["dof_pos"]).copy(); n = len(dof)
    if kind == "full":
        return mot_from(md, dof)
    out = np.tile(STAND25, (n, 1)); arms = ARM["left"] + ARM["right"]; out[:, arms] = dof[:, arms]
    if kind == "arms_waist": out[:, WAIST] = dof[:, WAIST]
    return mot_from(md, out, root_z=np.tile([0, 0, 0.793], (n, 1)), root_rot=np.tile([0, 0, 0, 1.0], (n, 1)))


def fk_pelvis(m, dof25_rows, bodies):
    """positions of bodies in the pelvis frame for rows of 25-dof reference (root identity)."""
    d = mujoco.MjData(m); pel = m.body("pelvis").id; ids = [m.body(b).id for b in bodies]; out = np.zeros((len(dof25_rows), len(ids), 3))
    for k, q in enumerate(dof25_rows):
        d.qpos[:] = T.MJ_DEFAULT_QPOS; d.qpos[7:] = q; mujoco.mj_kinematics(m, d); R = d.xmat[pel].reshape(3, 3)
        for j, b in enumerate(ids): out[k, j] = R.T @ (d.xpos[b] - d.xpos[pel])
    return out


def ref_wrist(m, mot, side, ts):
    M = T.Motion(mot); dof = np.array([M.frame(t)[4] for t in ts]); return fk_pelvis(m, dof, [f"{side}_wrist_roll_link"])[:, 0]


# ---------------- stance variants (applied on top of the full clip) ----------------
def _stance_pose(k, roll):
    q = STAND25.copy(); q[0] += -k / 2; q[3] += k; q[4] += -k / 2; q[6] += -k / 2; q[9] += k; q[10] += -k / 2
    q[1] += roll; q[5] += -roll; q[7] += -roll; q[11] += roll   # left leg abducts with +roll (checked by FK in solve_stance), mirrored right
    return q


def solve_stance(drop=0.0, widen=0.0):
    """Return (delta25 for legs, pelvis_z_drop, foot_sep_gain) so feet stay flat on the floor; drop/widen in metres (widen = extra foot separation)."""
    m = mujoco.MjModel.from_xml_path(XML)
    def meas(q):
        r = fk_pelvis(m, [q], ["left_ankle_roll_link", "right_ankle_roll_link"])[0]
        return r[0, 2], r[0, 1] - r[1, 1]
    z0, sep0 = meas(STAND25)
    roll = 0.0
    if widen:
        for roll in np.linspace(0, 0.5, 501):
            if meas(_stance_pose(0, roll))[1] - sep0 >= widen: break
        if meas(_stance_pose(0, roll))[1] - sep0 < 0:   # sign convention check
            raise RuntimeError("hip roll sign wrong")
    k = 0.0
    if drop:
        for k in np.linspace(0, 1.5, 1501):
            if meas(_stance_pose(k, roll))[0] >= z0 + drop: break
    q = _stance_pose(k, roll); z1, sep1 = meas(q)
    return q - STAND25, float(z1 - z0), float(sep1 - sep0), dict(knee_extra_rad=float(k), hip_roll_rad=float(roll))


def punch_extension(ref_w):
    """normalised 0..1 forward extension of the punch wrist (pelvis-frame x), smoothed."""
    x = ref_w[:, 0]; s = (x - x.min()) / max(np.ptp(x), 1e-6); k = np.ones(7) / 7
    return np.convolve(np.pad(s, (3, 3), mode="edge"), k, mode="valid")


def stance_variant(md, side, widen=0.0, drop=0.0, yaw_deg=0.0, yaw_sign=-1.0):
    base = variant(md, "full"); dof = base["dof_pos"].copy(); rp = base["root_pos"].copy()
    info = {}
    if widen or drop:
        dlt, dz, dsep, info = solve_stance(drop, widen); dof[:, :12] += dlt[:12]; rp[:, 2] -= dz; info.update(pelvis_drop_m=dz, foot_sep_gain_m=dsep)
    if yaw_deg:
        m = mujoco.MjModel.from_xml_path(XML); ts = np.arange(len(dof)) / md["fps"]
        w = ref_wrist(m, base, side, ts); dof[:, 12] += yaw_sign * np.radians(yaw_deg) * punch_extension(w)
    base = dict(base, dof_pos=dof, root_pos=rp); return base, info


# ---------------- targets ----------------
def build_model(target=None):
    """target: None or dict(kind=static|free_box|weld_bag, centre=(x,y,z), half=0.12, mass=5.0)."""
    spec = mujoco.MjSpec.from_file(XML)
    if target:
        c = np.array(target["centre"]); h = target.get("half", 0.12); wb = spec.worldbody; kind = target["kind"]
        if kind == "static":
            b = wb.add_body(name="tgt", pos=c); b.add_geom(name="tgt_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], rgba=[1, 0, 0, 1])
        elif kind == "free_box":     # 5 kg box on a thin pedestal; free joint, can be knocked off
            ped = wb.add_body(name="ped", pos=[c[0], c[1], (c[2] - h) / 2]); ped.add_geom(name="ped_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, (c[2] - h) / 2], rgba=[.5, .5, .5, 1])
            b = wb.add_body(name="tgt", pos=c); b.add_freejoint(); g = b.add_geom(name="tgt_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=target["mass"], rgba=[1, 0, 0, 1]); g.friction = [0.5, 0.005, 0.0001]
        elif kind == "weld_bag":     # 5 kg box on a free joint held at the punch point by a soft weld to a mocap body (heavy-bag like)
            mc = wb.add_body(name="mc", pos=c, mocap=True); mc.add_geom(name="mc_g", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], contype=0, conaffinity=0, rgba=[0, 1, 0, .4])
            b = wb.add_body(name="tgt", pos=c); b.add_freejoint(); b.add_geom(name="tgt_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=target["mass"], rgba=[1, 0, 0, 1])
            eq = spec.add_equality(); eq.type = mujoco.mjtEq.mjEQ_WELD; eq.name1 = "mc"; eq.name2 = "tgt"; eq.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq.data[:] = 0; eq.data[6] = 1.0; eq.solref = [target.get("weld_tc", 0.08), 1.0]
        else: raise ValueError(kind)
    m = spec.compile(); m.opt.timestep = T.SIM_DT; return m


# ---------------- rollout ----------------
def rollout(mot, side, seconds, target=None, push_n=0.0, push_t=None, payload=0.0, fric=1.0, delay=0, seed=0, jitter=0.0):
    rng = np.random.default_rng(seed)
    m = build_model(target); pel = m.body("pelvis").id; wb = m.body(f"{side}_wrist_roll_link").id; torso = m.body("torso_link").id
    robot_geoms = set(g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and (not target or m.geom_bodyid[g] not in
                      [m.body(n).id for n in ("tgt", "ped", "mc") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0]))
    tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tgt_g"); tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tgt")
    wrist_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == wb}
    for g in range(m.ngeom):  # floor excluded from geom_friction scaling of the target? scale everything like the baseline protocol
        pass
    m.geom_friction[:, 0] *= fric; m.body_mass[torso] += payload
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    d.qpos[:7] = T.MJ_DEFAULT_QPOS[:7]; d.qpos[7:32] = T.MJ_DEFAULT_QPOS[7:]
    if jitter: d.qpos[7:32] += rng.normal(0, jitter, 25); d.qpos[0:2] += rng.normal(0, 0.03, 2)
    mujoco.mj_forward(m, d); p0 = d.xpos[pel][:2].copy(); tpos0 = d.xpos[tb].copy() if tb >= 0 else None
    M = T.Motion(mot)
    last = np.zeros(T.NUM_ACTIONS, np.float32); hist = deque([np.zeros(T.N_PROPRIO) for _ in range(T.HIST)], maxlen=T.HIST)
    pending = deque([np.zeros(25)] * max(delay, 0), maxlen=max(delay, 0) or None)
    pdir = rng.normal(size=2); pdir /= np.linalg.norm(pdir)
    n_ctrl = int(seconds / (T.SIM_DT * T.DECIM)); wr, ww, ts, fz, pelp = [], [], [], [], []
    tmax, zmin, fell, hit_f, hit_steps, tdisp = 0.0, 9, None, 0.0, 0, 0.0
    for k in range(n_ctrl):
        t = k * T.SIM_DT * T.DECIM
        q25, dq25 = d.qpos[7:32].copy(), d.qvel[6:31].copy()
        quat = d.sensor("orientation").data.copy(); gyro = d.sensor("angular-velocity").data.copy(); rpy = T.quat_to_rpy(quat)
        dq_obs = dq25[T.BODY].copy(); dq_obs[T.ANKLE_IDX] = 0.0
        proprio = np.concatenate([gyro * 0.25, rpy[:2], q25[T.BODY] - T.DEFAULT_DOF, dq_obs * 0.05, last])
        mimic, wrist_tgt, _ = M.mimic_obs((k + 1) * T.SIM_DT * T.DECIM)
        obs_full = np.concatenate([mimic, proprio]); obs = np.concatenate([obs_full, np.array(hist).flatten()]); hist.append(obs_full)
        with torch.no_grad(): act = POLICY(torch.from_numpy(obs).float().unsqueeze(0)).numpy().squeeze()
        last = act
        tgt = np.zeros(25); tgt[T.BODY] = np.clip(act, -10, 10) * T.ACTION_SCALE + T.DEFAULT_DOF; tgt[T.WRIST] = wrist_tgt
        if delay: pending.append(tgt); tgt = pending[0]
        for _ in range(T.DECIM):
            d.xfrc_applied[pel, :] = 0
            if push_n and push_t is not None and push_t <= t < push_t + 0.1: d.xfrc_applied[pel, :2] = push_n * pdir
            tau = (tgt - d.qpos[7:32]) * T.KP - d.qvel[6:31] * T.KD
            d.ctrl[:] = np.clip(tau, -T.TLIM, T.TLIM); mujoco.mj_step(m, d)
            if tg >= 0:
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if (c.geom1 == tg and c.geom2 in wrist_geoms) or (c.geom2 == tg and c.geom1 in wrist_geoms):
                        f = np.zeros(6); mujoco.mj_contactForce(m, d, ci, f); hit_f = max(hit_f, abs(f[0])); hit_steps += 1
        R = d.xmat[pel].reshape(3, 3)
        wr.append(R.T @ (d.xpos[wb] - d.xpos[pel])); ww.append(d.xpos[wb].copy()); ts.append(t + 0.02); pelp.append(d.xpos[pel].copy())
        z = d.xpos[pel][2]; zmin = min(zmin, z); r_, p_ = T.quat_to_rpy(d.sensor("orientation").data)[:2]; tmax = max(tmax, abs(r_), abs(p_))
        if tb >= 0 and tpos0 is not None: tdisp = max(tdisp, float(np.linalg.norm(d.xpos[tb] - tpos0)))
        if fell is None and (z < 0.45 or tmax > 1.0): fell = round(t + 0.02, 2)
    pelp = np.array(pelp)
    return dict(fell=fell, tilt_deg=float(np.degrees(tmax)), zmin=float(zmin), wrist=np.array(wr), wrist_w=np.array(ww), ts=np.array(ts),
                drift_end_m=float(np.linalg.norm(pelp[-1, :2] - p0)), drift_max_m=float(np.max(np.linalg.norm(pelp[:, :2] - p0, axis=1))),
                hit_force_peak_n=hit_f, hit_substeps=hit_steps, target_disp_m=tdisp)


def punch_window(ref_w, ts, frac=0.5):
    x = ref_w[:, 0]; thr = x.min() + frac * np.ptp(x); return x >= thr


def metrics(r, ref_w):
    """ref_w sampled at r['ts'] (pelvis frame). Errors over the punch window = where the reference wrist is in the forward half of its range."""
    w = punch_window(ref_w, r["ts"]); e = np.linalg.norm(r["wrist"][w] - ref_w[w], axis=1)
    sp = np.linalg.norm(np.diff(r["wrist_w"], axis=0), axis=1) / 0.02
    return dict(fell=r["fell"], err_mean=float(e.mean()), err_p95=float(np.percentile(e, 95)), fwd_peak=float(r["wrist"][:, 0].max()),
                ref_fwd_peak=float(ref_w[:, 0].max()), tilt_deg=r["tilt_deg"], drift_end=r["drift_end_m"], drift_max=r["drift_max_m"],
                peak_speed=float(sp.max()), hit_force=r["hit_force_peak_n"], hit_steps=r["hit_substeps"], tgt_disp=r["target_disp_m"])


def trial_kwargs(i, dur):
    r = np.random.default_rng(100 + i)
    return dict(push_n=60.0 * r.uniform(0.3, 1.0), push_t=r.uniform(0.5, dur - 1.0), payload=3.0 * r.uniform(0, 1), fric=r.uniform(0.6, 1.2),
                delay=int(r.integers(0, 2)), seed=100 + i, jitter=0.02)

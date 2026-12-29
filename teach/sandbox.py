#!/usr/bin/env python3
"""Physics rehearsal sandbox: pinned-base humanoids, gravity ON, arms driven under real dynamics (MuJoCo).

Public API (see teach/CONTRACT.md, File 4):
  ROBOTS, load_robot(name) -> Robot, rehearse(robot, retargeted, trials=20, seed=0, rule=RULE) -> dict,
  robot_report(name) -> dict, synthetic_jab(robot, side) -> retargeted-style dict (for tests).

Keys consumed from `retargeted` (produced by teach/retarget.py): joint_names (list[str], model joint names),
q (T, nj) joint targets at 50 Hz, side ("left"|"right"); optional wrist_path_m (T,3) (only compared for information).
The reference wrist path used for scoring is recomputed here by FK of the reference joints on this very model.

Pinning: the free joint of the base body is removed (the base is then a rigid weld to the world) and the base is
placed at the pose of the model's own stand keyframe. Gravity is on (-9.81). Scene floor (from each scene.xml) kept.

Drive (decided per actuator from the model, never invented limits):
  * position servos (gainprm[0] == -biasprm[1] > 0: g1, apollo, t1): ctrl = target joint angle; the model's own
    kp/kd and forcerange act. Force limits = actuator_forcerange.
  * torque motors (h1: <motor>, gain 1, no bias): explicit PD torque  tau = kp (q* - q) - kd qd  every physics
    substep, clipped to the model's actuator ctrlrange (h1 ctrlrange is the torque limit: +-40 Nm shoulder pitch/roll,
    +-18 Nm shoulder yaw/elbow). Gains KP/KD below are MY choice (the model has none); limits are the model's.
"""
import os
import re
from dataclasses import dataclass, field

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXTRA = os.path.join(ROOT, "third_party", "menagerie_extra")

ROBOTS = {"g1", "h1", "apollo", "t1"}

_SPEC = {  # dir, arm joint regexes per side (shoulder.. up to wrist/elbow), elbow regex
    "g1": ("unitree_g1", {"left": r"^left_(shoulder|elbow|wrist)", "right": r"^right_(shoulder|elbow|wrist)"}, r"elbow"),
    "h1": ("unitree_h1", {"left": r"^left_(shoulder|elbow)", "right": r"^right_(shoulder|elbow)"}, r"elbow"),
    "apollo": ("apptronik_apollo", {"left": r"^l_(shoulder|elbow|wrist)", "right": r"^r_(shoulder|elbow|wrist)"}, r"elbow"),
    "t1": ("booster_t1", {"left": r"^Left_(Shoulder|Elbow)", "right": r"^Right_(Shoulder|Elbow)"}, r"Elbow_Pitch"),
}

# PD gains used ONLY for torque-motor robots (h1). Chosen by me; torque limits come from the model.
KP_TORQUE = 300.0
KD_TORQUE = 8.0

# ---------------------------------------------------------------------------------------------------------------
# PASS RULE -- fixed here, before any rehearsal was run. Never tuned afterwards (see test/report).
RULE = {
    "wrist_err_p95_frac_of_arm_len": 0.15,   # p95 |wrist_sim - wrist_FK(reference)| <= 0.15 * arm length
    "track_rms_rad_max": 0.15,               # rms joint tracking error over the strike
    "sim_limit_margin_rad_min": -0.02,       # simulated joints may not exceed joint range by more than 0.02 rad
    "ref_limit_margin_rad_min": -1e-6,       # the reference itself must lie inside the joint range
    "self_contact_frac_max": 0.02,           # fraction of physics substeps with arm-vs-rest-of-robot penetration
    "torque_sat_frac_max": 0.25,             # fraction of arm actuator-substeps at >= 98% of the force limit
    "trial_survive_frac_min": 0.90,          # overall pass: >= 90% of randomised trials survive
    "payload_kg": (0.0, 1.0), "delay_steps": (0, 1), "start_jitter_rad_sigma": 0.02,
}


@dataclass
class Arm:
    side: str
    joint_names: list
    joint_ids: np.ndarray
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    act_ids: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    shoulder_body: int
    elbow_body: int
    tip_body: int            # wrist/tip body
    tip_offset: np.ndarray   # point in tip-body frame used as the wrist point
    body_ids: set            # all bodies of this arm (shoulder body .. tip, plus descendants)
    arm_len_m: float = 0.0


@dataclass
class Robot:
    model: mujoco.MjModel
    name: str
    base_body: str
    arms: dict
    pinned: bool
    home_qpos: np.ndarray
    notes: str
    act_mode: list = field(default_factory=list)   # per actuator: "servo" | "torque"
    act_q: np.ndarray = None                        # qpos address per actuator
    act_v: np.ndarray = None                        # dof address per actuator
    act_limit: np.ndarray = None                    # (nu,2) force/torque limits from the model (nan if none)
    xml_path: str = ""

    def make_data(self):
        d = mujoco.MjData(self.model)
        d.qpos[:] = self.home_qpos
        mujoco.mj_forward(self.model, d)
        return d


# ---------------------------------------------------------------------------------------------------------------
def _name(m, typ, i):
    return mujoco.mj_id2name(m, typ, i)


def load_robot(name):
    name = name.lower()
    if name not in ROBOTS:
        raise ValueError("unknown robot %r; choose from %s" % (name, sorted(ROBOTS)))
    sub, arm_re, _ = _SPEC[name]
    path = os.path.join(EXTRA, sub, "scene.xml")   # scene.xml = robot + floor (+ for apollo the contact pairs)
    raw = mujoco.MjModel.from_xml_path(path)
    key = raw.key_qpos[0].copy()
    base_id = 1
    base_name = _name(raw, mujoco.mjtObj.mjOBJ_BODY, base_id)
    free = [j for j in range(raw.njnt) if raw.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1 and raw.jnt_bodyid[free[0]] == base_id, "expected a single free base joint"

    spec = mujoco.MjSpec.from_file(path)
    base = spec.body(base_name)
    for j in list(base.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
    base.pos = key[:3]          # stand pose from the model's own keyframe
    base.quat = key[3:7]
    for k in list(spec.keys):
        spec.delete(k)
    m = spec.compile()
    m.opt.gravity[:] = (0, 0, -9.81)
    home = key[7:].copy()
    assert m.nq == home.size

    robot = Robot(model=m, name=name, base_body=base_name, arms={}, pinned=True, home_qpos=home, notes="",
                  xml_path=path)
    # actuators
    nu = m.nu
    robot.act_q = m.jnt_qposadr[m.actuator_trnid[:, 0]].astype(int)
    robot.act_v = m.jnt_dofadr[m.actuator_trnid[:, 0]].astype(int)
    lim = np.full((nu, 2), np.nan)
    modes = []
    for a in range(nu):
        gain, bias = m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1]
        if gain > 0 and abs(gain + bias) < 1e-9:
            modes.append("servo")
            if m.actuator_forcelimited[a]:
                lim[a] = m.actuator_forcerange[a]
        else:
            modes.append("torque")
            if m.actuator_ctrllimited[a]:
                lim[a] = m.actuator_ctrlrange[a]
    robot.act_mode, robot.act_limit = modes, lim

    # arms
    jname = [_name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    d = robot.make_data()
    for side, rx in _SPEC[name][1].items():
        jids = [j for j in range(m.njnt) if re.match(rx, jname[j])]
        assert jids, (name, side)
        names = [jname[j] for j in jids]
        shoulder_body = int(m.jnt_bodyid[jids[0]])
        ebody = [int(m.jnt_bodyid[j]) for j in jids if re.search(_SPEC[name][2], jname[j])][0]
        # tip: follow the chain of the last arm joint's body down the first-child path
        tip = int(m.jnt_bodyid[jids[-1]])
        while True:
            kids = [b for b in range(m.nbody) if m.body_parentid[b] == tip and b != tip]
            kids = [b for b in kids if m.body_dofnum[b] == 0]   # only rigidly attached links (hand/wrist plate)
            if not kids:
                break
            tip = kids[0]
        # all bodies of this arm: descendants of shoulder_body
        desc = {shoulder_body}
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p == shoulder_body:
                    desc.add(b)
                    break
                p = m.body_parentid[p]
        act_ids = np.array([int(np.where(m.actuator_trnid[:, 0] == j)[0][0]) for j in jids])
        off = np.zeros(3)
        if tip == ebody:   # no separate wrist link (h1): use the farthest point of the link's geoms as the wrist
            best, bo = -1.0, np.zeros(3)
            for g in np.where(m.geom_bodyid == tip)[0]:
                c = m.geom_pos[g]
                for s in np.ndindex(2, 2, 2):
                    p = c + np.sign(np.array(s) - 0.5) * m.geom_aabb[g, 3:]  # aabb centre assumed ~ geom frame
                    if np.linalg.norm(p) > best:
                        best, bo = np.linalg.norm(p), p
            off = bo
        arm = Arm(side=side, joint_names=names, joint_ids=np.array(jids), qpos_adr=m.jnt_qposadr[jids].astype(int),
                  dof_adr=m.jnt_dofadr[jids].astype(int), act_ids=act_ids, lo=m.jnt_range[jids, 0].copy(),
                  hi=m.jnt_range[jids, 1].copy(), shoulder_body=shoulder_body, elbow_body=ebody, tip_body=tip,
                  tip_offset=off, body_ids=desc)
        ps = d.xpos[shoulder_body]
        pe = d.xpos[ebody]
        pw = d.xpos[tip] + d.xmat[tip].reshape(3, 3) @ off
        arm.arm_len_m = float(np.linalg.norm(pe - ps) + np.linalg.norm(pw - pe))
        robot.arms[side] = arm
    robot.notes = ("base pinned (freejoint removed at keyframe stand pose); gravity on; arm drive per actuator: %s"
                   % ("explicit PD torque, kp=%g kd=%g, clipped to model ctrlrange" % (KP_TORQUE, KD_TORQUE)
                      if "torque" in modes else "model position servos (ctrl=target angle), model forcerange"))
    return robot


# ---------------------------------------------------------------------------------------------------------------
def _apply_targets(robot, d, tgt, tgt_hist=None):
    """tgt: (nu,) joint-angle targets. Writes d.ctrl. Returns bool array 'saturated' per actuator for this substep."""
    m = robot.model
    sat = np.zeros(m.nu, bool)
    for a in range(m.nu):
        if robot.act_mode[a] == "servo":
            d.ctrl[a] = tgt[a]
        else:
            q = d.qpos[robot.act_q[a]]
            qd = d.qvel[robot.act_v[a]]
            tau = KP_TORQUE * (tgt[a] - q) - KD_TORQUE * qd
            lo, hi = robot.act_limit[a]
            if not np.isnan(lo):
                sat[a] = abs(tau) >= 0.999 * hi
                tau = float(np.clip(tau, lo, hi))
            d.ctrl[a] = tau
    return sat


def _servo_sat(robot, d):
    m = robot.model
    s = np.zeros(m.nu, bool)
    for a in range(m.nu):
        if robot.act_mode[a] == "servo" and not np.isnan(robot.act_limit[a, 1]):
            s[a] = abs(d.actuator_force[a]) >= 0.98 * robot.act_limit[a, 1]
    return s


def _arm_penetrations(robot, d, arm):
    """Number of arm-vs-rest-of-robot penetrating contacts (world/floor excluded)."""
    m = robot.model
    n = 0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist >= 0:
            continue
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0:
            continue
        if (b1 in arm.body_ids) != (b2 in arm.body_ids):
            n += 1
    return n


def _wrist(d, arm):
    return d.xpos[arm.tip_body] + d.xmat[arm.tip_body].reshape(3, 3) @ arm.tip_offset


def _fk_reference(robot, arm, qref):
    """Wrist world positions (T,3) from FK of the reference joint trajectory (other joints at home)."""
    d = robot.make_data()
    out = np.zeros((len(qref), 3))
    for k, q in enumerate(qref):
        d.qpos[:] = robot.home_qpos
        d.qpos[arm.qpos_adr] = q
        mujoco.mj_kinematics(robot.model, d)
        out[k] = _wrist(d, arm)
    return out


def _arm_cols(robot, arm, retargeted):
    names = list(retargeted["joint_names"])
    idx = []
    for n in names:
        if n not in arm.joint_names:
            raise ValueError("joint %r not in %s arm of %s: %s" % (n, arm.side, robot.name, arm.joint_names))
        idx.append(arm.joint_names.index(n))
    return np.array(idx)


def _run_trial(robot, arm, cols, qref, wref, payload, delay, jitter, speed=1.0, settle_s=0.3):
    m = robot.model
    d = robot.make_data()
    tip = arm.tip_body
    m0 = m.body_mass[tip]
    i0 = m.body_inertia[tip].copy()
    m.body_mass[tip] = m0 + payload
    m.body_inertia[tip] = i0 + payload * 0.01 ** 2   # small point-mass-like inertia; mass is what matters
    try:
        nsub = max(1, int(round(0.02 / m.opt.timestep)))
        base_t = np.zeros(m.nu)
        for a in range(m.nu):
            base_t[a] = robot.home_qpos[robot.act_q[a]]
        arm_act_cols = arm.act_ids[cols]
        tgt0 = base_t.copy()
        tgt0[arm_act_cols] = qref[0]
        q_init = np.clip(qref[0] + jitter, arm.lo[cols], arm.hi[cols])
        d.qpos[arm.qpos_adr[cols]] = q_init
        mujoco.mj_forward(m, d)
        for _ in range(int(settle_s / m.opt.timestep)):
            _apply_targets(robot, d, tgt0)
            mujoco.mj_step(m, d)
        T = len(qref)
        qlog = np.zeros((T, len(cols)))
        wlog = np.zeros((T, 3))
        hist = [tgt0.copy()]
        nsat = 0
        npen = 0
        nsteps = 0
        arm_sat_ids = arm.act_ids
        for k in range(T):
            tgt = base_t.copy()
            kk = max(0, k - delay)
            tgt[arm_act_cols] = qref[kk]
            for _ in range(nsub):
                s = _apply_targets(robot, d, tgt)
                mujoco.mj_step(m, d)
                s = s | _servo_sat(robot, d)
                nsat += int(s[arm_sat_ids].sum())
                npen += int(_arm_penetrations(robot, d, arm) > 0)
                nsteps += 1
            qlog[k] = d.qpos[arm.qpos_adr[cols]]
            wlog[k] = _wrist(d, arm)
        ok_finite = bool(np.all(np.isfinite(qlog)) and np.all(np.isfinite(wlog)))
        err = np.linalg.norm(wlog - wref, axis=1)
        trk = qlog - qref
        lim_margin = float(np.min(np.minimum(qlog - arm.lo[cols], arm.hi[cols] - qlog)))
        ref_margin = float(np.min(np.minimum(qref - arm.lo[cols], arm.hi[cols] - qref)))
        sh = d.xpos[arm.shoulder_body]
        speeds = np.linalg.norm(np.diff(wlog, axis=0), axis=1) / 0.02
        return {
            "finite": ok_finite, "payload_kg": float(payload), "delay": int(delay),
            "track_rms_rad": float(np.sqrt(np.mean(trk ** 2))),
            "wrist_err_m_p95": float(np.percentile(err, 95)),
            "joint_limit_margin_rad": lim_margin, "ref_limit_margin_rad": ref_margin,
            "self_contact_frac": npen / nsteps,
            "torque_sat_frac": nsat / (nsteps * len(arm_sat_ids)),
            "peak_wrist_speed_m_s": float(speeds.max()) if len(speeds) else 0.0,
            "reach_m": float(np.max(np.linalg.norm(wlog - sh, axis=1))),
        }
    finally:
        m.body_mass[tip] = m0
        m.body_inertia[tip] = i0


def _trial_ok(r, arm_len, rule):
    return bool(r["finite"]
                and r["wrist_err_m_p95"] <= rule["wrist_err_p95_frac_of_arm_len"] * arm_len
                and r["track_rms_rad"] <= rule["track_rms_rad_max"]
                and r["joint_limit_margin_rad"] >= rule["sim_limit_margin_rad_min"]
                and r["ref_limit_margin_rad"] >= rule["ref_limit_margin_rad_min"]
                and r["self_contact_frac"] <= rule["self_contact_frac_max"]
                and r["torque_sat_frac"] <= rule["torque_sat_frac_max"])


def _resample(q, factor):
    """Time-compress (factor>1 = faster) a 50 Hz trajectory, linear interpolation, still 50 Hz."""
    T = len(q)
    n = max(2, int(round(T / factor)))
    src = np.linspace(0, T - 1, n)
    return np.stack([np.interp(src, np.arange(T), q[:, j]) for j in range(q.shape[1])], axis=1)


def _evaluate(robot, retargeted, trials, seed, rule, payload_override=None, speed=1.0, shift=0.0):
    side = retargeted["side"]
    arm = robot.arms[side]
    cols = _arm_cols(robot, arm, retargeted)
    qref = np.asarray(retargeted["q"], float)
    if speed != 1.0:
        qref = _resample(qref, speed)
    qref = qref + shift
    wref = _fk_reference(robot, arm, qref)
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(trials):
        pl = float(rng.uniform(*rule["payload_kg"])) if payload_override is None else float(payload_override)
        dl = int(rng.integers(rule["delay_steps"][0], rule["delay_steps"][1] + 1))
        jt = rng.normal(0, rule["start_jitter_rad_sigma"], len(cols))
        runs.append(_run_trial(robot, arm, cols, qref, wref, pl, dl, jt))
    oks = [_trial_ok(r, arm.arm_len_m, rule) for r in runs]
    for r, o in zip(runs, oks):
        r["ok"] = o
    n_ok = int(sum(oks))
    med = lambda k: float(np.median([r[k] for r in runs]))
    ref_speed = float(np.max(np.linalg.norm(np.diff(wref, axis=0), axis=1) / 0.02)) if len(wref) > 1 else 0.0
    return {
        "pass": bool(n_ok >= rule["trial_survive_frac_min"] * trials),
        "n": trials, "survive": n_ok, "fail": trials - n_ok,
        "track_err_rad_med": med("track_rms_rad"),
        "wrist_err_m_p95": float(np.percentile([r["wrist_err_m_p95"] for r in runs], 95)),
        "joint_limit_margin_rad_min": float(min(r["joint_limit_margin_rad"] for r in runs)),
        "self_contact_frac": float(np.mean([r["self_contact_frac"] for r in runs])),
        "torque_sat_frac": float(np.mean([r["torque_sat_frac"] for r in runs])),
        "peak_wrist_speed_m_s": float(max(r["peak_wrist_speed_m_s"] for r in runs)),
        "reach_m": float(max(r["reach_m"] for r in runs)),
        "evidence": {"trials": runs, "ref_peak_wrist_speed_m_s": ref_speed, "arm_len_m": arm.arm_len_m,
                     "wrist_err_limit_m": rule["wrist_err_p95_frac_of_arm_len"] * arm.arm_len_m,
                     "ref_wrist_path_given_vs_fk_m_max": _compare_given(retargeted, wref, speed, shift)},
    }


def _compare_given(retargeted, wref, speed, shift):
    wp = retargeted.get("wrist_path_m")
    if wp is None or speed != 1.0 or shift != 0.0:
        return None
    wp = np.asarray(wp, float)
    if wp.shape != wref.shape:
        return None
    # given path is in the robot base frame; compare shape only (remove the mean offset)
    return float(np.max(np.linalg.norm((wp - wp[0]) - (wref - wref[0]), axis=1)))


def rehearse(robot, retargeted, trials=20, seed=0, rule=RULE, negative_controls=True):
    res = _evaluate(robot, retargeted, trials, seed, rule)
    res["rule"] = {k: v for k, v in rule.items()}
    if negative_controls:
        nc_trials = max(6, trials // 2)
        ctrls = {
            "payload_10kg": dict(payload_override=10.0),
            "speed_x5": dict(speed=5.0),
            "reference_beyond_joint_limits": dict(shift=0.0),
        }
        out = {}
        for nm, kw in ctrls.items():
            if nm == "reference_beyond_joint_limits":
                arm = robot.arms[retargeted["side"]]
                cols = _arm_cols(robot, arm, retargeted)
                q = np.asarray(retargeted["q"], float)
                span = (arm.hi - arm.lo)[cols]
                # push the reference peak 0.3 rad past the nearer limit of the joint that moves most
                j = int(np.argmax(np.ptp(q, axis=0)))
                shift = np.zeros(len(cols))
                up = abs(arm.hi[cols][j] - q[:, j].max()) < abs(q[:, j].min() - arm.lo[cols][j])
                shift[j] = (arm.hi[cols][j] - q[:, j].max() + 0.3) if up else -(q[:, j].min() - arm.lo[cols][j] + 0.3)
                rt = dict(retargeted)
                rt["q"] = q + shift
                r = _evaluate(robot, rt, nc_trials, seed + 1, rule)
            else:
                r = _evaluate(robot, retargeted, nc_trials, seed + 1, rule, **kw)
            out[nm] = {"pass": r["pass"], "survive": r["survive"], "n": r["n"],
                       "wrist_err_m_p95": r["wrist_err_m_p95"], "torque_sat_frac": r["torque_sat_frac"],
                       "track_err_rad_med": r["track_err_rad_med"],
                       "joint_limit_margin_rad_min": r["joint_limit_margin_rad_min"],
                       "ref_peak_wrist_speed_m_s": r["evidence"]["ref_peak_wrist_speed_m_s"]}
        out["all_failed_as_required"] = bool(all(not v["pass"] for k, v in out.items() if k != "all_failed_as_required"))
        res["negative_control"] = out
    return res


# ---------------------------------------------------------------------------------------------------------------
def hold_test(robot, seconds=3.0):
    """Everything commanded to home under gravity. Returns {'arm_drift_rad','all_drift_rad','worst_joint'} (max over time)."""
    m = robot.model
    d = robot.make_data()
    tgt = np.array([robot.home_qpos[robot.act_q[a]] for a in range(m.nu)])
    arm_ids = np.concatenate([a.act_ids for a in robot.arms.values()])
    arm_d = all_d = 0.0
    worst = ""
    for _ in range(int(seconds / m.opt.timestep)):
        _apply_targets(robot, d, tgt)
        mujoco.mj_step(m, d)
        e = np.abs(d.qpos[robot.act_q] - tgt)
        arm_d = max(arm_d, float(e[arm_ids].max()))
        if e.max() > all_d:
            all_d = float(e.max())
            worst = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(e.argmax()))
    return {"arm_drift_rad": arm_d, "all_drift_rad": all_d, "worst_joint": worst}


def robot_report(name):
    r = load_robot(name)
    m = r.model
    arm = r.arms["right"]
    la = r.arms["left"]
    types = sorted(set(r.act_mode))
    rng = r.act_limit[arm.act_ids]
    return {
        "robot": r.name, "arm_dof": {"left": len(la.joint_names), "right": len(arm.joint_names)},
        "arm_joints_right": arm.joint_names,
        "arm_len_m": {"left": la.arm_len_m, "right": arm.arm_len_m},
        "total_mass_kg": float(m.body_mass.sum()), "base_pinned": r.pinned,
        "actuator_type": "position servo" if types == ["servo"] else ("torque motor" if types == ["torque"] else "/".join(types)),
        "drive_used": "model position servo (ctrl=angle)" if r.act_mode[arm.act_ids[0]] == "servo"
                      else "explicit PD torque kp=%g kd=%g clipped to ctrlrange" % (KP_TORQUE, KD_TORQUE),
        "arm_force_range_Nm_right": {n: (None if np.isnan(f[1]) else [float(f[0]), float(f[1])])
                                     for n, f in zip(arm.joint_names, rng)},
        "wrist_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, arm.tip_body),
        "timestep_s": float(m.opt.timestep),
    }


# ---------------------------------------------------------------------------------------------------------------
def synthetic_jab(robot, side="right", out_s=0.60, hold_s=0.10, back_s=0.80, reach_frac=0.85):
    """Smooth jab-like joint trajectory home -> extended arm (forward) -> home at 50 Hz, by damped-LS IK of the wrist
    to shoulder + reach_frac*arm_len forward (+x), inside joint limits. Returns a retargeted-style dict."""
    m = robot.model
    arm = robot.arms[side]
    d = robot.make_data()
    sh = d.xpos[arm.shoulder_body].copy()
    jp = np.zeros((3, m.nv))
    best = None
    w = np.array([20.0 if "wrist" in n.lower() else 1.0 for n in arm.joint_names])   # keep wrist joints near home
    rng = np.random.default_rng(0)
    q_h = robot.home_qpos[arm.qpos_adr].copy()
    starts = [q_h] + [np.clip(q_h + rng.normal(0, 0.4, q_h.size) / np.sqrt(w), arm.lo + 0.1, arm.hi - 0.1)
                      for _ in range(7)]
    for frac in [reach_frac] + [reach_frac - 0.05 * i for i in range(1, 12)]:   # back off until reachable
        target = sh + np.array([frac * arm.arm_len_m, 0.0, 0.0])
        done = False
        for q0 in starts:
            q = q0.copy()
            for _ in range(400):
                d.qpos[arm.qpos_adr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                p = _wrist(d, arm)
                e = target - p
                if np.linalg.norm(e) < 2e-3:
                    break
                mujoco.mj_jac(m, d, jp, None, p, arm.tip_body)
                J = jp[:, arm.dof_adr]
                Jw = J / w
                dq = (Jw.T @ np.linalg.solve(Jw @ J.T + 1e-3 * np.eye(3), e))
                q = np.clip(q + 0.5 * np.clip(dq, -0.2, 0.2), arm.lo + 0.10, arm.hi - 0.10)
            cost = float(np.linalg.norm(e)) + 0.002 * float(np.sum(w * (q - q_h) ** 2))
            if best is None or cost < best[3]:
                best = (float(np.linalg.norm(e)), q.copy(), frac, cost)
            if np.linalg.norm(e) < 0.01:
                done = True
                break
        if done:
            break
    q = best[1]
    q_home = robot.home_qpos[arm.qpos_adr].copy()
    q_ext = q
    mj = lambda s: 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    n1, n2, n3 = int(out_s * 50), int(hold_s * 50), int(back_s * 50)
    seg = []
    seg += [q_home + (q_ext - q_home) * mj(i / n1) for i in range(n1)]
    seg += [q_ext] * n2
    seg += [q_ext + (q_home - q_ext) * mj(i / n3) for i in range(n3 + 1)]
    qq = np.array(seg)
    wp = _fk_reference(robot, arm, qq)
    return {"robot": robot.name, "side": side, "fps": 50, "joint_names": list(arm.joint_names), "q": qq,
            "wrist_path_m": wp, "arm_len_m": arm.arm_len_m, "synthetic": True,
            "ik_residual_m": best[0], "ik_reach_frac": best[2],
            "ext_forward_reach_frac": float((wp[n1][0] - sh[0]) / arm.arm_len_m)}

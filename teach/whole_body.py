#!/usr/bin/env python
"""Whole-body rehearsal of a robot's OWN verified arm skill.

The skill (teach/skills_db/robots/g1/punch_v1.json) was verified with the base pinned. Here the same arm joint trajectory is fed as
the arm part of the reference to the pretrained TWIST whole-body tracker (legs + torso balance themselves, base is FREE, gravity ON,
torque-limited PD at 1 kHz). Question: does the punch still land (wrist path) without the robot falling?

Pass rule (fixed before running): all of
  - >= 90% of randomised trials stay up (pelvis z >= 0.45 m, tilt <= 1.0 rad),
  - wrist-path error p95 (pelvis frame, punch window) <= 0.15 x arm length  [same threshold as teach/sandbox.RULE],
  - median over trials of peak forward wrist extension >= 70% of the skill's own reach (the punch really happens).
Negative controls that MUST fail: zero-action policy (falls), stand-only reference (no punch -> reach criterion fails).

Run: .venv/bin/python -m teach.whole_body [--trials 20] [--skill teach/skills_db/robots/g1/punch_v1.json]
"""
import argparse, json, os, sys, time
from collections import deque
import numpy as np, mujoco, torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "third_party", "twist_work"))
import run_tracker_headless as T  # noqa: E402

XML = os.path.join(T.REPO, "assets/g1/g1_sim2sim_with_wrist_roll.xml")
POLICY_PT = os.path.join(T.REPO, "assets/twist_general_motion_tracker.pt")
torch.set_num_threads(1)
POLICY = torch.jit.load(POLICY_PT, map_location="cpu").eval()
ARM_IDX = {"left": [15, 16, 17, 18, 19], "right": [20, 21, 22, 23, 24]}   # pitch, roll, yaw, elbow, wrist_roll in the 25-DoF order
WAIST = [12, 13, 14]   # waist yaw, roll, pitch in the 25-DoF order
LEAD, RAMP, HOLD, TAIL = 1.5, 1.0, 0.3, 1.2
RULE = dict(survive=0.90, wrist_err_frac_of_arm=0.15, reach_frac=0.70)


def minjerk(a, b, n):
    s = np.linspace(0, 1, n)[:, None]; s = 10 * s**3 - 15 * s**4 + 6 * s**5
    return a[None] * (1 - s) + b[None] * s


def build_reference(skill, repeats=1):
    """TWIST-format motion dict: stand, ease arm into the skill's first pose, play skill, ease back. Returns (motion, window=(t0,t1))."""
    fps = 50; idx = ARM_IDX[skill["side"]]
    q = np.asarray(skill["q"], float)[:, :5]                       # menagerie 7 arm joints -> TWIST 5 (pitch, roll, yaw, elbow, wrist roll)
    base = np.zeros(25); base[T.BODY] = T.DEFAULT_DOF
    home = base[idx].copy()
    seg = [np.tile(home, (int(LEAD * fps), 1)), minjerk(home, q[0], int(RAMP * fps)), np.tile(q[0], (int(HOLD * fps), 1))]
    t_on = sum(len(s) for s in seg) / fps
    for r in range(repeats):
        seg.append(q); seg.append(np.tile(q[-1], (int(HOLD * fps), 1)) if r < repeats - 1 else np.zeros((0, 5)))
    t_off = t_on + (repeats * len(q) + (repeats - 1) * int(HOLD * fps)) / fps
    seg += [np.tile(q[-1], (int(HOLD * fps), 1)), minjerk(q[-1], home, int(RAMP * fps)), np.tile(home, (int(TAIL * fps), 1))]
    arm = np.concatenate(seg); n = len(arm)
    dof = np.tile(base, (n, 1)); dof[:, idx] = arm
    mot = dict(fps=fps, root_pos=np.tile([0, 0, 0.793], (n, 1)), root_rot=np.tile([0, 0, 0, 1.0], (n, 1)), dof_pos=dof,
               local_body_pos=np.zeros((n, 1, 3)), link_body_list=["pelvis"])
    return mot, (t_on, t_off), n / fps


def wrist_name(side): return f"{side}_wrist_roll_link"


def fk_ref(m, side, arm5):
    """Wrist position in the pelvis frame for arm joint rows (T,5), other joints at default."""
    d = mujoco.MjData(m); out = np.zeros((len(arm5), 3)); b = m.body(wrist_name(side)).id; pel = m.body("pelvis").id
    for k, a in enumerate(arm5):
        d.qpos[:] = T.MJ_DEFAULT_QPOS; d.qpos[7:][ARM_IDX[side]] = a; mujoco.mj_kinematics(m, d)
        out[k] = d.xmat[pel].reshape(3, 3).T @ (d.xpos[b] - d.xpos[pel])
    return out


def rollout(mot, side, seconds, window, push_n=0.0, push_t=None, payload=0.0, fric=1.0, delay=0, seed=0, jitter=0.0, zero_policy=False, gravcomp=False, hook=None):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(XML); m.opt.timestep = T.SIM_DT
    pel = m.body("pelvis").id; wb = m.body(wrist_name(side)).id; torso = m.body("torso_link").id
    m.geom_friction[:, 0] *= fric; m.body_mass[torso] += payload
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[:] = T.MJ_DEFAULT_QPOS
    if jitter:
        d.qpos[7:] += rng.normal(0, jitter, 25); d.qpos[0:2] += rng.normal(0, 0.03, 2)
    mujoco.mj_forward(m, d)
    M = T.Motion(mot)
    last = np.zeros(T.NUM_ACTIONS, np.float32); hist = deque([np.zeros(T.N_PROPRIO) for _ in range(T.HIST)], maxlen=T.HIST)
    pending = deque([np.zeros(25)] * max(delay, 0), maxlen=max(delay, 0) or None)
    push_dir = rng.normal(size=2); push_dir /= np.linalg.norm(push_dir)
    n_ctrl = int(seconds / (T.SIM_DT * T.DECIM)); wr, ts, tmax, fell, zmin, aq = [], [], 0.0, None, 9, []
    for k in range(n_ctrl):
        t = k * T.SIM_DT * T.DECIM
        q25, dq25 = d.qpos[7:].copy(), d.qvel[6:].copy()
        quat = d.sensor("orientation").data.copy(); gyro = d.sensor("angular-velocity").data.copy(); rpy = T.quat_to_rpy(quat)
        dq_obs = dq25[T.BODY].copy(); dq_obs[T.ANKLE_IDX] = 0.0
        proprio = np.concatenate([gyro * 0.25, rpy[:2], q25[T.BODY] - T.DEFAULT_DOF, dq_obs * 0.05, last])
        mimic, wrist_tgt, _ = M.mimic_obs((k + 1) * T.SIM_DT * T.DECIM)
        obs_full = np.concatenate([mimic, proprio]); obs = np.concatenate([obs_full, np.array(hist).flatten()]); hist.append(obs_full)
        with torch.no_grad():
            act = np.zeros(T.NUM_ACTIONS, np.float32) if zero_policy else POLICY(torch.from_numpy(obs).float().unsqueeze(0)).numpy().squeeze()
        last = act
        tgt = np.zeros(25); tgt[T.BODY] = np.clip(act, -10, 10) * T.ACTION_SCALE + T.DEFAULT_DOF; tgt[T.WRIST] = wrist_tgt
        if gravcomp:  # arm gravity feedforward: shift the PD target by (gravity torque / kp) so the soft arm servos do not sag under their own weight
            ai = ARM_IDX["left"] + ARM_IDX["right"]; tgt[ai] += np.clip(d.qfrc_bias[6:][ai] / T.KP[ai], -0.5, 0.5)
        if delay: pending.append(tgt); tgt = pending[0]
        for _ in range(T.DECIM):
            d.xfrc_applied[pel, :] = 0
            if push_n and push_t is not None and push_t <= t < push_t + 0.1: d.xfrc_applied[pel, :2] = push_n * push_dir
            tau = (tgt - d.qpos[7:]) * T.KP - d.qvel[6:] * T.KD
            d.ctrl[:] = np.clip(tau, -T.TLIM, T.TLIM); mujoco.mj_step(m, d)
        aq.append(d.qpos[7:][ARM_IDX[side] + WAIST].copy()); wr.append(d.xmat[pel].reshape(3, 3).T @ (d.xpos[wb] - d.xpos[pel])); ts.append(t + 0.02)
        if hook: hook(k, t + 0.02, m, d)
        z = d.xpos[pel][2]; zmin = min(zmin, z)
        r_, p_ = T.quat_to_rpy(d.sensor("orientation").data)[:2]; tmax = max(tmax, abs(r_), abs(p_))
        if fell is None and (z < 0.45 or tmax > 1.0): fell = round(t + 0.02, 2)
    wr, ts = np.array(wr), np.array(ts); w = (ts >= window[0]) & (ts <= window[1])
    return dict(fell=fell, tilt_deg=float(np.degrees(tmax)), zmin=float(zmin), wrist=wr, ts=ts, win=w, drift_m=float(np.linalg.norm(d.xpos[pel][:2])), arm_q=np.array(aq))


def score(r, ref_wr, reach_ref):
    """ref_wr: wrist reference (pelvis frame) sampled at r['ts']."""
    w = r["win"]; e = np.linalg.norm(r["wrist"][w] - ref_wr[w], axis=1)
    fwd = float(np.max(r["wrist"][w][:, 0] - r["wrist"][0, 0]))
    return dict(fell=r["fell"], err_p95=float(np.percentile(e, 95)), fwd=fwd, tilt_deg=r["tilt_deg"], drift_m=r["drift_m"], reach_frac=fwd / reach_ref)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--skill", default=os.path.join(HERE, "skills_db", "robots", "g1", "punch_v1.json")); ap.add_argument("--save", action="store_true"); ap.add_argument("--gravcomp", action="store_true"); ap.add_argument("--seed0", type=int, default=100); ap.add_argument("--correct", type=int, default=0, help="iterations of measure-and-correct on the nominal run"); ap.add_argument("--slow", type=float, default=1.0, help="extra time stretch on top of the skill's own")
    a = ap.parse_args(); t0 = time.time()
    skill = json.load(open(a.skill)); assert skill["status"] == "verified" and skill["robot"] == "g1", "needs the G1's own verified skill"
    if a.slow != 1.0:
        q = np.asarray(skill["q"], float); n2 = int(round(len(q) * a.slow)); x, x2 = np.linspace(0, 1, len(q)), np.linspace(0, 1, n2)
        skill = dict(skill, q=np.stack([np.interp(x2, x, q[:, j]) for j in range(q.shape[1])], 1).tolist(), time_scale=skill["time_scale"] * a.slow, duration_s=n2 / 50.0)
    side = skill["side"]; mot, win, dur = build_reference(skill)
    m0 = mujoco.MjModel.from_xml_path(XML)
    # reference wrist path = FK of the reference joints (pelvis frame), sampled at control times
    M = T.Motion(mot); ts = (np.arange(int(dur / 0.02)) + 1) * 0.02
    arm = np.array([M.frame(t)[4][ARM_IDX[side]] for t in ts]); ref_wr = fk_ref(m0, side, arm)
    w = (ts >= win[0]) & (ts <= win[1]); reach_ref = float(np.max(ref_wr[w][:, 0] - ref_wr[0, 0]))
    d = mujoco.MjData(m0); d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_kinematics(m0, d)
    sh = m0.body(f"{side}_shoulder_pitch_link").id; el = m0.body(f"{side}_elbow_link").id; wb = m0.body(wrist_name(side)).id
    from teach.sandbox import load_robot
    arm_len = float(load_robot("g1").arms[side].arm_len_m)   # SAME arm length the pinned-base rule used, so the threshold is identical
    print(f"skill: {skill['robot']} {side} punch, time x{skill['time_scale']}, {skill['duration_s']:.2f}s; reference punch window {win[0]:.2f}-{win[1]:.2f}s, "
          f"forward reach {reach_ref:.3f} m, arm length {arm_len:.3f} m, pinned-base evidence wrist p95 {skill['evidence']['wrist_err_m_p95']:.3f} m")
    mot_orig = mot
    if a.correct:  # iterative learning: measure arm-joint tracking error on the NOMINAL run only, shift the reference to cancel it
        mot = dict(mot); mot["dof_pos"] = mot["dof_pos"].copy(); idx = ARM_IDX[side] + WAIST; MO = T.Motion(mot_orig)
        for it in range(a.correct):
            r = rollout(mot, side, dur, win, gravcomp=a.gravcomp); n = len(r["ts"])
            want = np.array([MO.frame(t)[4][idx] for t in r["ts"]]); err = r["arm_q"] - want            # actual - wanted (original reference)
            k = np.ones(9) / 9; err = np.stack([np.convolve(np.pad(err[:, j], (4, 4), mode="edge"), k, mode="valid") for j in range(len(idx))], 1)
            fr = np.clip((np.arange(len(mot["dof_pos"])) / 50.0)[:n], 0, None); rows = np.round(r["ts"] * 50).astype(int) - 1
            for i, row in enumerate(rows):
                if 0 <= row < len(mot["dof_pos"]): mot["dof_pos"][row, idx] -= 0.8 * err[i]
            e = score(r, ref_wr, reach_ref)["err_p95"]; print("  correction iter %d: nominal wrist err p95 before this update %.3f m, arm joint err mean %.2f deg" % (it, e, np.degrees(np.abs(err).mean())))
    nom = score(rollout(mot, side, dur, win, gravcomp=a.gravcomp), ref_wr, reach_ref); print("nominal:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in nom.items()})
    rs = []
    for i in range(a.trials):
        r = np.random.default_rng(a.seed0 + i)
        rs.append(score(rollout(mot, side, dur, win, push_n=60.0 * r.uniform(0.3, 1.0), push_t=r.uniform(0.5, dur - 1.0), payload=3.0 * r.uniform(0, 1),
                                fric=r.uniform(0.6, 1.2), delay=int(r.integers(0, 2)), seed=a.seed0 + i, jitter=0.02, gravcomp=a.gravcomp), ref_wr, reach_ref))
    ok = [x for x in rs if not x["fell"]]; surv = len(ok) / len(rs)
    p95 = float(np.percentile([x["err_p95"] for x in ok], 95)) if ok else 9.9
    med_reach = float(np.median([x["reach_frac"] for x in ok])) if ok else 0.0
    S = dict(n=len(rs), survive=surv, wrist_err_p95_over_trials=p95, median_reach_frac=med_reach, worst_tilt_deg=max(x["tilt_deg"] for x in rs),
             max_drift_m=max(x["drift_m"] for x in rs))
    lim = RULE["wrist_err_frac_of_arm"] * arm_len
    print("supplementary (sandbox-style per-trial view): %d/%d trials stay up AND have wrist err p95 <= %.3f m; per-trial err p95 median %.3f m, max %.3f m" % (
        sum(1 for x in rs if not x["fell"] and x["err_p95"] <= lim), len(rs), lim, np.median([x["err_p95"] for x in ok]), max(x["err_p95"] for x in ok)))
    print("randomised trials (push<=60N, payload<=3kg, friction .6-1.2, delay<=20ms, joint jitter):", {k: round(v, 3) for k, v in S.items()})
    # negative controls
    neg0 = score(rollout(mot, side, dur, win, zero_policy=True, gravcomp=a.gravcomp), ref_wr, reach_ref)
    stand = dict(mot_orig); stand["dof_pos"] = np.tile(np.concatenate([[0] * 0, np.zeros(25)]) * 0 + _stand_row(), (len(mot["dof_pos"]), 1))
    nstand = score(rollout(stand, side, dur, win, gravcomp=a.gravcomp), ref_wr, reach_ref)
    print("control zero-action policy:", "fell at %.2fs" % neg0["fell"] if neg0["fell"] else "DID NOT FALL (bad)")
    print("control stand-only reference (no punch): reach_frac %.2f, wrist err p95 %.3f m" % (nstand["reach_frac"], nstand["err_p95"]))
    c1 = surv >= RULE["survive"]; c2 = p95 <= RULE["wrist_err_frac_of_arm"] * arm_len; c3 = med_reach >= RULE["reach_frac"]
    ctrl_ok = bool(neg0["fell"]) and (nstand["reach_frac"] < RULE["reach_frac"] or nstand["err_p95"] > RULE["wrist_err_frac_of_arm"] * arm_len)
    print("rule: survive>=%.0f%% %s | wrist err p95 %.3f <= %.3f m %s | median reach %.0f%%>=%.0f%% %s | controls fail as required %s" % (
        100 * RULE["survive"], c1, p95, RULE["wrist_err_frac_of_arm"] * arm_len, c2, 100 * med_reach, 100 * RULE["reach_frac"], c3, ctrl_ok))
    verdict = c1 and c2 and c3 and ctrl_ok
    print("VERDICT: whole-body punch", "VERIFIED" if verdict else "NOT VERIFIED", "(%.0f s)" % (time.time() - t0))
    if a.save:
        out = dict(skill_ref=os.path.relpath(a.skill, ROOT), controller="twist_general_motion_tracker.pt", status="verified" if verdict else "not_verified",
                   extra_slowdown=a.slow, gravity_feedforward=a.gravcomp, correction_iters=a.correct, time_scale_total=skill["time_scale"], nominal=nom, randomized=S, rule=RULE, created=time.strftime("%Y-%m-%d %H:%M:%S"))
        p = os.path.join(HERE, "skills_db", "robots", "g1", "punch_whole_body_v1.json"); json.dump(out, open(p, "w"), indent=1, default=float); print("saved", p)
    return 0 if verdict else 1


def _stand_row():
    row = np.zeros(25); row[T.BODY] = T.DEFAULT_DOF; return row


if __name__ == "__main__":
    sys.exit(main())

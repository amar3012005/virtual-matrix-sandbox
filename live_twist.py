#!/usr/bin/env python3
"""Whole-body humanoid, live: your pose (webcam) -> arm reference -> TWIST pretrained whole-body tracker -> MuJoCo physics.

The tracker balances the legs and torso while following the reference, so arms and legs are controlled together
(the previous live.py drove arms with stiff servos on top of a legs-only policy).
  .venv/bin/mjpython live_twist.py --seconds 90            # real webcam, viewer
  .venv/bin/python   live_twist.py --fake --headless       # synthetic skeleton, no camera/display, prints metrics
Responses: mirror your arms; STRIKE (hand clearly forward of the shoulder, fast) -> two-arm block for 0.8 s; APPROACH -> block + lean back.
"""
import argparse, os, sys, threading, time
from collections import deque
import numpy as np
import mujoco

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "twist_work"))
import torch
import run_tracker_headless as T
import live as L  # Shared, perception_thread, fake_thread, draw_person, to_robot_vec (module-level only; no side effects)

XML = os.path.join(T.REPO, "assets/g1/g1_sim2sim_with_wrist_roll.xml")
POLICY = os.path.join(T.REPO, "assets/twist_general_motion_tracker.pt")
ARM = {"left": dict(idx=[15, 16, 17, 18, 19], lm=(11, 13, 15), out=+1.0), "right": dict(idx=[20, 21, 22, 23, 24], lm=(12, 14, 16), out=-1.0)}
KEEP = [i for i in range(33) if i not in (27, 32)]
RATE = 0.07  # max arm reference change per 20 ms control step (3.5 rad/s)


class ArmIK:
    """DLS IK on the tracker's own model, regularised toward the default arm pose so solutions never run to the joint limits."""
    def __init__(self, m):
        self.m = m; self.d = mujoco.MjData(m); self.S = {}
        for side, a in ARM.items():
            jn = [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
            jid = [m.joint(n).id for n in jn]
            self.S[side] = dict(jid=jid, dof=[m.jnt_dofadr[j] for j in jid], qadr=[m.jnt_qposadr[j] for j in jid],
                                lo=m.jnt_range[jid, 0] + 0.08, hi=m.jnt_range[jid, 1] - 0.08,
                                sh=m.body(f"{side}_shoulder_pitch_link").id, el=m.body(f"{side}_elbow_link").id, wr=m.body(f"{side}_wrist_roll_link").id,
                                q0=np.array(T.DEFAULT_DOF[15:19] if side == "left" else T.DEFAULT_DOF[19:23], float))
            self.S[side]["q"] = self.S[side]["q0"].copy()
        d = self.d; d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_forward(m, d)
        self.len = {s: np.linalg.norm(d.xpos[S["el"]] - d.xpos[S["sh"]]) + np.linalg.norm(d.xpos[S["wr"]] - d.xpos[S["el"]]) for s, S in self.S.items()}
        self.sh0 = {s: d.xpos[S["sh"]].copy() for s, S in self.S.items()}  # shoulder in the standing pose (pelvis frame ~ world)

    def solve(self, side, el_vec, wr_vec, person_len, max_reach=0.72, iters=10, mu=0.05, off=(0.03, 0.06), ew=0.5):
        S = self.S[side]; m, d = self.m, self.d
        sc = self.len[side] / max(person_len, 1e-3)
        r = np.linalg.norm(sc * wr_vec)
        if r > max_reach * self.len[side]: sc *= max_reach * self.len[side] / r
        out = np.array([0, ARM[side]["out"], 0.0])
        tel, twr = self.sh0[side] + sc * el_vec + off[0] * out, self.sh0[side] + sc * wr_vec + off[1] * out
        d.qpos[:] = T.MJ_DEFAULT_QPOS; q = S["q"].copy(); jp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[S["qadr"]] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e = np.concatenate([twr - d.xpos[S["wr"]], ew * (tel - d.xpos[S["el"]])])
            mujoco.mj_jacBody(m, d, jp, None, S["wr"]); Jw = jp[:, S["dof"]].copy()
            mujoco.mj_jacBody(m, d, jp, None, S["el"]); Je = jp[:, S["dof"]].copy()
            J = np.vstack([Jw, ew * Je])
            A = np.vstack([J, np.sqrt(mu) * np.eye(4)]); b = np.concatenate([e, -np.sqrt(mu) * (q - S["q0"])])
            dq = np.linalg.lstsq(A, b, rcond=None)[0]
            q = np.clip(q + np.clip(dq, -0.3, 0.3), S["lo"], S["hi"])
        S["q"] = q
        return q


def build_ref(arm_q, pitch_ref=0.0):
    dof = np.zeros(25); dof[BODY_IDX] = T.DEFAULT_DOF
    for side, a in ARM.items():
        dof[a["idx"][:4]] = arm_q[side]; dof[a["idx"][4]] = 0.0
    full = np.concatenate([[0.793], [0.0, pitch_ref, 0.0], [0, 0, 0], [0.0], dof])
    return full[KEEP], dof[T.WRIST], dof


BODY_IDX = T.BODY


def run(seconds, cam, fake, headless):
    m = mujoco.MjModel.from_xml_path(XML); m.opt.timestep = T.SIM_DT
    d = mujoco.MjData(m); d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_forward(m, d)
    pel = m.body("pelvis").id
    pol = torch.jit.load(POLICY, map_location="cpu").eval(); torch.set_num_threads(1)
    ik = ArmIK(m)
    home_q = {s: ik.S[s]["q0"].copy() for s in ARM}
    # guard pose from IK: wrists forward of the face, elbows down and slightly out
    guard = {}
    for s in ARM:
        o = ARM[s]["out"]
        ik.S[s]["q"] = home_q[s].copy()
        guard[s] = ik.solve(s, np.array([0.06, -o * 0.10, -0.12]), np.array([0.30, -o * 0.06, 0.10]), ik.len[s], max_reach=0.9, iters=30)
        ik.S[s]["q"] = home_q[s].copy()
    sh = L.Shared(); sh.cloud = None
    if not fake and not headless:
        if not L.warm_camera(cam): return
    th = threading.Thread(target=(L.fake_thread if fake else L.perception_thread), args=((sh,) if fake else (sh, cam)), daemon=True); th.start()

    cur_q = {s: home_q[s].copy() for s in ARM}
    ref_q = {s: home_q[s].copy() for s in ARM}
    mode, mode_until, cooldown, pitch_ref = "MIRROR", 0.0, 0.0, 0.0
    plen = {"left": 0.55, "right": 0.55}
    seen = -1.0
    last_action = np.zeros(T.NUM_ACTIONS, np.float32)
    hist = deque([np.zeros(T.N_PROPRIO) for _ in range(T.HIST)], maxlen=T.HIST)
    n_ctrl = int(seconds / (T.SIM_DT * T.DECIM)); falls = 0
    tilt_max, errs, overrun, lat = 0.0, [], 0, []
    viewer = None
    if not headless:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
        viewer.cam.lookat[:] = [0.6, 0, 0.9]; viewer.cam.distance = 3.6; viewer.cam.azimuth = 160; viewer.cam.elevation = -8
    t_wall0 = time.time(); kpw = None; dbg_last = -1
    for k in range(n_ctrl):
        t0 = time.time(); t = k * T.SIM_DT * T.DECIM
        with sh.lock: cur = sh.latest
        if cur and cur["t_grab"] != seen:
            seen = cur["t_grab"]; intent = cur["intent"]; kpw = cur.get("kpw")
            if intent in ("STRIKE", "APPROACH") and t < cooldown: intent = "IDLE"
            if intent in ("STRIKE", "APPROACH"):
                mode, mode_until, cooldown = intent, t + 0.8, t + 1.5
                pitch_ref = -0.08 if intent == "APPROACH" else 0.0
                lat.append((time.monotonic() - cur["t_grab"]) * 1000)
            if kpw is not None and mode == "MIRROR":
                for side, a in ARM.items():
                    s_i, e_i, w_i = a["lm"]
                    if min(kpw[s_i, 3], kpw[e_i, 3], kpw[w_i, 3]) < 0.5: ref_q[side] = home_q[side]; continue  # lost the arm -> relax to default
                    el = L.to_robot_vec(kpw[e_i, :3] - kpw[s_i, :3]); wr = L.to_robot_vec(kpw[w_i, :3] - kpw[s_i, :3])
                    Ln = np.linalg.norm(kpw[e_i, :3] - kpw[s_i, :3]) + np.linalg.norm(kpw[w_i, :3] - kpw[e_i, :3])
                    plen[side] = 0.9 * plen[side] + 0.1 * Ln
                    ref_q[side] = ik.solve(side, el, wr, plen[side])
        if mode != "MIRROR" and t > mode_until:
            mode, pitch_ref = "MIRROR", 0.0
        for side in ARM:
            tgt = guard[side] if mode in ("STRIKE", "APPROACH") else ref_q[side]
            cur_q[side] = cur_q[side] + np.clip(tgt - cur_q[side], -RATE, RATE)  # rate-limited: no snapping, no flinging
        mimic, wrist_tgt, dof_ref = build_ref(cur_q, pitch_ref)
        q25, dq25 = d.qpos[7:].copy(), d.qvel[6:].copy()
        quat = d.sensor("orientation").data.copy(); gyro = d.sensor("angular-velocity").data.copy(); rpy = T.quat_to_rpy(quat)
        dq_obs = dq25[T.BODY].copy(); dq_obs[T.ANKLE_IDX] = 0.0
        proprio = np.concatenate([gyro * 0.25, rpy[:2], q25[T.BODY] - T.DEFAULT_DOF, dq_obs * 0.05, last_action])
        obs_full = np.concatenate([mimic, proprio]); obs = np.concatenate([obs_full, np.array(hist).flatten()]); hist.append(obs_full)
        with torch.no_grad(): act = pol(torch.from_numpy(obs).float().unsqueeze(0)).numpy().squeeze()
        last_action = act
        tgt = np.zeros(25); tgt[T.BODY] = np.clip(act, -10, 10) * T.ACTION_SCALE + T.DEFAULT_DOF; tgt[T.WRIST] = wrist_tgt
        for _ in range(T.DECIM):
            tau = (tgt - d.qpos[7:]) * T.KP - d.qvel[6:] * T.KD
            d.ctrl[:] = np.clip(tau, -T.TLIM, T.TLIM); mujoco.mj_step(m, d)
        arm_idx = ARM["left"]["idx"][:4] + ARM["right"]["idx"][:4]
        errs.append(np.mean(np.abs(d.qpos[7:][arm_idx] - dof_ref[arm_idx])))
        r_, p_ = T.quat_to_rpy(d.sensor("orientation").data)[:2]; tilt_max = max(tilt_max, abs(r_), abs(p_))
        if d.xpos[pel][2] < 0.45 or max(abs(r_), abs(p_)) > 1.0:
            falls += 1; print("fell at t=%.1fs (mode %s): resetting" % (t, mode), flush=True)
            d.qpos[:] = T.MJ_DEFAULT_QPOS; d.qvel[:] = 0; mujoco.mj_forward(m, d); hist.clear(); hist.extend([np.zeros(T.N_PROPRIO)] * T.HIST)
            last_action[:] = 0; cur_q = {s: home_q[s].copy() for s in ARM}; tilt_max = 0.0
        if viewer is not None:
            if not viewer.is_running(): break
            with viewer.lock(): L.draw_person(viewer, kpw)
            viewer.sync()
        left = T.SIM_DT * T.DECIM - (time.time() - t0)
        if left > 0: time.sleep(left)
        else: overrun += 1
    sh.stop = True; th.join(timeout=3)
    wall = time.time() - t_wall0
    print("done: sim %.1fs in %.1fs wall (%.2fx) | falls %d | max tilt %.1f deg (last segment) | arm ref-vs-actual err mean %.2f deg, p95 %.2f deg | control overruns %d" % (
        n_ctrl * 0.02, wall, n_ctrl * 0.02 / wall, falls, np.degrees(tilt_max), np.degrees(np.mean(errs)), np.degrees(np.percentile(errs, 95)), overrun))
    if lat: print("strike/approach grab->reference latency ms: median %.1f max %.1f n=%d" % (np.median(lat), max(lat), len(lat)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--fake", action="store_true"); ap.add_argument("--headless", action="store_true"); a = ap.parse_args()
    run(a.seconds, a.cam, a.fake, a.headless)

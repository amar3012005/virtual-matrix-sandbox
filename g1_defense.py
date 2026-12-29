#!/usr/bin/env python3
"""G1 defensive-block physics core (MuJoCo, real dynamics: mj_step, gravity ON).

Builds the Unitree G1 (from mujoco_menagerie, BSD-3) with a floor and a mocap 'fist' sphere that stands in
for the person at the webcam. The fist is a real collision body: it can hit the robot's torso/head, or be
stopped by an arm. Block success is decided by MuJoCo contacts, not by a script.
"""
import json
import os
import re

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get(
    "G1_MODEL_DIR", "/Users/amar/SINGULANCE Proactive/mujoco_menagerie/unitree_g1"
)
GEN_DIR = os.path.join(HERE, "generated")
POSES_PATH = os.path.join(HERE, "guard_pose.json")
PROTECTED = ("torso_link", "pelvis", "waist_yaw_link", "waist_roll_link")
ARM_RE = re.compile(r"^(left|right)_(shoulder|elbow|wrist)")
FIST_R = 0.06


def build_model(pinned=False, gravity=True, name="g1_defense"):
    src = open(os.path.join(MODEL_DIR, "g1.xml"), encoding="utf-8").read()
    src = src.replace('meshdir="assets"', 'meshdir="%s"' % os.path.join(MODEL_DIR, "assets"), 1)
    g = "0 0 -9.81" if gravity else "0 0 0"
    src = src.replace('<option integrator="implicitfast"/>',
                      '<option integrator="implicitfast" gravity="%s"/>' % g, 1)
    if pinned:
        src = src.replace('<freejoint name="floating_base_joint"/>', "", 1)
        src = re.sub(r"<keyframe>.*?</keyframe>", "", src, flags=re.S)
    extra = (
        '<geom name="floor" type="plane" size="5 5 0.1" rgba="0.22 0.26 0.31 1" friction="1 0.005 0.0001"/>'
        '<light name="sun" pos="1 0 3.5" dir="0 0 -1" directional="true"/>'
        '<body name="fist" mocap="true" pos="1.2 0 1.1">'
        '<geom name="fist_geom" type="sphere" size="%g" rgba="0.95 0.35 0.2 0.30" contype="1" conaffinity="1" mass="1"/>'
        '</body>' % FIST_R
    )
    src = src.replace("<worldbody>", "<worldbody>" + extra, 1)
    if pinned:
        src = src.replace("</mujoco>", '  <equality><weld name="pelvis_pin" body1="pelvis"/></equality>\n</mujoco>')
    os.makedirs(GEN_DIR, exist_ok=True)
    path = os.path.join(GEN_DIR, "%s.xml" % name)
    open(path, "w", encoding="utf-8").write(src)
    return mujoco.MjModel.from_xml_path(path)


def minjerk(t, T):
    s = np.clip(t / T, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class G1:
    def __init__(self, pinned=False, gravity=True, name="g1_defense"):
        self.pinned = pinned
        self.m = build_model(pinned, gravity, name)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.act_q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.arm_act = {"left": [], "right": []}
        for a in range(m.nu):
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0]) or ""
            mm = ARM_RE.match(jn)
            if mm:
                self.arm_act[mm.group(1)].append(a)
        for s in self.arm_act:
            assert len(self.arm_act[s]) == 7, s
        self.fist_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fist")]
        self.fist_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fist_geom")
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.reset()

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        if not self.pinned:
            mujoco.mj_resetDataKeyframe(m, d, 0)  # the stock 'stand' keyframe
        mujoco.mj_forward(m, d)
        d.ctrl[:] = d.qpos[self.act_q]  # hold every joint where it starts
        if not self.pinned:
            d.ctrl[:] = m.key_ctrl[0]
        self.q_home = d.ctrl.copy()
        self.set_fist([1.5, 0.0, 1.1])

    def set_fist(self, p):
        self.d.mocap_pos[self.fist_mocap] = p

    def fist_pos(self):
        return self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "fist")].copy()

    def body_name(self, geom):
        return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[geom]) or ""

    def fist_contacts(self):
        """Names of robot bodies the fist is touching right now."""
        out = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.fist_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.fist_geom else c.geom1
                out.append(self.body_name(other))
        return out

    def classify(self, names):
        arm = any(ARM_RE.match(n) for n in names)
        body = any(n in PROTECTED for n in names)
        return arm, body

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)

    def tilt_deg(self):
        z = self.d.xmat[self.pelvis].reshape(3, 3)[2, 2]
        return float(np.degrees(np.arccos(np.clip(z, -1, 1))))

    def arm_self_contact(self):
        n = 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.fist_geom in (c.geom1, c.geom2):
                continue
            a, b = self.body_name(c.geom1), self.body_name(c.geom2)
            if (ARM_RE.match(a) is not None) != (ARM_RE.match(b) is not None):
                other = b if ARM_RE.match(a) else a
                if other not in ("", "world"):
                    n += 1
        return n

    def stiffen(self, factor=3.0):
        """Stopgap for the missing balance controller: stiffer position servos on legs and waist (arms untouched).
        Torque limits (ctrlrange/forcerange) still apply, so this cannot create unphysical force."""
        m = self.m
        arm = set(self.arm_act["left"]) | set(self.arm_act["right"])
        for a in range(m.nu):
            if a in arm:
                continue
            if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE:
                m.actuator_gainprm[a, 0] *= factor
                m.actuator_biasprm[a, 1] *= factor
                m.actuator_biasprm[a, 2] *= factor ** 0.5

    def init_balance(self, sign=1.0, kp=1.0, kd=0.1, ky=0.0):
        m = self.m
        self.bal = dict(sign=sign, kp=kp, kd=kd, ky=ky, prev=(0.0, 0.0))
        self.ank_p, self.ank_r = [], []
        for a in range(m.nu):
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0]) or ""
            if "ankle_pitch" in jn: self.ank_p.append(a)
            if "ankle_roll" in jn: self.ank_r.append(a)

    def balance(self, ctrl, dt):
        """Ankle strategy: push the ankles against the lean (pitch and roll) with PD feedback on the pelvis tilt."""
        b = self.bal
        R = self.d.xmat[self.pelvis].reshape(3, 3)
        pitch, roll = float(np.arcsin(np.clip(R[0, 2], -1, 1))), float(np.arcsin(np.clip(R[1, 2], -1, 1)))
        dp, dr = (pitch - b["prev"][0]) / dt, (roll - b["prev"][1]) / dt
        b["prev"] = (pitch, roll)
        out = ctrl.copy()
        for a in self.ank_p:
            out[a] += b["sign"] * (b["kp"] * pitch + b["kd"] * dp)
        for a in self.ank_r:
            out[a] -= b["sign"] * (b["ky"] * roll + b["kd"] * 0.5 * dr)
        return out

    # ---- guard (block) pose ------------------------------------------------
    def arm_q_idx(self, side):
        return self.act_q[self.arm_act[side]]

    def guard_targets(self):
        """Per-actuator control vector for the block pose (loaded from guard_pose.json)."""
        gp = json.load(open(POSES_PATH))
        ctrl = self.q_home.copy()
        for side in ("left", "right"):
            ctrl[self.arm_act[side]] = gp[side]
        return ctrl


def fk_arm(g, side, q7):
    """Forward kinematics only: wrist and elbow world positions for a 7-joint arm setting (no dynamics)."""
    d = mujoco.MjData(g.m)
    mujoco.mj_resetData(g.m, d)
    if not g.pinned:
        mujoco.mj_resetDataKeyframe(g.m, d, 0)
    d.qpos[g.arm_q_idx(side)] = q7
    mujoco.mj_forward(g.m, d)
    wrist = d.xpos[mujoco.mj_name2id(g.m, mujoco.mjtObj.mjOBJ_BODY, "%s_wrist_yaw_link" % side)].copy()
    elbow = d.xpos[mujoco.mj_name2id(g.m, mujoco.mjtObj.mjOBJ_BODY, "%s_elbow_link" % side)].copy()
    return wrist, elbow, d


def search_guard(g, side, seed=0, iters=4000, guard_off=(0.22, None, 0.30), elbow_off=(0.10, None, 0.10)):
    """Find joint angles that put the forearm in front of the face, away from the torso.
    Cost = distance of wrist to a guard point, plus penalties for contacts and leaving joint ranges."""
    rng = np.random.default_rng(seed)
    m = g.m
    jid = m.actuator_trnid[g.arm_act[side], 0]
    lo, hi = m.jnt_range[jid, 0] + 0.05, m.jnt_range[jid, 1] - 0.05
    d0 = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d0, 0) if not g.pinned else mujoco.mj_resetData(m, d0)
    mujoco.mj_forward(m, d0)
    torso = d0.xpos[g.torso].copy()
    y = 0.10 if side == "left" else -0.10
    gx, gy, gz = guard_off
    guard = torso + np.array([gx, y if gy is None else gy, gz])  # wrist target

    def cost(q):
        w, e, d = fk_arm(g, side, q)
        c = np.linalg.norm(w - guard)
        c += 0.5 * np.linalg.norm(e - (torso + np.array([elbow_off[0], 2.2 * y if elbow_off[1] is None else elbow_off[1], elbow_off[2]])))
        n = 0
        for i in range(d.ncon):
            c1 = d.contact[i]
            a, b = g.body_name(c1.geom1), g.body_name(c1.geom2)
            if (ARM_RE.match(a) is not None) != (ARM_RE.match(b) is not None):
                n += 1
        return c + 0.3 * n

    best = rng.uniform(lo, hi)
    bc = cost(best)
    step = 0.5
    for i in range(iters):
        cand = np.clip(best + rng.normal(0, step, 7), lo, hi)
        cc = cost(cand)
        if cc < bc:
            best, bc = cand, cc
        if i % 500 == 499:
            step *= 0.6
    return best, bc, guard


def make_guard_pose():
    g = G1(pinned=False, name="g1_pose_search")
    out = {}
    for side in ("left", "right"):
        bestq, bestc = None, 1e9
        for seed in range(4):
            q, c, guard = search_guard(g, side, seed=seed)
            if c < bestc:
                bestq, bestc = q, c
        out[side] = [round(float(v), 4) for v in bestq]
        w, e, _ = fk_arm(g, side, bestq)
        print(side, "cost %.4f" % bestc, "wrist", np.round(w, 3), "guard", np.round(guard, 3))
    # wave pose: right hand up beside the head, elbow out; the loop oscillates it
    bestq, bestc = None, 1e9
    for seed in range(4):
        q, c, guard = search_guard(g, "right", seed=seed, guard_off=(0.10, -0.28, 0.62), elbow_off=(0.05, -0.30, 0.30))
        if c < bestc:
            bestq, bestc = q, c
    out["wave_right"] = [round(float(v), 4) for v in bestq]
    w, e, _ = fk_arm(g, "right", bestq)
    print("wave_right cost %.4f" % bestc, "wrist", np.round(w, 3))
    json.dump(out, open(POSES_PATH, "w"), indent=1)
    print("wrote", POSES_PATH)


if __name__ == "__main__":
    make_guard_pose()


class MirrorIK:
    """Damped-least-squares IK: put the G1 elbow and wrist where the person's arm is (scaled to the G1's arm)."""

    def __init__(self, g, max_reach_frac=0.72):
        self.g = g
        self.max_reach_frac = max_reach_frac
        m = g.m
        self.scratch = mujoco.MjData(m)
        self.side = {}
        for side in ("left", "right"):
            jid = m.actuator_trnid[g.arm_act[side], 0]
            self.side[side] = {
                "jid": jid,
                "dof": m.jnt_dofadr[jid],
                "lo": m.jnt_range[jid, 0] + 0.03,
                "hi": m.jnt_range[jid, 1] - 0.03,
                "sh": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "%s_shoulder_pitch_link" % side),
                "el": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "%s_elbow_link" % side),
                "wr": mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "%s_wrist_yaw_link" % side),
                "q": g.d.qpos[g.arm_q_idx(side)].copy(),
            }
        d = g.d
        self.arm_len = {s: np.linalg.norm(d.xpos[v["el"]] - d.xpos[v["sh"]]) + np.linalg.norm(d.xpos[v["wr"]] - d.xpos[v["el"]])
                        for s, v in self.side.items()}

    def solve(self, side, el_vec, wr_vec, person_len, iters=8):
        """el_vec / wr_vec: person's elbow and wrist relative to its shoulder, already in the robot's sim frame."""
        g, m, S = self.g, self.g.m, self.side[side]
        sc = self.arm_len[side] / max(person_len, 1e-3)
        # stance limit: with no balance controller the G1 cannot hold its arm fully outstretched in front of it
        reach = np.linalg.norm(sc * wr_vec)
        cap = self.max_reach_frac * self.arm_len[side]
        if reach > cap:
            sc *= cap / reach
        sh0 = g.d.xpos[S["sh"]].copy()
        out = np.array([0.0, 1.0 if side == "left" else -1.0, 0.0])  # keep hands slightly off the hips (resting arms)
        tgt_el, tgt_wr = sh0 + sc * el_vec + 0.03 * out, sh0 + sc * wr_vec + 0.06 * out
        d2 = self.scratch
        d2.qpos[:] = g.d.qpos
        q = S["q"].copy()
        qidx = g.arm_q_idx(side)
        dof = np.array([m.jnt_dofadr[j] for j in S["jid"]])
        jp = np.zeros((3, m.nv))
        for _ in range(iters):
            d2.qpos[qidx] = q
            mujoco.mj_kinematics(m, d2)
            mujoco.mj_comPos(m, d2)
            e_el, e_wr = tgt_el - d2.xpos[S["el"]], tgt_wr - d2.xpos[S["wr"]]
            mujoco.mj_jacBody(m, d2, jp, None, S["wr"]); Jw = jp[:, dof].copy()
            mujoco.mj_jacBody(m, d2, jp, None, S["el"]); Je = jp[:, dof].copy()
            J = np.vstack([Jw, 0.5 * Je]); e = np.concatenate([e_wr, 0.5 * e_el])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), S["lo"], S["hi"])
        S["q"] = q
        return q

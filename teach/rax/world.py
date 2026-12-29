"""RAX-lite environment: the coding-agent view of the virtual sandbox.

Same layering as RAX's HumanoidArena backend (arXiv 2610.22496, github.com/robot-agent-exploration/rax): a FROZEN general whole-body controller (GEAR-SONIC)
sits under the agent; the agent never touches torques.  It sends semantic frames - 29 joint targets (hardware/URDF order, see JOINTS) + optional root orientation -
and gets back honest feedback (tracking error, tilt, fall).  Perception is proprioceptive (joints, pelvis attitude, FK of the wrists): no simulator ground truth.
`sensed="inekf"` runs the same stack through noisy delayed sensors + the contact-aided invariant EKF (robust.py).
"""
import numpy as np, mujoco
from teach.pm_tracker import DEFAULT, DT
from teach.robust_sonic import RobustSonic
from teach.sonic import M2I

JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll", "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
          "right_ankle_pitch", "right_ankle_roll", "waist_yaw", "waist_roll", "waist_pitch", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
          "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw", "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
          "right_wrist_pitch", "right_wrist_yaw"]
ARM = {"left": list(range(15, 22)), "right": list(range(22, 29))}
WAIST = [12, 13, 14]


def minjerk(a, b, n):
    s = np.linspace(0, 1, n)[:, None]; s = 10 * s**3 - 15 * s**4 + 6 * s**5; return a + (b - a) * s


class RaxEnv:
    def __init__(self, sensed="oracle", seed=0, settle_s=1.0):
        self.sensed, self.seed = sensed, seed
        self.sim = RobustSonic(sensed, seed=seed)
        self.m, self.d = self.sim.m, self.sim.d
        self.scr = mujoco.MjData(self.m); self.fell = False; self.t = 0.0; self.log = []; self.trace = []
        self.reset(settle_s)

    # ------------------------------------------------------------------------------------------ lifecycle
    def reset(self, settle_s=1.0):
        self.sim.reset(DEFAULT); self.sim.t_push = None; self.fell = False; self.t = 0.0; self.log = []; self.trace = []; self.q_cmd = DEFAULT.copy(); self.rq = np.array([1.0, 0, 0, 0])
        self.step(np.tile(DEFAULT, (int(settle_s / DT), 1)))
        return self.observe()

    # ------------------------------------------------------------------------------------------ perception (proprioceptive only)
    def wrist(self, side, q=None):
        """wrist (yaw link) position in the pelvis frame for joint vector q (default: current state)."""
        q = self.d.qpos[7:] if q is None else q
        self.scr.qpos[:] = 0; self.scr.qpos[3] = 1.0; self.scr.qpos[7:] = q; mujoco.mj_kinematics(self.m, self.scr)
        pb = self.m.body("pelvis").id; wb = self.m.body(f"{side}_wrist_yaw_link").id
        return (self.scr.xmat[pb].reshape(3, 3).T @ (self.scr.xpos[wb] - self.scr.xpos[pb])).copy()

    def observe(self):
        d = self.d; Rb = d.xmat[self.sim.pelvis].reshape(3, 3); tilt = float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))
        q = d.qpos[7:]
        return dict(t=round(self.t, 2), fell=self.fell, tilt_deg=round(tilt, 1), pelvis_height=round(float(d.xpos[self.sim.pelvis][2]), 3),
                    joints={n: round(float(v), 3) for n, v in zip(JOINTS, q)}, left_wrist_in_pelvis=self.wrist("left").round(3).tolist(),
                    right_wrist_in_pelvis=self.wrist("right").round(3).tolist())

    # ------------------------------------------------------------------------------------------ action
    def step(self, frames, root_quat=None):
        """frames: (n,29) joint targets in hardware order at 50 Hz (n up to 100).  Returns feedback."""
        F = np.asarray(frames, np.float64).reshape(-1, 29); n = len(F)
        lead = np.vstack([self.q_cmd[None], F, np.tile(F[-1], (10, 1))])          # held tail so the 10-frame lookahead never runs off the chunk
        vel = np.gradient(lead, DT, axis=0); vel[-10:] = 0
        pos, v = lead[:, M2I], vel[:, M2I]; rq = np.tile(self.rq if root_quat is None else np.asarray(root_quat, float), (len(lead), 1))
        err, tilt, zs = [], 0.0, []
        for k in range(1, n + 1):
            if self.fell: break
            self.sim.step(pos, v, rq, k)
            d = self.d; Rb = d.xmat[self.sim.pelvis].reshape(3, 3); tl = float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))
            tilt = max(tilt, tl); zs.append(d.xpos[self.sim.pelvis][2]); err.append(np.degrees(np.abs(d.qpos[7:] - lead[k]).mean())); self.t += DT
            self.trace.append(dict(t=self.t, tilt=tl, z=float(d.xpos[self.sim.pelvis][2]), lw=self.wrist("left"), rw=self.wrist("right"), q=d.qpos[7:].copy()))
            if d.xpos[self.sim.pelvis][2] < 0.35 or tl > 60: self.fell = True
        self.q_cmd = F[-1].copy()
        fb = dict(frames_run=len(err), mean_joint_err_deg=round(float(np.mean(err)), 2) if err else None, max_tilt_deg=round(tilt, 1), min_pelvis_height=round(float(min(zs)), 3) if zs else None, fell=self.fell)
        self.log.append(fb); return fb

    def move_to(self, q_target, seconds=1.0):
        """smooth joint-space move from the last command to q_target (29,), in chunks of <=100 frames."""
        n = max(2, int(seconds / DT)); traj = minjerk(self.q_cmd, np.asarray(q_target, float), n); fb = None
        for i in range(0, n, 100): fb = self.step(traj[i:i + 100])
        return fb

    def reach(self, side, xyz, seconds=1.5, use_waist=False, iters=60):
        """damped-least-squares IK so the wrist (yaw link) reaches xyz in the PELVIS frame; solves arm (+waist) joints, returns feedback + the residual."""
        m, s = self.m, self.scr; q = self.q_cmd.copy(); idx = ARM[side][:4] + ([12, 14] if use_waist else [])
        wb = m.body(f"{side}_wrist_yaw_link").id; pb = m.body("pelvis").id; tgt = np.asarray(xyz, float)
        lo = np.array([m.jnt_range[m.joint(f"{JOINTS[i]}_joint").id][0] for i in idx]) + 0.02; hi = np.array([m.jnt_range[m.joint(f"{JOINTS[i]}_joint").id][1] for i in idx]) - 0.02
        for _ in range(iters):
            s.qpos[:] = 0; s.qpos[3] = 1.0; s.qpos[7:] = q; mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s)
            e = tgt - self.wrist(side, q)
            if np.linalg.norm(e) < 2e-3: break
            Jp = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, s, Jp, None, wb); R = s.xmat[pb].reshape(3, 3).T
            J = (R @ Jp)[:, [6 + i for i in idx]]; dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e)
            q[idx] = np.clip(q[idx] + np.clip(dq, -0.2, 0.2), lo, hi)
        res = float(np.linalg.norm(tgt - self.wrist(side, q))); fb = self.move_to(q, seconds); fb["ik_residual_m"] = round(res, 4); return fb

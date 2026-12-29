"""Menagerie 29-DOF G1 (arms, waist, gravity, contacts) whose 12 leg joints are driven by Unitree's pretrained policy.
Arms/waist keep their own servo targets (blocks, mirroring, ...). The policy never sees the arms: it only feels them
through the pelvis motion, which is exactly what we are testing."""
import mujoco
import numpy as np
from g1_defense import G1
from unitree_policy import LegPolicy, KP, KD, DEFAULT, LEG_JOINTS, DECIM


class PolicyG1(G1):
    def __init__(self, name="g1_policy"):
        super().__init__(pinned=False, name=name)
        m = self.m
        self.leg_act = []
        for jn in LEG_JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            a = int(np.where(m.actuator_trnid[:, 0] == jid)[0][0])
            self.leg_act.append(a)
        self.leg_act = np.array(self.leg_act)
        self.leg_q = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in LEG_JOINTS])
        self.leg_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in LEG_JOINTS])
        for i, a in enumerate(self.leg_act):  # make the leg servos the same PD law Unitree trained with: tau = kp (target - q) - kd dq
            assert m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a, :] = 0; m.actuator_gainprm[a, 0] = KP[i]
            m.actuator_biasprm[a, :] = 0; m.actuator_biasprm[a, 1] = -KP[i]; m.actuator_biasprm[a, 2] = -KD[i]
        self.pol = LegPolicy()
        self.k = 0
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self, "pol"):
            self.d.qpos[self.leg_q] = DEFAULT
            mujoco.mj_forward(self.m, self.d)
            self.d.ctrl[self.leg_act] = DEFAULT
            self.q_home = self.d.ctrl.copy()
            self.pol.reset(); self.pol.cmd[:] = 0; self.k = 0

    def step_policy(self, n=1):
        """Advance n physics steps (2 ms) with the leg policy running at 50 Hz; non-leg ctrl stays whatever the caller set."""
        d = self.d
        for _ in range(n):
            d.ctrl[self.leg_act] = self.pol.target
            mujoco.mj_step(self.m, d)
            self.k += 1
            if self.k % DECIM == 0:
                self.pol.update(d.qpos[self.leg_q].astype(np.float32), d.qvel[self.leg_v].astype(np.float32),
                                d.qpos[3:7], d.qvel[3:6].astype(np.float32), self.k * self.m.opt.timestep)

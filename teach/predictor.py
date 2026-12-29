"""Delay compensation for the sensed stack, no training.  The estimator describes the robot as it was tau seconds ago (sensing latency); the policy needs it as it is now.

  kin    joints q + dq*tau, pelvis attitude turned by gyro*tau; rates held
  model  forward model: a nominal MuJoCo copy starts from the delayed estimate and replays the PD targets that were actually commanded during the last tau seconds
Uses only estimated state, our own past commands and the nominal model (never the plant's state).  Unknown pushes are not in the model."""
import numpy as np, mujoco
from teach.pm_tracker import XML, DT, SUB
from teach.robust import qmul, qexp


class DelayPredictor:
    def __init__(self, model, foot_geoms, kind="model"):
        self.kind = kind; self.depth = 0.004; self.keep_vel = True; self.m = model; self.d = mujoco.MjData(model); self.h = model.opt.timestep; self.fg = np.array(sorted(foot_geoms)); self.reset()

    def reset(self): self.cmd = []                       # past (target, kp, kd), one per 20 ms control step, oldest first

    def sent(self, tgt, kp, kd): self.cmd = (self.cmd + [(tgt.copy(), kp.copy(), kd.copy())])[-8:]

    def __call__(self, tau, q, dq, quat, gyro, vel, contact):
        """delayed hardware-order joints, pelvis quaternion (wxyz), pelvis-frame gyro, world velocity, contact flags -> the same quantities tau seconds later."""
        if tau <= 0 or not self.cmd: return q, dq, quat, gyro
        if self.kind == "kin": return q + dq * tau, dq, qmul(quat, qexp(gyro * tau)), gyro
        m, d = self.m, self.d; d.qpos[:3] = 0; d.qpos[3:7] = quat; d.qpos[7:] = q; mujoco.mj_kinematics(m, d)
        low = (d.geom_xpos[self.fg, 2] - m.geom_rbound[self.fg]).min()      # estimated height drifts by more than the contact depth, so stand the lowest foot point on the floor
        # 4 mm start depth: deep enough that all corners of the stance foot touch (else the copy rocks on one corner); tuned in teach/pred_contact.py
        d.qpos[2] = -low + (-self.depth if any(contact) else 0.005); d.qvel[:3] = vel if self.keep_vel else 0; d.qvel[3:6] = gyro; d.qvel[6:] = dq; d.qacc_warmstart[:] = 0; d.xfrc_applied[:] = 0
        n = int(round(tau / self.h)); cur = None
        for i in range(n, 0, -1):                        # i substeps before now -> the command issued ceil(i / SUB) control steps ago
            j = max(-((i + SUB - 1) // SUB), -len(self.cmd))
            if j != cur:
                cur = j; tgt, kp, kd = self.cmd[j]; m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp; m.actuator_biasprm[:, 2] = -kd; d.ctrl[:] = tgt
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or np.abs(d.qvel).max() > 100: return q + dq * tau, dq, qmul(quat, qexp(gyro * tau)), gyro
        return d.qpos[7:].copy(), d.qvel[6:].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy()

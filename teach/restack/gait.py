"""Steps for the frozen SONIC controller: joint references of a flat-footed walk at any (forward, left, turn) speed, made with the robot's own leg geometry.  No training."""
import numpy as np, mujoco
from teach.pm_tracker import DEFAULT, DT
LEG = {"left": list(range(0, 6)), "right": list(range(6, 12))}; PERIOD = .9; SWING = .42; LIFT = .07


class Gait:
    def __init__(self, env):
        self.e = env; m = env.m; self.f = {s: m.body(s + "_ankle_roll_link").id for s in LEG}; s = env._fk(DEFAULT); self.p0 = {k: s.xpos[b].copy() for k, b in self.f.items()}; self.R0 = {k: s.xmat[b].reshape(3, 3).copy() for k, b in self.f.items()}; self.reset()

    def reset(self): self.ph = 0.; self.amp = 0.; self.v = np.zeros(3); self.q = DEFAULT[:12].copy()

    def leg(self, side, p, yaw):
        e = self.e; m = e.m; ix = LEG[side]; q = np.array(e.q_cmd); q[:12] = self.q; c, s = np.cos(yaw), np.sin(yaw); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.R0[side]
        for _ in range(4):
            d = e._fk(q); X = d.xmat[self.f[side]].reshape(3, 3); r = .5 * sum(np.cross(X[:, i], R[:, i]) for i in range(3)); err = np.concatenate([p - d.xpos[self.f[side]], .2 * r]); Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, Jp, Jr, self.f[side]); J = np.vstack([Jp[:, e.va[ix]], .2 * Jr[:, e.va[ix]]])
            q[ix] = np.clip(q[ix] + J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err), e.lo[ix] + .02, e.hi[ix] - .02)
            if np.abs(err).max() < 5e-4: break
        self.q[ix] = q[ix]

    def tick(self, v, walk=True):
        """one 50 Hz tick at speed v = (forward m/s, left m/s, turn rad/s); returns the 12 leg joints"""
        self.v += np.clip(np.asarray(v, float) - self.v, -.02, .02); self.amp = float(np.clip(self.amp + (.04 if walk else -.04), 0, 1))
        if self.amp == 0: self.ph = 0.
        else: self.ph = (self.ph + DT / PERIOD) % 1.
        for k, side in enumerate(LEG):
            f = (self.ph + .5 * k) % 1.; T = PERIOD * (1 - SWING)
            if f < SWING: a = f / SWING; s = -.5 + (10 * a ** 3 - 15 * a ** 4 + 6 * a ** 5); z = LIFT * np.sin(np.pi * a) ** 2      # in the air: from behind to ahead
            else: s = .5 - (f - SWING) / (1 - SWING); z = 0.                                                          # on the floor: carried back under the body
            yaw = self.v[2] * T * s; c, n = np.cos(yaw), np.sin(yaw); p = self.p0[side]; self.leg(side, np.array([c * p[0] - n * p[1] + self.v[0] * T * s, n * p[0] + c * p[1] + self.v[1] * T * s, p[2] + self.amp * z]), yaw)
        return self.q.copy()

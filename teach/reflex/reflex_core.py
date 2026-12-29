"""A grip reflex below the skill: 500 Hz, no learning, no model calls, the skill's code is untouched.
It feels only what the Dex3 hand reports (finger angles and motor torques, both noisy and late) and the closure the skill is asking for.  It never sees the ball.
  squeeze : fingertips being pushed open while the skill holds still = the load is creeping out -> close further until it stops (never beyond `extra`)
  balance : one finger carries the load and the other goes slack = the ball is sliding sideways -> turn the thumb to stay opposite the ball
Both let go as soon as the skill opens the hand."""
import numpy as np, mujoco
from teach.pm_tracker import SUB
from teach.rax_pick.env import CLOSED
EVERY = 2      # physics steps (1 ms each) per reflex step: 500 Hz
DTR = EVERY / 1000.
BASE = dict(squeeze=0., own=0., balance=0., dead=.012, extra=.20, up=.6, turn=.35, delay_ms=4, noise=1.)      # squeeze: closure per second per rad of opening; balance: rad of thumb turn at full imbalance; own: fingertip bend expected per unit of the reflex's own squeeze (so its own motion does not hide the creep)
SETTINGS = dict(off=None, sq=dict(squeeze=12.), bal=dict(balance=.3), both=dict(squeeze=12., balance=.3), own5=dict(squeeze=12., own=.5), fast5=dict(squeeze=25., own=.5), own8=dict(squeeze=12., own=.8), opp=dict(squeeze=12., own=.5, balance=-.2))
SIGN = {s: np.sign(CLOSED[s]) for s in ("left", "right")}      # makes "closing" positive


class Grip:
    """one hand.  q, tau: 7 motor angles and torques (thumb 0-2, index 0-1, middle 0-1); returns extra closure and thumb turn"""
    def __init__(self, side, cfg): self.s = SIGN[side]; self.c = {**BASE, **cfg}; self.log = dict(squeezed=0., turned=0., fired=0); self.f = None; self.last = None; self.release()
    def release(self): self.g = 0.; self.turn = 0.; self.ref = None; self.still = 0.

    def step(self, h, q, tau):
        c = self.c; x = np.concatenate([q * self.s, tau * self.s]); self.f = x if self.f is None else self.f + (DTR / .015) * (x - self.f)      # 15 ms smoothing
        same = self.last is not None and abs(h - self.last) < 1e-6; opening = self.last is not None and h < self.last - 1e-6; self.last = h
        if h < .5 or opening: self.release(); return 0., 0.
        self.still = self.still + DTR if same else 0.; f, t = self.f[:7], self.f[7:]
        thumb, ix, mid = t[1] + t[2], max(t[3] + t[4], 0.), max(t[5] + t[6], 0.)
        if thumb < .25 or ix + mid < .25: return self.g, self.turn      # not holding anything
        a = (ix - mid) / (ix + mid); want = float(np.clip(-c["balance"] * a, -c["turn"], c["turn"])); self.turn += float(np.clip(want - self.turn, -3 * DTR, 3 * DTR))      # at most 3 rad/s
        tip = float((ix * f[4] + mid * f[6]) / (ix + mid))      # how far the loaded fingertips are bent
        if self.still > .12:
            self.ref = tip if self.ref is None else max(self.ref, tip); slip = self.ref - tip - c["dead"]
            if slip > 0 and c["squeeze"]: self.log["fired"] += int(self.g == 0); g0 = self.g; self.g = min(g0 + min(c["squeeze"] * slip, c["up"]) * DTR, c["extra"]); self.ref += c["own"] * (self.g - g0)
        self.log["squeezed"] = max(self.log["squeezed"], self.g); self.log["turned"] = max(self.log["turned"], abs(self.turn)); return self.g, self.turn


class Reflex:
    def __init__(self, e, cfg):
        self.e = e; self.c = {**BASE, **cfg}; self.h = [Grip(s, cfg) for s in ("left", "right")]; self.rng = np.random.default_rng(12345); self.buf = []; self.n = max(0, int(round(self.c["delay_ms"] / 1000 / DTR)))      # own random stream: the rest of the simulation stays as it was

    def step(self):
        e, d, k = self.e, self.e.d, self.c["noise"]; self.buf.append((d.qpos[e.hq] + self.rng.normal(0, .003 * k, 14), d.actuator_force[e.ha] + self.rng.normal(0, .02 * k, 14)))
        if len(self.buf) <= self.n: return
        q, t = self.buf.pop(0)
        for i, (s, G) in enumerate(zip(("left", "right"), self.h)):
            j = slice(7 * i, 7 * i + 7); g, turn = G.step(float(e.h_cmd[i]), q[j], t[j]); u = min(1., e.h_cmd[i] + g) * CLOSED[s]; u[0] += turn; d.ctrl[e.ha[j]] = u

    def stats(self): return {s: {k: round(float(v), 3) for k, v in G.log.items()} for s, G in zip(("left", "right"), self.h)}


def install(e, cfg, trace=False):
    """put the reflex under the simulator's 50 Hz tick; cfg None and no trace = the simulator exactly as before"""
    if trace: e.trace = []; e.touch_geoms = {g: e.m.body(e.m.geom_bodyid[g]).name for g in range(e.m.ngeom)}; e.palm = {s: e.m.body(s + "_wrist_yaw_link").id for s in ("left", "right")}
    R = Reflex(e, cfg) if cfg else None
    if R is None and not trace: return None

    def physics():
        for _ in range(SUB // EVERY):
            if R: R.step()
            mujoco.mj_step(e.m, e.d, EVERY)
            if trace and max(e.h_cmd) > .29: record(e)
    e._physics = physics; return R


def record(e):
    """truth for analysis only, never given to the reflex"""
    d, m = e.d, e.m; k = int(np.argmax(e.h_cmd)); s = ("left", "right")[k]; i = slice(7 * k, 7 * k + 7); b = e.palm[s]; X = d.xmat[b].reshape(3, 3); rel = X.T @ (d.xpos[e.ball] - d.xpos[b]); F = np.zeros(5); g = m.geom("ball").id; w = np.zeros(6)
    for c in range(d.ncon):
        C = d.contact[c]
        if g in (C.geom1, C.geom2):
            o = e.touch_geoms[C.geom2 if C.geom1 == g else C.geom1]; mujoco.mj_contactForce(m, d, c, w); F[0 if "thumb" in o else 1 if "index" in o else 2 if "middle" in o else 4 if "table" in o else 3] += w[0]
    e.trace.append([d.time, k, e.h_cmd[k], *d.qpos[e.hq][i], *d.actuator_force[e.ha][i], *d.qvel[e.hv][i], *rel, *F, d.xpos[e.ball][2] - e.table_h])

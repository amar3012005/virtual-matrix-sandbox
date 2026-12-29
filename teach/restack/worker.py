"""The G1 in the restacking room, under the frozen SONIC controller: one 50 Hz stream of references (legs from Gait, waist and arms from here, facing), so it can walk, stop, reach and grip without a break.
Where it is on the floor: stands in for a room tracking system (true place + 1 cm / 0.6 deg noise).  Everything else it reads are its own sensors."""
import numpy as np, mujoco
from teach.pm_tracker import DEFAULT, DT
from teach.sonic import M2I
from teach.rax_pick.env import PickEnv, CLOSED
from teach.live.publish import Live
from teach.restack import room as R, gait as GG
from teach.restack.gait import Gait
GG.PERIOD, GG.LIFT = 1.1, .09; AHEAD = 11
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


class Worker(PickEnv):
    def __init__(self, seed=0): super().__init__(seed, R.build()); self.gait = Gait(self); self.pid = [self.m.body(n).id for n in R.PARTS]; self.pqa = [self.m.joint(j).qposadr[0] for j in R.JOINT]

    def reset(self, seed, label="restacking", limit_s=600, publish=True):
        m, d = self.m, self.d; self.rng = np.random.default_rng([seed, 1]); mujoco.mj_resetData(m, d); self._sonic_reset(); self.L = R.layout(seed); self.b13 = np.zeros(13); self.bow_goal = np.zeros(13); self.bow_rate = .8; R.dress(m, self.L); R.stock(m, d.qpos, self.L)
        d.qpos[3] = 1.; d.qpos[self.qa] = DEFAULT; mujoco.mj_kinematics(m, d); d.qpos[2] += .005 - min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in self.feet); mujoco.mj_forward(m, d)
        self.q_cmd = DEFAULT.copy(); self.gait.reset(); self.steps = 0; self.limit = int(limit_s / DT); self.fell = False; self.lean = 0.; self.imu_bias = np.radians(self.rng.normal(0, .3, 3)); self.up = DEFAULT[12:].copy(); self.up_goal = self.up.copy(); self.up_rate = 1.2; self.h = np.zeros(2); self.h_goal = np.zeros(2); self.v = np.zeros(3); self.walk = False; self.yaw = 0.
        self.live = Live("restack", label, m.nq, seed=int(seed)) if publish else None; self.Q = [np.concatenate([DEFAULT, [0, 0, 0, 0]])] * (AHEAD + 1); self.run(1.)

    # ---------------------------------------------------------------- one tick
    def tick(self):
        if self.fell or self.steps >= self.limit: raise RuntimeError("fell" if self.fell else "out of time")
        m, d = self.m, self.d; self.up += np.clip(self.up_goal - self.up, -self.up_rate * DT, self.up_rate * DT); self.h += np.clip(self.h_goal - self.h, -2. * DT, 2. * DT); legs = self.gait.tick(self.v, self.walk); self.yaw += self.gait.v[2] * DT; r = self.bow_goal - self.b13; self.b13 += r * min(1., self.bow_rate * DT / max(np.abs(r).max(), 1e-9))          # bow: 12 leg joints and the pelvis pitch, on top of standing
        self.Q = self.Q[1:] + [np.concatenate([legs + self.b13[:12], self.up, self.h, [self.yaw, self.b13[12]]])]; A = np.array(self.Q); V = np.gradient(A[:, :29], DT, axis=0)[1:]; A = A[1:]; y = A[:, 31] / 2; b = A[:, 32] / 2; rq = np.stack([np.cos(y) * np.cos(b), -np.sin(y) * np.sin(b), np.cos(y) * np.sin(b), np.sin(y) * np.cos(b)], 1)
        tgt, kp, kd = self._sonic_act(A[:, :29][:, M2I], V[:, M2I], rq, 0, self.encoders(), d.qvel[self.va] + self.rng.normal(0, .05, 29), d.qvel[3:6] + self.rng.normal(0, .01, 3), self.quat())
        k = min(1., np.abs(self.b13).max() / 1.5); tgt = np.array(tgt, float); tgt[22:29] = (1 - k) * tgt[22:29] + k * self.up[10:]          # bent down I steer the right arm myself, the balance controller has the rest
        m.actuator_gainprm[self.act, 0] = kp; m.actuator_biasprm[self.act, 1] = -kp; m.actuator_biasprm[self.act, 2] = -kd; d.ctrl[self.act] = tgt; d.ctrl[self.ha] = np.concatenate([A[0, 29] * CLOSED["left"], A[0, 30] * CLOSED["right"]])
        self._physics(); self.track(); self.steps += 1; self.q_cmd = A[0, :29].copy(); t = self.tilt(); self.lean = max(self.lean, t); self.fell = bool(d.xpos[self.pel][2] < .45 or t > 60)
        if self.live and self.steps % 2 == 0: self.live.add(self.steps * DT, d.qpos, 0, self.fell)

    def run(self, s):
        for _ in range(int(round(s / DT))): self.tick()

    # ---------------------------------------------------------------- place on the floor
    def place(self):
        q = self.d.qpos; y = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2)); return np.array([*(q[:2] + self.rng.normal(0, .01, 2)), y + self.rng.normal(0, .01)])

    def track(self): p = self.place(); self.est = p if getattr(self, "est", None) is None else np.array([*(self.est[:2] * .8 + p[:2] * .2), self.est[2] + .3 * wrap(p[2] - self.est[2])]); return self.est

    def turn(self, yaw, tol=.06, limit=12):
        """step on the spot until it faces yaw"""
        self.walk = True; ok = 0; self.est = None
        for _ in range(int(limit / DT)):
            e = wrap(yaw - self.track()[2]); self.v = np.array([0, 0, np.clip(1.6 * e, -.7, .7)]); self.tick()
            if self.lost(): return False
            ok = ok + 1 if abs(e) < tol else 0
            if ok > 10: return True
        return False

    def line(self, x, y, yaw, tol=.025, limit=20, fast=.4):
        """walk forward along the line through (x, y) with heading yaw, and stop at (x, y)"""
        self.walk = True; self.est = None; u = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-u[1], u[0]]); far_arm = bool(getattr(self, "raised", False)); least = .30 if far_arm else .06; mark = None          # arm raised in front of me: I hardly roll on, so I keep a real step until I am there
        for k in range(int(limit / DT)):
            p = self.track(); r = np.array([x, y]) - p[:2]; left, side = r @ u, r @ n; aim = yaw + np.clip(1.8 * side, -.45, .45) * min(1, max(0, left) / .15); self.v = np.array([np.clip(1.2 * left, least, max(fast, least)), 0, np.clip(1.6 * wrap(aim - p[2]), -.6, .6)]); self.tick()
            if self.lost(): return False
            if left < tol + (.035 if least > .2 else 0): return True          # pushed: I roll on a little
            if k % 40 == 0:                                              # my legs ignore very slow steps: when I feel that I stand still short of the place, I ask for more
                if mark is not None and mark - left < .02 and left < .35: least = min(.52, max(.2, least + .06))
                mark = left
        return False

    COAST = (.06, .06)                                                   # the balance controller ignores step speeds under about .2 m/s (forward), .3 (back) and .25 (sideways), so I never ask for less; this far I still roll on
    WALL = 1.28                                                          # my hips stay this far from the middle line unless the goal itself is closer to a rack

    def bend_path(self, p, goal, avoid, lim):
        """next point to head for: the goal, or a point beside the first thing in the way"""
        r = goal - p; L = float(np.hypot(*r)); near = None
        if L < .05: return goal
        u = r / L; n = np.array([-u[1], u[0]])
        for x, y, rad in avoid:
            o = np.array([x, y]) - p; t = float(o @ u); s = float(o @ n)
            if np.hypot(*(goal - [x, y])) < rad: rad = max(.3, float(np.hypot(*(goal - [x, y]))) - .02)          # I want to stand close to it: only as wide a berth as the goal leaves
            if 0 < t < L and abs(s) < rad and (near is None or t < near[0]): near = (t, s, np.array([x, y]), rad)
        if near is None: return goal
        t, s, o, rad = near; side = getattr(self, "side", 0)
        if side == 0:
            side = -1. if s > 0 else 1.
            if abs((o + side * n * (rad + .1))[1]) > lim: side = -side
            self.side = side
        gap = p - o; d = float(np.hypot(*gap))
        return p + .4 * (gap / max(d, .01) + side * n) if d < .85 * rad else o + side * n * (rad + .1)          # too close to it already: first away from it

    def go(self, x, y, yaw, avoid=(), fast=.4, tol=.036, limit=40, rack=True):
        """the walking reflex: get to (x, y) facing yaw, around whatever is in the way, and stand still there.  Far away I walk facing where I go, close by I step forward, back or sideways"""
        if np.hypot(*(np.array([x, y]) - self.place()[:2])) > .15: self.step_back()
        if rack and abs(y) > 1. and np.sin(yaw) * y > 0: return self.dock(x, y, yaw, avoid, tol)
        goal = np.array([x, y], float); self.walk = True; self.est = None; self.side = 0; end = self.steps + int(limit / DT); lim = max(self.WALL, abs(y) + .02); on = np.zeros(2); push = np.ones(2); since = np.zeros(2, int); mark = np.zeros(2); ok = 0; tries = 0; fine = 0; far = np.hypot(*(goal - self.place()[:2])) > .55
        while self.steps < end:
            p = self.track(); r = goal - p[:2]; L = float(np.hypot(*r)); far = L > (.45 if far else .65); q = self.bend_path(p[:2], goal, avoid, lim) if L > .25 else goal; far = far or q is not goal; way = q - p[:2]; c, s = np.cos(p[2]), np.sin(p[2])
            if far:
                e = wrap(np.arctan2(way[1], way[0]) - p[2]); self.v = np.array([fast * max(0., 1 - abs(e) / .6), 0, np.clip(1.6 * e, -.7, .7)]); on[:] = 0
            else:
                e = wrap(yaw - p[2]); b = np.array([c * way[0] + s * way[1], -s * way[0] + c * way[1]]); turn = abs(e) > .5
                for i in (0, 1):                                         # start a step when I am clearly off, stop it just before I am there
                    if on[i] and b[i] * on[i] < self.COAST[i] * push[i] ** 1.5 + (.02 if fast < .4 and i == 0 and on[i] > 0 else 0): on[i] = 0
                    elif not on[i] and abs(b[i]) > (.035 if L < .3 else .02) and not turn: on[i] = np.sign(b[i])
                if turn: on[:] = 0
                for i in (0, 1):                                         # my legs do not follow: ask for more, bit by bit, until I feel myself move
                    if on[i] == 0: push[i] = 1.; since[i] = 0; mark[i] = b[i]
                    else:
                        since[i] += 1
                        if since[i] % 40 == 0:
                            if since[i] > 40 and abs(b[i] - mark[i]) < .03: push[i] = min(1.8, push[i] + .2)
                            mark[i] = b[i]
                self.v = np.array([{1: np.clip(1.2 * b[0], .26 * push[0], max(fast, .26 * push[0])), -1: -.35 * push[0], 0: 0.}[int(on[0])], .28 * push[1] * on[1], np.clip(1.6 * e, -.7, .7)])
            self.tick()
            if self.lost(): return False
            fine += not far; ease = tol + .004 * max(0., fine * DT - 3)          # the longer I shuffle, the less I insist: up to 6 cm
            ok = ok + 1 if L < min(ease, .06) and abs(e) < .06 and not far else 0
            if ok > 8:
                self.stand(.6); self.est = None; p = np.mean([self.place() for _ in range(20)], 0); tries += 1
                if tries > 2 or (np.hypot(*(goal - p[:2])) < max(1.25 * tol, min(ease, .06)) and abs(wrap(yaw - p[2])) < .09): return True
                self.walk = True; ok = 0
        self.stand(); return False

    def step_back(self, clear=.98, limit=9):
        """close to a rack and facing it: straight back first, so that no arm hooks onto it when I turn"""
        p = self.place(); s = np.sign(p[1]); yaw = s * np.pi / 2
        if abs(p[1]) < 1.08 or np.sin(p[2]) * s < .3: return
        self.walk = True; self.est = None; push = .35; last = abs(p[1])
        for k in range(int(limit / DT)):
            p = self.track(); self.v = np.array([-push, 0, np.clip(1.6 * wrap(yaw - p[2]), -.5, .5)]); self.tick()
            if abs(p[1]) < clear or self.lost(): break
            if k % 40 == 39: push = min(.6, push + .06) if last - abs(p[1]) < .03 else push; last = abs(p[1])
        self.v = np.zeros(3)

    def side_step(self, goal, yaw, limit=6):
        """a short step to the left or right, to stand straight in front of the place"""
        n = np.array([-np.sin(yaw), np.cos(yaw)]); off = (goal - np.mean([self.place() for _ in range(20)], 0)[:2]) @ n
        if not .05 < abs(off) < .3: return
        s = np.sign(off); self.walk = True; self.est = None; push = .28; last = abs(off)
        for k in range(int(limit / DT)):
            p = self.track(); left = (goal - p[:2]) @ n * s; self.v = np.array([0., s * push, np.clip(1.6 * wrap(yaw - p[2]), -.5, .5)]); self.tick()
            if left < .055 or self.lost(): break
            if k % 40 == 39: push = min(.45, push + .05) if k > 40 and last - left < .03 else push; last = left
        self.stand()

    def dock(self, x, y, yaw, avoid=(), tol=.05):
        """walk up to a rack: line up 75 cm in front of it, then one straight walk that stops in time.  Better a little short than over the shelf"""
        u = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-u[1], u[0]]); goal = np.array([x, y], float); held = bool(getattr(self, "guard", False)); on, side = ((.03, .065) if getattr(self, "raised", False) else (.075, .03)) if held else (-.003, 0.)      # with a part in front of me I roll on further and drift to my left
        for k in range(3):
            p = np.mean([self.place() for _ in range(20)], 0); r = goal - p[:2]; ahead, off = r @ u, r @ n; self.est = None
            high = held and getattr(self, "raised", False); self.docks = getattr(self, "docks", [])[-20:] + [(k, round(float(ahead), 3), round(float(off), 3), round(float(wrap(yaw - p[2])), 3))]
            if k and abs(ahead) < (.10 if high else .075) and abs(off) < (.09 if high else .07) and abs(wrap(yaw - p[2])) < (.24 if high else .09): return True      # arm raised: it makes up for the rest, a whole new approach costs 20 s
            if ahead < .45 or abs(off) > .30 * ahead:                    # no room for a straight walk from here
                self.step_back(); p = self.place(); a = goal - .75 * u; h = np.arctan2(*(a - p[:2])[::-1])
                if np.hypot(*(a - p[:2])) > .12:
                    self.turn(h, .12)
                    if self.lost() or (not self.line(*a, h, .06) and self.lost()): return False
            self.turn(yaw)
            if self.lost(): return False
            if not self.line(*(goal - on * u - side * n), yaw, limit=12) and self.lost(): return False
            self.stand(); self.side_step(goal, yaw)
        p = np.mean([self.place() for _ in range(20)], 0); return bool(np.hypot(*(goal - p[:2])) < .08)

    def lost(self):
        """while I carry something: did my fingers stop feeling it for 0.2 s?"""
        if not getattr(self, "guard", False): self.empty = 0; return False
        self.empty = self.empty + 1 if self.torque().sum() < .9 else 0; return self.empty > 10

    def stand(self, s=1.): self.v = np.zeros(3); self.run(.5); self.walk = False; self.run(s)

    def goto(self, x, y, yaw):
        """turn, walk to a point in front of the goal, face the wall, close in"""
        u = np.array([np.cos(yaw), np.sin(yaw)]); a = np.array([x, y]) - .75 * u; p = self.place(); r = a - p[:2]
        if (np.array([x, y]) - p[:2]) @ u < .6 or abs(r @ [-u[1], u[0]]) > .12: h = np.arctan2(r[1], r[0]); self.turn(h, .15); self.line(*a, h, .06)
        self.turn(yaw); self.line(*(np.array([x, y]) - .035 * u), yaw); self.stand(); self.est = None; p = np.mean([self.place() for _ in range(20)], 0); return np.array([x - p[0], y - p[1], wrap(yaw - p[2])])

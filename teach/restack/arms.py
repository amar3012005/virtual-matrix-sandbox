"""Reaching and gripping on top of Worker.  Hand targets are places in the room; the arm is steered by its own joint sensors, the IMU and the floor position."""
import numpy as np, mujoco
from teach.pm_tracker import DEFAULT, DT
from teach.sonic import q2R
from teach.restack.worker import Worker, R, wrap
RIGHT = np.arange(22, 29); LEFT = np.arange(15, 22); BACK_L = np.array([.6, .25, 0, .4, 0, 0, 0]); ELBOW = np.array([-.5, -.2, 0, .4, 0, 0, 0]); CARRY = np.array([.16, -.24, .37]); TRAY = np.array([.26, -.20, .15]); IN = .8      # carry: hand centre from the pelvis, level frame


class Hands(Worker):
    def reset(self, *a, **k): self.corr = np.zeros(7); self.want = None; self.est = None; self.level = None; self.twist = np.zeros(7); self.raised = False; self.sag = None; super().reset(*a, **k)

    def base(self):
        """pelvis in the room: position and rotation, from floor tracking, IMU and leg joints"""
        e = self.track(); q = self.encoders(); Rm = q2R(self.quat()); y = np.arctan2(Rm[1, 0], Rm[0, 0]); a = e[2] - y; c, s = np.cos(a), np.sin(a); Rm = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ Rm; k = self._fk(q); z = -min((Rm @ k.geom_xpos[g])[2] - self.m.geom_size[g, 0] for g in self.feet); return np.array([e[0], e[1], z]), Rm, q

    def hand_now(self):
        p, Rm, q = self.base(); c, f, n = self.hand("right", self._fk(q)); return p + Rm @ c, Rm @ f, Rm @ n

    def slope(self, q=None, Rm=None):
        """how far the long axis of the thing in my hand points up (deg, 0 = level), from the balance sensor and my joints.  Not level: it slides out bit by bit"""
        q = self.encoders() if q is None else q; Rm = q2R(self.quat()) if Rm is None else Rm; _, f, n = self.hand("right", self._fk(q)); return float(np.degrees(np.arcsin(np.clip((Rm @ np.cross(f, n))[2], -1, 1))))

    SHARE = np.array([.5, 1., .7, .7, 1.2, 0, 0]); MOST = np.array([.35, .35, .5, .5, 1.2, 0, 0])      # who helps to level it (shoulder 3, elbow, wrist 3) and how far each may go

    def tick(self):
        """reflex while I carry: shoulder, elbow and wrist together keep the thing in my hand level"""
        if self.steps % 5 == 0: self.sag = (getattr(self, "sag", None) or [])[-5:] + [self.up_goal[10:] - self.encoders()[RIGHT]]
        if getattr(self, "level", None) is None: return super().tick()
        lo, hi = self.lo[RIGHT] + .02, self.hi[RIGHT] - .02; keep = self.up_goal[10:].copy()
        if self.steps % 5 == 0:
            q = self.encoders(); Rm = q2R(self.quat()); e = self.slope(q, Rm); g = np.zeros(7)
            for j in range(5): q2 = q.copy(); q2[RIGHT[j]] += .05; g[j] = np.radians(self.slope(q2, Rm) - e) / .05
            r = np.radians(self.level - e); t = self.twist; way = np.sign(r * g); full = ((way > 0) & ((keep + t >= hi) | (t >= self.MOST))) | ((way < 0) & ((keep + t <= lo) | (t <= -self.MOST))); g = np.where(full, 0, g); c = self.SHARE ** 2 * g
            self.twist = np.clip(np.clip(t + np.clip(.15 * r * c / (g @ c + .05), -.03, .03), -self.MOST, self.MOST), lo - keep, hi - keep)
        self.up_goal[10:] = np.clip(keep + self.twist, lo, hi)
        try: super().tick()
        finally: self.up_goal[10:] = keep

    def unlevel(self):
        """my arm is needed for something else: the reflex hands over from where it is"""
        if getattr(self, "level", None) is not None:
            self.up_goal[10:] = np.clip(self.up_goal[10:] + self.twist, self.lo[RIGHT] + .02, self.hi[RIGHT] - .02)
            if self.want is not None: self.want = self.want + self.twist
        self.level = None; self.twist = np.zeros(7)

    def solve(self, pos, f, u, q0, waist=False, post=None, iters=25):
        """arm joints (and waist turn/bend) for a hand pose in the pelvis frame, pulled gently towards an elbow-down posture"""
        m = self.m; ix = np.r_[[12, 14], RIGHT] if waist else RIGHT; q = np.array(q0, float); w = np.r_[[2., 1.2], np.full(7, .3)] if waist else np.full(7, .15); home = np.r_[[0, .05], post if post is not None else ELBOW] if waist else (post if post is not None else ELBOW); lo, hi = self.lo[ix] + .03, self.hi[ix] - .03; b = self.wr["right"]
        if waist: lo[:2], hi[:2] = [-.5, -.08], [.5, .4]
        for _ in range(iters):
            k = self._fk(q); c, a, n = self.hand("right", k); Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jac(m, k, Jp, Jr, c, b); rot = np.cross(a, f) + np.cross(n, u); e = np.r_[(pos - c) / .005, rot / .1, (home - q[ix]) * w]; J = np.vstack([Jp[:, self.va[ix]] / .005, Jr[:, self.va[ix]] * 2 / .1, np.diag(w)]); dq = np.linalg.solve(J.T @ J + 1e-6 * np.eye(len(ix)), J.T @ e); dq *= min(1, .3 / (np.abs(dq).max() + 1e-9)); q[ix] = np.clip(q[ix] + dq, lo, hi)
            if np.abs(dq).max() < 1e-3: break
        return q, float(np.linalg.norm(self.hand("right", self._fk(q))[0] - pos))

    def frame(self, yaw): c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def plan(self, goal, yaw):
        """one good posture for my hand at goal: tries several ways to hold the elbow and keeps the one that reaches and is furthest from a stuck arm.  Returns the miss (m)"""
        S = [self.base() for _ in range(8)]; P, Rm, q = np.mean([b[0] for b in S], 0), S[-1][1], S[-1][2]; F = self.frame(yaw); f, u = Rm.T @ F @ [1, 0, 0], Rm.T @ F @ [0, 1, 0]; best = None
        for seed in (q[RIGHT], [-.5, -.2, 0, .4, 0, 0, 0], [-1.5, -.3, 0, .3, 0, .5, 0], [-1.2, -.8, .6, .2, .5, .3, 0]):
            a = q.copy(); a[12:15] = 0; a[RIGHT] = seed; r, miss = self.solve(Rm.T @ (goal - P), f, u, a, True, iters=60); k = self._fk(r); J = np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, k, J, None, self.hand("right", k)[0], self.wr["right"]); free = np.linalg.svd(J[:, self.va[RIGHT]])[1][-1]
            score = -max(miss, .006) * 20 + free - .3 * abs(r[14]) - .02 * np.abs(r[RIGHT] - q[RIGHT]).max()
            if best is None or score > best[0]: best = (score, miss, r[[12, 14]].copy(), r[RIGHT].copy())
        self.posture = best[2:]; return best[1]

    def move(self, goal, yaw, s=1., tol=.012, extra=1.5, pitch=0., stop=None, roll=0.):
        """hand centre to goal(): a place in the room, in a straight line over s seconds, fingers along yaw, palm to the left; then hold until it is within tol.  Returns the remaining error (m)."""
        self.unlevel(); goal = goal if callable(goal) else (lambda g=np.asarray(goal, float): g); F = self.frame(yaw); fw = F @ [np.cos(pitch), 0, -np.sin(pitch)]; pw = F @ [0, np.cos(roll), np.sin(roll)]; p0, f0, n0 = self.hand_now(); n = max(1, int(s / .1)); good = 0
        if self.want is None: self.want = self.encoders()[RIGHT]; self.corr[:] = 0
        miss = 1.; keep = self.posture if getattr(self, "still", False) and getattr(self, "posture", None) is not None else None; w0 = self.up_goal[[0, 2]].copy()
        for k in range(1, n + int(extra / .1) + 1):
            a = min(1, k / n); a = a * a * (3 - 2 * a); g = goal(); P, Rm, q = self.base(); t = p0 + a * (g - p0); f = f0 + a * (fw - f0); u = n0 + a * (pw - n0); sd = q.copy(); sd[RIGHT] = self.want; full, m1 = self.solve(Rm.T @ (t - P), Rm.T @ f, Rm.T @ u, sd, True, iters=8); arm, m2 = self.solve(Rm.T @ (t - P), Rm.T @ f, Rm.T @ u, sd, iters=6, post=None if keep is None else keep[1])
            if keep is not None: self.up_goal[[0, 2]] = w0 + a * (keep[0] - w0)
            if not getattr(self, "still", False) and (m1 < .05 or m1 < 1.3 * miss): self.up_goal[[0, 2]] += np.clip(full[[12, 14]] - self.up_goal[[0, 2]], -.05, .05)
            if m2 < .05 or m2 < 1.3 * miss: self.want = self.want + np.clip(arm[RIGHT] - self.want, -.25, .25); miss = max(m2, .02)      # a sudden other elbow posture throws my hand up: I do not follow it
            else: miss *= 1.1
            self.corr = np.clip(self.corr + (.03 if k < n else .13) * (self.want - q[RIGHT]), -.6, .6)
            self.up_goal[10:] = np.clip(self.want + self.corr, self.lo[RIGHT] + .01, self.hi[RIGHT] - .01)
            self.run(.1); h = self.hand_now()[0]; e = np.linalg.norm(h - g); good = good + 1 if e < tol else 0
            if stop is not None and stop(h): break
            if k >= n and good >= 2: break
        return float(e)

    def arm_push(self):
        """force up or down (N) at my hand, felt through the motors of my right arm"""
        k = self._fk(self.encoders()); c = self.hand("right", k)[0]; J = np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, k, J, None, c, self.wr["right"]); J = q2R(self.quat()) @ J[:, self.va[RIGHT]]; t = self.d.qfrc_actuator[self.va[RIGHT]]; return float(np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), J @ t)[2])

    def tip(self, axis):
        """the small turn that brings 'straight up' to this axis (x, y sideways parts of a unit vector)"""
        if axis is None: return np.eye(3)
        x, y = axis; z = np.array([x, y, np.sqrt(max(.5, 1 - x * x - y * y))]); v = np.cross([0, 0, 1], z); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + z[2])

    def lean_hand(self, axis=None):
        """how far (deg) my hand, and what stands straight in it, leans away from upright: from my joints and my balance sensor"""
        _, f, n = self.hand_now(); a = np.cross(f, n); a = a / np.linalg.norm(a) * np.sign(a[2] or 1); return float(np.degrees(np.arccos(np.clip(a @ self.tip(axis)[:, 2], -1, 1))))

    def upright(self, yaw, foot=0., s=.4, extra=1., lean=2.5, axis=None):
        """turn my hand upright around the foot of what I hold (foot m below my hand), so that the foot stays where it is.  Returns the lean that is left (deg)"""
        H = [self.hand_now() for _ in range(8)]; h = np.mean([x[0] for x in H], 0); a = np.cross(H[-1][1], H[-1][2]); a = a / np.linalg.norm(a) * np.sign(a[2] or 1)
        self.slide(h - foot * a + foot * self.tip(axis)[:, 2], yaw, s, tol=.02, extra=extra, turn=.35, lean=lean, axis=axis); return self.lean_hand(axis)

    def halt(self):
        """stop my arm where it is: the last command of a move is often ahead of my arm, and it would go on rising for half a second"""
        S = getattr(self, "sag", None)
        if S: self.up_goal[10:] = np.clip(self.encoders()[RIGHT] + np.median(S, 0), self.lo[RIGHT] + .01, self.hi[RIGHT] - .01)

    def slide(self, goal, yaw, s=1., tol=.006, extra=.6, stop=None, fingers=None, turn=.15, lean=None, axis=None, lag=0):
        """small straight move that continues from the posture I have: joint steps along the line, torso still, never another elbow posture (move() plans anew all the time and near a joint limit that threw my hand up by 5 to 16 cm).  lag: my arm follows this many tenths of a second behind its command; counted as an error it makes a quick move swing 3 to 4 cm too far.  Returns the remaining error (m)"""
        self.unlevel(); goal = np.asarray(goal, float); F = self.tip(axis) @ self.frame(yaw); stop is None and self.halt(); cmd = self.up_goal[10:].copy(); S = [self.hand_now() for _ in range(8)]; p0 = np.mean([h[0] for h in S], 0); h = p0.copy(); f0, n0 = S[-1][1:]; n = max(1, int(round(s / .1))); good = 0; lo, hi = self.lo[RIGHT] + .01, self.hi[RIGHT] - .01; t0 = p0; past = [p0] * (lag + 1)
        for k in range(1, n + int(round(extra / .1)) + 1):
            a = min(1., k / n); a = a * a * (3 - 2 * a) if stop is None else a; t = p0 + a * (goal - p0); P, Rm, q = self.base(); K = self._fk(q); c, f, u = self.hand("right", K); Jp, Jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, K, Jp, Jr, c, self.wr["right"])
            fw, pw = f0 + a * (F @ [1, 0, 0] - f0), n0 + a * (F @ [0, 1, 0] - n0); step = Rm.T @ (t - t0 + np.clip((.2 if lag else .35) * (past[-1 - lag] - h), -.012, .012)); rot = np.clip(turn * (np.cross(f, Rm.T @ fw) + np.cross(u, Rm.T @ pw)), -.04, .04); t0 = t; past.append(t); W = np.ones(7)
            for _ in range(3):                                           # a joint at its end stop does not help: the others do its share
                J = np.vstack([Jp[:, self.va[RIGHT]], .08 * Jr[:, self.va[RIGHT]]]) * W; e = np.r_[step, .08 * rot]; dq = W * (J.T @ np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), e)); out = ((cmd + dq > hi) | (cmd + dq < lo)) & (W > 0)
                if not out.any(): break
                W[out] = 0
            cmd = np.clip(cmd + np.clip(dq, -.08, .08), lo, hi); self.up_goal[10:] = cmd
            if fingers is not None: self.h_goal[1] = fingers(min(1., k / n))
            self.run(.1); h = .4 * h + .6 * np.mean([self.hand_now()[0] for _ in range(5)], 0); e = float(np.linalg.norm(h - goal)); good = good + 1 if e < tol and (lean is None or self.lean_hand(axis) < lean) else 0
            if stop is not None and stop(h): break
            if k >= n and good >= 2: break
        self.corr = np.clip(cmd - self.encoders()[RIGHT], -.6, .6); self.want = cmd - self.corr; return e

    def press(self, drop, yaw, force=6., speed=.025, roll=0., at=None):
        """lower my hand straight down until I feel the thing in it stand on something.  Returns (touched, how far down, force)"""
        self.unlevel(); self.halt(); F = []
        if self.lean_hand() > 3: self.upright(yaw, .1)                   # leaning, a slim part stands on its edge and falls when I let go
        for _ in range(4): self.run(.1); F.append(self.arm_push())
        g = np.mean([self.hand_now()[0] for _ in range(8)], 0); top = g[2]; free = np.median(self.sag, 0); rest = float(np.mean(F)); last = [0.]; hits = [0]; b = g - [0, 0, drop]; b[:2] = g[:2] if at is None else g[:2] + np.clip(at - g[:2], -.02, .02)
        def felt(h): last[0] = .5 * last[0] + .5 * (rest - self.arm_push()); hits[0] = hits[0] + 1 if last[0] > force else 0; return hits[0] > 1 or h[2] > top + .04
        self.slide(b, yaw, drop / speed, tol=.003, extra=.4, stop=felt, turn=.3)
        if hits[0] > 1:                                                  # it stands: stop pushing.  Otherwise my hand falls 3 cm onto the part as soon as my fingers open
            q = self.encoders()[RIGHT]; c0 = self.up_goal[10:].copy(); c1 = np.clip(q + free, self.lo[RIGHT] + .01, self.hi[RIGHT] - .01)
            for k in range(3): self.up_goal[10:] = c0 + (k + 1) / 3 * (c1 - c0); self.run(.1)
            self.corr = np.clip(c1 - q, -.6, .6); self.want = c1 - self.corr
        return hits[0] > 1, float(g[2] - self.hand_now()[0][2]), last[0]

    def lean_for(self, goal, yaw, via):
        """posture for a reach, planned backwards: comfortable at the goal, then the way in (via) from there.  Returns the waist and the arm at the way in."""
        P, Rm, q = self.base(); F = self.frame(yaw); f, u = Rm.T @ F @ [1, 0, 0], Rm.T @ F @ [0, 1, 0]; sd = DEFAULT.copy(); sd[RIGHT] = ELBOW; a, e = self.solve(Rm.T @ (goal - P), f, u, sd, True, iters=60); F = self.frame(yaw + IN); b, e2 = self.solve(Rm.T @ (via - P), Rm.T @ F @ [1, 0, 0], Rm.T @ F @ [0, 1, 0], a, iters=60); return a[[12, 13, 14]], b[RIGHT], (int(1000 * e), int(1000 * e2), a[[12, 14, *RIGHT]].round(1).tolist())

    def pose(self, arm, waist, s=1.2):
        """joint move of the right arm and waist"""
        self.unlevel(); a0 = self.up_goal[10:].copy(); w0 = self.up_goal[:3].copy(); n = int(s / DT); c0 = self.corr.copy()
        for k in range(n): a = (k + 1) / n; a = a * a * (3 - 2 * a); self.up_goal[10:] = a0 + a * (arm - a0); self.up_goal[:3] = w0 + a * (waist - w0); self.tick()
        self.want = np.array(arm, float); self.corr = np.zeros(7)

    def carry(self, s=1.4, roll=0.):
        """hand in front of the chest, waist straight, left arm back"""
        self.raised = False; key = round(float(roll), 2); self.chests = getattr(self, "chests", {})
        if key not in self.chests:                                       # palm up: the hand is carried lower, only there the wrist can turn that far
            sd = DEFAULT.copy(); up = roll > .5; In = .2 if up else IN; sd[RIGHT] = [-.3, -.3, 0, .6, 1.6, 0, 0] if up else [0., -.2, 0, -.3, 0, 0, 0]
            self.chests[key] = self.solve(TRAY if up else CARRY, np.array([np.cos(In), np.sin(In), 0]), np.array([-np.sin(In) * np.cos(roll), np.cos(In) * np.cos(roll), np.sin(roll)]), sd, post=np.array([-.2, -.2, 0, .2, 1.2, 0, 0]) if up else None, iters=80)[0][RIGHT]
        self.up_goal[3:10] = np.array([.1, .08, 0, 1.3, 0, 0, 0]) if roll > .5 else BACK_L; self.pose(self.chests[key], np.zeros(3), s); w = self.chests[key]
        for _ in range(4 if roll > .5 else 0): self.corr = np.clip(self.corr + .6 * (w - self.encoders()[RIGHT]), -.4, .4); self.up_goal[10:] = np.clip(w + self.corr, self.lo[RIGHT] + .01, self.hi[RIGHT] - .01); self.run(.12)      # the arm sags under the weight: correct with the joint sensors

    HIGH = np.array([[.55, -.24, -.19, -.36, 1.77, .73, .24], [.38, .03, -.45, -.32, 1.71, .54, .57], [.01, -.29, -.77, -.10, 1.90, .69, .21], [-.30, -.37, -.76, -.08, 1.90, .59, -.09], [-.44, -.46, -.77, -.19, 1.90, .47, -.37], [-.68, -.54, -.77, -.22, 1.90, .38, -.64], [-.98, -.62, -.75, -.12, 1.90, .36, -.85], [-1.24, -.76, -.73, -.18, 1.90, .25, -1.20]])      # from my chest up to my shoulder with the thing in my hand level all the way

    def lift(self, up=True, s=4.5, level=0.):
        """raise (or lower) what I hold between my chest and shoulder height, level all the way: only for a free space in front of me"""
        if getattr(self, "level", None) is None: self.level = level; self.twist = np.zeros(7)
        K = [self.up_goal[10:].copy(), *(self.HIGH if up else self.HIGH[::-1])]; n = int(s / DT / len(self.HIGH)); w0 = self.up_goal[:3].copy(); a = 0
        for i in range(1, len(K)):
            for k in range(n): self.up_goal[10:] = K[i - 1] + (k + 1) / n * (K[i] - K[i - 1]); a += 1; self.up_goal[:3] = w0 * (1 - min(1, a / 50)); self.tick()
        self.want = K[-1].copy(); self.corr = np.zeros(7); self.raised = bool(up)

    def grip(self, close, s=.8): self.h_goal[1] = close; self.run(s)
    def torque(self): return np.abs(self.fingers()[1][7:])

    # ---------------------------------------------------------------- down to the floor
    BOW = dict(leg=(-2.28, 1.92, -.56), pitch=.92, waist=(.3, .45, .5), look=(-.4, .3, .5)); LOW = np.array([.12, -1.85, -1.1, -.95, 0, 0, 0])      # hip, knee, ankle; pelvis tilt; waist turn, right shoulder down, bend; arm out to the side, clear of the view

    def bow(self, down=True, s=3.):
        """bend at the hips and knees until the right hand can reach the floor, or stand up again"""
        g = np.zeros(13)
        if down:
            for o in (0, 6): g[[o, o + 3, o + 4]] = np.array(self.BOW["leg"]) - DEFAULT[[o, o + 3, o + 4]]
            g[12] = self.BOW["pitch"]
        self.bow_rate = float(np.abs(g - self.b13).max()) / s; self.bow_goal = g
        if down: self.pose(self.LOW, np.array(self.BOW["look"]), s)            # chest and eyes turned to my right hand side
        else: self.pose(self.up_goal[10:].copy(), np.zeros(3), s)
        self.run(.8); return self.base()[0][2]

    def knee_gap(self, k):
        """smallest distance between my right forearm and my right leg (m), from the joint angles"""
        p = lambda n: k.xpos[self.m.body("right_" + n).id]; hip, knee, foot = p("hip_yaw_link"), p("knee_link"), p("ankle_pitch_link"); arm = [p("elbow_link"), p("wrist_roll_link"), p("wrist_pitch_link"), p("wrist_yaw_link")]; arm += [(arm[i] + arm[i + 1]) / 2 for i in range(3)]; d = 9.
        for a, b in ((hip, knee), (knee, foot)):
            for q in arm: t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); d = min(d, np.linalg.norm(a + t * (b - a) - q))
        return d

    def low_plan(self, goal, yaw, near=None, tilts=(.4, .65, .9)):
        """best arm posture for a grip from above, near the floor: palm down over the place, fingers ahead along yaw and tilted down as it suits the arm.  Returns arm joints, miss (m), tilt"""
        P, Rm, q = self.base(); F = self.frame(yaw); best = (9., None, 0., 0.); t = Rm.T @ (np.asarray(goal, float) - P); starts = [near] if near is not None else [np.array([s, -.4, y, 1., -1.2 if y > -.5 else -.4, 0, -.2]) for s in (-1.3, -.8, -.4) for y in (-.7, 0., .6)]
        for st in starts:
            for a in tilts:
                sd = q.copy(); sd[RIGHT] = st; n = Rm.T @ F @ [-np.sin(a), 0, -np.cos(a)]; r, e = self.solve(t, Rm.T @ F @ [np.cos(a), 0, -np.sin(a)], n, sd, False, post=st, iters=25); k = self._fk(r); c = e + max(0, .135 - self.knee_gap(k)) + .03 * (1 - self.hand("right", k)[2] @ n) + .002 * np.abs(r[RIGHT] - st).max() + .01 * a + (.05 * max(0, np.abs(r[RIGHT] - near).max() - .5) if near is not None else 0)
                if c < best[0]: best = (c, r[RIGHT].copy(), e, a)
        return best[1], best[2], best[3]

    def low_line(self, arm, a, start, goal, yaw):
        """arm joints for going from start to goal in 1.5 cm steps, each step close to the last one: no sudden change of posture.  Returns the postures and the miss at the end"""
        P, Rm, q = self.base(); F = self.frame(yaw); f, u = Rm.T @ F @ [np.cos(a), 0, -np.sin(a)], Rm.T @ F @ [-np.sin(a), 0, -np.cos(a)]; n = max(1, int(np.ceil(np.linalg.norm(goal - start) / .015))); out = []; e = 9.
        for k in range(1, n + 1):
            sd = q.copy(); sd[RIGHT] = arm; r, e = self.solve(Rm.T @ (start + (goal - start) * k / n - P), f, u, sd, False, post=arm, iters=8); arm = arm + np.clip(r[RIGHT] - arm, -.12, .12); out.append(arm)
        q[RIGHT] = arm; k = self._fk(q); return out, float(np.linalg.norm(self.hand("right", k)[0] - Rm.T @ (goal - P))), self.knee_gap(k)

    def low(self, goal, yaw, s=1., tol=.012, extra=3., near=False, below=None):
        """hand centre to a place near the floor while bent down: palm down, fingers ahead along yaw.  near: keep my posture and go there in a straight line.  below: height I want to go down to from there afterwards"""
        waist = np.array(self.BOW["waist"]); goal = np.asarray(goal, float)
        if np.abs(self.up_goal[:3] - waist).max() > .05: self.pose(self.up_goal[10:].copy(), waist, 2.); self.run(.6)          # first the chest back from looking, then the arm
        lim = lambda v: np.clip(v, self.lo[RIGHT] + .01, self.hi[RIGHT] - .01); good = 0
        if near and self.want is not None:
            corr = self.corr.copy(); L, e, g = self.low_line(self.want, self.tilted, self.hand_now()[0], goal, yaw)
            for arm in L: self.up_goal[10:] = lim(arm + corr); self.run(s / len(L))
        else:
            best = None
            for tl in (.4, .65, .9):
                arm, e, a = self.low_plan(goal, yaw, None, (tl,)); c = e
                if below is not None: _, e2, g = self.low_line(arm, a, goal, np.array([*goal[:2], below]), yaw); c = e + e2 + max(0, .12 - g)
                if best is None or c + .02 * tl < best[0]: best = (c + .02 * tl, arm, a)
            _, arm, self.tilted = best; corr = np.zeros(7); self.pose(lim(arm), waist, max(s, float(np.abs(arm - self.encoders()[RIGHT]).max()) * 1.9 / (.8 * self.up_rate)))
        for k in range(int(extra / .1)):
            if k % 4 == 3: arm = self.low_line(arm, self.tilted, goal, goal, yaw)[0][-1]                     # my body has swayed a little: small change of the same posture
            corr = np.clip(corr + .15 * np.clip(arm - self.encoders()[RIGHT], -.15, .15), -.7, .7); self.up_goal[10:] = lim(arm + corr); self.run(.1); good = good + 1 if np.linalg.norm(self.hand_now()[0] - goal) < tol else 0
            if good >= 2: break
        self.want = arm; self.corr = corr; return float(np.linalg.norm(self.hand_now()[0] - goal))

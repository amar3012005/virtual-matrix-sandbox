"""Closed-loop arm motion. The body tracks references with a steady error of up to ~20 deg in
the wrist direction / 5 cm at the hand, so every move integrates (wanted - measured) joints."""
import numpy as np
from perception import call, find_ball

WAIST = [12, 13, 14]
ARM = {"left": list(range(15, 22)), "right": list(range(22, 29))}
STAND = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                  0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])
CORR_MAX = 0.5
ELBOW_MAX = 0.24      # m above the pelvis, highest comfortable elbow
LOG = print


def orient(side, pitch, yaw=0.0, roll=0.0):
    """Hand directions in the level frame, degrees. pitch: fingers below horizontal; yaw>0: turned
    inward; roll 0: palm faces inward, 90: palm faces down."""
    s = 1 if side == "left" else -1
    p, y, r = np.radians([pitch, yaw, roll])
    fx = np.array([1., 0, 0]); inw = np.array([0, -s, 0.]); up = np.array([0, 0, 1.])
    h = np.cos(y) * fx + np.sin(y) * inw
    lat = -np.sin(y) * fx + np.cos(y) * inw
    return np.cos(p) * h - np.sin(p) * up, np.cos(r) * lat + np.sin(r) * (-np.sin(p) * h - np.cos(p) * up)


def rot(axis, a):
    c, s = np.cos(a), np.sin(a); i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3); R[i, i] = R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def elbow(q, side):
    """Elbow and wrist position in the pelvis frame, from the robot's own dimensions."""
    s = 1 if side == "left" else -1; w = [q[i] for i in WAIST]; a = [q[i] for i in ARM[side]]
    R = rot(2, w[0]); p = R @ [-.0040, 0, .035]; R = R @ rot(0, w[1]); p = p + R @ [0, 0, .019]; R = R @ rot(1, w[2])
    p = p + R @ [.0040, .1002 * s, .2378]; R = R @ rot(0, .2793 * s) @ rot(1, a[0])
    p = p + R @ [0, .038 * s, -.0138]; R = R @ rot(0, -.2793 * s) @ rot(0, a[1])
    p = p + R @ [0, .0062 * s, -.1032]; R = R @ rot(2, a[2])
    p = p + R @ [.0158, 0, -.0805]; R = R @ rot(1, a[3])
    return p, p + R @ [.184, .0019 * s, -.01]


class Robot:
    def __init__(self, ctx, side="right"):
        self.ctx = ctx; self.side = side; self.s = 1 if side == "left" else -1; self.i = 0 if side == "left" else 1
        self.obs = call(ctx, "g1_observe")
        self.cmd = np.array(self.obs["commanded_joints_rad"], float)
        self.hand = list(self.obs["commanded_hands"])
        self.corr = np.zeros(29); self.want = None
        st = call(ctx, "status"); self.lo = np.array(st["joint_lower_rad"]); self.hi = np.array(st["joint_upper_rad"])
        self.fallen = False
        self.step = self.obs["step"]

    @property
    def active(self):
        return WAIST + ARM[self.side]

    def tucked(self, up):
        """Standing pose with both arms swung back, clear of a table in front; up: working forearm folded up."""
        q = STAND.copy()
        for side, s in (("left", 1), ("right", -1)):
            q[ARM[side]] = [0.75, 0.3 * s, 0, -0.85 if up and side == self.side else 0.6, 0, 0, 0]
        return q

    def observe(self):
        self.obs = call(self.ctx, "g1_observe"); self.step = self.obs["step"]
        self.L = np.array(self.obs["level_from_pelvis"])
        h = self.obs["hands_pelvis"][self.side]
        self.pos = self.L @ np.array(h["center"]); self.fingers = self.L @ np.array(h["fingers"]); self.palm = self.L @ np.array(h["palm"])
        self.q = np.array(self.obs["joint_positions_rad"])
        k = 0 if self.side == "left" else 7
        self.fq = np.array(self.obs["finger_positions_rad"][k:k + 7]); self.ft = np.array(self.obs["finger_torques_nm"][k:k + 7])
        return self.obs

    def send(self, goal, hand, ticks):
        i = 0 if self.side == "left" else 1
        h0 = list(self.hand); h1 = list(self.hand); h1[i] = hand
        a = np.linspace(0, 1, ticks + 1)[1:, None]
        rows = np.hstack([self.cmd + a * (goal - self.cmd), np.array(h0) + a * (np.array(h1) - h0)])
        for k in range(0, ticks, 100):
            r = call(self.ctx, "g1_step", actions=rows[k:k + 100].tolist())
            if r.get("fallen"):
                self.fallen = True; raise RuntimeError("fallen")
        self.cmd = np.array(goal, float); self.hand = h1

    # ---- kinematics: small damped-least-squares IK on the exact FK tool -------------------------
    def fk(self, q):
        h = call(self.ctx, "g1_fk", joints=[float(x) for x in q])[self.side]
        return np.array(h["center"]), np.array(h["fingers"]), np.array(h["palm"])

    def solve(self, pos, f, p, q0, free, post, wpost, iters=12):
        """Joint vector whose hand pose (pelvis frame) is pos/f/p. free: joint ids allowed to move;
        post/wpost: preferred posture and its weight per free joint."""
        q = np.array(q0, float); free = np.array(free); lo = self.lo[free] + 0.03; hi = self.hi[free] - 0.03
        def res(q):
            c, a, b = self.fk(q)
            # the same hand pose can be reached with the elbow winged out high and the body bent far over it;
            # pushing the hand down from there shoves the robot backwards. Keep the elbow low.
            high = max(0.0, (self.L @ elbow(q, self.side)[0])[2] - ELBOW_MAX) / 0.04
            return np.concatenate([(c - pos) / 0.005, (a - f) / 0.05, (b - p) / 0.05, (q[free] - post) * wpost, [high]])
        r = res(q); lam = 1e-2
        for _ in range(iters):
            J = np.zeros((len(r), len(free)))
            for j, k in enumerate(free):
                q1 = q.copy(); q1[k] += 1e-3; J[:, j] = (res(q1) - r) / 1e-3
            H = J.T @ J; done = False
            for _ in range(6):
                d = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-6 * np.eye(len(free)), J.T @ r)
                d *= min(1, 0.4 / (abs(d).max() + 1e-9))
                q1 = q.copy(); q1[free] = np.clip(q[free] + d, lo, hi); r1 = res(q1)
                if r1 @ r1 < r @ r:
                    break
                lam *= 6
            else:
                break
            done = abs(q1 - q).max() < 1e-3; q, r = q1, r1; lam = max(lam / 6, 1e-5)
            if done:
                break
        c, a, b = self.fk(q)
        return q, float(np.linalg.norm(c - pos)), float(np.degrees(np.arccos(np.clip(min(a @ f, b @ p), -1, 1))))

    def nominal(self):
        s = 1 if self.side == "left" else -1
        return np.array([-0.3, 0.25 * s, 0.0, 0.3, 0.0, 0.0, 0.0])

    def plan_waist(self, pos, f, p):
        """Waist (yaw, pitch) that puts the arm in a comfortable posture for a level-frame hand pose."""
        Li = self.L.T; free = [12, 14] + ARM[self.side]
        post = np.r_[0, 0.05, self.nominal()]; w = np.r_[2.5, 1.5, np.full(7, 0.35)]
        q0 = STAND.copy(); q0[ARM[self.side]] = self.nominal() if self.want is None else self.want
        return self.solve(Li @ pos, Li @ f, Li @ p, q0, free, post, w, 40)

    def servo(self, target, seconds, hand=None, waist=None, ticks=10, gain=0.4, tol=None, max_extra=1.5, verbose=False, stop=None, settle=1, until=None):
        """target(robot) -> (pos, fingers, palm) in the level frame, recomputed every loop. The hand is
        led in a straight line over `seconds`, then held until tol=(m, deg). The waist goes to `waist`
        open loop; the arm IK uses the measured waist and integrates the arm's own tracking error."""
        i = 0 if self.side == "left" else 1; arm = ARM[self.side]
        h0 = self.hand[i]; hand = h0 if hand is None else hand
        self.observe(); p0, f0, m0 = self.pos.copy(), self.fingers.copy(), self.palm.copy()
        w0 = self.cmd[WAIST].copy(); w1 = w0 if waist is None or callable(waist) else np.asarray(waist, float)
        n = max(1, int(round(seconds * 50 / ticks))); extra = int(max_extra * 50 / ticks)
        if self.want is None:
            self.want = self.q[arm].copy(); self.corr[arm] = (self.cmd - self.q)[arm]
        good = 0
        for k in range(1, n + extra + 1):
            a = min(1, k / n)
            pt, ft, mt = target(self)
            pos = p0 + a * (pt - p0)
            f = f0 + a * (ft - f0); f /= np.linalg.norm(f)
            m = m0 + a * (mt - m0); m -= f * (m @ f); m /= np.linalg.norm(m)
            Li = self.L.T; q0 = self.q.copy(); q0[arm] = self.want
            s, ep, ea = self.solve(Li @ pos, Li @ f, Li @ m, q0, arm, self.nominal(), np.full(7, 0.12))
            self.want = s[arm]
            goal = self.tucked(False); goal[WAIST] = w0 + a * (w1 - w0)
            if callable(waist):     # re-planned as the body shifts, rate limited
                w = self.plan_waist(*waist(self))[0][WAIST]
                goal[WAIST] = self.cmd[WAIST] + np.clip(w - self.cmd[WAIST], -0.012 * ticks, 0.012 * ticks) * 0.5
            goal[arm] = np.clip(self.want + self.corr[arm], self.lo[arm] + .01, self.hi[arm] - .01)
            self.send(goal, h0 + a * (hand - h0), ticks)
            self.observe()
            self.corr[arm] = np.clip(self.corr[arm] + gain * (self.want - self.q[arm]), -CORR_MAX, CORR_MAX)
            pt, ft, mt = target(self)
            e = float(np.linalg.norm(self.pos - pt))
            ang = float(np.degrees(np.arccos(np.clip(min(self.fingers @ ft, self.palm @ mt), -1, 1))))
            d = self.pos - pt; avg = d if k == 1 else 0.6 * avg + 0.4 * d
            if verbose:
                LOG(f"  t{self.step} k{k}/{n} hand {np.round(1000*self.pos)} waist {np.round(goal[WAIST],2)}/{np.round(self.q[WAIST],2)} corr {np.round(self.corr[arm],2)} other {np.round((self.cmd-self.q)[ARM["right" if self.side=="left" else "left"]],2)} arm {np.round((self.want-self.q[arm]),2)} d={np.round(1000*d)} avg={np.round(1000*avg)} elbow {np.round(1000*(self.L@elbow(self.q,self.side)[0]))} wrist {np.round(1000*(self.L@elbow(self.q,self.side)[1]))} up {np.round(self.L[:,2],2)} {ang:.0f}deg ik {1000*ep:.0f}mm")
            if tol is None:
                good = 0
            elif len(tol) == 3:     # (m overall, deg, m sideways), on smoothed errors: sideways matters most
                lat = np.array([-ft[1], ft[0], 0]) / np.hypot(ft[0], ft[1])     # horizontal, across the fingers
                good = good + 1 if np.linalg.norm(avg) < tol[0] and ang < tol[1] and abs(avg @ lat) < tol[2] and abs(d @ lat) < 1.5 * tol[2] else 0
            else:
                good = good + 1 if e < tol[0] and ang < tol[1] else 0
            if until is not None:
                if k >= n and until(self):
                    break
            elif k >= n and (tol is None or good >= settle):
                break
        return e, ang

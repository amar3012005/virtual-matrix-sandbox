"""The dance skill: video skeleton -> robot motion (plan, before the dance) + corrections while dancing (Live, 50 times a second).  This is the only file the coding agent edits."""
import numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d
from teach import salsa
from teach.arm_dirs import exact_arms
from teach.pm_tracker import XML, DEFAULT

DT = .02
EARLY = .05          # s: SONIC turns about this much behind the facing it is asked for
TILT = .1749         # rad, hip roll axis of the G1
SLOW = 1.            # s, averaging (sigma) for the balance of the reference
LEG = .64            # m, the robot's hip to ankle
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def side_path(kp, kpi, fps, n, lead):
    """where the dancer's hips are sideways (m, robot size, robot's left at the start = positive) at every 50 Hz tick"""
    good = [i for i, k in enumerate(kp) if k is not None and kpi[i] is not None]; J = [11, 12, 23, 24, 25, 26, 27, 28]
    wide = np.median([np.ptp(kp[i][J, 0]) / max(np.ptp(kpi[i][J, 0]), 1e-3) for i in good])                       # metres per picture width
    leg = np.median([np.linalg.norm(kp[i][23 + s, :3] - kp[i][25 + s, :3]) + np.linalg.norm(kp[i][25 + s, :3] - kp[i][27 + s, :3]) for i in good for s in (0, 1)])
    x = np.interp(np.arange(len(kp)), good, [kpi[i][[23, 24], 0].mean() for i in good]); x = gaussian_filter1d(x, .15 * fps) * wide * LEG / leg
    h = salsa.heading(kp, fps); front = int(np.round(np.median(h[:9]) / np.pi)) % 2; x = (1 if front else -1) * (x - np.median(x[:9]))
    t = (np.arange(n) - lead) * DT; return np.where(t < 0, 0., np.interp(t, np.arange(len(x)) / fps, x))


class Feet:
    """own geometry in numpy, from the robot's fixed sizes and weights: where joint poses (n, 29) put the ankles and the whole mass, seen from the pelvis (m; forward, left, up)"""
    def __init__(self):
        m = mujoco.MjModel.from_xml_path(XML); self.ank = [m.body(s + "_ankle_pitch_link").id for s in ("left", "right")]; self.lim = np.array(m.jnt_range[1:30]); self.mass = np.array(m.body_mass[1:]); self.B = []
        for b in range(1, m.nbody):
            w, x, y, z = m.body_quat[b]; R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            j = int(m.body_jntadr[b]) - 1 if b > 1 and m.body_jntnum[b] else -1; v = np.array(m.jnt_axis[j + 1]) if j >= 0 else np.zeros(3)
            self.B.append((int(m.body_parentid[b]), np.array(m.body_pos[b]), R, j, np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]), v, np.array(m.body_ipos[b])))

    def __call__(self, q):
        """ankles (n, 2, 3), mass centre (n, 3), and how the ankles move with hip pitch/roll/yaw and knee (n, 2, 3, 4)"""
        n = len(q); R = {}; P = {}; com = 0.; J = np.zeros((n, 2, 3, 4)); ax = {}
        for b, (par, off, R0, j, K, v, c) in enumerate(self.B, 1):
            if b == 1: R[b], P[b] = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
            else:
                P[b] = P[par] + R[par] @ off; R[b] = R[par] @ R0
                if j >= 0: ax[j] = (R[b] @ v, P[b]); R[b] = R[b] @ (np.eye(3) + np.sin(q[:, j])[:, None, None] * K + (1 - np.cos(q[:, j]))[:, None, None] * (K @ K))
            com = com + self.mass[b - 1] * (P[b] + R[b] @ c)
        A = np.stack([P[b] for b in self.ank], 1)
        for s in (0, 1):
            for i in range(4): J[:, s, :, i] = np.cross(ax[6 * s + i][0], A[:, s] - ax[6 * s + i][1])
        return A, com / self.mass.sum(), J

    def solve(self, ref, want, iters=15):
        """ref with the leg joints changed so the ankles are at want (n, 2, 3), otherwise as close to ref as possible; soles flat"""
        q = ref.copy()
        for _ in range(iters):
            A, _c, J = self(q)
            for s in (0, 1):
                a = np.arange(4) + 6 * s; Js = J[:, s]; Jt = Js.transpose(0, 2, 1); g = Jt @ (want[:, s] - A[:, s])[:, :, None] + .0025 * (ref[:, a] - q[:, a])[:, :, None]
                q[:, a] = np.clip(q[:, a] + np.clip(np.linalg.solve(Jt @ Js + .0025 * np.eye(4), g)[:, :, 0], -.2, .2), self.lim[a, 0] + .05, self.lim[a, 1] - .05)
        for i in (0, 6): q[:, i + 4], q[:, i + 5] = -(q[:, i] + q[:, i + 3]), -q[:, i + 1]
        return q


def balanced(ref, lead):
    """The camera skeleton holds the feet about 4 cm further forward under the body than the robot's own standing pose, so it keeps falling backwards and stepping after itself.
    Move both feet by the same slow amount until the foot that carries is, on average over a few seconds, under the mass as in quiet standing; quick steps stay as they are (1.38: the legs are 28 % of the mass and move it along)."""
    f = Feet(); P, C, _ = f(ref); P0, C0, _ = f(DEFAULT[None]); on = np.clip((np.arange(len(ref)) - lead) / 50, 0, 1)[:, None]
    w = 1 / (1 + np.exp((P[:, 0, 2] - P[:, 1, 2]) / .01))[:, None]; off = (w * P[:, 0] + (1 - w) * P[:, 1] - C - (P0[0].mean(0) - C0[0]))[:, :2]; off[:lead] = 0
    D = np.zeros((len(ref), 1, 3)); D[:, 0, :2] = -np.clip(1.38 * gaussian_filter1d(off, SLOW / DT, axis=0, mode="nearest"), -.08, .08) * on
    out = f.solve(ref, P + D); out[:lead] = ref[:lead]; return out


FOOT = np.array([.19, .095])      # m, half-axes: ankles closer than this ellipse (forward, sideways) would have one foot standing in the other


def apart(ref, lead):
    """The camera skeleton lets the feet pass through each other (a third of the time in a salsa).  Push the ankles out of each other's space, half each, the shortest way for the shape of a foot."""
    f = Feet(); P, _, _ = f(ref); h = P[:, 0] - P[:, 1]; r = np.sqrt((h[:, 0] / FOOT[0]) ** 2 + (h[:, 1] / FOOT[1]) ** 2 + 1e-6); D = h[:, :2] * (np.maximum(1 / r, 1) - 1)[:, None]; D[:lead] = 0
    D = gaussian_filter1d(D, .04 / DT, axis=0); W = P.copy(); W[:, 0, :2] += D / 2; W[:, 1, :2] -= D / 2; out = f.solve(ref, W); out[:lead] = ref[:lead]; return out


STANCE = np.zeros(29); STANCE[[0, 6, 3, 9, 4, 10, 14]] = -.075, -.075, .15, .15, -.075, -.075, .1      # rad: knees a little deeper, trunk a little forward; measured: each 3 cm/s less backward drift, and deeper knees let SONIC follow the foot lifts better


def plan(kp, kpi, fps, base, lead):
    """kp: per video frame the 33 MediaPipe points in metres (x right in the picture, y down, z away from the camera, visibility) or None; kpi: the same points in picture coordinates 0..1;
    base: (n, 29) rough joint reference at 50 Hz (waist etc.), the first `lead` rows are quiet standing.  Returns dof (n, 29) joint angles and yaw (n,) facing in rad, left turn positive, 0 = square to the camera the way the dancer starts (back or front)."""
    ref = exact_arms(base, kp, fps, smooth=9); ref, _ = salsa.legs(ref, kp, fps); ref = balanced(apart(ref, lead), lead); n = len(ref); ref = ref + np.clip((np.arange(n) - lead) / 50, 0, 1)[:, None] * STANCE; h = salsa.heading(kp, fps); h = h - np.pi * np.round(np.median(h[:9]) / np.pi); t = (np.arange(n) - lead) * .02
    yaw = np.interp(t + EARLY, np.arange(len(h)) / fps, h); yaw[:lead] = 0; yaw[:lead + 25] *= np.clip((np.arange(lead + 25) - lead) / 25, 0, 1)
    return dict(dof=ref, yaw=yaw, lead=lead, side=side_path(kp, kpi, fps, n, lead))


def turn_rate(quat, w):
    """turn rate of the heading (rad/s) from the pelvis turn rate w and the filter's tilt, which gravity keeps right"""
    a, x, y, z = quat; r31, r32, r33 = 2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)      # world up in pelvis axes
    return (r32 * w[1] + r33 * w[2]) / max(1 - r31 * r31, .2)


def foot_facing(q6):
    """which way a foot points (rad), seen from the pelvis, from the six leg joint angles"""
    R = np.eye(3); c, s = np.cos(TILT), np.sin(TILT); T = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])      # hip roll axis is tilted by TILT, the knee tilts back
    for i, ax in enumerate((1, 0, 2, 1, 1, 0)):
        if i == 1: R = R @ T
        if i == 3: R = R @ T.T
        c, s = np.cos(q6[i]), np.sin(q6[i])
        R = R @ (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if ax == 0 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if ax == 1 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Live:
    """Own heading: the turn-rate sensor added up.  Its constant offset is what a foot on the floor seems to turn at MOST of the time; a pivoting or sliding foot is an outlier and is ignored, where the filter would believe it.
    A foot's turning is read from how far it turned over SPAN ticks (joint angles), not from the joint speeds, which are 25 times noisier."""
    SPAN = 5             # ticks a foot must stay down for one reading
    NARROW = .1          # rad/s: readings further than this from the usual value count little
    DOUBT = 8.           # s of dancing after which the learned offset counts half (offsets are small, early readings are rough)

    def __init__(self, plan):
        self.plan = plan; self.lead = plan["lead"]; self.sum = 0.; self.T = 0.; self.e = []; self.way = ([], []); self.usual = 0.; self.off = 0.; self.shift = 0.; self.pos = np.zeros(2); self.v = np.zeros(2); self.keep = self.USUAL.copy(); self.lean = np.zeros(2)

    def heading(self, k, est):
        b = est["gyro_bias"]; w = np.array([est["gyro_raw"][0] - b[0], est["gyro_raw"][1] - b[1], est["gyro_raw"][2]]); r = turn_rate(est["quat"], w); self.sum += r * DT; self.T += DT
        for j in (0, 1):
            F = self.way[j]
            if not est["contact"][j]: F.clear(); continue
            F.append(self.sum + foot_facing(est["q"][6 * j:6 * j + 6]))
            if len(F) >= self.SPAN: self.e.append(wrap(F[-1] - F[-self.SPAN]) / ((self.SPAN - 1) * DT))
        if k % 10 == 0 and len(self.e) > 5:
            e = np.array(self.e)
            for _ in range(4): g = 1 / (1 + ((e - self.usual) / self.NARROW) ** 2) ** 2; self.usual = float(np.clip((g * e).sum() / g.sum(), -.05, .05))
            self.off = self.usual * self.T / (self.T + self.DOUBT)
        return self.sum - self.off * self.T

    GAIN, FAST = .6, np.array([.2, .35])         # 1/s; m/s forward, sideways
    PUSH, HOLD = .25, .20                        # m of lean per m/s of missing speed; the same per second, kept (undoes a steady drift)
    LEAST, MOST = np.array([-.04, -.07]), np.array([.20, .07])      # m of lean, forward and sideways.  Measured by switching it at random: 6 cm gives 9 cm/s forward, and without lean the robot goes 11 cm/s backwards
    USUAL = np.array([.06, 0.])                  # lean kept from the start, about half of what the usual backward drift needs

    def travel(self, k, est, y):
        """SONIC has no input for the place on the floor.  Holding both feet a little behind the body, seen from where it should go, makes it step that way to keep its balance; both legs get the same shift, so the steps relative to each other stay the dancer's"""
        a = y - est["yaw"]; c, s = np.cos(a), np.sin(a); v = np.array([c * est["vel"][0] - s * est["vel"][1], s * est["vel"][0] + c * est["vel"][1]]); self.pos += v * DT; self.v += (v - self.v) * DT / .3      # filter speed, turned into the true heading
        if k < self.lead: return None
        S = self.plan["side"]; i = min(k + 10, len(S) - 6); u = np.array([0., (S[i + 5] - S[i - 5]) / (10 * DT)]) + self.GAIN * (np.array([0., S[i]]) - self.pos); u = np.clip(u, -self.FAST, self.FAST)
        m = u - self.v; c, s = np.cos(y), np.sin(y); m = np.array([c * m[0] + s * m[1], -s * m[0] + c * m[1]])      # missing speed, robot's own forward / left
        self.keep = np.clip(self.keep + self.HOLD * m * DT, self.LEAST, self.MOST); want = np.clip(self.PUSH * m + self.keep, self.LEAST, self.MOST); self.lean += np.clip(want - self.lean, -.004, .004)
        p, r = self.lean[0] / LEG, -self.lean[1] / LEG; out = np.zeros(29); out[[0, 6]] = p; out[[4, 10]] = -p; out[[1, 7]] = r; out[[5, 11]] = -r; return out

    def step(self, k, est):
        y = self.heading(k, est)
        want = wrap(est["yaw"] - y); self.shift += np.clip(wrap(want - self.shift), -.04, .04)      # the robot follows the filter's facing, so ask for the facing that makes the true one right
        D = self.travel(k, est, y)
        return float(self.shift), D

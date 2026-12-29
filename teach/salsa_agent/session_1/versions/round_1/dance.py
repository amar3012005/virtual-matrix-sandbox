"""The dance skill: video skeleton -> robot motion (plan, before the dance) + corrections while dancing (Live, 50 times a second).  This is the only file the coding agent edits."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from teach import salsa
from teach.arm_dirs import exact_arms

DT = .02
EARLY = .05          # s: SONIC turns about this much behind the facing it is asked for
TILT = .1749         # rad, hip roll axis of the G1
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


def plan(kp, kpi, fps, base, lead):
    """kp: per video frame the 33 MediaPipe points in metres (x right in the picture, y down, z away from the camera, visibility) or None; kpi: the same points in picture coordinates 0..1;
    base: (n, 29) rough joint reference at 50 Hz (waist etc.), the first `lead` rows are quiet standing.  Returns dof (n, 29) joint angles and yaw (n,) facing in rad, left turn positive, 0 = square to the camera the way the dancer starts (back or front)."""
    ref = exact_arms(base, kp, fps, smooth=9); ref, _ = salsa.legs(ref, kp, fps); n = len(ref); h = salsa.heading(kp, fps); h = h - np.pi * np.round(np.median(h[:9]) / np.pi); t = (np.arange(n) - lead) * .02
    yaw = np.interp(t + EARLY, np.arange(len(h)) / fps, h); yaw[:lead] = 0; yaw[:lead + 25] *= np.clip((np.arange(lead + 25) - lead) / 25, 0, 1)
    return dict(dof=ref, yaw=yaw, lead=lead, side=side_path(kp, kpi, fps, n, lead))


def turn_rate(quat, w):
    """turn rate of the heading (rad/s) from the pelvis turn rate w and the filter's tilt, which gravity keeps right"""
    a, x, y, z = quat; r31, r32, r33 = 2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)      # world up in pelvis axes
    return (r32 * w[1] + r33 * w[2]) / max(1 - r31 * r31, .2)


def foot_turn(q6, dq6, gyro, up):
    """turn rate (rad/s, about world up) of a foot = pelvis turn rate + leg joints; 0 for a foot that stands still"""
    w = np.array(gyro, float); R = np.eye(3); c, s = np.cos(TILT), np.sin(TILT); T = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])      # hip roll axis is tilted by TILT, the knee tilts back
    for i, ax in enumerate((1, 0, 2, 1, 1, 0)):
        if i == 1: R = R @ T
        if i == 3: R = R @ T.T
        w = w + R[:, ax] * dq6[i]; c, s = np.cos(q6[i]), np.sin(q6[i])
        R = R @ (np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if ax == 0 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if ax == 1 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return float(up @ w)


class Live:
    """Own heading: the turn-rate sensor added up.  Its constant offset is what a foot on the floor seems to turn at MOST of the time; a pivoting or sliding foot is an outlier and is ignored, where the filter would believe it."""
    NARROW = .08         # rad/s: foot turn rates further than this from the usual value count little
    PRIOR = 60           # the first guess (robot told to stand, so on average it does not turn) counts as this many samples

    def __init__(self, plan):
        self.plan = plan; self.lead = plan["lead"]; self.sum = 0.; self.T = 0.; self.e = []; self.path = [0.]; self.first = None; self.off = 0.; self.shift = 0.; self.pos = np.zeros(2); self.leg = np.zeros((2, 2))

    def heading(self, k, est):
        b = est["gyro_bias"]; w = np.array([est["gyro_raw"][0] - b[0], est["gyro_raw"][1] - b[1], est["gyro_raw"][2]]); r = turn_rate(est["quat"], w); self.sum += r * DT; self.T += DT
        a, x, y, z = est["quat"]; up = np.array([2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)])
        for j in (0, 1):
            if est["contact"][j]: self.e.append(foot_turn(est["q"][6 * j:6 * j + 6], est["dq"][6 * j:6 * j + 6], w, up))
        if k < self.lead: self.path.append(self.sum)
        if k < self.lead - 5: return None
        if self.first is None: p = np.array(self.path[8:]); self.first = self.off = float(np.polyfit(np.arange(len(p)) * DT, p, 1)[0])
        if k % 5 == 0:
            e = np.array(self.e)
            for _ in range(3): g = 1 / (1 + ((e - self.off) / self.NARROW) ** 2) ** 2; self.off = float((g @ e + self.PRIOR * self.first) / (g.sum() + self.PRIOR))
        return self.sum - self.off * self.T

    GAIN, FAST, SLOW, REACH = .8, .4, .2, .08          # 1/s, m/s sideways, m/s forward, m

    def travel(self, k, est, y):
        """SONIC has no input for the place on the floor, so the legs carry the robot there: a foot in the air reaches further towards the target, a foot on the floor pushes the body towards it"""
        a = y - est["yaw"]; c, s = np.cos(a), np.sin(a); v = est["vel"]; self.pos += np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) * DT      # filter speed, turned into the true heading
        S = self.plan["side"]; i = min(k + 5, len(S) - 6); u = np.array([0., (S[i + 5] - S[i - 5]) / (10 * DT)]) + self.GAIN * (np.array([0., S[i]]) - self.pos); u = np.clip(u, [-self.SLOW, -self.FAST], [self.SLOW, self.FAST])      # sideways first: a large forward error must not use up the steps
        c, s = np.cos(y), np.sin(y); u = np.array([c * u[0] + s * u[1], -s * u[0] + c * u[1]]); out = np.zeros(29)      # into the robot's own forward / left
        for j in (0, 1):
            if est["contact"][j]: self.leg[j] -= u * DT
            else: self.leg[j] += np.clip(.2 * u - self.leg[j], -.02, .02)          # half a step (0.2 s) ahead, at most 1 m/s
            self.leg[j] = np.clip(self.leg[j], -self.REACH, self.REACH); p, r = -self.leg[j, 0] / LEG, self.leg[j, 1] / LEG; out[6 * j + np.array([0, 1, 4, 5])] = p, r, -p, -r
        return out

    def step(self, k, est):
        y = self.heading(k, est)
        if y is None: return 0., None
        want = wrap(est["yaw"] - y); self.shift += np.clip(wrap(want - self.shift), -.04, .04)      # the robot follows the filter's facing, so ask for the facing that makes the true one right
        return float(self.shift), self.travel(k, est, y)

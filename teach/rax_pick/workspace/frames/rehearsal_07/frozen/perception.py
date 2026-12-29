"""Ball and table from one RGB-D frame, using geometry only (no colour assumption)."""
import json
import numpy as np
import cv2

R_BALL = 0.033   # nominal tennis ball; refined by the sphere fit


def call(ctx, tool, **a):
    return json.loads(ctx.call(tool, **a)["content"][0]["text"])


def cloud(obs):
    d = np.load(obs["depth_npy"]).astype(float) / 1000.0
    K = np.array(obs["camera_intrinsics"]); T = np.array(obs["camera_pose_pelvis"])
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    c = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    p = c @ T[:3, :3].T + T[:3, 3]
    L = np.array(obs["level_from_pelvis"])
    return d, p @ L.T, L, T


def find_table(d, P):
    """Height (level frame) and extent of the largest horizontal surface above the floor."""
    ok = (d > 0.15) & (d < 1.6) & (P[..., 2] > -0.45) & (P[..., 2] < 0.35) & (P[..., 0] > 0.1)
    z = P[..., 2][ok]
    if z.size < 2000:
        return None
    h, e = np.histogram(z, bins=np.arange(-0.45, 0.352, 0.004))
    s = np.convolve(h, np.ones(3), "same")
    z0 = e[np.argmax(s)] + 0.002
    top = ok & (abs(P[..., 2] - z0) < 0.012)
    # refine as a plane (camera/IMU tilt errors)
    A = np.c_[P[top][:, :2], np.ones(top.sum())]
    co = np.linalg.lstsq(A, P[top][:, 2], rcond=None)[0]
    r = abs(P[..., 2] - (P[..., 0] * co[0] + P[..., 1] * co[1] + co[2]))
    top = ok & (r < 0.006)
    q = P[top]
    return {"plane": co, "z": float(z0), "x_near": float(np.percentile(q[:, 0], 0.5)),
            "x_far": float(np.percentile(q[:, 0], 99.5)), "y": [float(np.percentile(q[:, 1], .5)), float(np.percentile(q[:, 1], 99.5))]}


def fit_sphere(q, cam, r=None):
    """Least squares with fixed radius from visible surface points, robust to outliers."""
    from scipy.optimize import least_squares
    m = q.mean(0); ray = m - cam; ray /= np.linalg.norm(ray)
    c0 = m + ray * 0.6 * R_BALL
    if r is None:
        s = least_squares(lambda x: np.linalg.norm(q - x[:3], axis=1) - x[3], [*c0, R_BALL], loss="soft_l1", f_scale=0.002).x
        return s[:3], float(s[3])
    s = least_squares(lambda x: np.linalg.norm(q - x, axis=1) - r, c0, loss="soft_l1", f_scale=0.002).x
    return s, r


def find_ball(obs, table=None, min_above=0.012, max_above=0.09, ignore=None):
    """Returns {center (level), center_pelvis, radius, n, table} or None."""
    d, P, L, T = cloud(obs)
    t = table or find_table(d, P)
    if t is None:
        return None
    co = t["plane"]
    h = P[..., 2] - (P[..., 0] * co[0] + P[..., 1] * co[1] + co[2])
    m = (d > 0.1) & (h > min_above) & (h < max_above) & (P[..., 0] > t["x_near"] - 0.02) & (P[..., 0] < t["x_far"] + 0.02)
    if ignore is not None:
        for c, rad in ignore:
            m &= np.linalg.norm(P - np.asarray(c), axis=-1) > rad
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    cam = L @ T[:3, 3]
    best = None
    for i in range(1, n):
        if st[i, 4] < 60:
            continue
        q = P[lab == i]
        c, r = fit_sphere(q, cam)
        res = float(np.median(abs(np.linalg.norm(q - c, axis=1) - r)))
        hc = c[2] - (c[0] * co[0] + c[1] * co[1] + co[2])
        good = 0.02 < r < 0.05 and res < 0.003
        cand = {"center": c, "center_pelvis": L.T @ c, "radius": r, "res": res, "n": int(st[i, 4]),
                "height": float(hc), "bbox": st[i, :4].tolist(), "good": good, "table": t}
        if good and (best is None or cand["n"] > best["n"]):
            best = cand
    return best


def chroma(rgb):
    x = rgb.astype(float) + 4.0
    return x / x.sum(-1, keepdims=True)


class BallTracker:
    """First sight by geometry; afterwards by learned colour + a fixed-radius sphere fit near the
    prediction, which still works when the hand hides most of the ball."""

    def __init__(self):
        self.col = None; self.r = R_BALL; self.c = None; self.n = 0; self.seen = False; self.table = None

    def acquire(self, obs):
        b = find_ball(obs)
        if b is None:
            return False
        d, P, L, T = cloud(obs); ch = chroma(np.load(obs["rgb_npy"]))
        m = abs(np.linalg.norm(P - b["center"], axis=-1) - b["radius"]) < 0.004
        self.col = np.median(ch[m], 0); self.spread = max(0.03, 3 * float(np.median(np.linalg.norm(ch[m] - self.col, axis=1))))
        self.r = float(np.clip(b["radius"], 0.030, 0.037)); self.c = b["center"]; self.n = b["n"]; self.table = b["table"]; self.seen = True
        self.bg = float(np.linalg.norm(np.median(ch[(abs(P[..., 2] - b["table"]["z"]) < 0.01)], 0) - self.col))
        return True

    def update(self, obs, pred=None, gate=0.07, min_n=80):
        """New centre (level frame) or None. self.c keeps the last good value."""
        from scipy.optimize import least_squares
        pred = self.c if pred is None else pred
        d, P, L, T = cloud(obs); ch = chroma(np.load(obs["rgb_npy"]))
        tol = min(self.spread, 0.6 * self.bg)
        m = (d > 0.08) & (np.linalg.norm(P - pred, axis=-1) < self.r + gate) & (np.linalg.norm(ch - self.col, axis=-1) < tol)
        k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        self.seen = False; self.n = 0
        if k < 2:
            return None
        i = 1 + int(np.argmax(st[1:, 4]))
        if st[i, 4] < min_n:
            return None
        q = P[(lab == i)]; cam = L @ T[:3, 3]
        if len(q) > 1500:
            q = q[:: len(q) // 1500 + 1]
        m0 = q.mean(0); ray = m0 - cam; ray /= np.linalg.norm(ray); w = 0.02 * np.sqrt(len(q))
        s = least_squares(lambda x: np.r_[np.linalg.norm(q - x, axis=1) - self.r, w * (x - pred) * 0.2], m0 + ray * 0.6 * self.r, loss="soft_l1", f_scale=0.002).x
        if np.median(abs(np.linalg.norm(q - s, axis=1) - self.r)) > 0.003:
            return None
        self.c = s; self.n = int(st[i, 4]); self.seen = True
        return s

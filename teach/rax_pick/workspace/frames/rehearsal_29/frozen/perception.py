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


def snapshot(obs):
    d, P, L, T = cloud(obs)
    return {"g": cv2.cvtColor(np.load(obs["rgb_npy"]), cv2.COLOR_RGB2GRAY), "d": d, "P": P, "id": obs["rgb_npy"]}


def scene_motion(ref, obs, tol=0.012):
    """(R, t) taking level-frame points of the ref frame to the current one, from floor and table
    corners followed by optical flow and lifted with depth; RANSAC drops the moving arm and shadows."""
    a, b = ref, snapshot(obs)
    p0 = cv2.goodFeaturesToTrack(a["g"], 300, 0.01, 8)
    if p0 is None:
        return None
    p1, ok, _ = cv2.calcOpticalFlowPyrLK(a["g"], b["g"], p0, None, winSize=(21, 21), maxLevel=4)
    pb, ok2, _ = cv2.calcOpticalFlowPyrLK(b["g"], a["g"], p1, None, winSize=(21, 21), maxLevel=4)
    p0, p1, pb = p0[:, 0], p1[:, 0], pb[:, 0]
    k = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(p0 - pb, axis=1) < 0.7)
    h, w = a["g"].shape
    for q in (p0, p1):
        k &= (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3)
    p0, p1 = p0[k], p1[k]
    if len(p0) < 8:
        return None

    def lift(s, p):
        u = np.round(p).astype(int); d = s["d"][u[:, 1], u[:, 0]]
        # local depth range: corners on a depth edge are useless
        n = np.stack([s["d"][u[:, 1] + dy, u[:, 0] + dx] for dy in (-2, 0, 2) for dx in (-2, 0, 2)])
        X = s["P"][u[:, 1], u[:, 0]]
        return X, (d > 0.1) & (n.min(0) > 0.1) & (n.max(0) - n.min(0) < 0.06)
    A, ga = lift(a, p0); B, gb = lift(b, p1); g = ga & gb; A, B = A[g], B[g]
    if len(A) < 8:
        return None

    def rigid(A, B):
        ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
        return R, cb - R @ ca
    rng = np.random.default_rng(0); best = None
    for _ in range(150):
        i = rng.choice(len(A), 3, replace=False); R, t = rigid(A[i], B[i])
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 8:
        return None
    for _ in range(3):
        R, t = rigid(A[best], B[best]); best = np.linalg.norm(A @ R.T + t - B, axis=1) < tol
        if best.sum() < 8:
            return None
    return (R, t, int(best.sum())) if np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) < 25 else None


class BallTracker:
    """First sight by geometry; afterwards by learned colour + a fixed-radius sphere fit near the
    prediction, which still works when the hand hides most of the ball."""

    def __init__(self):
        self.col = None; self.r = R_BALL; self.c = None; self.n = 0; self.seen = False; self.table = None; self.ref = None; self.ref_c = None; self.pred = None; self.anchor_ok = None; self.frac = 0.0

    def acquire(self, obs):
        b = find_ball(obs)
        if b is None:
            return False
        d, P, L, T = cloud(obs); ch = chroma(np.load(obs["rgb_npy"]))
        m = abs(np.linalg.norm(P - b["center"], axis=-1) - b["radius"]) < 0.004
        self.col = np.median(ch[m], 0); self.spread = max(0.03, 3 * float(np.median(np.linalg.norm(ch[m] - self.col, axis=1))))
        self.r = float(np.clip(b["radius"], 0.030, 0.037)); self.c = b["center"]; self.n = b["n"]; self.table = b["table"]; self.seen = True
        self.ref, self.ref_c = snapshot(obs), self.c.copy()
        self.bg = float(np.linalg.norm(np.median(ch[(abs(P[..., 2] - b["table"]["z"]) < 0.01)], 0) - self.col))
        return True

    def update(self, obs):
        """Ball centre in the current level frame. The pelvis (and its frame) sways by centimetres, so
        while the ball is hidden its last seen position is carried along with the static scene."""
        if self.ref is not None:
            m = scene_motion(self.ref, obs)
            pred = self.c if m is None else m[0] @ self.ref_c + m[1]
            self.anchor_ok = m is not None
        else:
            pred = self.c
        self.pred = pred
        c = self._fit(obs, pred)
        if c is None:
            self.c = pred; self.frac = 0.0
            return None
        # a thin visible sliver gives a biased centre: trust the fit by the visible share of the disc
        K = np.array(obs["camera_intrinsics"]); Tc = np.array(obs["camera_pose_pelvis"])
        z = (np.linalg.inv(Tc) @ np.r_[np.array(obs["level_from_pelvis"]).T @ c, 1])[2]
        self.frac = self.n / (np.pi * (K[0, 0] * self.r / z) ** 2)
        w = float(np.clip((self.frac - 0.15) / 0.35, 0, 1)) if self.anchor_ok else 1.0
        self.c = pred + w * (c - pred)
        if w > 0.3:
            self.ref, self.ref_c = snapshot(obs), self.c.copy()
        return self.c

    def reacquire(self, r):
        """Wider search by colour around the hand after the ball may have rolled."""
        r.observe(); m = self._fit(r.obs, self.c, gate=0.15)
        if m is None:
            return False
        self.c = m; self.ref, self.ref_c = snapshot(r.obs), m.copy()
        return abs(m[2] - self.table["z"] - self.r) < 0.04

    def _fit(self, obs, pred, gate=0.05, min_n=200):
        from scipy.optimize import least_squares
        pred = self.c if pred is None else pred
        d, P, L, T = cloud(obs); ch = chroma(np.load(obs["rgb_npy"]))
        tol = min(self.spread, 0.6 * self.bg)
        m = (d > 0.08) & (np.linalg.norm(P - pred, axis=-1) < self.r + gate) & (np.linalg.norm(ch - self.col, axis=-1) < tol)
        m &= P[..., 2] > pred[2] - self.r + 0.008          # above the table, whatever its colour
        k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        self.seen = False; self.n = 0
        if k < 2:
            return None
        i = 1 + int(np.argmax(st[1:, 4]))
        if st[i, 4] < min_n:
            return None
        q = P[lab == i]; cam = L @ T[:3, 3]; step = max(1, len(q) // 1500)
        q = q[::step]
        m0 = q.mean(0); ray = m0 - cam; ray /= np.linalg.norm(ray); c = m0 + ray * 0.6 * self.r
        for rnd in range(3):        # refit on inliers: drops hand pixels of a similar colour
            w = 0.004 * np.sqrt(len(q))
            c = least_squares(lambda x: np.r_[np.linalg.norm(q - x, axis=1) - self.r, w * (x - pred)], c, loss="soft_l1", f_scale=0.002).x
            res = abs(np.linalg.norm(q - c, axis=1) - self.r); keep = res < 0.004
            if rnd < 2 and keep.sum() * step >= min_n / 2:
                q = q[keep]
        n = int((res < 0.004).sum()) * step
        if n < min_n or np.median(res) > 0.003:
            return None
        self.n = n; self.seen = True
        return c

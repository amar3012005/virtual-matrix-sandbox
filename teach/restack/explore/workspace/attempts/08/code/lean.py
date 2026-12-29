"""How crooked does a round part hang in my hand?  One straight axis through rings of unknown but constant radius, fitted to the visible points."""
import numpy as np


def axis(P, foot_z, R=None, step=.01):
    """dict(lean (deg towards +x, +y, of the upper end), foot (x, y) at foot_z, miss (m), n, span, side) or None"""
    if len(P) < 120: return None
    P = P[P[:, 2] < np.percentile(P[:, 2], 99.5) - .014]                  # not the top face
    if len(P) < 120: return None
    b = np.floor((P[:, 2] - P[:, 2].min()) / step).astype(int); keep = []
    rng = np.random.default_rng(0)
    for i in np.unique(b):
        k = np.flatnonzero(b == i)
        if len(k) >= 25: keep.append(rng.choice(k, min(60, len(k)), replace=False))
    if len(keep) < 4: return None
    k = np.concatenate(keep); ring = np.concatenate([np.full(len(q), i) for i, q in enumerate(keep)]); q = P[k]; m = len(keep); t = q[:, 2] - foot_z
    x = np.array([np.median(q[:, 0]), np.percentile(q[:, 1], 90) - (R or .03) * .9, 0., 0.]); r = np.full(m, .025)
    for it in range(40):
        dx, dy = q[:, 0] - x[0] - x[2] * t, q[:, 1] - x[1] - x[3] * t; d = np.maximum(np.hypot(dx, dy), 1e-4); e = d - r[ring]; w = 1 / np.maximum(np.abs(e), .001)
        A = np.zeros((len(q) + m, 4 + m)); A[:len(q), 0], A[:len(q), 1], A[:len(q), 2], A[:len(q), 3] = -dx / d, -dy / d, -dx / d * t, -dy / d * t; A[np.arange(len(q)), 4 + ring] = -1.; B = -e.copy()
        W = np.sqrt(np.concatenate([w, np.full(m, 200.)])); A[np.arange(len(q), len(q) + m), 4 + np.arange(m)] = 1.; B = np.concatenate([B, np.clip(r, .015, .04) - r])
        s = np.linalg.lstsq(A * W[:, None], B * W, rcond=None)[0]; s = np.clip(s, -.02, .02) if it < 8 else s; s[2:4] = np.clip(s[2:4], -.2, .2); x += s[:4]; r += s[4:]
        if np.abs(s).max() < 1e-5: break
    if not np.isfinite(x).all(): return None
    return dict(lean=(float(np.degrees(np.arctan(x[2]))), float(np.degrees(np.arctan(x[3])))), foot=(float(x[0]), float(x[1])), miss=float(np.median(np.abs(e))), n=int(len(P)), span=float(np.ptp(t)), rings=np.round(r, 3).tolist())


def faces(P):
    """how the bracket leans, from its flat faces: dict(lean, miss, n, flat (points on its lying plate), up) or None"""
    if len(P) < 150: return None
    rng = np.random.default_rng(0); Q = P if len(P) < 2500 else P[rng.choice(len(P), 2500, replace=False)]; A = 1e-3 * np.eye(3); up = np.array([0., 0., 1.]); B = 1e-3 * up; got = 0; flat = 0; N = len(Q); miss = 0.
    for _ in range(4):
        if len(Q) < 60: break
        i = rng.integers(0, len(Q), (300, 3)); a = Q[i[:, 0]]; n = np.cross(Q[i[:, 1]] - a, Q[i[:, 2]] - a); l = np.linalg.norm(n, axis=1); a, n = a[l > 1e-5], n[l > 1e-5] / l[l > 1e-5, None]
        if not len(n): break
        inside = np.abs(n @ Q.T - np.sum(n * a, 1)[:, None]) < .0025; k = inside[np.argmax(inside.sum(1))]; q = Q[k]; Q = Q[~k]
        if len(q) < 60: break
        w, V = np.linalg.eigh(np.cov((q - q.mean(0)).T)); m = V[:, 0]
        if w[1] < 3e-3 ** 2: continue                                     # only a line
        if abs(m[2]) > .9: m = m * np.sign(m[2]); A += len(q) / N * np.eye(3); B = B + len(q) / N * m; flat += len(q)
        elif abs(m[2]) < .35: A += len(q) / N * np.outer(m, m)
        else: continue
        got += len(q); miss = max(miss, float(np.sqrt(w[0])))
    if got < 100: return None
    u = np.linalg.solve(A, B); u /= np.linalg.norm(u)
    return dict(lean=(float(np.degrees(np.arctan2(u[0], u[2]))), float(np.degrees(np.arctan2(u[1], u[2])))), miss=miss, n=got, flat=flat)

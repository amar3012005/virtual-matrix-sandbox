"""How many cameras does it take?  Multi-view triangulation vs the single-camera estimators on the Panoptic bench (teach/mvbench.py cache).
For each frame and each trial a subset of k cameras is chosen (spread around the person, or clustered within ~35 deg); the 3D joints are triangulated from those k
cameras' RTMW 2D keypoints only (known calibration) and scored against ground truth triangulated from the 14+ cameras NOT in the subset (held out, so the
subset never sees its own ground truth).  k = 1 rows use the single-camera hybrid estimator (RTMW 2D + MediaPipe-lite depth) on the same cameras.
Score = arm bone-direction error in the robot pipeline's body frame (deg, upper arm / forearm), same as mvbench."""
import pickle, sys
import numpy as np
from teach import mvbench as M, rtm3d as R
C = pickle.load(open(M.CACHE, "rb")); frames = sorted({f for f, _ in C})


def tri(f, cams, thr=8.0, min_sc=0.3, ransac=True):
    out = np.full((13, 3), np.nan); obs_all = [(i, C[(f, i)]["rtm"]) for i in cams if "rtm" in C.get((f, i), {})]
    for j, c in enumerate(M.COCO_J):
        obs = [(M.P_of(f, i)[0], p["k2"][c], p["sc"][c]) for i, p in obs_all if p["sc"][c] > min_sc]
        if len(obs) < 2: continue
        def dlt(sel):
            A = []
            for P, x, w in sel: A += [w * (x[0] * P[2] - P[0]), w * (x[1] * P[2] - P[1])]
            X = np.linalg.svd(np.array(A))[2][-1]; return X[:3] / X[3]
        out[j] = dlt(obs)
        if ransac and len(obs) >= 4:
            def err(X, P, x): h = P @ np.append(X, 1); return np.linalg.norm(h[:2] / h[2] - x)
            rng = np.random.default_rng(0); best = None
            for _ in range(40):
                a, b = rng.choice(len(obs), 2, replace=False); X = dlt([obs[a], obs[b]]); inl = [o for o in obs if err(X, o[0], o[1]) < thr]
                if best is None or len(inl) > len(best): best = inl
            if len(best) >= 3: out[j] = dlt(best)
    return out


def hybrid1(rec):
    p = rec["rtm"]; w = rec["lite"][1].copy(); k2 = p["k2"]; sh = (w[11, :2] + w[12, :2]) / 2; hp = (w[23, :2] + w[24, :2]) / 2; tm = np.linalg.norm(sh - hp)
    k = np.linalg.norm((k2[5] + k2[6]) / 2 - (k2[11] + k2[12]) / 2) / max(tm, 1e-6); out = w.copy(); root = (k2[11] + k2[12]) / 2
    for c, m in R.MAP.items(): out[m, :2] = (k2[c] - root) / k
    return out


def az_of(f, i, Xc):
    P, T = M.P_of(f, i); cp = -T[:3, :3].T @ T[:3, 3]; d = cp - Xc; return np.degrees(np.arctan2(d[1], d[0])) % 360 if True else 0


def main(trials=8):
    rng = np.random.default_rng(1); res = {}
    for f in frames:
        Xfull, nv, _ = M.triangulate(f, C)
        if np.isnan(Xfull).any(): continue
        cams = [i for i, _ in M.cams_of(f)]; ctr = Xfull.mean(0)
        # world 'up' from the GT; azimuth about it
        up = (Xfull[1:3].mean(0) - Xfull[7:9].mean(0)); up /= np.linalg.norm(up); e1 = np.cross(up, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
        az = {}
        for i in cams:
            P, T = M.P_of(f, i); cp = -T[:3, :3].T @ T[:3, 3] - ctr; az[i] = np.degrees(np.arctan2(cp @ e2, cp @ e1)) % 360
        for k in (1, 2, 3, 4, 6):
            for mode in (("spread", "clustered") + (("ortho90",) if k == 2 else ()) if k > 1 else ("spread",)):
                for t in range(trials):
                    if mode in ("spread", "ortho90"):
                        a0 = rng.uniform(0, 360); tg = [(a0 + (90 if mode == "ortho90" else 360 / k) * q) % 360 for q in range(k)]
                        sel = []
                        for g in tg:
                            c_ = min([c for c in cams if c not in sel], key=lambda c: min(abs(az[c] - g), 360 - abs(az[c] - g))); sel.append(c_)
                    else:
                        a0 = rng.uniform(0, 360); near = sorted(cams, key=lambda c: min(abs(az[c] - a0), 360 - abs(az[c] - a0)))[:max(k + 3, 5)]; sel = list(rng.choice(near, k, replace=False))
                    rest = [c for c in cams if c not in sel]; Xgt = tri(f, rest)
                    if np.isnan(Xgt).any(): continue
                    P0, T0 = M.P_of(f, sel[0]); gb = M.bones_body(M.gt_in_cam(Xgt, T0))
                    try:
                        if k == 1:
                            rec = C.get((f, sel[0]), {})
                            if "rtm" not in rec or "lite" not in rec: continue
                            eb = M.bones_body(hybrid1(rec))
                        else:
                            Xs = tri(f, sel, min_sc=0.1)
                            if np.isnan(Xs).any(): continue
                            eb = M.bones_body(M.gt_in_cam(Xs, T0))
                    except Exception: continue
                    e = [np.mean([M.ang(eb[s][q], gb[s][q]) for s in eb]) for q in (0, 1)]; res.setdefault((k, mode), []).append(e)
    print("held-out multi-view test: arm bone-direction error (deg, upper arm / forearm); mean | 90th percentile | n")
    for key in sorted(res):
        A = np.array(res[key]); print("  %d camera%s %-9s %5.1f / %5.1f | p90 %5.1f / %5.1f | n=%d" % (key[0], " " if key[0] == 1 else "s", key[1], *A.mean(0), *np.percentile(A, 90, axis=0), len(A)))
    pickle.dump(res, open("teach/out/mvk_res.pkl", "wb"))


if __name__ == "__main__": main()

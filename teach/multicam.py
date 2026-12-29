"""Multi-camera front end: N synchronized videos + calibration -> metric 3D body joints in the MediaPipe-33 layout that the rest of the chain already consumes.

Why: on the Panoptic bench (teach/mvk.py) three well-spread cameras cut arm-direction error from ~16/20 deg (one camera) to ~6/7 deg; two cameras need ~90 deg between them,
two opposed cameras are worse than one.
Pipeline per frame: RTMW whole-body 2D in every camera (rtmlib) -> per-joint DLT triangulation with RANSAC (reprojection gate scaled to the image size) -> root-centred
metric joints in a canonical frame (x = subject's left, y = DOWN, z = away from the viewer; same axes as MediaPipe world landmarks, so body_frame / arm_targets / leg_targets
work unchanged).  The world 'up' comes from the calibration (--up, e.g. a floor board) or, by default, from the subject's own hip->shoulder vector (median over the clip).
Single subject: in every camera the person with the highest torso-keypoint score is used, then reprojection inliers reject wrong picks.
Calibration file (JSON): {"cams": [{"K": 3x3, "R": 3x3, "t": [3], "name": "..."}], "up": [x,y,z] optional}, world->camera: x_cam = R x_world + t, metres.
Run: .venv/bin/python -m teach.multicam CALIB.json VIDEO1 VIDEO2 [VIDEO3 ...] [--secs N] [--offsets 0,0,3]   (prints a summary; imitate.py --cams/--calib uses extract_pose_multicam)"""
import os, sys, json, time
import numpy as np, cv2
from teach import rtm3d as R

COCO_J = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 19, 22]      # body + big toes + heels (WholeBody ids)
MP_OF = {0: 0, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28, 19: 29, 22: 30, 17: 31, 20: 32}


def load_calib(path):
    c = json.load(open(path)); cams = []
    for k in c["cams"]:
        K = np.array(k["K"], float); Rm = np.array(k["R"], float); t = np.array(k["t"], float).reshape(3); cams.append(dict(K=K, R=Rm, t=t, P=K @ np.hstack([Rm, t[:, None]]), name=k.get("name", "")))
    return cams, (np.array(c["up"], float) if "up" in c else None)


def triangulate_joint(obs, thr, iters=40, seed=0):
    """obs: list of (P 3x4, xy, weight). Returns (X or None, inlier count, mean reprojection)."""
    if len(obs) < 2: return None, 0, np.nan
    def dlt(sel):
        A = []
        for P, x, w in sel: A += [w * (x[0] * P[2] - P[0]), w * (x[1] * P[2] - P[1])]
        X = np.linalg.svd(np.array(A))[2][-1]; return X[:3] / X[3]
    def err(X, P, x): h = P @ np.append(X, 1); return np.linalg.norm(h[:2] / h[2] - x) if h[2] > 0 else 1e9
    if len(obs) == 2: X = dlt(obs); return X, 2, float(np.mean([err(X, o[0], o[1]) for o in obs]))
    rng = np.random.default_rng(seed); best = None
    for _ in range(iters):
        a, b = rng.choice(len(obs), 2, replace=False); X = dlt([obs[a], obs[b]]); inl = [o for o in obs if err(X, o[0], o[1]) < thr]
        if best is None or len(inl) > len(best): best = inl
    if len(best) < 2: return None, 0, np.nan
    X = dlt(best)
    for _ in range(2):
        inl = [o for o in obs if err(X, o[0], o[1]) < thr]
        if len(inl) >= 2: X = dlt(inl)
    return X, len(inl), float(np.mean([err(X, o[0], o[1]) for o in inl]))


def read_synced(videos, max_s, offsets=None):
    caps = [cv2.VideoCapture(v) for v in videos]; fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0; offsets = offsets or [0] * len(caps)
    for c, o in zip(caps, offsets): c.set(cv2.CAP_PROP_POS_FRAMES, o)
    n = int(min(min(c.get(cv2.CAP_PROP_FRAME_COUNT) - o for c, o in zip(caps, offsets)), max_s * fps)); return caps, fps, n


def extract_pose_multicam(videos, calib_path, max_s, offsets=None, up=None, min_score=0.3, thr_frac=0.0125, verbose=True):
    cams, up_cal = load_calib(calib_path); assert len(cams) == len(videos), "one calibration entry per video"
    caps, fps, n = read_synced(videos, max_s, offsets); up = up if up is not None else up_cal
    X3 = np.full((n, 17, 3), np.nan); NV = np.zeros((n, 17), int); RP = np.full((n, 17), np.nan); frames = []; t0 = time.time()
    for k in range(n):
        imgs = []
        for c in caps:
            ok, f = c.read()
            if not ok: f = None
            imgs.append(f)
        frames.append(imgs[0] if imgs[0] is not None else np.zeros((360, 640, 3), np.uint8)); per = []
        for ci, f in enumerate(imgs):
            if f is None: per.append(None); continue
            ps = R.persons(f); ps = [p for p in ps if np.mean(p["sc"][[5, 6, 11, 12]]) > 0.3]; per.append(max(ps, key=lambda q: np.mean(q["sc"][[5, 6, 11, 12]])) if ps else None)
        for j, cid in enumerate(COCO_J):
            obs = [(cams[ci]["P"], p["k2"][cid], p["sc"][cid]) for ci, p in enumerate(per) if p is not None and p["sc"][cid] > min_score]
            thr = thr_frac * max(frames[-1].shape[:2])
            X, nin, rp = triangulate_joint(obs, thr)
            if X is not None: X3[k, j] = X; NV[k, j] = nin; RP[k, j] = rp
    for c in caps: c.release()
    # canonical frame
    sh = (X3[:, 1] + X3[:, 2]) / 2; hp = (X3[:, 7] + X3[:, 8]) / 2; tv = sh - hp; ok = ~np.isnan(tv).any(1)
    u = np.nanmedian(tv[ok], 0) if up is None else np.array(up, float); u = u / np.linalg.norm(u)
    lr = np.nanmedian((X3[:, 1] - X3[:, 2])[ok], 0); xh = lr - u * (lr @ u); xh /= np.linalg.norm(xh); y = -u; z = np.cross(xh, y); B = np.stack([xh, y, z])      # rows: x (subject's left), y (down), z
    kpw = []; kp = []
    for k in range(n):
        if np.isnan(X3[k, [1, 2, 7, 8]]).any(): kpw.append(None); kp.append(None); continue
        Xc = (B @ (X3[k] - (X3[k, 7] + X3[k, 8]) / 2).T).T; w = np.zeros((33, 4))
        for j, cid in enumerate(COCO_J):
            if not np.isnan(Xc[j]).any(): w[MP_OF[cid], :3] = Xc[j]; w[MP_OF[cid], 3] = min(1.0, NV[k, j] / max(2.0, len(cams) * 0.6))
        kpw.append(w); kp.append(np.zeros((33, 4)))
    if verbose: print("multicam: %d cameras, %d frames @ %.1f fps, %.0f ms/frame | joints triangulated %.0f%% | median views per joint %d | mean reprojection %.1f px | subject found in %.0f%% of frames" % (
        len(cams), n, fps, 1000 * (time.time() - t0) / max(n, 1), 100 * np.mean(~np.isnan(X3[..., 0])), np.median(NV[NV > 0]) if (NV > 0).any() else 0, np.nanmean(RP), 100 * np.mean([w is not None for w in kpw])))
    return dict(fps=fps, frames=frames, kp=kp, kpw=kpw, pose_ms=1000 * (time.time() - t0) / max(n, 1), X3=X3, basis=B)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; secs = float(sys.argv[sys.argv.index("--secs") + 1]) if "--secs" in sys.argv else 10
    offs = [int(v) for v in sys.argv[sys.argv.index("--offsets") + 1].split(",")] if "--offsets" in sys.argv else None
    extract_pose_multicam(a[1:], a[0], secs, offs)

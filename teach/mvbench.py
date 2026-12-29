"""Real-human, multi-view pose benchmark (the one the robot-render bench could not be).
Data: Panoptic Studio 'boxes' sequence as preprocessed by the MV-Tracker project (ethz-vlg/mv3dpt-datasets on Hugging Face; 150 frames x 27 calibrated 640x360
cameras, one person; original Panoptic data is research-only).  Ground truth = 3D joints TRIANGULATED from many views (DLT + RANSAC on RTMW whole-body 2D keypoints,
reprojection inlier test), so every monocular estimator is scored against a 3D skeleton it never saw.  Each (frame, camera) is then one monocular test image.
Score = angle between estimator and GT bone directions in the BODY frame the robot pipeline uses (imitate.body_frame on the same joints), plus the raw camera-frame angle,
grouped by how far the camera is from the person's front (0 = facing the camera, 180 = back).
Run: .venv/bin/python -m teach.mvbench [stride]"""
import os, sys, json, pickle, time
import numpy as np, cv2
from teach import rtm3d as R, imitate as I

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "third_party", "panoptic_mv", "panoptic-multiview", "boxes"); CACHE = os.path.join(HERE, "out", "mvbench_cache.pkl")
META = json.load(open(os.path.join(D, "train_meta.json")))
MP_FOR_COCO = {0: 0, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}     # COCO body -> MediaPipe-33
COCO_J = list(MP_FOR_COCO)


def cams_of(f): return [(i, META["cam_id"][f][i]) for i in range(len(META["cam_id"][f]))]


def P_of(f, i):
    K = np.array(META["k"][f][i]); T = np.array(META["w2c"][f][i]); return K @ T[:3], T


def collect(frames):
    """2D keypoints + monocular 3D from RTMW3D, MediaPipe lite/heavy for every (frame, cam)."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    mk = lambda name: vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=os.path.join(ROOT, "models", f"pose_landmarker_{name}.task")), running_mode=vision.RunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=0.3))
    lm = {n: mk(n) for n in ("lite", "heavy")}; C = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    t0 = time.time()
    for f in frames:
        for i, cid in cams_of(f):
            if (f, i) in C: continue
            img = cv2.imread(os.path.join(D, "ims", META["fn"][f][i])); rec = {}
            ps = R.persons(img)
            if ps:
                p = max(ps, key=lambda q: np.mean(q["sc"][[5, 6, 11, 12]])); rec["rtm"] = p
            for n, m_ in lm.items():
                res = m_.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                if res.pose_landmarks: rec[n] = (np.array([[q.x, q.y, q.z, q.visibility] for q in res.pose_landmarks[0]]), np.array([[q.x, q.y, q.z, q.visibility] for q in res.pose_world_landmarks[0]]))
            C[(f, i)] = rec
        pickle.dump(C, open(CACHE, "wb")); print("frame", f, "%.0fs" % (time.time() - t0), flush=True)
    return C


def triangulate(f, C, thr=6.0):
    """3D positions of the 13 body joints from RTMW 2D in all cameras: RANSAC over camera pairs, refit on inliers. Returns (13,3) world, per-joint views used, reprojection px."""
    out = np.full((13, 3), np.nan); nv = np.zeros(13, int); rp = np.full(13, np.nan); cams = [(i, C[(f, i)]["rtm"]) for i, _ in cams_of(f) if "rtm" in C.get((f, i), {})]
    for j, c in enumerate(COCO_J):
        obs = [(P_of(f, i)[0], p["k2"][c], p["sc"][c]) for i, p in cams if p["sc"][c] > 0.5]
        if len(obs) < 4: continue
        def dlt(sel):
            A = []
            for P, x, w in sel: A += [w * (x[0] * P[2] - P[0]), w * (x[1] * P[2] - P[1])]
            X = np.linalg.svd(np.array(A))[2][-1]; return X[:3] / X[3]
        def err(X, P, x): h = P @ np.append(X, 1); return np.linalg.norm(h[:2] / h[2] - x)
        best = None; rng = np.random.default_rng(0)
        for _ in range(60):
            a, b = rng.choice(len(obs), 2, replace=False); X = dlt([obs[a], obs[b]]); inl = [o for o in obs if err(X, o[0], o[1]) < thr]
            if best is None or len(inl) > len(best): best = inl
        if len(best) >= 4:
            X = dlt(best)
            for _ in range(2): inl = [o for o in obs if err(X, o[0], o[1]) < thr]; X = dlt(inl) if len(inl) >= 4 else X
            out[j] = X; nv[j] = len(inl); rp[j] = np.mean([err(X, o[0], o[1]) for o in inl])
    return out, nv, rp


def gt_in_cam(Xw, T):
    """world joints -> MediaPipe-33 layout in the camera frame (x right, y down, z away), root-centred metres; the world units are metres in Panoptic."""
    Xc = (T[:3, :3] @ Xw.T).T + T[:3, 3]; w = np.zeros((33, 4))
    for j, c in enumerate(COCO_J): w[MP_FOR_COCO[c], :3] = Xc[j]; w[MP_FOR_COCO[c], 3] = 1.0
    root = (w[23, :3] + w[24, :3]) / 2; w[:, :3] -= root; return w


def ang(a, b): return np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))


def bones_body(w):
    """arm bone directions in the robot pipeline's body frame (what the IK receives)."""
    Bm = I.body_frame(w); out = {}
    for s in ("left", "right"):
        el, wr, _ = I.arm_targets(w, Bm, s); out[s] = (el / np.linalg.norm(el), (wr - el) / np.linalg.norm(wr - el))
    return out


def main():
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 5; frames = list(range(0, 150, stride)); C = collect(frames); rows = []; gtq = []
    for f in frames:
        Xw, nv, rp = triangulate(f, C)
        if np.isnan(Xw).any(): continue
        gtq.append((np.median(nv), np.nanmean(rp)))
        # person facing (horizontal) and up in world from the GT itself
        up = (Xw[1:3].mean(0) - Xw[7:9].mean(0)); up /= np.linalg.norm(up); lr = Xw[1] - Xw[2]; fwd = np.cross(lr, up); fwd -= up * (fwd @ up); fwd /= np.linalg.norm(fwd)
        for i, cid in cams_of(f):
            rec = C.get((f, i), {}); P, T = P_of(f, i); cam_pos = -T[:3, :3].T @ T[:3, 3]; cp = Xw[7:9].mean(0)
            to_cam = cam_pos - cp; to_cam -= up * (to_cam @ up); view = ang(fwd, to_cam)                     # 0 = camera in front of the person
            gt = gt_in_cam(Xw, T)
            try: gb = bones_body(gt)
            except Exception: continue
            res = dict(f=f, cam=cid, view=view, dist=np.linalg.norm(to_cam))
            for name in ("rtm", "lite", "heavy"):
                if name not in rec: res[name] = None; continue
                w = R.to_mp(rec["rtm"], (640, 360))[0] if name == "rtm" else rec[name][1].copy()
                if name != "rtm": w[:, 3] = np.minimum(w[:, 3], 1)
                try: eb = bones_body(w)
                except Exception: res[name] = None; continue
                res[name] = [np.mean([ang(eb[s][0], gb[s][0]) for s in eb]), np.mean([ang(eb[s][1], gb[s][1]) for s in eb])]
            rows.append(res)
    pickle.dump(rows, open(os.path.join(HERE, "out", "mvbench_rows.pkl"), "wb"))
    print("GT quality: median views per joint %.0f, mean reprojection %.2f px (frames %d)" % (np.median([g[0] for g in gtq]), np.mean([g[1] for g in gtq]), len(gtq)))
    bins = [(0, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 181)]
    print("body-frame arm bone error, degrees (upper arm / forearm), by camera angle from the person's front; n = test images; detection rate in brackets")
    print("%-12s %6s | %-22s | %-22s | %-22s" % ("view angle", "n", "MediaPipe lite", "MediaPipe heavy", "RTMW3D-x"))
    for lo, hi in bins + [(0, 181)]:
        sel = [r for r in rows if lo <= r["view"] < hi]
        if not sel: continue
        cell = lambda n: ("%4.1f / %4.1f [%3.0f%%]" % (*np.mean([r[n] for r in sel if r[n]], 0), 100 * np.mean([r[n] is not None for r in sel]))) if any(r[n] for r in sel) else "n/a"
        print("%-12s %6d | %-22s | %-22s | %-22s" % ("%d-%d%s" % (lo, hi if hi < 181 else 180, " ALL" if (lo, hi) == (0, 181) else ""), len(sel), cell("lite"), cell("heavy"), cell("rtm")))


if __name__ == "__main__": main()

"""End-to-end test of the multi-camera front end on Panoptic: 3 spread cameras written out as ordinary mp4 files + a calibration json, run through
multicam.extract_pose_multicam, scored per frame against ground truth triangulated from 8 held-out cameras, next to the single-camera hybrid estimator on each of the 3 videos.
Run: .venv/bin/python -m teach.mc_test"""
import os, sys, json, pickle
import numpy as np, cv2
from teach import mvbench as M, multicam as MC, imitate as I, rtm3d as R

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out", "mc"); os.makedirs(OUT, exist_ok=True)
NF = 150; NS = 5.0


def write_rig(cam_ids, name):
    """mp4 per camera + calib json (frame-0 calibration; the Panoptic cameras are static)."""
    vids = []; cams = []
    for i in cam_ids:
        p = os.path.join(OUT, f"{name}_cam{i}.mp4"); vids.append(p)
        if not os.path.exists(p):
            vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
            for f in range(NF): vw.write(cv2.imread(os.path.join(M.D, "ims", M.META["fn"][f][i])))
            vw.release()
        T = np.array(M.META["w2c"][0][i]); cams.append(dict(K=M.META["k"][0][i], R=T[:3, :3].tolist(), t=T[:3, 3].tolist(), name=f"cam{i}"))
    cp = os.path.join(OUT, f"{name}_calib.json"); json.dump(dict(cams=cams), open(cp, "w")); return vids, cp


def choose(k, seed=0):
    C = pickle.load(open(M.CACHE, "rb")); Xw = next(x for x in (M.triangulate(f, C)[0] for f in (10, 20, 30, 40, 50, 60)) if not np.isnan(x[[1, 2, 7, 8]]).any()); Xw = np.nan_to_num(Xw, nan=float(np.nanmean(Xw))); cams = [i for i, _ in M.cams_of(0)]; ctr = Xw.mean(0)
    up = (Xw[1:3].mean(0) - Xw[7:9].mean(0)); up /= np.linalg.norm(up); e1 = np.cross(up, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1); az = {}
    for i in cams:
        T = np.array(M.META["w2c"][0][i]); cp = -T[:3, :3].T @ T[:3, 3] - ctr; az[i] = np.degrees(np.arctan2(cp @ e2, cp @ e1)) % 360
    rng = np.random.default_rng(seed); a0 = rng.uniform(0, 360); sel = []
    for q in range(k): g = (a0 + 360 * q / k) % 360; sel.append(min([c for c in cams if c not in sel], key=lambda c: min(abs(az[c] - g), 360 - abs(az[c] - g))))
    return sel, cams


def to_kpw(X3, B):
    out = []
    for k in range(len(X3)):
        if np.isnan(X3[k, [1, 2, 7, 8]]).any(): out.append(None); continue
        Xc = (B @ (X3[k] - (X3[k, 7] + X3[k, 8]) / 2).T).T; w = np.zeros((33, 4))
        for j, cid in enumerate(MC.COCO_J):
            if not np.isnan(Xc[j]).any(): w[MC.MP_OF[cid], :3] = Xc[j]; w[MC.MP_OF[cid], 3] = 1
        out.append(w)
    return out


def arm_err(kpw, gt_kpw):
    e = []
    for w, g in zip(kpw, gt_kpw):
        if w is None or g is None: continue
        try: eb = M.bones_body(w); gb = M.bones_body(g)
        except Exception: continue
        v = [np.nanmean([M.ang(eb[s][q], gb[s][q]) for s in eb]) for q in (0, 1)]
        if not np.isnan(v).any(): e.append(v)
    return np.array(e)


def main():
    sel, cams = choose(3); held = [c for c in cams if c not in sel]; held = [held[i] for i in np.linspace(0, len(held) - 1, 8).astype(int)]; print("rig cameras", sel, "| held-out GT cameras", held)
    vids, cp = write_rig(sel, "rig3s"); gvids, gcp = write_rig(held, "gt8")
    cache = os.path.join(OUT, 'mc_cache.pkl'); CC = pickle.load(open(cache, 'rb')) if os.path.exists(cache) else {}
    if 'G' not in CC: CC['G'] = MC.extract_pose_multicam(gvids, gcp, NS, verbose=True); pickle.dump(CC, open(cache, 'wb'))
    G = CC['G']; gtB = G["basis"]; gt_kpw = to_kpw(G["X3"], gtB)
    if 'P3' not in CC: CC['P3'] = MC.extract_pose_multicam(vids, cp, NS, verbose=True); pickle.dump(CC, open(cache, 'wb'))
    P3 = CC['P3']; print('3-camera joints available: %.0f%% (frames with both arms complete: %.0f%%)' % (100 * np.mean(~np.isnan(P3['X3'][..., 0])), 100 * np.mean(~np.isnan(P3['X3'][:, [1, 2, 3, 4, 5, 6], 0]).any(1))))
    # the 3-camera result is expressed in its own canonical frame; bring it into the GT frame (same world coordinates) for a like-for-like comparison
    e3 = arm_err(to_kpw(P3["X3"], gtB), gt_kpw); print("3 cameras triangulated (spread): arm bone-direction error mean %.1f / %.1f deg, p90 %.1f / %.1f (n=%d frames)" % (*e3.mean(0), *np.percentile(e3, 90, axis=0), len(e3)))
    # same estimate through the actual front-end output (its own canonical frame, as the chain sees it)
    own = arm_err(P3["kpw"], [None if w is None else M.gt_in_cam(np.zeros((13, 3)), np.eye(4)) for w in gt_kpw]) if False else None
    for v, i in zip(vids, sel):
        if ('P1', i) not in CC: CC[('P1', i)] = R.extract_pose_hybrid(v, NS, None, os.path.join(M.ROOT, "models", "pose_landmarker_lite.task")); pickle.dump(CC, open(cache, 'wb'))
        P1 = CC[('P1', i)]
        T = np.array(M.META["w2c"][0][i]); R_ = T[:3, :3]; gts = []
        for k, g in enumerate(G["X3"]):
            if np.isnan(g[[1, 2, 7, 8]]).any(): gts.append(None); continue
            Xc = (R_ @ g.T).T + T[:3, 3]; w = np.zeros((33, 4))
            for j, cid in enumerate(MC.COCO_J):
                if not np.isnan(Xc[j]).any(): w[MC.MP_OF[cid], :3] = Xc[j]; w[MC.MP_OF[cid], 3] = 1
            w[:, :3] -= (w[23, :3] + w[24, :3]) / 2; gts.append(w)
        e1 = arm_err(P1["kpw"], gts); print("1 camera (cam %d) hybrid single-camera estimator: %.1f / %.1f deg, p90 %.1f / %.1f (n=%d)" % (i, *e1.mean(0), *np.percentile(e1, 90, axis=0), len(e1)))


if __name__ == "__main__": main()

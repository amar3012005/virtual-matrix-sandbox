"""Robot-render ground truth bench: RTMW3D vs MediaPipe arm bone-direction error (raw, per frame), several camera azimuths and z-scale/sign settings.
Uses the renders gt_<az>.mp4 written by teach.groundtruth_test (same known joint trajectory).  Robot renders, not humans: bounds the estimator, doesn't measure it on people."""
import os, sys, json, pickle
import numpy as np, mujoco, cv2
from teach import groundtruth_test as G, whole_body as W, imitate as I, rtm3d as R
from teach.dirik import DirIK
S = "/private/tmp/claude-501/s/181924356694/scratchpad"; NF = int(sys.argv[1]) if len(sys.argv) > 1 else 90


def truth():
    m = mujoco.MjModel.from_xml_path(W.XML); dik = DirIK(m, W.T); traj = G.trajectory(240, 30)
    for s in traj: traj[s] = np.clip(traj[s], dik.S[s]["lo"], dik.S[s]["hi"])
    return {s: [dik.dirs(s, traj[s][k]) for k in range(NF)] for s in traj}


def angerr(P, tr):
    out = []
    for k, Wl in enumerate(P["kpw"][:NF]):
        if Wl is None: continue
        Bm = I.body_frame(Wl)
        for s in tr:
            el, wr, _ = I.arm_targets(Wl, Bm, s); u = el / np.linalg.norm(el); v = (wr - el) / np.linalg.norm(wr - el); ut, vt = tr[s][k]
            out.append((np.degrees(np.arccos(np.clip(u @ ut, -1, 1))), np.degrees(np.arccos(np.clip(v @ vt, -1, 1)))))
    return np.mean(out, 0)


def main():
    tr = truth(); azs = [180, 150, 120, 90, 0]; cache = os.path.join(S, "rtm_cache.pkl"); C = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    for az in azs:
        if az in C: continue
        cap = cv2.VideoCapture(f"{S}/gt_{az}.mp4"); ps = []
        for _ in range(NF):
            ok, f = cap.read(); pp = R.persons(f); ps.append(max(pp, key=lambda p: np.mean(p["sc"][[5, 6, 11, 12]])) if pp else None)
        C[az] = ps; pickle.dump(C, open(cache, "wb"))
    def P_rtm(az, zs, zsc):
        k = []; 
        for p in C[az]: k.append(R.to_mp(p, (640, 480), zs, zsc)[0] if p is not None else None)
        return dict(kpw=k)
    print("MediaPipe lite (baseline) raw upper/forearm error deg:")
    base = {}
    for az in (azs if "--base" in sys.argv else []):
        P = I.extract_pose(f"{S}/gt_{az}.mp4", NF / 30.0, None, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "pose_landmarker_lite.task")); base[az] = angerr(P, tr); print("  az %3d: %s" % (az, np.round(base[az], 1)))
    print("RTMW3D-x raw error by z settings (mean over azimuths 180/150/120/90/0):")
    for zs in (1, -1):
        for zsc in (0.0, 0.5, 1.0, 1.5):
            e = {az: angerr(P_rtm(az, zs, zsc), tr) for az in azs}; print("  zsign %+d zscale %.1f: %s | mean %s" % (zs, zsc, "  ".join("%d:%s" % (az, np.round(e[az], 0).astype(int).tolist()) for az in azs), np.round(np.mean(list(e.values()), 0), 1)))
    print("MediaPipe lite mean over azimuths (from the earlier run): 27.0 / 32.3")


if __name__ == "__main__": main()

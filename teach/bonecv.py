"""Estimator consistency on REAL clips without ground truth: a true skeleton has constant bone lengths, so the frame-to-frame variation of
(bone length / 3D torso length) measures how wrong the depth is.  Compares MediaPipe (lite) and RTMW3D (z settings)."""
import sys, os, numpy as np
from teach import imitate as I, rtm3d as R
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BONES = {"upper arm L": (11, 13), "forearm L": (13, 15), "upper arm R": (12, 14), "forearm R": (14, 16), "thigh L": (23, 25), "shin L": (25, 27), "thigh R": (24, 26), "shin R": (26, 28)}


def cv(P, idx=None):
    rows = []
    for w in P["kpw"]:
        if w is None or min(w[[11, 12, 23, 24, 13, 14, 15, 16, 25, 26, 27, 28], 3]) < 0.5: continue
        tors = np.linalg.norm((w[11, :3] + w[12, :3]) / 2 - (w[23, :3] + w[24, :3]) / 2)
        rows.append([np.linalg.norm(w[a, :3] - w[b, :3]) / tors for a, b in BONES.values()])
    A = np.array(rows); return 100 * A.std(0) / A.mean(0), len(A)


if __name__ == "__main__":
    vid, secs = sys.argv[1], float(sys.argv[2]); stride = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    mp = I.extract_pose(vid, secs, None, os.path.join(ROOT, "models", "pose_landmarker_lite.task")); c, n = cv(mp); print("%s MediaPipe lite: n=%d  CV%% %s | mean %.1f" % (os.path.basename(vid), n, dict(zip(BONES, np.round(c, 1))), c.mean()))
    P = R.extract_pose_rtm(vid, secs, None, zsign=1, zscale=1.0, stride=stride)
    for zs in (0.0, 0.5, 1.0, 1.5):
        Q = dict(kpw=[None if w is None else w.copy() for w in P["kpw"]])
        for w in Q["kpw"]:
            if w is not None: w[:, 2] *= zs
        c, n = cv(Q); print("   RTMW3D zscale %.1f: n=%d CV%% mean %.1f  arms %.1f legs %.1f" % (zs, n, c.mean(), c[:4].mean(), c[4:].mean()))

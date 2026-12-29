#!/usr/bin/env python
"""Ground-truth check of the video -> arm-direction chain.  A G1 whose arm joints follow a KNOWN smooth trajectory is rendered from several camera
azimuths; the render goes through the same pose estimator + body frame + smoothing used for real videos, and the recovered bone directions are
compared with the true FK directions.  Caveat: the subject is a robot render, not a human, so this bounds the estimator error under easy
conditions (clean background, perfect lighting) rather than measuring it on real footage.
Run: .venv/bin/python -m teach.groundtruth_test
"""
import os, sys, json
import numpy as np, mujoco, cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from teach import whole_body as W  # noqa: E402
from teach import imitate as I  # noqa: E402
from teach.dirik import DirIK  # noqa: E402
T = W.T


def trajectory(n, fps, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(n) / fps
    q0 = {"left": np.array([-0.3, 0.5, 0.0, 0.9]), "right": np.array([-0.3, -0.5, 0.0, 0.9])}; out = {}
    for s in ("left", "right"):
        amp = np.array([0.9, 0.35, 0.5, 0.6]); f = rng.uniform(0.2, 0.6, 4); ph = rng.uniform(0, 6.28, 4)
        out[s] = q0[s] + amp * np.sin(2 * np.pi * f * t[:, None] + ph)
    return out


def main():
    fps, n = 30, 240; m = mujoco.MjModel.from_xml_path(W.XML); m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    d = mujoco.MjData(m); dik = DirIK(m, T); traj = trajectory(n, fps)
    qadr = {s: dik.S[s]["qadr"] for s in traj}
    for s in traj:   # clip to the joint ranges so the truth is reachable
        traj[s] = np.clip(traj[s], dik.S[s]["lo"], dik.S[s]["hi"])
    truth = {s: [] for s in traj}
    for k in range(n):
        for s in traj: truth[s].append(dik.dirs(s, traj[s][k]))
    r = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.elevation, cam.distance = -3, 2.6; cam.lookat[:] = [0, 0, 0.95]
    res = {}
    for az in (180, 90, 0):
        cam.azimuth = az; path = f"/private/tmp/claude-501/s/181924356694/scratchpad/gt_{az}.mp4"
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
        for k in range(n):
            d.qpos[:] = T.MJ_DEFAULT_QPOS
            for s in traj: d.qpos[qadr[s]] = traj[s][k]
            mujoco.mj_forward(m, d); r.update_scene(d, camera=cam); vw.write(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        vw.release()
        for mdl in ("lite",):
          P0 = I.extract_pose(path, 20, None, os.path.join(ROOT, "models", "pose_landmarker_%s.task" % mdl))
          for lift in (False, "depth"):
            P = I.lift_depth(P0, depth_sign=True) if lift else P0; det = np.mean([k is not None for k in P["kpw"]]); errs = {"raw": [], "filtered": []}
            filt = {s: (I.OneEuro(1 / fps, 1.2, 0.04), I.OneEuro(1 / fps, 1.2, 0.04)) for s in traj}
            for k, Wl in enumerate(P["kpw"]):
                if Wl is None: continue
                Bm = I.body_frame(Wl)
                for s in traj:
                    el, wr, _ = I.arm_targets(Wl, Bm, s); ut, vt = truth[s][k]
                    for tag, (e_, w_) in (("raw", (el, wr)), ("filtered", (filt[s][0](el), filt[s][1](wr)))):
                        u = e_ / np.linalg.norm(e_); v = (w_ - e_) / np.linalg.norm(w_ - e_)
                        errs[tag].append((np.degrees(np.arccos(np.clip(u @ ut, -1, 1))), np.degrees(np.arccos(np.clip(v @ vt, -1, 1)))))
            res[(az, mdl, lift)] = {k: np.mean(v, 0).round(1).tolist() for k, v in errs.items()}
            print("az %3d model %-5s lift %-5s: raw upper/forearm %s | filtered %s deg" % (az, mdl, lift, res[(az, mdl, lift)]["raw"], res[(az, mdl, lift)]["filtered"]))
        continue
        P = I.extract_pose(path, 20, None); det = np.mean([k is not None for k in P["kpw"]]); errs = {"raw": [], "filtered": []}
        filt = {s: (I.OneEuro(1 / fps, 1.2, 0.04), I.OneEuro(1 / fps, 1.2, 0.04)) for s in traj}
        for k, Wl in enumerate(P["kpw"]):
            if Wl is None: continue
            Bm = I.body_frame(Wl)
            for s in traj:
                el, wr, _ = I.arm_targets(Wl, Bm, s); ut, vt = truth[s][k]
                for tag, (e_, w_) in (("raw", (el, wr)), ("filtered", (filt[s][0](el), filt[s][1](wr)))):
                    u = e_ / np.linalg.norm(e_); v = (w_ - e_) / np.linalg.norm(w_ - e_)
                    errs[tag].append((np.degrees(np.arccos(np.clip(u @ ut, -1, 1))), np.degrees(np.arccos(np.clip(v @ vt, -1, 1)))))
        res[az] = dict(detected=float(det), **{k: np.mean(v, 0).round(1).tolist() for k, v in errs.items()})
        print("camera azimuth %3d (180 = front, 90 = side, 0 = back): detected %.0f%% | raw error upper/forearm %s deg | filtered %s deg" % (az, 100 * det, res[az]["raw"], res[az]["filtered"]))
    json.dump({str(k): v for k, v in res.items()}, open(os.path.join(HERE, "out", "groundtruth_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

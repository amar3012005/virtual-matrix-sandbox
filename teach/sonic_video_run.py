"""End-to-end on the video clips with the frozen GEAR-SONIC stack (no training):
   video -> MediaPipe skeleton -> [retarget reference for legs/waist/root] + [exact-direction arms from the skeleton, smoothed] -> SONIC (arm blend/stiffness) in MuJoCo
   -> side-by-side mp4 (human | G1) + scores.
    PYTHONPATH=. .venv/bin/python teach/sonic_video_run.py [clip ...]        -> teach/out/sonic_<clip>.mp4, teach/out/sonic_video_run.log
Scores: falls; torso-frame arm bone-direction error vs the human (upper arm / forearm); heading-frame whole-body bone error (arms / legs)."""
import os, sys, time, numpy as np, cv2, mujoco
from multiprocessing import Pool
from teach.sonic import Sonic
from teach.arm_dirs import exact_arms
from teach.sonic_smpl_bench import CLIPS, g1_dirs, g1_dirs_t, human_dirs_t, score, ROOT, DT

PH = 360


def job(name):
    t0 = time.time(); from teach import imitate as I
    P = I.extract_pose(CLIPS[name], 15.0, None); kp = [None if k is None else np.asarray(k) for k in P["kpw"]]; fps = P["fps"]; frames = P["frames"]
    base = np.load(os.path.join(ROOT, "teach", "out", "dumps", name + ".npy"))[:int(20 / DT)]
    ref = exact_arms(base, kp, fps, smooth=9)
    tr = Sonic(); m = tr.m; m.vis.global_.offwidth, m.vis.global_.offheight = 480, PH
    R = mujoco.Renderer(m, PH, 480); cam = mujoco.MjvCamera(); cam.elevation, cam.distance, cam.azimuth = -8, 2.6, 150
    out_path = os.path.join(ROOT, "teach", "out", "sonic_%s.mp4" % name); h, w = frames[0].shape[:2]; sc = PH / h
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (int(w * sc) + 480, PH)); D, Dt = [], []
    def hook(k, t, m_, d):
        D.append(g1_dirs(m_, d)); Dt.append(g1_dirs_t(m_, d))
        if k % 2: return
        cam.lookat[:] = [d.xpos[tr.pelvis][0], d.xpos[tr.pelvis][1], 0.8]; R.update_scene(d, camera=cam); g = cv2.cvtColor(R.render(), cv2.COLOR_RGB2BGR)
        i = int(np.clip(round((k - 75) / 50.0 * fps), 0, len(frames) - 1)); f = cv2.resize(frames[i], (int(w * sc), PH))
        vw.write(np.hstack([f, g]))
    r = tr.run(ref, hook=hook); vw.release(); tv = [(k - 75) / 50.0 for k in range(len(D))]
    return dict(name=name, fell=r["fell"], dur=round(len(D) / 50.0, 1), torso=score(Dt, tv, kp, fps, 0.0, human_fn=human_dirs_t, keys=("arm_up", "arm_fore")),
                heading=score(D, tv, kp, fps, 0.0), mp4=out_path, wall=round(time.time() - t0))


if __name__ == "__main__":
    clips = sys.argv[1:] or ["karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo", "yt_AOC_wlHjWcM", "yt_UOF1G6eNx5w", "yt_cfYTnmJTx2Y"]
    res = Pool(4).map(job, clips, chunksize=1); L = ["clip                   fell    torso-frame arms (up/fore)   heading-frame arms (up/fore)  legs (up/low)   video"]
    for r in res:
        L.append("%-22s %-7s %5s / %-5s                  %5s / %-5s                %5s / %-5s   %s" % (r["name"][:22], r["fell"], r["torso"]["arm_up"], r["torso"]["arm_fore"], r["heading"]["arm_up"], r["heading"]["arm_fore"],
                                                                                                            r["heading"]["leg_up"], r["heading"]["leg_low"], os.path.relpath(r["mp4"], ROOT)))
    txt = "\n".join(L); print(txt); open(os.path.join(ROOT, "teach", "out", "sonic_video_run.log"), "w").write(txt)

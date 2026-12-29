"""The video clips through the SENSED stack: noisy delayed IMU/encoders -> contact-aided InEKF -> frozen SONIC (arm blend/kp, exact arms from the skeleton), with and without a 500 N push at 6 s.
    PYTHONPATH=. .venv/bin/python teach/sonic_video_sensed.py      -> teach/out/sonic_video_sensed.log
Per clip, 4 sensor-noise seeds each: falls, torso-frame arm bone error vs the human (mean over runs that stayed up), exact-state result alongside."""
import os, sys, pickle, time, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DT
from teach.robust_sonic import RobustSonic
from teach.sonic import Sonic
from teach.sonic_smpl_bench import CLIPS, g1_dirs_t, human_dirs_t, score, ROOT

CACHE = os.path.join(ROOT, "teach", "out", "sonic_video_cache")
NAMES = ["karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo", "yt_AOC_wlHjWcM", "yt_UOF1G6eNx5w", "yt_cfYTnmJTx2Y"]


def prep(name):
    if os.path.exists(os.path.join(CACHE, name + ".pkl")): return name   # delete the pickle to rebuild
    from teach import imitate as I; from teach.arm_dirs import exact_arms
    P = I.extract_pose(CLIPS[name], 15.0, None); kp = [None if k is None else np.asarray(k) for k in P["kpw"]]
    ref = exact_arms(np.load(os.path.join(ROOT, "teach", "out", "dumps", name + ".npy"))[:int(20 / DT)], kp, P["fps"], smooth=9)
    os.makedirs(CACHE, exist_ok=True); pickle.dump(dict(kp=kp, fps=P["fps"], ref=ref), open(os.path.join(CACHE, name + ".pkl"), "wb")); return name


def run(a):
    name, mode, seed, mag = a; c = pickle.load(open(os.path.join(CACHE, name + ".pkl"), "rb")); ref = c["ref"][:int(15 / DT) + 75]; D = []
    hook = lambda k, t, m, d: D.append(g1_dirs_t(m, d))
    if mode == "exact":
        t = Sonic(); F = np.array([mag, 0.0, 0.0])
        def h2(k, tt, m, d): D.append(g1_dirs_t(m, d)); d.xfrc_applied[t.pelvis, :3] = F if (mag and 6.0 + 1.5 <= tt < 6.1 + 1.5) else 0
        r = t.run(ref, hook=h2)
    else:
        r = RobustSonic(mode, seed=seed).episode(ref, push=((6.0 + 1.5, 0.1, np.array([mag, 0.0, 0.0])) if mag else None), hook=hook)
    err = None if r["fell"] is not None else score(D, [(k - 75) / 50.0 for k in range(len(D))], c["kp"], c["fps"], 0.0, human_fn=human_dirs_t, keys=("arm_up", "arm_fore"))
    return a, r["fell"], err


if __name__ == "__main__":
    t0 = time.time(); pool = Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8); pool.map(prep, NAMES, chunksize=1)
    jobs = [(n, "exact", 0, m) for n in NAMES for m in (0, 500)] + [(n, "inekf", s, m) for n in NAMES for s in range(1200, 1204) for m in (0, 500)]
    R = {a: (f, e) for a, f, e in pool.map(run, jobs, chunksize=1)}; L = ["clip                   | exact state: fell (no push|push)  arms up/fore | InEKF sensors, 4 seeds: falls (no push | 500 N push)  arm error up/fore (runs that stayed up)"]
    for n in NAMES:
        ex = [R[(n, "exact", 0, m)] for m in (0, 500)]; ie = {m: [R[(n, "inekf", s, m)] for s in range(1200, 1204)] for m in (0, 500)}
        errs = [e for m in (0, 500) for f, e in ie[m] if e]; au = np.mean([e["arm_up"] for e in errs]) if errs else float("nan"); af = np.mean([e["arm_fore"] for e in errs]) if errs else float("nan")
        L.append("%-22s | %-6s | %-6s  %s | %d/4 | %d/4   %.1f / %.1f" % (n[:22], ex[0][0], ex[1][0], "%.1f/%.1f" % (ex[0][1]["arm_up"], ex[0][1]["arm_fore"]) if ex[0][1] else "-", sum(f is not None for f, e in ie[0]), sum(f is not None for f, e in ie[500]), au, af))
    txt = "\n".join(L) + "\n%.0f s" % (time.time() - t0); print(txt); open(os.path.join(ROOT, "teach", "out", "sonic_video_sensed.log"), "w").write(txt)

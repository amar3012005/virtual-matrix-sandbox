"""Arm measure-and-correct on SONIC, video clips: falls and arm-joint tracking error with/without a 500 N push.   PYTHONPATH=. .venv/bin/python teach/sonic_arms_bench.py"""
import os, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DT
from teach.sonic import Sonic
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DUMPS = os.path.join(ROOT, "teach", "out", "dumps")
CLIPS = ["karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo", "yt_AOC_wlHjWcM", "yt_UOF1G6eNx5w", "synthetic_kata_plus_noisy_punch"]
ARMS = [15, 16, 17, 18, 22, 23, 24, 25]
CONF = {"policy arms (default)": (0.0, 1.0), "blend .5": (0.5, 1.0), "blend .5 + kp x2.5": (0.5, 2.5), "blend 1 + kp x2.5": (1.0, 2.5)}


def job(a):
    cn, clip, mag = a; ref = np.load(os.path.join(DUMPS, clip + ".npy"))[:int(20 / DT)]; t = Sonic(); t.arm_blend, t.arm_kp = CONF[cn]
    if mag:
        F = np.array([mag, 0.0, 0.0])
        def hook(k, tt, m, d): d.xfrc_applied[t.pelvis, :3] = F if 6.0 <= tt < 6.1 else 0
    else: hook = None
    r = t.run(ref, hook=hook); n = len(r["actual"]); sl = slice(min(150, n), n)
    return a, r["fell"], float(np.degrees(np.abs(r["actual"][sl][:, ARMS] - ref[:n][sl][:, ARMS]).mean())) if n > 150 else None


if __name__ == "__main__":
    res = Pool(8).map(job, [(c, k, m) for c in CONF for k in CLIPS for m in (0, 500)], chunksize=1); R = {a: (f, e) for a, f, e in res}
    print("%-24s %-22s %s" % ("arms", "falls /7 (no push | 500 N)", "mean arm-joint error vs reference, deg (no push | push)"))
    for c in CONF:
        f = [sum(R[(c, k, m)][0] is not None for k in CLIPS) for m in (0, 500)]; e = [np.mean([R[(c, k, m)][1] for k in CLIPS if R[(c, k, m)][1] is not None]) for m in (0, 500)]
        print("%-24s %d/7 | %d/7%s %.1f | %.1f" % (c, f[0], f[1], " " * 12, e[0], e[1]))

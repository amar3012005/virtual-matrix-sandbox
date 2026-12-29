"""How much sensing latency does SONIC (through the InEKF stack) tolerate?  Latency is in 5 ms IMU/encoder samples (2 = the default 10 ms).
    PYTHONPATH=. .venv/bin/python teach/sonic_latency.py"""
import os, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DEFAULT, DT
from teach.robust_sonic import RobustSonic
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DUMPS = os.path.join(ROOT, "teach", "out", "dumps")


def job(a):
    lat, clip, seed, mag = a
    ref = np.tile(DEFAULT, (600, 1)) if clip == "stand" else np.load(os.path.join(DUMPS, clip + ".npy"))[:int(15 / DT)]
    push = (6.0 if clip != "stand" else 3.0, 0.1, np.array([mag, 0.0, 0.0])) if mag else None
    r = RobustSonic("inekf", seed=seed, latency=lat).episode(ref, push=push, secs=15 if clip != "stand" else 10); return a, r["fell"] is not None


if __name__ == "__main__":
    lats = (2, 4, 6, 8, 12); clips = ("stand", "karate_hean_shodan", "heian_godan", "yt_pDTvqS2GMVo")
    res = dict(Pool(8).map(job, [(l, c, s, m) for l in lats for c in clips for s in range(1200, 1206) for m in (0, 500)], chunksize=2))
    print("InEKF + GEAR-SONIC, falls /6 seeds (no push | 500 N push); latency = samples x 5 ms")
    print("%-14s" % "latency" + "".join("%-18s" % c[:16] for c in clips))
    for l in lats:
        print("%-14s" % ("%d (%d ms)" % (l, 5 * l)) + "".join("%-18s" % " | ".join("%d/6" % sum(res[(l, c, s, m)] for s in range(1200, 1206)) for m in (0, 500)) for c in clips))

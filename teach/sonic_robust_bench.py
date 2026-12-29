"""GEAR-SONIC (frozen, no training) through the sensing layer, same protocol and seeds as robust_bench.py (those seeds were never used to tune anything for SONIC).
    PYTHONPATH=. .venv/bin/python teach/sonic_robust_bench.py        -> teach/out/sonic_robust_bench.log/.pkl
Compare with the ProtoMotions numbers in robust_bench.log."""
import os, sys, time, pickle
import numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DEFAULT, DT
from teach.robust_sonic import RobustSonic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DUMPS = os.path.join(ROOT, "teach", "out", "dumps"); STAND = np.tile(DEFAULT, (600, 1))


def push_job(a):
    md, mag, di, seed = a; ang = 2 * np.pi * di / 8; F = mag * np.array([np.cos(ang), np.sin(ang), 0])
    r = RobustSonic(md, seed=seed).episode(STAND, push=(3.0 + 0.013 * (seed - 1000), 0.1, F), secs=10); return a, r["fell"] is not None


def quiet_job(a):
    md, seed = a; r = RobustSonic(md, seed=seed).episode(np.tile(DEFAULT, (2000, 1)), secs=40); return a, r["fell"]


def clip_job(a):
    md, clip, seed, mag = a; ref = np.load(os.path.join(DUMPS, clip + ".npy"))[:int(15 / DT)]
    push = (6.0, 0.1, np.array([mag, 0.0, 0.0])) if mag else None; r = RobustSonic(md, seed=seed).episode(ref, push=push, secs=15); return a, r["fell"]


if __name__ == "__main__":
    t0 = time.time(); pool = Pool(8); out = {}; names = ["oracle", "raw", "est", "inekf"]; mags = (500, 600, 700, 800)
    res = pool.map(quiet_job, [(n, s) for n in ("raw", "est", "inekf") for s in range(1100, 1116)], chunksize=2); out["quiet"] = res
    print("QUIET STAND 40 s, 16 sensor-noise seeds: falls"); [print("  %-6s %d/16" % (n, sum(f is not None for (n_, s), f in res if n_ == n))) for n in ("raw", "est", "inekf")]; sys.stdout.flush()
    res = pool.map(push_job, [(n, mg, di, s) for n in names for mg in mags for di in range(8) for s in (1000, 1001, 1002, 1003)], chunksize=4); out["push"] = res
    print("\nSTANDING PUSHES (0.1 s impulse on pelvis, 8 directions x 4 seeds): falls /32"); print("%-8s" % "mode" + "".join("%8dN" % mg for mg in mags))
    for n in names: print("%-8s" % n + "".join("%9s" % ("%d/32" % sum(f for (n_, g, d, s), f in res if n_ == n and g == mg)) for mg in mags))
    sys.stdout.flush()
    clips = [c for c in ("karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo") if os.path.exists(os.path.join(DUMPS, c + ".npy"))]
    res = pool.map(clip_job, [(n, c, s, mg) for n in ("oracle", "raw", "est", "inekf") for c in clips for s in range(1200, 1208) for mg in (0, 500)], chunksize=2); out["clips"] = res
    print("\nVIDEO CLIPS, first 15 s, falls /8 seeds (no push | 500 N push at 6 s)"); print("%-8s" % "mode" + "".join("%-22s" % c[:20] for c in clips))
    for n in ("oracle", "raw", "est", "inekf"):
        row = "%-8s" % n
        for c in clips:
            cells = ["%d/8" % sum(f is not None for (n_, c_, s, g), f in res if n_ == n and c_ == c and g == mg) for mg in (0, 500)]; row += "%-22s" % (" | ".join(cells))
        print(row)
    print("\n%.0f s" % (time.time() - t0)); pickle.dump(out, open(os.path.join(ROOT, "teach", "out", "sonic_robust_bench.pkl"), "wb"))

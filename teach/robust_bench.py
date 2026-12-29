"""Benchmark for teach/robust.py: sensing mode x push recovery x long-horizon drift x motion clips.  Reflex gains were tuned on seeds 10-11 at 700 N, the Kalman and attitude-filter gains on seeds 100-103 and 300-303;
the seeds used here (1000+, 1100+, 1200+) were never used for tuning (attitude-filter defaults were tuned on 100-113, 300-303, 730-747).

  python -m teach.robust_bench            full run (a few minutes on 16 cores)
"""
import os, sys, time, pickle
import numpy as np
from multiprocessing import Pool
from teach.robust import Robust, Reflex, estimator_scores, DEFAULT, DT, OUT

DUMPS = os.path.join(OUT, "dumps")
TUNED = dict(kx=2.0, ky=0.8, khp=-1.0, kwr=1.0)      # frozen from the tuning grid
STAND = np.tile(DEFAULT, (2000, 1))
CONF = {"oracle": ("oracle", None, None, 0.0), "oracle+reflex": ("oracle", TUNED, "oracle", 0.0),
        "raw": ("raw", None, None, 1.0), "est no-kin": ("est", None, None, 1.0), "est": ("est", None, None, 1.0), "est+reflex": ("est", TUNED, "est", 1.0),
        "inekf": ("inekf", None, None, 1.0), "inekf+reflex": ("inekf", TUNED, "est", 1.0), "inekf x2": ("inekf", None, None, 2.0),
        "raw x2": ("raw", None, None, 2.0), "est x2": ("est", None, None, 2.0), "est+reflex x2": ("est", TUNED, "est", 2.0)}


def build(name, seed):
    mode, rf, src, sc = CONF[name]
    return Robust(mode, scale=sc, reflex=Reflex(**rf) if rf else None, reflex_src=src, seed=seed, use_kin=("no-kin" not in name))


def push_job(a):
    name, mag, di, seed = a; ang = 2 * np.pi * di / 8; F = mag * np.array([np.cos(ang), np.sin(ang), 0])
    r = build(name, seed).episode(STAND, push=(3.0 + 0.013 * (seed - 1000), 0.1, F), secs=10); return a, r["fell"] is not None, float(r["tilt"].max())


def drift_job(a):
    name, seed = a; r = build(name, seed).episode(STAND, secs=40); s = estimator_scores(r["log"]); return a, r["fell"], s


def clip_job(a):
    name, clip, seed, mag = a; ref = np.load(os.path.join(DUMPS, clip + ".npy"))[:int(15 / DT)]
    push = (6.0, 0.1, np.array([mag, 0.0, 0.0])) if mag else None; rb = build(name, seed); r = rb.episode(ref, push=push, secs=15); n = len(r["tilt"])
    return a, r["fell"], float(np.degrees(np.abs(r["pelvis"][:, 2] - r["pelvis"][:, 2].mean()).mean())), float(r["tilt"].mean()), float(np.linalg.norm(r["pelvis"][-1, :2] - r["pelvis"][0, :2]))


def main():
    t0 = time.time(); out = {}; pool = Pool(16)
    mags = (500, 600, 700, 800); names = ["oracle", "oracle+reflex", "raw", "est", "est+reflex", "inekf", "inekf+reflex"]
    jobs = [(nm, mg, di, s) for nm in names for mg in mags for di in range(8) for s in (1000, 1001, 1002, 1003)]
    res = pool.map(push_job, jobs, chunksize=4); out["push"] = res
    print("PUSH RECOVERY on a standing reference: falls out of 32 pushes (8 directions x 4 phases/noise seeds), 0.1 s impulse on the pelvis, 10 s run")
    print("%-16s" % "mode" + "".join("%8d N" % mg for mg in mags))
    for nm in names: print("%-16s" % nm + "".join("%10s" % ("%d/32" % sum(f for (n_, g, d, s), f, tl in res if n_ == nm and g == mg)) for mg in mags))
    names2 = ["raw", "est", "inekf", "est x2", "inekf x2"]
    jobs = [(nm, s) for nm in names2 for s in range(1100, 1116)]; res = pool.map(drift_job, jobs); out["drift"] = res
    print("\nLONG HORIZON, quiet stand, 40 s, 16 sensor-noise seeds (noise x1 = IMU bias 0.02 rad/s, x2 = double everything):")
    for nm in names2:
        rr = [(f, s) for (n_, sd), f, s in res if n_ == nm]; fell = [f for f, s in rr if f is not None]
        sc = [s for f, s in rr if s]
        print("  %-8s fell %2d/16%s" % (nm, len(fell), ("  (at %.0f-%.0f s, median %.0f s)" % (min(fell), max(fell), np.median(fell))) if fell else ""),
              ("  est v rms %.3f m/s (true rms %.3f), height rms %.1f mm, attitude rms %.1f deg" % (np.mean([x["v_rms"] for x in sc]), np.mean([x["v_rms_true"] for x in sc]), np.mean([x["z_rms_mm"] for x in sc]), np.mean([x["att_rms_deg"] for x in sc]))) if sc else "")
    clips = [c for c in ("karate_hean_shodan", "heian_godan", "walk_side_5632039", "yt_pDTvqS2GMVo") if os.path.exists(os.path.join(DUMPS, c + ".npy"))]
    names3 = ["oracle", "raw", "est", "inekf", "inekf+reflex"]
    jobs = [(nm, c, s, mg) for nm in names3 for c in clips for s in range(1200, 1208) for mg in (0, 500)]; res = pool.map(clip_job, jobs); out["clips"] = res
    print("\nMOTION CLIPS (first 15 s; push of 500 N at 6 s in the second column), 8 seeds each; falls / runs:")
    print("%-12s" % "mode" + "".join("%-24s" % c[:20] for c in clips))
    for nm in names3:
        row = "%-12s" % nm
        for c in clips:
            q = [(f, ) for (n_, c_, s, mg), f, a1, a2, a3 in res if n_ == nm and c_ == c and mg == 0]; p = [(f, ) for (n_, c_, s, mg), f, a1, a2, a3 in res if n_ == nm and c_ == c and mg == 500]
            row += "%-24s" % ("%d/8 | push %d/8" % (sum(x[0] is not None for x in q), sum(x[0] is not None for x in p)))
        print(row)
    pickle.dump(out, open(os.path.join(OUT, "robust_bench.pkl"), "wb")); print("\nfinished in %.0f s" % (time.time() - t0))


if __name__ == "__main__": main()

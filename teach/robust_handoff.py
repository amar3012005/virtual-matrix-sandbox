"""The KungfuBot specialist and the general-tracker <-> specialist hand-off, run through the sensor model of teach/robust.py (IMU + encoders + latency, estimator) and pushed.
Reuses teach.handoff.run / Specialist unchanged apart from an optional `rb` argument; modes as in robust.py:  oracle = exact state (the earlier results),
raw = noisy sensors with gyro-only attitude, est = Mahony + kinematic tilt + encoder averaging.
  python -m teach.robust_handoff
"""
import os, time, pickle
import numpy as np
from multiprocessing import Pool
from teach import handoff as H, router as RT
from teach.robust import Robust, DEFAULT, OUT

DUMPS = os.path.join(OUT, "dumps")
CLIPS = {"kiba (YouTube tutorial)": ("yt_cfYTnmJTx2Y", 56.0), "Heian Godan (Wikimedia)": ("heian_godan", 20.0)}
ABORT = dict(tilt=22.5, gyro=2.9, cp=0.53)      # just above the maxima of undisturbed specialist runs on synthetic/kiba/godan (21.7 deg, 2.8 rad/s, 0.51 m); tuned on seeds 800-817
CONF = {"oracle": ("oracle", 0.0), "raw": ("raw", 1.0), "est": ("est", 1.0), "est+sup": ("est", 1.0), "est x2": ("est", 2.0), "est x2+sup": ("est", 2.0), "inekf": ("inekf", 1.0), "inekf+sup": ("inekf", 1.0), "inekf x2+sup": ("inekf", 2.0)}


def synth_job(a):
    nm, mag, di, seed = a; ang = np.pi / 2 * di; F = mag * np.array([np.cos(ang), np.sin(ang), 0]); mode, sc = CONF[nm]
    L = H.run(np.tile(DEFAULT, (1200, 1)), [4.0], secs=20, use_guard=False, tracker=Robust(mode, scale=sc, seed=seed), push=(7.0, 0.1, F), abort=ABORT if nm.endswith('+sup') else None)
    return a, L["fell"], float(L["tilt"].max()), [e for e, _ in L["events"]]


def clip_job(a):
    nm, clip, seed, mag = a; mode, sc = CONF[nm]; path, secs = CLIPS[clip]; d29 = np.load(os.path.join(DUMPS, path + ".npy")); hs = H.plan(d29, secs)
    push = (hs[0] + 3.0, 0.1, np.array([mag, 0, 0.0])) if (mag and hs) else None
    L = H.run(d29, hs, secs=secs, tracker=Robust(mode, scale=sc, seed=seed), push=push, abort=ABORT if nm.endswith('+sup') else None); holds = RT.stance_holds(d29, lead=0.0)
    knee = None
    if holds and len(L["q"]) > int(holds[0][1] * 50): i, j = int(holds[0][0] * 50), int(holds[0][1] * 50); knee = float(L["q"][i:j][:, [3, 9]].mean()); kv = float(L["video"][i:j][:, [3, 9]].mean())
    return a, L["fell"], float(L["tilt"].max()), knee, [(e, round(t - 1.5, 1)) for e, t in L["events"]]


def main():
    t0 = time.time(); pool = Pool(16); out = {}; names = ["oracle", "raw", "est+sup", "inekf", "inekf+sup", "est x2+sup", "inekf x2+sup"]
    mags = (200, 350, 500, 650); res = pool.map(synth_job, [(nm, mg, di, s) for nm in names for mg in mags for di in range(4) for s in (1300, 1301, 1302, 1303)], chunksize=2); out["synth"] = res
    print("SPECIALIST INSIDE THE HAND-OFF (standing reference -> horse-stance specialist for ~7 s -> general tracker), push of 0.1 s at the middle of the specialist's run.")
    print("falls out of 16 (4 directions x 4 noise seeds); run is 20 s, so a fall is a fall anywhere in it")
    print("%-8s" % "mode" + "".join("%9d N" % mg for mg in mags) + "   no push")
    nopush = pool.map(synth_job, [(nm, 0, 0, s) for nm in names for s in (1300, 1301, 1302, 1303)]); out["synth_nopush"] = nopush
    for nm in names: print("%-8s" % nm + "".join("%11s" % ("%d/16" % sum(f is not None for (n_, g, d, s), f, tl, ev in res if n_ == nm and g == mg)) for mg in mags) + "   %d/4" % sum(f is not None for (n_, g, d, s), f, tl, ev in nopush if n_ == nm))
    res = pool.map(clip_job, [(nm, c, s, mg) for nm in names for c in CLIPS for s in range(1400, 1408) for mg in (0, 400)], chunksize=1); out["clips"] = res
    print("\nREAL CLIPS WITH HAND-OFF, 8 noise seeds each (falls / runs; push = 400 N forward at 3 s into the specialist's run); mean knee flexion over the first detected hold [rad] (video reference in the last column)")
    for c, (path, secs) in CLIPS.items():
        d29 = np.load(os.path.join(DUMPS, path + ".npy")); holds = RT.stance_holds(d29, lead=0.0); kv = H.guard(d29)[0][int(holds[0][0] * 50):int(holds[0][1] * 50)][:, [3, 9]].mean() if holds else float("nan")
        print(" ", c, "(video reference knee %.2f)" % kv)
        for nm in names:
            q = [(f, k) for (n_, c_, s, mg), f, tl, k, ev in res if n_ == nm and c_ == c and mg == 0]; p = [(f, k) for (n_, c_, s, mg), f, tl, k, ev in res if n_ == nm and c_ == c and mg == 400]
            kn = [k for f, k in q if k is not None]
            print("    %-8s no push %d/8 falls | push %d/8 falls | hold knee %s" % (nm, sum(f is not None for f, k in q), sum(f is not None for f, k in p), ("%.2f" % np.mean(kn)) if kn else "n/a (fell before the hold)"))
    pickle.dump(out, open(os.path.join(OUT, "robust_handoff.pkl"), "wb")); print("\nfinished in %.0f s" % (time.time() - t0))


if __name__ == "__main__": main()

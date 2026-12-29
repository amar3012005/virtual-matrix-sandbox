"""AOC push near video 5 s: what is left after the filter fix?  Push time jittered +-0.15 s per seed, paired across variants; stops 4 s after the push.
    PYTHONPATH=. .venv/bin/python teach/aoc_five.py [workers]      -> teach/out/aoc_five.log"""
import os, sys, time, numpy as np
from multiprocessing import Pool
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT
SonicPolicy.ort_threads = 1
V = {"exact state": (dict(mode="oracle"), {}, "exact"), "sensed, filter off (fix)": ({}, {}, "exact"), "sensed, filter on (old)": (dict(dq_alpha=0.4), {}, "exact"), "fix, no latency": (dict(latency=0), {}, "exact"),
     "fix, arm blend 0": ({}, dict(arm_blend=0.0), "exact"), "fix, blend 0 + kp x1": ({}, dict(arm_blend=0.0, arm_kp=1.0), "exact"), "fix, original arm ref": ({}, {}, "dump")}
S = range(4000, 4020)


def job(a):
    n, s = a; kw, at, ref = V[n]; t = RobustSonic(seed=s, **{"mode": "inekf", "predict": None, **kw}); [setattr(t, k, v) for k, v in at.items()]
    t0 = 6.5 + np.random.default_rng(s).uniform(-0.15, 0.15); return n, s, t.episode(reference(ref), push=(t0, 0.1, np.array([500.0, 0, 0])), secs=10.5)["fell"]


if __name__ == "__main__":
    t = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as p: R = list(p.imap_unordered(job, [(n, s) for n in V for s in S]))
    txt = "\n".join("%-26s %2d/%d  seeds %s" % (n, sum(f is not None for m, s, f in R if m == n), len(S), sorted(s - 4000 for m, s, f in R if m == n and f is not None)) for n in V) + "\n%.0f s" % (time.time() - t)
    print(txt); open(os.path.join(ROOT, "teach", "out", "aoc_five.log"), "w").write(txt)

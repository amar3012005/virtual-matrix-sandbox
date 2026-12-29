"""Full-length AOC, push at exactly video 5.0 s or jittered +-0.15 s: are the remaining falls late ones?   -> teach/out/aoc_late.log"""
import os, time, numpy as np
from multiprocessing import Pool
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT
SonicPolicy.ort_threads = 1


def job(a):
    kind, s, al = a; t0 = 6.5 + (0 if kind == "exactly 5.0 s" else np.random.default_rng(s).uniform(-0.15, 0.15))
    return a, RobustSonic("inekf", seed=s, dq_alpha=al, predict=None).episode(reference("exact"), push=(t0, 0.1, np.array([500.0, 0, 0])))["fell"]


if __name__ == "__main__":
    t = time.time(); J = [("exactly 5.0 s", s, al) for s in range(3000, 3024) for al in (0.4, 0.0)] + [("jittered", s, al) for s in range(4000, 4020) for al in (0.4, 0.0)]
    with Pool(14) as p: R = list(p.imap_unordered(job, J))
    L = []
    for k in ("exactly 5.0 s", "jittered"):
        for al in (0.4, 0.0): x = [(f, a[1]) for a, f in R if a[0] == k and a[2] == al]; L.append("%-14s filter %-3s %d/%d  (fall time, seed) %s" % (k, "on" if al else "off", sum(f is not None for f, _ in x), len(x), sorted(y for y in x if y[0] is not None)))
    txt = "\n".join(L) + "\n%.0f s" % (time.time() - t); print(txt); open(os.path.join(ROOT, "teach", "out", "aoc_late.log"), "w").write(txt)

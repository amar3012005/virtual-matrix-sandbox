"""Validation of removing the joint-velocity low-pass (dq_alpha 0.4 -> 0) for SONIC, on seeds that did not pick the fix.  Same seeds before and after.
    PYTHONPATH=. .venv/bin/python teach/aoc_fix_check.py aoc|noise|stand|quiet      -> teach/out/aoc_fix_<part>.log"""
import os, sys, time, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import DEFAULT
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT

SonicPolicy.ort_threads = 1          # one thread per worker, more workers
CELLS = {"no push": (0, None), "+x 4 s": (4, (500, 0, 0)), "+x 5 s": (5, (500, 0, 0)), "+x 5.5 s": (5.5, (500, 0, 0)), "+x 6 s": (6, (500, 0, 0)), "-y 6 s": (6, (0, -500, 0))}


def job(a):
    kind, cell, alpha, seed, kw = a; kw = dict(kw); t = RobustSonic("inekf", seed=seed, dq_alpha=alpha, predict=None, **kw)
    if kind == "aoc": t0, F = CELLS[cell]; r = t.episode(reference("exact"), push=None if F is None else (t0 + 1.5, 0.1, np.array(F, float)))
    elif kind == "stand": mag, di = cell; ang = np.pi * di / 4; r = t.episode(np.tile(DEFAULT, (600, 1)), push=(3.0 + 0.013 * (seed % 1000), 0.1, mag * np.array([np.cos(ang), np.sin(ang), 0])), secs=10)
    else: r = t.episode(np.tile(DEFAULT, (2000, 1)), secs=40)
    return a, r["fell"]


def jobs(part):
    A = (0.4, 0.0); S = range(3000, 3012)
    if part == "aoc": return [("aoc", c, a, s, ()) for c in CELLS for a in A for s in S]
    if part == "noise": return [("aoc", "+x 6 s", a, s, kw) for kw in ((("scale", 2.0),), (("latency", 3),), (("latency", 4),)) for a in A for s in S]
    if part == "stand": return [("stand", (mg, d), a, s, ()) for mg in (500, 600, 700, 800) for d in range(8) for a in A for s in (3000, 3001, 3002, 3003)]
    return [("quiet", "40 s", a, s, kw) for kw in ((), (("scale", 2.0),)) for a in A for s in S]


if __name__ == "__main__":
    part = sys.argv[1]; s = time.time(); J = jobs(part)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 14) as pool: R = list(pool.imap_unordered(job, J))
    rows = {}
    for (k, c, a, sd, kw), f in R:
        key = (("%d N" % c[0]) if k == "stand" else c) + "".join("  %s=%s" % x for x in kw); rows.setdefault(key, {0.4: [], 0.0: []})[a].append(f is not None)
    txt = "%-26s falls: filter on (before) | filter off (after)\n" % part + "\n".join("%-26s %d/%d | %d/%d" % (k, sum(v[0.4]), len(v[0.4]), sum(v[0.0]), len(v[0.0])) for k, v in sorted(rows.items())) + "\n%.0f s, %d runs" % (time.time() - s, len(J))
    print(txt); open(os.path.join(ROOT, "teach", "out", "aoc_fix_%s.log" % part), "w").write(txt)

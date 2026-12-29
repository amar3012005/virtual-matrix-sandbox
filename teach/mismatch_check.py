"""Mismatched robots: is it the predictor (foot depth), or the robot itself?  Same robots and seeds in every row; exact state = perfect undelayed sensing.  AOC, 500 N at 6 s, 20 ms delay.  -> teach/out/mismatch_check.log"""
import os, time, numpy as np
from multiprocessing import Pool
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT
from teach.delay_bench import perturb
SonicPolicy.ort_threads = 1
V = ("exact state", "predictor 0.5 mm", "predictor 4 mm", "no predictor"); G = {"seeds 5100-5107": range(5100, 5108), "seeds 15100-15107": range(15100, 15108), "new 7000-7007": range(7000, 7008)}


def job(a):
    v, amt, s = a; t = RobustSonic("oracle" if v == V[0] else "inekf", seed=s, latency=4, **({"predict": None} if v == V[3] else {}))
    if "mm" in v: t.pred.depth = 0.0005 if "0.5" in v else 0.004
    perturb(t, s, amt); return a, t.episode(reference("exact"), push=(7.5, .1, np.array([500., 0, 0])))["fell"] is not None


if __name__ == "__main__":
    T = time.time()
    with Pool(14) as p: R = dict(p.imap_unordered(job, [(v, a, s) for v in V for a in (.2, .3) for g in G.values() for s in g]))
    L = ["%-18s mismatch %.0f%%  " % (v, a * 100) + "  ".join("%s: %d/8" % (g, sum(R[(v, a, s)] for s in S)) for g, S in G.items()) + "   total %d/24" % sum(R[(v, a, s)] for S in G.values() for s in S) for a in (.2, .3) for v in V]
    txt = "\n".join(L) + "\n%.0f s" % (time.time() - T); print(txt); open(os.path.join(ROOT, "teach", "out", "mismatch_check.log"), "w").write(txt)

"""Where does the predictor's velocity error at rest come from?  Start depth of the feet and contact softness of the nominal copy.  -> teach/out/pred_contact.log"""
import os, time, numpy as np, mujoco
from multiprocessing import Pool
from teach.pm_tracker import DEFAULT
from teach.robust_sonic import RobustSonic
from teach.sonic import SonicPolicy
from teach.aoc_trace import reference, ROOT
SonicPolicy.ort_threads = 1
V = {"%g mm / %d ms" % (d, l * 5): (d / 1e3, None, 1, l) for l in (2, 4) for d in (.5, 2, 3, 4, 6)}   # first pass (softness, foot velocity) in pred_contact_1.log


def job(a):
    n, what, s = a; v = V[n]; t = RobustSonic("inekf", seed=s, latency=v[3], scale=1.0, predict=None if v is None else "model")
    if v:
        t.pred.depth = v[0]
        if v[1]: t.pred.m.geom_solref[:, 0] = v[1]
        t.pred.keep_vel = bool(v[2])
    r = t.episode(np.tile(DEFAULT, (500, 1)) if what == "quiet" else reference("exact"), push=None if what == "quiet" else (7.5, .1, np.array([500., 0, 0])))
    return a, r["fell"], np.mean(t.perr, 0) if t.perr else None


if __name__ == "__main__":
    t = RobustSonic("inekf"); m = t.m; g = sorted(t.fg[0]); print("foot solref", m.geom_solref[g[0]], "floor solref", m.geom_solref[[i for i in range(m.ngeom) if m.geom_type[i] == 0]], "radius", m.geom_rbound[g])
    # true depth of the lowest foot point while standing
    dep = []; t.episode(np.tile(DEFAULT, (200, 1)), hook=lambda k, tt, mm, d: dep.append([min(d.geom_xpos[i, 2] - mm.geom_rbound[i] for i in f) * 1e3 for f in t.fg])); print("true lowest-point height per foot (mm), last 2 s:", np.mean(dep[100:], 0))
    T = time.time()
    with Pool(14) as p: R = list(p.imap_unordered(job, [(n, w, s) for n in V for w in ("quiet", "aoc") for s in range(5200, 5205)]))
    L = []
    for n in V:
        for w in ("quiet", "aoc"):
            x = [(f, e) for (a, b, s), f, e in R if a == n and b == w]; E = [e for f, e in x if e is not None]
            L.append("%-14s %-6s falls %d/%d  %s" % (n, w, sum(f is not None for f, _ in x), len(x), "joint %.2f->%.2f deg, joint vel %.2f->%.2f, gyro %.2f->%.2f" % tuple(np.mean(E, 0)[[0, 4, 1, 5, 3, 7]]) if E else ""))
    print("\n".join(L), "\n%.0f s" % (time.time() - T)); open(os.path.join(ROOT, "teach", "out", "pred_contact.log"), "w").write("\n".join(L))

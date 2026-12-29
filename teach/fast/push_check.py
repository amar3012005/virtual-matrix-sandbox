"""Balance of the ball robot under pushes, by kind of senses.   python -m teach.fast.push_check [late=4 (x 5 ms)]
Stands with one arm out (table moved away), pushed for 0.1 s on the pelvis at 2 s; 8 s in all.  Same pushes and noise for every kind."""
import sys, numpy as np
from multiprocessing import get_context
MODES = ("full", "auto", "kf"); FORCE = 700; DIRS = 24; PART = 3


def work(a):
    import teach.fast.senses_check as C; from teach.fast.senses import Senses; E = C.E; mode, lat, part = a; E.PickEnv.ort_threads = 1; e = E.PickEnv(); S = Senses(e, mode, lat)
    q = E.DEFAULT.copy(); q[15] -= .9; q[18] += .3; F = np.hstack([np.vstack([C.minjerk(E.DEFAULT, q, 60), np.tile(q, (340, 1))]), np.zeros((400, 2))])
    n = 0; calm = 0.
    for i in range(part, DIRS, PART):
        e.reset(8100 + i); e.m.body_pos[e.tab][0] = 5.; w = 2 * np.pi * (i + .5) / DIRS; f = FORCE
        def hook(x):
            nonlocal calm; x.d.xfrc_applied[x.pel, :2] = (f * np.cos(w), f * np.sin(w)) if 100 <= x.steps < 105 else 0.
            if x.steps < 100 and S.kf is not None: calm = max(calm, float(np.linalg.norm(S.kf.v)))
        e.hook = hook; e._run(F); e.hook = None; e.d.xfrc_applied[:] = 0; n += e.fell
    return mode, n, calm


if __name__ == "__main__":
    from teach.fast.lane import one_at_a_time; lock = one_at_a_time(); lat = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with get_context("spawn").Pool(9) as p: R = p.map(work, [(m, lat, k) for m in MODES for k in range(PART)], 1)
    for m in MODES: print("%-4s %d ms late | fell %d of %d pushes of %d N | fastest body speed before the push %.2f m/s" % (m, 5 * lat, sum(r[1] for r in R if r[0] == m), DIRS, FORCE, max(r[2] for r in R if r[0] == m)))

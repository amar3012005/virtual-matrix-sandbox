"""Gate: do different hidden balls need different grips?   python -m teach.rax_mem.sweep <workers> <layouts> <seed0> <tag>"""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import ROOT
BALLS = {"normal": {}, "heavy200": dict(mass=.2), "heavy400": dict(mass=.4), "slick.7": dict(mu=.7), "slick.5": dict(mu=.5), "heavy200slick.7": dict(mass=.2, mu=.7),
         "kg.7": dict(mass=.7), "kg1": dict(mass=1.), "kg.4slick.5": dict(mass=.4, mu=.5), "kg.7slick.7": dict(mass=.7, mu=.7), "slick.35": dict(mu=.35), "slick.25": dict(mu=.25), "kg.2slick.35": dict(mass=.2, mu=.35)}
CLOSE = [.5, .6, .72, .85, 1.]
if len(sys.argv) > 6: BALLS = {k: BALLS[k] for k in sys.argv[5].split(",")}; CLOSE = [float(c) for c in sys.argv[6].split(",")]


def job(a):
    from teach.rax_mem.world import episode
    b, c, s, tag, show = a; r = episode(s, os.path.join(ROOT, "teach/out/rax_mem", tag, "%s_%s_%d" % (b, c, s)), BALLS[b], dict(CLOSE=c), "grip sweep: %s ball, squeeze %.2f" % (b, c), show); return dict(ball=b, close=c, **r)


if __name__ == "__main__":
    w, n, s0, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; t = time.time(); J = [(b, c, s0 + i, tag, i == 0) for i in range(n) for b in BALLS for c in CLOSE]; R = []
    with Pool(w, maxtasksperchild=8) as p:
        for r in p.imap_unordered(job, J): R.append(r)
    json.dump(R, open(os.path.join(ROOT, "teach/out/rax_mem", tag + ".json"), "w")); print("%d episodes in %.0f s; errors %d; physics blow-ups %d" % (len(R), time.time() - t, sum(bool(r["err"]) for r in R), sum(r["blowups"] for r in R)))
    print("each cell: picked / clean first try / mean robot seconds"); print("%-16s" % "ball", *["%16s" % ("squeeze %.2f" % c) for c in CLOSE])
    for b in BALLS:
        print("%-16s" % b, *["%16s" % ("%d / %d / %.0f" % (sum(r["success"] for r in q), sum(r["first_try"] for r in q), np.mean([r["sim_s"] for r in q]))) for c in CLOSE for q in [[r for r in R if r["ball"] == b and r["close"] == c]]])

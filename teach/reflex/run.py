"""Pick-ups with the frozen skill, with or without the grip reflex underneath it.
    python -m teach.reflex.run <tag> <workers> <first seed> <n> <balls: light,heavy> <squeezes: .72,.80> <variants: off,on> [trace]
Finished runs are kept (result.json) and skipped on a rerun.  Seeds 900000+ are the judge's: never tune on them."""
import os, sys, json, time, numpy as np
from multiprocessing import get_context
BALLS = dict(light=dict(mass=.058), heavy=dict(mass=.700)); OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "reflex")


def one(a):
    tag, seed, ball, close, var, trace = a; d = os.path.join(OUT, tag, "%d_%s_%.2f_%s" % (seed, ball, close, var)); f = os.path.join(d, "result.json")
    if os.path.exists(f): return json.load(open(f))
    import mujoco, teach.rax_mem.world as W; from teach.reflex.reflex_core import install, SETTINGS
    H = {}
    def setup(T):
        e = T.e; H["e"] = e; H["R"] = install(e, SETTINGS[var], trace); peak = H["peak"] = [0.]
        e.hook = lambda q: peak.__setitem__(0, max(peak[0], float(q.d.xpos[q.ball][2] - W.E.BALL_R - q.table_h)))
    r = W.episode(seed, d, BALLS[ball], dict(CLOSE=close, DZ=.010), "%s ball, squeeze %.2f, reflex %s" % (ball, close, var), True, setup); R = H["R"]
    r.update(ball=ball, close=close, var=var, peak_cm=round(100 * H["peak"][0], 1), reflex=R.stats() if R else None)
    if trace: np.savez_compressed(os.path.join(d, "trace.npz"), rows=np.array(H["e"].trace, np.float32))
    json.dump(r, open(f, "w")); return r


if __name__ == "__main__":
    tag, w, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); B, C, V = (x.split(",") for x in sys.argv[5:8]); tr = "trace" in sys.argv[8:]
    J = [(tag, s0 + i, b, float(c), v, tr) for i in range(n) for b in B for c in C for v in V]; t = time.time(); R = []
    with get_context("spawn").Pool(w, maxtasksperchild=1) as p:
        it = p.imap_unordered(one, J, 1)
        for _ in J: R.append(it.next(timeout=420)); len(R) % 20 == 0 and print("%d/%d %.0f s" % (len(R), len(J), time.time() - t), flush=True)
    for b in B:
        for c in C:
            for v in V:
                q = [r for r in R if (r["ball"], r["close"], r["var"]) == (b, float(c), v)]; print("%-5s squeeze %s reflex %-6s held %2d/%d  first try %2d  fell %d  blowups %d  mean %.1f s" % (b, c, v, sum(r["success"] for r in q), len(q), sum(r["first_try"] for r in q), sum(r["fell"] for r in q), sum(r["blowups"] > 0 for r in q), np.mean([r["sim_s"] for r in q])))
    print("wall %.0f s" % (time.time() - t))

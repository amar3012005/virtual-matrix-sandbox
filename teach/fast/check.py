"""Does the fast lane give the same answers as the slow simulator?  Replays saved slow futures (teach/out/rax_mem/main2) with the same table, ball, squeeze and seed."""
import os, json, time, numpy as np
from multiprocessing import get_context
from teach.fast.lane import Futures, ROOT
O = os.path.join(ROOT, "teach/out/rax_mem"); G = [.66, .72, .80, .88, .96]
if __name__ == "__main__":
    import teach.rax_mem.futures as U; t = time.time(); f = os.path.join(ROOT, "teach/out/fast/looks.json")
    if not os.path.exists(f):
        with get_context("spawn").Pool(5) as p: nom = p.apply(U.calibrate); L = p.map(U.look, [(s, "fastcheck") for s in range(800000, 800008)], 1)
        json.dump([nom, L], open(f, "w"))
    nom, L = json.load(open(f)); print("looks ready %.0f s" % (time.time() - t), flush=True); J = []; old = []
    for x in L:
        for b in ("light", "heavy"):
            for c in G:
                q = os.path.join(O, "main2", "sand_%d_%s_%.2f_0.010" % (x["seed"], b, c), "result.json"); e = x["seen"]
                if e and os.path.exists(q): old.append(json.load(open(q))); J.append(dict(slot=len(J) % 10, seed=x["seed"] + 50000000, layout=[e[3] + nom[0], e[4] + nom[1], e[0] - e[4], e[1]], belief=b, close=c, dz=.010))
    J.append({**J[1], "slot": 0}); J.append({**J[1], "slot": 7}); F = Futures(10); t = time.time(); R = F.ask(J, "check", "Checking 80 known grips against the slow simulator"); w = time.time() - t; F.close()
    order = sorted(range(len(J)), key=lambda i: (J[i]["slot"], i)); new = {i: r for i, r in zip(order, R)}; k = lambda r: (r["success"], r["sim_s"], r["attempts"], r["fell"])
    print("same job three times on different robots, identical:", k(new[1]) == k(new[len(J) - 1]) == k(new[len(J) - 2]), k(new[1])); n = len(old); a = np.array([o["success"] for o in old]); b = np.array([new[i]["success"] for i in range(n)])
    print("%d futures in %.0f s (slow way: %.0f s of worker time each on average, fast: %.1f)" % (n + 2, w, np.mean([o["wall"] for o in old]), np.mean([r["wall"] for r in R]))); print("same outcome %d of %d; held: slow %d, fast %d; only slow %d, only fast %d; blow-ups %d" % ((a == b).sum(), n, a.sum(), b.sum(), (a & ~b).sum(), (b & ~a).sum(), sum(r["blowups"] for r in R)))
    for w in ("light", "heavy"): print(w, {c: "slow %d fast %d of %d" % tuple(sum(z) for z in zip(*[(int(o["success"]), int(new[i]["success"]), 1) for i, o in enumerate(old) if o["belief"] == w and o["close"] == c])) for c in G})
    json.dump([dict(old=o, new=new[i]) for i, o in enumerate(old)], open(os.path.join(ROOT, "teach/out/fast/check.json"), "w"))

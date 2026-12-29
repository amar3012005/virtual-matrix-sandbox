"""Try 10 futures in the sandbox, act on the best.
For each layout: look once with the robot's own camera, rebuild the scene in a sandbox from what was SEEN, roll out 10 candidate grips there under a believed ball
weight (light / heavy), choose, then run the chosen grip on the "real" robot (a separate world with the true layout, true weight and other sensor noise).
    python -m teach.rax_mem.futures <workers> <first layout> <layouts> <tag>     -> teach/out/rax_mem/<tag>.json (one row per layout)
Real outcomes are recorded for both true weights so that every memory arm can later be compared on identical trials (memory_test.py)."""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import ROOT
WEIGHT = dict(light={}, heavy=dict(mass=.7)); GRIPS = [.66, .72, .80, .88, .96]; DEPTHS = [.010, .007]; CAND = [(c, z) for z in DEPTHS for c in GRIPS]   # 10 futures
OUT = os.path.join(ROOT, "teach/out/rax_mem"); CAP = 1100           # a future is one attempt: 22 s of robot time


def look(a):
    """what the robot sees at the start: ball and table relative to its pelvis, from one or more RGB-D frames.  No true pose is used."""
    import shutil, teach.rax_mem.world as Wd
    seed, tag = a; sys.path.insert(0, Wd.SKILL); import perception as P
    Wd.E.Live = lambda *a, **k: None; d = os.path.join(OUT, tag, "look_%d" % seed); T = Wd.MemTools(d); T.set_ball(); T.begin(seed); e = T.e; B = []
    F = np.tile(np.concatenate([e.q_cmd, e.h_cmd]), (50, 1)); F[:, 14] = np.linspace(e.q_cmd[14], .25, 50); e._run(F)      # lean a little to see the table edge
    for _ in range(5):
        b = P.find_ball(T.t_g1_observe())
        if b: B.append([*b["center"], b["table"]["z"], b["table"]["x_near"]])
        e._run(np.tile(F[-1], (5, 1)))
    shutil.rmtree(d, ignore_errors=True)
    if not B: return dict(seed=seed, seen=None)
    s = np.median(B, 0); t = e.d.xpos[e.ball] - e.d.xpos[e.pel]
    return dict(seed=seed, seen=[float(x) for x in s], check_err_cm=float(100 * np.linalg.norm(s[:2] - t[:2])))   # check_err is for the report only


def run(a):
    """kind sand: scene rebuilt from the look, one attempt.  kind real: true layout, full retries."""
    kind, seed, belief, c, z, seen, tag, show = a; import teach.rax_mem.world as Wd; E = Wd.E; E.LIMIT_STEPS = CAP if kind == "sand" else 3000; grip = dict(CLOSE=c, DZ=z)
    label = "%s: %s ball, squeeze %.2f" % ("future" if kind == "sand" else "real run", belief, c); d = os.path.join(OUT, tag, "%s_%d_%s_%.2f_%.3f" % (kind, seed, belief, c, z)); setup = None
    if kind == "sand":
        grip["MAX_STEP"] = CAP - 10
        def setup(T):
            e = T.e; reset = e.reset
            def rebuilt(s):
                class Fix:      # hands reset() the seen layout in place of random draws: table height, near edge, ball ahead of the edge, ball sideways, colours
                    def __init__(self, r): self.r = r; self.v = None
                    def uniform(self, lo, hi):
                        if self.v is None: self.v = [seen[3] + PEL, seen[4] + PELX, seen[0] - seen[4], seen[1]]
                        return self.v.pop(0) if self.v else self.r.uniform(lo, hi)
                    def __getattr__(self, n): return getattr(self.r, n)
                f = np.random.default_rng; first = [True]
                def rng(x=None):
                    if first[0]: first[0] = False; return Fix(f(x))
                    return f(x)
                np.random.default_rng = rng
                try: reset(s)
                finally: np.random.default_rng = f
            e.reset = rebuilt
    PEL, PELX = NOMINAL; f = os.path.join(d, "result.json")
    if os.path.exists(f): return json.load(open(f))       # finished before an interruption
    r = Wd.episode(seed + (50000000 if kind == "sand" else 0), d, WEIGHT[belief], grip, label, show, setup); r = dict(kind=kind, seed=seed, belief=belief, close=c, dz=z, **{k: r[k] for k in ("success", "fell", "sim_s", "wall", "attempts", "blowups", "first_try", "rc")}); json.dump(r, open(f, "w")); return r


NOMINAL = (.785, .0)      # height and forward offset of the standing robot's pelvis, measured in the empty sandbox by calibrate()


def calibrate(_=0):
    import teach.rax_mem.world as Wd
    Wd.E.Live = lambda *a, **k: None; T = Wd.MemTools(os.path.join(OUT, "cal")); T.begin(1); e = T.e; F = np.tile(np.concatenate([e.q_cmd, e.h_cmd]), (50, 1)); F[:, 14] = np.linspace(e.q_cmd[14], .25, 50); e._run(F); return [float(e.d.xpos[e.pel][2]), float(e.d.xpos[e.pel][0])]


def go(p, J):
    """all jobs, with progress; stops with an error if nothing finishes for 5 minutes"""
    it = p.imap_unordered(run, J); R = []
    while len(R) < len(J):
        R.append(it.next(timeout=300))
        if len(R) % 40 == 0: print("  %s %d/%d, %s" % (J[0][0], len(R), len(J), time.strftime("%H:%M:%S")), flush=True)
    return R


def setn(n): global NOMINAL; NOMINAL = tuple(n)


def choose(R):
    """R: the 10 futures under one belief.  Best = succeeded, its neighbours in squeeze succeeded too (margin), and quick"""
    ok = {(r["close"], r["dz"]): r["success"] for r in R}; t = {(r["close"], r["dz"]): r["sim_s"] for r in R}
    def score(k):
        i = GRIPS.index(k[0]); nb = [ok[g, z] for z in DEPTHS for j, g in enumerate(GRIPS) if (g, z) != k and abs(j - i) <= 1]; return ok[k] + .5 * np.mean(nb) - .002 * t[k]
    return max(CAND, key=score)


if __name__ == "__main__":
    w, s0, n, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = range(s0, s0 + n)
    with Pool(1) as p: nom = p.map(calibrate, [0])[0]
    print("standing pelvis", np.round(nom, 3), flush=True)
    with Pool(w, initializer=setn, initargs=(nom,), maxtasksperchild=1) as p:      # a fresh process per run: graphics memory of finished runs is otherwise never given back
        L = {r["seed"]: r for r in p.map(look, [(s, tag) for s in S], chunksize=1)}; print("looked: position error %.1f cm mean, not seen %d" % (np.mean([r["check_err_cm"] for r in L.values() if r["seen"]]), sum(r["seen"] is None for r in L.values())), flush=True)
        t = time.time(); F = go(p, [("sand", s, b, c, z, L[s]["seen"], tag, s == s0 and b == "heavy") for s in S if L[s]["seen"] for b in WEIGHT for c, z in CAND]); wt = time.time() - t
        rob = sum(r["sim_s"] for r in F); print("%d futures: %.0f s of robot time in %.0f s = %.1fx real time; blow-ups %d" % (len(F), rob, wt, rob / wt, sum(r["blowups"] for r in F)), flush=True)
        P = {(s, b): choose([r for r in F if r["seed"] == s and r["belief"] == b]) for s in S if L[s]["seen"] for b in WEIGHT}
        J = sorted({(s, true, *k) for s in S if L[s]["seen"] for true in WEIGHT for k in (P[s, "light"], P[s, "heavy"], (.72, .010), (.80, .010))}); Q = {(r["seed"], r["belief"], r["close"], r["dz"]): r for r in go(p, [("real", s, b, c, z, None, tag, s == s0) for s, b, c, z in J])}
    rows = []
    for s in S:
        if not L[s]["seen"]: rows.append(dict(seed=s, seen=None)); continue
        g = lambda true, k: {x: Q[(s, true, *k)][x] for x in ("success", "attempts", "sim_s", "fell", "blowups")}
        rows.append(dict(seed=s, look=L[s], plan={b: P[s, b] for b in WEIGHT}, predicted={b: [r["success"] for r in F if r["seed"] == s and r["belief"] == b and (r["close"], r["dz"]) == P[s, b]][0] for b in WEIGHT}, futures=[r for r in F if r["seed"] == s],
                         real={true: dict(plan_light=g(true, P[s, "light"]), plan_heavy=g(true, P[s, "heavy"]), fixed72=g(true, (.72, .010)), fixed80=g(true, (.80, .010))) for true in WEIGHT}))
    json.dump(dict(nominal=nom, speed=rob / wt, futures_wall_s=wt, rows=rows), open(os.path.join(OUT, tag + ".json"), "w")); rows = [r for r in rows if r.get("look")]
    print("real picks out of %d layouts (first-attempt picks)" % len(rows)); print("%-12s %14s %14s %14s %14s" % ("true ball", "plan:light", "plan:heavy", "fixed .72", "fixed .80"))
    for true in WEIGHT: print("%-12s" % true, *["%14s" % ("%d (%d)" % (sum(r["real"][true][k]["success"] for r in rows), sum(r["real"][true][k]["success"] and r["real"][true][k]["attempts"] == 1 for r in rows))) for k in ("plan_light", "plan_heavy", "fixed72", "fixed80")])
    for b in WEIGHT: print("futures picked, believed %s:" % b, {"%.2f/%.3f" % k: sum(r["success"] for r in F if r["belief"] == b and (r["close"], r["dz"]) == k) for k in CAND})
    print("blow-ups in real runs", sum(r["blowups"] for r in Q.values()), "| total %.0f s" % (time.time() - t0))

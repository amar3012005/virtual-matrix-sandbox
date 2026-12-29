"""Makes the start moments for the set-down test: a part at my chest, standing in front of its place (SHELF=0 lower, 1 upper).  Fresh room layouts, nobody has practised on them.
.venv/bin/python -m teach.restack.explore.moments practice|hidden PER_PART FIRST_SEED"""
import os, sys, copy, pickle, time, collections
from multiprocessing import Pool
from teach.restack import robot as B, room as R
OUT = os.path.join(R.OUT, "explore"); SHELF = int(os.environ.get("SHELF", 1));      # 0 lower, 1 upper
SKILL = os.path.join(B.HOME, "skill"); N = ["filter", "piston", "gear", "shock", "bracket"]


def snap(w, mem):
    d = w.d; return dict(q=d.qpos.copy(), v=d.qvel.copy(), a=d.qacc_warmstart.copy(), c=d.ctrl.copy(), t=d.time, py=copy.deepcopy({k: getattr(w, k, None) for k in B.KEEP}), g=copy.deepcopy({k: v for k, v in w.gait.__dict__.items() if k not in ("e", "f")}), mem=copy.deepcopy(mem))


def one(a):
    seed, folder, only = a; sys.path.insert(0, SKILL); import find_all, grasp, putdown, see
    w = one.w = getattr(one, "w", None) or B.Hands(); w.reset(seed, "x", publish=False); b = B.Bot(w, "M"); b.note = b.bookmark = b.remember = lambda *a, **k: None; got = []
    try: b.tuck(); find_all.survey(b)
    except Exception as x: return [(seed, "survey", repr(x)[:80])]
    s0 = snap(w, b.memory)
    for n in N:
        slot = w.L["want"].index(N.index(n))
        if slot // 3 != SHELF or n != only: continue
        if b.memory.get("goal", {}).get(n) != slot or n not in s0["mem"]["parts"]: got.append((seed, n, "not recognised")); continue
        w.reset(seed, "x", publish=False); b.memory = B.restore(w, copy.deepcopy(s0)); w.limit = w.steps + 9000
        try:
            if not grasp.pick(b, n, tries=4)[0]: got.append((seed, n, "no grip")); continue
            for _ in range(3):
                off, _w = grasp.walk_up(b, [see.COLS[slot % 3], putdown.DEEP[SHELF], see.TOP[SHELF]], SHELF, putdown.RIGHT, -1)
                if off < .11: break
            if grasp.held(b) < grasp.HOLDING: got.append((seed, n, "lost")); continue
        except RuntimeError as x: got.append((seed, n, str(x))); continue
        s = snap(w, b.memory); s.update(seed=seed, part=n, slot=slot); pickle.dump(s, open(os.path.join(folder, "%s_%d.pkl" % (n, seed)), "wb")); got.append((seed, n, "ok"))
        s0["mem"].pop("held", None); s0["mem"].pop("foot", None)
    return got


WANT = [n for n in os.environ.get("PARTS", ",".join(N)).split(",")]
if __name__ == "__main__":
    kind, per, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); f = os.path.join(OUT, kind); os.makedirs(f, exist_ok=True); t = time.time(); have = lambda n: sum(x.startswith(n + "_") for x in os.listdir(f)); used = {n: set() for n in N}; why = collections.Counter()
    with Pool(5) as P:
        while True:                                                      # one room per part that is still missing
            J = []
            for n in WANT:
                s = seed
                for _ in range(per - have(n)):
                    while s in used[n] or R.layout(s)["want"].index(N.index(n)) // 3 != SHELF or os.path.exists(os.path.join(f, "%s_%d.pkl" % (n, s))): s += 1
                    used[n].add(s); J.append((s, f, n))
            if not J or max(map(len, used.values())) > 40: break
            J = [j for k in range(per) for j in [[x for x in J if x[2] == n][k:k + 1] for n in WANT] for j in j]
            for r in P.imap_unordered(one, J, 1):
                for s, n, w in r: why[(n, w)] += 1
                print("%4.0f s" % (time.time() - t), {n: have(n) for n in N}, {k: v for k, v in why.items() if k[1] != "ok"}, flush=True)
    print("done", flush=True)

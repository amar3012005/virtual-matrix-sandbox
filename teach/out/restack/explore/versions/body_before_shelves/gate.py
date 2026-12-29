"""The gate: a new skill version replaces the old one only if no part gets worse.
python -m teach.restack.explore.gate NEW_SKILL [OLD_SKILL=best_skill] [ROOMS=gate] [--accept]
Both versions start from the same moments.  A part that scores lower is tried once more by both, and the two runs count together: one unlucky run must not decide.
Accepted: every part at least as good as before, and more right in total.  With --accept the new version is then copied to best_skill and the old one is kept in out/restack/explore/versions."""
import os, sys, glob, json, time, shutil
from multiprocessing import Pool
from teach.restack.arms import Hands
from teach.restack.explore.body import *


def one(a):
    f, skill = a; w = one.w = getattr(one, "w", None) or Hands(); bot, mem, s = begin(w, f, os.path.join(OUT, "diag"), False, 150); k = Skill(skill, mem)
    try: r = k.do("import setdown\nout = setdown.main(bot)", bot, [])
    finally: k.close()
    return skill, s["part"], dict(verdict(w, s), room=int(s["seed"]), error=r["error"][-200:])


def decide(old, new):
    """old, new: {part: [right, right, ...]}  ->  (accepted, reasons)"""
    worse = [n for n in N if sum(new[n]) / max(1, len(new[n])) < sum(old[n]) / max(1, len(old[n]))]; short = [n for n in N if len(new[n]) < 4 or len(new[n]) != len(old[n])]; more = sum(map(sum, new.values())) > sum(map(sum, old.values()))
    why = ["%s got worse" % n for n in worse] + ["%s was not tested enough" % n for n in short] + ([] if more else ["not more right in total"]); return not why, why


if __name__ == "__main__":
    A = [a for a in sys.argv[1:] if a != "--accept"]; best = os.path.join(HERE, "best_skill"); new = os.path.abspath(A[0]); old = os.path.abspath(A[1]) if len(A) > 1 else best; F = {n: sorted(glob.glob(os.path.join(OUT, A[2] if len(A) > 2 else "gate", n + "_*.pkl"))) for n in N}; t = time.time(); R_ = {s: {n: [] for n in N} for s in (old, new)}; log = []
    def run(P, parts):
        for s, n, v in P.imap_unordered(one, [(f, s) for n in parts for f in F[n] for s in (old, new)], 1): R_[s][n].append(v["right"]); log.append(dict(v, skill=os.path.basename(s), part=n))
    show = lambda s: "  ".join("%s %d/%d" % (n, sum(R_[s][n]), len(R_[s][n])) for n in N)
    with Pool(5) as P:
        run(P, N); print("first run   old: %s\n            new: %s" % (show(old), show(new)), flush=True)
        again = [n for n in N if sum(R_[new][n]) < sum(R_[old][n])]
        if again: run(P, again); print("again %s\n            old: %s\n            new: %s" % (again, show(old), show(new)), flush=True)
    ok, why = decide(R_[old], R_[new]); print("GATE %s %s   %.0f s" % ("OPEN: accepted" if ok else "CLOSED: the old version stays.", "; ".join(why), time.time() - t)); print({n: [(l["room"], l["why"]) for l in log if l["part"] == n and l["skill"] == os.path.basename(new) and not l["right"]] for n in N})
    json.dump(dict(old=old, new=new, accepted=ok, why=why, log=log), open(os.path.join(OUT, "gate_last.json"), "w"), indent=1)
    if ok and "--accept" in sys.argv and old == best: v = os.path.join(OUT, "versions", time.strftime("%Y%m%d_%H%M%S")); shutil.copytree(best, v); shutil.copytree(new, best, dirs_exist_ok=True); print("best_skill replaced; the old one is in", v)
    sys.exit(0 if ok else 1)

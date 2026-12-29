"""The hidden exam.   python -m teach.restack.explore.judge LABEL     Freezes workspace/skill, runs it alone on every hidden moment, scores from the true physics.  The agent never sees any of this."""
import os, sys, json, glob, time, shutil, math, collections
from multiprocessing import Pool
from teach.restack.arms import Hands
from teach.restack.explore.body import *
LIMIT = 150


def one(a):
    f, skill, home = a; w = one.w = getattr(one, "w", None) or Hands(); bot, mem, s = begin(w, f, home, False, LIMIT); T = []; k = Skill(skill, mem)
    try: r = k.do("import setdown\nout = setdown.main(bot)", bot, T)
    finally: k.close()
    return dict(moment=os.path.basename(f), part=s["part"], says=r["out"], error=r["error"][-300:], robot_s=round(w.steps * B.DT - bot._t0, 1), trace=T, **verdict(w, s))


def wilson(k, n, z=1.96): p = k / n; d = 1 + z * z / n; c = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return (c - h) / d, (c + h) / d


if __name__ == "__main__":
    label = sys.argv[1]; home = os.path.join(OUT, "exam", label); skill = os.path.join(home, "skill"); os.path.exists(home) and sys.exit("%s was already judged" % label); shutil.copytree(sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, "skill"), skill, ignore=shutil.ignore_patterns("__pycache__")); F = sorted(glob.glob(os.path.join(OUT, "hidden", "*.pkl"))); t = time.time()
    with Pool(5) as P: A = P.map(one, [(f, skill, home) for f in F], 1)
    json.dump(A, open(os.path.join(home, "result.json"), "w"), indent=1); k = sum(a["right"] for a in A); lo, hi = wilson(k, len(A)); shutil.rmtree(os.path.join(home, "captures"), ignore_errors=True)
    print("%s: %d of %d right (%.0f %%, 95 %% range %.0f to %.0f)  took %.0f s" % (label, k, len(A), 100 * k / len(A), 100 * lo, 100 * hi, time.time() - t)); print({n: "%d/%d" % (sum(a["right"] for a in A if a["part"] == n), sum(a["part"] == n for a in A)) for n in N}, dict(collections.Counter(a["why"] for a in A)))

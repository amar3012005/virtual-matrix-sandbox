"""One practice test: the agent's skill alone in many practice rooms at once (./robot test low|top [parts] ).  Practice rooms only; gate and exam rooms are others and stay hidden."""
import os, sys, glob, json, shutil, collections
from multiprocessing import Pool
from teach.restack.arms import Hands
from teach.restack.explore.body import *
BOOK = os.path.join(OUT, "tests.json"); SETS = dict(low="learn_low", top="learn_top"); T_ = os.path.join(WORK, "tests")
SAY = {"right": "RIGHT", "fell": "I fell", "held": "NOT RIGHT: still caught in my hand", "dropped": "NOT RIGHT: it fell off the shelf", "tipped": "NOT RIGHT: it lies on its side", "leaning": "NOT RIGHT: it leans or stands on the rim", "off": "NOT RIGHT: it stands, but too far from the centre", "touching": "NOT RIGHT: it stands, but my hand still touches it"}


def one(a):
    f, skill, home, live = a; os.makedirs(home, exist_ok=True); w = one.w = getattr(one, "w", None) or Hands(); bot, mem, s = begin(w, f, home, live, 150, "practice"); T = []; k = Skill(skill, mem)
    try: r = k.do("import setdown\nout = setdown.main(bot)", bot, T)
    finally: k.close()
    v = verdict(w, s); w.live = None; end = SAY[v["why"]] + ("" if v["x"] is None else "  (from the centre: x %+d mm, y %+d mm, height %+d mm)" % (v["x"], v["y"], v["z"])); open(os.path.join(home, "trace.txt"), "w").write("\n".join(T + ([r["error"]] if r["error"] else []) + ["my skill says: %s" % r["out"], end]) + "\n")
    return dict(room=os.path.basename(home), part=s["part"], right=v["right"], why=v["why"], end=end, s=round(w.steps * B.DT - bot._t0), says=str(r["out"])[-260:], error=r["error"][-300:])


def test(which, parts=None):
    b = json.load(open(BOOK)) if os.path.exists(BOOK) else dict(allowed=0, tests=[])
    if len(b["tests"]) >= b["allowed"]: return "No tests left (%d used). Tidy the skill and the notes; the round ends here." % len(b["tests"])
    parts = parts or N; F = [(h, n, i, f) for h in (("low", "top") if which == "both" else (which,)) for n in parts for i, f in enumerate(sorted(glob.glob(os.path.join(OUT, SETS[h], n + "_*.pkl"))))]
    if not F: return "low, top or both; parts: " + ",".join(N)
    n = len(b["tests"]) + 1; d = os.path.join(T_, "%02d" % n); shutil.copytree(os.path.join(WORK, "skill"), os.path.join(d, "code"), ignore=shutil.ignore_patterns("__pycache__")); J = [(f, os.path.join(d, "code"), os.path.join(d, "%s_%s_%d" % (h, p, i + 1)), k == 0) for k, (h, p, i, f) in enumerate(F)]
    with Pool(5) as P: A = P.map(one, J, 1)
    b["tests"].append(dict(which=which, parts=parts, right=sum(a["right"] for a in A), of=len(A), rooms={a["room"]: a["why"] for a in A})); json.dump(b, open(BOOK, "w"), indent=1)
    head = "Test %d: %d of %d right.  " % (n, sum(a["right"] for a in A), len(A)) + ",  ".join("%s %s %d/%d" % (h, p, sum(a["right"] for a in A if a["room"].startswith("%s_%s_" % (h, p))), sum(a["room"].startswith("%s_%s_" % (h, p)) for a in A)) for h in ("low", "top") for p in N if any(a["room"].startswith("%s_%s_" % (h, p)) for a in A))
    return head + "\n" + "\n".join("%-14s %3d s  %s%s" % (a["room"], a["s"], a["end"], "" if a["right"] else "\n      says %s %s" % (a["says"], a["error"])) for a in A) + "\nTraces and pictures: tests/%02d/ROOM/trace.txt and tests/%02d/ROOM/captures/.  Tests used: %d of %d" % (n, n, len(b["tests"]), b["allowed"])

"""Repair loop: run the skill in teach/fast/rax_ws/skill on ten robots, write down what every grab felt like, keep a new version only if it is better and breaks nothing.
    python -m teach.fast.repair practice "<one line: what you changed and why>"        30 tables (10 each: heavy 700 g, middle 350 g, light 58 g), about 50 s
    python -m teach.fast.repair fails "<...>"                                          only the tables the accepted version still fails, quicker
Evidence: teach/fast/rax_ws/evidence/<heavy|light>_<table>.csv (10 rows a second) and .txt (the skill's own log).  Accepted version: rax_ws/accepted"""
import os, sys, json, time, shutil, ast, subprocess
from teach.fast.lane import Futures, ROOT, layout
WS = os.path.join(ROOT, "teach/fast/rax_ws"); BASE = 7360000; ALLOWED = {"numpy", "scipy", "cv2", "json", "os", "sys", "time", "math", "traceback", "warnings", "motion", "perception", "pick", "__future__"}


def jobs(base, n, balls=("heavy", "middle", "light")): return [dict(slot=(i + k * n) % 10, seed=base + i, layout=layout(base + i), belief=b, close=None, dz=None, evidence="%s_%d" % (b, i)) for k, b in enumerate(balls) for i in range(n)]


def clean(d):
    """the skill may use only what a robot has: its tools and plain maths"""
    for f in os.listdir(d):
        if f.endswith(".py"):
            t = ast.parse(open(os.path.join(d, f)).read())
            for x in ast.walk(t):
                for m in ([a.name for a in x.names] if isinstance(x, ast.Import) else [x.module or ""] if isinstance(x, ast.ImportFrom) else []):
                    if m.split(".")[0] not in ALLOWED: raise SystemExit("%s may not import %s" % (f, m))
                if isinstance(x, ast.Name) and x.id in ("eval", "exec", "__import__", "globals", "open") and f != "perception.py" and x.id != "open": raise SystemExit("%s may not use %s" % (f, x.id))


def run(skill, J, title, ev=None):
    os.environ["G1_SKILL"] = skill; os.environ["G1_EVIDENCE"] = ev or ""; F = Futures(10)
    try: return F.ask([{k: v for k, v in j.items() if ev or k != "evidence"} for j in J], "repair", title)
    finally: F.close()


def table(R): return {b: "kept %d of %d" % (sum(r["kept"] for r in R if r["belief"] == b), sum(r["belief"] == b for r in R)) for b in dict.fromkeys(r["belief"] for r in R)}


if __name__ == "__main__":
    what = sys.argv[1]; note = sys.argv[2] if len(sys.argv) > 2 else ""; S = os.path.join(WS, "skill"); A = os.path.join(WS, "accepted"); H = os.path.join(WS, "history.jsonl"); ev = os.path.join(WS, "evidence"); clean(S); os.makedirs(ev, exist_ok=True); t = time.time(); J = jobs(BASE, 10)
    best = json.load(open(os.path.join(WS, "best.json"))) if os.path.exists(os.path.join(WS, "best.json")) else None
    if what == "fails" and best: J = [j for j in J if (j["belief"], j["seed"]) in {(r["belief"], r["seed"]) for r in best["rows"] if not r["kept"]}]
    R = run(S, J, "RAX repair: " + (note or "current skill"), ev); w = time.time() - t
    for r in sorted(R, key=lambda r: (r["belief"], r["seed"])): print("%-5s table %d  %-8s held for %s s  %s%s" % (r["belief"], r["seed"] - BASE, "KEPT" if r["kept"] else "failed", r["held_s"], "FELL " if r["fell"] else "", ("| " + r["why"].strip().splitlines()[-1]) if r["why"] and not r["kept"] else ""))
    n = {b: sum(r["kept"] for r in R if r["belief"] == b) for b in dict.fromkeys(r["belief"] for r in R)}; secs = sum(min(8, max(r["held_s"] or [0])) for r in R); print(table(R), "| best hold per table, average %.1f s | %.0f s" % (secs / max(1, len(R)), w)); keep = None
    if what == "practice":
        keep = best is None or all(n[b] >= best["n"][b] - 1 for b in n) and (sum(n.values()), secs) > (sum(best["n"].values()), best["secs"])
        if keep: shutil.rmtree(A, ignore_errors=True); shutil.copytree(S, A, ignore=shutil.ignore_patterns("__pycache__")); json.dump(dict(n=n, secs=secs, rows=R, note=note), open(os.path.join(WS, "best.json"), "w"))
        print("ACCEPTED: now the version to beat" if keep else "NOT ACCEPTED: best so far is %s (copy in rax_ws/accepted)" % best["n"])
    open(H, "a").write(json.dumps(dict(t=time.time(), what=what, note=note, n=n, of=len(R), secs=round(secs, 1), wall=round(w, 1), accepted=keep)) + "\n")

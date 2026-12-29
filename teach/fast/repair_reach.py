"""Repair loop for the reach, through the robot's own camera, on the combined robot (Kalman filter, sensors 20 ms late, prediction when shoved).
    python -m teach.fast.repair_reach fails "<what you changed and why>"       only the practice tables the accepted version misses
    python -m teach.fast.repair_reach practice "<...>"                         all practice tables; the only way a version gets accepted
Practice tables: rax_ws/reach_tables.json, [[seed, ball], ...].  Evidence: rax_ws/evidence_reach/<ball>_<seed>/"""
import os, sys, json, time, shutil
from teach.fast.lane import ROOT
WS = os.path.join(ROOT, "teach/fast/rax_ws"); EV = os.path.join(WS, "evidence_reach"); os.environ["G1_SENSES"] = "auto:4"; os.environ["G1_TRACE"] = EV

if __name__ == "__main__":
    from teach.fast.repair import clean; from teach.fast.camera_check import run
    what, note = sys.argv[1], sys.argv[2]; S = os.path.join(WS, "skill"); A = os.path.join(WS, "accepted"); B = os.path.join(WS, "best_reach.json"); clean(S); t = time.time(); J = [tuple(x) for x in json.load(open(os.path.join(WS, "reach_tables.json")))]
    best = json.load(open(B)) if os.path.exists(B) else None
    if what == "fails": J = [j for j in J if "%s_%d" % (j[1], j[0]) not in best["kept"]]
    R = sorted(run(S, J), key=lambda r: (r["seed"], r["ball"])); kept = ["%s_%d" % (r["ball"], r["seed"]) for r in R if r["kept"]]; secs = round(sum(min(8, r["held_s"]) for r in R), 1); w = time.time() - t; keep = None
    for r in R:
        k = "%s_%d" % (r["ball"], r["seed"]); shutil.copy(os.path.join(ROOT, "teach/out/fast/camera", "%d_%s" % (r["seed"], r["ball"]), "print.txt"), os.path.join(EV, k, "skill_log.txt"))
        print("%-15s %-6s best hold %.1f s, attempts %d%s%s" % (k, "KEPT" if r["kept"] else "failed", r["held_s"], r["attempts"], ", FELL" if r["fell"] else "", (" | " + r["err"].strip().splitlines()[-1][:200]) if r["err"].strip() and r["rc"] else ""))
    print("kept %d of %d | %.0f s" % (len(kept), len(R), w))
    if what == "practice":
        keep = best is None or len(set(best["kept"]) - set(kept)) <= 1 and (len(kept), secs) > (len(best["kept"]), best["secs"])
        if keep: shutil.rmtree(A, ignore_errors=True); shutil.copytree(S, A, ignore=shutil.ignore_patterns("__pycache__")); json.dump(dict(kept=kept, of=len(R), secs=secs, note=note), open(B, "w"))
        print("ACCEPTED: now the version to beat" if keep else "NOT ACCEPTED: best so far kept %d (copy in rax_ws/accepted)" % len(best["kept"]))
    open(os.path.join(WS, "history_reach.jsonl"), "a").write(json.dumps(dict(t=time.time(), what=what, note=note, kept=len(kept), of=len(R), secs=secs, wall=round(w, 1), accepted=keep)) + "\n")

"""Fresh tables the repair agent never sees.   python -m teach.fast.final <first|second half: 0|1> <name=skill dir> ..."""
import sys, json, os
from teach.fast.lane import ROOT
from teach.fast.repair import run, jobs, table
if __name__ == "__main__":
    for a in sys.argv[2:]:
        n, d = a.split("="); R = run(os.path.join(ROOT, d), jobs(7350000 + 100 * int(sys.argv[1]), 8, ("light", "w200", "middle", "w500", "heavy")), "Fresh tables: " + n); print("%-10s" % n, table(R), "| old 2 s rule", {b: sum(r["success"] for r in R if r["belief"] == b) for b in dict.fromkeys(r["belief"] for r in R)}, "| fell", sum(r["fell"] for r in R), "blow-ups", sum(r["blowups"] for r in R), flush=True)
        json.dump(R, open(os.path.join(ROOT, "teach/out/fast/final_%s_%s.json" % (n, sys.argv[1])), "w"))

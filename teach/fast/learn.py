"""Do robots that share what they learn while running do better than the same robots learning alone?  Same tables, same ball, no hint about the grip.
    python -m teach.fast.learn [first set=0] [sets=2] [tables each=3]"""
import os, sys, json, time
from teach.fast.lane import Futures, ROOT, layout
if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]] + [0, 2, 3][len(sys.argv) - 1:]; D = os.path.join(ROOT, "teach/out/fast"); F = Futures(10); T = {}
    for s in range(a[0], a[0] + a[1]):
        for share in (False, True) if (s - a[0] + a[1]) % 2 == 1 else (True, False) if a[1] > 1 else (False, True):
            b = os.path.join(D, "board_%d_%s_%d.jsonl" % (s, "shared" if share else "alone", time.time())); J = [dict(slot=i, seed=830000 + 1000 * s + 10 * k + i, layout=layout(830000 + 1000 * s + 10 * k + i), belief="heavy", close=.72, dz=.010, board=b, share=share) for k in range(a[2]) for i in range(10)]
            t = time.time(); R = F.ask(J, "learn", "Heavy ball, no hint. " + ("Robots tell each other what they learn while running" if share else "Each robot learns alone"), b); w = time.time() - t; T[s, share] = R
            print("set %d %-6s kept 8 s, tables 1..%d: %s of 10 | total %d of %d (old 2 s rule %d) | %.0f s | blow-ups %d fell %d" % (s, "SHARED" if share else "alone", a[2], [sum(r["kept"] for r in R if r["turn"] == k) for k in range(a[2])], sum(r["kept"] for r in R), len(R), sum(r["success"] for r in R), w, sum(r["blowups"] for r in R), sum(r["fell"] for r in R)), flush=True)
            json.dump(R, open(b[:-6] + ".results.json", "w"))
    F.close()

"""Does a memory make the robot pick up better?   python -m teach.rax_mem.memory_test <tag> [sequences]

RULES, written before the main data existed (2026-12-23):
- Four look-alike balls told apart by colour.  Each is light (58 g) or heavy (700 g); the camera cannot see which.  40 pick-ups per sequence.  Each colour is swapped for the other
  weight once, at a random time.  Every pick-up is a recorded real run from futures.py, so all arms face identical trials.
- An arm supplies ONE thing: the believed weight of this colour.  The 10 futures under that belief choose the grip.  Default belief: light.
- What is written after a pick-up comes only from the robot: its own "held / not held" verdict.  If the sandbox under the OTHER weight predicted that outcome for this grip and the
  sandbox under the believed weight did not, the belief is corrected; otherwise nothing is written.  The judge's score is never shown to a memory.
- Scenario "in order": records arrive as they happen.  Scenario "late report": 10 pick-ups after a swap, a second robot's OLD record about that colour (true before the swap) arrives.
- Arms: none | fixed .80 squeeze (no belief, no futures) | list, newest arrival first | list, newest observation first | ICARUS without links | ICARUS with update links | oracle (true weight).
- Score: judged pick-ups out of 40, averaged over sequences; also how often the belief was right.  Colour is an exact word (as in the blog); no colour noise is tested."""
import os, sys, json, time, ast, numpy as np
from datetime import datetime, timezone
from teach.pm_tracker import ROOT
OUT = os.path.join(ROOT, "teach/out/rax_mem"); HOME = os.path.join(OUT, "icarus_home"); COL = ["red", "green", "blue", "purple"]; OTHER = dict(light="heavy", heavy="light"); T0 = 1797984000
LINE = "%s ball grip fact: believed weight %s"


class ListMem:
    def __init__(self, by): self.by, self.R = by, []
    def write(self, c, w, t, late=False): self.R.append((c, w, t, len(self.R)))
    def read(self, c):
        q = [r for r in self.R if r[0] == c]; return max(q, key=lambda r: r[2] if self.by == "observed" else r[3])[1] if q else None


class Icarus:
    """recall and correction through ICARUS itself (save_memory, update links, lexical recall), own engine and own folder"""
    def __init__(self, cl, org, linked): self.c, self.org, self.linked, self.cur, self.ms, self.sv = cl, org, linked, {}, [], []
    def save(self, c, w, t, old=None):
        a = dict(title="%s ball" % c, content=LINE % (c, w), tags=["grip", c], org=self.org, scope="repo", source_type="text", valid_time=datetime.fromtimestamp(T0 + t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"))
        if old: a.update(relationship="update", related_to=old)
        s = time.perf_counter(); r = self.c.call("save_memory", a)["id"]; self.sv.append(1e3 * (time.perf_counter() - s)); return r
    def write(self, c, w, t, late=False):
        if not self.linked: self.save(c, w, t); return
        o = self.cur.get(c)
        if o and t < o[2]: i = self.save(c, w, t, o[0]); i = self.save(c, o[1], o[2], i); self.cur[c] = (i, o[1], o[2])      # an older observation: keep it in history, put the newer fact back on top
        else: self.cur[c] = (self.save(c, w, t, o and o[0]), w, t)
    def read(self, c):
        s = time.perf_counter(); h = self.c.call("recall", dict(query="%s ball grip fact" % c, org=self.org, topK=5, usePq=False, scope="repo", tags=[])); self.ms.append(1e3 * (time.perf_counter() - s))
        h = [x for x in (h if isinstance(h, list) else []) if x["text"].startswith("%s ball" % c)]; return h[0]["text"].rsplit(" ", 1)[1] if h else None


def client():
    os.environ["ICARUS_DAEMON_PORT"] = "48917"; sys.dont_write_bytecode = True; sys.path.insert(0, os.path.expanduser("~/Projects/icarus-physical-memory/src"))
    from robotmemory.store.icarus_sync import IcarusClient
    os.makedirs(HOME, exist_ok=True); old = os.environ["HOME"]; os.environ["HOME"] = HOME      # icarus_fenced: the user's own ICARUS store is write-protected for this process
    try: return IcarusClient(icarus_bin=os.path.join(ROOT, "teach/rax_mem/icarus_fenced"), icarus_home=os.path.join(HOME, ".icarus"), cwd=HOME)
    finally: os.environ["HOME"] = old


def table(tag):
    """per layout and true weight: the grip chosen under each belief, the judge's result, the robot's own verdict, and what the sandbox predicted for that grip under each belief"""
    D = json.load(open(os.path.join(OUT, tag + ".json"))); T = []
    for r in D["rows"]:
        if not r.get("look"): continue
        F = {(f["belief"], f["close"], f["dz"]): f["success"] for f in r["futures"]}; e = dict(seed=r["seed"])
        for true in OTHER:
            for b in OTHER:
                k = tuple(r["plan"][b]); L = open(os.path.join(OUT, tag, "real_%d_%s_%.2f_%.3f" % (r["seed"], true, *k), "print.txt")).read().strip().splitlines()[-1]; own = bool(ast.literal_eval(L)["ok"])
                e[true, b] = dict(judge=r["real"][true]["plan_" + b]["success"], own=own, pred={x: F[(x, *k)] for x in OTHER})
            e[true, "fixed"] = r["real"][true]["fixed80"]["success"]
        T.append(e)
    return T, D


def sequence(r, late):
    w = {c: r.choice(["light", "heavy"]) for c in COL}; sw = {c: int(r.integers(8, 28)) for c in COL}; S = []
    for i in range(40):
        c = COL[r.integers(4)]; S.append(dict(c=c, true=w[c] if i < sw[c] else OTHER[w[c]], lay=int(r.integers(10 ** 6)), late=[(x, w[x], sw[x] - 1) for x in COL if late and i == sw[x] + 10]))
    return S


def play(S, T, arm, mem):
    ok = right = wrong_after = 0
    for i, s in enumerate(S):
        for c, w, t in s["late"]:
            if mem: mem.write(c, w, 10 * t, late=True)
        e = T[s["lay"] % len(T)]
        if arm == "fixed .80": ok += e[s["true"], "fixed"]; continue
        b = s["true"] if arm == "oracle" else (mem.read(s["c"]) if mem else None) or "light"; x = e[s["true"], b]; ok += x["judge"]; right += b == s["true"]
        if mem:
            o = x["own"]
            if x["pred"][b] != o and x["pred"][OTHER[b]] == o: mem.write(s["c"], OTHER[b], 10 * i + 5)
    return ok, right


if __name__ == "__main__":
    tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; T, D = table(tag); real = set(os.listdir(os.path.expanduser("~/.icarus/data"))); cl = client(); run = "%x" % int(time.time()); res = {}; lat, sav = [], []
    print("%d layouts, %d sequences of 40 pick-ups" % (len(T), n))
    try:
        for late in (False, True):
            name = "late report" if late else "in order"; print("\n%-28s %14s %16s" % (name, "picked of 40", "belief right"))
            for arm in ("none", "fixed .80", "list newest arrival", "list newest observed", "ICARUS no links", "ICARUS linked", "oracle"):
                P = []
                for q in range(n):
                    mem = ListMem("arrival" if "arrival" in arm else "observed") if arm.startswith("list") else Icarus(cl, "g1%s%s%d%s" % (run, "L" if late else "I", q, "l" if "linked" in arm else "u"), "linked" in arm) if arm.startswith("ICARUS") else None
                    P.append(play(sequence(np.random.default_rng([77, q]), late), T, arm, mem))
                    if arm == "ICARUS linked": lat += mem.ms; sav += mem.sv
                P = np.array(P, float); res[name + "|" + arm] = P.tolist(); print("%-28s %8.1f ±%4.1f %15s" % (arm, P[:, 0].mean(), 1.96 * P[:, 0].std(ddof=1) / n ** .5 if n > 1 else 0, "-" if arm == "fixed .80" else "%.0f%%" % (100 * P[:, 1].mean() / 40)), flush=True)
    finally: cl.close(stop_daemon=True)
    print("\nICARUS recall: median %.1f ms, 99%% under %.1f ms (%d calls); save median %.1f ms" % (np.median(lat), np.percentile(lat, 99), len(lat), np.median(sav))); new = set(os.listdir(os.path.expanduser("~/.icarus/data"))) - real; print("user's own ICARUS store:", "untouched" if not new else "NEW ENTRIES %s" % sorted(new)[:5])
    json.dump(dict(res=res, recall_ms=[float(np.median(lat)), float(np.percentile(lat, 99))]), open(os.path.join(OUT, "memory_%s.json" % tag), "w"))

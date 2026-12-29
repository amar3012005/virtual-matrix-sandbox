"""Keeps the robot alive between the agent's commands and counts its attempts.   python -m teach.restack.explore.arena   (127.0.0.1:8795)"""
import os, sys, json, glob, time, shutil, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from teach.restack import robot as B
from teach.restack.arms import Hands
from teach.restack.show import say
from teach.restack.explore.body import *
LEDGER = os.path.join(OUT, "ledger.json"); S = dict(w=None, now=None); LIMIT = 150


def book(): return json.load(open(LEDGER)) if os.path.exists(LEDGER) else dict(allowed=0, tries=[])
def keep(b): json.dump(b, open(LEDGER + ".tmp", "w"), indent=1); os.replace(LEDGER + ".tmp", LEDGER)
def deck():
    """practice moments, the five parts taking turns"""
    F = {n: sorted(glob.glob(os.path.join(OUT, "learn_*", n + "_*.pkl"))) for n in N}; return [F[n][k] for k in range(max(map(len, F.values()))) for n in N if k < len(F[n])]


def status():
    b = book(); T = b["tries"]; return "Attempts used: %d of %d.%s\n" % (len(T), b["allowed"], "  An attempt is open." if S["now"] else "") + "\n".join("  %2d  %-5s %-8s to number %d   %s%s" % (i + 1, t["how"], t["part"], t["slot"] + 1, {True: "RIGHT", False: "not right", None: "open"}[t["right"]], "   (same start as %d)" % t["again"] if t["again"] else "") for i, t in enumerate(T))


def start(how, again):
    if S["now"]: return "An attempt is still open. Finish it with ./robot end"
    b = book(); T = b["tries"]
    if len(T) >= b["allowed"]: return "No attempts left in this round (%d of %d used). Write down what you learned; the round ends here." % (len(T), b["allowed"])
    if again and not 1 <= again <= len(T): return "There is no attempt %d" % again
    f = T[again - 1]["moment"] if again else next((f for f in deck() if f not in [t["moment"] for t in T]), None)
    if f is None: return "No fresh start left, use --again N"
    n = len(T) + 1; S["w"] = S["w"] or Hands(); bot, mem, s = begin(S["w"], f, WORK, True, LIMIT if how == "run" else 400, "attempt%d" % n); T.append(dict(how=how, part=s["part"], slot=s["slot"], moment=f, again=again, right=None, t=time.time())); keep(b)
    d = os.path.join(WORK, "attempts", "%02d" % n); os.makedirs(d, exist_ok=True); shutil.copytree(os.path.join(WORK, "skill"), os.path.join(d, "code"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")); S["now"] = dict(n=n, bot=bot, s=s, trace=[], d=d, skill=Skill(os.path.join(WORK, "skill"), mem)); say("Attempt %d (%s): the %s goes to number %d" % (n, "by hand, step by step" if how == "live" else "my program alone", s["part"], s["slot"] + 1), kind="decide")


def end():
    a = S["now"]
    if not a: return "No attempt is open"
    a["skill"].close(); w = S["w"]; v = verdict(w, a["s"]); w.live = None; b = book(); T = b["tries"][a["n"] - 1]; open(os.path.join(OUT, "judge_only.jsonl"), "a").write(json.dumps(dict(n=a["n"], **v)) + "\n"); T.update(right=v["right"], robot_s=round(w.steps * B.DT - a["bot"]._t0, 1)); keep(b); word = "RIGHT: the part stands in its frame and my hand has let go" if v["right"] else "NOT RIGHT"
    open(os.path.join(a["d"], "trace.txt"), "w").write("\n".join(a["trace"]) + "\n" + word + "\n"); S["now"] = None; say("Attempt %d: %s" % (a["n"], "right" if v["right"] else "not right"), v["right"], "result"); return "Attempt %d: %s.  Robot time %.0f s.  Everything I did: attempts/%02d/trace.txt.  Used %d of %d." % (a["n"], word, T["robot_s"], a["n"], len(b["tries"]), b["allowed"])


def do(code):
    a = S["now"]; k = len(a["trace"]); r = a["skill"].do(code, a["bot"], a["trace"]); bot = a["bot"]; T = a["trace"][k:]; T = T if len(T) < 40 else T[:12] + ["   ... (%d lines, see trace.txt at the end)" % (len(T) - 32)] + T[-20:]
    return "\n".join(["-- what my body did"] + T + (["-- printed", r["text"].rstrip()] if r["text"].strip() else []) + (["-- out = " + r["out"]] if r["out"] not in (None, "None") else []) + (["-- ERROR", r["error"]] if r["error"] else [])) + (("\n" + end()) if r.get("dead") or "stopped: fell" in r["error"] else "")


def handle(q):
    c = q["cmd"]
    if c == "status": return status()
    if c == "test":
        from teach.restack.explore.test import test
        t = test(q.get("which") or "both", q.get("parts")); say("Practice test: " + t.split("\n")[0], kind="result"); return t
    if c == "new": e = start("live", q.get("again")); return e or "Attempt %d is open. I stand at the rack with the %s in my hand; it belongs at number %d. bot.memory holds held, part, slot.\nUse ./robot do 'code', then ./robot end" % (S["now"]["n"], S["now"]["s"]["part"], S["now"]["s"]["slot"] + 1)
    if c == "do": return do(q["code"]) if S["now"] else "No attempt is open. ./robot new"
    if c == "end": return end()
    if c == "run":
        e = start("run", q.get("again"))
        if e: return e
        n = S["now"]["n"]; t = do("import setdown\nout = setdown.main(bot)"); return t + ("\n" + end() if S["now"] else "")
    return "?"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        try: t = handle(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        except Exception: traceback.print_exc(); t = "The robot side had an error, this is not your code: " + traceback.format_exc()[-200:].split("\n")[-2]
        b = t.encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


if __name__ == "__main__": print("arena ready", flush=True); HTTPServer(("127.0.0.1", 8795), H).serve_forever()

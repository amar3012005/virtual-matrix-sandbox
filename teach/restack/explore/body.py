"""The robot side of the wall: owns the simulator, answers only senses and moves, and starts the skill in its own closed process (workspace/front.py)."""
import os, sys, json, pickle, socket, subprocess, shutil, time, traceback, numpy as np
from multiprocessing.connection import Connection
from teach.restack import robot as B, room as R
from teach.restack.moments_names import N
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(HERE, "workspace"); OUT = os.path.join(R.OUT, "explore"); SHOW = os.path.join(os.path.dirname(HERE), "agent", "captures")
OPEN = set("where sense capture look turn walk go bend rise reach swing nudge squeeze upright let_go press posture tuck lift close_at grip wait note".split())
PROFILE = '(version 1)(allow default)(deny network*)(deny process-fork)(deny signal (target others))(deny file-write*)(deny file-read-data (subpath "/Users") (subpath "/private/tmp") (subpath "/private/var/folders"))(allow file-read-data (subpath "%s") (subpath "%s") (subpath "%s") (literal "%s"))(allow file-write* (literal "/dev/null"))'


class Skill:
    """the closed process in which the agent's code runs.  It has no simulator, no files but its own skill folder, no network"""
    def __init__(self, folder, memory):
        a, b = socket.socketpair(); py = os.path.join(R.ROOT, ".venv"); front = os.path.join(WORK, "front.py"); real = [os.path.realpath(p) for p in (py, sys.base_prefix, folder, front)]
        self.p = subprocess.Popen(["/usr/bin/sandbox-exec", "-p", PROFILE % tuple(real), os.path.join(py, "bin", "python"), "-B", "-s", "-P", real[3], str(b.fileno()), real[2]], pass_fds=[b.fileno()], cwd="/", env={"PATH": "/usr/bin:/bin", "HOME": "/var/empty", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE); b.close(); self.c = Connection(a.detach()); self.c.send_bytes(pickle.dumps(memory))

    def do(self, code, bot, trace, wall=240):
        """run code there; serve its senses and moves until it is finished.  Returns dict(out, error, text)"""
        self.c.send_bytes(pickle.dumps(dict(code=code))); end = time.time() + wall
        while True:
            if not self.c.poll(max(.1, end - time.time())): self.close(); return dict(out=None, error="my code computed too long without moving", text="", dead=True)
            try: q = json.loads(self.c.recv_bytes())
            except (EOFError, OSError): e = self.p.stderr.read().decode()[-600:]; self.close(); return dict(out=None, error="the code process ended: " + e, text="", dead=True)
            if "done" in q: return q["done"]
            try:
                if q["f"] not in OPEN: raise ValueError("there is no bot.%s" % q["f"])
                n = set(bot._shots); r = getattr(bot, q["f"])(*q["a"], **q["k"]); new = {k: bot._shots[k] for k in bot._shots if k not in n or q["f"] in ("capture", "look")}
                if q["f"] != "note": trace.append("%6.1f s  %s(%s)%s" % (bot._robot.steps * B.DT - bot._t0, q["f"], ", ".join([B.short(v) for v in q["a"]] + ["%s=%s" % (k, B.short(v)) for k, v in q["k"].items()]), "" if r is None else "  ->  " + B.short(r)))
                else: trace.append("          " + str(q["a"][0]))
                m = dict(r=r, shots=new, mem=None); bot._shots.clear()
            except RuntimeError as x: trace.append("          STOPPED: %s" % x); m = dict(stop=str(x))
            except Exception as x: m = dict(err="%s: %s" % (type(x).__name__, str(x)[:200]))
            self.c.send_bytes(pickle.dumps(m))

    def close(self):
        try: self.c.close()
        except OSError: pass
        if self.p.poll() is None: self.p.kill()
        self.p.wait(); self.p.stderr.close()


def begin(w, moment, home, live, limit, label=""):
    """put the robot into a start moment; the part is in its hand, it stands at the rack"""
    B.HOME = home; os.makedirs(os.path.join(home, "captures"), exist_ok=True); s = pickle.load(open(moment, "rb")); w.reset(s["seed"], label, publish=False); b = B.Bot(w, label or "J"); mem = B.restore(w, s); w.limit = w.steps + int(limit / B.DT); b._t0 = w.steps * B.DT
    w.live = B.Live("restack", "Set-down practice, " + label, w.m.nq, seed=int(s["seed"])) if live else None
    return b, dict(held=mem["held"], part=s["part"], slot=s["slot"]), s


def verdict(w, s):
    """from the true physics: does the part stand upright in its frame, and has the hand let go of it?"""
    out = dict(right=False, why="", x=None, y=None)
    try: w.run(1.2)
    except RuntimeError as x:
        if w.fell: return dict(out, why="fell")
        w.limit = w.steps + 100; w.run(1.2)
    i = w.pid[N.index(s["part"])]; x, y, z = R.place(s["slot"]); q = w.d.xpos[i]; up = w.d.xmat[i][8]; off = np.hypot(q[0] - x, q[1] + y); root = w.m.body_rootid[w.pel]; me = any((w.m.geom_bodyid[a] == i and w.m.body_rootid[w.m.geom_bodyid[b]] == root) for c in w.d.contact[:w.d.ncon] for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)))
    why = "held" if me and q[2] > z + .02 else "dropped" if q[2] < z - .1 else "tipped" if up < .9 else "leaning" if up < .99 or abs(q[2] - z) > .01 else "off" if off >= .03 else "touching" if me else ""
    return dict(right=why == "", why=why or "right", x=round(1000 * float(q[0] - x)), y=round(1000 * float(q[1] + y)), z=round(1000 * float(q[2] - z)))

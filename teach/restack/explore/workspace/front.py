"""My side of the wall.  My skill runs here.  `bot` only passes senses and moves to my body; there is nothing else to find in here."""
import sys, io, json, pickle, traceback, contextlib, numpy as np
from multiprocessing.connection import Connection
C = Connection(int(sys.argv[1])); sys.path.insert(0, sys.argv[2])


def plain(o): return o.tolist() if hasattr(o, "tolist") else str(o)


class Bot:
    def __init__(self, memory): self.memory = memory; self.shots = {}
    def ask(self, f, *a, **k):
        C.send_bytes(json.dumps(dict(f=f, a=a, k=k), default=plain).encode()); m = pickle.loads(C.recv_bytes())
        if "stop" in m: raise RuntimeError(m["stop"])
        if "err" in m: raise ValueError(m["err"])
        self.shots.update(m["shots"]); return m["r"]
    def __getattr__(self, f):
        if f.startswith("_"): raise AttributeError(f)
        return lambda *a, **k: self.ask(f, *a, **k)
    def note(self, text): print(text); self.ask("note", str(text))
    def bookmark(self, name): pass
    def locate(self, shot, u, v):
        """room position [x, y, z] of what is at pixel column u, row v of a photo; None where the distance is unknown"""
        z, P, R, fl = self.shots[shot["id"] if isinstance(shot, dict) else shot]; u, v = int(round(u)), int(round(v)); s = z[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
        if not np.isfinite(s).any(): return None
        r = np.nanmedian(s); return (P + R @ np.array([(u - 319.5) / fl * r, -(v - 239.5) / fl * r, -r])).tolist()
    def points(self, shot, step=2):
        """all pixels at once: room positions (n, 3), colours 0..1 (n, 3), pixel (u, v) (n, 2).  Much faster than locate in a loop"""
        z, P, R, fl = self.shots[shot["id"]]; v, u = np.mgrid[0:480:step, 0:640:step]; r = z[v, u]; k = np.isfinite(r); u, v, r = u[k], v[k], r[k]; return P + np.stack([(u - 319.5) / fl * r, -(v - 239.5) / fl * r, -r], 1) @ R.T, shot["image"][v, u] / 255., np.stack([u, v], 1)


bot = Bot(pickle.loads(C.recv_bytes())); world = dict(bot=bot, np=np)
while True:
    try: q = pickle.loads(C.recv_bytes())
    except EOFError: break
    t = io.StringIO(); err = ""; world["out"] = None
    with contextlib.redirect_stdout(t):
        try: exec(compile(q["code"], "live", "exec"), world)
        except RuntimeError as x: err = "stopped: %s" % x
        except BaseException: err = traceback.format_exc()[-1500:]
    s = t.getvalue(); C.send_bytes(json.dumps(dict(done=dict(out=str(world["out"])[:600], error=err, text=s if len(s) < 6000 else s[:2500] + "\n ...\n" + s[-3500:]))).encode())

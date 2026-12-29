"""Any simulation can publish its motion for the live viewer: one small append-only file per episode in teach/out/live/.  Never raises, never touches physics or random numbers."""
import os, json, time, struct
DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "live"); N = 0


class Live:
    """row (float32): sim time, held ticks, fell, success, qpos..."""
    def __init__(self, kind, label, nq, **scene):
        global N
        try:
            os.makedirs(DIR, exist_ok=True); N += 1; b = os.path.join(DIR, "%d_%d_%d" % (time.time() * 1000, os.getpid(), N)); self.f = open(b + ".bin", "wb"); tmp = b + ".tmp"
            json.dump(dict(kind=kind, label=label, nq=int(nq), started=time.time(), **scene), open(tmp, "w")); os.replace(tmp, b + ".json")
        except Exception: self.f = None

    def add(self, t, qpos, held=0, fell=False, success=False):
        if self.f is None: return
        try: self.f.write(struct.pack("<4f", t, held, float(fell), float(success)) + qpos.astype("<f4").tobytes()); self.f.flush()
        except Exception: self.f = None

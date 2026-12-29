"""The table-top pick-up with a HIDDEN ball property (weight, slipperiness).  Separate from teach/rax_pick so the ball agent's own test is untouched."""
import os, sys, gc, json, time, tempfile, shutil, subprocess, threading, numpy as np
import mujoco as Wm
import teach.rax_pick.env as E
from teach.rax_pick.tools import Tools, FORMAL, serve
from teach.rax_pick.formal import RUNTIME, WALL
SKILL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skill"); LIVE = E.Live

_init = E.PickEnv._sonic_init
def _one(self): self.ort_threads = 1; _init(self)
E.PickEnv._sonic_init = _one          # many trials side by side: one core each


class MemTools(Tools):
    def set_ball(self, mass=E.BALL_M, mu=1.0):
        m = self.e.m; b = self.e.ball; g = m.geom("ball").id; m.body_inertia[b] *= mass / m.body_mass[b]; m.body_mass[b] = mass; m.geom_priority[g] = 1; m.geom_friction[g, 0] = mu; Wm.mj_setConst(m, Wm.MjData(m))   # refresh contact constants for the new mass; priority: the ball's own friction decides


def episode(seed, out, ball, grip=None, label="", show=False, setup=None, tools=FORMAL):
    """one pick-up by the frozen skill in its own process; returns the judge's record (never given to the skill or to any memory)"""
    gc.disable(); gc.collect()      # old renderers are freed here, on the main thread: collected from the timer's thread, macOS OpenGL deadlocks and the timer never fires
    E.Live = LIVE if show else (lambda *a, **k: None); d = os.path.abspath(out); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); fr = tempfile.mkdtemp(prefix="g1fr_"); T = MemTools(fr); T.set_ball(**ball); T.e.live_label = label
    if setup: setup(T)
    e = T.e; e.blow = 0; act = e._sonic_act
    def count(*a, **k): e.blow += int(sum(w.number for w in e.d.warning[4:7])); [setattr(w, "number", 0) for w in e.d.warning]; return act(*a, **k)   # mujoco silently resets the world after a NaN
    e._sonic_act = count
    T.begin(seed); e = T.e; t0 = time.time()
    if grip: json.dump(grip, open(os.path.join(d, "grip.json"), "w"))
    p = subprocess.Popen([sys.executable, RUNTIME, "formal", SKILL, "controller.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(d, "stderr.txt"), "w"), text=True, cwd=d, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
    k = threading.Timer(WALL, p.kill); k.start(); log = serve(T, p.stdout, p.stdin, tools); rc = p.wait(); k.cancel()
    if e.steps < E.LIMIT_STEPS and not e.fell and not e.success: e._run(np.tile(np.concatenate([e.q_cmd, e.h_cmd]), (min(150, E.LIMIT_STEPS - e.steps), 1)))
    open(os.path.join(d, "print.txt"), "w").write(log); err = open(os.path.join(d, "stderr.txt")).read(); shutil.rmtree(fr, ignore_errors=True)
    return dict(seed=seed, success=bool(e.success), fell=bool(e.fell), sim_s=e.steps / 50, wall=round(time.time() - t0, 1), attempts=log.count("attempt "), regrasps=log.count("regrasp:"), blowups=e.blow, first_try=bool(e.success) and log.count("attempt ") == 1 and "regrasp:" not in log, rc=rc, err=err[-300:])

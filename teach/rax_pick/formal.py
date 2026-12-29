"""Judge: run a frozen controller.py:main(ctx) alone on given layouts.  The controller runs in its own process through RAX's unmodified runtime (api/runtime.py main()),
and reaches the robot only through tool calls over its stdin/stdout.
    PYTHONPATH=. .venv/bin/python -m teach.rax_pick.formal <project dir> --seeds 900000 20 --out DIR [--workers 6] [--video K]"""
import os, sys, gc, json, time, argparse, subprocess, threading, shutil, hashlib, numpy as np
from multiprocessing import Pool
from teach.pm_tracker import ROOT

RUNTIME = os.path.join(ROOT, "third_party", "rax_humanoid", "auto_research_agent", "api", "runtime.py"); WALL = 600


def episode(a):
    gc.disable(); gc.collect()      # old renderers are freed here, on the main thread: collected from the timer's thread, macOS OpenGL deadlocks and the timer never fires
    src, seed, out, video = a; import mujoco
    from teach.rax_pick.tools import Tools, FORMAL, serve
    from teach.rax_pick.env import BALL_R
    d = os.path.join(out, "ep_%d" % seed); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); T = Tools(os.path.join(d, "frames")); T.e.live_label = "%s, layout %d" % (os.path.basename(out), seed); T.begin(seed); e = T.e; t0 = time.time(); w = None; peak = [0.]
    if video:
        w = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x480", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(d, "run.mp4")], stdin=subprocess.PIPE); R = mujoco.Renderer(e.m, 480, 640)
    def hook(env):
        peak[0] = max(peak[0], float(env.d.xpos[env.ball][2] - BALL_R - env.table_h))
        if w and env.steps % 2 == 0: R.update_scene(env.d, "view"); L = R.render().copy(); R.update_scene(env.d, "head"); w.stdin.write(np.hstack([L, R.render()]).tobytes())
    e.hook = hook
    p = subprocess.Popen([sys.executable, RUNTIME, "formal", src, "controller.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(d, "stderr.txt"), "w"), text=True, cwd=d)
    k = threading.Timer(WALL, p.kill); k.start(); log = serve(T, p.stdout, p.stdin, FORMAL); rc = p.wait(); k.cancel()
    try: p.stdin.close()
    except OSError: pass
    if e.steps < 3000 and not e.fell and not e.success: n = min(150, 3000 - e.steps); e._run(np.tile(np.concatenate([e.q_cmd, e.h_cmd]), (n, 1)))   # let a finished hold count: 3 s at the last command
    if w: w.stdin.close(); w.wait()
    open(os.path.join(d, "print.txt"), "w").write(log); err = open(os.path.join(d, "stderr.txt")).read()
    r = dict(seed=seed, success=bool(e.success), fallen=bool(e.fell), exit_code=rc, sim_s=round(e.steps / 50, 1), wall_s=round(time.time() - t0, 1), printed=log[-1500:], error=err[-800:], truth=dict(ball_world=e.ball0.round(3).tolist(), table_h=round(e.table_h, 3), peak_lift_cm=round(100 * peak[0], 1)))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("source"); ap.add_argument("--seeds", type=int, nargs=2); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--video", type=int, default=0); ap.add_argument("--quiet", action="store_true"); a = ap.parse_args()
    out = os.path.abspath(a.out); src = os.path.join(out, "frozen"); shutil.rmtree(src, ignore_errors=True); os.makedirs(out, exist_ok=True); shutil.copytree(os.path.abspath(a.source), src, ignore=shutil.ignore_patterns("__pycache__"))
    J = [(src, a.seeds[0] + i, out, i < a.video) for i in range(a.seeds[1])]; t = time.time()
    if len(J) == 1: R = [episode(J[0])]
    else:
        with Pool(a.workers, maxtasksperchild=1) as p: R = p.map(episode, J, chunksize=1)      # a fresh process per run gives its graphics memory back
    json.dump(R, open(os.path.join(out, "results.json"), "w"), indent=1)
    if not a.quiet:
        for r in R: print(r["seed"], "OK  " if r["success"] else "FAIL", "fell" if r["fallen"] else "", r["truth"], "sim %.0fs wall %.0fs rc %s" % (r["sim_s"], r["wall_s"], r["exit_code"]), r["printed"].strip().splitlines()[-1:] if not r["success"] else "", r["error"][-200:] if r["error"] else "")
        print("SUCCESS %d/%d in %.0f s" % (sum(r["success"] for r in R), len(R), time.time() - t))

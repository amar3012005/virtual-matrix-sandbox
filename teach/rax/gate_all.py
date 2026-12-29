"""Gate every compiled controller: exact state and the sensed InEKF stack (3 sensor seeds).   PYTHONPATH=. .venv/bin/python teach/rax/gate_all.py"""
import os, sys, json, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASKS = ["reach", "bow", "squat", "wave"]


def run(a):
    task, sensed, seed = a
    r = subprocess.run([sys.executable, "-m", "teach.rax.run_controller", task, os.path.join("teach/rax/controllers", task + ".py"), "--sensed", sensed, "--seed", str(seed)],
                       cwd=ROOT, env={**dict(os.environ), "PYTHONPATH": ROOT}, capture_output=True, text=True)
    try: return a, json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: return a, dict(success=False, error=(r.stderr or r.stdout)[-300:])


if __name__ == "__main__":
    jobs = [(t, "oracle", 0) for t in TASKS] + [(t, "inekf", s) for t in TASKS for s in (1, 2, 3)]
    with ThreadPoolExecutor(6) as ex: res = dict(ex.map(run, jobs))
    for t in TASKS:
        o = res[(t, "oracle", 0)]; ie = [res[(t, "inekf", s)] for s in (1, 2, 3)]
        print("%-6s exact: %-5s %s | inekf: %d/3  %s" % (t, o.get("success"), o.get("detail") or o.get("error"), sum(bool(x.get("success")) for x in ie), [x.get("detail") or x.get("error") for x in ie][:1]))

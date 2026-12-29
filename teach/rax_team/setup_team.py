"""Team workspace = the single agent's workspace (same task, rules and skills) with three robots instead of one.
    python -m teach.rax_team.setup_team <workspace> <socket prefix>"""
import os, sys, subprocess
from teach.pm_tracker import ROOT

ws, pre = os.path.abspath(sys.argv[1]), sys.argv[2]
subprocess.run([sys.executable, "-m", "teach.rax_pick.setup_workspace", ws, pre + "1.sock"], cwd=ROOT, check=True)
p = os.path.join(ws, "rob.py"); s = open(p).read(); a = '"%s1.sock"' % pre; assert s.count(a) == 1
open(p, "w").write(s.replace(a, '"%s" + os.environ.get("ROBOT", "1") + ".sock"' % pre))
p = os.path.join(ws, "AGENTS.md"); s = open(p).read()
open(p, "w").write(s + """
## Three robots
- There are three separate robots, each with its own table, layouts and budget: 10 practice episodes and 10 rehearsals each. Pick one with the environment variable ROBOT, for example `ROBOT=2 <python> rob.py g1_observe`. It also applies to `experiments/run_controller.py`.
- One robot serves one caller at a time. Two people must never use the same robot at once.
- Work on experimental versions in your own folder under `experiments/`; `rehearse` accepts any folder holding a `controller.py`. The team's result is `code/pick_ball/`.
""")
print("team workspace ready", ws)

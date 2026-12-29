"""Create the coding agent's workspace the way RAX does: TASK.md, AGENTS.md, skills/ (RAX's own, unmodified), api/runtime.py (RAX's own), memory/, code/.
    python -m teach.rax_pick.setup_workspace <dir> <socket>"""
import os, sys, shutil
from teach.pm_tracker import ROOT

ws, sock = os.path.abspath(sys.argv[1]), sys.argv[2]; RAX = os.path.join(ROOT, "third_party", "rax"); RH = os.path.join(ROOT, "third_party", "rax_humanoid"); PY = os.path.join(ROOT, ".venv", "bin", "python")
for d in ("api", "memory", "code/pick_ball", "experiments", "output"): os.makedirs(os.path.join(ws, d), exist_ok=True)
shutil.copy(os.path.join(RH, "auto_research_agent", "api", "runtime.py"), os.path.join(ws, "api")); open(os.path.join(ws, "api", "__init__.py"), "w").close()
for s in ("manual-robot-control", "autonomous-control", "object-localization", "experience-memory"): shutil.copytree(os.path.join(RAX, "skills", s), os.path.join(ws, "skills", s), dirs_exist_ok=True)
W = lambda n, t: open(os.path.join(ws, n), "w").write(t)
W("rob.py", f'''"""Call one robot tool from the shell:  {PY} rob.py g1_observe      or      {PY} rob.py g1_ik '{{"side": "right", "position": [0.3, -0.2, 0.0]}}'"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RAX_MCP_SOCKET"] = "{sock}"
from api.runtime import Context
if __name__ == "__main__":
    with Context() as ctx: print(ctx.call(sys.argv[1], **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {{}}))["content"][0]["text"])
''')
W("experiments/run_controller.py", '''"""Run code/pick_ball/controller.py on the CURRENT live episode (start one first)."""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R, os.path.join(R, "code", "pick_ball")]
import rob
from api.runtime import Context
from controller import main
with Context() as ctx: print(main(ctx))
''')
W("TASK.md", '''# Task: pick up the ball

A Unitree G1 humanoid with two three-finger Dex3 hands stands in front of a table. One ball lies on the table.
Pick the ball up with either hand and hold it.

**Success:** the bottom of the ball is at least 10 cm above the table top, and the ball touches only the robot's hand, for 2 seconds without a break, while the robot stays standing.
The episode lasts at most 60 s of robot time (3000 control ticks). A fall ends it.

**What changes between layouts:** table height, table distance, ball position (left or right of the robot, nearer or farther) and ball colour. The ball is a rigid ball about the size of a tennis ball.
You are not told where the ball or the table is: find them with the head camera.

**Deliverable:** `code/pick_ball/controller.py` with `main(ctx)`. It is judged alone, unattended, on layouts you have never seen; the score is the share of layouts where it succeeds.
''')
W("AGENTS.md", f'''# How to work here (RAX: explore, compile, evaluate)

1. **Explore by hand.** Start an episode, observe, look at the image, move, check. Solve the task once yourself. See skills/manual-robot-control and skills/object-localization.
2. **Compile.** Turn what worked into `code/pick_ball/controller.py:main(ctx)`: step functions that measure, act and check, with retries. See skills/autonomous-control.
3. **Rehearse.** The `rehearse` tool runs your controller alone on a fresh layout. Fix what fails. Finish when it is reliable or the budget is gone.

## Robot
- You never command motors. You send joint references; a frozen whole-body controller (SONIC) turns them into motor commands and keeps the balance. References are tracked with lag and a steady error, so trust measured joints, not commanded ones.
- Leave the leg joints at their standing values. The robot sways a little; the camera and the pelvis frame move with it.
- **Pelvis frame:** x forward, y left, z up, metres. All positions are in it unless a reply says `level` (same origin, z exactly vertical).
- **Hand centre:** the point between the open fingers and the thumb. `fingers` = direction the open fingers point; `palm` = direction the closing side faces. Hand closure runs from 0 (open) to 1 (fist), anything between is allowed.

## Calling tools
- Shell: `{PY} rob.py <tool> '<json arguments>'` from this directory. `status` lists every tool with its arguments.
- Python: `ctx.call("<tool>", **arguments)` returns `{{"content": [{{"type": "text", "text": "<json>"}}]}}`; a refusal raises RuntimeError. For a live test: `{PY} experiments/run_controller.py`.
- Use `{PY}` for everything (numpy, scipy, opencv, PIL are installed). The robot's state persists between calls.
- In a judged run `start_episode`, `evaluate` and `rehearse` do not exist; the controller gets `ctx` with the episode already started. Use only files inside `code/pick_ball/`.

## Rules
- Use only this directory and the tools. Do not read, search or import anything else in this repository (the simulator source, other controllers, the judge): the controller must work from sensors.
- No constants copied from one layout; perceive them.
- Keep short notes in `memory/NOTES.md`: what you tried, what happened, what you learned.
''')
print("workspace", ws)

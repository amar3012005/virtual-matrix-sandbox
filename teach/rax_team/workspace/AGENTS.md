# How to work here (RAX: explore, compile, evaluate)

1. **Explore by hand.** Start an episode, observe, look at the image, move, check. Solve the task once yourself. See skills/manual-robot-control and skills/object-localization.
2. **Compile.** Turn what worked into `code/pick_ball/controller.py:main(ctx)`: step functions that measure, act and check, with retries. See skills/autonomous-control.
3. **Rehearse.** The `rehearse` tool runs your controller alone on a fresh layout. Fix what fails. Finish when it is reliable or the budget is gone.

## Robot
- You never command motors. You send joint references; a frozen whole-body controller (SONIC) turns them into motor commands and keeps the balance. References are tracked with lag and a steady error, so trust measured joints, not commanded ones.
- Leave the leg joints at their standing values. The robot sways a little; the camera and the pelvis frame move with it.
- **Pelvis frame:** x forward, y left, z up, metres. All positions are in it unless a reply says `level` (same origin, z exactly vertical).
- **Hand centre:** the point between the open fingers and the thumb. `fingers` = direction the open fingers point; `palm` = direction the closing side faces. Hand closure runs from 0 (open) to 1 (fist), anything between is allowed.

## Calling tools
- Shell: `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox/.venv/bin/python rob.py <tool> '<json arguments>'` from this directory. `status` lists every tool with its arguments.
- Python: `ctx.call("<tool>", **arguments)` returns `{"content": [{"type": "text", "text": "<json>"}]}`; a refusal raises RuntimeError. For a live test: `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox/.venv/bin/python experiments/run_controller.py`.
- Use `/Users/amar/Downloads/Heliostics/virtual-matrix-sandbox/.venv/bin/python` for everything (numpy, scipy, opencv, PIL are installed). The robot's state persists between calls.
- In a judged run `start_episode`, `evaluate` and `rehearse` do not exist; the controller gets `ctx` with the episode already started. Use only files inside `code/pick_ball/`.

## Rules
- Use only this directory and the tools. Do not read, search or import anything else in this repository (the simulator source, other controllers, the judge): the controller must work from sensors.
- No constants copied from one layout; perceive them.
- Keep short notes in `memory/NOTES.md`: what you tried, what happened, what you learned.

## Three robots
- There are three separate robots, each with its own table, layouts and budget: 10 practice episodes and 10 rehearsals each. Pick one with the environment variable ROBOT, for example `ROBOT=2 <python> rob.py g1_observe`. It also applies to `experiments/run_controller.py`.
- One robot serves one caller at a time. Two people must never use the same robot at once.
- Work on experimental versions in your own folder under `experiments/`; `rehearse` accepts any folder holding a `controller.py`. The team's result is `code/pick_ball/`.

# RAX-lite: a coding agent inside the G1 sandbox

RAX (Robot Agent eXploration, [arXiv 2610.22496](https://arxiv.org/abs/2610.22496), [github.com/robot-agent-exploration/rax](https://github.com/robot-agent-exploration/rax), Apache-2.0)
puts a general coding agent (Codex, Claude Code) in front of a robot with a **frozen** whole-body controller underneath. The agent explores through tools, keeps notes,
then **compiles what worked into `controller.py:main(ctx)`** that runs without the agent (the paper reports up to 241x faster than the agent itself).
Their humanoid backend is a G1 under frozen GEAR-SONIC. This directory is the same pattern on our MuJoCo sandbox (no Isaac Sim, no GPU).

```
coding agent (Claude Code / Codex)          <- writes code, keeps notes, never touches torques
   | MCP (teach/rax/server.py)  or  python (teach.rax.world.RaxEnv)
   v
semantic frames: 29 joint targets @50 Hz (+ root orientation)
   v
GEAR-SONIC (frozen, general, no training)   <- teach/sonic.py, NVIDIA Open Model License
   v
PD on the G1 in MuJoCo   [optionally behind noisy delayed IMU/encoders + contact-aided InEKF: sensed="inekf"]
```

## Tools (MCP server `g1-sandbox`, or methods on `RaxEnv`)
`list_tasks`, `status`, `reset(sensed)`, `observe` (proprioception only), `step(frames)`, `move_to(q, s)`, `reach(side, xyz, s, use_waist)` (IK in the pelvis frame),
`rehearse(task, controller_path, sensed, seed)` (the gate: runs `main(ctx)` unattended on a fresh robot, hidden task check).

```bash
claude mcp add g1-sandbox -e PYTHONPATH=$PWD -- $PWD/.venv/bin/python -m teach.rax.server     # from virtual-matrix-sandbox/
PYTHONPATH=. .venv/bin/python teach/rax/gate_all.py                                             # gate every compiled controller
```

## The loop the agent follows
1. `list_tasks` -> read the task. 2. **Explore** by hand: `observe`, `step`, `reach`; try poses, read `fell / max_tilt / mean_joint_err`. Write what you learn down (what works, limits, offsets).
3. **Compile**: write `controllers/<task>.py` with `main(ctx)` made of small steps that check what they observe (measure-and-correct, e.g. re-aim by the wrist residual).
4. **Rehearse** with `sensed="oracle"` then `"inekf"` over several seeds. Only a gate pass counts. Never read `tasks.py` checks to fit them.

Compiled so far (found by exploration, all gated): `controllers/{reach,bow,squat,wave}.py`.

## What is different from RAX
- Perception is proprioceptive (joints, pelvis attitude, wrist FK); no camera, no objects yet (objects + a camera render are the next step).
- Tasks here are whole-body skills; the video pipeline (`teach/video_to_motion.py`) supplies reference motion that the same SONIC executes.
- Their evaluation uses held-out layouts of manipulation tasks in Isaac Sim; ours uses sensor-noise seeds and pushes.

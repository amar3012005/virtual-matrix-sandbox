"""MCP server: the RAX-lite tool surface for a coding agent (Claude Code, Codex, ...).  stdio transport.
    claude mcp add g1-sandbox -- /abs/path/.venv/bin/python -m teach.rax.server        (run from virtual-matrix-sandbox/ with PYTHONPATH=.)
The agent explores with these tools, writes notes/skills, compiles code/controller.py:main(ctx) and gates it with `rehearse`."""
import os, sys, json, subprocess
import numpy as np
from mcp.server.mcpserver import MCPServer
from teach.rax.world import RaxEnv, JOINTS
from teach.rax.tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
mcp = MCPServer("g1-sandbox"); STATE = {"e": None, "sensed": "oracle"}


def env():
    if STATE["e"] is None: STATE["e"] = RaxEnv(STATE["sensed"])
    return STATE["e"]


@mcp.tool()
def list_tasks() -> dict:
    """Tasks the sandbox can grade, with their text.  Success is checked by a hidden rule only at `rehearse`."""
    return {k: v["text"] for k, v in TASKS.items()}


@mcp.tool()
def status() -> dict:
    """Joint names (hardware order, 29), the standing default pose, sensing mode, sim time."""
    from teach.pm_tracker import DEFAULT
    return dict(joints=JOINTS, default_pose=[round(float(x), 3) for x in DEFAULT], sensed=STATE["sensed"], sim_time_s=round(env().t, 2), fell=env().fell)


@mcp.tool()
def reset(sensed: str = "oracle") -> dict:
    """Fresh standing robot. sensed='oracle' (exact state) | 'est' | 'inekf' (noisy delayed IMU/encoders through the state estimator, like a real G1)."""
    STATE["sensed"] = sensed; STATE["e"] = RaxEnv(sensed); return STATE["e"].observe()


@mcp.tool()
def observe() -> dict:
    """Proprioception: joints, tilt, pelvis height, both wrists in the pelvis frame.  No world ground truth."""
    return env().observe()


@mcp.tool()
def step(frames: list[list[float]]) -> dict:
    """Run 1..100 frames at 50 Hz. Each frame = 29 joint targets (rad, hardware order).  The frozen SONIC controller balances and tracks them.  Returns tracking error, max tilt, fell."""
    return env().step(np.array(frames)[:100])


@mcp.tool()
def move_to(joints: list[float], seconds: float = 1.0) -> dict:
    """Smooth move (min-jerk) from the last command to a 29-joint target."""
    return env().move_to(np.array(joints), seconds)


@mcp.tool()
def reach(side: str, xyz: list[float], seconds: float = 1.5, use_waist: bool = False) -> dict:
    """IK + move so the wrist reaches xyz in the pelvis frame (x forward, y left, z up). Returns feedback and the IK residual in metres."""
    return env().reach(side, xyz, seconds, use_waist)


@mcp.tool()
def rehearse(task: str, controller_path: str, sensed: str = "oracle", seed: int = 0) -> dict:
    """Gate: run controller_path (main(ctx)) unattended on a fresh robot and grade it with the task's hidden check. Use after writing code/controller.py."""
    r = subprocess.run([sys.executable, "-m", "teach.rax.run_controller", task, controller_path, "--sensed", sensed, "--seed", str(seed)], cwd=ROOT,
                       env={**dict(os.environ), "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=900)
    try: return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: return dict(success=False, error=(r.stderr or r.stdout)[-600:])


if __name__ == "__main__":
    mcp.run()

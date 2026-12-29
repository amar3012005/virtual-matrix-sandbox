"""reach with measure-and-correct: the arm's PD sags under gravity, so aim, measure the wrist from proprioception, and re-aim by the residual (visual-servo style, no ground truth)."""
import numpy as np
from teach.pm_tracker import DEFAULT

TARGET = np.array([0.30, -0.20, 0.05])


def main(ctx):
    ctx.step(np.tile(DEFAULT, (25, 1)))
    aim = TARGET.copy()
    for _ in range(4):
        ctx.reach("right", aim, 1.5 if _ == 0 else 0.8, use_waist=True)   # found by exploring: arm-only IK leaves 1.4 cm residual at this edge of reach, waist assist 1 mm
        ctx.step(np.tile(ctx.q_cmd, (25, 1)))                       # let the PD settle before measuring
        got = np.array(ctx.observe()["right_wrist_in_pelvis"]); err = TARGET - got
        if np.linalg.norm(err) < 0.015: break
        aim = aim + err
    ctx.step(np.tile(ctx.q_cmd, (75, 1)))                           # hold >= 1 s
    ctx.move_to(DEFAULT, 2.0); ctx.step(np.tile(DEFAULT, (75, 1)))

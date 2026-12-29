"""wave: raise the right wrist above shoulder height and sweep it sideways four times."""
import numpy as np
from teach.pm_tracker import DEFAULT


def main(ctx):
    ctx.step(np.tile(DEFAULT, (25, 1)))
    ctx.reach("right", [0.12, -0.22, 0.32], 1.5)
    for y in (-0.40, -0.22, -0.40, -0.22, -0.40):
        ctx.reach("right", [0.12, y, 0.32], 0.6)
    ctx.move_to(DEFAULT, 2.0); ctx.step(np.tile(DEFAULT, (50, 1)))

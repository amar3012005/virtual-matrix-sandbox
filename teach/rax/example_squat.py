"""An example compiled controller (the kind of program the agent writes after exploring): squat and stand."""
import numpy as np
from teach.pm_tracker import DEFAULT


def main(ctx):
    ctx.step(np.tile(DEFAULT, (25, 1)))
    low = DEFAULT.copy(); low[[0, 6]] = -0.9; low[[3, 9]] = 1.5; low[[4, 10]] = -0.6; low[14] = 0.25
    ctx.move_to(low, 1.5); ctx.step(np.tile(low, (75, 1)))
    ctx.move_to(DEFAULT, 1.5); ctx.step(np.tile(DEFAULT, (50, 1)))

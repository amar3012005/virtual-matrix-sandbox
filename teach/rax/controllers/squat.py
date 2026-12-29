"""compiled from exploration: knee 2.2 / hip -1.3 / ankle -0.9 / waist pitch 0.4 -> pelvis 0.54 m, stable (SONIC compensates the rest)."""
import numpy as np
from teach.pm_tracker import DEFAULT


def main(ctx):
    ctx.step(np.tile(DEFAULT, (25, 1)))
    low = DEFAULT.copy(); low[[0, 6]] = -1.3; low[[3, 9]] = 2.2; low[[4, 10]] = -0.9; low[14] = 0.4
    ctx.move_to(low, 2.0); ctx.step(np.tile(low, (100, 1)))
    ctx.move_to(DEFAULT, 2.0); ctx.step(np.tile(DEFAULT, (75, 1)))

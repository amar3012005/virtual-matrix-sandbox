"""bow: waist pitch to 0.5 rad with a little hip pitch counter-lean, hold, return."""
import numpy as np
from teach.pm_tracker import DEFAULT


def main(ctx):
    ctx.step(np.tile(DEFAULT, (25, 1)))
    b = DEFAULT.copy(); b[14] = 0.5; b[[0, 6]] += 0.15
    ctx.move_to(b, 2.0); ctx.step(np.tile(b, (50, 1)))
    ctx.move_to(DEFAULT, 2.0); ctx.step(np.tile(DEFAULT, (75, 1)))

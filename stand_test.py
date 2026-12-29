import sys, numpy as np
from g1_defense import G1
for stiff in (1, 3):
    g = G1(name="g1_stand")
    if stiff > 1: g.stiffen(stiff)
    out = []; fell = None
    for i in range(int(30 / 0.002)):
        g.step()
        if i % 500 == 0: out.append((round(g.d.time, 1), round(g.tilt_deg(), 1), round(float(g.d.xpos[g.pelvis][0]), 3), round(float(g.d.xpos[g.pelvis][2]), 3)))
        if fell is None and (g.tilt_deg() > 35 or g.d.xpos[g.pelvis][2] < 0.45): fell = round(g.d.time, 2)
    print("stiff x%d fell_at=%s" % (stiff, fell)); print(out[::4])

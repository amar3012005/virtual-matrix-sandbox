import numpy as np
from g1_policy_body import PolicyG1
g = PolicyG1()
print("pelvis z0 %.3f" % g.d.xpos[g.pelvis][2])
for cmd in ([0, 0, 0], [0.4, 0, 0]):
    g.reset(); g.pol.cmd[:] = cmd; fell = None; tmax = 0; x0 = g.d.qpos[0]
    for i in range(int(15 / 0.002 / 10)):
        g.step_policy(10); tmax = max(tmax, g.tilt_deg())
        if fell is None and (g.tilt_deg() > 35 or g.d.xpos[g.pelvis][2] < 0.45): fell = round(g.d.time, 2); break
    print("29-dof body, arms held, cmd", cmd, "fell_at", fell, "max tilt %.1f" % tmax, "progress %.2f m" % (g.d.qpos[0] - x0), "end z %.2f" % g.d.xpos[g.pelvis][2])

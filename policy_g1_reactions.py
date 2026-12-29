"""Policy-balanced G1: repeated two-arm blocks, and step-back responses, for falls and tilt."""
import numpy as np
from g1_policy_body import PolicyG1
from g1_defense import minjerk
g = PolicyG1("g1_policy_react"); guard = g.guard_targets(); home = g.q_home.copy()
def run(label, fn, T):
    g.reset(); tmax = 0; fell = None; x0 = g.d.qpos[0]
    for i in range(int(T / 0.02)):
        t = g.d.time; fn(t); g.step_policy(10); tmax = max(tmax, g.tilt_deg())
        if g.tilt_deg() > 35 or g.d.xpos[g.pelvis][2] < 0.45: fell = round(g.d.time, 2); break
    print("%-34s fell_at=%s max_tilt=%.1f deg  x-shift=%.2f m" % (label, fell, tmax, g.d.qpos[0] - x0))
def blocks(t):  # 8 block cycles: 0.15 s up, hold 0.6, 0.45 s down
    ph = t % 2.0; a = ph < 0.15 and minjerk(ph, 0.15) or (ph < 0.75 and 1.0 or (ph < 1.2 and 1 - minjerk(ph - 0.75, 0.45) or 0.0))
    c = home + (guard - home) * a
    g.d.ctrl[g.arm_act["left"]] = c[g.arm_act["left"]]; g.d.ctrl[g.arm_act["right"]] = c[g.arm_act["right"]]
run("8x fast two-arm block", blocks, 16)
def stepback(t):
    g.pol.cmd[:] = [-0.3, 0, 0] if 1.0 <= (t % 6) < 2.0 else [0, 0, 0]
run("step back 1 s x3 (cmd -0.3)", stepback, 18)
def both(t):
    blocks(t); g.pol.cmd[:] = [-0.3, 0, 0] if 3.0 <= (t % 8) < 4.0 else [0, 0, 0]
run("blocks while stepping back", both, 24)

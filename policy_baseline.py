"""Baseline: run Unitree's own legs-only model with their policy exactly as their script does, headless. Does it stand / walk?"""
import sys, numpy as np, mujoco
from unitree_policy import *
xml = os.path.join(ROOT, "resources", "robots", "g1_description", "scene.xml")
m = mujoco.MjModel.from_xml_path(xml); m.opt.timestep = 0.002
for cmd in ([0, 0, 0], [0.5, 0, 0]):
    d = mujoco.MjData(m); pol = LegPolicy(); pol.cmd[:] = cmd
    x0 = d.qpos[0]; fell = None; zs = []
    for i in range(int(20 / 0.002)):
        tau = (pol.target - d.qpos[7:]) * KP + (0 - d.qvel[6:]) * KD
        d.ctrl[:] = tau; mujoco.mj_step(m, d)
        if (i + 1) % DECIM == 0:
            pol.update(d.qpos[7:].astype(np.float32), d.qvel[6:].astype(np.float32), d.qpos[3:7], d.qvel[3:6].astype(np.float32), (i + 1) * 0.002)
        if fell is None and d.qpos[2] < 0.5: fell = round(d.time, 2)
        if i % 500 == 0: zs.append(round(float(d.qpos[2]), 2))
    print("cmd", cmd, "-> fell_at", fell, "forward progress %.2f m" % (d.qpos[0] - x0), "pelvis z", zs[::8])

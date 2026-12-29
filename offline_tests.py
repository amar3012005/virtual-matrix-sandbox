"""Offline checks with synthetic keypoints (no camera): detector intents + G1 physics responses."""
import json, numpy as np, mujoco
from perception import IntentDetector, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, NOSE
from g1_defense import G1, minjerk

def pose(wr_r, el_r, sw=0.2, wr_l=None, scale=1.0):
    kp = np.zeros((33, 4)); kp[:, 3] = 0.99
    cx, cy = 0.5, 0.45
    kp[NOSE, :3] = [cx, cy - 0.15 * scale, 0]
    kp[L_SH, :3] = [cx + sw / 2 * scale, cy, 0]; kp[R_SH, :3] = [cx - sw / 2 * scale, cy, 0]
    kp[R_EL, :3] = el_r; kp[R_WR, :3] = wr_r
    kp[L_EL, :3] = [cx + sw * scale, cy + 0.2, 0]; kp[L_WR, :3] = wr_l if wr_l is not None else [cx + sw * scale, cy + 0.4, 0]
    return kp

def run(seq, fps=30):
    det = IntentDetector(); out = []
    for i, kp in enumerate(seq):
        intent, info = det.update(i / fps, kp); out.append((i, intent))
    return [o for o in out if o[1] not in ("IDLE",)]

# punch toward camera: the wrist moves out along -z (nearer) and away from the shoulder; elbow opens
punch = []
for i in range(40):
    s = 0.0 if i < 15 else min((i - 15) / 6, 1.0)  # 6 frames = 200 ms extension
    wr = [0.42 - 0.02 * s, 0.50 - 0.05 * s, -0.45 * s]; el = [0.40, 0.58 - 0.08 * s, -0.12 * s]
    punch.append(pose(wr, el))
print("punch ->", run(punch))
rest = [pose([0.42, 0.62, 0], [0.40, 0.60, 0]) for _ in range(60)]
print("rest  ->", run(rest))
wave = []
for i in range(60):
    x = 0.36 + 0.07 * np.sin(2 * np.pi * 2.5 * i / 30)
    wave.append(pose([x, 0.25, 0], [0.40, 0.38, 0]))
print("wave  ->", run(wave)[:3])
appr = [pose([0.42, 0.62, 0], [0.40, 0.60, 0], scale=1.0 + 0.05 * max(0, i - 10)) for i in range(40)]
print("approach ->", run(appr)[:3])

# G1 physics: every response, free base, gravity on; must not fall
g = G1(pinned=False, name="g1_offline")
gp = json.load(open("guard_pose.json")); guard = g.guard_targets(); home = g.q_home.copy()
wave_t = home.copy(); wave_t[g.arm_act["right"]] = gp["wave_right"]
res = {}
for name, tgt in (("guard", guard), ("wave_pose", wave_t)):
    g.reset(); prev = home.copy(); tilt = 0; sc = 0
    for _ in range(int(2.0 / g.m.opt.timestep)):
        k = minjerk(g.d.time - 0.3, 0.15) if g.d.time > 0.3 else 0
        g.d.ctrl[:] = prev + (tgt - prev) * k
        if name == "wave_pose" and g.d.time > 0.5:
            g.d.ctrl[g.arm_act["right"][2]] += 0.35 * np.sin(2 * np.pi * 2.2 * (g.d.time - 0.5))
        g.step(); tilt = max(tilt, g.tilt_deg()); sc += g.arm_self_contact() > 0
    res[name] = {"max_tilt_deg": round(tilt, 2), "fell": bool(g.tilt_deg() > 30 or g.d.xpos[g.pelvis][2] < 0.4), "self_contact_steps": int(sc), "end_pelvis_z": round(float(g.d.xpos[g.pelvis][2]), 3)}
print(json.dumps(res, indent=1))

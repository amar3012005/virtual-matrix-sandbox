"""Offline: drive the G1 with the synthetic skeleton through MirrorIK under full physics; report accuracy, falls, self-contacts."""
import numpy as np, mujoco
from g1_defense import G1, MirrorIK
from live import fake_kpw, to_robot_vec
g = G1(name="g1_mirror_test"); ik = MirrorIK(g); home = g.q_home.copy()
LM = {"right": (12, 14, 16), "left": (11, 13, 15)}
plen = {"right": 0.55, "left": 0.55}
errs, tilt, selfc, fell = [], 0.0, 0, False
T = 12.0
for i in range(int(T / 0.002)):
    if i % 17 == 0:  # ~30 Hz perception
        k = fake_kpw(g.d.time)
        for side, (s_, e_, w_) in LM.items():
            el = to_robot_vec(k[e_, :3] - k[s_, :3]); wr = to_robot_vec(k[w_, :3] - k[s_, :3])
            L = np.linalg.norm(k[e_, :3] - k[s_, :3]) + np.linalg.norm(k[w_, :3] - k[e_, :3])
            q = ik.solve(side, el, wr, L)
            g.d.ctrl[g.arm_act[side]] = q
            if i % 170 == 0:
                S = ik.side[side]; sc = ik.arm_len[side] / L
                tgt = g.d.xpos[S["sh"]] + sc * wr + 0.06 * np.array([0, 1.0 if side == 'left' else -1.0, 0])
                errs.append((g.d.time, side, np.linalg.norm(g.d.xpos[S["wr"]] - tgt)))
    g.step(); tilt = max(tilt, g.tilt_deg()); selfc += g.arm_self_contact() > 0
    fell |= g.tilt_deg() > 35 or g.d.xpos[g.pelvis][2] < 0.45
E=np.array([e[2] for e in errs]); errs_=errs; errs=E
for ph,(a,b) in {"rest":(0,3),"wave":(3,6.5),"jab":(7,9.5)}.items():
    sel=[e[2] for e in errs_ if a<=e[0]%12<b and e[1]=="right"]
    print(" right arm",ph,"median err %.3f m (n=%d)"%(np.median(sel),len(sel)) if sel else "")
print("wrist tracking error m: median %.3f p90 %.3f max %.3f | max tilt %.1f deg | fell %s | self-contact steps %d" % (
    np.median(errs), np.percentile(errs, 90), max(errs), tilt, fell, selfc))

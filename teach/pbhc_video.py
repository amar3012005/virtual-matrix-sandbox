"""Side-by-side video: PBHC reference motion | general ProtoMotions tracker | KungfuBot's own policy, same motion, same camera.
Run: .venv/bin/python -m teach.pbhc_video [Horse-stance_punch horse_stance_punch]"""
import os, sys
import numpy as np, mujoco, cv2
from teach import pm_tracker as PM, pbhc_policy as PP
from teach.pbhc_test import load_motion as load_ref
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__)); W, H = 480, 540


class Cam:
    def __init__(self, m):
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H; self.r = mujoco.Renderer(m, H, W); self.c = mujoco.MjvCamera(); self.c.azimuth = 150; self.c.elevation = -10; self.c.distance = 2.6
    def shot(self, d, label):
        self.c.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]; self.r.update_scene(d, camera=self.c); im = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(im, (0, 0), (W, 34), (30, 30, 30), -1); cv2.putText(im, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); return im


def main(motion, policy):
    out = os.path.join(HERE, "out", f"pbhc_{motion}.mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    # 1) KungfuBot policy frames
    kb = []; cam_kb = {}
    def hook(k, m, d):
        if "c" not in cam_kb: cam_kb["c"] = Cam(m)
        if k % 2 == 0: kb.append(cam_kb["c"].shot(d, "KungfuBot policy (per-motion)"))
    res = PP.main(["--motion", motion, "--policy", policy], hook=hook)
    # 2) general tracker frames (+ reference playback)
    t = PM.PMTracker(); d29, rt, q = load_ref(motion); yaw0 = q[0].as_euler("zyx")[0]; q = R.from_euler("z", -yaw0) * q
    lead, tail, blend = 100, 50, 50
    ref = np.concatenate([np.tile(PM.DEFAULT, (lead, 1)), d29, np.tile(d29[-1], (tail, 1))])
    for i in range(blend): a = (i + 1) / blend; a = a * a * (3 - 2 * a); ref[lead + i] = (1 - a) * PM.DEFAULT + a * d29[i]
    qs = np.concatenate([np.tile(q[0].as_quat(), (lead, 1)), q.as_quat(), np.tile(q[-1].as_quat(), (tail, 1))])[:, [3, 0, 1, 2]]
    gen = []; cam_g = Cam(t.m); refim = []; dr = mujoco.MjData(t.m)
    def hook2(k, tt, m, d):
        if k % 2 == 0:
            gen.append(cam_g.shot(d, "general tracker (ProtoMotions)"))
            dr.qpos[:] = 0; dr.qpos[3:7] = qs[k]; dr.qpos[7:] = ref[k]; mujoco.mj_kinematics(m, dr)
            low = min(dr.geom_xpos[g, 2] for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] > 0); dr.qpos[2] = -low + 0.01; mujoco.mj_forward(m, dr)
            refim.append(cam_g.shot(dr, "reference motion (kinematic)"))
    r = t.run(ref, hook=hook2, root_quat_wxyz=qs)
    # align: general run has lead frames of standing; the policy run starts at motion start. Drop the general run's lead+blend, use the motion part only.
    s0 = (lead + blend) // 2; gen = gen[s0:]; refim = refim[s0:]; n = min(len(gen), len(kb), len(refim))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (3 * W, H))
    for i in range(n): vw.write(np.hstack([refim[i], gen[i], kb[i]]))
    vw.release(); print("wrote", out, n, "frames; general fell:", r["fell"], "policy fell:", res["fell"]); return out


if __name__ == "__main__": main(*(sys.argv[1:3] or ["Horse-stance_punch", "horse_stance_punch"]))

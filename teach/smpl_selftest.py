"""Convention check for the SMPL path with NO video noise: take SONIC's own dance reference, turn its G1 forward kinematics into a MediaPipe-style skeleton, run
adapter -> SONIC smpl mode, and compare executed G1 bone directions with the source's.  Small error = the 24-joint / root-orientation conventions are right.
    PYTHONPATH=. .venv/bin/python teach/smpl_selftest.py"""
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teach.sonic import Sonic, load_example
from teach.smpl_adapter import smpl_sequence
from teach.sonic_smpl_bench import g1_dirs, score, human_dirs


def fake_kpw(m, qseq):
    d = mujoco.MjData(m); B = lambda n: m.body(n).id; out = []
    for q in qseq:
        d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = q; mujoco.mj_kinematics(m, d)
        pel = d.xpos[B("pelvis")]; R = d.xmat[B("pelvis")].reshape(3, 3)
        P = lambda n: d.xpos[B(n)]; to = lambda v: np.array([v[1], -v[2], -v[0]])      # (fwd,left,up) -> MediaPipe (x right-of-image = person's left, y down, z away)
        loc = lambda v: to(R.T @ (v - pel)); K = np.zeros((33, 4)); K[:, 3] = 1
        sh = (P("left_shoulder_pitch_link") + P("right_shoulder_pitch_link")) / 2; up_t = R @ np.array([0, 0, 0.30])
        K[11, :3], K[12, :3] = loc(P("left_shoulder_pitch_link")), loc(P("right_shoulder_pitch_link")); K[13, :3], K[14, :3] = loc(P("left_elbow_link")), loc(P("right_elbow_link"))
        K[15, :3], K[16, :3] = loc(P("left_wrist_yaw_link")), loc(P("right_wrist_yaw_link")); K[23, :3], K[24, :3] = loc(P("left_hip_pitch_link")), loc(P("right_hip_pitch_link"))
        K[25, :3], K[26, :3] = loc(P("left_knee_link")), loc(P("right_knee_link")); K[27, :3], K[28, :3] = loc(P("left_ankle_roll_link")), loc(P("right_ankle_roll_link"))
        K[31, :3] = loc(P("left_ankle_roll_link") + R @ np.array([0.12, 0, -0.02])); K[32, :3] = loc(P("right_ankle_roll_link") + R @ np.array([0.12, 0, -0.02]))
        K[7, :3] = loc(sh + up_t + R @ np.array([0, 0.05, 0])); K[8, :3] = loc(sh + up_t - R @ np.array([0, 0.05, 0])); K[0, :3] = loc(sh + up_t + R @ np.array([0.06, 0, 0]))
        out.append(K)
    return out


if __name__ == "__main__":
    jp, jv, bq = load_example(); t = Sonic(); kp = fake_kpw(t.m, jp); fps = 50.0
    local, quat, tt = smpl_sequence(kp, fps, smooth_s=0.0)
    D = []; r = t.run_smpl(local, quat, hook=lambda k, tt_, m, d: D.append(g1_dirs(m, d)))
    tv = [(k - r["lead"]) / 50.0 for k in range(len(D))]
    print("SMPL path on a noise-free skeleton from G1 FK of SONIC's dance: fell=%s" % r["fell"], "bone-direction error vs source (deg):", score(D, tv, kp, fps, 0.0, tmin=0.5))

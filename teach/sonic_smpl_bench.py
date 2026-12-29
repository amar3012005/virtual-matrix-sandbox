"""SMPL path vs retarget path, both executed by the same frozen GEAR-SONIC, scored on the same human skeleton.
    PYTHONPATH=. .venv/bin/python teach/sonic_smpl_bench.py            -> teach/out/sonic_smpl_bench.log/.pkl

For each clip: (1) our front end (imitate.extract_pose + lift_depth, MediaPipe) -> human skeleton;
  A. SMPL path: skeleton -> 24 SMPL joints (smpl_adapter) -> SONIC smpl encoder, NO retargeting;
  B. retarget path: the existing 29-DoF reference (teach/out/dumps/*.npy, from the retarget pipeline) -> SONIC g1 encoder.
Metric (scale-free, view-free): angle between the executed G1 bone direction and the human bone direction, both expressed in a gravity-aligned heading frame built the same way
from each skeleton's shoulder line (arms: upper arm / forearm; legs: thigh / shank).  Best of lag 0/100/200/300 ms (the controller follows a few frames behind), t >= 1.5 s.
"""
import os, sys, time, pickle
import numpy as np, mujoco
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from teach.pm_tracker import DT
from teach.sonic import Sonic
from teach.smpl_adapter import smpl_sequence, subject_frame, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN

V = lambda *p: os.path.join(ROOT, "videos", *p)
CLIPS = {"heian_godan": V("internet", "heian_godan.ogv"), "karate_hean_shodan": V("internet", "karate_hean_shodan.webm"), "walk_side_5632039": V("internet", "walk_side_5632039.mp4"),
         "yt_cfYTnmJTx2Y": V("youtube", "cfYTnmJTx2Y.mp4"), "yt_pDTvqS2GMVo": V("youtube", "pDTvqS2GMVo.mp4"), "yt_AOC_wlHjWcM": V("youtube", "AOC_wlHjWcM.mp4"), "yt_UOF1G6eNx5w": V("youtube", "UOF1G6eNx5w.mp4")}
BONES_H = {"arm_up": [(LSH, LEL), (RSH, REL)], "arm_fore": [(LEL, LWR), (REL, RWR)], "leg_up": [(LHIP, LKN), (RHIP, RKN)], "leg_low": [(LKN, LAN), (RKN, RAN)]}
G1 = {"arm_up": [("left_shoulder_pitch_link", "left_elbow_link"), ("right_shoulder_pitch_link", "right_elbow_link")],
      "arm_fore": [("left_elbow_link", "left_wrist_roll_link"), ("right_elbow_link", "right_wrist_roll_link")],
      "leg_up": [("left_hip_pitch_link", "left_knee_link"), ("right_hip_pitch_link", "right_knee_link")], "leg_low": [("left_knee_link", "left_ankle_roll_link"), ("right_knee_link", "right_ankle_roll_link")]}


def hframe_from(left_vec):
    l = left_vec.copy(); l[2] = 0; l /= np.linalg.norm(l) + 1e-9; up = np.array([0, 0, 1.0]); return np.stack([np.cross(l, up), l, up], 1)   # world z-up: (fwd, left, up)


def g1_dirs(m, d):
    ids = {n: m.body(n).id for ps in G1.values() for p in ps for n in p}
    H = hframe_from(d.xpos[ids["left_shoulder_pitch_link"]] - d.xpos[ids["right_shoulder_pitch_link"]]); out = {}
    for k, ps in G1.items():
        out[k] = np.stack([(lambda v: v / (np.linalg.norm(v) + 1e-9))(H.T @ (d.xpos[ids[b]] - d.xpos[ids[a]])) for a, b in ps])
    return out


def human_dirs(P):
    B = subject_frame(P, "shoulders"); out = {}      # MediaPipe -> (fwd, left, up): same construction as the G1 frame (horizontal shoulder line, gravity up)
    for k, ps in BONES_H.items():
        out[k] = np.stack([(lambda v: v / (np.linalg.norm(v) + 1e-9))(B.T @ (P[b, :3] - P[a, :3])) for a, b in ps])
    return out


def g1_dirs_t(m, d):
    """arm bone directions in the G1 TORSO frame (what the arm joints control; independent of waist lean/twist)."""
    R = d.xmat[m.body("torso_link").id].reshape(3, 3); out = {}
    for k in ("arm_up", "arm_fore"):
        out[k] = np.stack([(lambda v: v / (np.linalg.norm(v) + 1e-9))(R.T @ (d.xpos[m.body(b).id] - d.xpos[m.body(a).id])) for a, b in G1[k]])
    return out


def human_dirs_t(P):
    from teach.arm_dirs import human_trunk_frame
    B = human_trunk_frame(np.asarray(P)); out = {}
    for k in ("arm_up", "arm_fore"):
        out[k] = np.stack([(lambda v: v / (np.linalg.norm(v) + 1e-9))(B.T @ (P[b, :3] - P[a, :3])) for a, b in BONES_H[k]])
    return out


def score(exec_dirs, t_exec, kp_h, fps, t0, lags=(0, 0.1, 0.2, 0.3), tmin=1.5, human_fn=None, keys=None):
    """exec_dirs: list (per sim step) of dict; t_exec: video time of each step; kp_h: list of human skeleton frames (or None)."""
    hf = human_fn or human_dirs; H = [hf(np.asarray(p)) if p is not None else None for p in kp_h]; res = {}
    for k in (keys or BONES_H):
        vals = []
        for lag in lags:
            es = []
            for e, t in zip(exec_dirs, t_exec):
                if t < tmin: continue
                i = int(round((t - lag) * fps))
                if 0 <= i < len(H) and H[i] is not None: es.append(np.degrees(np.arccos(np.clip((e[k] * H[i][k]).sum(1), -1, 1))))
            if es: vals.append(float(np.mean(es)))
        res[k] = round(min(vals), 1) if vals else None
    return res


def job(name):
    t0 = time.time(); from teach import imitate as I
    P = I.extract_pose(CLIPS[name], 15.0, None, model=os.path.join(ROOT, "models", "pose_landmarker_heavy.task")); P = I.lift_depth(P)
    kp = [None if k is None else np.asarray(k) for k in P["kpw"]]; fps = P["fps"]; det = float(np.mean([k is not None for k in kp]))
    out = dict(name=name, detected=round(det, 2), dur=round(len(kp) / fps, 1))
    local, quat, tt = smpl_sequence(kp, fps)
    # A. SMPL path
    tr = Sonic(); m = tr.m; D = []
    first = next(i for i, k in enumerate(kp) if k is not None) / fps
    hook = lambda k, t, m_, d: D.append(g1_dirs(m_, d))
    rA = tr.run_smpl(local, quat, hook=hook); tvid = [(k - rA["lead"]) / 50.0 + first for k in range(len(D))]
    out["smpl_fell"] = rA["fell"]; out["smpl_err"] = score(D, tvid, kp, fps, first)
    # B. retarget path through the same SONIC (g1 encoder)
    dump = np.load(os.path.join(ROOT, "teach", "out", "dumps", name + ".npy"))[:int(20 / DT)]
    tr2 = Sonic(); m2 = tr2.m; D2 = []
    rB = tr2.run(dump, hook=lambda k, t, m_, d: D2.append(g1_dirs(m_, d))); tvid2 = [(k - 75) / 50.0 for k in range(len(D2))]
    out["ret_fell"] = rB["fell"]; out["ret_err"] = score(D2, tvid2, kp, fps, 0.0)
    out["wall"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    t0 = time.time(); res = Pool(4).map(job, list(CLIPS), chunksize=1); fmt = lambda e: " ".join("%s %5s" % (k, e[k]) for k in ("arm_up", "arm_fore", "leg_up", "leg_low"))
    lines = ["bone-direction error vs human (deg, lower is better); fell = time or None", "%-20s %-9s %-8s %s" % ("clip", "detected", "path", "arm_up arm_fore leg_up leg_low")]
    for r in res:
        lines.append("%-20s %-9s %-8s fell=%-5s %s" % (r["name"][:20], r["detected"], "SMPL", r["smpl_fell"], fmt(r["smpl_err"])))
        lines.append("%-20s %-9s %-8s fell=%-5s %s" % ("", "", "retarget", r["ret_fell"], fmt(r["ret_err"])))
    for k in ("arm_up", "arm_fore", "leg_up", "leg_low"):
        a = [r["smpl_err"][k] for r in res if r["smpl_err"][k] is not None]; b = [r["ret_err"][k] for r in res if r["ret_err"][k] is not None]
        lines.append("mean %-9s SMPL %.1f | retarget %.1f" % (k, np.mean(a), np.mean(b)))
    txt = "\n".join(lines) + "\n%.0f s" % (time.time() - t0); print(txt)
    open(os.path.join(ROOT, "teach", "out", "sonic_smpl_bench.log"), "w").write(txt); pickle.dump(res, open(os.path.join(ROOT, "teach", "out", "sonic_smpl_bench.pkl"), "wb"))

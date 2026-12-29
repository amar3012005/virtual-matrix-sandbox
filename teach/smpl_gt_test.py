"""Ground-truth test of the SMPL path on REAL human mocap (Xsens boxing BVH -> teach/data/motion_boxing.npz, MediaPipe-layout skeleton, human proportions).
Truth = the clean mocap skeleton.  Input variants: clean / video-like noise (xy sigma, depth sigma), with and without skeleton canonicalization.
    PYTHONPATH=. .venv/bin/python teach/smpl_gt_test.py"""
import sys, numpy as np
from multiprocessing import Pool
from teach.sonic import Sonic
from teach.smpl_adapter import smpl_sequence
from teach.sonic_smpl_bench import g1_dirs, g1_dirs_t, human_dirs_t, score

SEC = 10.0


BVH = "third_party/gmr_work/GMR/assets/xsens_bvh_test/251021_04_boxing_120Hz_cm_3DsMax.bvh"


def load(fps_out=30, start=0.0):
    """FULL human skeleton (legs, toes, ears too) from the Xsens BVH in MediaPipe-world layout, heading removed (as video_to_motion.bvh_to_motion, which keeps only the upper body)."""
    from teach.video_to_motion import _parse_bvh, _bvh_fk
    joints, data, ft = _parse_bvh(BVH); step = max(1, int(round(1.0 / ft / fps_out))); fps = 1.0 / ft / step; data = data[::step]
    data = data[int(start * fps):int((start + SEC) * fps)]; pos, rot = _bvh_fk(joints, data); idx = {j["name"]: i for i, j in enumerate(joints)}; P = pos * 0.01; N = len(data)
    K = np.zeros((N, 33, 4)); M = np.array([1.0, -1.0, -1.0])
    def put(k, src): K[:, k, :3] = src * M; K[:, k, 3] = 1.0
    for k, nm in ((11, "LeftShoulder"), (12, "RightShoulder"), (13, "LeftElbow"), (14, "RightElbow"), (15, "LeftWrist"), (16, "RightWrist"), (23, "LeftHip"), (24, "RightHip"),
                  (25, "LeftKnee"), (26, "RightKnee"), (27, "LeftAnkle"), (28, "RightAnkle"), (31, "LeftToe"), (32, "RightToe")): put(k, P[:, idx[nm]])
    h = idx["Head"]; off = lambda v: P[:, h] + np.einsum("nij,j->ni", rot[:, h], np.array(v))
    put(0, off([0.0, 8.0, 9.0])); put(7, off([8.0, 6.0, 0.0])); put(8, off([-8.0, 6.0, 0.0]))
    c = 0.5 * (K[:, 23, :3] + K[:, 24, :3]); K[:, :, :3] -= c[:, None, :]
    hl = K[:, 23, :3] - K[:, 24, :3]; th = np.arctan2(hl[:, 2], hl[:, 0]); cs, sn = np.cos(th), np.sin(th); x, z = K[:, :, 0].copy(), K[:, :, 2].copy()
    K[:, :, 0] = cs[:, None] * x + sn[:, None] * z; K[:, :, 2] = -sn[:, None] * x + cs[:, None] * z
    return [k for k in K], fps


def run_gmr(arms=False, blend=0.0, akp=1.0):
    """GMR (YanjieZe/GMR, the established open-source retargeter) human->G1 reference, executed by the same SONIC in exact-joint mode."""
    import pickle
    from scipy.spatial.transform import Rotation as Rot, Slerp
    g = pickle.load(open("third_party/gmr_work/g1_boxing.pkl", "rb")); n = len(g["dof_pos"]); t = np.arange(n) / g["fps"]; tt = np.arange(0, t[-1], 0.02)
    dof = np.stack([np.interp(tt, t, g["dof_pos"][:, j]) for j in range(29)], 1); q = Slerp(t, Rot.from_quat(g["root_rot_wxyz"][:, [1, 2, 3, 0]]))(tt).as_quat()[:, [3, 0, 1, 2]]
    kp, fps = load()
    if arms:
        from teach.arm_dirs import ArmSolver, human_trunk_frame
        AS = ArmSolver(); tg = []
        for k in range(len(dof)):
            P = kp[min(int(round(k / 50.0 * fps)), len(kp) - 1)]; B = human_trunk_frame(P); nz = lambda v: v / (np.linalg.norm(v) + 1e-9)
            tg.append({s_: (nz(B.T @ (P[e, :3] - P[a, :3])), nz(B.T @ (P[w, :3] - P[e, :3]))) for s_, (a, e, w) in (("left", (11, 13, 15)), ("right", (12, 14, 16)))})
        dof = AS.refine(dof, tg)
    tr = Sonic(); tr.arm_blend, tr.arm_kp = blend, akp; D = []; Dt = []
    def hk(k, tt_, m, d): D.append(g1_dirs(m, d)); Dt.append(g1_dirs_t(m, d))
    r = tr.run(dof, root_quat_wxyz=q, hook=hk); tv = [k / 50.0 for k in range(len(D))]
    return ("GMR + exact arms, blend %.2f kp x%.1f" % (blend, akp)) if arms else "GMR retarget -> SONIC g1 mode", r["fell"], score(D, tv, kp, fps, 0.0, tmin=1.5), score(Dt, tv, kp, fps, 0.0, tmin=1.5, human_fn=human_dirs_t, keys=("arm_up", "arm_fore"))


def run(a):
    name, sxy, sz, canon, seed = a
    if name == "gmr": return run_gmr()
    if name == "gmr+arms": return run_gmr(True)
    if name.startswith("gmr+arms/"): _, b, k_ = name.split("/"); return run_gmr(True, float(b), float(k_))
    kp, fps = load(); truth = kp; rng = np.random.default_rng(seed)
    if sxy or sz:
        noisy = []
        for k in kp:
            n = np.zeros_like(k); n[:, 0:2] = rng.normal(0, sxy, (33, 2)); n[:, 2] = rng.normal(0, sz, 33); noisy.append(k + n)
        kp = noisy
    local, quat, tt = smpl_sequence(kp, fps, canon=canon); t = Sonic(); D = []
    r = t.run_smpl(local, quat, hook=lambda k, tt_, m, d: D.append(g1_dirs(m, d))); tv = [(k - r["lead"]) / 50.0 for k in range(len(D))]
    return name, r["fell"], score(D, tv, truth, fps, 0.0, tmin=1.5)


if __name__ == "__main__":
    J = [("gmr+arms/%s/%s" % (b, k_), 0, 0, False, 0) for b in (0.5, 1.0) for k_ in (1.0, 2.5)] + [("gmr", 0, 0, False, 0), ("gmr+arms", 0, 0, False, 0), ("clean", 0, 0, False, 0), ("clean + canon", 0, 0, True, 0), ("video-like noise", 0.012, 0.06, False, 1), ("video-like noise + canon", 0.012, 0.06, True, 1),
         ("2x noise", 0.024, 0.12, False, 2), ("2x noise + canon", 0.024, 0.12, True, 2)]
    print("SMPL path on real mocap, bone-direction error vs the clean mocap skeleton (deg):")
    for r_ in Pool(4).map(run, J[:4]): print("%-30s fell=%-5s heading-frame %s%s" % (r_[0], r_[1], r_[2], ("  | torso-frame arms %s" % r_[3]) if len(r_) > 3 else "")); sys.stdout.flush()

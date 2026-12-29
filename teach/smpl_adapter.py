"""Video skeleton -> SMPL-24 joints for GEAR-SONIC's `smpl` encoder mode (no SMPL model, no registration, no retargeting).

SONIC's smpl encoder (mode id 2) reads, per future frame (4 frames, 20 ms apart, low-latency variant):
  * 24 SMPL joint positions relative to the SMPL root, rotated into that frame's OWN root frame   (smpl_joints_multi_future_local)
  * the SMPL root orientation relative to the robot pelvis as a 6-D rotation                      (smpl_root_ori_b_mf)
  * the robot's wrist joint reference (6 joints)                                                   (joint_pos_multi_future_wrist_for_smpl)
(NVlabs/GR00T-WholeBodyControl, gear_sonic/envs/manager_env/mdp/observations.py + g1_deploy_onnx_ref.cpp).
The network does the human->G1 retargeting itself, so our hand-written retarget (and its failure modes) is bypassed.

Source skeleton: MediaPipe 33 world landmarks as produced by imitate.extract_pose (+ lift_depth for arms): axes x right, y down, z away from camera.
View independence: positions are put into a gravity-aligned subject frame (fwd, left, up) whose heading comes from the shoulder/hip line, as imitate.body_frame does.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.signal import savgol_filter

# MediaPipe indices
NOSE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN, LHEEL, RHEEL, LTOE, RTOE = 0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
SMPL = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3", "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head",
        "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand"]


def subject_frame(P, source="hips"):
    """columns (fwd, left, up) in MediaPipe axes; up = gravity (0,-1,0), fwd = left x up.  source='hips': heading from the hip line (the pelvis = SONIC's root, so the root's
    yaw stays put when the torso twists in a kata); 'shoulders': shoulder line (used by the metric on both skeletons)."""
    a, b = (LHIP, RHIP) if source == "hips" else (LSH, RSH)
    left = P[a, :3] - P[b, :3]; up = np.array([0.0, -1.0, 0.0])
    left = left - up * (left @ up); left /= np.linalg.norm(left) + 1e-9
    return np.stack([np.cross(left, up), left, up], 1)


def mp_to_smpl24(P):
    """P: (33,>=3) MediaPipe world landmarks of ONE frame -> (24,3) SMPL joints in the subject frame, pelvis at the origin, plus the root rotation (3x3, columns = root axes)."""
    B = subject_frame(P); X = (P[:, :3] - (P[LHIP, :3] + P[RHIP, :3]) / 2) @ B          # -> (fwd, left, up) coordinates
    pel = (X[LHIP] + X[RHIP]) / 2; shm = (X[LSH] + X[RSH]) / 2; head = (X[LEAR] + X[REAR]) / 2
    neck = shm + 0.18 * (head - shm); sp = lambda f: pel + f * (neck - pel)
    J = np.zeros((24, 3))
    J[0] = pel; J[1], J[2] = X[LHIP], X[RHIP]; J[3], J[6], J[9] = sp(0.25), sp(0.50), sp(0.80)
    J[4], J[5] = X[LKN], X[RKN]; J[7], J[8] = X[LAN], X[RAN]; J[10], J[11] = X[LTOE], X[RTOE]
    J[12] = neck; J[13] = neck + 0.45 * (X[LSH] - neck); J[14] = neck + 0.45 * (X[RSH] - neck); J[15] = head
    J[16], J[17] = X[LSH], X[RSH]; J[18], J[19] = X[LEL], X[REL]; J[20], J[21] = X[LWR], X[RWR]
    J[22] = X[LWR] + 0.35 * (X[LWR] - X[LEL]); J[23] = X[RWR] + 0.35 * (X[RWR] - X[REL])
    yv = X[LHIP] - X[RHIP]; zv = neck - pel; yv /= np.linalg.norm(yv) + 1e-9; zv = zv - yv * (zv @ yv); zv /= np.linalg.norm(zv) + 1e-9
    xv = np.cross(yv, zv); R = np.stack([xv, yv, zv], 1)                                  # root axes in the subject frame
    return J - pel, R


PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
PAIRS = [(1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17), (18, 19), (20, 21), (22, 23)]


def root_from(J):
    """root rotation (columns = root axes in the subject frame) from hips + spine of a (24,3) skeleton with the pelvis at the origin."""
    yv = J[1] - J[2]; zv = J[12] - J[0]; yv = yv / (np.linalg.norm(yv) + 1e-9); zv = zv - yv * (zv @ yv); zv = zv / (np.linalg.norm(zv) + 1e-9)
    return np.stack([np.cross(yv, zv), yv, zv], 1)


def canon_skeleton(J, win=7):
    """J: (N,24,3).  Make the sequence a real SMPL-like body: constant, left/right-symmetric bone lengths (clip median) and temporally smoothed bone directions, rebuilt by forward
    kinematics.  Video joints have jittering limb lengths and depth noise; the policy was trained on fixed-length human bodies, so off-manifold inputs cost tracking accuracy."""
    N = len(J); L = np.zeros(24); U = np.zeros((N, 24, 3))
    for i in range(1, 24):
        d = J[:, i] - J[:, PARENT[i]]; n = np.linalg.norm(d, axis=1); L[i] = np.median(n); U[:, i] = d / np.maximum(n, 1e-9)[:, None]
    for a, b in PAIRS: L[a] = L[b] = 0.5 * (L[a] + L[b])
    if N > win:
        for i in range(1, 24): U[:, i] = savgol_filter(U[:, i], win, 2, axis=0)
        U /= np.maximum(np.linalg.norm(U, axis=2, keepdims=True), 1e-9)
    out = np.zeros_like(J)
    for i in range(1, 24): out[:, i] = out[:, PARENT[i]] + L[i] * U[:, i]
    return out


def smpl_sequence(kpw, fps, out_fps=50.0, smooth_s=0.12, canon=False):
    """kpw: list of (33,>=3) or None per video frame.  Returns local joints (M,24,3) in each frame's own root frame, root quaternions wxyz (M,4) relative to gravity-aligned world,
    resampled to out_fps, gaps interpolated, light Savitzky-Golay smoothing (causal filtering is a deployment concern; this is the offline test path)."""
    idx = [i for i, p in enumerate(kpw) if p is not None]
    if len(idx) < 5: raise ValueError("too few detections")
    J = np.zeros((len(idx), 24, 3)); R = np.zeros((len(idx), 3, 3))
    for n, i in enumerate(idx): J[n], R[n] = mp_to_smpl24(np.asarray(kpw[i]))
    if canon:
        J = canon_skeleton(J, win=max(5, int(0.2 * fps) | 1))
        for n in range(len(J)): R[n] = root_from(J[n])
    t = np.array(idx) / fps; M = int((t[-1] - t[0]) * out_fps) + 1; tt = t[0] + np.arange(M) / out_fps
    Jr = np.stack([np.stack([np.interp(tt, t, J[:, j, c]) for c in range(3)], -1) for j in range(24)], 1)
    q = Slerp(t, Rot.from_matrix(R))(tt)
    w = max(5, int(smooth_s * out_fps) | 1)
    if M > w: Jr = savgol_filter(Jr, w, 2, axis=0)
    quat = q.as_quat()[:, [3, 0, 1, 2]]; quat *= np.sign(quat[:, :1] + 1e-12)
    for k in range(1, M):   # continuity
        if quat[k] @ quat[k - 1] < 0: quat[k] = -quat[k]
    Rm = Rot.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    local = np.einsum("nji,nkj->nki", Rm, Jr)   # R^T j per frame: each frame's joints in its own root frame
    return local, quat, tt - t[0]

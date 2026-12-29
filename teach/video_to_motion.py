"""video / BVH -> human motion npz (contract File 1).

npz  teach/data/motion_<name>.npz   keys: fps, t (N,), kpw (N,33,4) [x,y,z,vis] MediaPipe-style WORLD landmarks,
hip-centred metres, axes x = image-right, y = DOWN, z = smaller is nearer the camera; source (str); windows (K,2) s;
quality (json str).  Video files additionally carry kp_img (N,33,4) image-plane landmarks (normalised x,y,z,vis).

Mirroring note: a selfie/mirrored video swaps the person's left and right; nothing here can detect that.

BVH -> MediaPipe-world axis mapping (bvh_to_motion)
  The Xsens BVH is Y-up, the person faces +Z, the person's LEFT is +X (RightShoulder offset is -X), units cm.
  The person is placed facing the camera: MP_x = BVH_x  (person's left -> +x, like MediaPipe where left landmarks are image-right),
  MP_y = -BVH_y (up -> -y, y is down), MP_z = -BVH_z (forward -> -z = nearer the camera).  diag(1,-1,-1) has det +1 (a rotation).
  cm -> m. Hip-centred = subtract the midpoint of the two hip joints each frame; per-frame heading (yaw of the hip line) is removed
  so the person always faces the camera.  Nose has no BVH joint: it is approximated as
  the Head joint + R_head @ (0, 8, 9) cm (8 cm up, 9 cm forward).  Visibility is set to 1.

Strike detection (detect_strikes): each wrist relative to its shoulder, projected on the person's body-frame forward axis
(horizontal normal of the shoulder/hip line, sign chosen so the nose is ahead of the shoulder midpoint), divided by that arm's
length -> "extension" e(t).  Peaks of de/dt (arm-lengths/s) with e > EXT_MIN (0.5) nearby are strikes.  Window = start of
wind-up (minimum of e before the peak) to end of recovery (e back near its start level).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
from scipy.signal import find_peaks, savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 11, 12, 13, 14, 15, 16, 23, 24
KEY = [NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP]
ARM_IDX = [LSH, RSH, LEL, REL, LWR, RWR]
EXT_MIN = 0.5          # forward extension (arm lengths) required for a strike
SPEED_MIN = 1.0        # arm-lengths / s forward wrist speed peak required
REACH_MIN = 0.8        # |wrist-shoulder| / arm length at max extension (rejects guard raises with bent elbows)
AMP_MIN = 0.25         # extension gain (arm lengths) from wind-up minimum to peak
MAX_GAP_S = 0.3


def _name_from(path, name):
    if name:
        return re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(os.path.basename(path))[0])


def _save(out_npz, name, fps, t, kpw, source, windows, quality, extra=None):
    if out_npz is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        out_npz = os.path.join(DATA_DIR, "motion_%s.npz" % name)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    d = dict(fps=float(fps), t=np.asarray(t, float), kpw=np.asarray(kpw, np.float32), source=str(source),
             windows=np.asarray(windows, float).reshape(-1, 2), quality=json.dumps(quality))
    if extra:
        d.update(extra)
    np.savez(out_npz, **d)
    return out_npz


# ----------------------------------------------------------------------------- strike detection
def _forward_axes(kpw, valid):
    """Per-frame body frame (N,3): forward unit vector (horizontal, MP coords) and lateral (right->left)."""
    P = kpw[:, :, :3].astype(float)
    up = np.array([0.0, -1.0, 0.0])
    def lat(a, b):
        v = P[:, a] - P[:, b]
        v[:, 1] = 0.0
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-9)
    ls, lh = lat(LSH, RSH), lat(LHIP, RHIP)
    L = ls + 0.5 * lh                    # shoulder line dominates, hip line stabilises
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
    F = np.cross(L, up)                  # left x up = forward for a person facing the camera (0,0,-1)
    # sign: nose ahead of shoulder midpoint; hold previous sign if ambiguous
    mid = 0.5 * (P[:, LSH] + P[:, RSH])
    d = np.einsum("ij,ij->i", P[:, NOSE] - mid, F)
    sgn = np.ones(len(F))
    prev = None
    thr = 0.02
    for i in range(len(F)):
        if valid[i] and abs(d[i]) > thr:
            prev = np.sign(d[i])
        sgn[i] = prev if prev is not None else 1.0
    # leading frames before the first confident sign take the first known sign
    first = next((i for i in range(len(F)) if valid[i] and abs(d[i]) > thr), None)
    if first is not None:
        sgn[:first] = np.sign(d[first])
    return F * sgn[:, None], L * sgn[:, None]


def body_extension(kpw, valid=None):
    """-> dict side -> (ext (N,) arm-lengths, arm_len_m) ; ext is NaN where invalid. side 'left'/'right'."""
    kpw = np.asarray(kpw)
    if valid is None:
        valid = np.any(kpw[:, ARM_IDX, :3] != 0, axis=(1, 2))
    F, _ = _forward_axes(kpw, valid)
    out = {}
    for side, (s, e, w) in (("left", (LSH, LEL, LWR)), ("right", (RSH, REL, RWR))):
        P = kpw[:, :, :3].astype(float)
        alen = np.linalg.norm(P[:, s] - P[:, e], axis=1) + np.linalg.norm(P[:, e] - P[:, w], axis=1)
        al = float(np.median(alen[valid])) if valid.any() else 0.0
        ext = np.einsum("ij,ij->i", P[:, w] - P[:, s], F) / max(al, 1e-6)
        ext = np.where(valid, ext, np.nan)
        out[side] = (ext, al)
    return out


def _fill_nan(x):
    x = x.copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def detect_strikes(kpw, fps, valid=None, details=False):
    """Detect strikes. Returns windows (K,2) seconds [t0 wind-up start, t1 recovery end] (and a details list if details=True)."""
    kpw = np.asarray(kpw)
    N = len(kpw)
    if valid is None:
        valid = np.any(kpw[:, ARM_IDX, :3] != 0, axis=(1, 2))
    ext = body_extension(kpw, valid)
    wl = int(round(0.15 * fps)) | 1
    wl = max(wl, 5)
    found = []
    for side, (e_raw, al) in ext.items():
        sh, wr = (LSH, LWR) if side == "left" else (RSH, RWR)
        if N < wl + 2 or not np.isfinite(e_raw).any():
            continue
        e = _fill_nan(e_raw)
        e = savgol_filter(e, wl, 2)
        v = savgol_filter(e_raw if np.isfinite(e_raw).all() else _fill_nan(e_raw), wl, 2, deriv=1, delta=1.0 / fps)
        v = np.where(valid, v, 0.0)
        pk, _ = find_peaks(v, height=SPEED_MIN, distance=max(1, int(0.25 * fps)))
        for p in pk:
            hi = min(N - 1, p + int(0.4 * fps))
            x = p + int(np.argmax(e[p:hi + 1]))          # moment of max extension after the speed peak
            lo = max(0, p - int(0.6 * fps))
            s = lo + int(np.argmin(e[lo:p + 1]))          # wind-up start
            emax = e[x]
            if emax < EXT_MIN or emax - e[s] < AMP_MIN:
                continue
            reach = float(np.linalg.norm(kpw[x, wr, :3].astype(float) - kpw[x, sh, :3].astype(float)) / max(al, 1e-6))
            if reach < REACH_MIN:
                continue
            cap = min(N - 1, x + int(0.8 * fps))
            lvl = e[s] + 0.25 * (emax - e[s])
            end = cap
            for k in range(x, cap + 1):
                if e[k] <= lvl:
                    end = k
                    break
            found.append(dict(side=side, t0=s / fps, t1=end / fps, t_peak_speed=p / fps, t_max_ext=x / fps,
                              peak_speed_armlens_s=float(v[p]), max_ext_armlens=float(emax), reach_ratio=reach, start_ext=float(e[s]),
                              arm_len_m=al))
    found.sort(key=lambda d: (d["t0"], d["side"]))
    wins = np.array([[d["t0"], d["t1"]] for d in found], float).reshape(-1, 2)
    return (wins, found) if details else wins


# ----------------------------------------------------------------------------- BVH
def _parse_bvh(path):
    with open(path) as f:
        txt = f.read()
    head, motion = txt.split("MOTION", 1)
    toks = head.replace("{", " { ").replace("}", " } ").split()
    joints, stack, i = [], [], 0
    cur = None
    while i < len(toks):
        tk = toks[i]
        if tk in ("ROOT", "JOINT"):
            j = dict(name=toks[i + 1], parent=stack[-1] if stack else -1, offset=None, channels=[], end=False)
            joints.append(j)
            cur = len(joints) - 1
            i += 2
        elif tk == "End":                       # End Site: skip its block
            depth = 0
            i += 2
            while True:
                if toks[i] == "{":
                    depth += 1
                elif toks[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        elif tk == "{":
            stack.append(cur)
            i += 1
        elif tk == "}":
            stack.pop()
            i += 1
        elif tk == "OFFSET":
            joints[stack[-1] if False else cur]["offset"] = np.array(toks[i + 1:i + 4], float)
            i += 4
        elif tk == "CHANNELS":
            n = int(toks[i + 1])
            joints[cur]["channels"] = toks[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1
    mt = motion.split()
    nf = int(mt[mt.index("Frames:") + 1])
    ft = float(mt[mt.index("Time:") + 1])
    k = mt.index("Time:") + 2
    data = np.array(mt[k:], float)
    nch = sum(len(j["channels"]) for j in joints)
    data = data[:nf * nch].reshape(nf, nch)
    return joints, data, ft


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    one, zero = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        R[..., 0, 0], R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = one, c, -s, s, c
    elif axis == "Y":
        R[..., 1, 1], R[..., 0, 0], R[..., 0, 2], R[..., 2, 0], R[..., 2, 2] = one, c, s, -s, c
    else:
        R[..., 2, 2], R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1] = one, c, -s, s, c
    return R


def _bvh_fk(joints, data):
    """World positions (N,J,3) [file units] and world rotations (N,J,3,3]."""
    N = len(data)
    J = len(joints)
    pos, rot = np.zeros((N, J, 3)), np.zeros((N, J, 3, 3))
    c = 0
    for ji, j in enumerate(joints):
        loc_t = np.tile(j["offset"], (N, 1))
        R = np.tile(np.eye(3), (N, 1, 1))
        for ch in j["channels"]:
            v = data[:, c]
            c += 1
            if ch.endswith("position"):
                loc_t = loc_t + (np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[ch[0]]][None] * v[:, None]
                                 if j["parent"] == -1 else 0)
            else:
                R = R @ _rot(ch[0], v)       # first listed channel is the outermost rotation
        if j["parent"] == -1:
            pos[:, ji], rot[:, ji] = loc_t, R
        else:
            p = j["parent"]
            pos[:, ji] = pos[:, p] + np.einsum("nij,nj->ni", rot[:, p], j["offset"][None].repeat(N, 0))
            rot[:, ji] = rot[:, p] @ R
    return pos, rot


def bvh_to_motion(bvh_path, out_npz=None, name=None, fps_out=30):
    joints, data, ft = _parse_bvh(bvh_path)
    fps_in = 1.0 / ft
    step = max(1, int(round(fps_in / fps_out)))
    fps = fps_in / step
    data = data[::step]
    pos, rot = _bvh_fk(joints, data)
    idx = {j["name"]: i for i, j in enumerate(joints)}
    P = pos * 0.01                                           # cm -> m
    # M = diag(1,-1,-1)                                      # BVH (Y-up, faces +Z) -> MediaPipe world (faces camera, y down)
    N = len(data)
    kpw = np.zeros((N, 33, 4), np.float32)
    def put(k, src):
        kpw[:, k, :3] = src * np.array([1.0, -1.0, -1.0])
        kpw[:, k, 3] = 1.0
    for k, nm in ((LSH, "LeftShoulder"), (RSH, "RightShoulder"), (LEL, "LeftElbow"), (REL, "RightElbow"),
                  (LWR, "LeftWrist"), (RWR, "RightWrist"), (LHIP, "LeftHip"), (RHIP, "RightHip")):
        put(k, P[:, idx[nm]])
    h = idx["Head"]
    put(NOSE, P[:, h] + np.einsum("nij,j->ni", rot[:, h], np.array([0.0, 0.08, 0.09])))
    centre = 0.5 * (kpw[:, LHIP, :3] + kpw[:, RHIP, :3])
    kpw[:, :, :3] -= centre[:, None, :] * (kpw[:, :, 3:4] > 0)
    # remove per-frame heading (yaw) so the person always faces the camera: rotate about the vertical axis so that the
    # hip line (right hip -> left hip) is +x.  Relative motion (torso twist, arms) is untouched.
    hl = kpw[:, LHIP, :3] - kpw[:, RHIP, :3]
    th = np.arctan2(hl[:, 2], hl[:, 0])                  # angle of the hip line in the x-z plane
    c, s = np.cos(th), np.sin(th)
    x, z = kpw[:, :, 0].copy(), kpw[:, :, 2].copy()
    kpw[:, :, 0] = c[:, None] * x + s[:, None] * z
    kpw[:, :, 2] = -s[:, None] * x + c[:, None] * z
    t = np.arange(N) / fps
    windows, det = detect_strikes(kpw, fps, valid=np.ones(N, bool), details=True)
    ual = np.linalg.norm(kpw[:, LSH, :3] - kpw[:, LEL, :3], axis=1)
    fal = np.linalg.norm(kpw[:, LEL, :3] - kpw[:, LWR, :3], axis=1)
    quality = dict(kind="bvh", valid_fraction=1.0, arm_visibility_mean=1.0, jitter_m=0.0, n_frames=int(N), fps=float(fps),
                   duration_s=float(t[-1]), n_strikes=int(len(windows)), strikes=det,
                   upper_arm_m=[float(ual.min()), float(np.median(ual)), float(ual.max())],
                   forearm_m=[float(fal.min()), float(np.median(fal)), float(fal.max())])
    name = _name_from(bvh_path, name)
    return _save(out_npz, name, fps, t, kpw, "bvh:" + os.path.basename(bvh_path), windows, quality)


# ----------------------------------------------------------------------------- video
def _largest(res):
    """Index of the pose with the largest image-plane shoulder width."""
    best, bw = 0, -1.0
    for i, lm in enumerate(res.pose_landmarks):
        w = np.hypot(lm[LSH].x - lm[RSH].x, lm[LSH].y - lm[RSH].y)
        if w > bw:
            best, bw = i, w
    return best


def _interp_gaps(arr, valid, fps, max_gap_s=MAX_GAP_S):
    """Linearly interpolate invalid runs shorter than max_gap_s that are bracketed by valid frames. Returns (arr, valid)."""
    arr, valid = arr.copy(), valid.copy()
    N = len(valid)
    i = 0
    maxn = int(round(max_gap_s * fps))
    while i < N:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < N and not valid[j]:
            j += 1
        if i > 0 and j < N and (j - i) < maxn:
            a, b = arr[i - 1], arr[j]
            for k in range(i, j):
                w = (k - i + 1) / (j - i + 1)
                arr[k] = (1 - w) * a + w * b
            valid[i:j] = True
        i = j
    return arr, valid


def _smooth_segments(kpw, valid, fps):
    """Savitzky-Golay (window ~0.15 s, order 2) on xyz of each contiguous valid run. Returns smoothed copy."""
    out = kpw.copy()
    wl = max(5, int(round(0.15 * fps)) | 1)
    N = len(valid)
    i = 0
    while i < N:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < N and valid[j]:
            j += 1
        n = j - i
        w = wl if n >= wl else (n if n % 2 else n - 1)
        if w >= 5:
            out[i:j, :, :3] = savgol_filter(kpw[i:j, :, :3], w, 2, axis=0)
        i = j
    return out


def video_to_motion(video_path, out_npz=None, name=None, model_path="models/pose_landmarker_lite.task", num_poses=1,
                    max_frames=None):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    if not os.path.isabs(model_path) and not os.path.exists(model_path):
        model_path = os.path.join(ROOT, model_path)
    opts = vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses, min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video %s" % video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or not np.isfinite(fps):
        fps = 30.0
    kimg, kw, det, npeople = [], [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = lm.detect_for_video(img, int(round(i * 1000.0 / fps)))
        if res.pose_landmarks and res.pose_world_landmarks:
            b = _largest(res)
            kimg.append([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[b]])
            kw.append([[p.x, p.y, p.z, p.visibility] for p in res.pose_world_landmarks[b]])
            det.append(True)
            npeople.append(len(res.pose_landmarks))
        else:
            kimg.append([[0.0] * 4] * 33)
            kw.append([[0.0] * 4] * 33)
            det.append(False)
            npeople.append(0)
        i += 1
    cap.release()
    lm.close()
    N = len(det)
    if N == 0:
        raise RuntimeError("no frames decoded from %s" % video_path)
    kimg = np.asarray(kimg, np.float32)
    kw = np.asarray(kw, np.float32)
    det = np.asarray(det, bool)
    t = np.arange(N) / fps
    raw = kw.copy()
    # short gap interpolation (<0.3 s), then smoothing per valid run
    flat = kw.reshape(N, -1)
    flat, valid = _interp_gaps(flat, det, fps)
    kw = flat.reshape(N, 33, 4)
    kimg_f, _ = _interp_gaps(kimg.reshape(N, -1), det, fps)
    kimg = kimg_f.reshape(N, 33, 4)
    sm = _smooth_segments(kw, valid, fps)
    sm[~valid] = 0.0
    kimg[~valid] = 0.0
    both = valid & det
    jit = float(np.sqrt(np.mean(np.sum((sm[both][:, [LWR, RWR], :3] - raw[both][:, [LWR, RWR], :3]) ** 2, axis=2)))) if both.any() else None
    visarm = float(np.mean(sm[valid][:, ARM_IDX, 3])) if valid.any() else 0.0
    windows, strikes = (detect_strikes(sm, fps, valid=valid, details=True) if valid.sum() > 10
                        else (np.zeros((0, 2)), []))
    quality = dict(kind="video", valid_fraction=float(valid.mean()), detected_fraction=float(det.mean()),
                   arm_visibility_mean=visarm, jitter_m=jit, n_frames=int(N), fps=float(fps), duration_s=float(t[-1]),
                   max_people_seen=int(max(npeople)), n_strikes=int(len(windows)), strikes=strikes,
                   person_detected=bool(det.any()))
    name = _name_from(video_path, name)
    return _save(out_npz, name, fps, t, sm, "video:" + os.path.basename(video_path), windows, quality, extra=dict(kp_img=kimg))


def to_motion(path, **kw):
    if path.lower().endswith(".bvh"):
        return bvh_to_motion(path, **kw)
    kw.pop("fps_out", None)
    return video_to_motion(path, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="video.mp4 | file.bvh -> teach/data/motion_<name>.npz")
    ap.add_argument("path")
    ap.add_argument("--name")
    ap.add_argument("--out")
    ap.add_argument("--people", type=int, default=1, help="num_poses for the video path (largest shoulder width kept)")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.path.lower().endswith(".bvh"):
        out = bvh_to_motion(a.path, out_npz=a.out, name=a.name)
    else:
        out = video_to_motion(a.path, out_npz=a.out, name=a.name, num_poses=a.people)
    z = np.load(out, allow_pickle=False)
    q = json.loads(str(z["quality"]))
    print("wrote", out, "(%.1fs)" % (time.time() - t0))
    print("frames=%d fps=%.1f valid_fraction=%.3f arm_vis=%.3f strikes=%d" %
          (len(z["t"]), float(z["fps"]), q["valid_fraction"], q["arm_visibility_mean"], len(z["windows"])))
    for s, w in zip(q.get("strikes", []), z["windows"]):
        print("  %-5s %.2f-%.2f s  max_ext=%.2f armlen  peak_speed=%.1f armlen/s" %
              (s["side"], w[0], w[1], s["max_ext_armlens"], s["peak_speed_armlens_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

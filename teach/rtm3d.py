"""RTMW3D (rtmlib, Apache-2.0; YOLOX-m detector + RTMW3D-x whole-body 3D pose, ONNX) as a drop-in alternative to MediaPipe for the video chain.
Output is mapped onto MediaPipe's 33-landmark layout so body_frame / arm_targets / leg_targets / dirik work unchanged.
RTMW3D gives x,y in model-input pixels and z in 'metre-like' units relative to the crop; we turn it into a root-centred world array (image axes: x right, y down, z away
from camera, as MediaPipe world) with  k = torso_px / 0.50 m  pixels per metre, z_px = ZSIGN * ZSCALE * z * k.  ZSIGN/ZSCALE are calibrated on the robot-render bench."""
import time
import numpy as np, cv2

# COCO-WholeBody index -> MediaPipe-33 index
MAP = {0: 0, 1: 2, 2: 5, 3: 7, 4: 8, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28, 19: 29, 22: 30, 17: 31, 20: 32}
ZSIGN, ZSCALE = 1.0, 1.0
_M = {}


def model():
    if "m" not in _M:
        from rtmlib import Wholebody3d
        _M["m"] = Wholebody3d(mode="balanced", backend="onnxruntime", device="cpu")
    return _M["m"]


def persons(frame):
    k3, sc, _, k2 = model()(frame); return [dict(k3=k3[i], k2=k2[i], sc=sc[i]) for i in range(len(k3))]


def to_mp(p, wh, zsign=None, zscale=None):
    """(world33 (33,4), norm33 (33,4)) from one person dict; visibility = RTMW score."""
    zsign = ZSIGN if zsign is None else zsign; zscale = ZSCALE if zscale is None else zscale
    W, H = wh; k2, k3, sc = p["k2"], p["k3"], p["sc"]
    sh = (k2[5] + k2[6]) / 2; hp = (k2[11] + k2[12]) / 2; torso_px = np.linalg.norm(sh - hp) + 1e-6; k = torso_px / 0.50
    # principled z scale: model z = (idx/(H/2) - 1) * z_range  ->  one z unit = (H/2)/z_range model-input pixels (same units as the model-space x,y), and the
    # image/crop ratio r (image px per model px) comes from a bone seen in both 2D outputs
    ref = [(5, 11), (6, 12), (5, 6)]; r = np.mean([np.linalg.norm(k2[a] - k2[b]) / (np.linalg.norm(k3[a, :2] - k3[b, :2]) + 1e-6) for a, b in ref])
    xyz = np.zeros((133, 3)); xyz[:, :2] = k2; xyz[:, 2] = zsign * zscale * k3[:, 2] * (192.0 / 2.1744869) * r
    root = (xyz[11] + xyz[12]) / 2; xyz = (xyz - root) / k                                    # metres, root-centred
    wl = np.zeros((33, 4)); nm = np.zeros((33, 4))
    for c, m in MAP.items(): wl[m, :3] = xyz[c]; wl[m, 3] = sc[c]; nm[m] = [k2[c, 0] / W, k2[c, 1] / H, 0.0, sc[c]]
    return wl, nm


def extract_pose_rtm(video, max_s, subject, zsign=None, zscale=None, stride=1):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), max_s * fps))
    kpw, kp, frames = [], [], []; prev = None; t0 = time.time()
    for i in range(n):
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; frames.append(f)
        if i % stride: kpw.append(kpw[-1] if kpw else None); kp.append(kp[-1] if kp else None); continue
        ps = [p for p in persons(f) if np.mean(p["sc"][[5, 6, 11, 12]]) > 0.4]
        if not ps: kpw.append(None); kp.append(None); continue
        cand = [to_mp(p, (w, h), zsign, zscale) for p in ps]
        ctr = lambda c: (c[1][23, :2] + c[1][24, :2] + c[1][11, :2] + c[1][12, :2]) / 4
        if prev is None:
            pick = subject and min(cand, key=lambda c: np.linalg.norm(ctr(c) - subject)) or max(cand, key=lambda c: np.linalg.norm(c[1][11, :2] - c[1][23, :2]) + np.linalg.norm(c[1][12, :2] - c[1][24, :2]))
        else: pick = min(cand, key=lambda c: np.linalg.norm(ctr(c) - prev))
        prev = ctr(pick); kpw.append(pick[0]); kp.append(pick[1])
    cap.release(); return dict(fps=fps, frames=frames, kp=kp, kpw=kpw, pose_ms=1000 * (time.time() - t0) / max(len(frames), 1))


def extract_pose_hybrid(video, max_s, subject, model=None):
    """MediaPipe world landmarks (depth, bone proportions) with RTMW 2D body keypoints (x,y) swapped in: on the Panoptic multi-view bench (teach/mvbench.py)
    this cut arm bone-direction error 19.3/21.4 -> 16.5/19.5 deg vs MediaPipe lite alone.  Frames where RTMW finds nobody keep the MediaPipe pose."""
    from teach import imitate as I
    P = I.extract_pose(video, max_s, subject, model); cap_frames = P["frames"]; out = []
    for k, (w, f) in enumerate(zip(P["kpw"], cap_frames)):
        if w is None: out.append(None); continue
        ps = [p for p in persons(f) if np.mean(p["sc"][[5, 6, 11, 12]]) > 0.4]
        if not ps: out.append(w); continue
        kp = P["kp"][k]; ctr = (kp[23, :2] + kp[24, :2] + kp[11, :2] + kp[12, :2]) / 4 * (f.shape[1], f.shape[0])      # the MediaPipe subject, in pixels
        p = min(ps, key=lambda q: np.linalg.norm((q["k2"][11] + q["k2"][12] + q["k2"][5] + q["k2"][6]) / 4 - ctr)); k2 = p["k2"]
        sh = (w[11, :2] + w[12, :2]) / 2; hp = (w[23, :2] + w[24, :2]) / 2; tm = np.linalg.norm(sh - hp)
        kk = np.linalg.norm((k2[5] + k2[6]) / 2 - (k2[11] + k2[12]) / 2) / max(tm, 1e-6); o = w.copy(); root = (k2[11] + k2[12]) / 2
        for c, m in MAP.items(): o[m, :2] = (k2[c] - root) / kk
        out.append(o)
    P["kpw"] = out; return P

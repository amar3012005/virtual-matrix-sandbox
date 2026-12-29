#!/usr/bin/env python
"""Any video -> pick a subject -> the G1 imitates the subject's arms under whole-body physics -> side-by-side video.

View independence: every frame the subject's own body frame (left = shoulder line, up = hips->shoulders, forward = left x up) is built
from MediaPipe WORLD landmarks, and the arm vectors are expressed in that frame, so the camera direction drops out; the G1 always gets
x-forward / y-left / z-up targets.  The render camera is then turned by the subject's heading so the G1 is seen from the same side as the subject.
Smoothing is CAUSAL (One-Euro, no look-ahead) so the same code path can run live; arms: regularised DLS IK on the tracker's own model,
rate limited; legs + waist: TWIST whole-body tracker (free base, gravity, torque limits).  Arms only (+ balance); no stepping.
Mirrored footage swaps left/right and cannot be detected.

Run: .venv/bin/python -m teach.imitate VIDEO [--seconds 12] [--subject x,y] [--out teach/out/NAME_imitation.mp4]
"""
import argparse, json, os, sys, time, subprocess
import numpy as np, cv2, mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from teach import whole_body as W  # noqa: E402
import live_twist as LT  # noqa: E402  (ArmIK)
from teach import fullbody as FB  # noqa: E402
from teach.dirik import DirIK  # noqa: E402
T = W.T
MODEL = os.path.join(ROOT, "models", "pose_landmarker_lite.task")
LEAD, TAIL = 1.5, 1.0
PH = 540
BLUE, ORANGE, GREY, GREEN, WHITE = (230, 150, 40), (40, 140, 255), (150, 150, 150), (90, 200, 90), (240, 240, 240)
SIDES = {"left": (11, 13, 15), "right": (12, 14, 16)}


class OneEuro:
    """Causal One-Euro filter (Casiez et al.) for a vector signal."""
    def __init__(self, dt, mincut=1.2, beta=0.04, dcut=1.0): self.dt, self.mc, self.b, self.dc, self.x, self.dx = dt, mincut, beta, dcut, None, None
    @staticmethod
    def _a(dt, fc): r = 2 * np.pi * fc * dt; return r / (r + 1)
    def __call__(self, v):
        v = np.asarray(v, float)
        if self.x is None: self.x, self.dx = v.copy(), np.zeros_like(v); return v
        dx = (v - self.x) / self.dt; self.dx += self._a(self.dt, self.dc) * (dx - self.dx)
        fc = self.mc + self.b * np.linalg.norm(self.dx); self.x += self._a(self.dt, fc) * (v - self.x); return self.x.copy()


def extract_pose(video, max_s, subject, model=None):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; n = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT), max_s * fps))
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=model or MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=4, min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
    kpw, kp, frames, ms = [], [], [], []; prev = None; t0 = time.time()
    for i in range(n):
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]; sc = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
        f = cv2.resize(f, (int(w * sc), int(h * sc))) if sc != 1.0 else f
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
        frames.append(f)
        if not res.pose_landmarks: kpw.append(None); kp.append(None); continue
        cand = [(np.array([[p.x, p.y, p.z, p.visibility] for p in a]), np.array([[p.x, p.y, p.z, p.visibility] for p in b])) for a, b in zip(res.pose_landmarks, res.pose_world_landmarks)]
        ctr = lambda c: (c[0][23, :2] + c[0][24, :2] + c[0][11, :2] + c[0][12, :2]) / 4
        if prev is None:
            if subject is not None: pick = min(cand, key=lambda c: np.linalg.norm(ctr(c) - subject))
            else: pick = max(cand, key=lambda c: np.linalg.norm(c[0][11, :2] - c[0][23, :2]) + np.linalg.norm(c[0][12, :2] - c[0][24, :2]))   # largest torso
        else: pick = min(cand, key=lambda c: np.linalg.norm(ctr(c) - prev))
        prev = ctr(pick); kp.append(pick[0]); kpw.append(pick[1])
    cap.release(); wall = time.time() - t0
    return dict(fps=fps, frames=frames, kp=kp, kpw=kpw, pose_ms=1000 * wall / max(len(frames), 1))


def lift_depth(P, depth_sign=False):
    """Replace the noisy depth of the arm/shoulder/hip landmarks by a bone-length-constrained lift: x,y from the (reliable) 2D image points,
    bone lengths from the clip's own median 3D bone lengths, depth magnitude sqrt(L^2 - l2d^2), depth SIGN from the estimator.  Orthographic."""
    frames = P["frames"]; Hh, Ww = frames[0].shape[:2]; idx = [i for i, k in enumerate(P["kp"]) if k is not None]
    if len(idx) < 5: return P
    bones = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24)]
    L = {b: float(np.median([np.linalg.norm(P["kpw"][i][b[0], :3] - P["kpw"][i][b[1], :3]) for i in idx])) for b in bones}
    mpp = np.array([np.linalg.norm((P["kpw"][i][11, :3] + P["kpw"][i][12, :3]) / 2 - (P["kpw"][i][23, :3] + P["kpw"][i][24, :3]) / 2) / max(np.linalg.norm(((P["kp"][i][11, :2] + P["kp"][i][12, :2]) / 2 - (P["kp"][i][23, :2] + P["kp"][i][24, :2]) / 2) * (Ww, Hh)), 1.0) for i in idx])
    from scipy.ndimage import median_filter
    mpp_s = median_filter(mpp, size=max(int(P["fps"]), 3), mode="nearest")
    out = list(P["kpw"]); DM = None
    if depth_sign:
        import torch
        from depth_cloud import DepthCloud
        DM = DepthCloud(input_size=336)
    for n_, i in enumerate(idx):
        disp = None
        if DM is not None:
            dmap = DM.m.infer_image(P["frames"][i], 336); lo_, hi_ = np.percentile(dmap, 5), np.percentile(dmap, 95); dmap = (dmap - lo_) / max(hi_ - lo_, 1e-6)
            Hm, Wm = dmap.shape; disp = lambda j: float(np.median(dmap[max(int(P["kp"][i][j, 1] * Hm) - 2, 0):int(P["kp"][i][j, 1] * Hm) + 3, max(int(P["kp"][i][j, 0] * Wm) - 2, 0):int(P["kp"][i][j, 0] * Wm) + 3]))
        W0 = P["kpw"][i].copy(); K = P["kp"][i]; px = lambda j: K[j, :2] * (Ww, Hh) * mpp_s[n_]      # metres in the image plane
        z = {}; hm = (px(23) + px(24)) / 2
        def lift(a, b, za):
            d2 = px(b) - px(a); l2 = np.linalg.norm(d2); dz = np.sqrt(max(L[(a, b)] ** 2 - l2 ** 2, 0.0)); sg = np.sign(W0[b, 2] - W0[a, 2]) or 1.0
            if disp is not None and abs(disp(b) - disp(a)) > 0.04: sg = -np.sign(disp(b) - disp(a))   # larger disparity = nearer the camera = smaller z
            return za + sg * dz
        z[23] = 0.0; z[24] = lift(23, 24, 0.0) * 1.0 if False else None
        dzh = lift(23, 24, 0.0); z[23], z[24] = -dzh / 2, dzh / 2
        dzs = lift(11, 12, 0.0); z[11], z[12] = -dzs / 2, dzs / 2
        z[13] = lift(11, 13, z[11]); z[15] = lift(13, 15, z[13]); z[14] = lift(12, 14, z[12]); z[16] = lift(14, 16, z[14])
        for j, zz in z.items(): W0[j, :3] = [px(j)[0] - hm[0], px(j)[1] - hm[1], zz]
        out[i] = W0
    P2 = dict(P); P2["kpw"] = out; return P2


def body_frame(P):
    """Subject frame: left = shoulder line (+hips), up = gravity, fwd = left x up; columns (fwd, left, up) as an orthonormal right-handed basis; MediaPipe axes x right, y down, z away."""
    left = (P[11, :3] - P[12, :3]) + 0.5 * (P[23, :3] - P[24, :3]); up = np.array([0.0, -1.0, 0.0])   # up = gravity (camera assumed upright; hips are often cropped out of frame)
    left = left - up * (left @ up); left /= np.linalg.norm(left) + 1e-9
    fwd = np.cross(left, up); return np.stack([fwd, left, up], 1)


def arm_targets(P, Bm, side):
    s, e, w = SIDES[side]; R = Bm.T
    return R @ (P[e, :3] - P[s, :3]), R @ (P[w, :3] - P[s, :3]), min(P[s, 3], P[e, 3], P[w, 3])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--subject", help="x,y in 0..1 image coords of the person to follow (default: the largest person)"); ap.add_argument("--out")
    ap.add_argument("--correct", type=int, default=0, help="offline measure-and-correct iterations (0 = causal, deployable)")
    ap.add_argument("--mincut", type=float, default=1.2); ap.add_argument("--beta", type=float, default=0.04); ap.add_argument("--smooth", action="store_true", help="offline-quality preset (mincut 0.6, beta 0.02): smoother, ~170 ms filter delay instead of ~70 ms"); ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--full", action="store_true", help="also imitate legs, waist and pelvis height (needs the legs in frame)")
    ap.add_argument("--travel", action="store_true", help="EXPERIMENTAL: follow travel + turning (foot-lock root velocity, heading); implies --full. Measured unreliable, see RUN_LIVE.md")
    ap.add_argument("--lift", action="store_true", help="bone-length-constrained depth lift of the arm/shoulder/hip landmarks (replaces the estimator's depth magnitude)"); ap.add_argument("--model", choices=["lite", "heavy"], default="lite"); ap.add_argument("--ik", choices=["direction", "position"], default="direction", help="arm solver: exact bone directions (default) or the old position-target DLS"); ap.add_argument("--off", type=float, default=0.0, help="outward fist offset (m) the IK adds; 0 = exact bone directions"); ap.add_argument("--cmdscale", type=float, default=1.0); ap.add_argument("--kp", type=float, default=1.0); ap.add_argument("--ki", type=float, default=0.5); ap.add_argument("--wzdead", type=float, default=0.2); ap.add_argument("--armblend", type=float, default=0.5, help="ProtoMotions tracker: fraction of the arm target taken from our reference instead of the policy (0.5: arms 11 -> 4 deg error, no fall; 1.0 drifts/falls)"); ap.add_argument("--tracker", choices=["twist", "pm"], default="twist", help="whole-body tracker: TWIST (default) or the ProtoMotions G1 tracker (29-DoF, joint-space reference)"); ap.add_argument("--hybrid", action="store_true", help="legs = Unitree walking policy driven by velocity commands from the video; arms+waist follow the video (menagerie G1)")
    ap.add_argument("--footfix", action="store_true", help="foot-contact floor correction on the leg reference (teach/footfix.py, PBHC-style contact mask + plant soles on the floor)"); ap.add_argument("--hybrid-pose", action="store_true", help="use RTMW 2D (x,y) + MediaPipe depth for the body landmarks (rtm3d.extract_pose_hybrid; ~15%% lower arm-direction error on the Panoptic multi-view bench, ~5x slower)"); ap.add_argument("--cams", default=None, help="comma-separated synchronized videos (first = reference view); needs --calib; 3D joints are triangulated (teach/multicam.py)"); ap.add_argument("--calib", default=None, help="calibration json for --cams"); ap.add_argument("--vmax", type=float, default=0.5, help="max root speed m/s (tracker was tested to 0.5)"); ap.add_argument("--vmin", type=float, default=0.12, help="speeds below this count as standing still")
    ap.add_argument("--squat", type=float, default=FB.LIMITS["squat_m"], help="max pelvis lowering (m)"); ap.add_argument("--waist", type=float, default=None)
    a = ap.parse_args(); name = os.path.splitext(os.path.basename(a.video))[0]
    out = a.out or os.path.join(HERE, "out", name + ("_pm" if a.tracker == "pm" else "_hybrid" if a.hybrid else "_travel" if a.travel else "_fullbody" if a.full else "_imitation") + ".mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    if a.smooth: a.mincut, a.beta = 0.6, 0.02
    if a.hybrid: a.travel = True
    if a.waist is None: a.waist = 0.1 if a.hybrid else FB.LIMITS["waist_rad"]
    if a.travel: a.full = True
    subj = np.array([float(v) for v in a.subject.split(",")]) if a.subject else None
    if a.cams:
        from teach import multicam as _MC; P = _MC.extract_pose_multicam(a.cams.split(","), a.calib, a.seconds)
    elif a.hybrid_pose:
        from teach import rtm3d as _R; P = _R.extract_pose_hybrid(a.video, a.seconds, subj, os.path.join(ROOT, "models", "pose_landmarker_%s.task" % a.model))
    else: P = extract_pose(a.video, a.seconds, subj, os.path.join(ROOT, "models", "pose_landmarker_%s.task" % a.model));
    if a.lift: P = lift_depth(P)
    fps = P["fps"]; N = len(P["frames"]); dt = 1.0 / fps
    det = np.array([k is not None for k in P["kpw"]]); print("frames %d @ %.1f fps, subject found in %.0f%% of frames, pose %.0f ms/frame" % (N, fps, 100 * det.mean(), P["pose_ms"]))
    m0 = mujoco.MjModel.from_xml_path(W.XML); ik = LT.ArmIK(m0); home = {s: ik.S[s]["q0"].copy() for s in SIDES}
    d0 = mujoco.MjData(m0); d0.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_kinematics(m0, d0)
    SEG = {s: (float(np.linalg.norm(d0.xpos[ik.S[s]["el"]] - d0.xpos[ik.S[s]["sh"]])), float(np.linalg.norm(d0.xpos[ik.S[s]["wr"]] - d0.xpos[ik.S[s]["el"]]))) for s in SIDES}
    lik = FB.LegIK(m0, T) if a.full else None; dik = DirIK(m0, T); ike = {s: [] for s in SIDES}
    lfilt = {s: (OneEuro(dt, a.mincut, a.beta), OneEuro(dt, a.mincut, a.beta)) for s in SIDES}; wfilt = OneEuro(dt, 1.0, 0.02); zfilt = OneEuro(dt, 1.0, 0.02); lq = {s: [] for s in SIDES}; wq = []; zq = []; h_hist = []; legs_ok = []
    filt = {s: (OneEuro(dt, a.mincut, a.beta), OneEuro(dt, a.mincut, a.beta)) for s in SIDES}; plen = {s: 0.55 for s in SIDES}; last = {s: None for s in SIDES}
    rawd = {s: [] for s in SIDES}; filtd = {s: [] for s in SIDES}; qs = {s: [] for s in SIDES}; ideal = {s: [] for s in SIDES}; heading = []; ik_ms = []; hd_prev = 0.0; sm_head = None; vroot = []; ncontact = []; vcur = np.zeros(2); foot_prev = {'left': None, 'right': None}; foot_con = {'left': 0, 'right': 0}; vcfilt = OneEuro(dt, 0.3, 0.0); Hh, Ww = P['frames'][0].shape[:2]
    for i in range(N):
        if P["kpw"][i] is None:                      # no detection: hold the previous targets (counted in the report)
            for s in SIDES:
                if rawd[s]: rawd[s].append(rawd[s][-1]); filtd[s].append(filtd[s][-1])
                qs[s].append(qs[s][-1] if qs[s] else home[s]); ideal[s].append(ideal[s][-1] if ideal[s] else np.zeros(3))
            heading.append(heading[-1] if heading else 0.0); vroot.append(vroot[-1] if vroot else np.zeros(2)); ncontact.append(0)
            if a.full:
                for s in SIDES: lq[s].append(lq[s][-1] if lq[s] else lik.S[s]["q0"].copy())
                zq.append(zq[-1] if zq else 0.0); wq.append(wq[-1] if wq else np.zeros(3)); legs_ok.append(False)
            continue
        Wl = P["kpw"][i]; Bm = body_frame(Wl)
        f = Bm[:, 0]; h = float(np.arctan2(f[0], -f[2]))
        if sm_head is not None and abs(np.arctan2(np.sin(h - sm_head), np.cos(h - sm_head))) > 2.0: h = h + np.pi   # 180-degree front/back flips (left/right swap when seen from behind) are not real turns: take the continuous branch
        sm_head = h if sm_head is None else sm_head + 0.1 * np.arctan2(np.sin(h - sm_head), np.cos(h - sm_head)); heading.append(sm_head)
        if a.travel:    # foot-lock root velocity (WHAM/GVHMR idea): a planted foot is stationary in the world, so root velocity = -(planted foot velocity relative to the hips)
            kimg = P["kp"][i]; sp = (kimg[11, :2] + kimg[12, :2]) / 2 * (Ww, Hh); hp = (kimg[23, :2] + kimg[24, :2]) / 2 * (Ww, Hh)
            mpp = np.linalg.norm((Wl[11, :3] + Wl[12, :3]) / 2 - (Wl[23, :3] + Wl[24, :3]) / 2) / max(np.linalg.norm(sp - hp), 1.0)   # metres per pixel at the subject
            ys = {}; vr = []; ncon = 0
            for sd, (ih, it) in (("left", (29, 31)), ("right", (30, 32))):
                fr_ = (Wl[ih, :3] + Wl[it, :3]) / 2; pxy = ((kimg[ih, :2] + kimg[it, :2]) / 2) * (Ww, Hh); ys[sd] = (fr_, pxy)
            low = max(ys["left"][0][1], ys["right"][0][1])                   # y is down: the lower foot has the larger y
            for sd in ("left", "right"):
                fr_, pxy = ys[sd]
                if foot_prev[sd] is not None:
                    sp_img = np.linalg.norm(pxy - foot_prev[sd][1]) * mpp / dt; hgt = low - fr_[1]
                    con = hgt < 0.04 and min(Wl[ih_, 3] for ih_ in (29, 30, 31, 32)) > 0.3   # stance foot = the one at the floor (camera-motion independent; the image-speed test failed on tracking shots)
                    foot_con[sd] = (foot_con[sd] + 1) if con else 0
                    if foot_con[sd] >= 2: vr.append(-(fr_ - foot_prev[sd][0])[[0, 2]] / dt); ncon += 1
                foot_prev[sd] = (fr_, pxy)
            vcur = np.mean(vr, axis=0) if vr else vcur * 0.9
            vroot.append(vcfilt(vcur)); ncontact.append(ncon)
        Rw = np.eye(3)
        if a.full:
            ok = min(Wl[j_, 3] for j_ in ((11, 12, 23, 24) if a.hybrid else (23, 24, 25, 26, 27, 28))) >= 0.5
            if ok: wcmd = wfilt(FB.waist_from_torso(Wl, Bm, a.waist))
            elif wq: wcmd = wq[-1]
            else: wcmd = np.zeros(3)
            Rw = FB.waist_rot(wcmd)
        for s in SIDES:
            el, wr, vis = arm_targets(Wl, Bm, s)
            if vis < 0.5 and last[s] is not None: el, wr = last[s]              # low-confidence arm: hold
            else: last[s] = (el, wr)
            elr, wrr = Rw.T @ el, Rw.T @ wr; rawd[s].append((elr / (np.linalg.norm(elr) + 1e-9), (wrr - elr) / (np.linalg.norm(wrr - elr) + 1e-9)))   # unfiltered human bone directions (torso frame)
            el, wr = filt[s][0](el), filt[s][1](wr); el, wr = Rw.T @ el, Rw.T @ wr    # pelvis-frame arm vectors -> torso frame (the shoulders ride on the waist)
            # bone DIRECTIONS carry the pose (video arm lengths are foreshortened); rebuild the arm with the G1's own segment lengths
            u = el / (np.linalg.norm(el) + 1e-9); v = (wr - el) / (np.linalg.norm(wr - el) + 1e-9); el_t = u * SEG[s][0]; wr_t = el_t + v * SEG[s][1]
            t0 = time.perf_counter()
            if a.ik == "direction": q = dik.solve(s, u, v); ike[s].append(dik.last_err)
            else: q = ik.solve(s, el_t, wr_t, ik.len[s], max_reach=0.99, iters=16, mu=0.002, off=(a.off / 2, a.off), ew=1.0)
            ik_ms.append(1000 * (time.perf_counter() - t0))
            filtd[s].append((u, v)); qs[s].append(q.copy()); ideal[s].append(wr_t + np.array([0, LT.ARM[s]["out"] * a.off, 0.0]))   # same outward offset the IK targets (keeps the fist off the torso)
        if a.full:
            vis_legs = min(Wl[j, 3] for j in (23, 24, 25, 26, 27, 28)); ok = vis_legs >= 0.5; legs_ok.append(ok)
            if ok:
                for s in SIDES:
                    kn, an, _ = FB.leg_targets(Wl, Bm, s, lik); kn, an = lfilt[s][0](kn), lfilt[s][1](an)
                    lq[s].append(lik.solve(s, kn, an).copy())
                hl = FB.human_leg_height(Wl, Bm); h_hist.append(hl); hs = np.median(h_hist[:15]); dz = (hs - zfilt(np.array([hl]))[0]) * lik.leg_len["left"] / max(hs, 1e-3)
                zq.append(float(np.clip(dz, 0, a.squat))); wq.append(wcmd)
            else:
                for s in SIDES: lq[s].append(lq[s][-1] if lq[s] else lik.S[s]["q0"].copy())
                zq.append(zq[-1] if zq else 0.0); wq.append(wcmd)
    if a.ik == "direction":
        E_ = np.array([e for s in SIDES for e in ike[s]]); print("DIRECTION-IK residual (G1 FK vs human bone directions, torso frame): upper arm mean %.2f deg p95 %.1f | forearm mean %.2f deg p95 %.1f | frames with a bone > 5 deg off (joint limits): %.1f%%" % (E_[:, 0].mean(), np.percentile(E_[:, 0], 95), E_[:, 1].mean(), np.percentile(E_[:, 1], 95), 100 * np.mean((E_ > 5).any(1))))
    # travel: integrate dead-zoned, speed-capped velocity of the (smoothed) ground position; rotate so the initial facing is the G1's +x; yaw = heading change
    px = np.zeros(N); py = np.zeros(N); psi = np.zeros(N)
    if a.travel:
        th = lambda ph: np.arctan2(-np.cos(ph), np.sin(ph)); th0 = th(heading[min(15, N - 1)]); ph0 = heading[min(15, N - 1)]
        Rz = np.array([[np.cos(-th0), -np.sin(-th0)], [np.sin(-th0), np.cos(-th0)]]); V = np.array(vroot); pos = np.zeros(2)
        psi_u = np.unwrap([th(h_) for h_ in heading])
        for i in range(1, N):
            v = V[i]; sp_ = np.linalg.norm(v)
            if sp_ < a.vmin: v = v * 0
            elif sp_ > a.vmax: v = v * a.vmax / sp_
            pos = pos + Rz @ v * dt; px[i], py[i] = pos
            psi[i] = psi_u[i] - psi_u[0]
        print("foot contact detected in %.0f%% of frames; " % (100 * np.mean(np.array(ncontact) > 0)) + "travel: reference path length %.2f m, net displacement %.2f m, yaw range %.0f..%.0f deg" % (np.sum(np.hypot(np.diff(px), np.diff(py))), np.hypot(px[-1], py[-1]), np.degrees(psi.min()), np.degrees(psi.max())))
    rootx = np.zeros(n50 := int((LEAD + N * dt + TAIL) * 50)); rooty = np.zeros(n50); rooty_ = np.zeros(n50); yaw50 = np.zeros(n50); ycur = 0.0
    for k in range(n50):
        t = k / 50.0 - LEAD
        if a.travel and t >= 0:
            tt = min(t, (N - 1) * dt); rootx[k] = np.interp(tt, np.arange(N) * dt, px); rooty[k] = np.interp(tt, np.arange(N) * dt, py)
            ycur = ycur + np.clip(np.interp(tt, np.arange(N) * dt, psi) - ycur, -1.5 / 50, 1.5 / 50)
        elif a.travel: pass
        else: pass
        if a.travel and t < 0: ycur = 0.0
        yaw50[k] = ycur
        if a.travel and t >= 0 and False: pass
    if a.travel:   # after the clip ends keep the final pose (no drift)
        k_end = int((LEAD + N * dt) * 50); rootx[k_end:] = rootx[min(k_end, n50 - 1) - 1]; rooty[k_end:] = rooty[min(k_end, n50 - 1) - 1]
    # 50 Hz reference: stand LEAD s, then the video-driven arms (rate limited like a real servo reference), then hold
    base = np.zeros(25); base[T.BODY] = T.DEFAULT_DOF
    dof = np.tile(base, (n50, 1)); cur = {s: home[s].copy() for s in SIDES}; lcur = {s: (lik.S[s]["q0"].copy() if a.full else None) for s in SIDES}; wcur = np.zeros(3); zcur = 0.0; zr = np.full(n50, 0.793); j = 0; tv = np.arange(N) * dt; track = {s: np.zeros((n50, 3)) for s in SIDES}
    for k in range(n50):
        t = k / 50.0 - LEAD
        for s in SIDES:
            if t >= 0:
                j = min(int(t / dt), N - 1); tgt = qs[s][j]; track[s][k] = ideal[s][j]
            else: tgt = home[s]
            cur[s] = cur[s] + np.clip(tgt - cur[s], -LT.RATE, LT.RATE); dof[k, LT.ARM[s]["idx"][:4]] = cur[s]
            if a.full:
                lt = lq[s][j] if t >= 0 else lik.S[s]["q0"]; lcur[s] = lcur[s] + np.clip(lt - lcur[s], -FB.LIMITS["leg_rate"] / 50, FB.LIMITS["leg_rate"] / 50)
                dof[k, FB.LEG_IDX[s][:4]] = lcur[s]; dof[k, FB.LEG_IDX[s][4:]] = FB.flat_foot(lcur[s])
        if a.full:
            wt = wq[j] if t >= 0 else np.zeros(3); wcur = wcur + np.clip(wt - wcur, -0.06, 0.06); dof[k, FB.WAIST] = wcur
            zt = zq[j] if t >= 0 else 0.0; zcur = zcur + np.clip(zt - zcur, -FB.LIMITS["z_rate"] / 50, FB.LIMITS["z_rate"] / 50); zr[k] = 0.793 - zcur
    mot = dict(fps=50, root_pos=np.stack([rootx, rooty, zr], 1), root_rot=np.stack([np.zeros(n50), np.zeros(n50), np.sin(yaw50 / 2), np.cos(yaw50 / 2)], 1), dof_pos=dof, local_body_pos=np.zeros((n50, 1, 3)), link_body_list=["pelvis"])
    dur = n50 / 50.0; win = (LEAD, LEAD + N * dt)
    # whole-body physics; collect G1 frames + arm lines (pelvis frame)
    pel = m0.body("pelvis").id; tor = m0.body("torso_link").id; ids = {s: tuple(m0.body(f"{s}_{n}").id for n in ("shoulder_pitch_link", "elbow_link", "wrist_roll_link")) for s in SIDES}
    R = {}; rec = []
    actq = []; pelpath = []
    def hook(k, t, m, d):
        actq.append(d.qpos[7:].copy()); pelpath.append((d.xpos[pel][0], d.xpos[pel][1], T.quat_to_rpy(d.sensor('orientation').data)[2]))
        if k % 2 and k != 0: return
        if a.no_render:
            Rm = d.xmat[tor].reshape(3, 3).T; gap = {}
            for s_, (sb, eb, wb) in ids.items():
                w_ = Rm @ (d.xpos[wb] - d.xpos[sb]); kk = int(round(t * 50)) - 1
                if t >= LEAD and 0 <= kk < n50: gap[s_] = float(np.linalg.norm(w_ - track[s_][kk]))
            rec.append((t, None, gap)); return
        if "r" not in R: m.vis.global_.offheight = PH; m.vis.global_.offwidth = 480; R["r"] = mujoco.Renderer(m, PH, 480); R["c"] = mujoco.MjvCamera(); R["c"].elevation, R["c"].distance = -8, 2.3
        j = int(np.clip((t - LEAD) / dt, 0, N - 1)); R["c"].azimuth = (180 - np.degrees(heading[min(15, N - 1)])) if a.travel else (180 - np.degrees(heading[j])); R["c"].lookat[:] = [d.xpos[pel][0] + (0 if a.travel else 0.15), d.xpos[pel][1], 0.85]; R["c"].distance = 3.2 if a.travel else 2.3
        R["r"].update_scene(d, camera=R["c"]); img = cv2.cvtColor(R["r"].render(), cv2.COLOR_RGB2BGR).copy()
        Rm = d.xmat[tor].reshape(3, 3).T; gap = {}   # torso frame: the arm targets are expressed there
        for s, (sb, eb, wb) in ids.items():
            w_ = Rm @ (d.xpos[wb] - d.xpos[sb]); kk = int(round(t * 50)) - 1
            if t >= LEAD and 0 <= kk < n50: gap[s] = float(np.linalg.norm(w_ - track[s][kk]))
        rec.append((t, img, gap))
    if a.tracker == "pm":
        from teach import pm_tracker as PM
        d29 = PM.to29(dof, int(LEAD * 50)); az0 = 180 - np.degrees(heading[min(15, N - 1)])
        if a.footfix:
            from teach import footfix as FF; d29, finfo = FF.FootFix(PM.PMTracker().m).correct(d29); print('FOOTFIX:', FF.summary(finfo))
        if os.environ.get('PM_DUMP'): np.save(os.environ['PM_DUMP'], d29)
        res = PM.run_video(d29, LEAD, track, render=None if a.no_render else (480, PH), cam=lambda k, t, xy: (az0, 2.6), arm_override=(0, 0, a.armblend))
        fell = res["fell"]; gaps = res["gaps"]; rec = res["rec"]; r = dict(fell=fell, tilt_deg=float(res["tilt_deg"].max()))
        tt = np.arange(len(res["dirs"]["left"])) * 0.02 - LEAD; sel = tt >= 1.5; ang = lambda A, B: np.degrees(np.arccos(np.clip(np.sum(A * B, -1), -1, 1)))
        print("ARM DIRECTION ERROR vs the human (deg, upper arm / forearm), G1 vs the human pose delayed by lag:")
        for src, name in ((rawd, "raw human pose"), (filtd, "filtered human pose")):
            for lag_ms in (0, 100, 200):
                es = []
                for s in SIDES:
                    off = N - len(src[s]); ix = lambda t_: min(max(int(round((t_ - lag_ms / 1000.0) / dt)) - off, 0), len(src[s]) - 1)
                    H_ = np.array([[src[s][ix(t_)][0], src[s][ix(t_)][1]] for t_ in tt]); es.append(np.stack([ang(H_[sel, 0], res["dirs"][s][sel, 0]), ang(H_[sel, 1], res["dirs"][s][sel, 1])], 1))
                e_ = np.concatenate(es).mean(0); print("   %-20s delayed %3d ms: %.1f / %.1f" % (name, lag_ms, e_[0], e_[1]))
        AQ = res["actual"]; RQ = d29[:len(AQ)]; sl = slice(int(LEAD * 50) + 60, len(AQ)); legs = list(range(0, 12)); arms = list(range(15, 20)) + list(range(22, 27))
        print("ProtoMotions tracker: fell=%s | max tilt %.1f deg | joint tracking error legs %.1f deg, arms %.1f deg, waist %.1f deg | pelvis drift %.2f m" % (
            fell, res["tilt_deg"].max(), np.degrees(np.abs(AQ[sl][:, legs] - RQ[sl][:, legs]).mean()), np.degrees(np.abs(AQ[sl][:, arms] - RQ[sl][:, arms]).mean()), np.degrees(np.abs(AQ[sl][:, 12:15] - RQ[sl][:, 12:15]).mean()), np.linalg.norm(res["pelvis"][-1, :2] - res["pelvis"][0, :2])))
        metrics = dict()
        if a.no_render: return
    elif a.hybrid:
        from teach import hybrid as HY
        th_ = lambda ph: np.arctan2(-np.cos(ph), np.sin(ph)); hd = np.array(heading); thu = np.unwrap(th_(hd)); fvec = np.stack([np.sin(hd), -np.cos(hd)], 1); lvec = np.stack([-fvec[:, 1], fvec[:, 0]], 1)
        Vc = np.array(vroot); vf = np.sum(Vc * fvec, 1); vl = np.sum(Vc * lvec, 1); wzf = OneEuro(dt, 0.5, 0.0); wz = np.array([wzf(np.array([w_]))[0] for w_ in np.gradient(thu, dt)])
        sp_ = np.hypot(vf, vl); mv = sp_ > a.vmin; vf = np.where(mv, np.clip(vf, -0.3, a.vmax), 0.0); vl = np.where(mv, np.clip(vl, -0.3, 0.3), 0.0); wz = np.where(np.abs(wz) > a.wzdead, np.clip(wz, -0.8, 0.8), 0.0); vf, vl, wz = vf * a.cmdscale, vl * a.cmdscale, wz * a.cmdscale
        cmdv = np.stack([vf, vl, wz], 1); tt50 = np.arange(n50) / 50.0 - LEAD; tvid = np.arange(N) * dt
        cmd50 = np.stack([np.interp(np.clip(tt50, 0, tvid[-1]), tvid, cmdv[:, c]) for c in range(3)], 1); cmd50[tt50 < 0] = 0
        for k in range(1, n50): cmd50[k] = cmd50[k - 1] + np.clip(cmd50[k] - cmd50[k - 1], -1.0 / 50, 1.0 / 50)   # accel limit 1 m/s^2 (rad/s^2 for yaw)
        az0 = 180 - np.degrees(heading[min(15, N - 1)])
        res = HY.run(dof, cmd50, LEAD, track, render=None if a.no_render else (480, PH), cam=lambda k, t, xy: (az0, 2.5), kp=a.kp, ki=a.ki)
        if os.environ.get("HYB_DEBUG"): print("LAST 8s tilt:", " ".join("%.0f" % v for v in res["tilt"][-400::20]), "\nwaist pitch/roll/yaw cmd deg at fall:", np.round(np.degrees(dof[len(res["tilt"]) - 1, [14, 13, 12]]), 0), "pelvis z:", np.round(res["pel"][-400::40, 3], 2))
        fell = res["fell"]; gaps = res["gaps"]; rec = res["rec"]; r = dict(fell=fell, tilt_deg=res["tilt_deg"])
        V50 = res["vel"][: len(cmd50)]; kk = slice(int(LEAD * 50), len(V50)); ce = np.abs(V50[kk] - cmd50[: len(V50)][kk]).mean(0)
        path = np.sum(np.linalg.norm(np.diff(res["pel"][kk, :2], axis=0), axis=1))
        print("hybrid: commanded vx/vy/wz mean |cmd| %.2f/%.2f/%.2f, achieved-vs-command mean error %.2f m/s, %.2f m/s, %.2f rad/s | G1 walked %.1f m, net %.1f m; commands active %.0f%% of the time" % (
            np.abs(cmd50[kk, 0]).mean(), np.abs(cmd50[kk, 1]).mean(), np.abs(cmd50[kk, 2]).mean(), ce[0], ce[1], ce[2], path, np.linalg.norm(res["pel"][-1, :2] - res["pel"][kk.start, :2]), 100 * np.mean(np.abs(cmd50[kk]).sum(1) > 0.01)))
        ang = lambda A, B: np.degrees(np.arccos(np.clip(np.sum(A * B, -1), -1, 1)))
        tt = np.arange(len(res["dirs"]["left"])) * 0.02 - LEAD; sel = tt >= 0.5; errs = {}
        for src, name in ((rawd, "raw human pose"), (filtd, "filtered human pose")):
            for lag_ms in (0, 100, 200, 300):
                es = []
                for s in SIDES:
                    off = N - len(src[s]); ix = lambda t_: min(max(int(round((t_ - lag_ms / 1000.0) / dt)) - off, 0), len(src[s]) - 1)
                    H_ = np.array([[src[s][ix(t_)][0], src[s][ix(t_)][1]] for t_ in tt])
                    es.append(np.stack([ang(H_[sel, 0], res["dirs"][s][sel, 0]), ang(H_[sel, 1], res["dirs"][s][sel, 1])], 1))
                errs[(name, lag_ms)] = np.concatenate(es).mean(0)
        print("ARM DIRECTION ERROR vs the human (deg, upper arm / forearm), G1 compared with the human pose delayed by lag:")
        for (name, lag_ms), e_ in errs.items(): print("   %-20s human delayed %3d ms: %.1f / %.1f" % (name, lag_ms, e_[0], e_[1]))
        sm_ = lambda X: np.stack([np.convolve(X[:, c], np.ones(50) / 50, mode="same") for c in range(3)], 1)
        cc = [float(np.corrcoef(sm_(cmd50[kk])[:, c], sm_(V50[kk])[:, c])[0, 1]) if np.std(cmd50[kk][:, c]) > 1e-6 else float("nan") for c in range(3)]
        print("command-following (corr of 1 s smoothed commanded vs achieved): vx %.2f vy %.2f yaw-rate %.2f" % tuple(cc))
        print("physics: fell=%s max tilt %.1f deg | wrist vs the IK target: median %.1f cm, p95 %.1f cm, %.0f%% of frames within 6 cm" % (fell, r["tilt_deg"], 100 * np.median(gaps), 100 * np.percentile(gaps, 95), 100 * np.mean(gaps < 0.06)))
        metrics = dict(); 
        if a.no_render: return
    else:
        r = W.rollout(mot, "left", dur, win, gravcomp=True, hook=hook)
        gaps = np.array([g[s] for _, _, g in rec for s in g]); fell = r["fell"]
    if not (a.hybrid or a.tracker == "pm"):
        if a.full: print("full body: legs visible in %.0f%% of frames, max pelvis lowering %.1f cm, max waist %.1f deg" % (100 * np.mean(legs_ok), 100 * max(zq), np.degrees(np.abs(np.array(wq)).max())))
        print("physics: fell=%s max tilt %.1f deg | G1 wrist vs the IK target (human bone directions on G1 segment lengths): median %.1f cm, p95 %.1f cm, %.0f%% of frames within 6 cm" % (fell, r["tilt_deg"], 100 * np.median(gaps), 100 * np.percentile(gaps, 95), 100 * np.mean(gaps < 0.06)))
        print("compute: pose %.0f ms/frame, IK %.2f ms/arm-frame (causal One-Euro filter, no look-ahead; both well inside the 33 ms video frame budget)" % (P["pose_ms"], np.mean(ik_ms)))
        if a.travel:
            PP = np.array(pelpath); tl_ = int(LEAD * 50); ref = np.stack([rootx, rooty], 1)[:len(PP)]; act = PP[:, :2] - PP[tl_ - 1, :2]
            e = np.linalg.norm(act[tl_:] - ref[tl_:], axis=1); ya = np.unwrap(PP[:, 2]) - PP[tl_ - 1, 2]; ye = np.degrees(np.abs(ya[tl_:] - yaw50[:len(PP)][tl_:]))
            print("travel tracking: G1 pelvis path vs reference: mean %.2f m, max %.2f m, final %.2f m | actual path length %.2f m | yaw error mean %.0f deg, max %.0f deg" % (e.mean(), e.max(), e[-1], np.sum(np.linalg.norm(np.diff(act[tl_:], axis=0), axis=1)), ye.mean(), ye.max()))
        AQ = np.array(actq); RQ = dof[:len(AQ)]; tl = int(LEAD * 50); sl = slice(tl, len(AQ))
        jerk = lambda X: float(np.sqrt(np.mean(np.diff(X[sl], 3, axis=0) ** 2)) * 50 ** 3)
        legs = FB.LEG_IDX["left"][:4] + FB.LEG_IDX["right"][:4]; arms = LT.ARM["left"]["idx"][:4] + LT.ARM["right"]["idx"][:4]
        # lag between reference and actual (best shift of the actual arm joints onto the reference, in ms)
        lagbest = min(range(0, 16), key=lambda L_: np.mean((AQ[tl + L_:, arms] - RQ[tl:len(AQ) - L_, arms]) ** 2))
        metrics = dict(arm_track_deg=float(np.degrees(np.mean(np.abs(AQ[sl][:, arms] - RQ[sl][:, arms])))), leg_track_deg=float(np.degrees(np.mean(np.abs(AQ[sl][:, legs] - RQ[sl][:, legs])))),
                       ref_jerk=jerk(RQ[:, arms + legs]), actual_jerk=jerk(AQ[:, arms + legs]), lag_ms=20 * lagbest)
        print("tracking: arms %.1f deg, legs %.1f deg mean abs error | RMS jerk reference %.0f / actual %.0f rad/s^3 | tracker lag %d ms" % (metrics["arm_track_deg"], metrics["leg_track_deg"], metrics["ref_jerk"], metrics["actual_jerk"], metrics["lag_ms"]))
        if a.no_render:
            json.dump(dict(gap_median_m=float(np.median(gaps)), within_6cm=float(np.mean(gaps < 0.06)), fell=fell, tilt_deg=r["tilt_deg"], **metrics), open(out.replace(".mp4", "_metrics.json"), "w")); return
    # side-by-side
    H, Wd = P["frames"][0].shape[:2]; vw_ = int(Wd * PH / H); tmp = out.replace(".mp4", "_raw.mp4"); vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (vw_ + 480, PH))
    EDGES = [(11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16)]
    for t, img, gap in rec:
        j = int(np.clip((t - LEAD) / dt, 0, N - 1)); fr = P["frames"][j].copy(); k_ = P["kp"][j]
        if k_ is not None:
            hh, ww = fr.shape[:2]; pt = lambda i: (int(k_[i, 0] * ww), int(k_[i, 1] * hh))
            for u, v in EDGES: cv2.line(fr, pt(u), pt(v), ORANGE if (u, v) in [(11, 13), (13, 15), (12, 14), (14, 16)] else BLUE, 3, cv2.LINE_AA)
            for i in (11, 12, 13, 14, 15, 16, 23, 24): cv2.circle(fr, pt(i), 5, WHITE, -1, cv2.LINE_AA)
        fr = cv2.resize(fr, (vw_, PH)); cv2.rectangle(fr, (0, 0), (vw_, 34), (28, 28, 28), -1)
        cv2.putText(fr, "INPUT VIDEO: subject + pose joints", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (480, 34), (28, 28, 28), -1)
        cv2.putText(img, "G1 hybrid: policy walks, arms follow" if a.hybrid else "G1 (physics): same pose, any camera view", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        if gap: cv2.putText(img, "wrist gap L %.0f cm  R %.0f cm" % (100 * gap.get("left", 0), 100 * gap.get("right", 0)), (10, PH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN if max(gap.values()) < 0.06 else WHITE, 1, cv2.LINE_AA)
        vw.write(np.hstack([fr, img]))
    vw.release(); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", out], check=True); os.remove(tmp)
    json.dump(dict(video=a.video, frames=N, fps=fps, detected=float(det.mean()), fell=fell, tilt_deg=r["tilt_deg"], gap_median_m=float(np.median(gaps)), gap_p95_m=float(np.percentile(gaps, 95)),
                   within_6cm=float(np.mean(gaps < 0.06)), **metrics, pose_ms=P["pose_ms"], ik_ms=float(np.mean(ik_ms))), open(out.replace(".mp4", ".json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

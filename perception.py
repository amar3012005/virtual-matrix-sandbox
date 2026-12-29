#!/usr/bin/env python3
"""Webcam perception: MediaPipe Pose (open source, Google) -> body features -> intent.

Frames stay in RAM. Only keypoint features and timestamps are kept or logged.
Intents (what the person is doing in front of the camera):
  STRIKE   fast hand extension toward the camera (punch)
  WAVE     hand above shoulder oscillating sideways
  APPROACH whole body getting closer quickly (shoulder width growing)
  GUARD    both hands raised near the face and held
  IDLE     none of the above
"""
import collections
import time

import numpy as np

# MediaPipe Pose landmark indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 11, 12, 13, 14, 15, 16, 23, 24


class Perception:
    def __init__(self, model_path, cam=0, width=640, height=480):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self.cv2, self.mp = cv2, mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self.cap = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError("cannot open camera %s (check macOS camera permission for the terminal)" % cam)
        self.t_ns0 = time.monotonic_ns()

    def read(self):
        """Grab a frame, run pose. Returns dict or None. 't_grab' is monotonic seconds at capture."""
        ok = self.cap.grab()
        t_grab = time.monotonic_ns()
        if not ok:
            return None
        ok, frame = self.cap.retrieve()
        if not ok:
            return None
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((t_grab - self.t_ns0) / 1e6)
        res = self.lm.detect_for_video(img, ts_ms)
        t_pose = time.monotonic_ns()
        if not res.pose_landmarks:
            return {"t_grab": t_grab / 1e9, "t_pose": t_pose / 1e9, "kp": None, "kpw": None, "frame": frame}
        kp = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]], dtype=float)
        kpw = np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_world_landmarks[0]], dtype=float)
        return {"t_grab": t_grab / 1e9, "t_pose": t_pose / 1e9, "kp": kp, "kpw": kpw, "frame": frame}

    def close(self):
        self.cap.release()


class IntentDetector:
    """Rule-based, thresholds in shoulder-widths so distance to the camera does not matter much.
    Image x runs left-right of the picture, y runs down, MediaPipe z is relative depth (smaller = nearer)."""

    def __init__(self, fps=30.0):
        self.hist = collections.deque(maxlen=12)
        self.hold_until = 0.0
        self.fps = fps
        self.th = dict(strike_speed=1.6, strike_ext=0.12, wave_swings=2, approach_rate=0.6, guard_hold=0.35)
        self.guard_since = None

    @staticmethod
    def features(kp):
        sw = max(np.linalg.norm(kp[L_SH, :2] - kp[R_SH, :2]), 1e-3)
        mid = (kp[L_SH, :2] + kp[R_SH, :2]) / 2
        f = {"sw": sw, "wr_xy": {"L": kp[L_WR, :2].copy(), "R": kp[R_WR, :2].copy()}}
        for side, sh, el, wr in (("L", L_SH, L_EL, L_WR), ("R", R_SH, R_EL, R_WR)):
            v = kp[wr, :3] - kp[sh, :3]
            f[side + "_reach"] = np.linalg.norm(v) / sw  # wrist-to-shoulder distance in shoulder widths
            f[side + "_up"] = (kp[sh, 1] - kp[wr, 1]) / sw  # >0 wrist above shoulder
            f[side + "_x"] = (kp[wr, 0] - mid[0]) / sw
            f[side + "_vis"] = min(kp[wr, 3], kp[el, 3])
            # elbow angle
            a, b = kp[sh, :3] - kp[el, :3], kp[wr, :3] - kp[el, :3]
            c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            f[side + "_elbow"] = float(np.degrees(np.arccos(np.clip(c, -1, 1))))
            f[side + "_face"] = np.linalg.norm(kp[wr, :2] - kp[NOSE, :2]) / sw
        return f

    def update(self, t, kp, kpw=None):
        """Feed one frame. Returns (intent, info). Call with kp=None when no person is seen."""
        if kp is None or min(kp[L_SH, 3], kp[R_SH, 3]) < 0.5:
            self.hist.clear()
            return "NONE", {}
        f = self.features(kp)
        if kpw is not None:  # metric (metres, hip-centred) depth cue: wrist forward of its shoulder, towards the camera
            for side, sh, wr in (("L", L_SH, L_WR), ("R", R_SH, R_WR)):
                f[side + "_fwd"] = float(kpw[sh, 2] - kpw[wr, 2])
        self.hist.append((t, f))
        info = {"sw": round(f["sw"], 3)}
        if len(self.hist) < 4:
            return "IDLE", info
        t0, f0 = self.hist[-4]
        dt = max(t - t0, 1e-3)
        # STRIKE: wrist-to-shoulder distance growing fast AND elbow opening AND hand at/above chest
        best = 0.0
        info["max_speed"] = 0.0
        info["max_ext"] = 0.0
        for s in ("L", "R"):
            if f[s + "_vis"] < 0.6 or f0[s + "_vis"] < 0.6:  # hand must be clearly in frame at both ends
                continue
            speed = (f[s + "_reach"] - f0[s + "_reach"]) / dt
            d_el = (f[s + "_elbow"] - f0[s + "_elbow"]) / dt
            ext = f[s + "_reach"] - f0[s + "_reach"]
            info["max_speed"] = round(max(info["max_speed"], speed), 2)
            info["max_ext"] = round(max(info["max_ext"], ext), 2)
            if speed > 15:  # landmark jitter, not a human arm
                continue
            if kpw is not None and (s + "_fwd") in f and (s + "_fwd") in f0:
                fs = (f[s + "_fwd"] - f0[s + "_fwd"]) / dt  # m/s toward the camera, from world landmarks
                info["fwd_speed_" + s] = round(fs, 2)
                if fs > 1.6 and f[s + "_fwd"] > 0.22 and fs < 12:
                    best = max(best, fs); info["strike_side"] = s; info["strike_speed"] = round(fs, 2)
                    continue
            # a punch toward the camera needs the hand clearly in FRONT of its shoulder (world depth); without that, fast
            # sideways/vertical arm motion (waving, reaching, gesturing) must not count as a strike
            fwd_ok = (kpw is None) or (f.get(s + "_fwd", 0.0) > 0.18)
            if fwd_ok and speed > self.th["strike_speed"] and ext > self.th["strike_ext"] and d_el > 60:
                best = max(best, speed)
                info["strike_side"] = s
                info["strike_speed"] = round(speed, 2)
        if best and t >= self.hold_until:
            self.hold_until = t + 0.6
            return "STRIKE", info
        # APPROACH: shoulder width (apparent size) growing fast
        rate = (f["sw"] - f0["sw"]) / dt / max(f0["sw"], 1e-3)
        info["approach_rate"] = round(rate, 2)
        if rate > self.th["approach_rate"] and t >= self.hold_until:
            self.hold_until = t + 0.6
            return "APPROACH", info
        # WAVE: a wrist above its shoulder whose horizontal position reverses direction a few times
        if len(self.hist) >= 10:
            for s in ("L", "R"):
                xs = np.array([h[1][s + "_x"] for h in self.hist])
                ups = np.array([h[1][s + "_up"] for h in self.hist])
                if ups.min() > 0.3:
                    dx = np.diff(xs)
                    flips = int(np.sum((np.sign(dx[1:]) * np.sign(dx[:-1]) < 0) & (np.abs(dx[1:]) > 0.02)))
                    if flips >= self.th["wave_swings"] and np.ptp(xs) > 0.25:
                        info["wave_side"] = s
                        return "WAVE", info
        # GUARD: both wrists near the face
        if f["L_face"] < 0.9 and f["R_face"] < 0.9 and f["L_vis"] > 0.4 and f["R_vis"] > 0.4:
            self.guard_since = self.guard_since or t
            if t - self.guard_since > self.th["guard_hold"]:
                return "GUARD", info
        else:
            self.guard_since = None
        return "IDLE", info

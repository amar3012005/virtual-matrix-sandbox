#!/usr/bin/env python3
"""Guided labelled-data recorder for the webcam strike/wave detector.

  .venv/bin/python record_labeled.py                 # real webcam (run in your OWN terminal)
  .venv/bin/python record_labeled.py --rounds 2      # whole plan twice (default 2 -> 12 jabs per session)
  .venv/bin/python record_labeled.py --dry-run       # synthetic keypoints, no camera, no waiting

Stores NO video. Per segment one compressed .npz in recordings/ with:
  t        (N,)      seconds since segment start (camera capture clock, monotonic)
  kp       (N,7,4)   image keypoints x,y,z,visibility for MediaPipe indices KP_IDX
  kpw      (N,7,4)   world keypoints (metres, hip-centred) x,y,z,visibility, same indices
  valid    (N,)      False where no person/pose was found (kp, kpw are zeros there)
  impacts  (M,)      seconds since segment start of each Enter press (fist fully extended)
  label, session, seg_index, round, planned_s, synthetic, kp_idx, schema

While a JAB / CROSS segment runs, press Enter at the instant the fist is fully extended.
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "pose_landmarker_lite.task")
KP_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, L/R shoulder, L/R elbow, L/R wrist (MediaPipe Pose)
SCHEMA = 1

# (label, seconds, number of cues, instruction)
PLAN = [
    ("STILL", 6.0, 0, "STAND STILL, arms relaxed"),
    ("WAVE", 6.0, 0, "WAVE your hand above your shoulder, side to side"),
    ("JAB", 10.0, 6, "JAB toward the camera, fast; press ENTER when your fist is fully extended"),
    ("CROSS", 8.0, 4, "CROSS punch (rear hand) toward the camera; press ENTER at full extension"),
    ("LEAN_IN", 6.0, 2, "LEAN your whole body toward the camera quickly, twice"),
    ("ARMS_UP", 6.0, 0, "RAISE both arms up and hold them"),
    ("RANDOM_TALKING", 10.0, 0, "TALK and gesture naturally with your hands (no punches)"),
]
IMPACT_LABELS = ("JAB", "CROSS")


# ---------------------------------------------------------------------------------------------------
# synthetic keypoints (used by --dry-run and by test_tuner.py)
# ---------------------------------------------------------------------------------------------------
def _mj(x):
    x = np.clip(x, 0.0, 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def default_synth_params(rng):
    return dict(noise_w=0.003, noise_i=0.0008, jab_amp=(0.45, 0.70), jab_ext_s=(0.12, 0.30),
                gesture_amp=(0.20, 0.40), gesture_dur=(0.30, 0.60), gesture_rate=0.5,
                dropout=0.01, enter_lag=(0.10, 0.30))


def _arm_series(label, t, rng, P, duration, n_cues):
    """Return world offsets for the right wrist/elbow (z toward camera is negative), plus lean scale and cue times."""
    n = len(t)
    zr = np.zeros(n)  # forward extension of right wrist (m, positive = toward camera)
    zl = np.zeros(n)
    lean = np.ones(n)
    cues, ends = [], []
    if label in ("JAB", "CROSS"):
        gap = (duration - 1.0) / max(n_cues, 1)
        for i in range(n_cues):
            s0 = 0.6 + i * gap + rng.uniform(-0.1, 0.1)
            ext = rng.uniform(*P["jab_ext_s"])
            amp = rng.uniform(*P["jab_amp"])
            x = (t - s0) / ext
            prof = np.where(x < 1, _mj(x), np.where(x < 1.4, 1.0, 1 - _mj((x - 1.4) / 2.0)))
            prof = np.where(x < 0, 0, prof)
            zr[:] = np.maximum(zr, amp * prof)
            cues.append(s0 + ext)
    elif label == "RANDOM_TALKING":
        k = int(rng.poisson(P["gesture_rate"] * duration))
        for _ in range(k):
            s0 = rng.uniform(0.3, duration - 1.0)
            dur = rng.uniform(*P["gesture_dur"])
            amp = rng.uniform(*P["gesture_amp"])
            x = (t - s0) / dur
            prof = np.where((x >= 0) & (x < 1), np.sin(np.pi * np.clip(x, 0, 1)), 0.0)
            tgt = zr if rng.random() < 0.5 else zl
            tgt[:] = np.maximum(tgt, amp * prof)
    elif label == "LEAN_IN":
        for c in (1.2, 3.6):
            x = (t - c) / 0.4
            lean = lean + 0.45 * np.where(x < 0, 0, np.where(x < 1, _mj(x), np.where(x < 2, 1.0, 1 - _mj((x - 2) / 1.0))))
    return zr, zl, lean, cues


def synth_segment(label, duration, rng, fps=30.0, n_cues=0, P=None):
    """Synthetic upper-body keypoints for one labelled segment. Returns dict like a recorded segment."""
    P = P or default_synth_params(rng)
    n = int(duration * fps)
    t = np.arange(n) / fps
    zr, zl, lean, cues = _arm_series(label, t, rng, P, duration, n_cues)
    # world coordinates (MediaPipe world: y down, z toward camera is negative)
    W = np.zeros((n, 7, 4)); W[:, :, 3] = 0.99
    W[:, 0, :3] = [0.0, -0.62, 0.0]
    W[:, 1, :3] = [0.18, -0.45, 0.0]; W[:, 2, :3] = [-0.18, -0.45, 0.0]
    W[:, 3, :3] = [0.24, -0.20, 0.0]; W[:, 4, :3] = [-0.24, -0.20, 0.0]
    W[:, 5, :3] = [0.26, 0.02, 0.0]; W[:, 6, :3] = [-0.26, 0.02, 0.0]
    if label in ("JAB", "CROSS"):  # guard stance, then extend right wrist forward
        W[:, 4, :3] = [-0.22, -0.30, 0.0]; W[:, 6, :3] = [-0.20, -0.42, 0.0]
        W[:, 6, 2] = -zr; W[:, 4, 2] = -0.3 * zr
        W[:, 5, :3] = [0.20, -0.42, 0.0]; W[:, 3, :3] = [0.22, -0.30, 0.0]
    elif label == "WAVE":
        ph = rng.uniform(0, 6.28)
        W[:, 4, :3] = [-0.30, -0.45, 0.0]
        W[:, 6, 0] = -0.30 + 0.12 * np.sin(2 * np.pi * 2.2 * t + ph); W[:, 6, 1] = -0.80; W[:, 6, 2] = 0.0
    elif label == "ARMS_UP":
        W[:, 4, :3] = [-0.28, -0.45, 0.0]; W[:, 6, :3] = [-0.26, -0.85, 0.0]
        W[:, 3, :3] = [0.28, -0.45, 0.0]; W[:, 5, :3] = [0.26, -0.85, 0.0]
    elif label == "RANDOM_TALKING":
        for col, sgn in ((5, 1), (6, -1)):
            for ax, amp in ((0, 0.08), (1, 0.08)):
                f = rng.uniform(0.4, 1.4, 2); ph = rng.uniform(0, 6.28, 2)
                W[:, col, ax] += amp * (np.sin(2 * np.pi * f[0] * t + ph[0]) + 0.5 * np.sin(2 * np.pi * f[1] * t + ph[1]))
            W[:, col, 1] -= 0.18
            W[:, col - 2, 1] -= 0.08
        W[:, 6, 2] -= zr; W[:, 5, 2] -= zl
    # image coordinates: normalised, x mirrored, scaled by lean (apparent size grows when leaning in)
    I = np.zeros((n, 7, 4)); I[:, :, 3] = 0.99
    s = 0.7 * lean[:, None]
    I[:, :, 0] = 0.5 - s * W[:, :, 0]; I[:, :, 1] = 0.55 + s * (W[:, :, 1] + 0.3); I[:, :, 2] = s * W[:, :, 2]
    I[:, :, :3] += rng.normal(0, P["noise_i"], size=(n, 7, 3))
    W[:, :, :3] += rng.normal(0, P["noise_w"], size=(n, 7, 3))  # independent of the image noise, added after projection
    I[:, :, 3] -= np.abs(rng.normal(0, 0.01, size=(n, 7)))
    valid = rng.random(n) > P["dropout"]
    I[~valid] = 0.0; W[~valid] = 0.0
    impacts = np.array([c + rng.uniform(*P["enter_lag"]) for c in cues if c < duration], dtype=float)
    return dict(t=t, kp=I, kpw=W, valid=valid, impacts=impacts)


# ---------------------------------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------------------------------
def save_segment(out_dir, session, seg_index, rnd, label, planned_s, seg, synthetic):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "%s_r%d_s%02d_%s.npz" % (session, rnd, seg_index, label))
    np.savez_compressed(
        path, t=np.asarray(seg["t"], float), kp=np.asarray(seg["kp"], np.float32), kpw=np.asarray(seg["kpw"], np.float32),
        valid=np.asarray(seg["valid"], bool), impacts=np.asarray(seg["impacts"], float), label=label, session=session,
        seg_index=seg_index, round=rnd, planned_s=planned_s, synthetic=bool(synthetic), kp_idx=np.array(KP_IDX),
        schema=SCHEMA)
    return path


# ---------------------------------------------------------------------------------------------------
# live capture
# ---------------------------------------------------------------------------------------------------
def warm_camera(cam):
    """macOS asks for camera permission only from the main thread: open once here before the worker starts."""
    import cv2
    c = cv2.VideoCapture(cam, cv2.CAP_AVFOUNDATION)
    ok = c.isOpened() and c.read()[0]
    c.release()
    print("camera warm-up:", "ok" if ok else "FAILED (allow camera for this terminal in System Settings > Privacy & Security > Camera)", flush=True)
    return ok


class LiveSource:
    """Worker thread captures + runs pose continuously into a buffer; Enter-key presses are logged by a second thread."""

    def __init__(self, cam):
        self.cam = cam
        self.lock = threading.Lock()
        self.frames = []  # (t_grab, kp7 or None, kpw7 or None)
        self.enters = []
        self.stop = threading.Event()
        self.err = None
        self.th = threading.Thread(target=self._capture, daemon=True)
        self.kt = threading.Thread(target=self._keys, daemon=True)

    def start(self):
        self.th.start(); self.kt.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15 and not self.frames and not self.err:  # wait for first frame
            time.sleep(0.05)
        if self.err or not self.frames:
            raise RuntimeError("no frames from camera: %s" % (self.err or "timeout"))

    def _capture(self):
        try:
            from perception import Perception
            p = Perception(MODEL, self.cam)
            try:
                while not self.stop.is_set():
                    r = p.read()
                    if r is None:
                        continue
                    ok = r["kp"] is not None
                    item = (r["t_grab"], r["kp"][KP_IDX].copy() if ok else None, r["kpw"][KP_IDX].copy() if ok else None)
                    with self.lock:
                        self.frames.append(item)  # frame pixels are dropped here, never stored
            finally:
                p.close()
        except Exception as e:  # noqa
            self.err = repr(e)

    def _keys(self):
        try:
            while not self.stop.is_set():
                line = sys.stdin.readline()
                if line == "":
                    return  # stdin closed / not a terminal
                with self.lock:
                    self.enters.append(time.monotonic())
        except Exception:
            return

    def collect(self, t_start, t_end):
        with self.lock:
            fr = [f for f in self.frames if t_start <= f[0] < t_end]
            en = [e - t_start for e in self.enters if t_start <= e < t_end]
            self.frames = [f for f in self.frames if f[0] >= t_end - 5]
            self.enters = [e for e in self.enters if e >= t_end]
        n = len(fr)
        t = np.array([f[0] - t_start for f in fr], float)
        kp = np.zeros((n, 7, 4)); kpw = np.zeros((n, 7, 4)); valid = np.zeros(n, bool)
        for i, f in enumerate(fr):
            if f[1] is not None:
                kp[i], kpw[i], valid[i] = f[1], f[2], True
        return dict(t=t, kp=kp, kpw=kpw, valid=valid, impacts=np.array(en, float))

    def close(self):
        self.stop.set()
        self.th.join(timeout=3)


def countdown(n, label, text):
    print("\n=== NEXT: %s ===  %s" % (label, text), flush=True)
    for k in range(n, 0, -1):
        print("   starting in %d ..." % k, flush=True)
        time.sleep(1.0)


def run_live_segment(src, label, secs, ncues, text):
    t_start = time.monotonic()
    print(">>> GO: %s (%.0fs)" % (label, secs), flush=True)
    cue_times = []
    if ncues:
        gap = (secs - 1.0) / ncues
        cue_times = [0.6 + i * gap for i in range(ncues)]
    shown = set()
    while True:
        el = time.monotonic() - t_start
        if el >= secs:
            break
        for i, c in enumerate(cue_times):
            if el >= c and i not in shown:
                shown.add(i); print("    %s %d/%d  (%.0fs left)" % (label, i + 1, ncues, secs - el), flush=True)
        if not cue_times and int(el) not in shown:
            shown.add(int(el)); print("    %s ... %d s left" % (label, round(secs - el)), flush=True)
        time.sleep(0.02)
    t_end = time.monotonic()
    seg = src.collect(t_start, t_end)
    print("    done: %d frames, %.0f%% with a pose, %d Enter presses" % (
        len(seg["t"]), 100.0 * seg["valid"].mean() if len(seg["t"]) else 0.0, len(seg["impacts"])), flush=True)
    return seg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2, help="repeat the full plan this many times in the session")
    ap.add_argument("--session", default=None, help="session id (default: timestamp)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "recordings"))
    ap.add_argument("--dry-run", action="store_true", help="synthetic keypoints, no camera, no real-time waiting")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    session = a.session or ("dry_" if a.dry_run else "s") + time.strftime("%Y%m%d_%H%M%S")
    src, rng, saved = None, np.random.default_rng(a.seed), []
    if not a.dry_run:
        if not warm_camera(a.cam):  # main thread, before any worker exists
            return 1
        src = LiveSource(a.cam)
        try:
            src.start()
        except RuntimeError as e:
            print("ERROR:", e); return 1
        print("\nSession %s: %d round(s). Segments are saved as they finish; Ctrl-C keeps what is done." % (session, a.rounds))
        print("For JAB/CROSS press ENTER the moment your fist is fully extended. Nothing but keypoints is stored.", flush=True)
    try:
        for rnd in range(a.rounds):
            for si, (label, secs, ncues, text) in enumerate(PLAN):
                if a.dry_run:
                    seg = synth_segment(label, secs, rng, n_cues=ncues)
                    if label not in IMPACT_LABELS:
                        seg["impacts"] = np.array([])
                else:
                    countdown(3, label, text)
                    seg = run_live_segment(src, label, secs, ncues, text)
                    if label not in IMPACT_LABELS:
                        seg["impacts"] = np.array([])
                path = save_segment(a.out_dir, session, si, rnd, label, secs, seg, a.dry_run)
                saved.append(path)
                if not a.dry_run:
                    print("    saved", os.path.relpath(path, HERE), flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted; keeping %d saved segments" % len(saved))
    finally:
        if src:
            src.close()
    print("session %s: %d segments in %s" % (session, len(saved), a.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

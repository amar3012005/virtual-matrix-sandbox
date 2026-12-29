"""Human motion npz (File 1) -> embodiment-agnostic skill json (File 2).

Body frame (fixed per clip, median over the clip): x = forward (direction the person faces), y = left, z = up,
origin = acting shoulder (per frame), lengths divided by human_arm_len_m (upper arm + forearm, median over the clip).
MediaPipe world axes: x image-right, y down, z smaller = nearer the camera. Left vector = left shoulder - right
shoulder (projected horizontal), up = mid-hip -> mid-shoulder, forward = left x up.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
SKILLS_DIR = HERE / "skills_db" / "human"
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 11, 12, 13, 14, 15, 16, 23, 24
SKILL_FPS = 50.0
WINDUP_PAD_S = 0.10
RECOVERY_PAD_S = 0.10


def _norm(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _body_axes(kp):
    """Fixed body-frame rotation (rows = forward, left, up expressed in MediaPipe axes) from the median pose."""
    ls, rs = np.median(kp[:, LSH, :3], axis=0), np.median(kp[:, RSH, :3], axis=0)
    lh, rh = np.median(kp[:, LHIP, :3], axis=0), np.median(kp[:, RHIP, :3], axis=0)
    up = _norm((ls + rs) / 2 - (lh + rh) / 2)
    left = ls - rs
    left = _norm(left - (left @ up) * up)
    fwd = _norm(np.cross(left, up))
    return np.stack([fwd, left, up])  # (3,3)


def _arm_series(kp, R, side):
    sh, el, wr = (LSH, LEL, LWR) if side == "left" else (RSH, REL, RWR)
    S = kp[:, sh, :3]
    return np.einsum('ij,nj->ni', R, kp[:, el, :3] - S), np.einsum('ij,nj->ni', R, kp[:, wr, :3] - S)  # (N,3) body frame, metres


def _peak_reach(E, W):
    return float(np.max(np.linalg.norm(W, axis=1)))


def _detect_window(t, W, L):
    """One strike: around the peak forward reach; start/end where reach falls to baseline + 20% of its range, plus pads."""
    reach = W[:, 0] / L
    pk = int(np.argmax(reach))
    base = float(np.percentile(reach, 10))
    thr = base + 0.2 * (reach[pk] - base)
    i0 = pk
    while i0 > 0 and reach[i0] >= thr:
        i0 -= 1
    i1 = pk
    while i1 < len(reach) - 1 and reach[i1] >= thr:
        i1 += 1
    # extend outward over wind-up / follow-through while the wrist is still moving (speed > 5% of peak), then a small pad
    sp = np.linalg.norm(np.gradient(W, t, axis=0), axis=1)
    quiet = 0.05 * sp.max()
    while i0 > 0 and sp[i0] > quiet:
        i0 -= 1
    while i1 < len(sp) - 1 and sp[i1] > quiet:
        i1 += 1
    return max(t[0], t[i0] - WINDUP_PAD_S), min(t[-1], t[i1] + RECOVERY_PAD_S)


def extract_skill(motion_npz, window=None, side="auto", name=None, save=True, out_dir=None) -> dict:
    """motion_npz: path to teach/data/motion_<name>.npz. window: (t0,t1) seconds or None (use npz windows, else detect).
    side: 'left'|'right'|'auto' (auto = arm with larger peak FORWARD reach). Returns the skill dict; saves json when save=True."""
    path = Path(motion_npz)
    z = np.load(path, allow_pickle=True)
    t = np.asarray(z["t"], float)
    kp = np.asarray(z["kpw"], float)
    fps_in = float(z["fps"])
    if len(t) < 8:
        raise ValueError("motion too short")
    # light smoothing (~0.1 s, order 2) before differentiating/resampling
    w = int(round(0.1 * fps_in)) | 1
    if w >= 5 and len(t) > w:
        kp = kp.copy()
        kp[:, :, :3] = savgol_filter(kp[:, :, :3], w, 2, axis=0)
    R = _body_axes(kp)

    wins = np.asarray(z["windows"], float).reshape(-1, 2) if "windows" in z.files else np.zeros((0, 2))
    series = {s: _arm_series(kp, R, s) for s in ("left", "right")}
    arm_len = {s: float(np.median(np.linalg.norm(series[s][0], axis=1) + np.linalg.norm(series[s][1] - series[s][0], axis=1))) for s in series}

    def reach_in(s, lo, hi):
        m = (t >= lo) & (t <= hi)
        E, W = series[s]
        return float(np.max(W[m, 0]) / arm_len[s]) if m.any() else 0.0  # forward reach (a hanging arm has distance=arm_len but x~0)

    if side == "auto":
        if window is not None:
            lo, hi = window
        elif len(wins):
            lo, hi = wins[:, 0].min(), wins[:, 1].max()
        else:
            lo, hi = t[0], t[-1]
        side = max(("left", "right"), key=lambda s: reach_in(s, lo, hi))
    E, W = series[side]
    L = arm_len[side]

    if window is None:
        if len(wins):
            k = int(np.argmax([reach_in(side, a, b) for a, b in wins]))
            window = (float(wins[k, 0]), float(wins[k, 1]))
        else:
            window = _detect_window(t, W, L)
    t0, t1 = float(window[0]), float(window[1])
    t0, t1 = max(t0, t[0]), min(t1, t[-1])
    if t1 - t0 < 0.2:
        raise ValueError("strike window too short: %.3f s" % (t1 - t0))

    tn = np.arange(t0, t1 + 1e-9, 1.0 / SKILL_FPS)
    tn = tn[tn <= t[-1]]
    fe = interp1d(t, E, axis=0, kind="cubic")
    fw = interp1d(t, W, axis=0, kind="cubic")
    er, wr = fe(tn) / L, fw(tn) / L
    speed = np.linalg.norm(np.diff(wr, axis=0), axis=1) * SKILL_FPS
    nm = name or path.stem.replace("motion_", "", 1)
    skill = {
        "name": nm, "label": "punch", "fps": int(SKILL_FPS), "duration_s": float(len(tn) / SKILL_FPS), "side": side,
        "human_arm_len_m": float(L), "elbow_rel": np.round(er, 5).tolist(), "wrist_rel": np.round(wr, 5).tolist(),
        "peak_reach_ratio": float(np.max(np.linalg.norm(wr, axis=1))),
        "peak_wrist_speed_armlens_per_s": float(speed.max()) if len(speed) else 0.0,
        "source_motion": str(path), "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "window_s": [t0, t1], "frame": "body: x fwd, y left, z up; origin acting shoulder; units human arm length",
    }
    if save:
        save_skill(skill, out_dir=out_dir)
    return skill


def save_skill(skill: dict, out_dir=None) -> Path:
    d = Path(out_dir) if out_dir else SKILLS_DIR
    d.mkdir(parents=True, exist_ok=True)
    p = d / (skill["name"] + ".json")
    p.write_text(json.dumps(skill))
    return p


def load_skill(name: str, out_dir=None) -> dict:
    d = Path(out_dir) if out_dir else SKILLS_DIR
    return json.loads((d / (name + ".json")).read_text())


def list_skills(out_dir=None) -> list:
    d = Path(out_dir) if out_dir else SKILLS_DIR
    return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

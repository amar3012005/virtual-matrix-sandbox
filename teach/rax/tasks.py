"""Tasks for the RAX-lite sandbox.  The agent reads `text` (that is TASK.md); `check` is hidden ground truth used only by the rehearsal gate, like RAX's binary task_complete.
Poses are in the pelvis frame (x forward, y left, z up)."""
import numpy as np


def _hold(mask, t):
    """longest run (s) where mask is True."""
    best = cur = 0.0
    for i in range(1, len(mask)):
        cur = cur + (t[i] - t[i - 1]) if mask[i] else 0.0; best = max(best, cur)
    return best


def check_reach(env):
    tr = env.trace; t = np.array([x["t"] for x in tr]); e = np.array([np.linalg.norm(x["rw"] - np.array([0.30, -0.20, 0.05])) for x in tr])
    held = _hold(e < 0.04, t); end_ok = (not env.fell) and tr[-1]["tilt"] < 8
    return held >= 1.0 and end_ok, dict(held_s=round(held, 2), best_err_m=round(float(e.min()), 3), fell=env.fell, final_tilt=round(tr[-1]["tilt"], 1))


def check_bow(env):
    tr = env.trace; wp = np.array([x["q"][14] for x in tr]); q_end = tr[-1]["q"]
    dev = float(np.abs(q_end[[0, 3, 6, 9, 14]] - np.array([-0.312, 0.669, -0.312, 0.669, 0.0])).max())
    return (wp.max() >= 0.45 and (not env.fell) and tr[-1]["tilt"] < 8 and dev < 0.15), dict(max_waist_pitch=round(float(wp.max()), 2), end_dev_rad=round(dev, 2), fell=env.fell)


def check_squat(env):
    tr = env.trace; t = np.array([x["t"] for x in tr]); z = np.array([x["z"] for x in tr]); held = _hold(z < 0.58, t)
    return held >= 1.0 and z[-1] > 0.72 and not env.fell, dict(low_hold_s=round(held, 2), min_z=round(float(z.min()), 3), final_z=round(float(z[-1]), 3), fell=env.fell)


def check_wave(env):
    tr = env.trace; t = np.array([x["t"] for x in tr]); rw = np.array([x["rw"] for x in tr]); high = rw[:, 2] > 0.25; held = _hold(high, t)
    sel = rw[high]; sway = float(sel[:, 1].max() - sel[:, 1].min()) if len(sel) else 0.0
    return held >= 2.0 and sway >= 0.10 and not env.fell, dict(high_s=round(held, 2), lateral_sway_m=round(sway, 3), fell=env.fell)


TASKS = {
    "reach": dict(text="Stand, reach the RIGHT wrist to 0.30 m forward, 0.20 m to the right, 0.05 m above the pelvis (pelvis frame: x forward, y left, z up) and hold it within 4 cm for 1 s, without falling, ending upright.", check=check_reach, limit_s=30),
    "bow": dict(text="Bow forward: waist pitch to at least 0.45 rad, then return to the standing pose and finish upright (hips, knees within 0.15 rad of the default stance), without falling.", check=check_bow, limit_s=30),
    "squat": dict(text="Squat so the pelvis drops below 0.58 m for at least 1 s, then stand back up to above 0.72 m without falling.", check=check_squat, limit_s=30),
    "wave": dict(text="Raise the RIGHT hand above the shoulder (wrist more than 0.25 m above the pelvis) for at least 2 s while sweeping it sideways by at least 0.10 m (a wave), without falling.", check=check_wave, limit_s=30),
}

"""The dance skill: video skeleton -> robot motion (plan, before the dance) + corrections while dancing (Live, 50 times a second).  This is the only file the coding agent edits."""
import numpy as np
from teach import salsa
from teach.arm_dirs import exact_arms


def plan(kp, kpi, fps, base, lead):
    """kp: per video frame the 33 MediaPipe points in metres (x right in the picture, y down, z away from the camera, visibility) or None; kpi: the same points in picture coordinates 0..1;
    base: (n, 29) rough joint reference at 50 Hz (waist etc.), the first `lead` rows are quiet standing.  Returns dof (n, 29) joint angles and yaw (n,) facing in rad, left turn positive, 0 = square to the camera the way the dancer starts (back or front)."""
    ref = exact_arms(base, kp, fps, smooth=9); ref, _ = salsa.legs(ref, kp, fps); n = len(ref); h = salsa.heading(kp, fps); h = h - np.pi * np.round(np.median(h[:9]) / np.pi); t = (np.arange(n) - lead) * .02
    yaw = np.interp(t, np.arange(len(h)) / fps, h); yaw[:lead] = 0; yaw[:lead + 25] *= np.clip((np.arange(lead + 25) - lead) / 25, 0, 1)
    return dict(dof=ref, yaw=yaw)


class Live:
    def __init__(self, plan): self.plan = plan

    def step(self, k, est):
        """k: 50 Hz tick.  est, all from the robot's own sensors, 20 ms late: q, dq (29 joints), quat (w x y z, filter), yaw (filter, rad), gyro (bias removed), gyro_raw (rad/s, pelvis axes, mean of the last 4 samples),
        gyro_bias (filter), vel, pos (filter, m, start = 0), contact (left, right).  Returns (yaw_shift in rad added to the asked facing, dof_shift (29,) added to the joint reference or None)."""
        return 0., None

#!/usr/bin/env python3
"""Headless physics trials: scripted fist strike vs the G1, with and without a block.
Free-base G1 (gravity on, standing on its legs' position servos), real mj_step dynamics.
A hit = the fist touches the torso/pelvis/waist. A block = the fist is stopped by an arm."""
import json
import sys

import numpy as np

from g1_defense import G1, minjerk

DT_VIEW = 0.002


def run_trial(g, trigger_at, block_time=0.15, strike_T=0.30, strike_start=0.5, aim=(0.12, 0.0, 0.42),
              start_dx=0.9, total=1.6):
    g.reset()
    guard = g.guard_targets()
    home = g.q_home.copy()
    torso0 = g.d.xpos[g.torso].copy()
    target = torso0 + np.array(aim)
    start = target + np.array([start_dx, 0.0, 0.0])
    hit = blocked = False
    first_arm = first_body = None
    tilt_max = 0.0
    n = int(total / g.m.opt.timestep)
    for _ in range(n):
        t = g.d.time
        s = minjerk(t - strike_start, strike_T) if t >= strike_start else 0.0
        g.set_fist(start + (target - start) * s)
        if trigger_at is not None and t >= trigger_at:
            k = minjerk(t - trigger_at, block_time)
            g.d.ctrl[:] = home + (guard - home) * k
        g.step()
        names = g.fist_contacts()
        if names:
            arm, body = g.classify(names)
            if arm and first_arm is None:
                first_arm = round(float(t), 3)
            if body and first_body is None:
                first_body = round(float(t), 3)
        tilt_max = max(tilt_max, g.tilt_deg())
    return {
        "trigger_at": trigger_at,
        "arm_contact_s": first_arm,
        "body_hit_s": first_body,
        "blocked": first_body is None,
        # the mocap fist is an unstoppable kinematic body, so it can push through a weak arm afterwards;
        # "intercepted" = an arm met the fist before any torso/pelvis contact
        "intercepted": first_arm is not None and (first_body is None or first_arm < first_body),
        "max_tilt_deg": round(tilt_max, 2),
        "fell": bool(g.tilt_deg() > 30 or g.d.xpos[g.pelvis][2] < 0.4),
        "arm_self_contacts_end": g.arm_self_contact(),
    }


if __name__ == "__main__":
    g = G1(pinned="--pinned" in sys.argv)
    print("torso", np.round(g.d.xpos[g.torso], 3), "pelvis", np.round(g.d.xpos[g.pelvis], 3))
    out = {"no_block": run_trial(g, None)}
    for lead in (0.0, 0.05, 0.10, 0.15, 0.25):
        # strike starts at 0.5 s and lands about 0.5+0.30 s; trigger 'lead' seconds after onset
        out["trigger_%+.2fs_after_onset" % lead] = run_trial(g, 0.5 + lead)
    print(json.dumps(out, indent=1))

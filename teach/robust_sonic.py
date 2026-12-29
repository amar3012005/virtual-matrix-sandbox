"""GEAR-SONIC (general, frozen, no training) driven through the sensing layer: noisy delayed IMU/encoders -> Mahony+InEKF -> SONIC.

RobustSonic(mode="inekf").episode(ref_hw_29dof) is robust.Robust.episode with the policy swapped (everything else - sensor model, estimator, pushes, reflex - is shared)."""
import numpy as np
from teach.robust import Robust
from teach.sonic import SonicPolicy, M2I, KP, KD
from teach.pm_tracker import DT
from teach.robust import HS, qang
from teach.predictor import DelayPredictor
from teach.live.publish import Live
import copy


class RobustSonic(SonicPolicy, Robust):
    def __init__(self, *a, predict="auto", tau_err=0.0, **k):
        """predict: 'auto' (= 'model' with the InEKF, else off) | None | 'kin' | 'model' delay compensation (teach/predictor.py); tau_err: how wrong (s) the assumed latency is, for testing"""
        # no joint-velocity low-pass: Robust's default (dq_alpha 0.4) adds about 13 ms of lag on top of the 10 ms sensing latency, and SONIC falls off a cliff between
        # 10 and 20 ms.  It made the AOC clip fall under a push (teach/aoc_trace.py).  ProtoMotions keeps the filter: its numbers were measured with it.
        k.setdefault("dq_alpha", 0.0)
        Robust.__init__(self, *a, **k); self._sonic_init()
        if predict == "auto": predict = "model" if self.mode == "inekf" else None
        self.pred = DelayPredictor(copy.deepcopy(self.m), self.fg[0] | self.fg[1], predict) if predict and self.mode != "oracle" else None   # nominal copy: later changes to self.m (the plant) do not reach it
        self.tau = max(0.0, self.latency * HS + tau_err); self.plant_gain = 1.0; self.perr = []

    def reset(self, dof0):
        Robust.reset(self, dof0); self._sonic_reset(); self.perr = []
        if self.pred: self.pred.reset()

    def _policy(self, ref_pos, ref_vel, ref_rq, k, S):
        q, dq, pq, w = S["qpos"], S["qvel"], S["pq"], S["gyro"]
        if self.pred:
            q0, dq0, pq0, w0 = (np.asarray(x, np.float64) for x in (q, dq, pq, w)); q, dq, pq, w = self.pred(self.tau, q0, dq0, pq0, w0, self.kf.v, self.cs); t = self.d
            e = lambda a, b, c, g: (np.degrees(np.sqrt(np.mean((a - t.qpos[7:]) ** 2))), np.sqrt(np.mean((b - t.qvel[6:]) ** 2)), qang(np.asarray(c), t.qpos[3:7]), np.linalg.norm(g - t.qvel[3:6]))
            self.perr.append(e(q0, dq0, pq0, w0) + e(q, dq, pq, w))      # diagnostics only: error of the delayed and of the predicted state against the truth
        tgt, kp, kd = self._sonic_act(ref_pos, ref_vel, ref_rq, k, q, dq, w, pq)
        if self.pred: self.pred.sent(tgt, kp, kd)
        return tgt, kp * self.plant_gain, kd * self.plant_gain           # plant_gain != 1: real motors weaker/stronger than the model believes (testing)

    def episode(self, dof29, push=None, fall_z=0.45, secs=None, root_quat_wxyz=None, hook=None):
        dof29 = np.asarray(dof29, np.float64); n = len(dof29) if secs is None else min(len(dof29), int(secs / DT))
        vel = np.gradient(dof29, DT, axis=0); pos, v, rq = dof29[:, M2I], vel[:, M2I], (np.tile([1.0, 0, 0, 0], (len(dof29), 1)) if root_quat_wxyz is None else root_quat_wxyz)
        self.reset(dof29[0]); self.t_push = push; tilt = []; z = []; fell = None; pel = []
        live = Live("g1", getattr(self, "live_label", "G1 motion test%s, seed %s" % (" with push" if push else "", self.seed)), self.m.nq)   # for the viewer only
        for k in range(n):
            self.step(pos, v, rq, k); d = self.d
            if hook: hook(k, k * DT, self.m, d)
            Rb = d.xmat[self.pelvis].reshape(3, 3)
            tilt.append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))); z.append(d.xpos[self.pelvis][2]); pel.append(d.xpos[self.pelvis].copy())
            if k % 2 == 0: live.add(k * DT, d.qpos, 0, z[-1] < fall_z or tilt[-1] > 60)
            if fell is None and (z[-1] < fall_z or tilt[-1] > 60): fell = round(k * DT, 2); break
        return dict(fell=fell, tilt=np.array(tilt), z=np.array(z), pelvis=np.array(pel), log=self.log)

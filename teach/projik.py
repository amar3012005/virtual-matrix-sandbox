"""View-aware arm fitting (analysis by synthesis): fit the G1's own 4 arm joints so that the PROJECTION of its arm (shoulder->elbow->wrist) into the image
matches the detected 2D joints, with the camera view modelled explicitly (body frame in camera coordinates).  Foreshortening is therefore explained by the
kinematics (fixed bone lengths, joint limits, hinge elbow) instead of treating image-plane relative distances as true 3D distances.  Depth sign comes from
the kinematic prior + temporal continuity (+ a weak pull toward the estimator's depth)."""
import numpy as np
from scipy.optimize import least_squares


class ProjIK:
    def __init__(self, dik, T):
        self.dik = dik; self.last = {}
        import mujoco
        m, d = dik.m, dik.d; self.seg = {}
        for s, S in dik.S.items():
            d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_kinematics(m, d)
            self.seg[s] = (float(np.linalg.norm(d.xpos[S["el"]] - d.xpos[S["sh"]])), float(np.linalg.norm(d.xpos[S["wr"]] - d.xpos[S["el"]])))
        self.mj = mujoco

    def fk(self, s, q):
        S, m, d = self.dik.S[s], self.dik.m, self.dik.d
        d.qpos[S["qadr"]] = q; self.mj.mj_kinematics(m, d)
        return d.xpos[S["el"]] - d.xpos[S["sh"]], d.xpos[S["wr"]] - d.xpos[S["sh"]]

    def solve(self, s, B, e2, w2, ratio, depth_prior=None, wd=0.15, ws=0.02):
        """B: body frame (columns fwd,left,up) in camera coords (x right, y down, z away); e2/w2: 2D elbow/wrist offsets from the shoulder in HUMAN metres
        (image x right, y down); ratio: G1 arm length / human arm length. depth_prior: optional (elbow_z, wrist_z) camera depth offsets (human metres)."""
        S = self.dik.S[s]; q0 = self.last.get(s, S["q"]).copy(); tw = np.array(e2) * ratio; tt = np.array(w2) * ratio
        def res(q):
            el, wr = self.fk(s, q); ec, wc = B @ el, B @ wr
            r = [ec[0] - tw[0], ec[1] - tw[1], wc[0] - tt[0], wc[1] - tt[1]]
            if depth_prior is not None: r += [wd * (ec[2] - depth_prior[0] * ratio), wd * (wc[2] - depth_prior[1] * ratio)]
            return np.array(r + list(ws * (q - q0)))
        best = None
        for start in (q0, S["q0"], np.clip(q0 + np.array([0.6, 0, 0, 0]), S["lo"], S["hi"]), np.clip(q0 - np.array([0.6, 0, 0, 0]), S["lo"], S["hi"])):
            sol = least_squares(res, np.clip(start, S["lo"], S["hi"]), bounds=(S["lo"], S["hi"]), max_nfev=40)
            if best is None or sol.cost < best.cost: best = sol
        self.last[s] = best.x; S["q"] = best.x; return best.x

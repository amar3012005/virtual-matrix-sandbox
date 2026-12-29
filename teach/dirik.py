"""Bone-direction arm solver: find the 4 arm joints (shoulder pitch/roll/yaw + elbow) whose FK makes the G1's upper-arm and forearm point
exactly where the human's do (unit directions in the torso frame).  No position targets, no segment-length mismatch, no outward offset and
no pull toward a default pose -- only the two bone directions, solved by damped Gauss-Newton from the previous frame (continuity), restarting
from a few seeds when the residual stays large.  The elbow is a hinge, so the elbow angle is the angle between the two bones.
"""
import numpy as np, mujoco


class DirIK:
    def __init__(self, m, T):
        self.m, self.T = m, T; self.d = mujoco.MjData(m); self.S = {}
        for side in ("left", "right"):
            names = [f"{side}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
            jid = [m.joint(n).id for n in names]
            S = dict(qadr=[m.jnt_qposadr[j] for j in jid], lo=m.jnt_range[jid, 0] + 0.03, hi=m.jnt_range[jid, 1] - 0.03,
                     sh=m.body(f"{side}_shoulder_pitch_link").id, el=m.body(f"{side}_elbow_link").id, wr=m.body(f"{side}_wrist_roll_link").id,
                     q0=np.array(T.DEFAULT_DOF[15:19] if side == "left" else T.DEFAULT_DOF[19:23], float))
            S["q"] = S["q0"].copy(); self.S[side] = S
        self.d.qpos[:] = T.MJ_DEFAULT_QPOS

    def dirs(self, side, q):
        S, m, d = self.S[side], self.m, self.d
        d.qpos[S["qadr"]] = q; mujoco.mj_kinematics(m, d)
        u = d.xpos[S["el"]] - d.xpos[S["sh"]]; v = d.xpos[S["wr"]] - d.xpos[S["el"]]
        return u / np.linalg.norm(u), v / np.linalg.norm(v)

    def residual(self, side, q, ut, vt):
        u, v = self.dirs(side, q); return np.concatenate([u - ut, v - vt])

    def solve(self, side, ut, vt, iters=25):
        S = self.S[side]; ut = ut / np.linalg.norm(ut); vt = vt / np.linalg.norm(vt)
        best = None
        for seed in (S["q"], S["q0"], None):
            q = (S["q"] if seed is None else seed).copy()
            if seed is None:   # last resort: look in the direction of the upper arm with the elbow bent as the bones demand
                ang = float(np.arccos(np.clip(ut @ vt, -1, 1))); q = np.array([0.0, 0.0, 0.0, np.clip(ang, S["lo"][3], S["hi"][3])])
            lam = 1e-2
            r = self.residual(side, q, ut, vt); c = r @ r
            for _ in range(iters):
                J = np.zeros((6, 4))
                for j in range(4):
                    dq = np.zeros(4); dq[j] = 1e-4; J[:, j] = (self.residual(side, q + dq, ut, vt) - r) / 1e-4
                step = -np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ r)
                qn = np.clip(q + np.clip(step, -0.5, 0.5), S["lo"], S["hi"]); rn = self.residual(side, qn, ut, vt); cn = rn @ rn
                if cn < c: q, r, c, lam = qn, rn, cn, max(lam * 0.5, 1e-6)
                else: lam *= 4
                if c < 1e-6: break
            if best is None or c < best[1]: best = (q.copy(), c)
            if best[1] < 4e-3: break      # < ~2.5 deg per bone: good enough, keep the continuous branch
        S["q"] = best[0]; u, v = self.dirs(side, best[0])
        self.last_err = (float(np.degrees(np.arccos(np.clip(u @ ut, -1, 1)))), float(np.degrees(np.arccos(np.clip(v @ vt, -1, 1)))))
        return best[0]

"""Exact bone-direction arms for any G1 reference, no training: for each frame find the 4 arm joints (shoulder pitch/roll/yaw, elbow) whose upper-arm and forearm
point where the human's do, in the trunk frame (DirIK idea from teach/dirik.py, here on the 29-DoF menagerie model that SONIC runs in).  Base reference (legs, waist, root)
comes from whatever produced it (GMR retarget, teach pipeline); only joints 15-18 / 22-25 are replaced.  Damped Gauss-Newton, continuity from the previous frame, joint limits.

Trunk frames: G1 = torso_link axes (x fwd, y left, z up).  Human = y: right->left shoulder, z: hip centre -> shoulder centre (orthogonalised), x = y x z.
"""
import numpy as np, mujoco
from teach.pm_tracker import XML

SIDE = {"left": (15, "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_roll_link"), "right": (22, "right_shoulder_pitch_link", "right_elbow_link", "right_wrist_roll_link")}


def human_trunk_frame(P, LSH=11, RSH=12, LHIP=23, RHIP=24):
    y = P[LSH, :3] - P[RSH, :3]; y = y / (np.linalg.norm(y) + 1e-9)
    z = (P[LSH, :3] + P[RSH, :3]) / 2 - (P[LHIP, :3] + P[RHIP, :3]) / 2; z = z - y * (z @ y); z = z / (np.linalg.norm(z) + 1e-9)
    return np.stack([np.cross(y, z), y, z], 1)           # columns: trunk axes in the skeleton's own axes


class ArmSolver:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(self.m); m = self.m
        self.tor = m.body("torso_link").id; self.S = {}
        for side, (i0, sh, el, wr) in SIDE.items():
            jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)][i0:i0 + 4]; jid = [m.joint(n).id for n in jn]
            self.S[side] = dict(i0=i0, adr=[m.jnt_qposadr[j] for j in jid], lo=m.jnt_range[jid, 0] + 0.03, hi=m.jnt_range[jid, 1] - 0.03, sh=m.body(sh).id, el=m.body(el).id, wr=m.body(wr).id)

    def _dirs(self, side, q29):
        d, m, S = self.d, self.m, self.S[side]; d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = q29; mujoco.mj_kinematics(m, d)
        R = d.xmat[self.tor].reshape(3, 3); u = R.T @ (d.xpos[S["el"]] - d.xpos[S["sh"]]); v = R.T @ (d.xpos[S["wr"]] - d.xpos[S["el"]])
        return u / np.linalg.norm(u), v / np.linalg.norm(v)

    def solve(self, side, q29, ut, vt, iters=30):
        """q29: base reference (29,) - arm joints are the seed; ut/vt: target unit directions in the trunk frame.  Returns new q29."""
        S = self.S[side]; q = np.array(q29, float); a = S["i0"] + np.arange(4); lam = 1e-2
        def res(x): qq = q.copy(); qq[a] = x; u, v = self._dirs(side, qq); return np.concatenate([u - ut, v - vt])
        x = q[a].copy(); r = res(x); c = r @ r
        for _ in range(iters):
            J = np.zeros((6, 4))
            for k in range(4): e = np.zeros(4); e[k] = 1e-4; J[:, k] = (res(x + e) - r) / 1e-4
            for _ in range(6):
                dx = -np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ r); xn = np.clip(x + dx, S["lo"], S["hi"]); rn = res(xn); cn = rn @ rn
                if cn < c: x, r, c, lam = xn, rn, cn, max(lam * 0.5, 1e-6); break
                lam *= 4
            else: break
            if c < 1e-5: break
        q[a] = x; return q

    def refine(self, dof, targets):
        """dof: (n,29) base reference; targets: list per frame of {'left': (ut, vt), 'right': (ut, vt)} or None.  Returns (n,29) with exact-direction arms (held when no target)."""
        out = np.array(dof, float)
        for k in range(len(out)):
            if targets[k] is None: continue
            for side in ("left", "right"):
                ut, vt = targets[k][side]; out[k] = self.solve(side, out[k], ut, vt)
        return out


def skeleton_targets(kp, fps, times):
    """per-time arm direction targets (trunk frame) from a MediaPipe-layout skeleton list (None = undetected); `times` in video seconds (None outside the clip)."""
    nz = lambda v: v / (np.linalg.norm(v) + 1e-9); out = []
    for t in times:
        i = None if t is None else int(round(t * fps))
        P = kp[i] if i is not None and 0 <= i < len(kp) else None
        if P is None: out.append(None); continue
        P = np.asarray(P); B = human_trunk_frame(P)
        out.append({s: (nz(B.T @ (P[e, :3] - P[a, :3])), nz(B.T @ (P[w, :3] - P[e, :3]))) for s, (a, e, w) in (("left", (11, 13, 15)), ("right", (12, 14, 16)))})
    return out


def exact_arms(dof, kp, fps, lead=75, ramp=60, solver=None, smooth=0):
    """replace the arm joints of an existing 50 Hz reference by exact-direction arms from the skeleton; video time = (k - lead)/50; eased in over `ramp` frames."""
    S = solver or ArmSolver(); n = len(dof); times = [None if k < lead else (k - lead) / 50.0 for k in range(n)]
    solved = S.refine(dof, skeleton_targets(kp, fps, times)); out = np.array(dof, float)
    if smooth:
        from scipy.signal import savgol_filter
        solved = solved.copy(); solved[lead:, 15:26] = savgol_filter(solved[lead:, 15:26], smooth, 2, axis=0)
    for k in range(lead, n):
        w = min(1.0, (k - lead) / ramp); w = w * w * (3 - 2 * w); idx = list(range(15, 19)) + list(range(22, 26)); out[k, idx] = (1 - w) * dof[k, idx] + w * solved[k, idx]
    return out

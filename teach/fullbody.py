"""Full-body pieces for video imitation (legs, waist, pelvis height) on the TWIST 25-DoF G1 model.

Same idea as the arms: take bone DIRECTIONS from the video (hip->knee, knee->ankle) in the subject's body frame, rebuild the leg with the
G1's own segment lengths, solve IK for hip pitch/roll/yaw + knee, keep the foot flat with the ankle joints.  Pelvis height follows the
subject's hip height above the ankles (scaled by leg length).  Waist pitch/roll/yaw follow the torso lean / shoulder-vs-hip twist.
Everything is causal (per frame, no look-ahead) and clamped to limits the pretrained tracker is known to survive (see LIMITS).
"""
import numpy as np, mujoco

HIP, KNEE, ANK = {"left": 23, "right": 24}, {"left": 25, "right": 26}, {"left": 27, "right": 28}
LEG_IDX = {"left": [0, 1, 2, 3, 4, 5], "right": [6, 7, 8, 9, 10, 11]}      # hip pitch/roll/yaw, knee, ankle pitch/roll (25-DoF order)
WAIST = [12, 13, 14]                                                         # yaw, roll, pitch
LIMITS = dict(squat_m=0.20, waist_rad=0.30, leg_rate=2.5, z_rate=0.25)       # defaults, tightened/loosened from measurements


class LegIK:
    def __init__(self, m, T):
        self.m, self.T = m, T; self.d = mujoco.MjData(m); self.S = {}
        for side in ("left", "right"):
            names = [f"{side}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee")]
            jid = [m.joint(n).id for n in names]
            S = dict(jid=jid, dof=[m.jnt_dofadr[j] for j in jid], qadr=[m.jnt_qposadr[j] for j in jid], lo=m.jnt_range[jid, 0] + 0.05, hi=m.jnt_range[jid, 1] - 0.05,
                     hip=m.body(f"{side}_hip_pitch_link").id, knee=m.body(f"{side}_knee_link").id, ank=m.body(f"{side}_ankle_pitch_link").id,
                     q0=np.array(T.DEFAULT_DOF[LEG_IDX[side][:4]], float))
            S["q"] = S["q0"].copy(); self.S[side] = S
        d = self.d; d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_forward(m, d)
        self.hip0 = {s: d.xpos[S["hip"]].copy() for s, S in self.S.items()}
        self.seg = {s: (float(np.linalg.norm(d.xpos[S["knee"]] - d.xpos[S["hip"]])), float(np.linalg.norm(d.xpos[S["ank"]] - d.xpos[S["knee"]]))) for s, S in self.S.items()}
        self.leg_len = {s: sum(v) for s, v in self.seg.items()}
        self.ank_def = {s: d.xpos[S["ank"]] - self.hip0[s] for s, S in self.S.items()}

    def solve(self, side, knee_vec, ank_vec, iters=10, mu=0.01):
        """knee_vec/ank_vec: positions relative to the hip joint in the pelvis frame (x fwd, y left, z up), already on G1 segment lengths."""
        S = self.S[side]; m, d, T = self.m, self.d, self.T
        tk, ta = self.hip0[side] + knee_vec, self.hip0[side] + ank_vec
        d.qpos[:] = T.MJ_DEFAULT_QPOS; q = S["q"].copy(); jp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[S["qadr"]] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            e = np.concatenate([ta - d.xpos[S["ank"]], 0.7 * (tk - d.xpos[S["knee"]])])
            mujoco.mj_jacBody(m, d, jp, None, S["ank"]); Ja = jp[:, S["dof"]].copy()
            mujoco.mj_jacBody(m, d, jp, None, S["knee"]); Jk = jp[:, S["dof"]].copy()
            A = np.vstack([np.vstack([Ja, 0.7 * Jk]), np.sqrt(mu) * np.eye(4)]); b = np.concatenate([e, -np.sqrt(mu) * (q - S["q0"])])
            dq = np.linalg.lstsq(A, b, rcond=None)[0]; q = np.clip(q + np.clip(dq, -0.3, 0.3), S["lo"], S["hi"])
        S["q"] = q; return q


def leg_targets(P, Bm, side, ik):
    """Bone directions in the subject frame -> knee/ankle positions on the G1's segment lengths. Returns (knee, ankle, visibility)."""
    R = Bm.T; h, k, a = HIP[side], KNEE[side], ANK[side]
    tk, sh = P[k, :3] - P[h, :3], P[a, :3] - P[k, :3]; tk, sh = R @ tk, R @ sh
    u, v = tk / (np.linalg.norm(tk) + 1e-9), sh / (np.linalg.norm(sh) + 1e-9)
    kn = u * ik.seg[side][0]; an = kn + v * ik.seg[side][1]
    return kn, an, float(min(P[h, 3], P[k, 3], P[a, 3]))


def flat_foot(q4):
    """ankle pitch/roll that keep the sole parallel to the floor for hip pitch/roll/yaw + knee q4 (sagittal sum rule used by the tracker's own default pose)."""
    return np.array([-(q4[0] + q4[3]), -q4[1]])


def human_leg_height(P, Bm):
    """vertical distance (up component, m) from the hip midpoint down to the lower ankle."""
    up = Bm[:, 2]; hm = (P[23, :3] + P[24, :3]) / 2
    return float(min((hm - P[27, :3]) @ up, (hm - P[28, :3]) @ up))


def waist_from_torso(P, Bm, lim):
    """waist pitch/roll from the torso lean vs gravity, yaw from shoulder-line vs hip-line twist; clamped."""
    R = Bm.T; t = R @ ((P[11, :3] + P[12, :3]) / 2 - (P[23, :3] + P[24, :3]) / 2)
    pitch = np.arctan2(t[0], t[2]); roll = -np.arctan2(t[1], t[2])
    ls, lh = R @ (P[11, :3] - P[12, :3]), R @ (P[23, :3] - P[24, :3])
    yaw = np.arctan2(ls[0], ls[1]) - np.arctan2(lh[0], lh[1])
    yaw = -((yaw + np.pi) % (2 * np.pi) - np.pi)    # positive waist yaw = counter-clockwise from above = left shoulder moves back (checked by FK)
    return np.clip(np.array([yaw, roll, pitch]), -lim, lim)


def waist_rot(w):
    """rotation of the torso relative to the pelvis for waist (yaw, roll, pitch): Rz(yaw) @ Rx(roll) @ Ry(pitch)."""
    cy, sy, cr, sr, cp, sp = np.cos(w[0]), np.sin(w[0]), np.cos(w[1]), np.sin(w[1]), np.cos(w[2]), np.sin(w[2])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Rx @ Ry

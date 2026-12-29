"""Foot-contact floor correction (the KungfuBot / PBHC recipe, redone in joint space for a tracker that has no root-height input).

PBHC: a foot is planted when it barely moves and its ankle is low; in those frames the body is shifted so the lowest foot vertex touches the floor and the
root height is smoothed (EMA 0.3).  The ProtoMotions tracker cannot be told a root height or a root velocity, it only sees joint angles plus the torso quaternion,
so the same idea has to live in the joint angles themselves:
  1. forward kinematics of the 29-DoF reference with the pelvis upright; the four sole points of each foot (the G1 collision spheres) give the foot height
  2. pelvis height = the height that puts the lowest sole point on the floor (causal EMA, so it can run live)
  3. contact mask per foot: slow in the pelvis frame AND low above that floor, with hysteresis and a minimum duration
  4. in contact frames, damped least-squares leg IK (hip pitch/roll/yaw, knee, ankle pitch/roll) moves all four sole points onto the floor (flat, planted),
     keeps the foot's own xy and heading, and stays close to the original joints.  Swing feet are not touched.
Everything is causal except the minimum-duration clean-up of the mask (3 frames = 60 ms), which can be run with a 3-frame delay live.
"""
import numpy as np, mujoco

SOLE = {"left": [(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)]}
SOLE["right"] = [(x, -y, z) for x, y, z in SOLE["left"]]            # menagerie G1 foot collision spheres (radius 5 mm), body-frame positions
R_SPHERE = 0.005
LEG = {"left": list(range(0, 6)), "right": list(range(6, 12))}      # indices into the 29-DoF vector


class FootFix:
    def __init__(self, m, v_thr=0.30, h_thr=0.10, ema=0.3, reg=0.02, min_len=3):
        self.m, self.d = m, mujoco.MjData(m); self.v_thr, self.h_thr, self.ema, self.reg, self.min_len = v_thr, h_thr, ema, reg, min_len
        self.body = {s: m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        self.pts = {s: np.array(SOLE[s], float) for s in SOLE}
        self.jadr = {s: [m.jnt_dofadr[m.joint(n).id] for n in self.leg_names(s)] for s in SOLE}
        self.qadr = {s: [m.jnt_qposadr[m.joint(n).id] for n in self.leg_names(s)] for s in SOLE}
        self.lo = {s: np.array([m.jnt_range[m.joint(n).id, 0] for n in self.leg_names(s)]) for s in SOLE}
        self.hi = {s: np.array([m.jnt_range[m.joint(n).id, 1] for n in self.leg_names(s)]) for s in SOLE}

    @staticmethod
    def leg_names(s): return [f"{s}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]

    def fk(self, q29):
        d = self.d; d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = q29; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d); return d

    def sole_world(self, d, s):
        """4 sole contact points in the pelvis-upright frame (pelvis at the origin), z of the sphere bottom."""
        b = self.body[s]; Rm = d.xmat[b].reshape(3, 3); P = d.xpos[b] + self.pts[s] @ Rm.T; P = P.copy(); P[:, 2] -= R_SPHERE; return P

    def analyse(self, ref):
        """per frame: foot heights above a floor placed under the lower foot, foot speed in the pelvis frame, EMA pelvis height, contact mask."""
        n = len(ref); low = np.zeros((n, 2)); cen = np.zeros((n, 2, 3))
        for k in range(n):
            d = self.fk(ref[k])
            for j, s in enumerate(("left", "right")): P = self.sole_world(d, s); low[k, j] = P[:, 2].min(); cen[k, j] = P.mean(0)
        zp = np.zeros(n); z_raw = -low.min(1)
        for k in range(n): zp[k] = z_raw[k] if k == 0 else (1 - self.ema) * zp[k - 1] + self.ema * z_raw[k]
        h = zp[:, None] + low
        v = np.zeros((n, 2)); v[1:] = np.linalg.norm(np.diff(cen, axis=0), axis=2) / 0.02; v[0] = v[1]
        c = (v < self.v_thr) & (h < self.h_thr)
        for j in range(2):   # drop contact blips shorter than min_len, fill gaps shorter than min_len
            for val in (True, False):
                k = 0
                while k < n:
                    if c[k, j] == val:
                        e = k
                        while e < n and c[e, j] == val: e += 1
                        if e - k < self.min_len and k > 0 and e < n and c[k - 1, j] != val: c[k:e, j] = not val
                        k = e
                    else: k += 1
        return dict(low=low, cen=cen, z=zp, h=h, v=v, contact=c)

    def plant(self, q29, s, z_pel, iters=12):
        """leg joints of foot `s` so all four sole points are on the floor (pelvis at z_pel), foot xy/heading kept, joints near q29."""
        d = self.d; qa, da = self.qadr[s], self.jadr[s]; q = q29.copy(); q0 = q29[LEG[s]].copy(); jp = np.zeros((3, self.m.nv))
        d = self.fk(q); P0 = self.sole_world(d, s); xy0 = P0[:, :2].mean(0); yaw0 = self._yaw(d, s)
        for _ in range(iters):
            d = self.fk(q); P = self.sole_world(d, s); b = self.body[s]; Rm = d.xmat[b].reshape(3, 3)
            e = []; J = []
            for p, pl in zip(P, self.pts[s]):
                e.append(-(p[2] + z_pel))                               # sole point height above floor (pelvis at z_pel): drive to 0
                mujoco.mj_jac(self.m, d, jp, None, p + np.array([0, 0, R_SPHERE]), b); J.append(jp[2, da])
            Pxy = P[:, :2].mean(0); jx = np.zeros((2, 6))
            for p, pl in zip(P, self.pts[s]):
                mujoco.mj_jac(self.m, d, jp, None, p + np.array([0, 0, R_SPHERE]), b); jx += jp[:2][:, da] / 4
            e += list((xy0 - Pxy) * 0.5); J += list(0.5 * jx)
            e.append(-0.5 * (self._yaw(d, s) - yaw0)); jr = np.zeros((3, self.m.nv)); mujoco.mj_jacBody(self.m, d, None, jr, b); J.append(0.5 * jr[2, da])
            A = np.vstack([np.array(J), np.sqrt(self.reg) * np.eye(6)]); r = np.concatenate([e, -np.sqrt(self.reg) * (q[LEG[s]] - q0)])
            dq = np.linalg.lstsq(A, r, rcond=None)[0]; q[LEG[s]] = np.clip(q[LEG[s]] + np.clip(dq, -0.2, 0.2), self.lo[s], self.hi[s])
        return q

    def _yaw(self, d, s):
        Rm = d.xmat[self.body[s]].reshape(3, 3); return float(np.arctan2(Rm[1, 0], Rm[0, 0]))

    def correct(self, ref, blend_frames=3):
        """returns (corrected 29-DoF reference, info). Contact edges are blended over a few frames so the joints stay smooth."""
        info = self.analyse(ref); out = ref.copy(); n = len(ref); c = info["contact"]
        w = np.zeros((n, 2))
        for j in range(2):   # ramp weight 0..1 in/out of contact so no joint jump at touchdown / lift-off
            x = c[:, j].astype(float); k_ = np.ones(blend_frames) / blend_frames; w[:, j] = np.convolve(x, k_, "same") * c[:, j] if blend_frames > 1 else x
            w[:, j] = np.maximum(w[:, j], 0.5 * c[:, j])
        for k in range(n):
            for j, s in enumerate(("left", "right")):
                if c[k, j]:
                    qp = self.plant(ref[k], s, info["z"][k]); out[k, LEG[s]] = ref[k, LEG[s]] + w[k, j] * (qp[LEG[s]] - ref[k, LEG[s]])
        info["after"] = self.measure(out, info["contact"]); info["before"] = self.measure(ref, info["contact"]); return out, info

    def measure(self, ref, contact):
        """in contact frames: height of the lowest sole point above the common floor (mm), sole tilt (deg), sole-point spread = flatness (mm), foot skate (mm/frame)."""
        n = len(ref); low = np.zeros((n, 2)); tilt = np.zeros((n, 2)); spread = np.zeros((n, 2)); cen = np.zeros((n, 2, 2))
        for k in range(n):
            d = self.fk(ref[k])
            for j, s in enumerate(("left", "right")):
                P = self.sole_world(d, s); low[k, j] = P[:, 2].min(); spread[k, j] = np.ptp(P[:, 2]); cen[k, j] = P[:, :2].mean(0)
                tilt[k, j] = np.degrees(np.arccos(np.clip(d.xmat[self.body[s]].reshape(3, 3)[2, 2], -1, 1)))
        floor = -low.min(1)                                          # the floor sits under the lower foot of each frame
        gap = (floor[:, None] + low) * 1000                         # height of each foot's lowest point above that floor, mm
        both = contact.all(1); skate = np.zeros((n, 2)); skate[1:] = np.linalg.norm(np.diff(cen, axis=0), axis=2) * 1000
        sk = [skate[1:][contact[1:, j] & contact[:-1, j], j] for j in range(2)]
        return dict(gap_both_mm=float(np.abs(gap[both][:, 0] - gap[both][:, 1]).mean()) if both.any() else 0.0, gap_mean_mm=float(gap[contact].mean()) if contact.any() else 0.0,
                    tilt_deg=float(tilt[contact].mean()) if contact.any() else 0.0, spread_mm=float(spread[contact].mean() * 1000) if contact.any() else 0.0,
                    skate_mm=float(np.concatenate(sk).mean()) if sum(len(x) for x in sk) else 0.0)


def summary(info):
    b, a, c = info["before"], info["after"], info["contact"]
    return "contact %.0f%% L / %.0f%% R | planted-foot gap %.1f -> %.1f mm | double-stance height mismatch %.1f -> %.1f mm | sole tilt %.1f -> %.1f deg | sole flatness %.1f -> %.1f mm | skate %.2f -> %.2f mm/frame" % (
        100 * c[:, 0].mean(), 100 * c[:, 1].mean(), b["gap_mean_mm"], a["gap_mean_mm"], b["gap_both_mm"], a["gap_both_mm"], b["tilt_deg"], a["tilt_deg"], b["spread_mm"], a["spread_mm"], b["skate_mm"], a["skate_mm"])

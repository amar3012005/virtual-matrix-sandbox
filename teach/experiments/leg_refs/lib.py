"""Leg-IK reference builder + rollout harness for probing what the TWIST tracker can follow (new file; reuses teach.whole_body.rollout)."""
import os, sys, numpy as np, mujoco
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from teach import whole_body as W
T = W.T
FPS = 50
LEFT, RIGHT = list(range(0, 6)), list(range(6, 12))
_m = mujoco.MjModel.from_xml_path(W.XML)
LO, HI = _m.jnt_range[1:26, 0].copy(), _m.jnt_range[1:26, 1].copy()
BASE = np.zeros(25); BASE[T.BODY] = T.DEFAULT_DOF
Z0 = 0.793

def _fk(d, pelpos):
    d.qpos[:] = T.MJ_DEFAULT_QPOS
    return d

class IK:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(W.XML); self.d = mujoco.MjData(self.m)
        self.bid = {s: self.m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        self.d.qpos[:] = T.MJ_DEFAULT_QPOS; mujoco.mj_forward(self.m, self.d)
        self.p0 = {s: self.d.xpos[b].copy() for s, b in self.bid.items()}      # default ankle world pos (pelvis at 0,0,Z0)
        self.R0 = {s: self.d.xmat[b].reshape(3, 3).copy() for s, b in self.bid.items()}
    def solve(self, pel, targets, q0=None, iters=30):
        """pel: pelvis world pos (3). targets: {side: world ankle pos (3)}. Foot orientation kept at default. Returns 12 leg joints."""
        m, d = self.m, self.d
        q = (BASE[:12] if q0 is None else q0).copy()
        for it in range(iters):
            d.qpos[:] = T.MJ_DEFAULT_QPOS; d.qpos[0:3] = pel; d.qpos[7:19] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            err, J = [], []
            for s, idx in (("left", LEFT), ("right", RIGHT)):
                b = self.bid[s]; jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, b)
                R = d.xmat[b].reshape(3, 3); Rt = self.R0[s]
                eo = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
                e = np.concatenate([np.asarray(targets[s]) - d.xpos[b], eo]); Js = np.vstack([jp, jr])[:, [6 + i for i in idx]]
                err.append(e); J.append((idx, Js))
            full_e = np.concatenate(err)
            if np.linalg.norm(full_e) < 1e-5: break
            for (idx, Js), e in zip(J, err):
                dq = Js.T @ np.linalg.solve(Js @ Js.T + 1e-4 * np.eye(6), e); q[idx] += np.clip(dq, -0.2, 0.2)
            q = np.clip(q, LO[:12], HI[:12])
        return q

def ease(n):
    s = np.linspace(0, 1, n); return 10 * s**3 - 15 * s**4 + 6 * s**5

def envelope(lead=1.5, ramp=1.0, hold=3.0, tail=1.5):
    s = np.concatenate([np.zeros(int(lead * FPS)), ease(int(ramp * FPS)), np.ones(int(hold * FPS)), ease(int(ramp * FPS))[::-1], np.zeros(int(tail * FPS))])
    t0 = lead + ramp; return s, (t0, t0 + hold), len(s) / FPS

def mot_from(dof, rootz, rootxy=None, rpy=None):
    n = len(dof); rp = np.zeros((n, 3)); rp[:, 2] = rootz
    if rootxy is not None: rp[:, :2] = rootxy
    from scipy.spatial.transform import Rotation as R
    q = np.tile([0, 0, 0, 1.0], (n, 1)) if rpy is None else R.from_euler("xyz", rpy).as_quat()
    return dict(fps=FPS, root_pos=rp, root_rot=q, dof_pos=dof, local_body_pos=np.zeros((n, 1, 3)), link_body_list=["pelvis"])

def build(ik, s, dz=0.0, dy=0.0, lift=0.0, lift_side="left", legs_follow=True, root_follow=True, waist=(0, 0, 0), rpy_root=None):
    """s: envelope in [0,1]. dz = pelvis lowering (m), dy = pelvis lateral shift (m, +left), lift = foot lift (m)."""
    n = len(s); dof = np.tile(BASE, (n, 1)); q = BASE[:12].copy()
    for i, a in enumerate(s):
        pel = np.array([0, a * dy, Z0 - a * dz]); tg = {k: ik.p0[k].copy() for k in ik.p0}
        tg[lift_side] = tg[lift_side] + np.array([0, 0, a * lift])
        if legs_follow: q = ik.solve(pel, tg, q); dof[i, :12] = q
    dof[:, 12:15] = np.outer(s, waist)
    z = Z0 - s * dz if root_follow else np.full(n, Z0)
    rpy = None if rpy_root is None else np.outer(s, rpy_root)
    return mot_from(dof, z, rpy=rpy)

class Rec:
    def __init__(self, m): self.q, self.pz, self.pxy, self.lf, self.rf, self.rpy = [], [], [], [], [], []; self.l = m.body("left_ankle_roll_link").id; self.r = m.body("right_ankle_roll_link").id
    def __call__(self, k, t, m, d):
        self.q.append(d.qpos[7:].copy()); self.pz.append(d.qpos[2]); self.pxy.append(d.qpos[:2].copy()); self.lf.append(d.xpos[self.l].copy()); self.rf.append(d.xpos[self.r].copy())

def run(mot, dur, win, seed, rand=True, **kw):
    rng = np.random.default_rng(seed); rec = Rec(_m)
    args = dict(fric=rng.uniform(0.6, 1.2), delay=int(rng.integers(0, 2)), payload=2.0 * rng.uniform(0, 1), jitter=0.02, seed=seed) if rand else dict(seed=seed)
    args.update(kw)
    r = W.rollout(mot, "left", dur, win, hook=rec, **args)
    ts = r["ts"]; w = (ts >= win[0] + 0.5) & (ts <= win[1])
    M = T.Motion(mot); ref = np.array([M.frame(t)[4] for t in ts]); rz = np.array([M.frame(t)[0][2] for t in ts])
    q = np.array(rec.q); L = np.arange(12)
    legerr = np.degrees(np.abs(q[:, L] - ref[:, L]).mean(1)); waerr = np.degrees(np.abs(q[:, 12:15] - ref[:, 12:15]).mean(1))
    pz = np.array(rec.pz); pxy = np.array(rec.pxy)
    return dict(fell=r["fell"], tilt=r["tilt_deg"], leg_err=float(legerr[w].mean()) if w.any() else np.nan, waist_err=float(waerr[w].mean()) if w.any() else np.nan,
                z_err_cm=float(100 * np.abs(pz - rz)[w].mean()) if w.any() else np.nan, z_hold=float(pz[w].mean()) if w.any() else np.nan, drift=r["drift_m"],
                pxy_hold=(pxy[w].mean(0) - pxy[0]) if w.any() else None, lf=np.array(rec.lf), rf=np.array(rec.rf), ts=ts, pz=pz, pxy=pxy)

def summarize(name, results):
    n = len(results); ok = [x for x in results if not x["fell"]]
    f = lambda k, fn=np.mean: float(fn([x[k] for x in ok])) if ok else float("nan")
    return dict(case=name, survive=f"{len(ok)}/{n}", tilt_max=round(max(x["tilt"] for x in results), 1), leg_err_deg=round(f("leg_err"), 1),
                waist_err_deg=round(f("waist_err"), 1), z_err_cm=round(f("z_err_cm"), 1), drift_m=round(f("drift", np.max), 2),
                pelvis_xy_hold_cm=[round(float(v), 1) for v in 100 * np.mean([x["pxy_hold"] for x in ok], 0)] if ok else None)

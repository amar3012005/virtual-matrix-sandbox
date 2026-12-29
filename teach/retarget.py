"""Generic humanoid arm discovery + per-robot IK retargeting of an embodiment-agnostic skill.

discover_arms(model)  -> {"left": ArmChain, "right": ArmChain}   (works on any humanoid MJCF; names first, tree structure as fallback)
retarget(skill, model, side, mjcf_name=None) -> dict (contract File 3)

Conventions
  * Robot base frame = frame of the root body (child of world with most descendants) at the default pose
    (keyframe 0 if the model has one, else qpos0). x forward, y left, z up.
  * Shoulder point S: anchor of the 2nd shoulder joint when the shoulder has >=3 joints (G1/H1/Apollo roll or
    inner-outer axis), else the anchor of the 1st shoulder joint (T1). Elbow point: anchor of the elbow joint
    (origin of the elbow body). Wrist point: origin of the last body of the chain; when that body IS the elbow
    body (H1 has no wrist/hand body) a fixed local offset to the distal end of its geometry is used.
  * arm_len = |elbow - S| + |wrist - elbow| at the default pose.
  * Skill (arm-length units, shoulder-relative, x fwd / y left / z up) -> robot target = S + arm_len * rel.
    If side differs from the skill's side the y axis is mirrored.

Fixed "ok" rule (decided before running, not tuned per robot):
  ok = (p95 of wrist residual to the UNCLAMPED scaled target  <  0.04 * arm_len)  and  (unreachable_frac <= 0.25)
  unreachable_frac = fraction of frames whose target distance from the shoulder exceeds 0.95 * arm_len (those targets
  are clamped to 0.95 * arm_len for the IK; the residual is still measured against the unclamped target).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import mujoco
import numpy as np

JOINT_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
ARM_PAT = re.compile(r"shoulder|elbow|wrist|hand|arm|forearm", re.I)
NOT_ARM_PAT = re.compile(r"finger|thumb|index|middle|ring|pinky|little|hip|knee|ankle|leg|foot|toe|thigh|head|neck|waist|pelvis|gripper", re.I)
LEG_HEAD_PAT = re.compile(r"hip|knee|ankle|leg|foot|toe|thigh|head|neck|waist|pelvis", re.I)

OK_RESIDUAL_FRAC = 0.04      # p95 residual / arm_len
OK_UNREACHABLE_MAX = 0.25
REACH_CLAMP = 0.95           # fraction of arm length
MAX_JOINT_SPEED = 30.0       # rad/s per-frame joint speed limit applied by the solver
LIMIT_MARGIN_RAD = 0.02      # "limit hit" = within this of a joint bound


@dataclass
class ArmChain:
    side: str
    shoulder_body: str
    elbow_body: str
    wrist_body: str
    joint_names: list
    joint_ids: list
    qpos_adr: list
    dof_adr: list
    lo: np.ndarray
    hi: np.ndarray
    arm_len_m: float
    # extras used by the IK / tests
    upper_len_m: float = 0.0
    fore_len_m: float = 0.0
    n_shoulder_dof: int = 0
    shoulder_base: np.ndarray = field(default_factory=lambda: np.zeros(3))   # S in robot base frame, default pose
    elbow_base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    elbow_body_id: int = -1
    wrist_body_id: int = -1
    wrist_offset_local: np.ndarray = field(default_factory=lambda: np.zeros(3))  # in wrist body frame
    q_default: np.ndarray = field(default_factory=lambda: np.zeros(0))
    base_body: str = ""
    notes: list = field(default_factory=list)


# ----------------------------------------------------------------------------------------------- model helpers
def _name(m, obj, i):
    return mujoco.mj_id2name(m, obj, i) or ""


def _bname(m, b):
    return _name(m, mujoco.mjtObj.mjOBJ_BODY, b)


def _jname(m, j):
    return _name(m, mujoco.mjtObj.mjOBJ_JOINT, j)


def _body_joints(m, b):
    a = m.body_jntadr[b]
    return [] if a < 0 else list(range(a, a + m.body_jntnum[b]))


def _children(m, b):
    return [c for c in range(m.nbody) if m.body_parentid[c] == b and c != b]


def _hinges(m, b):
    return [j for j in _body_joints(m, b) if m.jnt_type[j] == JOINT_HINGE]


def _descendants(m, b):
    out, st = [], [b]
    while st:
        x = st.pop()
        for c in _children(m, x):
            out.append(c)
            st.append(c)
    return out


def default_qpos(m):
    return np.array(m.key_qpos[0], float) if m.nkey > 0 else np.array(m.qpos0, float)


def root_body(m):
    """Body that the robot hangs from: child of world with the most descendants."""
    cands = _children(m, 0)
    if not cands:
        return 1
    return max(cands, key=lambda b: len(_descendants(m, b)))


def _side_of(m, b, d):
    n = (_bname(m, b) + " " + " ".join(_jname(m, j) for j in _body_joints(m, b))).lower()
    if re.search(r"(^|[^a-z])(l|left)([^a-z]|$)|^l_|_l_|left", n) and not re.search(r"right", n):
        return "left"
    if re.search(r"(^|[^a-z])(r|right)([^a-z]|$)|^r_|_r_|right", n) and not re.search(r"left", n):
        return "right"
    return None


def _geom_tip_offset(m, b):
    """Local-frame distal point of the geometry of body b: bounding-box corners of its geoms (geom_aabb, valid for meshes
    and primitives), direction = origin -> centroid of those points, tip = furthest projection along that direction."""
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b:
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        c, h = np.array(m.geom_aabb[g, :3], float), np.array(m.geom_aabb[g, 3:], float)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(m.geom_pos[g] + R @ (c + h * np.array([sx, sy, sz])))
    if not pts:
        return np.zeros(3)
    P = np.array(pts)
    u = P.mean(axis=0)
    u = u / max(np.linalg.norm(u), 1e-9)
    return u * float(np.max(P @ u))


def _candidate_paths(m):
    """All maximal downward paths of consecutive hinge-bearing arm-like bodies, by name (primary) ."""
    def armlike(b):
        hs = _hinges(m, b)
        if not hs:
            return False
        txt = _bname(m, b) + " " + " ".join(_jname(m, j) for j in hs)
        return bool(ARM_PAT.search(txt)) and not NOT_ARM_PAT.search(txt)

    paths = []
    for b in range(1, m.nbody):
        if not armlike(b):
            continue
        if armlike(m.body_parentid[b]):
            continue  # not a path start
        stack = [[b]]
        while stack:
            p = stack.pop()
            nxt = [c for c in _children(m, p[-1]) if armlike(c)]
            if not nxt:
                paths.append(p)
            for c in nxt:
                stack.append(p + [c])
    return paths


def _structural_paths(m, root):
    """Fallback: chains of >=3 hinge bodies that hang from the upper body and are not legs/head."""
    def okb(b):
        hs = _hinges(m, b)
        txt = _bname(m, b) + " " + " ".join(_jname(m, j) for j in hs)
        return bool(hs) and not LEG_HEAD_PAT.search(txt)

    paths = []
    for b in _descendants(m, root):
        if not okb(b) or (okb(m.body_parentid[b]) and m.body_parentid[b] != root):
            continue
        stack = [[b]]
        while stack:
            p = stack.pop()
            nxt = [c for c in _children(m, p[-1]) if okb(c)]
            if not nxt:
                paths.append(p)
            for c in nxt:
                stack.append(p + [c])
    return [p for p in paths if sum(len(_hinges(m, b)) for b in p) >= 3]


def discover_arms(model, qpos=None):
    """Find both arm chains of any humanoid MJCF. Returns {"left": ArmChain, "right": ArmChain}."""
    m = model
    d = mujoco.MjData(m)
    d.qpos[:] = default_qpos(m) if qpos is None else qpos
    mujoco.mj_forward(m, d)
    root = root_body(m)
    Rb = d.xmat[root].reshape(3, 3)
    pb = d.xpos[root]

    def to_base(p):
        return Rb.T @ (np.asarray(p) - pb)

    paths = _candidate_paths(m)
    used_structure = False
    if len({_side_of(m, p[0], d) for p in paths} - {None}) < 2:
        paths = _structural_paths(m, root)
        used_structure = True

    best = {}
    for p in paths:
        s = _side_of(m, p[0], d)
        if s is None or used_structure:
            lat = to_base(d.xpos[p[-1]])[1]
            s = "left" if lat > 0 else "right"
        score = (sum(len(_hinges(m, b)) for b in p), len(p))
        if s not in best or score > best[s][0]:
            best[s] = (score, p)
    if "left" not in best or "right" not in best:
        raise ValueError("could not find two arm chains in model (found sides: %s)" % sorted(best))

    out = {}
    for side in ("left", "right"):
        path = best[side][1]
        notes = []
        jids = [j for b in path for j in _hinges(m, b)]
        # elbow body: first body whose hinge name says elbow, else the body where the cumulative length passes 50%
        eb = None
        # the flexion joint is the most distal one named elbow (Booster T1 calls the upper-arm twist "Elbow_Pitch" and the
        # real elbow flexion "Elbow_Yaw", which sits on the hand link)
        for b in path[1:] if len(path) > 1 else path:
            if re.search(r"elbow", _bname(m, b) + " " + " ".join(_jname(m, j) for j in _hinges(m, b)), re.I):
                eb = b
        if eb is None:
            pos = [d.xpos[b] for b in path]
            seg = np.r_[0, np.cumsum([np.linalg.norm(pos[i + 1] - pos[i]) for i in range(len(pos) - 1)])]
            k = int(np.argmax(seg >= 0.5 * seg[-1])) if seg[-1] > 0 else 0
            eb = path[max(k, 1) if len(path) > 1 else 0]
            notes.append("elbow body chosen by cumulative-length fallback")
        ei = path.index(eb)
        shoulder_joints = [j for b in path[:ei] for j in _hinges(m, b)]
        if not shoulder_joints:  # elbow is first body: treat its own first joint's parent as shoulder
            shoulder_joints = _hinges(m, path[0])[:1]
        sj = shoulder_joints[1] if len(shoulder_joints) >= 3 else shoulder_joints[0]
        Sw = d.xanchor[sj].copy()
        Ew = d.xanchor[_hinges(m, eb)[0]].copy()
        wb = path[-1]
        off = np.zeros(3)
        if wb == eb:
            off = _geom_tip_offset(m, wb)
            notes.append("no wrist/hand body: wrist point = fixed offset %s on the elbow body (distal geometry)" % np.round(off, 3).tolist())
        Ww = d.xpos[wb] + d.xmat[wb].reshape(3, 3) @ off
        S, E, W = to_base(Sw), to_base(Ew), to_base(Ww)
        a, b_ = float(np.linalg.norm(E - S)), float(np.linalg.norm(W - E))
        lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.pi for j in jids])
        hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.pi for j in jids])
        qadr = [int(m.jnt_qposadr[j]) for j in jids]
        out[side] = ArmChain(
            side=side, shoulder_body=_bname(m, path[0]), elbow_body=_bname(m, eb), wrist_body=_bname(m, wb),
            joint_names=[_jname(m, j) for j in jids], joint_ids=[int(j) for j in jids], qpos_adr=qadr,
            dof_adr=[int(m.jnt_dofadr[j]) for j in jids], lo=lo, hi=hi, arm_len_m=a + b_, upper_len_m=a, fore_len_m=b_,
            n_shoulder_dof=len(shoulder_joints), shoulder_base=S, elbow_base=E, wrist_base=W, elbow_body_id=int(eb),
            wrist_body_id=int(wb), wrist_offset_local=off, q_default=np.array([d.qpos[a_] for a_ in qadr]),
            base_body=_bname(m, root), notes=notes)
    return out


# ----------------------------------------------------------------------------------------------- IK
class _ArmIK:
    def __init__(self, model, chain: ArmChain):
        self.m, self.c = model, chain
        self.d = mujoco.MjData(model)
        self.q_full0 = default_qpos(model)
        self.d.qpos[:] = self.q_full0
        mujoco.mj_forward(model, self.d)
        self.root = root_body(model)
        self.Rb = self.d.xmat[self.root].reshape(3, 3).copy()
        self.pb = self.d.xpos[self.root].copy()
        self.jp = np.zeros((3, model.nv))
        self.jp2 = np.zeros((3, model.nv))
        self.dofs = np.array(chain.dof_adr)
        self.qadr = np.array(chain.qpos_adr)

    def fk(self, q):
        d = self.d
        d.qpos[:] = self.q_full0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        c = self.c
        Ew = d.xpos[c.elbow_body_id]  # elbow body origin == elbow joint anchor for all supported models
        Ww = d.xpos[c.wrist_body_id] + d.xmat[c.wrist_body_id].reshape(3, 3) @ c.wrist_offset_local
        return Ew.copy(), Ww.copy()

    def fk_base(self, q):
        E, W = self.fk(q)
        return self.Rb.T @ (E - self.pb), self.Rb.T @ (W - self.pb)

    def jac(self, q):
        E, W = self.fk(q)
        c, d, m = self.c, self.d, self.m
        mujoco.mj_jac(m, d, self.jp, None, E, c.elbow_body_id)
        mujoco.mj_jac(m, d, self.jp2, None, W, c.wrist_body_id)
        # world -> base frame
        Je = self.Rb.T @ self.jp[:, self.dofs]
        Jw = self.Rb.T @ self.jp2[:, self.dofs]
        return Je, Jw, self.Rb.T @ (E - self.pb), self.Rb.T @ (W - self.pb)

    @staticmethod
    def _pinv(J, lam2):
        return J.T @ np.linalg.inv(J @ J.T + lam2 * np.eye(J.shape[0]))

    def _dq(self, Jw, Je, ew, ee, dq_reg, free, l1, l2):
        n = Jw.shape[1]
        dq = np.zeros(n)
        if not free.any():
            return dq
        Jw_, Je_ = Jw[:, free], Je[:, free]
        P1 = self._pinv(Jw_, l1)
        N1 = np.eye(Jw_.shape[1]) - P1 @ Jw_
        d1 = P1 @ ew
        Je1 = Je_ @ N1
        P2 = self._pinv(Je1, l2)
        d2 = N1 @ (P2 @ (ee - Je_ @ d1))
        N2 = (np.eye(Jw_.shape[1]) - P2 @ Je1) @ N1
        d3 = N2 @ dq_reg[free]
        dq[free] = d1 + d2 + d3
        return dq

    def solve(self, q0, Wt, Et, qreg, l1=1e-4, l2=1e-3, k_reg=0.5, iters=40, max_step=0.3):
        """Prioritised damped-least-squares IK: wrist position first, elbow position in the wrist null space, then
        regularisation toward the default arm pose in the remaining null space. Joints that would leave their limits are
        frozen at the bound and the step is recomputed without them."""
        c = self.c
        q = np.clip(q0.copy(), c.lo, c.hi)
        for _ in range(iters):
            Je, Jw, E, W = self.jac(q)
            ew, ee = Wt - W, Et - E
            dq_reg = k_reg * (qreg - q)
            free = np.ones(len(q), bool)
            for _pass in range(4):
                dq = self._dq(Jw, Je, ew, ee, dq_reg, free, l1, l2)
                s = np.max(np.abs(dq))
                if s > max_step:
                    dq *= max_step / s
                qn = q + dq
                over = ((qn < c.lo) | (qn > c.hi)) & free
                if not over.any():
                    break
                free &= ~over
            qn = np.clip(q + dq, c.lo, c.hi)
            moved = np.max(np.abs(qn - q))
            q = qn
            if moved < 1e-6:
                break
        return q


def _elbow_target(S, Wt, E_hint, a, b):
    """Elbow position on the two-bone circle for shoulder S, wrist target Wt, closest to the human-derived hint."""
    v = Wt - S
    dist = float(np.linalg.norm(v))
    u = v / max(dist, 1e-9)
    dist = float(np.clip(dist, abs(a - b) + 1e-3, a + b - 1e-3))
    along = (a * a - b * b + dist * dist) / (2 * dist)
    h = np.sqrt(max(a * a - along * along, 0.0))
    p = (E_hint - S)
    p = p - (p @ u) * u
    if np.linalg.norm(p) < 1e-6:
        p = np.array([0, 0, -1.0]) - (np.array([0, 0, -1.0]) @ u) * u
    p = p / max(np.linalg.norm(p), 1e-9)
    return S + along * u + h * p


def retarget(skill: dict, model, side: str, mjcf_name: str | None = None, max_joint_speed: float = MAX_JOINT_SPEED) -> dict:
    """Retarget an embodiment-agnostic skill onto `side` ("left"/"right") arm of `model` by per-frame damped-least-squares IK."""
    chains = discover_arms(model)
    c = chains[side]
    ik = _ArmIK(model, c)
    fps = float(skill.get("fps", 50))
    dt = 1.0 / fps
    L = c.arm_len_m
    wr = np.array(skill["wrist_rel"], float)
    er = np.array(skill["elbow_rel"], float)
    if side != skill.get("side", side):
        wr = wr * np.array([1, -1, 1])
        er = er * np.array([1, -1, 1])
    S = c.shoulder_base
    W_unc = S + L * wr
    E_hint = S + L * er
    T = len(wr)

    dist = np.linalg.norm(W_unc - S, axis=1)
    clamped = dist > REACH_CLAMP * L
    W_cl = W_unc.copy()
    W_cl[clamped] = S + (W_unc[clamped] - S) * (REACH_CLAMP * L / dist[clamped])[:, None]
    E_t = np.array([_elbow_target(S, W_cl[t], E_hint[t], c.upper_len_m, c.fore_len_m) for t in range(T)])

    qreg = c.q_default.copy()
    q = np.zeros((T, len(qreg)))
    qp = qreg.copy()
    for t in range(T):
        qt = ik.solve(qp, W_cl[t], E_t[t], qreg, iters=200 if t == 0 else 40)
        if t > 0:
            lim = max_joint_speed * dt
            qt = qp + np.clip(qt - qp, -lim, lim)
        q[t] = qt
        qp = qt

    Wp = np.zeros((T, 3))
    Ep = np.zeros((T, 3))
    for t in range(T):
        Ep[t], Wp[t] = ik.fk_base(q[t])
    res = np.linalg.norm(Wp - W_unc, axis=1)
    res_cl = np.linalg.norm(Wp - W_cl, axis=1)
    res_e = np.linalg.norm(Ep - E_t, axis=1)
    near_lim = (q - c.lo < LIMIT_MARGIN_RAD) | (c.hi - q < LIMIT_MARGIN_RAD)
    limit_hits = float(np.mean(near_lim.any(axis=1)))
    speed = np.abs(np.diff(q, axis=0)) / dt if T > 1 else np.zeros((1, q.shape[1]))
    unreach = float(np.mean(clamped))
    p95 = float(np.percentile(res, 95))
    ok = bool(p95 < OK_RESIDUAL_FRAC * L and unreach <= OK_UNREACHABLE_MAX)

    # honest DoF report: effective rank of the wrist-position Jacobian at the default pose
    Je, Jw, _, _ = ik.jac(qreg)
    sv = np.linalg.svd(Jw, compute_uv=False)
    rank_w = int(np.sum(sv > 1e-2 * max(sv[0], 1e-9)))
    notes = list(c.notes)
    if c.n_shoulder_dof < 3:
        notes.append("only %d shoulder DoF: wrist-position Jacobian rank %d; elbow swivel cannot be chosen freely "
                     "(elbow residual %.3f m mean)" % (c.n_shoulder_dof, rank_w, float(res_e.mean())))
    if rank_w < 3:
        notes.append("wrist position is rank-deficient (%d<3): part of the target space is unreachable" % rank_w)
    return {
        "robot": mjcf_name or "model", "side": side, "fps": int(round(fps)), "joint_names": list(c.joint_names), "q": q,
        "wrist_path_m": Wp, "target_path_m": W_unc, "target_clamped_path_m": W_cl, "elbow_path_m": Ep, "elbow_target_m": E_t,
        "residual_m_mean": float(res.mean()), "residual_m_p95": p95, "residual_clamped_m_mean": float(res_cl.mean()),
        "residual_clamped_m_p95": float(np.percentile(res_cl, 95)), "elbow_residual_m_mean": float(res_e.mean()),
        "residual_frac_mean": float(res.mean() / L), "residual_frac_p95": p95 / L,
        "unreachable_frac": unreach, "unmet_frac": float(np.mean(res_cl > OK_RESIDUAL_FRAC * L)),
        "limit_hits_frac": limit_hits, "arm_len_m": float(L), "scale": float(L),
        "max_joint_speed_rad_s": float(speed.max()), "n_dof": len(c.joint_names), "n_shoulder_dof": c.n_shoulder_dof,
        "wrist_jacobian_rank": rank_w, "peak_reach_m": float(dist.max()), "notes": notes,
        "ok_rule": "p95(wrist residual vs unclamped target) < %.2f*arm_len and unreachable_frac <= %.2f" % (OK_RESIDUAL_FRAC, OK_UNREACHABLE_MAX),
        "ok": ok,
    }

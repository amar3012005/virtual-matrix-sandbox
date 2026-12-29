"""Table-top pick-up in MuJoCo: Unitree G1 + Dex3 hands under the FROZEN GEAR-SONIC controller, a table, a ball, and the G1's own head camera (RGB-D, D435 mount from the URDF).
The robot side sees only sensors: noisy joint encoders, IMU attitude/gyro, finger joints and torques, RGB and noisy depth.  Ball and table poses stay in here."""
import os, numpy as np, mujoco
from teach.pm_tracker import DEFAULT, DT, SUB, ROOT
from teach.sonic import SonicPolicy, M2I, KP, KD, qmul
from teach.rax.world import JOINTS, minjerk
from teach.live.publish import Live

XML = os.path.join(ROOT, "third_party", "menagerie_extra", "unitree_g1", "scene_with_hands.xml")
HANDJ = ["%s_hand_%s_joint" % (s, f) for s in ("left", "right") for f in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
CLOSED = {"left": np.array([0, .6, 1.2, -1.2, -1.4, -1.2, -1.4]), "right": np.array([0, -.6, -1.2, 1.2, 1.4, 1.2, 1.4])}   # fist; 0 = open
BALL_R, BALL_M = 0.0335, 0.058                                      # tennis ball
CENTER = {"left": np.array([.0415 + .091, .003 - .0495, 0]), "right": np.array([.0415 + .091, -.003 + .0495, 0])}   # RAX's Dex3 hand_center (palm frame) in the wrist-yaw body
W, H, FOVY = 640, 480, 58.0
ARM = {"left": list(range(15, 22)), "right": list(range(22, 29))}
LIMIT_STEPS = 3000                                                  # 60 s per episode


def build():
    s = mujoco.MjSpec.from_file(XML); w = s.worldbody
    t = w.add_body(name="table", pos=[.6, 0, .74])
    t.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.3, .6, .02], pos=[0, 0, -.02], rgba=[.55, .38, .24, 1], friction=[.8, .01, .001])
    for x in (-.25, .25):
        for y in (-.55, .55): t.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.02, .02, .35], pos=[x, y, -.39], rgba=[.35, .25, .18, 1])
    b = w.add_body(name="ball", pos=[.5, 0, .8]); b.add_freejoint(name="ball_free")
    b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_M, rgba=[.95, .45, .1, 1], condim=6, friction=[1., .01, .002])
    tor = s.body("torso_link"); p = 0.8307767239493009; f = np.array([np.cos(p), 0, -np.sin(p)]); u = np.array([np.sin(p), 0, np.cos(p)])   # URDF d435: x forward pitched down
    tor.add_camera(name="head", pos=[.0576235, .01753, .42987], xyaxes=[0, -1, 0, *u], fovy=FOVY)
    w.add_camera(name="view", pos=[1.35, -1.25, 1.45], xyaxes=[.68, .73, 0, -.33, .31, .89])
    m = s.compile(); m.opt.timestep = DT / SUB
    for i in range(m.ngeom):
        if "_hand_" in m.body(m.geom_bodyid[i]).name and m.geom_contype[i]: m.geom_condim[i] = 6; m.geom_friction[i] = [1., .01, .002]
    return m


class PickEnv(SonicPolicy):
    def __init__(self, seed=0, model=None):
        self.ort_threads = 2; self._sonic_init(); self.m = m = build() if model is None else model; self.d = mujoco.MjData(m); self.s = mujoco.MjData(m); self.rng = np.random.default_rng(seed)
        J = [m.joint(n + "_joint") for n in JOINTS]; self.qa = np.array([j.qposadr[0] for j in J]); self.va = np.array([j.dofadr[0] for j in J]); self.lo = np.array([j.range[0] for j in J]); self.hi = np.array([j.range[1] for j in J])
        self.act = np.array([m.actuator(n + "_joint").id for n in JOINTS]); HJ = [m.joint(n) for n in HANDJ]; self.hq = np.array([j.qposadr[0] for j in HJ]); self.hv = np.array([j.dofadr[0] for j in HJ]); self.ha = np.array([m.actuator(n).id for n in HANDJ])
        m.jnt_stiffness[:] = 0; m.dof_damping[self.va] = 0; m.dof_frictionloss[self.va] = 0; m.dof_armature[self.hv] = .002; m.dof_frictionloss[self.hv] = .01
        m.actuator_ctrllimited[:] = 0; m.actuator_gainprm[self.ha, 0] = 2.0; m.actuator_biasprm[self.ha, 1] = -2.0; m.actuator_biasprm[self.ha, 2] = -.1
        self.pel, self.tor, self.ball, self.tab = (m.body(n).id for n in ("pelvis", "torso_link", "ball", "table")); self.wr = {s: m.body(s + "_wrist_yaw_link").id for s in ARM}
        self.bq, self.bv = m.joint("ball_free").qposadr[0], m.joint("ball_free").dofadr[0]; self.cam = m.camera("head").id
        self.feet = [g for g in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        self.rgb = mujoco.Renderer(m, H, W); self.dep = mujoco.Renderer(m, H, W); self.dep.enable_depth_rendering(); self.hook = None; self.live = None; self.live_label = "pick up the ball"

    # ------------------------------------------------------------------ episode
    def reset(self, layout_seed):
        m, d = self.m, self.d; r = np.random.default_rng(layout_seed); self.rng = np.random.default_rng([layout_seed, 1]); mujoco.mj_resetData(m, d); self._sonic_reset()
        self.table_h = r.uniform(.70, .80); edge = r.uniform(.29, .32); m.body_pos[self.tab] = [edge + .3, 0, self.table_h]; self.ball0 = np.array([edge + r.uniform(.07, .15), r.uniform(-.25, .25), self.table_h + BALL_R])
        hue = r.uniform(0, 1); import colorsys; m.geom_rgba[m.geom("ball").id, :3] = colorsys.hsv_to_rgb(hue, .85, .95)
        m.geom_rgba[m.geom("table_top").id, :3] = np.array([.55, .42, .3]) * r.uniform(.6, 1.4)
        d.qpos[3] = 1.0; d.qpos[self.qa] = DEFAULT; d.qpos[self.bq:self.bq + 7] = [*self.ball0, 1, 0, 0, 0]; mujoco.mj_kinematics(m, d); d.qpos[2] += .005 - min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in self.feet); mujoco.mj_forward(m, d)
        self.q_cmd = DEFAULT.copy(); self.h_cmd = np.zeros(2); self.steps = 0; self.fell = False; self.held = 0; self.success = False; self.imu_bias = np.radians(self.rng.normal(0, .3, 3))
        self.live = Live("pick", self.live_label, m.nq, table=m.body_pos[self.tab].tolist(), ball_rgba=m.geom_rgba[m.geom("ball").id].tolist(), table_rgba=m.geom_rgba[m.geom("table_top").id].tolist(), table_h=float(self.table_h))   # for the viewer only
        self._run(np.tile(np.concatenate([DEFAULT, [0, 0]]), (50, 1))); self.steps = 0; self.held = 0; self.success = False

    # ------------------------------------------------------------------ sensors
    def encoders(self): return self.d.qpos[self.qa] + self.rng.normal(0, .002, 29)
    def quat(self):
        a = self.imu_bias / 2; q = qmul(self.d.xquat[self.pel], np.array([1, *a])); return q / np.linalg.norm(q)
    def fingers(self): d = self.d; return d.qpos[self.hq] + self.rng.normal(0, .003, 14), d.actuator_force[self.ha] + self.rng.normal(0, .02, 14)
    def images(self):
        self.rgb.update_scene(self.d, "head"); self.dep.update_scene(self.d, "head"); im = self.rgb.render().copy(); z = self.dep.render().astype(np.float64)
        z = z + self.rng.normal(0, 1, z.shape) * (.001 + .002 * z * z); bad = (z < .15) | (z > 4) | (self.rng.random(z.shape) < .01)   # D435-like: noise grows with range^2, 1% dropouts
        mm = np.round(z * 1000).astype(np.uint16); mm[bad] = 0; return im, mm

    # ------------------------------------------------------------------ dynamics
    def _run(self, F):
        """F: (n,31) = 29 absolute joint references (hardware order) + left/right hand closure 0..1, one row per 50 Hz tick"""
        m, d = self.m, self.d; F = np.asarray(F, float).copy(); F[:, :29] = np.clip(F[:, :29], self.lo, self.hi); F[:, 29:] = np.clip(F[:, 29:], 0, 1)
        lead = np.vstack([self.q_cmd, F[:, :29], np.tile(F[-1, :29], (10, 1))]); vel = np.gradient(lead, DT, axis=0); vel[-10:] = 0; P, V = lead[:, M2I], vel[:, M2I]; rq = np.tile([1., 0, 0, 0], (len(lead), 1)); n = 0; tm = 0
        for k in range(1, len(F) + 1):
            if self.fell or self.steps >= LIMIT_STEPS: break
            tgt, kp, kd = self._sonic_act(P, V, rq, k, self.encoders(), d.qvel[self.va] + self.rng.normal(0, .05, 29), d.qvel[3:6] + self.rng.normal(0, .01, 3), self.quat())
            m.actuator_gainprm[self.act, 0] = kp; m.actuator_biasprm[self.act, 1] = -kp; m.actuator_biasprm[self.act, 2] = -kd; d.ctrl[self.act] = tgt
            self.h_cmd = F[k - 1, 29:]; d.ctrl[self.ha] = np.concatenate([self.h_cmd[0] * CLOSED["left"], self.h_cmd[1] * CLOSED["right"]])
            self._physics(); self.steps += 1; n += 1; self.q_cmd = lead[k].copy(); tl = self.tilt(); tm = max(tm, tl)
            if d.xpos[self.pel][2] < .45 or tl > 60: self.fell = True
            self._score()
            if self.live and self.steps % 2 == 0: self.live.add(self.steps * DT, d.qpos, self.held, self.fell, self.success)
            if self.hook: self.hook(self)
        return n, tm

    def _physics(self): mujoco.mj_step(self.m, self.d, SUB)      # one 50 Hz tick; a reflex layer replaces this with a faster loop

    def tilt(self): return float(np.degrees(np.arccos(np.clip(self.d.xmat[self.pel][8], -1, 1))))

    def _score(self):
        """hidden rule: ball bottom >= 10 cm above the table top, touching a hand and nothing else, robot upright, for 2 s without a break"""
        d, m = self.d, self.m; ok = d.xpos[self.ball][2] - BALL_R > self.table_h + .10 and self.tilt() < 30 and not self.fell; g = m.geom("ball").id; touch = False
        for i in range(d.ncon):
            c = d.contact[i]
            if g in (c.geom1, c.geom2):
                o = m.body(m.geom_bodyid[c.geom2 if c.geom1 == g else c.geom1]).name
                if "_hand_" in o or "wrist" in o: touch = True
                else: ok = False
        self.held = self.held + 1 if ok and touch else 0; self.success = self.success or self.held >= 100

    # ------------------------------------------------------------------ kinematics (robot's own model only), pelvis frame
    def _fk(self, q): s = self.s; s.qpos[:] = 0; s.qpos[3] = 1; s.qpos[self.qa] = q; s.qpos[self.bq + 3] = 1; mujoco.mj_kinematics(self.m, s); mujoco.mj_comPos(self.m, s); mujoco.mj_camlight(self.m, s); return s

    def hand(self, side, s):
        """hand centre, fingers direction (out of the palm), palm direction (the way the closing side faces)"""
        R = s.xmat[self.wr[side]].reshape(3, 3); return s.xpos[self.wr[side]] + R @ CENTER[side], R[:, 0].copy(), R[:, 1] * (1 if side == "right" else -1)

    def cam_pose(self, q): s = self._fk(q); R = s.cam_xmat[self.cam].reshape(3, 3) @ np.diag([1., -1, -1]); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = s.cam_xpos[self.cam]; return T   # OpenCV axes: x right, y down, z forward

    def ik(self, side, pos, fingers=None, palm=None, use_waist=True, seed=None, tries=6, rot_w=.15):
        m = self.m; idx = np.array(ARM[side] + ([12, 14] if use_waist else [])); lo, hi = self.lo[idx] + .03, self.hi[idx] - .03; base = self.q_cmd.copy() if seed is None else np.asarray(seed, float).copy(); best = None; rr = np.random.default_rng(0)
        if use_waist: lo[-1], hi[-1] = max(lo[-1], -.1), min(hi[-1], .45)
        nz = lambda v: None if v is None else np.asarray(v, float) / np.linalg.norm(v); fingers, palm = nz(fingers), nz(palm); pos = np.asarray(pos, float); wb = self.wr[side]; sg = 1 if side == "right" else -1; rest = base[idx].copy()
        for t in range(tries):
            q = base.copy()
            if t: q[idx] = np.clip(rest + rr.normal(0, .6, len(idx)), lo, hi)
            for _ in range(80):
                s = self._fk(q); p, f, n = self.hand(side, s); Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jac(m, s, Jp, Jr, p, wb); e = [pos - p]; J = [Jp[:, self.va[idx]]]
                for want, have in ((fingers, f), (palm, n)):
                    if want is not None: e.append(rot_w * np.cross(have, want)); J.append(rot_w * Jr[:, self.va[idx]])
                e, Jm = np.concatenate(e), np.vstack(J); dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-4 * np.eye(len(e)), e); q[idx] = np.clip(q[idx] + np.clip(dq, -.2, .2), lo, hi)
                if np.abs(dq).max() < 1e-4: break
            p, f, n = self.hand(side, self._fk(q)); er = np.linalg.norm(pos - p); a = lambda x, y: 0. if x is None else float(np.degrees(np.arccos(np.clip(x @ y, -1, 1)))); af, an = a(fingers, f), a(palm, n); c = er + .0005 * (af + an) + .002 * np.linalg.norm(q[idx] - rest)
            if best is None or c < best[0]: best = (c, q.copy(), er, af, an)
        return dict(q=best[1], pos_err_m=float(best[2]), fingers_err_deg=best[3], palm_err_deg=best[4])

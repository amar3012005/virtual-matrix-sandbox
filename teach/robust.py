"""Sensing, state estimation and balance feedback around the ProtoMotions G1 tracker, tested against realistic sensors and pushes.

Why: every earlier result in this project fed the policy exact simulator state.  A real G1 has an IMU (gyro + accelerometer, no orientation output, drifting
bias), joint encoders (noisy, velocity by differencing), no linear-velocity sensor and no foot force sensor, and everything arrives 5-20 ms late.

Modes
  oracle       exact simulator state (what everything so far used)
  raw          noisy, delayed sensors; pelvis attitude by integrating the gyro alone (bias uncorrected); raw joint velocity
  est          same sensors; Mahony attitude filter with gyro-bias estimation and adaptive accelerometer gain; averaged/low-passed joint velocity;
               contact-aided linear Kalman filter (Bloesch et al. 2012 style: base position, velocity, two foot positions, accelerometer bias) for base velocity and height
  + reflex     outer capture-point balance reflex (ankle/hip strategy) added on top of the policy's joint targets, driven by the estimated (or oracle) state

The tracker policy itself never sees base velocity or height (no input for them); the attitude, gyro, joint pos/vel it does see are the things the estimator cleans up.
The velocity/height estimate feeds the reflex and is scored on its own against ground truth.
"""
import os, sys, time, pickle, argparse
import numpy as np, mujoco
np.seterr(all="ignore")   # macOS Accelerate raises spurious FP flags in matmul; non-finite estimator state is checked explicitly
from multiprocessing import Pool

from teach.pm_tracker import PMTracker, DEFAULT, DT, SUB, FUTURE, xyzw

G = np.array([0, 0, -9.81])
SOLE_PT = np.array([0.035, 0.0, -0.035])          # sole centre in the ankle_roll body frame (foot collision spheres, 5 mm radius)
HS = 0.005                                         # sensor period (200 Hz)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "teach", "out")


# ---------------------------------------------------------------- small quaternion helpers (wxyz)
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def q2R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def qexp(rv):
    th = np.linalg.norm(rv)
    return np.array([1, *(0.5 * rv)]) if th < 1e-9 else np.array([np.cos(th/2), *(np.sin(th/2) * rv / th)])


def qang(a, b):
    """angle (deg) between two orientations"""
    c = abs(float(np.dot(a, b))); return float(np.degrees(2 * np.arccos(min(1.0, c))))


def _R2q(R):
    t = np.trace(R)
    if t > 0: S = np.sqrt(t + 1.0) * 2; return 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
    i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; S = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2; q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / S; q[1 + i] = 0.25 * S; q[1 + j] = (R[j, i] + R[i, j]) / S; q[1 + k] = (R[k, i] + R[i, k]) / S; return tuple(q)


def yaw_of(R): return float(np.arctan2(R[1, 0], R[0, 0]))


# ---------------------------------------------------------------- sensors
class Sensors:
    """IMU (gyro, accelerometer; MuJoCo's own sensors on the pelvis imu site), encoders and a contact flag at 200 Hz, with white noise, turn-on bias, bias random walk,
    latency (in 5 ms samples) and occasional contact-flag flips.  `scale` multiplies every noise term."""
    def __init__(self, m, rng, scale=1.0, latency=2):
        self.rng, self.lat = rng, latency; s = scale
        self.sg, self.bg_sig, self.walk = 0.010 * s, 0.020 * s, 0.002 * s     # gyro white noise (rad/s/sample), turn-on bias std (rad/s), bias walk (rad/s/sqrt(s))
        self.sa, self.ba_sig = 0.10 * s, 0.05 * s                              # accel white noise, turn-on bias (m/s^2)
        self.sq, self.sdq = 0.002 * s, 0.05 * s                                # encoder position (rad) and velocity (rad/s) noise
        self.p_flip = min(0.03 * s, 0.10)
        self.bg = rng.normal(0, self.bg_sig, 3); self.ba = rng.normal(0, self.ba_sig, 3)
        self.ga = m.sensor("imu-pelvis-angular-velocity").adr[0]; self.aa = m.sensor("imu-pelvis-linear-acceleration").adr[0]
        self.buf = []

    def sample(self, d, contact):
        r = self.rng; self.bg += r.normal(0, self.walk * np.sqrt(HS), 3)
        g = d.sensordata[self.ga:self.ga+3] + self.bg + r.normal(0, self.sg, 3)
        f = d.sensordata[self.aa:self.aa+3] + self.ba + r.normal(0, self.sa, 3)
        q = d.qpos[7:] + r.normal(0, self.sq, 29); dq = d.qvel[6:] + r.normal(0, self.sdq, 29)
        c = tuple(bool(ci) ^ (r.random() < self.p_flip) for ci in contact)
        self.buf.append((g, f, q, dq, c))
        if len(self.buf) > 64: del self.buf[:32]

    def window(self, n=4):
        b = self.buf; end = len(b) - self.lat; return b[max(0, end - n):max(end, 1)]


# ---------------------------------------------------------------- attitude filter
class Attitude:
    """Mahony complementary filter on the pelvis: gyro integration corrected by (a) the accelerometer's gravity direction, gain scaled down when |f| differs from g
    (the robot is accelerating), and (b) when the feet are planted, the floor normal seen through the leg kinematics (foot z-axis in the pelvis frame, from the encoders),
    which does not care how hard the robot is being accelerated.  Both feed the same bias estimator.  Yaw is unobservable from this and is only gyro-integrated."""
    def __init__(self, q0, kp=0.6, ki=0.05, kp_kin=3.0, ki_kin=0.1, gate_deg=3.0, f_sigma=2.5, w_sigma=None, correct=True):
        self.q = np.array(q0, float); self.b = np.zeros(3); self.kp, self.ki, self.kp_kin, self.ki_kin, self.gate, self.correct = kp, ki, kp_kin, ki_kin, np.radians(gate_deg), correct; self.f_sigma, self.w_sigma = f_sigma, w_sigma

    def update(self, gyro, f, dt=HS, kin=None, kin_w=0.0):
        w = gyro - self.b
        if self.correct:
            up_e = q2R(self.q).T @ np.array([0, 0, 1.0]); n = np.linalg.norm(f); ep = np.zeros(3); ei = np.zeros(3)
            if n > 1e-3:
                wgt = float(np.exp(-((n - 9.81) / self.f_sigma) ** 2))
                if self.w_sigma: wgt *= float(np.exp(-(np.linalg.norm(w) / self.w_sigma) ** 2))   # trust the accelerometer only while the body is nearly rotationally still
                e = np.cross(f / n, up_e); ep += self.kp * wgt * e; ei += self.ki * wgt * e
            if kin is not None and kin_w > 0 and np.arccos(np.clip(kin @ up_e, -1, 1)) < self.gate:   # innovation gate: a rocking or lifting foot is not flat on the floor
                e = np.cross(kin, up_e); ep += self.kp_kin * kin_w * e; ei += self.ki_kin * kin_w * e
            self.b -= ei * dt; w = gyro - self.b + ep
        self.q = qmul(self.q, qexp(w * dt)); self.q /= np.linalg.norm(self.q)

    def rate(self, gyro): return gyro - self.b if self.correct else gyro


# ---------------------------------------------------------------- contact-aided base Kalman filter
class BaseKF:
    """state x = [p(3), v(3), pL(3), pR(3), ba(3)] in the world frame.  Predict with the accelerometer (a = R (f - ba) + g); update with the stance feet: the foot
    position seen from the pelvis (forward kinematics from the encoders) must equal R^T (p_foot - p), and a stance foot sits on the floor (z = 0)."""
    def __init__(self, p0, pf0, sa=0.25):
        self.x = np.concatenate([p0, np.zeros(3), pf0[0], pf0[1], np.zeros(3)]); self.P = np.diag([1e-4]*3 + [1e-2]*3 + [1e-4]*6 + [1e-2]*3)
        self.sa = sa

    def step(self, R, f, zb, contact, dt=DT, r_pos=0.012, r_floor=0.006):
        x, P = self.x, self.P; p, v, ba = x[0:3], x[3:6], x[12:15]
        a = R @ (f - ba) + G
        x[0:3] = p + v * dt + 0.5 * a * dt * dt; x[3:6] = v + a * dt
        F = np.eye(15); F[0:3, 3:6] = dt * np.eye(3); F[0:3, 12:15] = -0.5 * dt * dt * R; F[3:6, 12:15] = -dt * R
        Q = np.zeros((15, 15)); Q[0:3, 0:3] = np.eye(3) * (0.5 * dt * dt * self.sa) ** 2; Q[3:6, 3:6] = np.eye(3) * (dt * self.sa) ** 2
        for i in range(2): Q[6+3*i:9+3*i, 6+3*i:9+3*i] = np.eye(3) * (1e-7 * dt if contact[i] else 1.0 * dt)
        Q[12:15, 12:15] = np.eye(3) * (0.01 ** 2) * dt
        P = F @ P @ F.T + Q
        for i in range(2):
            if not contact[i]: continue
            H = np.zeros((3, 15)); H[:, 0:3] = -R.T; H[:, 6+3*i:9+3*i] = R.T
            y = zb[i] - R.T @ (x[6+3*i:9+3*i] - x[0:3]); S = H @ P @ H.T + np.eye(3) * r_pos ** 2
            K = P @ H.T @ np.linalg.inv(S); x += K @ y; P = (np.eye(15) - K @ H) @ P
            h = np.zeros((1, 15)); h[0, 8+3*i] = 1.0; y = -x[8+3*i]; S = h @ P @ h.T + r_floor ** 2
            K = P @ h.T / S[0, 0]; x += (K * y).ravel(); P = (np.eye(15) - K @ h) @ P
        self.P = 0.5 * (P + P.T); self.x = x

    @property
    def p(self): return self.x[0:3]
    @property
    def v(self): return self.x[3:6]


# ---------------------------------------------------------------- Hartley's contact-aided invariant EKF (third_party/inekf_src, BSD-3) behind the same attributes
IMU_OFF = np.array([0.04525, 0.0, -0.08339])       # imu_in_pelvis site in the pelvis frame (menagerie g1.xml)


class _View:
    """what the rest of robust.py reads from an estimator: .p .v (pelvis, world), .x (feet at [6:9], [9:12])"""
    def __init__(self): self.p = np.zeros(3); self.v = np.zeros(3); self.x = np.zeros(15)


# ---------------------------------------------------------------- balance reflex
class Reflex:
    """Capture-point ankle/hip strategy.  xi = com + v_com / w0 against the centre of the support feet, in the pelvis heading frame.  A dead band keeps it silent while the
    tracker is doing fine; beyond it ankle pitch / ankle roll / hip roll targets are shifted in proportion (clipped)."""
    def __init__(self, kx=0.8, ky=0.8, khr=0.0, khp=0.0, kwp=0.0, kwr=0.0, dead=0.03, lim=0.30, sx=1.0, sy=1.0, w0=3.9):
        self.khp, self.kwp, self.kwr = khp, kwp, kwr; self.kx, self.ky, self.khr, self.dead, self.lim, self.sx, self.sy, self.w0 = kx, ky, khr, dead, lim, sx, sy, w0

    def offsets(self, xi, support, yaw):
        e = xi - support; c, s = np.cos(-yaw), np.sin(-yaw); eh = np.array([c * e[0] - s * e[1], s * e[0] + c * e[1]])
        soft = lambda u: np.sign(u) * max(abs(u) - self.dead, 0.0)
        ex, ey = soft(eh[0]), soft(eh[1]); o = np.zeros(29)
        o[[4, 10]] += self.sx * self.kx * ex; o[[5, 11]] += self.sy * self.ky * ey; o[[1, 7]] += self.sy * self.khr * ey
        o[[0, 6]] += self.khp * ex; o[14] += self.kwp * ex; o[13] += self.kwr * ey
        return np.clip(o, -self.lim, self.lim), eh


# ---------------------------------------------------------------- the tracker with sensing
class Robust(PMTracker):
    def __init__(self, mode="oracle", scale=1.0, latency=2, reflex=None, reflex_src=None, seed=0, yaw_drift=0.0, r_pos=0.012, sa=0.25, dq_alpha=0.4, att_kp=0.6, att_ki=0.05, use_kin=True, gate_deg=30.0, cons_deg=3.0, f_sigma=1.5, w_sigma=1.0, ie_noise=None, ie_r_pos=0.03, avg=False, acc_infl=1.0, cheat=()):
        super().__init__(seed); m = self.m
        self.mode, self.scale, self.latency, self.reflex, self.yaw_drift = mode, scale, latency, reflex, yaw_drift
        self.reflex_src = reflex_src or ("oracle" if mode == "oracle" else "est")
        self.sc = mujoco.MjData(m); self.ank = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
        self.fg = [set(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] > 0) for b in self.ank]
        self.ie_noise = {**dict(gyro=0.003, acc=0.5, bg=0.002, ba=0.01, contact=0.05), **(ie_noise or {})}   # tuned on seeds 730-745; every variant around it gave the same clip results
        self.ie = None; self.acc_infl = acc_infl; self.avg = avg; self.ie_r_pos = ie_r_pos; self.f_sigma, self.w_sigma = f_sigma, w_sigma; self.cons_deg = cons_deg; self.use_kin = use_kin; self.gate_deg = gate_deg; self.cheat = tuple(cheat); self.seed = seed; self.r_pos, self.sa, self.dq_alpha, self.att_kp, self.att_ki = r_pos, sa, dq_alpha, att_kp, att_ki

    # --- true contact (for the contact flags the sensor model corrupts)
    def _contact(self):
        m, d = self.m, self.d; out = [False, False]; f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            for j in range(2):
                if c.geom1 in self.fg[j] or c.geom2 in self.fg[j]:
                    mujoco.mj_contactForce(m, d, i, f6)
                    if f6[0] > 25.0: out[j] = True
        return out

    def reset(self, dof0):
        super().reset(dof0); self.rng = np.random.default_rng(self.seed); self.t_push = None; self.t = 0.0
        self.sens = Sensors(self.m, self.rng, self.scale, self.latency); d = self.d
        for _ in range(8): self.sens.sample(d, self._contact())
        q0 = d.qquat if False else d.qpos[3:7].copy()
        self.att = Attitude(q0, kp=self.att_kp, ki=self.att_ki, gate_deg=self.gate_deg, f_sigma=self.f_sigma, w_sigma=self.w_sigma, correct=(self.mode != "raw"))
        self.kf = None; self.ie = None; self.dq_f = np.zeros(29); self.com_prev = None; self.com_rel = np.zeros(3); self.eh = np.zeros(2)
        self.log = dict(v_err=[], z_err=[], att_err=[], yaw_err=[], v_true=[], v_est=[], z_true=[], z_est=[], reflex=[], t=[])
        if self.mode != "oracle": self._estimate(first=True)

    # --- estimation from the delayed sensor window
    def _inekf_update(self, w, cs):
        """propagate the InEKF with the 200 Hz IMU samples, give it the contact flags, correct with the stance feet seen through the encoders (body-frame positions)."""
        from teach import _inekf
        qm = np.mean([x[2] for x in w], 0); sc = self.sc; sc.qpos[:] = 0; sc.qpos[3] = 1.0; sc.qpos[7:] = qm; mujoco.mj_kinematics(self.m, sc)
        fb = [sc.xpos[b] + sc.xmat[b].reshape(3, 3) @ SOLE_PT - IMU_OFF for b in self.ank]      # foot sole centre in the IMU frame (pelvis axes)
        if self.ie is None:
            n = self.ie_noise; R0 = q2R(self.att.q); p0 = np.array([0, 0, -0.5 * (fb[0][2] + fb[1][2] + 2 * IMU_OFF[2])]) + R0 @ IMU_OFF
            self.ie = _inekf.Filter(R0, np.zeros(3), p0, np.zeros(3), np.zeros(3), n["gyro"], n["acc"], n["bg"], n["ba"], n["contact"])
        ie = self.ie; ie.set_contacts([(0, bool(cs[0])), (1, bool(cs[1]))])
        for g, f, q, dq, c in w:
            if self.acc_infl:   # a push or a hard step makes the accelerometer read something other than gravity: trust it less, in proportion
                ie.set_acc_noise(self.ie_noise["acc"] * (1.0 + self.acc_infl * max(0.0, abs(np.linalg.norm(f) - 9.81) - 1.5)))
            ie.propagate(np.concatenate([g, f]), HS)
        ie.correct([(i, fb[i], self.ie_r_pos) for i in range(2)])
        R = ie.R; U, _, Vt = np.linalg.svd(R); R = U @ Vt; w_, x_, y_, z_ = _R2q(R); self.att.q = np.array([w_, x_, y_, z_]); self.att.b = ie.bg.copy()

    def _estimate(self, first=False):
        w = self.sens.window(4); S = self.sens
        cs = [sum(x[4][i] for x in w) > len(w) / 2 for i in range(2)]; kin, kin_w = None, 0.0
        if self.mode == "est" and self.use_kin and any(cs):
            sc = self.sc; sc.qpos[:] = 0; sc.qpos[3:7] = self.att.q; sc.qpos[7:] = np.mean([x[2] for x in w], 0); mujoco.mj_kinematics(self.m, sc); Rn = q2R(self.att.q)
            ups = [Rn.T @ sc.xmat[b].reshape(3, 3)[:, 2] for b, c in zip(self.ank, cs) if c]; kin = np.mean(ups, 0); kin /= np.linalg.norm(kin); kin_w = 1.0 if all(cs) else 0.5
            if self.cons_deg is not None:   # flat-floor check that does not depend on the current estimate: both feet loaded and their floor normals agree
                if len(ups) == 2 and np.degrees(np.arccos(np.clip(ups[0] @ ups[1], -1, 1))) < self.cons_deg: kin_w = 1.0
                else: kin, kin_w = None, 0.0
        if self.mode == "inekf": self._inekf_update(w, cs)
        else:
            for g, f, q, dq, c in w: self.att.update(g, f, HS, kin, kin_w)
        if "att" in self.cheat: self.att.q = self.d.qpos[3:7].copy()          # ablation only: exact pelvis attitude
        if "att_tilt" in self.cheat or "att_yaw" in self.cheat:               # ablation only: exact tilt (keep estimated yaw) / exact yaw (keep estimated tilt)
            qt = self.d.qpos[3:7].copy(); dyaw = yaw_of(q2R(self.att.q)) - yaw_of(q2R(qt)); dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
            self.att.q = qmul(qexp(np.array([0, 0, dyaw])), qt) if "att_tilt" in self.cheat else qmul(qexp(np.array([0, 0, -dyaw])), self.att.q)
        f_mean = np.mean([x[1] for x in w], 0); q_m = np.mean([x[2] for x in w], 0) if (self.avg and self.mode in ("est", "inekf")) else w[-1][2]
        dq_raw = np.mean([x[3] for x in w], 0) if (self.avg and self.mode in ("est", "inekf")) else w[-1][3]
        self.dq_f = dq_raw if first or self.mode == "raw" else self.dq_alpha * self.dq_f + (1 - self.dq_alpha) * dq_raw
        if "dq" in self.cheat: self.dq_f = self.d.qvel[6:].copy()
        if "q" in self.cheat: q_m = self.d.qpos[7:].copy()
        self.q_m, self.dq_m = q_m, self.dq_f.copy(); self.gyro = self.d.qvel[3:6].copy() if "gyro" in self.cheat else self.att.rate(w[-1][0])
        sc = self.sc; sc.qpos[:] = 0; sc.qpos[3:7] = self.att.q; sc.qpos[7:] = q_m; mujoco.mj_kinematics(self.m, sc); mujoco.mj_comPos(self.m, sc)
        R = q2R(self.att.q); fw = [sc.xpos[b] + sc.xmat[b].reshape(3, 3) @ SOLE_PT for b in self.ank]
        self.torso_q = xyzw(sc.xquat[self.torso]); com_rel = sc.subtree_com[0].copy()
        if self.mode == "est":
            if self.kf is None:
                p0 = np.array([0, 0, -0.5 * (fw[0][2] + fw[1][2])]); self.kf = BaseKF(p0, [p0 + fw[0], p0 + fw[1]], sa=self.sa)
            else:
                self.kf.step(R, f_mean, [R.T @ x for x in fw], cs, r_pos=self.r_pos)
                if not np.isfinite(self.kf.x).all(): raise FloatingPointError("Kalman state diverged")
        if self.mode == "inekf":
            if self.kf is None: self.kf = _View()
            ie = self.ie; Rie = ie.R; self.kf.p = ie.p - Rie @ IMU_OFF; self.kf.v = ie.v - Rie @ np.cross(self.gyro, IMU_OFF)
            self.kf.x[6:9], self.kf.x[9:12] = self.kf.p + fw[0], self.kf.p + fw[1]; self.kf.x[0:3], self.kf.x[3:6] = self.kf.p, self.kf.v
            if not np.isfinite(self.kf.x).all(): raise FloatingPointError("InEKF state diverged")
        self.R_est, self.fw, self.cs = R, fw, cs
        self.com_vel_rel = np.zeros(3) if self.com_prev is None else (com_rel - self.com_prev) / DT
        self.com_prev = com_rel.copy(); self.com_rel = com_rel

    def _log(self):
        d = self.d; Rt = d.xmat[self.pelvis].reshape(3, 3); q_true = d.xquat[self.pelvis]
        L = self.log; L["t"].append(self.t); up = np.array([0, 0, 1.0])
        L["att_err"].append(float(np.degrees(np.arccos(np.clip((q2R(self.att.q).T @ up) @ (Rt.T @ up), -1, 1)))) if self.mode != "oracle" else 0.0)   # tilt (gravity-direction) error, yaw excluded
        L["yaw_err"].append(float(np.degrees((yaw_of(q2R(self.att.q)) - yaw_of(Rt) + np.pi) % (2*np.pi) - np.pi)) if self.mode != "oracle" else 0.0)
        L["v_true"].append(d.qvel[0:3].copy()); L["z_true"].append(d.qpos[2])
        if self.mode in ("est", "inekf"): L["v_est"].append(self.kf.v.copy()); L["z_est"].append(self.kf.p[2])

    def signals(self):
        """what a supervisor may look at, from estimated state only: pelvis tilt (deg), gyro magnitude (rad/s), capture-point distance from the support centre (m)."""
        up = self.R_est[2, :]; tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))); cp = 0.0
        if self.mode in ("est", "inekf") and self.kf is not None:
            com = self.kf.p + self.com_rel; cv = self.kf.v + self.com_vel_rel; feet = [self.kf.x[6:9], self.kf.x[9:12]]
            sup = [f[:2] for f, c in zip(feet, self.cs) if c] or [f[:2] for f in feet]; cp = float(np.linalg.norm(com[:2] + cv[:2] / 3.9 - np.mean(sup, 0)))
        return tilt, float(np.linalg.norm(self.gyro)), cp

    def apply_push(self, d):
        if self.t_push is not None: t0, dur, F = self.t_push; d.xfrc_applied[self.pelvis, :3] = F if t0 <= d.time < t0 + dur else 0.0

    def _policy(self, ref_dof, ref_vel, ref_rot, k, S):
        """ProtoMotions policy on the (true or sensed) state S.  Subclasses swap the general policy by overriding this (see RobustSonic)."""
        idx = S["idx"]
        inp = {"mimic_future_anchor_rot": ref_rot[idx][None], "mimic_future_dof_pos": ref_dof[idx][None].astype(np.float32), "mimic_future_dof_vel": ref_vel[idx][None].astype(np.float32),
               "current_anchor_rot": S["torso_q"][None], "current_dof_pos": S["qpos"][None], "current_dof_vel": S["qvel"][None], "current_root_local_ang_vel": S["gyro"][None],
               "processed_action_history": self.last_action[None, None]}
        o = dict(zip(self.out_names, self.sess.run(None, inp)))
        tgt, kp, kd = o["joint_pos_targets"][0], o["stiffness_targets"][0], o["damping_targets"][0]
        self.last_action = tgt.astype(np.float32)
        return tgt, kp, kd

    def step(self, ref_dof, ref_vel, ref_rot, k, noise=0.0, arm_override=None):
        m, d = self.m, self.d; n = len(ref_dof); idx = [min(k + s, n - 1) for s in FUTURE]
        if self.mode == "oracle":
            torso_q = xyzw(d.xquat[self.torso])
            if self.yaw_drift:
                yq = qexp(np.array([0, 0, self.yaw_drift * self.t])); wq = np.array([torso_q[3], *torso_q[:3]]); wq = qmul(yq, wq); torso_q = np.array([wq[1], wq[2], wq[3], wq[0]], np.float32)
            qpos, qvel, gyro = d.qpos[7:].astype(np.float32).copy(), d.qvel[6:].astype(np.float32).copy(), d.qvel[3:6].astype(np.float32)
        else:
            if k > 0: self._estimate()
            torso_q = self.torso_q.astype(np.float32); qpos, qvel, gyro = self.q_m.astype(np.float32), self.dq_m.astype(np.float32), self.gyro.astype(np.float32)
            self._log()
        pq = d.xquat[self.pelvis].copy() if self.mode == "oracle" else _R2q(self.R_est)   # pelvis attitude, wxyz (true or estimated)
        tgt, kp, kd = self._policy(ref_dof, ref_vel, ref_rot, k, dict(idx=idx, torso_q=torso_q, qpos=qpos, qvel=qvel, gyro=gyro, pq=pq))
        if self.reflex is not None:
            if self.reflex_src == "oracle":
                com = d.subtree_com[0].copy(); cv = d.subtree_linvel[0].copy() if hasattr(d, "subtree_linvel") else d.qvel[0:3]
                mujoco.mj_subtreeVel(m, d); cv = d.subtree_linvel[0].copy()
                feet = [d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE_PT for b in self.ank]; cs = self._contact(); yaw = yaw_of(d.xmat[self.pelvis].reshape(3, 3))
            else:
                com = self.kf.p + self.R_est @ np.zeros(3) + self.com_rel; cv = self.kf.v + self.com_vel_rel
                feet = [self.kf.x[6:9], self.kf.x[9:12]]; cs = self.cs; yaw = yaw_of(self.R_est)
            sup = [f[:2] for f, c in zip(feet, cs) if c] or [f[:2] for f in feet]; sup = np.mean(sup, 0)
            xi = com[:2] + cv[:2] / self.reflex.w0; off, self.eh = self.reflex.offsets(xi, sup, yaw); tgt = tgt + off; self.log["reflex"].append(float(np.abs(off).max()))
        for i in range(m.nu): m.actuator_gainprm[i, 0] = kp[i]; m.actuator_biasprm[i, 1] = -kp[i]; m.actuator_biasprm[i, 2] = -kd[i]
        d.ctrl[:] = tgt
        for j in range(SUB):
            self.apply_push(d)
            mujoco.mj_step(m, d)
            if self.mode != "oracle" and j % 5 == 4: self.sens.sample(d, self._contact())
        self.t += DT

    def episode(self, dof29, push=None, fall_z=0.45, secs=None):
        """track dof29 (50 Hz); push = (t0, duration, force_xyz) applied to the pelvis.  Returns dict."""
        n = len(dof29) if secs is None else min(len(dof29), int(secs / DT)); vel = np.gradient(dof29, DT, axis=0).astype(np.float32); rot = self.reference_from_joints(dof29)
        ref = dof29.astype(np.float32); self.reset(dof29[0]); self.t_push = push; tilt = []; z = []; fell = None; pel = []
        for k in range(n):
            self.step(ref, vel, rot, k); d = self.d; Rb = d.xmat[self.pelvis].reshape(3, 3)
            tilt.append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))))); z.append(d.xpos[self.pelvis][2]); pel.append(d.xpos[self.pelvis].copy())
            if fell is None and (z[-1] < fall_z or tilt[-1] > 60): fell = round(k * DT, 2); break
        return dict(fell=fell, tilt=np.array(tilt), z=np.array(z), pelvis=np.array(pel), log=self.log)


def estimator_scores(log, skip=1.0):
    """RMS errors of the estimates against the simulator truth after `skip` s of warm-up."""
    t = np.array(log["t"]); sel = t >= skip; out = {}
    if not sel.any() or not log["v_est"]: return out
    ve = np.array(log["v_est"])[sel[:len(log["v_est"])]]; vt = np.array(log["v_true"])[sel][:len(ve)]; ve = ve[:len(vt)]
    out["v_rms"] = float(np.sqrt(((ve - vt) ** 2).sum(1).mean())); out["v_rms_true"] = float(np.sqrt((vt ** 2).sum(1).mean()))
    out["z_rms_mm"] = float(1000 * np.sqrt(((np.array(log["z_est"])[sel[:len(log["z_est"])]] - np.array(log["z_true"])[sel][:len(log["z_est"])]) ** 2).mean()))
    out["att_rms_deg"] = float(np.sqrt((np.array(log["att_err"])[sel] ** 2).mean())); out["yaw_end_deg"] = float(log["yaw_err"][-1])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    ref = np.tile(DEFAULT, (500, 1))
    for mode in ("oracle", "raw", "est"):
        t0 = time.time(); r = Robust(mode).episode(ref, secs=10); s = estimator_scores(r["log"])
        print(mode, "fell", r["fell"], "max tilt %.1f" % r["tilt"].max(), "%.1fs" % (time.time() - t0), {k: round(v, 3) for k, v in s.items()})

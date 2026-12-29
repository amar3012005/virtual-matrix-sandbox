"""Gives the ball robot (PickEnv: G1 with hands) the same senses as the balance robot (robust_sonic.py): noisy, late IMU and encoders -> InEKF -> delay prediction -> SONIC.
Nothing is rewritten here: the sensor model, the filter and the predictor are teach/robust.py and teach/predictor.py; this only connects them.

    G1_SENSES=auto:4   Kalman filter always; delay prediction only while the robot is being shoved, sensors 20 ms late
    G1_SENSES=full:4   Kalman filter + delay prediction, sensors 4 x 5 ms = 20 ms late
    G1_SENSES=legs:4   the same, but only legs, waist and body are predicted; the arms use their late readings
    G1_SENSES=kf:4     Kalman filter only, no delay prediction
    G1_SENSES=raw:4    the same late sensors with neither (attitude from the gyro alone)
    unset              the old senses: small noise, no delay

The skill sees the same state as the balance controller; finger readings are late too.  NOT modelled: camera delay, delay that varies, slow motors.
The filter and predictor use the plain G1 model, with the weight of the robot's own hands added; they know nothing about finger motion, the table or the ball in the hand."""
import os, copy, numpy as np, mujoco
from types import SimpleNamespace as NS
from teach.robust import Robust, Sensors, Attitude, HS, _R2q, q2R
from teach.predictor import DelayPredictor
from teach.pm_tracker import SUB

SHOVE = 0.4      # m/s


class Senses(Robust):
    def __init__(self, e, mode="full", latency=4):
        Robust.__init__(self, "raw" if mode == "raw" else "inekf", latency=latency, dq_alpha=0.0)
        self.e = e; self.arms_felt = mode == "legs"; self.on_demand = mode == "auto"; self.alarm = 0; self.age = 0; M = e.m; self.nominal = self.m; self.tau = latency * HS; self.pred = DelayPredictor(copy.deepcopy(self.m), self.fg[0] | self.fg[1]) if mode in ("auto", "full", "legs") else None
        if self.pred: self.own_hands()
        self.feet = [{g for g in range(M.ngeom) if M.geom_bodyid[g] == M.body(s + "_ankle_roll_link").id and M.geom_contype[g]} for s in ("left", "right")]
        self.act = e._sonic_act; again = e._sonic_reset; self.new = True; self.err = []; self.keep_err = False
        def reset(): again(); self.new = True
        e._sonic_reset = reset; e._sonic_act = self.decide; e._physics = self.physics
        e.encoders = lambda: self.now()[0]; e.quat = lambda: self.now()[2]; e.fingers = self.fingers

    def own_hands(self):
        """the plain G1 model has 0.25 kg wrists, ours carry 0.78 kg: lump the open hand into the wrist body, else the predicted elbow speed is badly off"""
        e = self.e; a = e.m; d = mujoco.MjData(a); d.qpos[3] = d.qpos[e.bq + 3] = 1; mujoco.mj_kinematics(a, d); mujoco.mj_comPos(a, d)
        def above(i):
            while i: yield i; i = a.body_parentid[i]
        for s in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
            w = a.body(s).id; ids = [i for i in range(a.nbody) if w in above(i)]; R = d.xmat[w].reshape(3, 3); ms = a.body_mass[ids]; c = (ms[:, None] * d.xipos[ids]).sum(0) / ms.sum(); I = np.zeros((3, 3))
            for i in ids: r = d.xipos[i] - c; Q = d.ximat[i].reshape(3, 3); I += Q @ np.diag(a.body_inertia[i]) @ Q.T + a.body_mass[i] * (r @ r * np.eye(3) - np.outer(r, r))
            lam, V = np.linalg.eigh(R.T @ I @ R); V[:, 2] *= np.sign(np.linalg.det(V)); q = np.zeros(4); mujoco.mju_mat2Quat(q, V.ravel())
            for m in (self.nominal, self.pred.m): b = m.body(s).id; m.body_mass[b] = ms.sum(); m.body_ipos[b] = R.T @ (c - d.xpos[w]); m.body_inertia[b] = lam; m.body_iquat[b] = q
        for m in (self.nominal, self.pred.m): mujoco.mj_setConst(m, mujoco.MjData(m))

    # what the sensors read
    def _contact(self):
        m, d = self.e.m, self.e.d; out = [False, False]; f = np.zeros(6)
        for i in range(d.ncon):
            for j in (0, 1):
                if d.contact[i].geom1 in self.feet[j] or d.contact[i].geom2 in self.feet[j]:
                    mujoco.mj_contactForce(m, d, i, f); out[j] = out[j] or f[0] > 25.
        return out

    def sample(self):
        e = self.e; d = e.d; r = self.rng
        self.sens.sample(NS(sensordata=d.sensordata, qpos=np.r_[np.zeros(7), d.qpos[e.qa]], qvel=np.r_[np.zeros(6), d.qvel[e.va]]), self._contact())
        self.fing = (self.fing + [(d.qpos[e.hq] + r.normal(0, .003, 14), d.actuator_force[e.ha] + r.normal(0, .02, 14))])[-(self.latency + 1):]

    def fingers(self): self.now(); return self.fing[0]

    # an episode starts: forget everything
    def begin(self):
        self.new = False; e = self.e; self.rng = np.random.default_rng([int(e.rng.integers(1 << 31)), 7]); self.sens = Sensors(e.m, self.rng, self.scale, self.latency); self.fing = []
        for _ in range(8): self.sample()
        self.att = Attitude(e.d.xquat[e.pel].copy(), kp=self.att_kp, ki=self.att_ki, gate_deg=self.gate_deg, f_sigma=self.f_sigma, w_sigma=self.w_sigma, correct=self.mode != "raw")
        self.kf = self.ie = self.com_prev = None; self.dq_f = np.zeros(29); self.err = []; self.alarm = self.age = 0
        if self.pred: self.pred.reset()
        self.think(True)

    # once per 20 ms: estimate the state the sensors saw, then predict it forward to now
    def think(self, first=False):
        self._estimate(first=first); S = (np.asarray(self.q_m, float), np.asarray(self.dq_m, float), np.asarray(_R2q(self.R_est)), np.asarray(self.gyro, float)); late = S
        if self.on_demand:      # a shove shows as body speed (Kalman filter): predict from then until 1.5 s after it has calmed down
            self.age += 1; self.alarm = 75 if self.age > 40 and np.linalg.norm(self.kf.v) > SHOVE else max(0, self.alarm - 1)      # the filter's speed is wrong in its first half second
        if self.pred and (self.alarm or not self.on_demand): S = self.pred(self.tau, *S, self.kf.v, self.cs)
        if self.arms_felt:      # the predictor knows no table and no ball: for the arms, which touch things, a late reading beats a wrong guess
            q, dq = S[0].copy(), S[1].copy(); q[15:], dq[15:] = late[0][15:], late[1][15:]; S = (q, dq, *S[2:])
        self.S = S
        if self.keep_err:      # diagnostics only
            d = self.e.d; up = np.array([0, 0, 1.]); T = q2R(d.xquat[self.e.pel]).T @ up
            f = lambda s: (np.degrees(np.sqrt(np.mean((s[0] - d.qpos[self.e.qa]) ** 2))), np.sqrt(np.mean((s[1] - d.qvel[self.e.va]) ** 2)), np.degrees(np.arccos(np.clip((q2R(np.asarray(s[2])).T @ up) @ T, -1, 1))))
            self.err.append(f(late) + f(S))

    def now(self):
        if self.new: self.begin()
        return self.S

    # takes the place of PickEnv's own calls
    def decide(self, P, V, rq, k, *_):
        q, dq, pq, w = self.now(); out = self.act(P, V, rq, k, q, dq, w, pq)
        if self.pred: self.pred.sent(*out)
        return out

    def physics(self):
        for _ in range(SUB // 5): mujoco.mj_step(self.e.m, self.e.d, 5); self.sample()
        self.think()


def fit(e):
    """connect the senses named in G1_SENSES, if any"""
    s = os.environ.get("G1_SENSES")
    if not s: return None
    mode, lat = s.split(":"); assert mode in ("auto", "full", "legs", "kf", "raw"); return Senses(e, mode, int(lat))

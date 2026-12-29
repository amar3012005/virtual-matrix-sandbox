"""NVIDIA GEAR-SONIC (low-latency G1 variant) in plain MuJoCo, same interface as PMTracker.

SONIC is a general motion-tracking foundation policy for the G1: encoder(reference motion) -> 64-d token, decoder(token + proprio history) -> 29 joint actions.
It needs no training here. Observation layout, joint maps, gains, action scale and default pose are ported from NVlabs/GR00T-WholeBodyControl
(gear_sonic_deploy/src/g1/g1_deploy_onnx_ref: policy_parameters.hpp + g1_deploy_onnx_ref.cpp, read before use).  Weights: NVIDIA Open Model License.

Conventions (from that source): 50 Hz policy; policy 'slot' order is the IsaacLab order, hardware/MuJoCo order is the URDF tree (what PMTracker/DEFAULT use).
slot s <-> hardware joint M2I[s].  Reference joint arrays are in slot order.  target[hw i] = default[i] + action[I2M[i]] * scale[i]; PD with kps/kds below.
Encoder mode 'g1' (id 0) reads 10 future frames of joint pos/vel + the 6-D reference root orientation relative to the robot's pelvis.
"""
import os
import numpy as np, mujoco
import onnxruntime as ort
from teach.pm_tracker import PMTracker, DEFAULT, DT, SUB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "third_party", "gear_sonic", "low_latency")
M2I = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
I2M = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28])

W = 10 * 2 * np.pi
ARM = dict(a5020=0.003609725, a7520_14=0.010177520, a7520_22=0.025101925, a4010=0.00425)
EFF = dict(a5020=25.0, a7520_14=88.0, a7520_22=139.0, a4010=5.0)
_t = ["a7520_22", "a7520_22", "a7520_14", "a7520_22", "a5020", "a5020"] * 2 + ["a7520_14", "a5020", "a5020"] + \
     (["a5020"] * 5 + ["a4010"] * 2) * 2
_mult = [1, 1, 1, 1, 2, 2] * 2 + [1, 2, 2] + [1] * 14
KP = np.array([ARM[t] * W * W * m for t, m in zip(_t, _mult)])
KD = np.array([2 * 2.0 * ARM[t] * W * m for t, m in zip(_t, _mult)])
SCALE = np.array([0.25 * EFF[t] / (ARM[t] * W * W) for t in _t])   # per hardware joint

N_ENC, N_DEC, TOK = 1247, 994, 64


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def qconj(q): return np.array([q[0], -q[1], -q[2], -q[3]])


def q2R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def heading_q(q):
    R = q2R(q); yaw = np.arctan2(R[1, 0], R[0, 0]); return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


class SonicPolicy:
    """The SONIC encoder/decoder + history, independent of where the state comes from (true simulator state, or the sensed/estimated one in robust.py).
    Arm measure-and-correct (no training): the policy's soft arm PD lags fast arm motion, so the arm targets are blended toward our exact reference (arm_blend, one step ahead)
    and the arm gains are stiffened (arm_kp).  On the 7 video clips this takes arm-joint tracking error 9.3 -> 3.5 deg with no extra falls (sonic_arms_bench.py)."""
    HIST = 10
    arm_blend, arm_kp = 0.5, 2.5
    ort_threads = 2

    def _sonic_init(self):
        so = ort.SessionOptions(); so.intra_op_num_threads = self.ort_threads
        self.enc = ort.InferenceSession(os.path.join(DIR, "model_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(os.path.join(DIR, "model_decoder.onnx"), so, providers=["CPUExecutionProvider"])
        self.enc_in, self.dec_in = self.enc.get_inputs()[0].name, self.dec.get_inputs()[0].name

    def _sonic_reset(self):
        self.hist = None; self.last_act = np.zeros(29); self.delta = np.array([1.0, 0, 0, 0])

    def _sonic_act(self, ref_pos, ref_vel, ref_rq, k, qpos, qvel, gyro, pq, mode=0, smpl=None):
        """one 50 Hz decision from (hardware-order qpos/qvel, pelvis-frame gyro, pelvis quaternion wxyz); returns hardware-order targets."""
        n = len(ref_pos); pq = np.asarray(pq, np.float64)
        pr = dict(w=np.asarray(gyro, np.float64), q=(np.asarray(qpos, np.float64) - DEFAULT)[M2I], dq=np.asarray(qvel, np.float64)[M2I], a=self.last_act.copy(),
                  g=q2R(pq).T @ np.array([0.0, 0, -1]))
        if self.hist is None:
            self.hist = [pr] * self.HIST; self.delta = qmul(heading_q(pq), qconj(heading_q(ref_rq[0])))
        else:
            self.hist = self.hist[1:] + [pr]
        e = np.zeros(N_ENC, np.float32); e[0] = mode
        anc = lambda i: (lambda R: [R[0, 0], R[0, 1], R[1, 0], R[1, 1], R[2, 0], R[2, 1]])(q2R(qmul(qconj(pq), qmul(self.delta, ref_rq[i]))))
        if mode == 2:   # smpl encoder: 4 frames x (24 root-local SMPL joints | 6-D root orientation | 6 wrist joints); offsets follow observation_config.yaml order
            idx = [min(k + f, n - 1) for f in range(4)]
            e[911:1199] = np.asarray(smpl)[idx].reshape(-1)
            for j, i in enumerate(idx): e[1199 + 6 * j:1199 + 6 * j + 6] = anc(i)
            e[1223:1247] = ref_pos[idx][:, 23:29].reshape(-1)
        else:
            idx = [min(k + f, n - 1) for f in range(self.HIST)]
            e[4:294] = ref_pos[idx].reshape(-1); e[294:584] = ref_vel[idx].reshape(-1)
            for j, i in enumerate(idx): e[584 + 6 * j:584 + 6 * j + 6] = anc(i)
        tok = self.enc.run(None, {self.enc_in: e[None]})[0][0]
        h = self.hist
        o = np.concatenate([tok, np.concatenate([x["w"] for x in h]), np.concatenate([x["q"] for x in h]), np.concatenate([x["dq"] for x in h]),
                            np.concatenate([x["a"] for x in h]), np.concatenate([x["g"] for x in h])]).astype(np.float32)
        act = self.dec.run(None, {self.dec_in: o[None]})[0][0]
        self.last_act = act.astype(np.float64)
        tgt = DEFAULT + act[I2M] * SCALE; kp, kd = KP.copy(), KD.copy()
        if mode == 0 and self.arm_blend > 0:
            tgt[15:] = (1 - self.arm_blend) * tgt[15:] + self.arm_blend * ref_pos[min(k + 1, n - 1)][I2M][15:]
        if self.arm_kp != 1.0: kp[15:] *= self.arm_kp; kd[15:] *= np.sqrt(self.arm_kp)
        return tgt, kp, kd


class Sonic(SonicPolicy, PMTracker):
    """Drop-in for PMTracker.run()/step() with exact simulator state: reference given as hardware-order joints (+ optional root quaternions)."""

    def __init__(self, seed=0):
        PMTracker.__init__(self, seed); self._sonic_init(); m = self.m
        for i in range(m.nu): m.actuator_gainprm[i, 0] = KP[i]; m.actuator_biasprm[i, 1] = -KP[i]; m.actuator_biasprm[i, 2] = -KD[i]

    # reference preparation -------------------------------------------------------------------------------------------------
    def prep(self, dof_hw, root_quat_wxyz=None, vel=None):
        n = len(dof_hw)
        pos = np.asarray(dof_hw, np.float64)[:, M2I]
        v = np.gradient(np.asarray(dof_hw, np.float64), DT, axis=0) if vel is None else np.asarray(vel, np.float64)
        rq = np.tile([1.0, 0, 0, 0], (n, 1)) if root_quat_wxyz is None else np.asarray(root_quat_wxyz, np.float64)
        return pos, v[:, M2I], rq

    def reset(self, dof0):
        super().reset(dof0); self._sonic_reset()

    def step(self, ref_pos, ref_vel, ref_rq, k, noise=0.0, arm_override=None, mode=0, smpl=None):
        m, d = self.m, self.d
        tgt, kp, kd = self._sonic_act(ref_pos, ref_vel, ref_rq, k, d.qpos[7:], d.qvel[6:], d.qvel[3:6], d.xquat[self.pelvis], mode, smpl)
        for i in range(m.nu): m.actuator_gainprm[i, 0] = kp[i]; m.actuator_biasprm[i, 1] = -kp[i]; m.actuator_biasprm[i, 2] = -kd[i]
        d.ctrl[:] = tgt
        for _ in range(SUB): mujoco.mj_step(m, d)
        return tgt, kp, kd

    def run_smpl(self, local_joints, root_quat, lead_s=1.5, hook=None, fall_z=0.45):
        """SONIC smpl mode on a human skeleton sequence (teach/smpl_adapter.smpl_sequence output, 50 Hz).  A standing lead holds the first frame; no retargeting anywhere."""
        L = int(lead_s * 50); J = np.concatenate([np.repeat(local_joints[:1], L, 0), local_joints]); Q = np.concatenate([np.repeat(root_quat[:1], L, 0), root_quat]); n = len(J)
        pos = np.tile(DEFAULT[M2I], (n, 1)); vel = np.zeros_like(pos); self.reset(DEFAULT); act, pel, tl = [], [], []; fell = None
        for k in range(n):
            self.step(pos, vel, Q, k, mode=2, smpl=J); d = self.d; act.append(d.qpos[7:].copy()); pel.append(d.xpos[self.pelvis].copy())
            Rb = d.xmat[self.pelvis].reshape(3, 3); tl.append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))))
            if hook: hook(k, k * DT, self.m, d)
            if fell is None and (d.xpos[self.pelvis][2] < fall_z or tl[-1] > 60): fell = round(k * DT, 2); break
        return dict(actual=np.array(act), pelvis=np.array(pel), tilt_deg=np.array(tl), fell=fell, lead=L)

    def run(self, dof_hw, hook=None, noise=0.0, fall_z=0.45, arm_override=None, root_quat_wxyz=None, mode=0):
        pos, vel, rq = self.prep(dof_hw, root_quat_wxyz)
        n = len(pos); self.reset(np.asarray(dof_hw)[0]); act, pel, tl = [], [], []; fell = None
        for k in range(n):
            self.step(pos, vel, rq, k, noise, arm_override, mode)
            d = self.d; act.append(d.qpos[7:].copy()); pel.append(d.xpos[self.pelvis].copy())
            Rb = d.xmat[self.pelvis].reshape(3, 3); tl.append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))))
            if hook: hook(k, k * DT, self.m, d)
            if fell is None and (d.xpos[self.pelvis][2] < fall_z or tl[-1] > 60): fell = round(k * DT, 2); break
        return dict(actual=np.array(act), pelvis=np.array(pel), tilt_deg=np.array(tl), fell=fell)


def load_example(name="dance_in_da_party_001__A464"):
    """SONIC's own example reference (slot-order joints, root quaternion)."""
    p = os.path.join(ROOT, "third_party", "gear_sonic", "example")
    jp = np.loadtxt(os.path.join(p, "joint_pos.csv"), delimiter=",", skiprows=1)
    jv = np.loadtxt(os.path.join(p, "joint_vel.csv"), delimiter=",", skiprows=1)
    bq = np.loadtxt(os.path.join(p, "body_quat.csv"), delimiter=",", skiprows=1)[:, :4]
    return jp[:, I2M], jv[:, I2M], bq   # back to hardware order for the Sonic.run() interface


if __name__ == "__main__":
    t = Sonic()
    print("encoder in", t.enc.get_inputs()[0].shape, "dec in", t.dec.get_inputs()[0].shape, "out", t.dec.get_outputs()[0].shape)
    r = t.run(np.tile(DEFAULT, (500, 1)))
    print("stand 10 s: fell=%s max tilt %.1f deg, pelvis z %.3f..%.3f, joint err %.2f deg" % (r["fell"], r["tilt_deg"].max(), r["pelvis"][:, 2].min(), r["pelvis"][:, 2].max(), np.degrees(np.abs(r["actual"] - DEFAULT).mean())))
    jp, jv, bq = load_example()
    t = Sonic(); r = t.run(jp, vel=None, root_quat_wxyz=bq) if False else None
    pos, vel, rq = t.prep(jp, bq, jv)
    t.reset(jp[0]); fell = None; err = []
    for k in range(len(pos)):
        t.step(pos, vel, rq, k); d = t.d
        err.append(np.degrees(np.abs(d.qpos[7:] - jp[k]).mean()))
        Rb = d.xmat[t.pelvis].reshape(3, 3)
        if d.xpos[t.pelvis][2] < 0.45 or np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1))) > 60: fell = round(k * DT, 2); break
    print("dance (SONIC's own example, %d frames = %.1f s): fell=%s mean joint error %.2f deg" % (len(pos), len(pos) * DT, fell, np.mean(err)))

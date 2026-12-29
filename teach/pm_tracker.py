"""ProtoMotions G1 whole-body tracker (NVIDIA, unified_pipeline.onnx) in plain MuJoCo on the menagerie 29-DoF G1.

Contract (third_party/protomotions_g1/model/unified_pipeline.yaml, read before use): 50 Hz policy, physics 1 kHz (decimation 20), inputs = reference
torso quaternion (xyzw) + reference joint positions/velocities at policy steps [1,2,4,8] ahead (29 DoF, MuJoCo/URDF order), current torso quaternion,
joint pos/vel, pelvis-local angular velocity, last action.  Outputs joint position targets AND per-joint kp/kd, applied as tau = kp (q_t - q) - kd dq.
There is no root-height or root-velocity command: the reference is purely joint space, so travel/stepping must be present in the joint reference.
"""
import os, sys
import numpy as np, mujoco
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.path.join(ROOT, "third_party", "protomotions_g1", "model", "unified_pipeline.onnx")
XML = os.path.join(ROOT, "third_party", "menagerie_extra", "unitree_g1", "scene.xml")
FUTURE = [1, 2, 4, 8]
DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                    0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0], float)   # 29-DoF default pose (resolved_configs.json default_dof_pos; arms read from the SONIC/yaml family)
DT, SUB = 0.02, 20


def xyzw(q): return np.array([q[1], q[2], q[3], q[0]], np.float32)


class PMTracker:
    def __init__(self, seed=0):
        self.m = mujoco.MjModel.from_xml_path(XML); m = self.m
        m.opt.timestep = DT / SUB
        m.jnt_stiffness[:] = 0; m.dof_damping[:] = 0; m.dof_frictionloss[:] = 0   # the ProtoMotions MuJoCo runner does the same
        self.d = mujoco.MjData(m); self.torso = m.body("torso_link").id; self.pelvis = m.body("pelvis").id
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
        self.out_names = [o.name for o in self.sess.get_outputs()]
        for i in range(m.nu): m.actuator_gainprm[i, :] = 0; m.actuator_biasprm[i, :] = 0; m.actuator_ctrllimited[i] = 0
        self.rng = np.random.default_rng(seed)

    def reference_from_joints(self, dof29, root_quat_wxyz=None):
        """torso quaternion (xyzw) for each reference frame via FK with the pelvis upright (or given)."""
        m, d = self.m, mujoco.MjData(self.m); out = np.zeros((len(dof29), 4), np.float32)
        for k, q in enumerate(dof29):
            d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = q
            if root_quat_wxyz is not None: d.qpos[3:7] = root_quat_wxyz[k]
            mujoco.mj_kinematics(m, d); out[k] = xyzw(d.xquat[self.torso])
        return out

    def reset(self, dof0):
        m, d = self.m, self.d; d.qpos[:] = 0; d.qvel[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = dof0
        mujoco.mj_kinematics(m, d)
        low = min(d.geom_xpos[g, 2] - m.geom_size[g, 0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else d.geom_xpos[g, 2] for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] > 0)
        d.qpos[2] = 0.0 - low + 0.005; mujoco.mj_forward(m, d); self.last_action = np.zeros(29, np.float32)

    def step(self, ref_dof, ref_vel, ref_rot, k, noise=0.0, arm_override=None):
        """one 50 Hz policy step at reference frame k; returns the applied targets."""
        m, d = self.m, self.d; n = len(ref_dof); idx = [min(k + s, n - 1) for s in FUTURE]
        qpos, qvel = d.qpos[7:].astype(np.float32).copy(), d.qvel[6:].astype(np.float32).copy()
        if noise: qpos += self.rng.normal(0, 0.005 * noise, 29).astype(np.float32); qvel += self.rng.normal(0, 0.05 * noise, 29).astype(np.float32)
        inp = {"mimic_future_anchor_rot": ref_rot[idx][None], "mimic_future_dof_pos": ref_dof[idx][None].astype(np.float32), "mimic_future_dof_vel": ref_vel[idx][None].astype(np.float32),
               "current_anchor_rot": xyzw(d.xquat[self.torso])[None], "current_dof_pos": qpos[None], "current_dof_vel": qvel[None],
               "current_root_local_ang_vel": d.qvel[3:6].astype(np.float32)[None], "processed_action_history": self.last_action[None, None]}
        o = dict(zip(self.out_names, self.sess.run(None, inp)))
        tgt, kp, kd = o["joint_pos_targets"][0], o["stiffness_targets"][0], o["damping_targets"][0]
        self.last_action = tgt.astype(np.float32)   # the policy's own history keeps the policy's targets
        if arm_override is not None:   # arms commanded straight from our reference with stiffer PD (legs+waist stay with the policy)
            kp = kp.copy(); kd = kd.copy(); tgt = tgt.copy(); ai = list(range(15, 29))
            a_ = arm_override[2] if len(arm_override) > 2 else 1.0   # blend between the policy's own arm target and ours
            tgt[ai] = (1 - a_) * tgt[ai] + a_ * ref_dof[min(k + 1, n - 1)][ai]
            if arm_override[0] > 0: kp[ai] = arm_override[0]; kd[ai] = arm_override[1]
        for i in range(m.nu): m.actuator_gainprm[i, 0] = kp[i]; m.actuator_biasprm[i, 1] = -kp[i]; m.actuator_biasprm[i, 2] = -kd[i]
        d.ctrl[:] = tgt
        for _ in range(SUB): mujoco.mj_step(m, d)
        return tgt, kp, kd

    def run(self, dof29, hook=None, noise=0.0, fall_z=0.45, arm_override=None, root_quat_wxyz=None):
        """track a (n,29) joint reference at 50 Hz; returns dict with executed joints, pelvis path, fall time."""
        n = len(dof29); vel = np.gradient(dof29, DT, axis=0).astype(np.float32); rot = self.reference_from_joints(dof29, root_quat_wxyz)
        self.reset(dof29[0]); act, pel, tl = [], [], []; fell = None
        for k in range(n):
            self.step(dof29.astype(np.float32), vel, rot, k, noise, arm_override)
            d = self.d; act.append(d.qpos[7:].copy()); pel.append(d.xpos[self.pelvis].copy())
            Rb = d.xmat[self.pelvis].reshape(3, 3); tl.append(float(np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))))
            if hook: hook(k, k * DT, self.m, d)
            if fell is None and (d.xpos[self.pelvis][2] < fall_z or tl[-1] > 60): fell = round(k * DT, 2); break
        return dict(actual=np.array(act), pelvis=np.array(pel), tilt_deg=np.array(tl), fell=fell)


if __name__ == "__main__":
    t = PMTracker(); n = 500
    stand = np.tile(DEFAULT, (n, 1)); r = t.run(stand)
    print("stand 10 s: fell=%s max tilt %.1f deg, pelvis z %.3f..%.3f, drift %.2f m, mean joint error %.2f deg" % (r["fell"], r["tilt_deg"].max(), r["pelvis"][:, 2].min(), r["pelvis"][:, 2].max(), np.linalg.norm(r["pelvis"][-1, :2] - r["pelvis"][0, :2]), np.degrees(np.abs(r["actual"] - stand[:len(r["actual"])]).mean())))


def to29(dof25, lead_frames, blend=60):
    """TWIST 25-DoF reference rows (legs 0-11, waist 12-14, left arm 15-19, right arm 20-24) -> ProtoMotions 29-DoF rows. The standing lead uses this
    tracker's own default pose and eases into the first video frame over `blend` policy steps."""
    out = np.tile(DEFAULT, (len(dof25), 1)); out[:, 0:15] = dof25[:, 0:15]; out[:, 15:20] = dof25[:, 15:20]; out[:, 22:27] = dof25[:, 20:25]
    out[:, 20:22] = 0; out[:, 27:29] = 0
    tgt = out[lead_frames].copy(); out[:lead_frames] = DEFAULT
    for i in range(blend):
        a = (i + 1) / blend; a = a * a * (3 - 2 * a); out[lead_frames + i] = (1 - a) * DEFAULT + a * out[lead_frames + i]
    return out


def run_video(dof29, lead, track, render=None, cam=None, noise=0.0, arm_override=None):
    """Track dof29 (50 Hz) and collect what the imitation report needs: torso-frame arm bone directions, wrist-vs-target gaps, G1 frames."""
    import cv2
    t = PMTracker(); m = t.m; sides = ("left", "right")
    ids = {s: tuple(m.body(f"{s}_{n}").id for n in ("shoulder_pitch_link", "elbow_link", "wrist_roll_link")) for s in sides}
    dirs = {s: [] for s in sides}; gaps = []; rec = []; R = {}
    if render:
        m.vis.global_.offwidth, m.vis.global_.offheight = render[0], render[1]; R["r"] = mujoco.Renderer(m, render[1], render[0]); R["c"] = mujoco.MjvCamera(); R["c"].elevation = -8
    def hook(k, tt, m_, d):
        Rt = d.xmat[t.torso].reshape(3, 3).T; gap = {}
        for s, (sb, eb, wb) in ids.items():
            u = Rt @ (d.xpos[eb] - d.xpos[sb]); v = Rt @ (d.xpos[wb] - d.xpos[eb]); dirs[s].append((u / np.linalg.norm(u), v / np.linalg.norm(v)))
            if tt >= lead and k < len(track[s]): gap[s] = float(np.linalg.norm(Rt @ (d.xpos[wb] - d.xpos[sb]) - track[s][k]))
        gaps.extend(gap.values()); img = None
        if render and k % 2 == 0:
            az, dist = cam(k, tt, d.xpos[t.pelvis][:2]); R["c"].azimuth, R["c"].distance = az, dist; R["c"].lookat[:] = [d.xpos[t.pelvis][0], d.xpos[t.pelvis][1], 0.85]
            R["r"].update_scene(d, camera=R["c"]); img = cv2.cvtColor(R["r"].render(), cv2.COLOR_RGB2BGR).copy()
        if k % 2 == 0: rec.append((tt, img, gap))
    r = t.run(dof29, hook=hook, noise=noise, arm_override=arm_override)
    r.update(dirs={s: np.array(v) for s, v in dirs.items()}, gaps=np.array(gaps), rec=rec); return r

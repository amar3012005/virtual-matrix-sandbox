"""Unitree's pretrained G1 leg policy (unitree_rl_gym, BSD-3, deploy/pre_train/g1/motion.pt) driven in plain MuJoCo.
Observation/action layout and gains copied from deploy/deploy_mujoco/{deploy_mujoco.py,configs/g1.yaml} (read before use).
The policy sees only base angular velocity, gravity direction, a velocity command, the 12 leg joints and a gait clock."""
import os
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "unitree_rl_gym")
POLICY = os.path.join(ROOT, "deploy", "pre_train", "g1", "motion.pt")
KP = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=np.float32)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=np.float32)
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, dtype=np.float32)
ANG_VEL_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
PERIOD, DECIM = 0.8, 10  # gait clock period (s), policy every 10 physics steps of 2 ms = 50 Hz


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


class LegPolicy:
    def __init__(self):
        self.net = torch.jit.load(POLICY, map_location="cpu").eval()
        self.action = np.zeros(12, np.float32)
        self.target = DEFAULT.copy()
        self.obs = np.zeros(47, np.float32)
        self.cmd = np.zeros(3, np.float32)

    def reset(self):
        self.action[:] = 0; self.target = DEFAULT.copy()

    def update(self, qpos_legs, qvel_legs, quat, omega, t):
        o = self.obs
        o[:3] = omega * ANG_VEL_SCALE
        o[3:6] = gravity_orientation(quat)
        o[6:9] = self.cmd * CMD_SCALE
        o[9:21] = qpos_legs - DEFAULT
        o[21:33] = qvel_legs * DOF_VEL_SCALE
        o[33:45] = self.action
        ph = (t % PERIOD) / PERIOD
        o[45], o[46] = np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)
        with torch.no_grad():
            self.action = self.net(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze().astype(np.float32)
        self.target = self.action * ACTION_SCALE + DEFAULT
        return self.target

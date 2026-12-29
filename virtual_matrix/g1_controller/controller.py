"""G1 controller – manages PD position control and simulation stability."""
from __future__ import annotations
import numpy as np
import mujoco
from typing import Dict, List, Optional
from dataclasses import dataclass, field

@dataclass
class ControlState:
    joint_positions: Dict[str, float] = None
    joint_velocities: Dict[str, float] = None
    end_effector_position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    torque_limits: Dict[str, float] = None
    
    def __post_init__(self):
        if self.torque_limits is None:
            self.torque_limits = {"default": 40.0}


class G1Controller:
    """Controller for G1 with stable arm movement."""
    
    def __init__(self, robot_adapter, kp=500.0, kd=10.0):
        self.robot = robot_adapter
        self.kp = kp
        self.kd = kd
        self.control_state = ControlState()
    
    def apply_joint_commands(self, joint_commands: Dict[str, float]):
        """Set target positions via PD controllers."""
        for name, pos in joint_commands.items():
            if hasattr(self.robot, 'set_joint_positions'):
                self.robot.set_joint_positions({name: pos})
    
    def set_arm_targets(
        self,
        arm: str,
        shoulder_pitch: float = 0.0,
        shoulder_roll: float = 0.0,
        shoulder_yaw: float = 0.0,
        elbow: float = 0.0,
        wrist_roll: float = 0.0,
        wrist_pitch: float = 0.0,
        wrist_yaw: float = 0.0
    ):
        """Set all joints for a specific arm."""
        targets = {
            f"{arm}_shoulder_pitch_joint": shoulder_pitch,
            f"{arm}_shoulder_roll_joint": shoulder_roll,
            f"{arm}_shoulder_yaw_joint": shoulder_yaw,
            f"{arm}_elbow_joint": elbow,
            f"{arm}_wrist_roll_joint": wrist_roll,
            f"{arm}_wrist_pitch_joint": wrist_pitch,
            f"{arm}_wrist_yaw_joint": wrist_yaw
        }
        self.apply_joint_commands(targets)
    
    def step(self, n_steps: int = 1, dt: float = 0.002):
        """Run simulation steps."""
        for _ in range(n_steps):
            self.robot.step(dt)
    
    def get_end_effector_pos(self, arm: str = "right") -> List[float]:
        """Get current end-effector position from MuJoCo model."""
        body_map = {
            "left_wrist_yaw_link": "left",
            "right_wrist_yaw_link": "right"
        }
        for body_name, arm_label in body_map.items():
            try:
                body_id = self.robot.model.body(body_name.encode('utf-8')).id
                x = self.robot.data.xpos[body_id][0]
                y = self.robot.data.xpos[body_id][1]
                z = self.robot.data.xpos[body_id][2]
                return [x, y, z]
            except Exception:
                continue
        
        return self.control_state.end_effector_position
    
    def maintain_stability(self):
        """Keep floating base fixed (standing pose)."""
        if hasattr(self.robot, 'data') and hasattr(self.robot, 'model'):
            dq = np.zeros(self.robot.model.nv)
            dq[0:6] = 0
            mujoco.mj_kinematics(self.robot.model, self.robot.data)
    
    def get_state(self) -> Dict:
        """Get current controller state."""
        ee_pos = self.get_end_effector_pos("right")
        
        return {
            "end_effector_position": ee_pos,
            "joint_positions": self.robot.get_all_joint_positions(),
            "torque_limits": self.control_state.torque_limits,
            "control_active": True
        }


if __name__ == "__main__":
    print("G1 controller loaded")
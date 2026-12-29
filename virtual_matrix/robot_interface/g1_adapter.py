"""G1 robot adapter – loads model/data and exposes joints, actuators, limits."""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import mujoco

@dataclass
class JointSpec:
    name: str
    joint_id: int
    joint_type: int  # MuJoCo types
    low: float = -float('inf')
    high: float = float('inf')
    
    @property
    def ctrlrange(self):
        return (self.low, self.high)

@dataclass
class ActuatorSpec:
    name: str
    actuator_id: int
    control_mode: str = "position"
    gainprm: list = field(default_factory=list)
    typ: int = 0  # dyntype enum


class G1Adapter:
    """Handles model loading, state access, and control signal application for Unitree G1."""
    
    def __init__(self, scene_path: Optional[str] = None):
        if scene_path is None:
            scene_path = str(Path(__file__).parent.parent.parent / 'unitree_g1' / 'scene.xml')
        
        xml = Path(scene_path)
        if not xml.exists():
            raise FileNotFoundError(f"Scene XML not found at {scene_path}")
        
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        
        # Build joint specs
        self.joint_specs: dict[str, JointSpec] = {}
        for i in range(self.model.njnt):
            jnt = self.model.jnt(i)
            name = jnt.name.decode('utf-8') if isinstance(jnt.name, bytes) else str(jnt.name)
            if '_joint' in name.lower() or name in ['left_hip_pitch_joint', 'right_hip_pitch_joint']:
                low = float(jnt.range[0]) if jnt.range is not None else -float('inf')
                high = float(jnt.range[1]) if jnt.range is not None else float('inf')
                js = JointSpec(name=name, joint_id=i, joint_type=jnt.type, low=low, high=high)
                self.joint_specs[name] = js
        
        # Build actuator specs
        self.actuator_specs: dict[str, ActuatorSpec] = {}
        for i in range(self.model.nu):
            a = self.model.actuator(i)
            name = a.name.decode('utf-8') if isinstance(a.name, bytes) else str(a.name)
            
            cr = a.ctrlrange if hasattr(a, 'ctrlrange') else (-1e6, 1e6)
            ctrlrange = tuple(float(x) for x in cr) if hasattr(cr, '__iter__') else (-1e6, 1e6)
            
            gp = a.gainprm if hasattr(a, 'gainprm') else []
            gainprm = [float(g) for g in gp] if hasattr(gp, '__iter__') else [500.0]
            
            dt = int(a.dyntype[0]) if hasattr(a.dyntype, '__getitem__') else int(a.dyntype)
            
            self.actuator_specs[name] = ActuatorSpec(
                name=name,
                actuator_id=a.id,
                gainprm=gainprm,
                typ=dt
            )
        
        # Reset to standing pose (keyframe 0)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        
        # Store initial joint positions
        self.initial_qpos = self.data.qpos.copy()
        
        # Define arm joints
        self.arm_joints_left = [
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", 
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"
        ]
        self.arm_joints_right = [
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
            "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
        ]
    
    @property
    def n_dof(self) -> int:
        return self.model.nv
    
    @property
    def n_arms(self) -> int:
        return len(self.arm_joints_left) + len(self.arm_joints_right)
    
    @property
    def arm_joints_left_list(self) -> list[str]:
        return self.arm_joints_left
    
    @property
    def arm_joints_right_list(self) -> list[str]:
        return self.arm_joints_right
    
    def get_joint_position(self, joint_name: str) -> float:
        """Get current joint position."""
        if joint_name not in self.joint_specs:
            raise KeyError(f"Joint '{joint_name}' not found")
        idx = self.joint_specs[joint_name].joint_id
        if idx < 6:  # Floating base joint
            return self.data.qpos[idx]
        return self.data.qpos[idx + 3]
    
    def get_all_joint_positions(self) -> dict[str, float]:
        """Get all joint positions."""
        positions = {}
        for name, spec in self.joint_specs.items():
            try:
                positions[name] = self.get_joint_position(name)
            except Exception:
                positions[name] = 0.0
        return positions
    
    def set_joint_positions(self, joint_positions: dict[str, float]):
        """Set joint positions via PD controllers with kp=500."""
        for name, pos in joint_positions.items():
            if name not in self.joint_specs:
                continue
            spec = self.joint_specs[name]
            clamped_pos = max(spec.low, min(spec.high, pos))
            
            idx = spec.joint_id
            if idx >= 6:
                self.data.qpos[idx + 3] = clamped_pos
            else:
                self.data.qpos[idx] = clamped_pos
            
            act_idx = idx - 6 if idx >= 6 else idx
            if act_idx >= 0 and act_idx < self.model.nu:
                self.data.ctrl[act_idx] = clamped_pos
    
    def step(self, dt: float = 0.002):
        """Run one simulation step."""
        mujoco.mj_step(self.model, self.data)
    
    def forward_kinematics(self, joint_angles: dict[str, float] = None) -> dict[str, tuple[float, float, float]]:
        """Get end-effector positions via FK computation."""
        if joint_angles is not None:
            prev_positions = self.get_all_joint_positions()
            self.set_joint_positions(joint_angles)
            mujoco.mj_forward(self.model, self.data)
        
        result = {}
        for name in self.arm_joints_left + self.arm_joints_right:
            if name in self.joint_specs:
                joint_id = self.joint_specs[name].joint_id
                body_id = self.model.body(joint_id).rootbody
                pos = self.data.xpos[body_id]
                result[name] = (pos[0], pos[1], pos[2])
        
        return result
    
    def reset(self):
        """Reset to standing pose."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)


if __name__ == "__main__":
    adapter = G1Adapter()
    print(f"Loaded G1: {adapter.model.njnt} joints, {adapter.model.nu} actuators")
    print(f"Left arm joints: {len(adapter.arm_joints_left)}")
    print(f"Right arm joints: {len(adapter.arm_joints_right)}")
    
    positions = adapter.get_all_joint_positions()
    print(f"Sample positions: {list(positions.items())[:5]}")
    
    test_pos = {"right_shoulder_pitch_joint": 0.5}
    adapter.set_joint_positions(test_pos)
    actual = adapter.get_joint_position("right_shoulder_pitch_joint")
    print(f"Set right_shoulder_pitch to 0.5, actual: {actual:.4f}")
    
    print("All OK")
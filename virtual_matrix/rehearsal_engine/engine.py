"""Rehearsal engine – simulates candidate actions before execution."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import uuid
import time
import json

@dataclass
class RehearsalResult:
    candidate_id: str = ""
    success: bool = False
    collision_detected: bool = False
    constraint_violations: List[str] = field(default_factory=list)
    final_position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    target_error: float = float('inf')
    simulation_steps: int = 0
    validation_checks: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "candidate_id": self.candidate_id,
            "success": self.success,
            "collision_detected": self.collision_detected,
            "constraint_violations": self.constraint_violations,
            "final_position": self.final_position,
            "target_error": round(self.target_error, 6),
            "simulation_steps": self.simulation_steps
        }

class RehearsalEngine:
    """Executes candidate actions in simulation for validation."""
    
    def __init__(self, robot_adapter, scene_state, validator):
        self.robot = robot_adapter
        self.scene = scene_state
        self.validator = validator
        self.results: List[RehearsalResult] = []
    
    def rehearse_candidate(
        self,
        trajectory_waypoints,
        target_pose: List[float],
        candidate_id: str = None
    ) -> RehearsalResult:
        """Run a simulated trial of a candidate trajectory."""
        if candidate_id is None:
            candidate_id = str(uuid.uuid4())[:8]
        
        result = RehearsalResult(candidate_id=candidate_id)
        steps_completed = 0
        
        for i, wp in enumerate(trajectory_waypoints):
            try:
                # Apply joint commands
                if hasattr(wp, 'joint_positions'):
                    qp = wp.joint_positions
                    
                    # Use G1-specific joint mapping
                    self.robot.set_joint_positions({
                        "right_shoulder_pitch_joint": float(qp[0]),
                        "right_shoulder_roll_joint": float(qp[1]),
                        "right_shoulder_yaw_joint": float(qp[2]),
                        "right_elbow_joint": float(qp[3]),
                        "right_wrist_roll_joint": float(qp[4]),
                        "right_wrist_pitch_joint": float(qp[5]),
                        "right_wrist_yaw_joint": float(qp[6])
                    })
                
                # Step simulation (multiple sub-steps for stability)
                for _ in range(10):
                    self.robot.step(0.002)
                
                steps_completed += 1
                
                # Check collisions against scene
                pos = wp.position if hasattr(wp, 'position') else [0.0, 0.0, 0.0]
                for obj_name, obj_data in self.scene.objects.items():
                    dist = sum((pos[j] - obj_data.position[j])**2 for j in range(min(3, len(pos))))**0.5
                    if dist < 0.1:  # 10cm proximity threshold
                        result.collision_detected = True
                        result.constraint_violations.append(f"Collision with {obj_name}")
                
                result.final_position = pos
            
            except Exception as e:
                result.constraint_violations.append(f"Simulation error at step {i}: {str(e)}")
        
        result.simulation_steps = steps_completed
        
        # Calculate target error
        if target_pose and result.final_position:
            result.target_error = sum(
                (result.final_position[i] - target_pose[i])**2 
                for i in range(min(3, len(target_pose)))
            )**0.5
        
        # Determine success
        result.success = (
            not result.collision_detected and
            len(result.constraint_violations) == 0 and
            result.target_error < 0.1  # Within tolerance
        )
        
        self.results.append(result)
        return result
    
    def rehearse_multiple_candidates(
        self,
        candidates: List[List]
    ) -> List[RehearsalResult]:
        """Rehearse multiple candidate trajectories."""
        results = []
        for i, traj in enumerate(candidates):
            result = self.rehearse_candidate(
                traj,
                target_pose=getattr(traj[0], 'target', [0, 0, 0]),
                candidate_id=f"cand_{i}"
            )
            results.append(result)
        return results
    
    def get_best_candidate(self) -> Optional[RehearsalResult]:
        """Return the best rehearsal result."""
        successful = [r for r in self.results if r.success]
        if successful:
            return min(successful, key=lambda r: r.target_error)
        return None if self.results else None


if __name__ == "__main__":
    print("Rehearsal engine loaded")
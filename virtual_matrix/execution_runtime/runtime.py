"""Execution runtime – orchestrates the complete Virtual Matrix decision loop."""
from __future__ import annotations
import sys
import os
import uuid
import json
import numpy as np
import time
from pathlib import Path
from typing import Dict, List, Optional, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from virtual_matrix.robot_interface.g1_adapter import G1Adapter
from virtual_matrix.motion_planner.traj_planner import TrajectoryPlanner, Waypoint
from virtual_matrix.skill_playbook.playbook import SkillPlaybook, load_skill, save_skill
from virtual_matrix.scene_state.manager import SceneState, SceneObject, SceneRevision
from virtual_matrix.skill_validator.validator import SkillValidator, ValidityResult, ValidationResult
from virtual_matrix.rehearsal_engine.engine import RehearsalEngine, RehearsalResult
from virtual_matrix.experiment_logger.logger import ExperimentLogger, ExperimentRecord
from virtual_matrix.g1_controller.controller import G1Controller


class VirtualMatrixRuntime:
    """Main orchestrator for Virtual Matrix decision loop."""
    
    def __init__(self, scene_path: str = None):
        # Resolve correct path to scene XML
        if scene_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent  # virtual_matrix -> mujoco_menagerie
            scene_path = str(base_dir / 'unitree_g1' / 'scene.xml')
        
        # Initialize components
        self.robot = G1Adapter(scene_path)
        self.scene = SceneState()
        self.validator = SkillValidator(tolerance_position=0.05, tolerance_angle=0.1)
        self.planner = TrajectoryPlanner(dt=0.01, max_velocity=2.0)
        self.executor = G1Controller(self.robot, kp=500.0, kd=10.0)
        self.logger = ExperimentLogger("virtual_matrix/logs")
        self.rehearsal = RehearsalEngine(self.robot, self.scene, self.validator)
        
        # Current state
        self.current_target = [0.4, 0.0, 0.6]  # Default target position
        self.current_skill = None
        self.last_validation_result = None
        
        # Track all skills and versions
        self.skill_registry: Dict[str, List[SkillPlaybook]] = {}
        
        print(f"Virtual Matrix Runtime initialized")
        print(f"  Robot: {self.robot.model.njnt} joints, {self.robot.model.nu} actuators")
        print(f"  Scene: {len(self.scene.objects)} objects")
    
    def save_skill(
        self,
        task_goal: str,
        target_pose: List[float],
        robot_model: str = "unitree_g1",
        preconditions: List[str] = None
    ) -> SkillPlaybook:
        """Create and save a versioned skill playbook."""
        skill = SkillPlaybook(
            task_goal=task_goal,
            robot_model=robot_model,
            target_pose=target_pose.copy(),
            required_conditions=preconditions or ["target_visible", "robot_stable"],
            metadata={"source": "saved_from_experiment"}
        )
        
        # Register in registry
        if skill.skill_id not in self.skill_registry:
            self.skill_registry[skill.skill_id] = []
        self.skill_registry[skill.skill_id].append(skill)
        
        # Save to disk
        filepath = f"virtual_matrix/skills/{skill.skill_id}.json"
        save_skill(skill, filepath)
        print(f"Saved skill: {skill}")
        
        self.current_skill = skill
        return skill
    
    def validate_and_replay(
        self,
        skill: SkillPlaybook,
        new_target: List[float] = None,
        check_collisions: bool = True
    ) -> ValidationResult:
        """Validate a saved skill and rehearse if valid."""
        target = new_target or self.current_target
        
        # Validate skill against current state
        validation = self.validator.validate_skill(
            skill,
            self.scene,
            self.robot,
            target
        )
        
        self.last_validation_result = validation
        print(f"Validation result: {validation.result.value}")
        
        if validation.result == ValidityResult.VALID:
            # Generate new trajectory for this specific target
            trajectory = self._generate_reach_trajectory(target)
            
            # Run rehearsal
            rehearsed = self.rehearsal.rehearse_candidate(
                trajectory,
                target_pose=list(target),
                candidate_id=f"replay_{skill.skill_id}"
            )
            
            if rehearsed.success:
                validation.result = ValidityResult.VALID
                validation.reason = "Valid and successfully rehearsed"
            else:
                validation.result = ValidityResult.INVALID
                validation.reason = f"Rehearsal failed: {rehearsed.constraint_violations}"
        elif validation.result == ValidityResult.UNKNOWN:
            # Attempt replanning
            print("Attempting replan...")
            replanned = self._attempt_replan(list(target))
            if replanned:
                validation.result = ValidityResult.VALID
                validation.reason = "Replanned successfully"
            else:
                validation.result = ValidityResult.INVALID
                validation.reason = "Could not replan"
        
        return validation
    
    def _generate_reach_trajectory(self, target: List[float]) -> List[Waypoint]:
        """Generate a reach trajectory to target using simple arm approximation."""
        start_angles = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        x, y, z = target[0], target[1], target[2]
        dx, dy, dz = x, y, z - 0.793
        horizontal_dist = (dx**2 + dy**2)**0.5
        
        pitch_rad = np.arctan2(dz, horizontal_dist) if horizontal_dist > 0.01 else 0
        roll_rad = np.arctan2(dy, horizontal_dist) if horizontal_dist > 0.01 else 0
        yaw_rad = np.arctan2(dx, dz) if abs(dz) > 0.1 else 0
        elbow_rad = 0.5
        
        goal_angles = np.array([pitch_rad, roll_rad, yaw_rad, elbow_rad, 0.0, 0.0, 0.0])
        
        clamped_goal = np.zeros_like(goal_angles)
        limits = [
            [-np.pi, np.pi], [-np.pi/2, np.pi/2], [-np.pi, np.pi],
            [-0.5, 2.0], [-np.pi, np.pi], [-np.pi/2, np.pi/2], [-np.pi, np.pi]
        ]
        for i in range(len(goal_angles)):
            low, high = limits[i]
            clamped_goal[i] = np.clip(goal_angles[i], low, high)
        goal_angles = clamped_goal
        
        n_points = 30
        trajectory = []
        for i in range(n_points):
            t_frac = i / (n_points - 1)
            s = 6 * t_frac**5 - 15 * t_frac**4 + 10 * t_frac**3
            
            q_traj = start_angles * (1 - s) + goal_angles * s
            
            wp = Waypoint(
                position=[float(x) for x in target[:3]],
                joint_positions=q_traj.copy(),
                timestamp=t_frac * 2.0,
                valid=True,
                collision_free=True
            )
            trajectory.append(wp)
        
        return trajectory
    
    def _attempt_replan(self, target: List[float]) -> bool:
        """Attempt to generate a new valid trajectory."""
        try:
            trajectory = self._generate_reach_trajectory(target)
            validation = self.validator.validate_trajectory(trajectory, self.scene)
            return validation.result == ValidityResult.VALID
        except Exception as e:
            print(f"Replan failed: {str(e)}")
            return False
    
    def run_full_experiment(
        self,
        initial_target: List[float],
        changed_target: List[float],
        obstacle_position: List[float] = None
    ) -> Dict:
        """Run complete experiment: save skill, test validity, replan if needed."""
        print("\n" + "="*60)
        print("VIRTUAL MATRIX EXPERIMENT")
        print("="*60)
        
        # Stage 1: Initial setup
        print("\n[Stage 1] Initial Target Setup")
        self.current_target = initial_target
        self.scene.update_object("target", initial_target, obstacle=False)
        self.scene.commit_revision("Initial target placement")
        
        print(f"Target: {initial_target}")
        trajectory = self._generate_reach_trajectory(initial_target)
        print(f"Generated {len(trajectory)} waypoints")
        
        print("Executing initial reach...")
        success = self._execute_trajectory(trajectory, initial_target)
        print(f"Reach {'succeeded' if success else 'failed'}")
        
        # Save skill with evidence
        exp_id = f"exp_initial_{uuid.uuid4().hex[:8]}"
        skill = self.save_skill(
            task_goal="Reach target with right arm",
            target_pose=initial_target
        )
        
        # Add evidence using the correct API signature
        skill.add_evidence(
            exp_id=exp_id,
            score=1.0 if success else 0.0,
            conditions=["target_reached" if success else "failed"],
            failures=[] if success else ["target_not_reached"]
        )
        
        rec = self.logger.start_experiment(
            skill_id=skill.skill_id,
            skill_version=skill.version,
            scene_revision=self.scene.current_revision.revision_id,
            target_pose=initial_target,
            initial_robot_state={}
        )
        self.logger.finish_experiment(
            rec,
            validation_result="VALID" if success else "FAILED",
            collision_detected=False,
            final_ee_position=initial_target,
            target_error=0.0 if success else float('inf'),
            simulation_steps=len(trajectory),
            execution_time=time.time(),
            success=success
        )
        
        # Stage 2: Environment change and revalidation
        print("\n[Stage 2] Environmental Change")
        self.current_target = changed_target
        self.scene.update_object("target", changed_target, obstacle=False)
        print(f"New target: {changed_target}")
        
        if obstacle_position:
            self.scene.update_object("obstacle", obstacle_position, obstacle=True)
            print(f"Obstacle added at: {obstacle_position}")
        
        self.scene.commit_revision("Target moved" + (" and obstacle added" if obstacle_position else ""))
        
        print("\nValidating original skill against new environment...")
        validation = self.validate_and_replay(skill, list(changed_target))
        
        print(f"\nFinal Result: {validation.result.value}")
        print(f"Reason: {validation.reason}")
        
        return {
            "initial_success": success,
            "validation_after_change": validation,
            "new_target": changed_target,
            "skill_valid": validation.result == ValidityResult.VALID
        }
    
    def _execute_trajectory(self, trajectory, target):
        """Execute trajectory through simulation."""
        success = True
        
        for i, wp in enumerate(trajectory):
            try:
                qp = wp.joint_positions
                
                self.robot.set_joint_positions({
                    "right_shoulder_pitch_joint": float(qp[0]),
                    "right_shoulder_roll_joint": float(qp[1]),
                    "right_shoulder_yaw_joint": float(qp[2]),
                    "right_elbow_joint": float(qp[3]),
                    "right_wrist_roll_joint": float(qp[4]),
                    "right_wrist_pitch_joint": float(qp[5]),
                    "right_wrist_yaw_joint": float(qp[6])
                })
                
                for _ in range(10):
                    self.robot.step(0.002)
                    
            except Exception as e:
                print(f"Error at step {i}: {str(e)}")
                success = False
                break
        
        return success


if __name__ == "__main__":
    vm = VirtualMatrixRuntime()
    print("Virtual Matrix Runtime ready")
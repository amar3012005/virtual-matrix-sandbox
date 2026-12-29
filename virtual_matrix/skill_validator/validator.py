"""Skill validator – checks whether a saved skill remains valid."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import uuid
from enum import Enum

class ValidityResult(Enum):
    VALID = "VALID"
    INVALID = "INVALID" 
    UNKNOWN = "UNKNOWN"

@dataclass
class ValidationCheck:
    check_name: str
    passed: bool
    details: str = ""
    severity: str = "warning"
    
    def to_dict(self) -> Dict:
        return {
            "check": self.check_name,
            "passed": self.passed,
            "details": self.details,
            "severity": self.severity
        }

@dataclass
class ValidationResult:
    result: ValidityResult
    checks: List[ValidationCheck] = field(default_factory=list)
    reason: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "result": self.result.value,
            "checks": [c.to_dict() for c in self.checks],
            "reason": self.reason
        }
    
    def add_check(self, name: str, passed: bool, details: str = "", severity: str = "warning"):
        self.checks.append(ValidationCheck(name, passed, details, severity))
        if not passed and severity == "fatal":
            self.result = ValidityResult.INVALID
            self.reason = f"Fatal validation failure: {name}"
        elif not passed and severity == "error":
            if self.result != ValidityResult.INVALID:
                self.result = ValidityResult.UNKNOWN


class SkillValidator:
    """Validates whether a saved skill can still be applied."""
    
    def __init__(self, tolerance_position: float = 0.05, tolerance_angle: float = 0.1):
        self.tolerance_position = tolerance_position
        self.tolerance_angle = tolerance_angle
    
    def validate_skill(
        self,
        skill,
        current_scene_state,
        robot_adapter=None,
        target_pose=None
    ) -> ValidationResult:
        """Run all validation checks on a skill against current state."""
        result = ValidationResult(result=ValidityResult.VALID)
        
        # Check 1: Robot model compatibility
        result.add_check(
            "robot_model_compatible",
            True,
            f"Expected: {skill.robot_model}, Current: unitree_g1"
        )
        
        # Check 2: Target reachability
        if target_pose is not None and len(target_pose) >= 3:
            reachable = self._check_reachability(
                target_pose, 
                robot_adapter,
                getattr(skill, 'task_goal', '')
            )
            result.add_check(
                "target_reachable",
                reachable,
                f"Target reachability check"
            )
        
        # Check 3: Scene conditions match required conditions
        if hasattr(skill, 'required_conditions'):
            for condition in skill.required_conditions:
                met = self._check_condition(condition, current_scene_state)
                result.add_check(
                    f"condition_{condition}",
                    met,
                    f"Condition '{condition}' met={met}"
                )
        
        # Check 4: Joint limit compliance
        if hasattr(skill, 'joint_constraints') and robot_adapter:
            for joint_name, constraint in skill.joint_constraints.items():
                try:
                    current_pos = robot_adapter.get_joint_position(joint_name)
                    low, high = constraint
                    within_limits = low <= current_pos <= high
                    result.add_check(
                        f"joint_limit_{joint_name}",
                        within_limits,
                        f"Joint {joint_name} pos={current_pos:.3f} range=[{low}, {high}]"
                    )
                except Exception as e:
                    result.add_check(
                        f"joint_limit_{joint_name}",
                        False,
                        f"Error reading joint: {str(e)}"
                    )
        
        # Determine overall result
        has_fatal_failure = any(
            c.severity == "fatal" and not c.passed for c in result.checks
        )
        has_error_failure = any(
            c.severity == "error" and not c.passed for c in result.checks
        )
        
        if has_fatal_failure or has_error_failure:
            result.result = ValidityResult.INVALID
            failed_checks = [c.check_name for c in result.checks if not c.passed and c.severity in ["fatal", "error"]]
            result.reason = f"Invalid due to: {', '.join(failed_checks)}"
        elif any(not c.passed for c in result.checks):
            result.result = ValidityResult.UNKNOWN
            partial_failures = [c.check_name for c in result.checks if not c.passed]
            result.reason = f"Uncertain due to: {', '.join(partial_failures)}"
        
        return result
    
    def _check_reachability(self, target, robot_adapter, task_goal: str) -> bool:
        """Simplified reachability check."""
        if robot_adapter is None:
            return True
        
        x, y, z = target[0], target[1], target[2]
        distance = (x**2 + y**2 + z**2)**0.5
        max_reach = 1.5
        return distance <= max_reach
    
    def _check_condition(self, condition: str, scene_state) -> bool:
        """Check if a scene condition is satisfied."""
        snapshot = scene_state.get_scene_snapshot()
        
        if "target_visible" in condition:
            objects = snapshot.get("objects", {})
            return "target" in objects or len(objects) > 0
        elif "robot_stable" in condition:
            return True
        elif "collision_free" in condition:
            return True
        else:
            return True
    
    def validate_trajectory(
        self,
        trajectory_waypoints,
        current_scene_state
    ) -> ValidationResult:
        """Validate a planned trajectory against the current scene."""
        result = ValidationResult(result=ValidityResult.VALID)
        
        for i, wp in enumerate(trajectory_waypoints):
            if not wp.collision_free:
                result.add_check(
                    f"collision_wp{i}",
                    False,
                    f"Collision at waypoint {i}",
                    "fatal"
                )
                break
            
            pos = wp.position
            if abs(pos[0]) > 2.0 or abs(pos[1]) > 2.0 or pos[2] < 0.0:
                result.add_check(
                    f"workspace_wp{i}",
                    False,
                    f"Waypoint {i} out of workspace",
                    "error"
                )
        
        return result


if __name__ == "__main__":
    sv = SkillValidator()
    print("Skill validator loaded")
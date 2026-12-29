"""Skill playbook – versioned, inspectable skill definitions."""
from __future__ import annotations
import json
import uuid
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Optional, List, Dict
from datetime import datetime

SKILL_SCHEMA_VERSION = "1.0"

def load_skill(filepath: str) -> SkillPlaybook:
    """Load a skill from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return SkillPlaybook.from_dict(data)

def save_skill(skill: SkillPlaybook, filepath: str):
    """Save a skill to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(skill.to_dict(), f, indent=2)

@dataclass
class ValidationEvidence:
    experiment_id: str
    score: float
    conditions_met: List[str]
    failures: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    scene_revision: str = "initial"

@dataclass
class SkillPlaybook:
    skill_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    version: str = SKILL_SCHEMA_VERSION
    task_goal: str = ""
    robot_model: str = "unitree_g1"
    required_conditions: List[str] = field(default_factory=list)
    target_pose: Optional[List[float]] = None
    preconditions: List[str] = field(default_factory=list)
    joint_constraints: Dict[str, List[float]] = field(default_factory=dict)
    workspace_constraints: Dict[str, List[float]] = field(default_factory=dict)
    collision_constraints: List[str] = field(default_factory=list)
    execution_strategy: str = "trajectory_follow"
    success_criteria: List[str] = field(default_factory=list)
    evidence: List[ValidationEvidence] = field(default_factory=list)
    recovery_actions: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_evidence(self, exp_id: str, score: float, conditions: List[str], failures: List[str]):
        """Append validation evidence."""
        ev = ValidationEvidence(
            experiment_id=exp_id,
            score=score,
            conditions_met=conditions,
            failures=failures
        )
        self.evidence.append(ev)
        self.updated_at = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary for JSON storage."""
        return {
            "skill_id": self.skill_id,
            "version": self.version,
            "task_goal": self.task_goal,
            "robot_model": self.robot_model,
            "required_conditions": self.required_conditions,
            "target_pose": self.target_pose,
            "preconditions": self.preconditions,
            "joint_constraints": self.joint_constraints,
            "workspace_constraints": self.workspace_constraints,
            "collision_constraints": self.collision_constraints,
            "execution_strategy": self.execution_strategy,
            "success_criteria": self.success_criteria,
            "evidence_count": len(self.evidence),
            "recovery_actions": self.recovery_actions,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'SkillPlaybook':
        """Deserialize from dictionary."""
        return cls(
            skill_id=data.get("skill_id", str(uuid.uuid4())[:8]),
            version=data.get("version", SKILL_SCHEMA_VERSION),
            task_goal=data.get("task_goal", ""),
            robot_model=data.get("robot_model", "unitree_g1"),
            required_conditions=data.get("required_conditions", []),
            target_pose=data.get("target_pose"),
            preconditions=data.get("preconditions", []),
            joint_constraints=data.get("joint_constraints", {}),
            workspace_constraints=data.get("workspace_constraints", {}),
            collision_constraints=data.get("collision_constraints", []),
            execution_strategy=data.get("execution_strategy", "trajectory_follow"),
            success_criteria=data.get("success_criteria", []),
            recovery_actions=data.get("recovery_actions", []),
            metadata=data.get("metadata", {})
        )
    
    def __repr__(self):
        return f"SkillPlaybook(id={self.skill_id}, goal='{self.task_goal}', v{self.version}, {len(self.evidence)} evidences)"

if __name__ == "__main__":
    sp = SkillPlaybook(
        task_goal="Reach target with selected arm",
        preconditions=["target_visible", "robot_stable"]
    )
    print(f"Created skill: {sp}")

"""Experiment logger – structured evidence recording."""
from __future__ import annotations
import json
import uuid
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any
from datetime import datetime

@dataclass
class ExperimentRecord:
    experiment_id: str = field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:8]}")
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    skill_id: str = ""
    skill_version: str = ""
    robot_model: str = "unitree_g1"
    scene_revision: str = ""
    initial_robot_state: Dict[str, float] = field(default_factory=dict)
    target_pose: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    trajectory_length: int = 0
    validation_result: str = "UNKNOWN"
    collision_detected: bool = False
    final_ee_position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    target_error: float = float('inf')
    simulation_steps: int = 0
    execution_time: float = 0.0
    success: bool = False
    failure_reason: str = ""
    validation_details: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def save(self, filepath: str):
        """Save record to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, filepath: str) -> 'ExperimentRecord':
        """Load record from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class ExperimentLogger:
    """Manages experiment records and evidence storage."""
    
    def __init__(self, log_dir: str = "virtual_matrix/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[ExperimentRecord] = []
    
    def start_experiment(
        self,
        skill_id: str,
        skill_version: str,
        robot_model: str = "unitree_g1",
        scene_revision: str = "initial",
        initial_robot_state: Dict = None,
        target_pose: List[float] = None
    ) -> ExperimentRecord:
        """Initialize a new experiment record."""
        rec = ExperimentRecord(
            skill_id=skill_id,
            skill_version=skill_version,
            robot_model=robot_model,
            scene_revision=scene_revision,
            initial_robot_state=initial_robot_state or {},
            target_pose=target_pose or [0.0, 0.0, 0.0]
        )
        self.records.append(rec)
        return rec
    
    def finish_experiment(
        self,
        record: ExperimentRecord,
        validation_result: str,
        collision_detected: bool,
        final_ee_position: List[float],
        target_error: float,
        simulation_steps: int,
        execution_time: float,
        success: bool,
        failure_reason: str = "",
        validation_details: List[Dict] = None
    ):
        """Complete an experiment record."""
        record.validation_result = validation_result
        record.collision_detected = collision_detected
        record.final_ee_position = final_ee_position
        record.target_error = target_error
        record.simulation_steps = simulation_steps
        record.execution_time = execution_time
        record.success = success
        record.failure_reason = failure_reason
        record.validation_details = validation_details or []
        
        # Auto-save
        filepath = self.log_dir / f"{record.experiment_id}.json"
        record.save(str(filepath))
    
    def get_summary(self) -> Dict:
        """Get summary statistics across all experiments."""
        if not self.records:
            return {"total": 0}
        
        total = len(self.records)
        successful = sum(1 for r in self.records if r.success)
        failed = total - successful
        avg_error = (sum(r.target_error for r in self.records) / total) if total > 0 else float('inf')
        collisions = sum(1 for r in self.records if r.collision_detected)
        
        return {
            "total_experiments": total,
            "successful": successful,
            "failed": failed,
            "success_rate": round(successful / total * 100, 1),
            "avg_target_error": round(avg_error, 6),
            "collisions_detected": collisions
        }
    
    def list_records(self) -> List[Dict]:
        """List all experiment records with minimal info."""
        return [{
            "id": r.experiment_id,
            "timestamp": r.timestamp,
            "skill_id": r.skill_id,
            "target_error": r.target_error,
            "success": r.success,
            "validation": r.validation_result
        } for r in self.records]


if __name__ == "__main__":
    logger = ExperimentLogger("virtual_matrix/logs")
    print("Experiment logger loaded")
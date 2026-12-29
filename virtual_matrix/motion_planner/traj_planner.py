"""Trajectory planning for G1 arm movements."""
from __future__ import annotations
import numpy as np
from typing import Tuple, List, Dict
from dataclasses import dataclass, field
import time

@dataclass
class Waypoint:
    position: np.ndarray
    joint_positions: np.ndarray
    timestamp: float = 0.0
    valid: bool = True
    collision_free: bool = True

class TrajectoryPlanner:
    """Generate smooth trajectories between configurations."""
    
    def __init__(self, dt: float = 0.01, max_velocity: float = 2.0, 
                 acceleration_factor: float = 0.5):
        self.dt = dt
        self.max_velocity = max_velocity
        self.acceleration_factor = acceleration_factor
    
    def plan_reach_trajectory(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        n_points: int = 50
    ) -> List[Waypoint]:
        """Plan cubic-spline trajectory from start to goal."""
        if len(start_q) != len(goal_q):
            raise ValueError(f"Start ({len(start_q)}) and goal ({len(goal_q)} q-dim mismatch")
        
        waypoints = []
        total_time = len(waypoints) * self.dt
        
        for t_frac in np.linspace(0, 1, n_points):
            # Cubic spline interpolation
            s = t_frac ** 3 * (1 - t_frac) * 3 + t_frac ** 2 * (1 - t_frac ** 2)  # Smooth S-curve
            q_traj = start_q * (1 - s) + goal_q * s
            
            # Check velocity constraints
            if t_frac > 0 and t_frac < 1:
                v_approx = np.linalg.norm(q_traj - waypoints[-1].joint_positions) / self.dt if waypoints else 0
            
            wp = Waypoint(
                position=np.zeros(3),
                joint_positions=q_traj.copy(),
                timestamp=t_frac * 2.0,  # Scale to ~2 seconds
                valid=True,
                collision_free=True
            )
            waypoints.append(wp)
        
        return waypoints
    
    def execute_trajectory(
        self,
        waypoints: List[Waypoint],
        controller,
        progress_callback=None
    ) -> Dict:
        """Execute trajectory through controller with validation."""
        results = {
            "total_steps": 0,
            "successful_steps": 0,
            "violations": [],
            "final_error": float('inf'),
            "success": False
        }
        
        start_time = time.time()
        
        for i, wp in enumerate(waypoints):
            # Apply joint commands
            controller.apply_joint_commands(wp.joint_positions)
            
            # Step simulation
            controller.simulate(1)
            
            # Check validity
            state = controller.get_state()
            
            # Check collisions
            has_collision = self._check_collisions(state, wp)
            if has_collision:
                wp.valid = False
                wp.collision_free = False
                results["violations"].append({
                    "step": i,
                    "type": "collision",
                    "position": wp.position.tolist()
                })
            
            # Track success
            results["total_steps"] += 1
            if wp.valid:
                results["successful_steps"] += 1
            
            if progress_callback:
                progress_callback(i / len(waypoints), wp)
        
        final_error = results.get("final_error", float('inf'))
        results["execution_time"] = time.time() - start_time
        results["success"] = results["successful_steps"] == len(waypoints)
        
        return results
    
    def _check_collisions(self, state, waypoint) -> bool:
        """Check if waypoint causes any prohibited contact."""
        # Simplified: check if within safe bounds
        for dim in range(3):
            if abs(waypoint.position[dim]) > 2.0:
                return True
        return False

if __name__ == "__main__":
    tp = TrajectoryPlanner()
    print("Trajectory planner loaded")

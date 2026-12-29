"""Inverse kinematics solver for G1 arm reaching tasks."""
from __future__ import annotations
import numpy as np
from typing import Optional, Tuple
import math

def solve_ik_panda_g1(
    target_pose: np.ndarray,
    current_qpos: np.ndarray,
    joint_limits: np.ndarray,
    arm: str = "left",
    tolerance: float = 0.01,
    max_iterations: int = 100
) -> np.ndarray:
    """
    Solve IK using damped least squares.
    
    Args:
        target_pose: [x, y, z] in world coordinates
        current_qpos: Current joint positions for active DOF
        joint_limits: Array of [low, high] for each active joint
        arm: 'left' or 'right'
        tolerance: Position tolerance for convergence
        max_iterations: Maximum iterations
    
    Returns:
        Optimized joint positions or None if unreachable
    """
    # Active joints based on arm selection
    active_indices = _get_active_joint_indices(arm)
    
    if current_qpos.shape[0] != len(active_indices):
        raise ValueError(f"Expected {len(active_indices)} joint positions, got {current_qpos.shape[0]}")
    
    best_result = None
    best_error = float('inf')
    
    for seed_offset in [-0.3, 0, 0.3]:
        q_init = current_qpos.copy() + seed_offset * 0.2
        q_clamped = np.clip(q_init, joint_limits[:, 0], joint_limits[:, 1])
        
        result = _dls_solve(target_pose, q_clamped, active_indices, joint_limits, tolerance, max_iterations)
        if result is not None:
            error = np.linalg.norm(_fk_check(result, arm) - target_pose)
            if error < best_error:
                best_error = error
                best_result = result
    
    return best_result if best_error <= tolerance else None

def _dls_solve(target, q_current, active_indices, limits, tol, max_iter):
    """Damped least squares IK solver."""
    q = q_current.copy()
    alpha = 0.01  # Damping factor
    
    for _ in range(max_iter):
        # Compute Jacobian numerically
        J = _compute_jacobian(q, active_indices, delta=0.01)
        
        target_current = _fk_from_q(q, active_indices)
        diff = target - target_current
        
        error = np.linalg.norm(diff)
        if error < tol:
            return q
        
        # DLS solution
        JtJ = J.T @ J
        damping = alpha * alpha * np.eye(JtJ.shape[0])
        try:
            delta_q = np.linalg.solve(JtJ + damping, J.T @ diff)
        except np.linalg.LinAlgError:
            return None
        
        q_new = q + delta_q
        q_new = np.clip(q_new, limits[:, 0], limits[:, 1])
        q = q_new
    
    return None

def _compute_jacobian(q, active_indices, delta=0.01):
    """Numerical Jacobian for end-effector velocity."""
    J = np.zeros((3, len(active_indices)))
    baseline = _fk_from_q(q, active_indices)
    
    for i, qi in enumerate(active_indices):
        q_plus = q.copy()
        q_plus[i] += delta
        fk_plus = _fk_from_q(q_plus, active_indices)
        J[:, i] = (fk_plus - baseline) / delta
    
    return J

def _fk_from_q(q, active_indices):
    """Simple FK check – returns approximate end-effector position."""
    # Use forward iteration based on simplified arm geometry
    base_pos = np.array([0.0, 0.0, 0.793])  # Pelvis height
    shoulder_height = 0.24778
    upper_arm_length = 0.13831 + 0.080518  # Approximate
    lower_arm_length = 0.1 + 0.046
    
    # Simplified 2-link arm projection
    theta1 = q[0]  # Shoulder pitch
    theta2 = q[1]  # Shoulder roll
    theta3 = q[2]  # Shoulder yaw
    theta4 = q[3]  # Elbow
    
    # Calculate approximate end-effector position
    L = upper_arm_length + lower_arm_length
    reach_z = base_pos[2] + shoulder_height - L * np.sin(theta1)
    reach_x = L * np.cos(theta1) * np.sin(theta2)
    reach_y = L * np.cos(theta1) * np.cos(theta3)
    
    return np.array([reach_x, reach_y, reach_z])

def _fk_check(q, arm):
    """Quick FK check used during optimization."""
    return _fk_from_q(q, _get_active_joint_indices(arm))

def _get_active_joint_indices(arm: str) -> list[int]:
    """Get indices for active arm joints."""
    if arm == "left":
        return [0, 1, 2, 3, 4, 5, 6]  # Simplified indices for demo
    elif arm == "right":
        return [7, 8, 9, 10, 11, 12, 13]  # Simplified indices
    else:
        raise ValueError(f"Unknown arm: {arm}")

if __name__ == "__main__":
    import sys
    print("IK module loaded successfully")

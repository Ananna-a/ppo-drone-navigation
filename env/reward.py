from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RewardWeights:
    progress: float = 8.0
    jerk: float = 0.25
    energy: float = 0.05
    step_penalty: float = 0.05
    success_bonus: float = 160.0
    collision_penalty: float = 180.0
    boundary_penalty: float = 150.0
    obstacle_proximity: float = 4.0


def compute_reward(
    previous_distance: float,
    current_distance: float,
    action: np.ndarray,
    previous_action: np.ndarray,
    weights: RewardWeights,
    reached_goal: bool,
    collided: bool,
    violated_boundary: bool,
    nearest_obstacle_clearance: float | None = None,
    safe_margin: float = 0.8,
) -> tuple[float, dict[str, float]]:
    """组合奖励函数，便于后续单独调参。"""
    progress_reward = weights.progress * (previous_distance - current_distance)
    jerk_penalty = weights.jerk * float(np.linalg.norm(action - previous_action))
    energy_penalty = weights.energy * float(np.linalg.norm(action) ** 2)
    proximity_penalty = 0.0
    if nearest_obstacle_clearance is not None and nearest_obstacle_clearance < safe_margin:
        proximity_penalty = weights.obstacle_proximity * float((safe_margin - nearest_obstacle_clearance) ** 2)
    reward = progress_reward - jerk_penalty - energy_penalty - proximity_penalty - weights.step_penalty

    if reached_goal:
        reward += weights.success_bonus
    if collided:
        reward -= weights.collision_penalty
    if violated_boundary:
        reward -= weights.boundary_penalty

    terms = {
        "progress_reward": float(progress_reward),
        "jerk_penalty": float(jerk_penalty),
        "energy_penalty": float(energy_penalty),
        "proximity_penalty": float(proximity_penalty),
        "step_penalty": float(weights.step_penalty),
        "success_bonus": float(weights.success_bonus if reached_goal else 0.0),
        "collision_penalty": float(weights.collision_penalty if collided else 0.0),
        "boundary_penalty": float(weights.boundary_penalty if violated_boundary else 0.0),
        "total_reward": float(reward),
    }
    return float(reward), terms

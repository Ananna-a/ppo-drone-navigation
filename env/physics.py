from __future__ import annotations

import numpy as np


def clip_horizontal_velocity(velocity: np.ndarray, max_horizontal_speed: float) -> np.ndarray:
    """限制水平速度，保持垂直方向速度不变。"""
    clipped = velocity.astype(np.float32, copy=True)
    horizontal_speed = float(np.linalg.norm(clipped[:2]))
    if horizontal_speed > max_horizontal_speed and horizontal_speed > 1e-6:
        clipped[:2] = clipped[:2] / horizontal_speed * max_horizontal_speed
    return clipped


def apply_kinematics(
    position: np.ndarray,
    velocity: np.ndarray,
    action: np.ndarray,
    dt: float,
    max_acceleration: float,
    max_horizontal_speed: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """使用简化点质量模型更新无人机状态。"""
    bounded_action = np.clip(action, -max_acceleration, max_acceleration).astype(np.float32)
    next_velocity = velocity.astype(np.float32) + bounded_action * dt
    next_velocity = clip_horizontal_velocity(next_velocity, max_horizontal_speed)
    next_position = position.astype(np.float32) + next_velocity * dt
    return next_position, next_velocity, bounded_action

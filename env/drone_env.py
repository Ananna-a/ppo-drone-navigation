from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .physics import apply_kinematics
from .reward import RewardWeights, compute_reward


@dataclass(slots=True)
class DroneNavEnvConfig:
    space_size: tuple[float, float, float] = (20.0, 20.0, 12.0)
    obstacle_count: int = 5
    obstacle_radius: float = 1.5
    nearest_obstacle_count: int = 3
    dt: float = 0.2
    max_acceleration: float = 0.5
    max_horizontal_speed: float = 1.5
    min_height: float = 0.5
    max_height: float = 12.0
    goal_radius: float = 1.0
    max_episode_steps: int = 300
    start_position: tuple[float, float, float] = (2.0, 2.0, 1.5)
    start_velocity_std: float = 0.05
    safe_margin: float = 0.8
    enable_safety_filter: bool = True
    safety_filter_range: float = 2.2
    safety_filter_gain: float = 0.35
    reward_weights: RewardWeights = field(default_factory=RewardWeights)


class DroneNavEnv(gym.Env[np.ndarray, np.ndarray]):
    """三维受限空间中的无人机避障导航环境。"""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: DroneNavEnvConfig | None = None,
        render_mode: str | None = None,
        target_position: tuple[float, float, float] | None = None,
    ) -> None:
        super().__init__()
        self.config = config or DroneNavEnvConfig()
        self.render_mode = render_mode
        self.fixed_target_position = (
            None
            if target_position is None
            else np.array(target_position, dtype=np.float32)
        )

        self.action_space = spaces.Box(
            low=-self.config.max_acceleration,
            high=self.config.max_acceleration,
            shape=(3,),
            dtype=np.float32,
        )

        obs_high = np.full((18,), np.finfo(np.float32).max, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-obs_high, high=obs_high, dtype=np.float32
        )

        self.position = np.zeros(3, dtype=np.float32)
        self.velocity = np.zeros(3, dtype=np.float32)
        self.goal = np.zeros(3, dtype=np.float32)
        self.obstacles = np.zeros((self.config.obstacle_count, 3), dtype=np.float32)
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.previous_distance = 0.0
        self.episode_step = 0
        self.trajectory: list[np.ndarray] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.episode_step = 0
        self.position = np.array(self.config.start_position, dtype=np.float32)
        self.velocity = self.np_random.normal(
            0.0, self.config.start_velocity_std, size=3
        ).astype(np.float32)
        self.previous_action = np.zeros(3, dtype=np.float32)
        self.obstacles = self._sample_obstacles()
        self.goal = self._sample_goal(options=options)
        self.previous_distance = self._goal_distance()
        self.trajectory = [self.position.copy()]
        observation = self._get_observation()
        info = self._build_info(
            reached_goal=False, collided=False, violated_boundary=False, truncated=False
        )
        return observation, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.episode_step += 1
        action = np.asarray(action, dtype=np.float32)

        filtered_action = self._apply_safety_filter(action)
        next_position, next_velocity, bounded_action = apply_kinematics(
            position=self.position,
            velocity=self.velocity,
            action=filtered_action,
            dt=self.config.dt,
            max_acceleration=self.config.max_acceleration,
            max_horizontal_speed=self.config.max_horizontal_speed,
        )

        self.position = next_position
        self.velocity = next_velocity
        self.trajectory.append(self.position.copy())

        collided = self._check_collision()
        violated_boundary = self._check_boundary_violation()
        current_distance = self._goal_distance()
        nearest_obstacle_clearance = self._nearest_obstacle_clearance()
        reached_goal = current_distance <= self.config.goal_radius

        reward, reward_terms = compute_reward(
            previous_distance=self.previous_distance,
            current_distance=current_distance,
            action=bounded_action,
            previous_action=self.previous_action,
            weights=self.config.reward_weights,
            reached_goal=reached_goal,
            collided=collided,
            violated_boundary=violated_boundary,
            nearest_obstacle_clearance=nearest_obstacle_clearance,
            safe_margin=self.config.safe_margin,
        )

        terminated = reached_goal or collided or violated_boundary
        truncated = self.episode_step >= self.config.max_episode_steps
        self.previous_distance = current_distance
        self.previous_action = bounded_action

        observation = self._get_observation()
        info = self._build_info(
            reached_goal=reached_goal,
            collided=collided,
            violated_boundary=violated_boundary,
            truncated=truncated,
        )
        info["reward_terms"] = reward_terms
        return observation, reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        """这里返回轨迹数据，实际绘图由独立可视化模块完成。"""
        return np.asarray(self.trajectory, dtype=np.float32)

    def _apply_safety_filter(self, action: np.ndarray) -> np.ndarray:
        if not self.config.enable_safety_filter or len(self.obstacles) == 0:
            return action
        filtered = np.asarray(action, dtype=np.float32).copy()
        for obstacle in self.obstacles:
            away = self.position - obstacle
            distance = float(np.linalg.norm(away))
            if distance <= 1e-6:
                continue
            clearance = distance - self.config.obstacle_radius
            if clearance >= self.config.safety_filter_range:
                continue
            direction = away / distance
            strength = (
                self.config.safety_filter_range - clearance
            ) / self.config.safety_filter_range
            filtered += direction * self.config.safety_filter_gain * strength
        return filtered.astype(np.float32)

    def _sample_obstacles(self) -> np.ndarray:
        obstacles: list[np.ndarray] = []
        min_corner = np.array(
            [self.config.obstacle_radius + 1.0, self.config.obstacle_radius + 1.0, 1.5],
            dtype=np.float32,
        )
        max_corner = np.array(
            [
                self.config.space_size[0] - self.config.obstacle_radius - 1.0,
                self.config.space_size[1] - self.config.obstacle_radius - 1.0,
                min(
                    self.config.space_size[2] - self.config.obstacle_radius - 1.0, 10.0
                ),
            ],
            dtype=np.float32,
        )

        while len(obstacles) < self.config.obstacle_count:
            candidate = self.np_random.uniform(min_corner, max_corner).astype(
                np.float32
            )
            if (
                np.linalg.norm(
                    candidate - np.array(self.config.start_position, dtype=np.float32)
                )
                <= self.config.obstacle_radius + 2.0
            ):
                continue
            if any(
                np.linalg.norm(candidate - existing)
                <= 2.5 * self.config.obstacle_radius
                for existing in obstacles
            ):
                continue
            obstacles.append(candidate)
        return np.stack(obstacles, axis=0)

    def _sample_goal(self, options: dict[str, Any] | None = None) -> np.ndarray:
        if options and "goal" in options:
            goal = np.array(options["goal"], dtype=np.float32)
            return self._clip_goal(goal)
        if self.fixed_target_position is not None:
            return self._clip_goal(self.fixed_target_position)

        min_goal = np.array([12.0, 12.0, 2.0], dtype=np.float32)
        max_goal = np.array(
            [
                self.config.space_size[0] - 1.0,
                self.config.space_size[1] - 1.0,
                self.config.max_height - 1.0,
            ],
            dtype=np.float32,
        )
        while True:
            goal = self.np_random.uniform(min_goal, max_goal).astype(np.float32)
            if np.linalg.norm(goal - self.position) < 8.0:
                continue
            if (
                np.min(np.linalg.norm(self.obstacles - goal, axis=1))
                <= self.config.obstacle_radius + 1.5
            ):
                continue
            return goal

    def _clip_goal(self, goal: np.ndarray) -> np.ndarray:
        clipped = goal.astype(np.float32, copy=True)
        clipped[0] = float(np.clip(clipped[0], 0.5, self.config.space_size[0] - 0.5))
        clipped[1] = float(np.clip(clipped[1], 0.5, self.config.space_size[1] - 0.5))
        clipped[2] = float(
            np.clip(clipped[2], self.config.min_height, self.config.max_height)
        )
        return clipped

    def _goal_distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.position))

    def _check_collision(self) -> bool:
        distances = np.linalg.norm(self.obstacles - self.position, axis=1)
        return bool(np.any(distances <= self.config.obstacle_radius))

    def _nearest_obstacle_clearance(self) -> float:
        distances = np.linalg.norm(self.obstacles - self.position, axis=1)
        return float(np.min(distances) - self.config.obstacle_radius)

    def _check_boundary_violation(self) -> bool:
        x, y, z = self.position.tolist()
        return bool(
            x < 0.0
            or x > self.config.space_size[0]
            or y < 0.0
            or y > self.config.space_size[1]
            or z < self.config.min_height
            or z > self.config.max_height
        )

    def _get_observation(self) -> np.ndarray:
        relative_obstacles = self.obstacles - self.position
        distances = np.linalg.norm(relative_obstacles, axis=1)
        nearest_indices = np.argsort(distances)[: self.config.nearest_obstacle_count]
        nearest_obstacles = relative_obstacles[nearest_indices].reshape(-1)
        observation = np.concatenate(
            [
                self.position,
                self.velocity,
                self.goal - self.position,
                nearest_obstacles,
            ]
        ).astype(np.float32)
        return observation

    def _build_info(
        self,
        *,
        reached_goal: bool,
        collided: bool,
        violated_boundary: bool,
        truncated: bool,
    ) -> dict[str, Any]:
        return {
            "position": self.position.copy(),
            "velocity": self.velocity.copy(),
            "goal": self.goal.copy(),
            "obstacles": self.obstacles.copy(),
            "distance_to_goal": self._goal_distance(),
            "is_success": reached_goal,
            "collided": collided,
            "violated_boundary": violated_boundary,
            "truncated": truncated,
            "episode_step": self.episode_step,
            "trajectory": np.asarray(self.trajectory, dtype=np.float32),
        }

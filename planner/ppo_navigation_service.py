from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from env import DroneNavEnv, DroneNavEnvConfig


@dataclass(slots=True)
class PPOSimulationScene:
    start: np.ndarray
    goal: np.ndarray
    obstacles: np.ndarray
    space_size: tuple[float, float, float]
    obstacle_radius: float
    min_height: float
    max_height: float
    goal_radius: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.astype(float).tolist(),
            "goal": self.goal.astype(float).tolist(),
            "obstacles": self.obstacles.astype(float).tolist(),
            "space_size": list(self.space_size),
            "obstacle_radius": self.obstacle_radius,
            "min_height": self.min_height,
            "max_height": self.max_height,
            "goal_radius": self.goal_radius,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PPOSimulationScene":
        return cls(
            start=np.asarray(payload["start"], dtype=np.float32),
            goal=np.asarray(payload["goal"], dtype=np.float32),
            obstacles=np.asarray(payload["obstacles"], dtype=np.float32),
            space_size=tuple(float(v) for v in payload["space_size"]),
            obstacle_radius=float(payload["obstacle_radius"]),
            min_height=float(payload["min_height"]),
            max_height=float(payload["max_height"]),
            goal_radius=float(payload["goal_radius"]),
            seed=int(payload["seed"]),
        )


@dataclass(slots=True)
class PPORolloutResult:
    success: bool
    collided: bool
    violated_boundary: bool
    truncated: bool
    total_reward: float
    steps: int
    final_distance: float
    min_obstacle_distance: float
    trajectory: np.ndarray
    actions: np.ndarray
    goal: np.ndarray
    message: str
    model_path: str
    waypoints: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "collided": self.collided,
            "violated_boundary": self.violated_boundary,
            "truncated": self.truncated,
            "total_reward": self.total_reward,
            "steps": self.steps,
            "final_distance": self.final_distance,
            "min_obstacle_distance": self.min_obstacle_distance,
            "trajectory": self.trajectory.astype(float).tolist(),
            "actions": self.actions.astype(float).tolist(),
            "goal": self.goal.astype(float).tolist(),
            "message": self.message,
            "model_path": self.model_path,
            "waypoints": None if self.waypoints is None else self.waypoints.astype(float).tolist(),
        }


def create_scene(
    *,
    seed: int = 42,
    goal: np.ndarray | None = None,
    env_config: DroneNavEnvConfig | None = None,
) -> PPOSimulationScene:
    config = env_config or DroneNavEnvConfig()
    default_goal = np.asarray(goal if goal is not None else (16.0, 16.0, 8.0), dtype=np.float32)
    env = DroneNavEnv(config=config, target_position=tuple(float(v) for v in default_goal))
    _, info = env.reset(seed=seed)
    return PPOSimulationScene(
        start=np.asarray(info["position"], dtype=np.float32),
        goal=np.asarray(info["goal"], dtype=np.float32),
        obstacles=np.asarray(info["obstacles"], dtype=np.float32),
        space_size=config.space_size,
        obstacle_radius=config.obstacle_radius,
        min_height=config.min_height,
        max_height=config.max_height,
        goal_radius=config.goal_radius,
        seed=seed,
    )


def clip_goal(goal: np.ndarray, config: DroneNavEnvConfig | None = None) -> np.ndarray:
    env_config = config or DroneNavEnvConfig()
    clipped = np.asarray(goal, dtype=np.float32).copy()
    clipped[0] = float(np.clip(clipped[0], 0.5, env_config.space_size[0] - 0.5))
    clipped[1] = float(np.clip(clipped[1], 0.5, env_config.space_size[1] - 0.5))
    clipped[2] = float(np.clip(clipped[2], env_config.min_height, env_config.max_height))
    return clipped


def _min_obstacle_distance(trajectory: np.ndarray, obstacles: np.ndarray, obstacle_radius: float) -> float:
    if len(trajectory) == 0 or len(obstacles) == 0:
        return 0.0
    distances = np.linalg.norm(trajectory[:, None, :] - obstacles[None, :, :], axis=2)
    return float(np.min(distances) - obstacle_radius)


def rollout_ppo_policy(
    *,
    seed: int,
    goal: np.ndarray,
    model_path: str | Path = "models/ppo_drone_final.zip",
    env_config: DroneNavEnvConfig | None = None,
    deterministic: bool = True,
    device: str = "cpu",
) -> tuple[PPOSimulationScene, PPORolloutResult]:
    """加载 PPO 策略并在指定目标点上完整执行一回合。"""
    config = env_config or DroneNavEnvConfig()
    clipped_goal = clip_goal(goal, config)
    model_path = Path(model_path)
    env = DroneNavEnv(config=config, target_position=tuple(float(v) for v in clipped_goal))
    observation, info = env.reset(seed=seed)
    scene = PPOSimulationScene(
        start=np.asarray(info["position"], dtype=np.float32),
        goal=np.asarray(info["goal"], dtype=np.float32),
        obstacles=np.asarray(info["obstacles"], dtype=np.float32),
        space_size=config.space_size,
        obstacle_radius=config.obstacle_radius,
        min_height=config.min_height,
        max_height=config.max_height,
        goal_radius=config.goal_radius,
        seed=seed,
    )

    if not model_path.exists():
        empty_actions = np.empty((0, 3), dtype=np.float32)
        result = PPORolloutResult(
            success=False,
            collided=False,
            violated_boundary=False,
            truncated=True,
            total_reward=0.0,
            steps=0,
            final_distance=float(np.linalg.norm(scene.goal - scene.start)),
            min_obstacle_distance=_min_obstacle_distance(np.asarray([scene.start]), scene.obstacles, scene.obstacle_radius),
            trajectory=np.asarray([scene.start], dtype=np.float32),
            actions=empty_actions,
            goal=scene.goal,
            message=f"没有找到 PPO 模型：{model_path}",
            model_path=str(model_path),
        )
        return scene, result

    model = PPO.load(model_path, device=device)
    terminated = False
    truncated = False
    total_reward = 0.0
    actions: list[np.ndarray] = []
    final_info = info

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, reward, terminated, truncated, final_info = env.step(action)
        total_reward += float(reward)
        actions.append(np.asarray(action, dtype=np.float32))

    trajectory = np.asarray(final_info["trajectory"], dtype=np.float32)
    min_distance = _min_obstacle_distance(trajectory, scene.obstacles, scene.obstacle_radius)
    success = bool(final_info["is_success"])
    message = "PPO 策略成功到达目标" if success else "PPO 策略未成功到达目标，可继续训练或调参"
    if final_info["collided"]:
        message = "PPO 策略发生碰撞，建议增加碰撞惩罚或训练步数"
    elif final_info["violated_boundary"]:
        message = "PPO 策略越界，建议加强边界惩罚"
    elif final_info["truncated"]:
        message = "PPO 策略超时，建议优化奖励引导或提高探索质量"

    result = PPORolloutResult(
        success=success,
        collided=bool(final_info["collided"]),
        violated_boundary=bool(final_info["violated_boundary"]),
        truncated=bool(final_info["truncated"]),
        total_reward=float(total_reward),
        steps=int(final_info["episode_step"]),
        final_distance=float(final_info["distance_to_goal"]),
        min_obstacle_distance=min_distance,
        trajectory=trajectory,
        actions=np.asarray(actions, dtype=np.float32),
        goal=scene.goal,
        message=message,
        model_path=str(model_path),
    )
    return scene, result


def rollout_ppo_waypoints(
    *,
    seed: int,
    waypoints: np.ndarray,
    model_path: str | Path = "models/ppo_drone_final.zip",
    env_config: DroneNavEnvConfig | None = None,
    deterministic: bool = True,
    device: str = "cpu",
) -> tuple[PPOSimulationScene, PPORolloutResult]:
    """按 DeepSeek 生成的多个航点逐段执行 PPO 策略。"""
    raw_waypoints = np.asarray(waypoints, dtype=np.float32)
    if raw_waypoints.ndim != 2 or raw_waypoints.shape[1] != 3 or len(raw_waypoints) == 0:
        raise ValueError("waypoints 必须是形状为 (N, 3) 的航点数组")

    base_config = env_config or DroneNavEnvConfig()
    config = replace(base_config, max_episode_steps=max(base_config.max_episode_steps, base_config.max_episode_steps * len(raw_waypoints)))
    clipped_waypoints = np.asarray([clip_goal(point, config) for point in raw_waypoints], dtype=np.float32)
    model_path = Path(model_path)
    env = DroneNavEnv(config=config, target_position=tuple(float(v) for v in clipped_waypoints[0]))
    observation, info = env.reset(seed=seed)
    scene = PPOSimulationScene(
        start=np.asarray(info["position"], dtype=np.float32),
        goal=np.asarray(clipped_waypoints[-1], dtype=np.float32),
        obstacles=np.asarray(info["obstacles"], dtype=np.float32),
        space_size=config.space_size,
        obstacle_radius=config.obstacle_radius,
        min_height=config.min_height,
        max_height=config.max_height,
        goal_radius=config.goal_radius,
        seed=seed,
    )

    if not model_path.exists():
        result = PPORolloutResult(
            success=False,
            collided=False,
            violated_boundary=False,
            truncated=True,
            total_reward=0.0,
            steps=0,
            final_distance=float(np.linalg.norm(scene.goal - scene.start)),
            min_obstacle_distance=_min_obstacle_distance(np.asarray([scene.start]), scene.obstacles, scene.obstacle_radius),
            trajectory=np.asarray([scene.start], dtype=np.float32),
            actions=np.empty((0, 3), dtype=np.float32),
            goal=scene.goal,
            message=f"没有找到 PPO 模型：{model_path}",
            model_path=str(model_path),
            waypoints=clipped_waypoints,
        )
        return scene, result

    model = PPO.load(model_path, device=device)
    total_reward = 0.0
    actions: list[np.ndarray] = []
    final_info = info
    collided = False
    violated_boundary = False
    truncated = False
    waypoint_index = 0

    env.goal = clipped_waypoints[waypoint_index].copy()
    env.previous_distance = env._goal_distance()
    observation = env._get_observation()

    while waypoint_index < len(clipped_waypoints):
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, reward, terminated, step_truncated, final_info = env.step(action)
        total_reward += float(reward)
        actions.append(np.asarray(action, dtype=np.float32))

        collided = bool(final_info["collided"])
        violated_boundary = bool(final_info["violated_boundary"])
        truncated = bool(step_truncated)
        reached_waypoint = bool(final_info["is_success"])
        if collided or violated_boundary or (truncated and not reached_waypoint):
            break
        if reached_waypoint:
            waypoint_index += 1
            if waypoint_index >= len(clipped_waypoints):
                break
            env.goal = clipped_waypoints[waypoint_index].copy()
            env.previous_distance = env._goal_distance()
            observation = env._get_observation()
            continue
        if terminated:
            break

    trajectory = np.asarray(final_info["trajectory"], dtype=np.float32)
    min_distance = _min_obstacle_distance(trajectory, scene.obstacles, scene.obstacle_radius)
    success = bool(waypoint_index >= len(clipped_waypoints) and not collided and not violated_boundary)
    final_distance = float(np.linalg.norm(clipped_waypoints[-1] - trajectory[-1]))
    if success:
        message = f"PPO 策略已按 {len(clipped_waypoints)} 个航点完成任务"
    elif collided:
        message = f"PPO 分段任务在第 {waypoint_index + 1} 个航点附近发生碰撞"
    elif violated_boundary:
        message = f"PPO 分段任务在第 {waypoint_index + 1} 个航点附近越界"
    elif truncated:
        message = f"PPO 分段任务超时，已完成 {waypoint_index}/{len(clipped_waypoints)} 个航点"
    else:
        message = f"PPO 分段任务未完成，已完成 {waypoint_index}/{len(clipped_waypoints)} 个航点"

    result = PPORolloutResult(
        success=success,
        collided=collided,
        violated_boundary=violated_boundary,
        truncated=truncated,
        total_reward=float(total_reward),
        steps=int(final_info["episode_step"]),
        final_distance=final_distance,
        min_obstacle_distance=min_distance,
        trajectory=trajectory,
        actions=np.asarray(actions, dtype=np.float32),
        goal=scene.goal,
        message=message,
        model_path=str(model_path),
        waypoints=clipped_waypoints,
    )
    return scene, result


def evaluate_ppo_policy(
    *,
    model_path: str | Path = "models/ppo_drone_final.zip",
    goal: np.ndarray | None = None,
    seed_start: int = 0,
    episode_count: int = 10,
    env_config: DroneNavEnvConfig | None = None,
) -> dict[str, float]:
    rewards: list[float] = []
    steps: list[int] = []
    final_distances: list[float] = []
    successes = 0
    collisions = 0
    boundaries = 0
    timeouts = 0
    target = np.asarray(goal if goal is not None else (16.0, 16.0, 8.0), dtype=np.float32)

    for offset in range(episode_count):
        _, result = rollout_ppo_policy(
            seed=seed_start + offset,
            goal=target,
            model_path=model_path,
            env_config=env_config,
            deterministic=True,
            device="cpu",
        )
        rewards.append(result.total_reward)
        steps.append(result.steps)
        final_distances.append(result.final_distance)
        successes += int(result.success)
        collisions += int(result.collided)
        boundaries += int(result.violated_boundary)
        timeouts += int(result.truncated and not result.success)

    return {
        "avg_reward": float(np.mean(rewards)),
        "success_rate": float(successes / episode_count),
        "collision_rate": float(collisions / episode_count),
        "boundary_rate": float(boundaries / episode_count),
        "timeout_rate": float(timeouts / episode_count),
        "avg_steps": float(np.mean(steps)),
        "avg_final_distance": float(np.mean(final_distances)),
    }

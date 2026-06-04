from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig
from planner.task_planner import TaskPlanner
from viz.training_dashboard import save_training_dashboard
from viz.trajectory_showcase import save_trajectory_showcase_html
from viz.visualize_3d import save_episode_figure


def evaluate_model(model_path: Path, instruction: str, episode_count: int = 20) -> dict:
    planner = TaskPlanner()
    goal = planner.parse(instruction)
    env_config = DroneNavEnvConfig()
    model = PPO.load(model_path, device="cpu")

    rewards: list[float] = []
    steps: list[int] = []
    success_count = 0
    collision_count = 0
    boundary_count = 0
    best_success_payload: dict | None = None

    for seed in range(episode_count):
        env = DroneNavEnv(config=env_config, target_position=tuple(float(x) for x in goal))
        observation, info = env.reset(seed=seed)
        terminated = False
        truncated = False
        total_reward = 0.0
        final_info = info

        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, final_info = env.step(action)
            total_reward += float(reward)

        rewards.append(total_reward)
        steps.append(int(final_info["episode_step"]))
        success_count += int(final_info["is_success"])
        collision_count += int(final_info["collided"])
        boundary_count += int(final_info["violated_boundary"])

        if final_info["is_success"]:
            if best_success_payload is None or total_reward > best_success_payload["reward"]:
                best_success_payload = {
                    "seed": seed,
                    "reward": total_reward,
                    "steps": int(final_info["episode_step"]),
                    "trajectory": np.asarray(final_info["trajectory"], dtype=np.float32),
                    "obstacles": np.asarray(final_info["obstacles"], dtype=np.float32),
                    "goal": np.asarray(final_info["goal"], dtype=np.float32),
                    "space_size": env_config.space_size,
                    "obstacle_radius": env_config.obstacle_radius,
                }

    return {
        "instruction": instruction,
        "avg_reward": float(np.mean(rewards)),
        "success_rate": float(success_count / episode_count),
        "collision_rate": float(collision_count / episode_count),
        "boundary_rate": float(boundary_count / episode_count),
        "avg_steps": float(np.mean(steps)),
        "best_success": best_success_payload,
    }


def main() -> None:
    model_path = Path("models/ppo_drone_final.zip")
    dashboard_path = save_training_dashboard("logs/tensorboard/PPO_2", "outputs/training_dashboard.html")
    summary = evaluate_model(model_path, instruction="去房间右上角的高处", episode_count=20)

    print("训练过程仪表盘:", dashboard_path)
    print("平均奖励:", round(summary["avg_reward"], 3))
    print("成功率:", round(summary["success_rate"], 3))
    print("碰撞率:", round(summary["collision_rate"], 3))
    print("越界率:", round(summary["boundary_rate"], 3))
    print("平均步数:", round(summary["avg_steps"], 1))

    best_success = summary["best_success"]
    if best_success is None:
        print("当前评估中没有成功样本，未生成轨迹展示。")
        return

    html_path = save_trajectory_showcase_html(
        trajectory=best_success["trajectory"],
        obstacles=best_success["obstacles"],
        goal=best_success["goal"],
        output_path="outputs/final_trajectory_showcase.html",
        space_size=best_success["space_size"],
        obstacle_radius=best_success["obstacle_radius"],
    )
    png_path = save_episode_figure(
        trajectory=best_success["trajectory"],
        obstacles=best_success["obstacles"],
        goal=best_success["goal"],
        output_path="outputs/final_trajectory_poster.png",
        space_size=best_success["space_size"],
        obstacle_radius=best_success["obstacle_radius"],
    )
    print("最佳成功种子:", best_success["seed"])
    print("最佳成功奖励:", round(best_success["reward"], 3))
    print("最佳成功步数:", best_success["steps"])
    print("轨迹动态展示:", html_path)
    print("轨迹海报图:", png_path)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig
from planner.task_planner import TaskPlanner
from viz.visualize_3d import save_episode_figure


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_env_config(raw_config: dict) -> DroneNavEnvConfig:
    env_section = raw_config["env"]
    return DroneNavEnvConfig(
        space_size=tuple(env_section["space_size"]),
        obstacle_count=env_section["obstacle_count"],
        obstacle_radius=env_section["obstacle_radius"],
        nearest_obstacle_count=env_section["nearest_obstacle_count"],
        dt=env_section["dt"],
        max_acceleration=env_section["max_acceleration"],
        max_horizontal_speed=env_section["max_horizontal_speed"],
        min_height=env_section["min_height"],
        max_height=env_section["max_height"],
        goal_radius=env_section["goal_radius"],
        max_episode_steps=env_section["max_episode_steps"],
        start_position=tuple(env_section["start_position"]),
        start_velocity_std=env_section["start_velocity_std"],
        safe_margin=env_section["safe_margin"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="评估训练后的 PPO 无人机导航模型")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"), help="配置文件路径")
    parser.add_argument("--model", type=Path, default=Path("models/ppo_drone_final.zip"), help="模型文件路径")
    parser.add_argument("--instruction", type=str, default="去房间右上角的高处", help="自然语言目标描述")
    parser.add_argument("--seed", type=int, default=42, help="评估随机种子")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="评估设备")
    args = parser.parse_args()

    raw_config = load_config(args.config)
    env_config = build_env_config(raw_config)
    planner = TaskPlanner()
    goal = planner.parse(args.instruction)

    env = DroneNavEnv(config=env_config, target_position=tuple(float(x) for x in goal))
    observation, info = env.reset(seed=args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    model = PPO.load(args.model, device=device)

    episode_reward = 0.0
    terminated = False
    truncated = False
    final_info = info

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, final_info = env.step(action)
        episode_reward += float(reward)

    print("目标指令:", args.instruction)
    print("解析目标坐标:", goal.tolist())
    print("累计奖励:", round(episode_reward, 3))
    print("是否成功:", final_info["is_success"])
    print("是否碰撞:", final_info["collided"])
    print("是否越界:", final_info["violated_boundary"])
    print("结束步数:", final_info["episode_step"])

    trajectory = np.asarray(final_info["trajectory"], dtype=np.float32)
    figure_path = save_episode_figure(
        trajectory=trajectory,
        obstacles=np.asarray(final_info["obstacles"], dtype=np.float32),
        goal=np.asarray(final_info["goal"], dtype=np.float32),
        output_path=Path("outputs") / "eval_trajectory.png",
        space_size=env_config.space_size,
        obstacle_radius=env_config.obstacle_radius,
    )
    print(f"评估轨迹图已保存到: {figure_path}")


if __name__ == "__main__":
    main()

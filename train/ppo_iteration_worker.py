from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig
from planner.ppo_navigation_service import evaluate_ppo_policy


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


def make_env(env_config: DroneNavEnvConfig, seed: int):
    def _init():
        env = DroneNavEnv(config=env_config)
        env.reset(seed=seed)
        return env

    return _init


def append_metric(metrics_path: Path, row: dict) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        iteration = int(df["iteration"].max()) + 1 if not df.empty else 1
    else:
        df = pd.DataFrame()
        iteration = 1
    previous_timesteps = (
        int(df["timesteps"].max()) if not df.empty and "timesteps" in df else 0
    )
    row["timesteps"] = previous_timesteps + int(row.get("timesteps", 0))
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "iteration": iteration,
        **row,
    }
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(
        metrics_path, index=False, encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="执行 PPO 短轮迭代训练，并记录评估曲线"
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config/default.yaml"), help="配置文件路径"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/ppo_drone_final.zip"),
        help="继续训练的模型路径",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("models/ppo_drone_final.zip"),
        help="保存模型路径",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("outputs/ppo_iteration_metrics.csv"),
        help="评估指标 CSV",
    )
    parser.add_argument("--iterations", type=int, default=1, help="迭代轮数")
    parser.add_argument("--timesteps", type=int, default=8000, help="每轮训练步数")
    parser.add_argument("--eval-episodes", type=int, default=8, help="每轮评估回合数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="训练设备",
    )
    args = parser.parse_args()

    raw_config = load_config(args.config)
    env_config = build_env_config(raw_config)
    ppo_section = raw_config["ppo"]
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )

    train_env = VecMonitor(DummyVecEnv([make_env(env_config, args.seed)]))
    if args.model.exists():
        model = PPO.load(args.model, env=train_env, device=device)
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=float(ppo_section["learning_rate"]),
            n_steps=int(ppo_section["n_steps"]),
            batch_size=int(ppo_section["batch_size"]),
            gamma=float(ppo_section["gamma"]),
            gae_lambda=float(ppo_section["gae_lambda"]),
            clip_range=float(ppo_section["clip_range"]),
            ent_coef=float(ppo_section["ent_coef"]),
            vf_coef=float(ppo_section["vf_coef"]),
            max_grad_norm=float(ppo_section["max_grad_norm"]),
            tensorboard_log=str(Path("logs/tensorboard")),
            verbose=1,
            device=device,
            seed=args.seed,
        )

    for iteration in range(args.iterations):
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=False,
            progress_bar=False,
        )
        args.output_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.output_model)
        metrics = evaluate_ppo_policy(
            model_path=args.output_model,
            seed_start=args.seed + iteration * 100,
            episode_count=args.eval_episodes,
            env_config=env_config,
        )
        append_metric(
            args.metrics,
            {
                "timesteps": int(args.timesteps),
                **metrics,
            },
        )
        print(
            f"第 {iteration + 1} 轮完成：平均奖励 {metrics['avg_reward']:.2f}，"
            f"成功率 {metrics['success_rate']:.2f}，碰撞率 {metrics['collision_rate']:.2f}"
        )

    train_env.close()


if __name__ == "__main__":
    main()

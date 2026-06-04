from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig
from planner.ppo_navigation_service import evaluate_ppo_policy


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_env_config(raw_config: dict, target: tuple[float, float, float]) -> DroneNavEnvConfig:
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


def make_fixed_goal_env(env_config: DroneNavEnvConfig, seed: int, rank: int, target: tuple[float, float, float]):
    def _init():
        env = DroneNavEnv(config=env_config, target_position=target)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(env_config: DroneNavEnvConfig, seed: int, n_envs: int, target: tuple[float, float, float]):
    env_fns = [make_fixed_goal_env(env_config, seed, rank, target) for rank in range(n_envs)]
    if n_envs > 1:
        return VecMonitor(SubprocVecEnv(env_fns, start_method="spawn"))
    return VecMonitor(DummyVecEnv(env_fns))


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False, encoding="utf-8")


def load_existing_best_success(metrics_path: Path) -> float:
    if not metrics_path.exists():
        return -1.0
    df = pd.read_csv(metrics_path)
    if "success_rate" not in df.columns or df.empty:
        return -1.0
    return float(df["success_rate"].max())


def main() -> None:
    parser = argparse.ArgumentParser(description="自动继续训练 PPO，直到评估成功率达到目标阈值")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/ppo_drone_final.zip"))
    parser.add_argument("--best-model", type=Path, default=Path("models/ppo_drone_best.zip"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/auto_train_95_metrics.csv"))
    parser.add_argument("--target-success", type=float, default=0.95)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--chunk-timesteps", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=float, nargs=3, default=[16.0, 16.0, 9.6])
    parser.add_argument("--device", type=str, default="auto", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--learning-rate", type=float, default=None, help="覆盖 PPO 学习率，用于后期微调")
    args = parser.parse_args()

    raw_config = load_config(args.config)
    ppo_section = raw_config["ppo"]
    target = tuple(float(v) for v in args.target)
    env_config = build_env_config(raw_config, target)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    train_env = build_vec_env(env_config, args.seed, args.n_envs, target)
    candidate_model_path = args.model
    if args.model.resolve() == args.best_model.resolve():
        candidate_model_path = args.metrics.parent / "ppo_candidate_model.zip"
        print(f"候选模型将临时保存到: {candidate_model_path}，避免覆盖历史最佳模型。")
    if args.model.exists():
        model = PPO.load(args.model, env=train_env, device=device)
        if args.learning_rate is not None:
            model.learning_rate = args.learning_rate
            model.lr_schedule = lambda _: args.learning_rate
        print(f"从已有模型继续训练: {args.model}")
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=float(args.learning_rate or ppo_section["learning_rate"]),
            n_steps=int(ppo_section["n_steps"]),
            batch_size=int(ppo_section["batch_size"]),
            gamma=float(ppo_section["gamma"]),
            gae_lambda=float(ppo_section["gae_lambda"]),
            clip_range=float(ppo_section["clip_range"]),
            ent_coef=0.01,
            vf_coef=float(ppo_section["vf_coef"]),
            max_grad_norm=float(ppo_section["max_grad_norm"]),
            tensorboard_log=str(Path("logs/tensorboard")),
            verbose=1,
            device=device,
            seed=args.seed,
        )
        print("未找到已有模型，开始从零训练。")

    best_success = load_existing_best_success(args.metrics)
    if best_success >= 0:
        print(f"历史最佳评估成功率: {best_success:.3f}，后续只在超过它时覆盖最佳模型。")
    for round_index in range(1, args.max_rounds + 1):
        print(f"\n========== 自动训练第 {round_index}/{args.max_rounds} 轮 ==========")
        model.learn(total_timesteps=args.chunk_timesteps, reset_num_timesteps=False, progress_bar=False)
        candidate_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(candidate_model_path)

        metrics = evaluate_ppo_policy(
            model_path=candidate_model_path,
            goal=target,
            seed_start=args.seed + 10000 + round_index * 1000,
            episode_count=args.eval_episodes,
            env_config=env_config,
        )
        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "round": round_index,
            "added_timesteps": args.chunk_timesteps,
            "target_x": target[0],
            "target_y": target[1],
            "target_z": target[2],
            **metrics,
        }
        append_row(args.metrics, row)
        print(
            "评估结果: "
            f"成功率={metrics['success_rate']:.3f}, "
            f"碰撞率={metrics['collision_rate']:.3f}, "
            f"平均奖励={metrics['avg_reward']:.2f}, "
            f"平均末端距离={metrics['avg_final_distance']:.2f}"
        )

        if metrics["success_rate"] > best_success:
            best_success = metrics["success_rate"]
            model.save(args.best_model)
            print(f"保存当前最佳模型: {args.best_model}，成功率={best_success:.3f}")

        if metrics["success_rate"] >= args.target_success:
            print(f"已达到目标成功率 {args.target_success:.2f}，训练结束。")
            break

    train_env.close()


if __name__ == "__main__":
    main()

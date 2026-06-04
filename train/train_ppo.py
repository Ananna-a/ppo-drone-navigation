from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
import sys

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def make_env(env_config: DroneNavEnvConfig, seed: int, rank: int):
    def _init():
        env = DroneNavEnv(config=env_config)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(env_config: DroneNavEnvConfig, seed: int, n_envs: int):
    env_fns = [make_env(env_config, seed, rank) for rank in range(n_envs)]
    if n_envs > 1:
        return VecMonitor(SubprocVecEnv(env_fns, start_method="spawn"))
    return VecMonitor(DummyVecEnv(env_fns))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="使用 PPO 训练无人机三维避障导航智能体"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/default.yaml"),
        help="训练配置文件路径",
    )
    parser.add_argument(
        "--total-timesteps", type=int, default=None, help="覆盖配置文件中的训练步数"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="训练设备",
    )
    args = parser.parse_args()

    raw_config = load_config(args.config)
    env_section = raw_config["env"]
    ppo_section = raw_config["ppo"]
    train_section = raw_config["train"]

    env_config = DroneNavEnvConfig(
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

    seed = int(train_section["seed"])
    n_envs = int(train_section["n_envs"])
    total_timesteps = int(args.total_timesteps or train_section["total_timesteps"])
    model_dir = Path(train_section["model_dir"])
    log_dir = Path(train_section["log_dir"])
    tensorboard_log = Path(train_section["tensorboard_log"])
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_log.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"当前训练设备: {device}")
    if device == "cuda":
        print(f"GPU 名称: {torch.cuda.get_device_name(0)}")

    train_env = build_vec_env(env_config, seed=seed, n_envs=n_envs)
    eval_env = DummyVecEnv([make_env(env_config, seed=seed + 1000, rank=0)])
    eval_env = VecMonitor(eval_env)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(2000 // max(n_envs, 1), 1),
        save_path=str(model_dir / "checkpoints"),
        name_prefix="ppo_drone",
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(5000 // max(n_envs, 1), 1),
        deterministic=True,
        render=False,
    )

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
        tensorboard_log=str(tensorboard_log),
        verbose=1,
        device=device,
        seed=seed,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=False,
    )
    final_model_path = model_dir / "ppo_drone_final.zip"
    model.save(final_model_path)
    print(f"训练完成，模型已保存到: {final_model_path}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()

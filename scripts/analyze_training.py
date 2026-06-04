from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env import DroneNavEnv, DroneNavEnvConfig
from planner.task_planner import TaskPlanner


def load_scalar_series(log_dir: Path, tag: str) -> tuple[list[int], list[float]]:
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    events = accumulator.Scalars(tag)
    return [int(event.step) for event in events], [float(event.value) for event in events]


def evaluate_model(model_path: Path, instruction: str, seeds: range) -> dict[str, float | str | int]:
    planner = TaskPlanner()
    goal = planner.parse(instruction)
    env_config = DroneNavEnvConfig()
    model = PPO.load(model_path, device="cpu")

    rewards: list[float] = []
    steps: list[int] = []
    final_distances: list[float] = []
    successes = 0
    collisions = 0
    boundaries = 0
    timeouts = 0

    for seed in seeds:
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
        final_distances.append(float(final_info["distance_to_goal"]))
        successes += int(final_info["is_success"])
        collisions += int(final_info["collided"])
        boundaries += int(final_info["violated_boundary"])
        timeouts += int(truncated and not terminated)

    return {
        "model_name": model_path.name,
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(successes / len(list(seeds))),
        "collision_rate": float(collisions / len(list(seeds))),
        "boundary_rate": float(boundaries / len(list(seeds))),
        "timeout_rate": float(timeouts / len(list(seeds))),
        "avg_steps": float(np.mean(steps)),
        "avg_final_distance": float(np.mean(final_distances)),
    }


def select_checkpoint_paths(checkpoint_dir: Path) -> list[Path]:
    candidates = sorted(checkpoint_dir.glob("ppo_drone_*_steps.zip"))
    selected_steps = {10000, 50000, 100000, 150000, 200000, 250000, 300000}
    selected: list[Path] = []
    for path in candidates:
        match = re.search(r"_(\d+)_steps\.zip$", path.name)
        if not match:
            continue
        step = int(match.group(1))
        if step in selected_steps:
            selected.append(path)
    return selected


def build_training_overview_figure(log_dir: Path, stage_df: pd.DataFrame) -> go.Figure:
    eval_steps, eval_mean_reward = load_scalar_series(log_dir, "eval/mean_reward")
    _, eval_success_rate = load_scalar_series(log_dir, "eval/success_rate")
    _, eval_mean_ep_length = load_scalar_series(log_dir, "eval/mean_ep_length")
    rollout_steps, rollout_ep_reward = load_scalar_series(log_dir, "rollout/ep_rew_mean")
    _, train_value_loss = load_scalar_series(log_dir, "train/value_loss")
    _, train_policy_loss = load_scalar_series(log_dir, "train/policy_gradient_loss")

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "评估平均奖励变化",
            "评估成功率变化",
            "评估平均步数变化",
            "训练回合平均奖励",
            "阶段性成功率对比",
            "价值损失 / 策略损失",
        ),
        vertical_spacing=0.1,
        horizontal_spacing=0.1,
    )

    fig.add_trace(go.Scatter(x=eval_steps, y=eval_mean_reward, mode="lines+markers", name="评估平均奖励", line=dict(color="#0f766e", width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=eval_steps, y=eval_success_rate, mode="lines+markers", name="评估成功率", line=dict(color="#ea580c", width=3)), row=1, col=2)
    fig.add_trace(go.Scatter(x=eval_steps, y=eval_mean_ep_length, mode="lines+markers", name="评估平均步数", line=dict(color="#2563eb", width=3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=rollout_steps, y=rollout_ep_reward, mode="lines+markers", name="训练回合平均奖励", line=dict(color="#7c3aed", width=3)), row=2, col=2)

    fig.add_trace(
        go.Bar(
            x=stage_df["label"],
            y=stage_df["success_rate"],
            name="阶段成功率",
            marker=dict(color="#14b8a6"),
            text=[f"{value * 100:.0f}%" for value in stage_df["success_rate"]],
            textposition="outside",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(go.Scatter(x=rollout_steps[: len(train_value_loss)], y=train_value_loss, mode="lines+markers", name="价值损失", line=dict(color="#f97316", width=3)), row=3, col=2)
    fig.add_trace(go.Scatter(x=rollout_steps[: len(train_policy_loss)], y=train_policy_loss, mode="lines+markers", name="策略梯度损失", line=dict(color="#334155", width=3)), row=3, col=2)

    fig.update_layout(
        template="plotly_white",
        height=1200,
        width=1500,
        title="无人机导航训练全过程分析",
        paper_bgcolor="#f8fafc",
        plot_bgcolor="#ffffff",
        font=dict(family="Microsoft YaHei, SimHei, Arial", size=14, color="#0f172a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=50, r=40, t=80, b=50),
    )
    fig.update_xaxes(gridcolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#e2e8f0")
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_yaxes(tickformat=".0%", row=3, col=1)
    return fig


def build_stage_table_html(stage_df: pd.DataFrame) -> str:
    display_df = stage_df.copy()
    for column in ["avg_reward", "std_reward", "success_rate", "collision_rate", "boundary_rate", "timeout_rate", "avg_steps", "avg_final_distance"]:
        if "rate" in column:
            display_df[column] = display_df[column].map(lambda x: f"{x * 100:.1f}%")
        else:
            display_df[column] = display_df[column].map(lambda x: f"{x:.2f}")
    display_df = display_df.rename(
        columns={
            "label": "阶段",
            "avg_reward": "平均奖励",
            "std_reward": "奖励标准差",
            "success_rate": "成功率",
            "collision_rate": "碰撞率",
            "boundary_rate": "越界率",
            "timeout_rate": "超时率",
            "avg_steps": "平均步数",
            "avg_final_distance": "平均终点距离",
        }
    )
    return display_df.to_html(index=False, classes="metric-table", border=0)


def build_report_html(fig: go.Figure, stage_df: pd.DataFrame, output_path: Path, model_summary: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_row = stage_df.loc[stage_df["success_rate"].idxmax()]
    final_row = stage_df.iloc[-1]
    report_html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>无人机导航训练分析报告</title>
  <style>
    body {{
      margin: 0;
      background: linear-gradient(180deg, #e0f2fe 0%, #f8fafc 38%, #f8fafc 100%);
      color: #0f172a;
      font-family: 'Microsoft YaHei', 'SimHei', Arial, sans-serif;
    }}
    .page {{
      max-width: 1500px;
      margin: 0 auto;
      padding: 32px 28px 48px;
    }}
    .hero {{
      background: radial-gradient(circle at top left, rgba(20,184,166,.22), transparent 38%), radial-gradient(circle at top right, rgba(59,130,246,.18), transparent 32%), rgba(255,255,255,.88);
      border: 1px solid rgba(148,163,184,.28);
      border-radius: 26px;
      padding: 28px 30px;
      box-shadow: 0 18px 50px rgba(15,23,42,.08);
    }}
    .hero h1 {{
      margin: 0 0 10px;
      font-size: 34px;
    }}
    .hero p {{
      margin: 8px 0;
      line-height: 1.75;
      font-size: 16px;
      color: #334155;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-top: 20px;
    }}
    .card {{
      background: rgba(255,255,255,.92);
      border: 1px solid rgba(203,213,225,.7);
      border-radius: 22px;
      padding: 18px 18px 16px;
      box-shadow: 0 10px 24px rgba(15,23,42,.05);
    }}
    .card .label {{
      color: #64748b;
      font-size: 14px;
      margin-bottom: 10px;
    }}
    .card .value {{
      font-size: 30px;
      font-weight: 700;
      color: #0f766e;
    }}
    .section {{
      margin-top: 28px;
      background: rgba(255,255,255,.9);
      border: 1px solid rgba(203,213,225,.75);
      border-radius: 24px;
      padding: 24px;
      box-shadow: 0 12px 28px rgba(15,23,42,.05);
    }}
    .section h2 {{
      margin: 0 0 14px;
      font-size: 24px;
    }}
    .section p, .section li {{
      color: #334155;
      line-height: 1.85;
      font-size: 15px;
    }}
    .metric-table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 14px;
      overflow: hidden;
      border-radius: 18px;
    }}
    .metric-table thead th {{
      background: #e2e8f0;
      color: #0f172a;
      padding: 12px 10px;
      text-align: center;
    }}
    .metric-table tbody td {{
      padding: 12px 10px;
      text-align: center;
      border-top: 1px solid #e2e8f0;
      background: #ffffff;
    }}
    .plot-wrap {{
      margin-top: 10px;
    }}
    .mono {{
      font-family: Consolas, 'Courier New', monospace;
      white-space: pre-wrap;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 18px;
      padding: 16px;
      color: #0f172a;
    }}
    @media (max-width: 1100px) {{
      .cards {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="hero">
      <h1>无人机三维导航训练分析报告</h1>
      <p>这份报告重建了智能体从早期随机探索到后期形成有效导航策略的全过程，重点回答三个问题：它是如何训练的、训练过程中哪些指标发生了变化、当前模型为什么还能继续提升。</p>
      <div class="cards">
        <div class="card"><div class="label">最终阶段成功率</div><div class="value">{final_row["success_rate"] * 100:.0f}%</div></div>
        <div class="card"><div class="label">最佳阶段成功率</div><div class="value">{best_row["success_rate"] * 100:.0f}%</div></div>
        <div class="card"><div class="label">最终平均奖励</div><div class="value">{final_row["avg_reward"]:.1f}</div></div>
        <div class="card"><div class="label">最终平均终点距离</div><div class="value">{final_row["avg_final_distance"]:.2f}m</div></div>
      </div>
    </div>

    <div class="section">
      <h2>训练流程是如何进行的</h2>
      <p>训练使用的是 PPO 连续控制算法。每个回合中，无人机在 20m × 20m × 12m 的三维空间中从固定起点起飞，实时接收位置、速度、目标相对位置和最近 3 个障碍物的相对坐标作为状态输入，输出三轴加速度控制量。环境会在每一步施加速度上限、加速度上限和高度边界约束，并根据“是否更接近目标、动作是否平滑、能耗是否过高、是否碰撞或越界”计算奖励。</p>
      <p>训练不是只看最后一次结果，而是每隔一段训练步数就用独立评估环境做一轮验证，因此你看到的成功率、平均奖励、平均步数都是从训练过程中周期性采样得到的，而不是事后人工挑选。</p>
    </div>

    <div class="section">
      <h2>模型结构为什么显得简单</h2>
      <p>当前策略模型是一个标准的 PPO MLP 网络，结构很轻：输入 18 维状态，策略网络和价值网络都是两层 64 单元的全连接层，激活函数为 Tanh，最后输出 3 维连续动作。这种结构的优点是训练快、稳定性尚可、足够完成作业级任务；缺点是表达能力有限，对复杂空间布局和更高层语义目标的泛化不足。</p>
      <div class="mono">{model_summary}</div>
    </div>

    <div class="section">
      <h2>训练过程指标总览</h2>
      <div class="plot-wrap">{fig.to_html(full_html=False, include_plotlyjs='cdn')}</div>
    </div>

    <div class="section">
      <h2>阶段性检查点评估</h2>
      <p>为了避免只看最终模型，我对多个训练阶段的检查点进行了统一评估，评估条件一致：相同目标描述、相同种子范围、相同环境约束。这样可以直接看出策略是在什么时候开始学会接近目标、什么时候开始稳定成功、什么时候又出现波动。</p>
      {build_stage_table_html(stage_df)}
    </div>

    <div class="section">
      <h2>这组结果说明了什么</h2>
      <ul>
        <li>训练前期主要表现为低成功率、高负奖励，说明智能体还处在随机探索或只会局部修正的阶段。</li>
        <li>中后期平均奖励开始转正，成功率明显抬升，说明智能体已经学会在不越界的前提下持续逼近目标。</li>
        <li>碰撞率仍然存在，说明它虽然能找到目标方向，但在复杂障碍布局下还没有形成足够强的安全余量策略。</li>
        <li>越界率已经压到很低，说明环境中的高度和空间边界惩罚对策略学习是有效的。</li>
        <li>当前模型能完成任务，但还不是“鲁棒避障器”。如果要继续提升，最优先的是增强观测表达、课程学习和更丰富的障碍布局。</li>
      </ul>
    </div>
  </div>
</body>
</html>
"""
    output_path.write_text(report_html, encoding="utf-8")
    return output_path


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = PROJECT_ROOT / "models" / "checkpoints"
    log_dir = PROJECT_ROOT / "logs" / "tensorboard" / "PPO_2"

    planner_instruction = "去房间右上角的高处"
    seeds = range(30)

    checkpoint_paths = select_checkpoint_paths(checkpoint_dir)
    stage_rows = []
    for path in checkpoint_paths:
        result = evaluate_model(path, instruction=planner_instruction, seeds=seeds)
        step_match = re.search(r"_(\d+)_steps\.zip$", path.name)
        step = int(step_match.group(1)) if step_match else 0
        result["step"] = step
        result["label"] = f"{step // 1000}k"
        stage_rows.append(result)

    final_result = evaluate_model(PROJECT_ROOT / "models" / "ppo_drone_final.zip", instruction=planner_instruction, seeds=seeds)
    final_result["step"] = 311296
    final_result["label"] = "final"
    stage_rows.append(final_result)

    best_result = evaluate_model(PROJECT_ROOT / "models" / "best" / "best_model.zip", instruction=planner_instruction, seeds=seeds)
    best_result["step"] = 120000
    best_result["label"] = "best"
    stage_rows.append(best_result)

    stage_df = pd.DataFrame(stage_rows).sort_values(by=["step", "label"]).reset_index(drop=True)
    csv_path = output_dir / "stage_metrics.csv"
    stage_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    figure = build_training_overview_figure(log_dir=log_dir, stage_df=stage_df)
    figure_path = output_dir / "training_overview.html"
    figure.write_html(str(figure_path), include_plotlyjs="cdn")

    model = PPO.load(PROJECT_ROOT / "models" / "ppo_drone_final.zip", device="cpu")
    model_summary = str(model.policy)
    report_path = build_report_html(figure, stage_df, output_dir / "training_analysis_report.html", model_summary=model_summary)

    print(f"阶段指标表: {csv_path}")
    print(f"训练总览图: {figure_path}")
    print(f"训练分析报告: {report_path}")
    print(stage_df[["label", "avg_reward", "success_rate", "collision_rate", "avg_final_distance"]].to_string(index=False))


if __name__ == "__main__":
    main()

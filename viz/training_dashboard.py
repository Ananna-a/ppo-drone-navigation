from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def _load_scalar_series(log_dir: str | Path, tag: str) -> tuple[list[int], list[float]]:
    accumulator = EventAccumulator(str(log_dir))
    accumulator.Reload()
    events = accumulator.Scalars(tag)
    steps = [int(event.step) for event in events]
    values = [float(event.value) for event in events]
    return steps, values


def _build_cumulative_frames(
    steps: list[int],
    mean_reward: list[float],
    success_rate: list[float],
    ep_len_mean: list[float],
    rollout_reward: list[float],
) -> list[go.Frame]:
    frames: list[go.Frame] = []
    for index in range(1, len(steps) + 1):
        frames.append(
            go.Frame(
                name=str(steps[index - 1]),
                data=[
                    go.Scatter(x=steps[:index], y=mean_reward[:index]),
                    go.Scatter(x=steps[:index], y=success_rate[:index]),
                    go.Scatter(x=steps[:index], y=ep_len_mean[:index]),
                    go.Scatter(x=steps[:index], y=rollout_reward[:index]),
                ],
            )
        )
    return frames


def save_training_dashboard(log_dir: str | Path, output_path: str | Path) -> Path:
    log_dir = Path(log_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    eval_steps, eval_mean_reward = _load_scalar_series(log_dir, "eval/mean_reward")
    _, eval_success_rate = _load_scalar_series(log_dir, "eval/success_rate")
    _, eval_mean_ep_length = _load_scalar_series(log_dir, "eval/mean_ep_length")
    rollout_steps, rollout_ep_reward = _load_scalar_series(log_dir, "rollout/ep_rew_mean")
    _, rollout_success_rate = _load_scalar_series(log_dir, "rollout/success_rate")
    _, train_value_loss = _load_scalar_series(log_dir, "train/value_loss")
    _, train_policy_loss = _load_scalar_series(log_dir, "train/policy_gradient_loss")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("评估平均奖励", "评估成功率", "评估平均步数", "训练回合平均奖励"),
        horizontal_spacing=0.1,
        vertical_spacing=0.14,
    )

    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="#0f766e", width=4),
            marker=dict(size=7, color="#14b8a6"),
            name="评估平均奖励",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="#ea580c", width=4),
            marker=dict(size=7, color="#fb923c"),
            name="评估成功率",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="#1d4ed8", width=4),
            marker=dict(size=7, color="#60a5fa"),
            name="评估平均步数",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="#7c3aed", width=4),
            marker=dict(size=7, color="#a78bfa"),
            name="训练回合平均奖励",
        ),
        row=2,
        col=2,
    )

    frames = _build_cumulative_frames(
        steps=eval_steps,
        mean_reward=eval_mean_reward,
        success_rate=eval_success_rate,
        ep_len_mean=eval_mean_ep_length,
        rollout_reward=np.interp(eval_steps, rollout_steps, rollout_ep_reward).tolist(),
    )
    fig.frames = frames

    best_index = int(np.argmax(eval_mean_reward))
    summary_text = (
        f"最佳评估奖励: {eval_mean_reward[best_index]:.2f}<br>"
        f"对应训练步数: {eval_steps[best_index]:,}<br>"
        f"对应成功率: {eval_success_rate[best_index] * 100:.1f}%<br>"
        f"最终训练成功率: {rollout_success_rate[-1] * 100:.1f}%<br>"
        f"最终价值损失: {train_value_loss[-1]:.2f}<br>"
        f"最终策略梯度损失: {train_policy_loss[-1]:.4f}"
    )

    fig.add_annotation(
        x=0.5,
        y=-0.16,
        xref="paper",
        yref="paper",
        text=summary_text,
        showarrow=False,
        align="left",
        font=dict(size=14, color="#334155"),
        bgcolor="rgba(255,255,255,0.88)",
        bordercolor="#cbd5e1",
        borderwidth=1,
        borderpad=10,
    )

    fig.update_layout(
        title="无人机导航智能体训练过程仪表盘",
        template="plotly_white",
        height=920,
        width=1400,
        paper_bgcolor="#f8fafc",
        plot_bgcolor="#ffffff",
        font=dict(family="Microsoft YaHei, SimHei, Arial", size=14, color="#0f172a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="center", x=0.5),
        margin=dict(l=50, r=50, t=90, b=140),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.5,
                "y": 1.12,
                "xanchor": "center",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "播放训练过程",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 150, "redraw": False},
                                "fromcurrent": True,
                                "transition": {"duration": 100},
                            },
                        ],
                    },
                    {
                        "label": "暂停",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "x": 0.08,
                "y": -0.02,
                "len": 0.84,
                "currentvalue": {"prefix": "训练步数: ", "font": {"size": 15}},
                "steps": [
                    {
                        "label": f"{step:,}",
                        "method": "animate",
                        "args": [
                            [str(step)],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}},
                        ],
                    }
                    for step in eval_steps
                ],
            }
        ],
    )

    fig.update_xaxes(title_text="训练步数", gridcolor="#e2e8f0", zeroline=False)
    fig.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    fig.update_yaxes(title_text="奖励", row=1, col=1)
    fig.update_yaxes(title_text="成功率", row=1, col=2, tickformat=".0%")
    fig.update_yaxes(title_text="步数", row=2, col=1)
    fig.update_yaxes(title_text="奖励", row=2, col=2)

    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path

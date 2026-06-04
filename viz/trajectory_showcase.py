from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def _create_sphere(center: np.ndarray, radius: float, color: str, opacity: float = 0.3) -> go.Surface:
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 18)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return go.Surface(
        x=x,
        y=y,
        z=z,
        showscale=False,
        opacity=opacity,
        hoverinfo="skip",
        colorscale=[[0.0, color], [1.0, color]],
    )


def save_trajectory_showcase_html(
    trajectory: np.ndarray,
    obstacles: np.ndarray,
    goal: np.ndarray,
    output_path: str | Path,
    space_size: tuple[float, float, float] = (20.0, 20.0, 12.0),
    obstacle_radius: float = 1.5,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = go.Figure()

    for obstacle in obstacles:
        fig.add_trace(_create_sphere(obstacle, obstacle_radius, color="#f97316", opacity=0.38))

    fig.add_trace(
        go.Scatter3d(
            x=trajectory[:, 0],
            y=trajectory[:, 1],
            z=trajectory[:, 2],
            mode="lines",
            line=dict(color="#0f766e", width=8),
            name="飞行轨迹",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[trajectory[0, 0]],
            y=[trajectory[0, 1]],
            z=[trajectory[0, 2]],
            mode="markers",
            marker=dict(size=8, color="#2563eb"),
            name="起点",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[goal[0]],
            y=[goal[1]],
            z=[goal[2]],
            mode="markers",
            marker=dict(size=10, color="#eab308", symbol="diamond"),
            name="目标点",
        )
    )

    drone_trace_index = len(fig.data)
    fig.add_trace(
        go.Scatter3d(
            x=[trajectory[0, 0]],
            y=[trajectory[0, 1]],
            z=[trajectory[0, 2]],
            mode="markers",
            marker=dict(size=9, color="#14b8a6", line=dict(color="#ecfeff", width=2)),
            name="无人机",
        )
    )

    frames = []
    sample_step = max(1, len(trajectory) // 120)
    sampled_indices = list(range(0, len(trajectory), sample_step))
    if sampled_indices[-1] != len(trajectory) - 1:
        sampled_indices.append(len(trajectory) - 1)

    for frame_id, index in enumerate(sampled_indices):
        frames.append(
            go.Frame(
                name=str(frame_id),
                data=[
                    go.Scatter3d(
                        x=trajectory[: index + 1, 0],
                        y=trajectory[: index + 1, 1],
                        z=trajectory[: index + 1, 2],
                        mode="lines",
                        line=dict(color="#0f766e", width=8),
                    ),
                    go.Scatter3d(
                        x=[trajectory[0, 0]],
                        y=[trajectory[0, 1]],
                        z=[trajectory[0, 2]],
                        mode="markers",
                        marker=dict(size=8, color="#2563eb"),
                    ),
                    go.Scatter3d(
                        x=[goal[0]],
                        y=[goal[1]],
                        z=[goal[2]],
                        mode="markers",
                        marker=dict(size=10, color="#eab308", symbol="diamond"),
                    ),
                    go.Scatter3d(
                        x=[trajectory[index, 0]],
                        y=[trajectory[index, 1]],
                        z=[trajectory[index, 2]],
                        mode="markers",
                        marker=dict(size=9, color="#14b8a6", line=dict(color="#ecfeff", width=2)),
                    ),
                ],
                traces=[len(obstacles), len(obstacles) + 1, len(obstacles) + 2, drone_trace_index],
            )
        )

    fig.frames = frames
    fig.update_layout(
        title="三维导航轨迹动态展示",
        template="plotly_white",
        paper_bgcolor="#f8fafc",
        font=dict(family="Microsoft YaHei, SimHei, Arial", size=14, color="#0f172a"),
        scene=dict(
            bgcolor="#eff6ff",
            xaxis=dict(title="X / m", range=[0, space_size[0]], backgroundcolor="#eff6ff", gridcolor="#bfdbfe"),
            yaxis=dict(title="Y / m", range=[0, space_size[1]], backgroundcolor="#eff6ff", gridcolor="#bfdbfe"),
            zaxis=dict(title="Z / m", range=[0, space_size[2]], backgroundcolor="#eff6ff", gridcolor="#bfdbfe"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.7),
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.15)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=0, r=0, b=0, t=70),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.5,
                "y": 1.08,
                "xanchor": "center",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "播放轨迹",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 90, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "暂停",
                        "method": "animate",
                        "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "x": 0.1,
                "y": 0.02,
                "len": 0.8,
                "currentvalue": {"prefix": "轨迹进度: ", "font": {"size": 15}},
                "steps": [
                    {
                        "label": str(i + 1),
                        "method": "animate",
                        "args": [
                            [str(i)],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}},
                        ],
                    }
                    for i in range(len(frames))
                ],
            }
        ],
    )

    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def _create_sphere(center: np.ndarray, radius: float, color: str, opacity: float) -> go.Surface:
    u = np.linspace(0.0, 2.0 * np.pi, 40)
    v = np.linspace(0.0, np.pi, 20)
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
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.4, roughness=0.3),
    )


def _create_floor(space_size: tuple[float, float, float]) -> go.Surface:
    x = np.linspace(0, space_size[0], 50)
    y = np.linspace(0, space_size[1], 50)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)
    intensity = np.sin(xx / space_size[0] * np.pi) * np.cos(yy / space_size[1] * np.pi)
    return go.Surface(
        x=xx,
        y=yy,
        z=zz,
        surfacecolor=intensity,
        colorscale=[[0.0, "#dbeafe"], [0.5, "#eff6ff"], [1.0, "#bfdbfe"]],
        showscale=False,
        opacity=0.95,
        hoverinfo="skip",
    )


def _create_box_edges(space_size: tuple[float, float, float]) -> list[go.Scatter3d]:
    x_max, y_max, z_max = space_size
    corners = np.array(
        [
            [0, 0, 0],
            [x_max, 0, 0],
            [x_max, y_max, 0],
            [0, y_max, 0],
            [0, 0, z_max],
            [x_max, 0, z_max],
            [x_max, y_max, z_max],
            [0, y_max, z_max],
        ],
        dtype=np.float32,
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    traces = []
    for start, end in edges:
        traces.append(
            go.Scatter3d(
                x=[corners[start, 0], corners[end, 0]],
                y=[corners[start, 1], corners[end, 1]],
                z=[corners[start, 2], corners[end, 2]],
                mode="lines",
                line=dict(color="rgba(30,41,59,0.38)", width=4),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    return traces


def save_cinematic_trajectory_html(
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
    fig.add_trace(_create_floor(space_size))
    for edge in _create_box_edges(space_size):
        fig.add_trace(edge)

    for index, obstacle in enumerate(obstacles):
        fig.add_trace(_create_sphere(obstacle, obstacle_radius, color="#f97316", opacity=0.34))
        fig.add_trace(
            go.Scatter3d(
                x=[obstacle[0]],
                y=[obstacle[1]],
                z=[obstacle[2] + obstacle_radius + 0.3],
                mode="text",
                text=[f"障碍 {index + 1}"],
                textfont=dict(color="#9a3412", size=12),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(_create_sphere(goal, 0.55, color="#fde047", opacity=0.25))
    fig.add_trace(
        go.Scatter3d(
            x=trajectory[:, 0],
            y=trajectory[:, 1],
            z=trajectory[:, 2],
            mode="lines",
            line=dict(color="#0f766e", width=10),
            name="飞行轨迹",
        )
    )
    fig.add_trace(go.Scatter3d(x=[trajectory[0, 0]], y=[trajectory[0, 1]], z=[trajectory[0, 2]], mode="markers+text", marker=dict(size=7, color="#2563eb"), text=["起点"], textposition="top center", name="起点"))
    fig.add_trace(go.Scatter3d(x=[goal[0]], y=[goal[1]], z=[goal[2]], mode="markers+text", marker=dict(size=9, color="#eab308", symbol="diamond"), text=["目标点"], textposition="top center", name="目标点"))
    drone_trace_index = len(fig.data)
    fig.add_trace(go.Scatter3d(x=[trajectory[0, 0]], y=[trajectory[0, 1]], z=[trajectory[0, 2]], mode="markers", marker=dict(size=10, color="#14b8a6", line=dict(color="#ecfeff", width=2)), name="无人机"))

    frames = []
    sample_step = max(1, len(trajectory) // 160)
    sampled_indices = list(range(0, len(trajectory), sample_step))
    if sampled_indices[-1] != len(trajectory) - 1:
        sampled_indices.append(len(trajectory) - 1)
    line_trace_index = 1 + len(_create_box_edges(space_size)) + len(obstacles) * 2 + 1
    start_trace_index = line_trace_index + 1
    goal_trace_index = line_trace_index + 2

    for frame_id, index in enumerate(sampled_indices):
        camera_progress = index / max(len(trajectory) - 1, 1)
        frames.append(
            go.Frame(
                name=str(frame_id),
                data=[
                    go.Scatter3d(x=trajectory[: index + 1, 0], y=trajectory[: index + 1, 1], z=trajectory[: index + 1, 2], mode="lines", line=dict(color="#0f766e", width=10)),
                    go.Scatter3d(x=[trajectory[0, 0]], y=[trajectory[0, 1]], z=[trajectory[0, 2]], mode="markers+text", marker=dict(size=7, color="#2563eb"), text=["起点"], textposition="top center"),
                    go.Scatter3d(x=[goal[0]], y=[goal[1]], z=[goal[2]], mode="markers+text", marker=dict(size=9, color="#eab308", symbol="diamond"), text=["目标点"], textposition="top center"),
                    go.Scatter3d(x=[trajectory[index, 0]], y=[trajectory[index, 1]], z=[trajectory[index, 2]], mode="markers", marker=dict(size=10, color="#14b8a6", line=dict(color="#ecfeff", width=2))),
                ],
                traces=[line_trace_index, start_trace_index, goal_trace_index, drone_trace_index],
                layout=go.Layout(
                    scene_camera=dict(
                        eye=dict(
                            x=1.75 - 0.35 * camera_progress,
                            y=1.45 - 0.25 * camera_progress,
                            z=1.18 - 0.18 * camera_progress,
                        )
                    )
                ),
            )
        )

    fig.frames = frames
    fig.update_layout(
        title="三维受限空间导航场景动态展示",
        template="plotly_white",
        paper_bgcolor="#e0f2fe",
        font=dict(family="Microsoft YaHei, SimHei, Arial", size=14, color="#0f172a"),
        scene=dict(
            bgcolor="#f8fafc",
            xaxis=dict(title="X / m", range=[0, space_size[0]], showbackground=False, gridcolor="#93c5fd", zeroline=False),
            yaxis=dict(title="Y / m", range=[0, space_size[1]], showbackground=False, gridcolor="#93c5fd", zeroline=False),
            zaxis=dict(title="Z / m", range=[0, space_size[2]], showbackground=False, gridcolor="#93c5fd", zeroline=False),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.72),
            camera=dict(eye=dict(x=1.75, y=1.45, z=1.18)),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=0, r=0, b=10, t=70),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.5,
                "y": 1.08,
                "xanchor": "center",
                "yanchor": "top",
                "buttons": [
                    {"label": "播放场景", "method": "animate", "args": [None, {"frame": {"duration": 85, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]},
                    {"label": "暂停", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]},
                ],
            }
        ],
        sliders=[
            {
                "x": 0.1,
                "y": 0.03,
                "len": 0.8,
                "currentvalue": {"prefix": "轨迹帧: ", "font": {"size": 15}},
                "steps": [
                    {"label": str(i + 1), "method": "animate", "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]}
                    for i in range(len(frames))
                ],
            }
        ],
    )

    fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path

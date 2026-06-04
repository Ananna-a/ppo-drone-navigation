from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import dash
from dash import Input, Output, State, dcc, html, no_update
import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import DeepSeekProvider
from planner.ppo_navigation_service import create_scene, rollout_ppo_policy, rollout_ppo_waypoints


MODEL_PATH = PROJECT_ROOT / "models" / "ppo_drone_best.zip"
METRICS_PATH = PROJECT_ROOT / "outputs" / "ppo_iteration_metrics.csv"
AUTO_METRICS_PATH = PROJECT_ROOT / "outputs" / "auto_train_95_metrics.csv"
DEFAULT_GOAL = np.array([16.0, 16.0, 9.6], dtype=np.float32)
SPACE_SIZE = (20.0, 20.0, 12.0)


def _empty_result(goal: np.ndarray | None = None) -> dict[str, Any]:
    target = np.asarray(goal if goal is not None else DEFAULT_GOAL, dtype=np.float32)
    return {
        "trajectory": [],
        "actions": [],
        "goal": target.astype(float).tolist(),
        "success": False,
        "collided": False,
        "violated_boundary": False,
        "truncated": False,
        "total_reward": 0.0,
        "steps": 0,
        "final_distance": 0.0,
        "min_obstacle_distance": 0.0,
        "message": "等待执行 PPO",
        "model_path": str(MODEL_PATH),
        "waypoints": None,
    }


def _load_metrics() -> pd.DataFrame:
    if AUTO_METRICS_PATH.exists():
        df = pd.read_csv(AUTO_METRICS_PATH)
        if "round" in df.columns:
            df = df.copy()
            df["iteration"] = np.arange(1, len(df) + 1)
            df["timesteps"] = df["iteration"] * df["added_timesteps"].fillna(50000)
        return df
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame(
        [
            {"iteration": 1, "timesteps": 10000, "avg_reward": -100.46, "success_rate": 0.00, "collision_rate": 0.03, "avg_final_distance": 20.87},
            {"iteration": 2, "timesteps": 120000, "avg_reward": 106.34, "success_rate": 0.57, "collision_rate": 0.23, "avg_final_distance": 3.73},
            {"iteration": 3, "timesteps": 300000, "avg_reward": 128.66, "success_rate": 0.70, "collision_rate": 0.20, "avg_final_distance": 3.08},
        ]
    )


def _sphere_surface(center: np.ndarray, radius: float, color: str, opacity: float = 0.36) -> go.Surface:
    u = np.linspace(0.0, 2.0 * np.pi, 18)
    v = np.linspace(0.0, np.pi, 10)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return go.Surface(x=x, y=y, z=z, colorscale=[[0, color], [1, color]], showscale=False, opacity=opacity, hoverinfo="skip")


def _floor_surface(space_size: tuple[float, float, float]) -> go.Surface:
    x = np.linspace(0, space_size[0], 8)
    y = np.linspace(0, space_size[1], 8)
    xx, yy = np.meshgrid(x, y)
    zz = np.zeros_like(xx)
    return go.Surface(
        x=xx,
        y=yy,
        z=zz,
        colorscale=[[0, "#f8fafc"], [1, "#e0f2fe"]],
        showscale=False,
        opacity=0.86,
        hoverinfo="skip",
    )


def _box_edges(space_size: tuple[float, float, float]) -> list[go.Scatter3d]:
    x, y, z = space_size
    lines = [
        ([0, x], [0, 0], [0, 0]),
        ([x, x], [0, y], [0, 0]),
        ([x, 0], [y, y], [0, 0]),
        ([0, 0], [y, 0], [0, 0]),
        ([0, x], [0, 0], [z, z]),
        ([x, x], [0, y], [z, z]),
        ([x, 0], [y, y], [z, z]),
        ([0, 0], [y, 0], [z, z]),
        ([0, 0], [0, 0], [0, z]),
        ([x, x], [0, 0], [0, z]),
        ([x, x], [y, y], [0, z]),
        ([0, 0], [y, y], [0, z]),
    ]
    return [go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="rgba(71,85,105,0.38)", width=3), hoverinfo="skip", showlegend=False) for lx, ly, lz in lines]


def _camera_for(view_mode: str) -> dict[str, Any]:
    cameras = {
        "俯视": dict(eye=dict(x=0.0, y=0.0, z=2.15), up=dict(x=0, y=1, z=0)),
        "斜视": dict(eye=dict(x=1.18, y=1.18, z=0.82)),
        "正视": dict(eye=dict(x=0.0, y=1.85, z=0.55)),
        "侧视": dict(eye=dict(x=1.85, y=0.0, z=0.55)),
    }
    return cameras.get(view_mode, cameras["斜视"])


def _extract_camera(relayout_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not relayout_data:
        return None
    if isinstance(relayout_data.get("scene.camera"), dict):
        return relayout_data["scene.camera"]
    camera: dict[str, Any] = {}
    for key, value in relayout_data.items():
        if not key.startswith("scene.camera."):
            continue
        parts = key.split(".")[2:]
        target = camera
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return camera or None


def _format_coord(point: np.ndarray | list[float]) -> str:
    values = np.asarray(point, dtype=np.float32)
    return f"({values[0]:.1f}, {values[1]:.1f}, {values[2]:.1f})"


def _round_coord(value: float) -> float:
    return round(float(value), 1)


def _round_goal(goal: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(goal, dtype=float)
    return np.array([_round_coord(values[0]), _round_coord(values[1]), _round_coord(values[2])], dtype=float)


def _clip_goal(goal: np.ndarray | list[float]) -> np.ndarray:
    clipped = np.asarray(goal, dtype=np.float32).copy()
    clipped[0] = float(np.clip(clipped[0], 0.5, 19.5))
    clipped[1] = float(np.clip(clipped[1], 0.5, 19.5))
    clipped[2] = float(np.clip(clipped[2], 0.5, 12.0))
    return _round_goal(clipped)


def _scene_context_for_deepseek(scene: dict[str, Any]) -> dict[str, Any]:
    obstacles = np.asarray(scene["obstacles"], dtype=np.float32)
    obstacle_radius = round(float(scene.get("obstacle_radius", 1.5)), 1)
    goal_radius = round(float(scene.get("goal_radius", 1.0)), 1)
    return {
        "space_size": [20.0, 20.0, 12.0],
        "coordinate_rule": {
            "x": "越小越靠左，越大越靠右",
            "y": "越小越靠后，越大越靠前",
            "z": "高度，越小越低，越大越高",
        },
        "start": _round_goal(scene["start"]).astype(float).tolist(),
        "current_goal": _round_goal(scene["goal"]).astype(float).tolist(),
        "obstacle_radius": obstacle_radius,
        "goal_radius": goal_radius,
        "minimum_safe_distance_to_obstacle_center": round(obstacle_radius + goal_radius, 1),
        "recommended_orbit_radius_to_obstacle_center": round(obstacle_radius + goal_radius + 1.0, 1),
        "obstacles": {
            f"obstacle_{index + 1}": {
                "label": f"障碍{index + 1}",
                "center": _round_goal(obstacle).astype(float).tolist(),
            }
            for index, obstacle in enumerate(obstacles)
        },
    }


def _validate_goal(scene: dict[str, Any], goal: np.ndarray | list[float]) -> tuple[bool, str]:
    target = np.asarray(goal, dtype=float)
    if target.shape != (3,):
        return False, "目标不是三维坐标。"
    if not (0.5 <= target[0] <= 19.5 and 0.5 <= target[1] <= 19.5 and 0.5 <= target[2] <= 12.0):
        return False, "目标超出允许范围：X/Y 需在 0.5-19.5，Z 需在 0.5-12.0。"
    obstacles = np.asarray(scene["obstacles"], dtype=float)
    if len(obstacles) == 0:
        return True, "目标检查通过。"
    distances = np.linalg.norm(obstacles - target, axis=1)
    nearest_index = int(np.argmin(distances))
    obstacle_radius = float(scene.get("obstacle_radius", 1.5))
    goal_radius = float(scene.get("goal_radius", 1.0))
    minimum_distance = obstacle_radius + goal_radius
    nearest_distance = float(distances[nearest_index])
    if nearest_distance < minimum_distance:
        return (
            False,
            f"目标离障碍{nearest_index + 1}中心仅 {nearest_distance:.2f}m，小于安全要求 {minimum_distance:.2f}m；"
            "目标成功半径会碰到障碍，默认禁止执行。",
        )
    return True, f"目标检查通过；最近障碍为障碍{nearest_index + 1}，中心距离 {nearest_distance:.2f}m。"


def _normalize_waypoints(raw_waypoints: Any, final_goal: np.ndarray | None) -> list[list[float]]:
    normalized: list[list[float]] = []
    if isinstance(raw_waypoints, list):
        for item in raw_waypoints:
            try:
                point = _clip_goal(item)
            except (TypeError, ValueError, IndexError):
                continue
            normalized.append(point.astype(float).tolist())
    if final_goal is not None:
        final = _round_goal(final_goal).astype(float).tolist()
        if not normalized or np.linalg.norm(np.asarray(normalized[-1], dtype=float) - np.asarray(final, dtype=float)) > 0.35:
            normalized.append(final)
    return normalized


def _validate_waypoints(scene: dict[str, Any], waypoints: list[list[float]]) -> tuple[bool, str]:
    if not waypoints:
        return True, "未使用多航点任务。"
    invalid_messages: list[str] = []
    for index, waypoint in enumerate(waypoints, start=1):
        valid, message = _validate_goal(scene, waypoint)
        if not valid:
            invalid_messages.append(f"航点{index}: {message}")
    if invalid_messages:
        return False, "；".join(invalid_messages)
    return True, f"已生成 {len(waypoints)} 个安全航点。"


def _repair_waypoint_mission(
    command: str,
    scene: dict[str, Any],
    goal: np.ndarray,
    waypoints: list[list[float]],
) -> tuple[np.ndarray, list[list[float]], str]:
    if not _requires_waypoints(command) or len(waypoints) <= 1:
        return goal, waypoints, ""
    safe_waypoints = [point for point in waypoints if _validate_goal(scene, point)[0]]
    if len(safe_waypoints) < 2:
        return goal, waypoints, ""
    goal_valid, _ = _validate_goal(scene, goal)
    last_safe = _round_goal(safe_waypoints[-1])
    if goal_valid and len(safe_waypoints) == len(waypoints) and np.linalg.norm(last_safe - _round_goal(goal)) <= 0.35:
        return goal, waypoints, ""
    return last_safe, safe_waypoints, "已按 DeepSeek 返回的安全航点剔除不可行航点，并把最终目标对齐到最后一个安全航点。"


def _mission_payload(goal: np.ndarray, waypoints: list[list[float]] | None = None) -> dict[str, Any]:
    safe_waypoints = waypoints or []
    return {
        "goal": _round_goal(goal).astype(float).tolist(),
        "waypoints": safe_waypoints,
        "mode": "waypoints" if len(safe_waypoints) > 1 else "single_goal",
    }


def _requires_waypoints(command: str) -> bool:
    text = command.strip()
    return any(keyword in text for keyword in ("绕", "环绕", "一圈", "先到", "再到", "经过", "巡航"))


def _deepseek_parse_with_validation(command: str, scene: dict[str, Any]) -> tuple[np.ndarray | None, dict[str, Any] | None, str]:
    provider = DeepSeekProvider()
    context = _scene_context_for_deepseek(scene)
    parsed = provider.parse_command(command, scene_context=context)
    if parsed.target is None:
        return None, None, f"{parsed.source}；没有解析出目标。"

    goal = _clip_goal(parsed.target)
    waypoints = _normalize_waypoints(parsed.constraints.get("waypoints"), goal)
    goal, waypoints, repair_message = _repair_waypoint_mission(command, scene, goal, waypoints)
    valid, validation_message = _validate_goal(scene, goal)
    waypoints_valid, waypoints_message = _validate_waypoints(scene, waypoints)
    mission_shape_valid = not (_requires_waypoints(command) and len(waypoints) <= 1)
    if valid and waypoints_valid and mission_shape_valid:
        mission = _mission_payload(goal, waypoints if len(waypoints) > 1 else [])
        return goal, mission, f"{parsed.source}；{validation_message} {waypoints_message} {repair_message}".strip()
    if not mission_shape_valid:
        waypoints_message = f"{waypoints_message}；该指令属于多段/绕飞任务，但 DeepSeek 首次未返回有效航点。"

    retry_command = (
        f"原始用户指令：{command}\n"
        f"你刚才返回的目标 {goal.astype(float).tolist()} 或航点 {waypoints} 不可行：{validation_message} {waypoints_message}\n"
        "请重新基于当前地图坐标推理一个可行目标。要求：不要落在任何障碍物内部，"
        "且目标和所有 waypoints 到所有障碍物中心的距离至少达到 minimum_safe_distance_to_obstacle_center。"
        "如果原始指令是绕飞、环绕、飞一圈、先到再到、经过某处，请必须返回 waypoints 数组。"
    )
    retry = provider.parse_command(retry_command, scene_context=context)
    if retry.target is None:
        return goal, _mission_payload(goal, waypoints if len(waypoints) > 1 else []), f"{retry.source}；第一次目标不可行且重试失败：{validation_message}"
    retry_goal = _clip_goal(retry.target)
    retry_waypoints = _normalize_waypoints(retry.constraints.get("waypoints"), retry_goal)
    retry_goal, retry_waypoints, retry_repair_message = _repair_waypoint_mission(command, scene, retry_goal, retry_waypoints)
    retry_valid, retry_validation = _validate_goal(scene, retry_goal)
    retry_waypoints_valid, retry_waypoints_message = _validate_waypoints(scene, retry_waypoints)
    retry_shape_valid = not (_requires_waypoints(command) and len(retry_waypoints) <= 1)
    if not retry_shape_valid:
        retry_waypoints_message = f"{retry_waypoints_message}；该指令仍缺少多段航点。"
    retry_mission = _mission_payload(retry_goal, retry_waypoints if len(retry_waypoints) > 1 else [])
    if retry_valid and retry_waypoints_valid and retry_shape_valid:
        return retry_goal, retry_mission, f"{retry.source}；DeepSeek 已根据可行性反馈重新推理；{retry_validation} {retry_waypoints_message} {retry_repair_message}".strip()
    return retry_goal, retry_mission, f"{retry.source}；DeepSeek 重试后目标或航点仍不合理：{retry_validation} {retry_waypoints_message} {retry_repair_message}".strip()


def build_coordinate_table(scene: dict[str, Any], result: dict[str, Any]) -> html.Div:
    start = np.asarray(scene["start"], dtype=np.float32)
    goal = np.asarray(result.get("goal", scene["goal"]), dtype=np.float32)
    obstacles = np.asarray(scene["obstacles"], dtype=np.float32)
    rows = [("起点", start), ("目标", goal)]
    rows.extend((f"障碍{i + 1}", obstacle) for i, obstacle in enumerate(obstacles))
    return html.Div(
        [
            html.Div([html.Span("对象"), html.Span("X"), html.Span("Y"), html.Span("Z")], className="coord-row coord-head"),
            *[
                html.Div(
                    [
                        html.Strong(name),
                        html.Span(f"{point[0]:.1f}"),
                        html.Span(f"{point[1]:.1f}"),
                        html.Span(f"{point[2]:.1f}"),
                    ],
                    className="coord-row",
                )
                for name, point in rows
            ],
        ],
        className="coord-table",
    )


def build_3d_figure(
    scene: dict[str, Any],
    result: dict[str, Any],
    frame_index: int,
    view_mode: str = "斜视",
    camera: dict[str, Any] | None = None,
) -> go.Figure:
    obstacles = np.asarray(scene["obstacles"], dtype=np.float32)
    start = np.asarray(scene["start"], dtype=np.float32)
    goal = np.asarray(result.get("goal", scene["goal"]), dtype=np.float32)
    trajectory = np.asarray(result.get("trajectory", []), dtype=np.float32)
    waypoints = np.asarray(result.get("waypoints") or [], dtype=np.float32)
    space_size = tuple(float(v) for v in scene["space_size"])

    fig = go.Figure()
    fig.add_trace(_floor_surface(space_size))
    for edge in _box_edges(space_size):
        fig.add_trace(edge)
    for index, obstacle in enumerate(obstacles):
        fig.add_trace(_sphere_surface(obstacle, float(scene["obstacle_radius"]), "#ef4444"))
        fig.add_trace(
            go.Scatter3d(
                x=[obstacle[0]],
                y=[obstacle[1]],
                z=[obstacle[2] + float(scene["obstacle_radius"]) + 0.28],
                mode="text",
                text=[f"障碍{index + 1}"],
                textfont=dict(color="#991b1b", size=12),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(go.Scatter3d(x=[start[0]], y=[start[1]], z=[start[2]], mode="markers+text", marker=dict(size=9, color="#2563eb"), text=["起点"], textposition="top center", name="起点"))
    fig.add_trace(go.Scatter3d(x=[goal[0]], y=[goal[1]], z=[goal[2]], mode="markers+text", marker=dict(size=12, color="#f59e0b", symbol="diamond"), text=["目标"], textposition="top center", name="目标"))
    fig.add_trace(go.Scatter3d(x=[goal[0], goal[0]], y=[goal[1], goal[1]], z=[0, goal[2]], mode="lines", line=dict(color="rgba(245,158,11,0.55)", width=4, dash="dot"), name="目标高度线"))
    fig.add_trace(go.Scatter3d(x=[start[0], goal[0]], y=[start[1], goal[1]], z=[start[2], goal[2]], mode="lines", line=dict(color="rgba(100,116,139,0.42)", width=4, dash="dot"), name="起点到目标参考线"))
    if waypoints.ndim == 2 and waypoints.shape[1] == 3 and len(waypoints) > 1:
        fig.add_trace(
            go.Scatter3d(
                x=waypoints[:, 0],
                y=waypoints[:, 1],
                z=waypoints[:, 2],
                mode="lines+markers+text",
                line=dict(color="rgba(124,58,237,0.55)", width=5, dash="dash"),
                marker=dict(size=6, color="#7c3aed"),
                text=[f"航点{i + 1}" for i in range(len(waypoints))],
                textposition="top center",
                name="DeepSeek航点",
            )
        )

    if len(trajectory) > 0:
        index = int(np.clip(frame_index, 0, len(trajectory) - 1))
        flown = trajectory[: index + 1]
        fig.add_trace(go.Scatter3d(x=trajectory[:, 0], y=trajectory[:, 1], z=trajectory[:, 2], mode="lines", line=dict(color="rgba(15,118,110,0.22)", width=5), name="完整轨迹"))
        fig.add_trace(go.Scatter3d(x=flown[:, 0], y=flown[:, 1], z=flown[:, 2], mode="lines", line=dict(color="#0f766e", width=8), name="已播放轨迹"))
        drone = trajectory[index]
        fig.add_trace(go.Scatter3d(x=[drone[0]], y=[drone[1]], z=[drone[2]], mode="markers", marker=dict(size=12, color="#14b8a6"), name="无人机"))

    fig.update_layout(
        template="plotly_white",
        height=680,
        margin=dict(l=0, r=0, t=0, b=0),
        dragmode="orbit",
        uirevision="keep-user-camera",
        legend=dict(orientation="h", y=0.98, x=0.02, bgcolor="rgba(255,255,255,0.72)"),
        scene=dict(
            domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
            xaxis=dict(title="", range=[0, space_size[0]], gridcolor="#cbd5e1", showticklabels=False, ticks=""),
            yaxis=dict(title="", range=[0, space_size[1]], gridcolor="#cbd5e1", showticklabels=False, ticks=""),
            zaxis=dict(title="", range=[0, space_size[2]], gridcolor="#cbd5e1", showticklabels=False, ticks=""),
            uirevision="keep-user-scene",
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.62),
            camera=camera or _camera_for(view_mode),
        ),
    )
    return fig


def build_training_figure() -> go.Figure:
    df = _load_metrics().drop_duplicates(subset=["timesteps"], keep="last").sort_values("timesteps")
    x = df["timesteps"] / 1000.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df["success_rate"] * 100, mode="lines+markers", name="成功率", line=dict(color="#2563eb", width=4)))
    fig.add_trace(go.Scatter(x=x, y=df["collision_rate"] * 100, mode="lines+markers", name="碰撞率", line=dict(color="#ef4444", width=4)))
    fig.add_hline(y=95, line_dash="dash", line_color="#16a34a", annotation_text="目标 95%")
    fig.update_layout(
        template="plotly_white",
        height=280,
        margin=dict(l=42, r=18, t=18, b=38),
        yaxis=dict(title="比例 / %", range=[0, 100], gridcolor="#e2e8f0"),
        xaxis=dict(title="训练步数 / 千步", gridcolor="#e2e8f0"),
        legend=dict(orientation="h", y=1.15, x=0),
    )
    return fig


def build_episode_summary(result: dict[str, Any]) -> list[html.Div]:
    status = "成功到达" if result.get("success") else "未成功"
    if result.get("collided"):
        status = "发生碰撞"
    elif result.get("violated_boundary"):
        status = "飞出边界"
    elif result.get("truncated"):
        status = "超时结束"
    cards = [
        ("本次预测", status),
        ("累计奖励", f"{float(result.get('total_reward', 0.0)):.1f}"),
        ("仿真步数", f"{int(result.get('steps', 0))} / 300"),
        ("终点离目标", f"{float(result.get('final_distance', 0.0)):.2f} m"),
    ]
    return [html.Div([html.Span(label), html.Strong(value)], className="result-card") for label, value in cards]


def build_status_cards(result: dict[str, Any]) -> list[html.Div]:
    metrics = _load_metrics().drop_duplicates(subset=["timesteps"], keep="last").sort_values("timesteps")
    latest = metrics.iloc[-1]
    best = metrics.loc[metrics["success_rate"].idxmax()]
    cards = [
        ("模型训练步数", f"{int(latest['timesteps'])}"),
        ("历史最好成功率", f"{float(best['success_rate']) * 100:.1f}%"),
        ("最近评估成功率", f"{float(latest['success_rate']) * 100:.1f}%"),
        ("当前目标 X,Y,Z", ", ".join(f"{v:.1f}" for v in result.get("goal", DEFAULT_GOAL))),
    ]
    return [html.Div([html.Span(label), html.Strong(value)], className="metric-card") for label, value in cards]


def _goal_from_values(x: float, y: float, z: float) -> np.ndarray:
    return np.array([float(x), float(y), float(z)], dtype=np.float32)


app = dash.Dash(__name__, assets_folder=str(PROJECT_ROOT / "assets"), title="PPO无人机导航控制台")
server = app.server

initial_scene = create_scene(seed=42, goal=DEFAULT_GOAL)
initial_result = _empty_result(DEFAULT_GOAL)

app.layout = html.Div(
    [
        dcc.Store(id="scene-store", data=initial_scene.to_dict()),
        dcc.Store(id="result-store", data=initial_result),
        dcc.Store(id="mission-store", data=_mission_payload(DEFAULT_GOAL)),
        dcc.Store(id="view-store", data="斜视"),
        dcc.Store(id="camera-store", data=None),
        dcc.Store(id="frame-store", data=0),
        dcc.Interval(id="playback-timer", interval=900, disabled=True),
        dcc.Interval(id="metrics-refresh", interval=5000),
        html.Header(
            [
                html.Div([html.H1("PPO无人机自主导航控制台"), html.P("设置三维目标点，执行 PPO 预测，观察真实策略飞行轨迹。")]),
                html.Div(id="top-metrics", className="top-metrics"),
            ],
            className="hero",
        ),
        html.Main(
            [
                html.Section(
                    [
                        html.Div([html.H2("1. 坐标控制台"), html.P("输入目标 XYZ 坐标；X 越大越靠右，Y 越大越靠前，Z 是高度。")], className="panel-title"),
                        html.Div(
                            [
                                html.Label([html.Span("X"), dcc.Input(id="target-x", type="number", min=0.5, max=19.5, step=0.1, value=_round_coord(DEFAULT_GOAL[0]))]),
                                html.Label([html.Span("Y"), dcc.Input(id="target-y", type="number", min=0.5, max=19.5, step=0.1, value=_round_coord(DEFAULT_GOAL[1]))]),
                                html.Label([html.Span("Z"), dcc.Input(id="target-z", type="number", min=0.5, max=12.0, step=0.1, value=_round_coord(DEFAULT_GOAL[2]))]),
                            ],
                            className="xyz-inputs",
                        ),
                        html.Div(
                            [
                                html.Button("设为目标", id="apply-target-btn", n_clicks=0),
                                html.Button("随机地图", id="random-scene-btn", n_clicks=0),
                            ],
                            className="coordinate-actions",
                        ),
                        html.Div(
                            [
                                html.Label("DeepSeek 辅助指令"),
                                dcc.Textarea(id="command-input", value="飞到障碍1和障碍3中间位置", className="command-box"),
                                html.Button("用 DeepSeek 填入目标", id="deepseek-btn", n_clicks=0),
                                html.P("系统会把当前地图坐标一起发给 DeepSeek，由 API 推理最终 XYZ；绕飞、先后顺序等任务会返回多段航点。"),
                            ],
                            className="deepseek-box",
                        ),
                        dcc.Checklist(
                            id="allow-invalid-run",
                            options=[{"label": "允许失败演示：即使目标贴近/落入障碍也执行", "value": "allow"}],
                            value=[],
                            className="demo-toggle",
                        ),
                        html.Div(id="status-text", className="status-text", children="目标输入范围：X 0.5-19.5，Y 0.5-19.5，Z 0.5-12.0。"),
                        html.Div(id="result-cards", className="result-grid"),
                        html.Div([html.H3("地图坐标"), html.Div(id="coordinate-table")], className="coordinate-list"),
                    ],
                    className="panel target-panel",
                ),
                html.Section(
                    [
                        html.Div([html.H2("2. 三维 PPO 飞行结果"), html.P("拖动鼠标可以自由旋转视角；播放结束会自动停止，不再强行重置相机。")], className="panel-title"),
                        html.Div(
                            [
                                html.Button("俯视", id="view-top", n_clicks=0),
                                html.Button("斜视", id="view-iso", n_clicks=0),
                                html.Button("正视", id="view-front", n_clicks=0),
                                html.Button("侧视", id="view-side", n_clicks=0),
                            ],
                            className="view-row",
                        ),
                        dcc.Graph(
                            id="flight-graph",
                            figure=build_3d_figure(initial_scene.to_dict(), initial_result, 0, "斜视"),
                            config={"displaylogo": False, "scrollZoom": True},
                            className="flight-graph",
                        ),
                        html.Div(
                            [
                                html.Button("执行 PPO 预测", id="run-ppo-btn", n_clicks=0),
                                html.Button("播放轨迹", id="play-btn", n_clicks=0),
                                html.Button("暂停播放", id="pause-btn", n_clicks=0),
                            ],
                            className="primary-actions",
                        ),
                    ],
                    className="panel flight-panel",
                ),
                html.Section(
                    [
                        html.Div([html.H2("3. 训练效果"), html.P("页面只展示训练结果；正式训练请运行训练脚本，避免误点短轮训练造成指标混乱。")], className="panel-title"),
                        dcc.Graph(id="training-graph", figure=build_training_figure(), config={"displaylogo": False}),
                    ],
                    className="panel training-panel",
                ),
            ],
            className="dashboard",
        ),
    ],
    className="app-shell",
)


@app.callback(
    Output("view-store", "data"),
    Output("camera-store", "data", allow_duplicate=True),
    Input("view-top", "n_clicks"),
    Input("view-iso", "n_clicks"),
    Input("view-front", "n_clicks"),
    Input("view-side", "n_clicks"),
    State("view-store", "data"),
    prevent_initial_call=True,
)
def set_view(_top: int, _iso: int, _front: int, _side: int, current: str):
    trigger = dash.ctx.triggered_id
    view = current
    if trigger == "view-top":
        view = "俯视"
    elif trigger == "view-front":
        view = "正视"
    elif trigger == "view-side":
        view = "侧视"
    elif trigger == "view-iso":
        view = "斜视"
    return view, _camera_for(view)


@app.callback(
    Output("camera-store", "data"),
    Input("flight-graph", "relayoutData"),
    State("camera-store", "data"),
    prevent_initial_call=True,
)
def remember_camera(relayout_data, current_camera):
    camera = _extract_camera(relayout_data)
    return camera if camera else current_camera


@app.callback(
    Output("scene-store", "data", allow_duplicate=True),
    Output("result-store", "data", allow_duplicate=True),
    Output("mission-store", "data", allow_duplicate=True),
    Output("frame-store", "data", allow_duplicate=True),
    Output("status-text", "children", allow_duplicate=True),
    Output("target-x", "value"),
    Output("target-y", "value"),
    Output("target-z", "value"),
    Input("apply-target-btn", "n_clicks"),
    Input("deepseek-btn", "n_clicks"),
    Input("random-scene-btn", "n_clicks"),
    State("scene-store", "data"),
    State("target-x", "value"),
    State("target-y", "value"),
    State("target-z", "value"),
    State("command-input", "value"),
    prevent_initial_call=True,
)
def update_goal_or_scene(_apply, _deepseek, _random, scene_payload, x_value, y_value, z_value, command_text):
    trigger = dash.ctx.triggered_id
    seed = int(scene_payload["seed"])

    if trigger == "random-scene-btn":
        goal = _round_goal(scene_payload["goal"])
        scene = create_scene(seed=seed + 1, goal=goal)
        return scene.to_dict(), _empty_result(goal), _mission_payload(goal), 0, f"已切换随机地图，地图种子：{seed + 1}。", _round_coord(goal[0]), _round_coord(goal[1]), _round_coord(goal[2])

    if trigger == "deepseek-btn":
        command = command_text or ""
        goal, mission, message = _deepseek_parse_with_validation(command, scene_payload)
        if goal is None:
            return no_update, no_update, no_update, no_update, message, no_update, no_update, no_update
        scene = create_scene(seed=seed, goal=goal)
        result = _empty_result(scene.goal)
        result["waypoints"] = (mission or _mission_payload(goal)).get("waypoints", [])
        valid, validation = _validate_goal(scene.to_dict(), goal)
        status = f"{message}；已填入目标：X={goal[0]:.1f}, Y={goal[1]:.1f}, Z={goal[2]:.1f}。"
        if not valid:
            status = f"{status} {validation}"
        return scene.to_dict(), result, mission or _mission_payload(goal), 0, status, _round_coord(goal[0]), _round_coord(goal[1]), _round_coord(goal[2])

    goal = _clip_goal(_goal_from_values(x_value, y_value, z_value))
    scene = create_scene(seed=seed, goal=goal)
    valid, validation = _validate_goal(scene.to_dict(), goal)
    return scene.to_dict(), _empty_result(scene.goal), _mission_payload(goal), 0, f"已设置目标：X={goal[0]:.1f}, Y={goal[1]:.1f}, Z={goal[2]:.1f}。{validation}", _round_coord(goal[0]), _round_coord(goal[1]), _round_coord(goal[2])


@app.callback(
    Output("scene-store", "data", allow_duplicate=True),
    Output("result-store", "data", allow_duplicate=True),
    Output("frame-store", "data", allow_duplicate=True),
    Output("status-text", "children", allow_duplicate=True),
    Output("playback-timer", "disabled", allow_duplicate=True),
    Input("run-ppo-btn", "n_clicks"),
    State("scene-store", "data"),
    State("mission-store", "data"),
    State("allow-invalid-run", "value"),
    prevent_initial_call=True,
)
def run_ppo(_n, scene_payload, mission_payload, allow_invalid):
    goal = np.asarray(scene_payload["goal"], dtype=np.float32)
    valid, validation = _validate_goal(scene_payload, goal)
    if not valid and "allow" not in (allow_invalid or []):
        return no_update, _empty_result(goal), 0, f"{validation} 如需展示错误案例，请勾选“允许失败演示”。", True
    waypoints = (mission_payload or {}).get("waypoints") or []
    if len(waypoints) > 1:
        waypoints_valid, waypoints_message = _validate_waypoints(scene_payload, waypoints)
        if not waypoints_valid and "allow" not in (allow_invalid or []):
            result = _empty_result(goal)
            result["waypoints"] = waypoints
            return no_update, result, 0, f"{waypoints_message} 如需展示错误案例，请勾选“允许失败演示”。", True
        scene, result = rollout_ppo_waypoints(seed=int(scene_payload["seed"]), waypoints=np.asarray(waypoints, dtype=np.float32), model_path=MODEL_PATH)
        message = result.message if waypoints_valid else f"失败演示模式：{waypoints_message} {result.message}"
        return scene.to_dict(), result.to_dict(), 0, message, True
    scene, result = rollout_ppo_policy(seed=int(scene_payload["seed"]), goal=goal, model_path=MODEL_PATH)
    message = result.message if valid else f"失败演示模式：{validation} {result.message}"
    return scene.to_dict(), result.to_dict(), 0, message, True


@app.callback(
    Output("playback-timer", "disabled", allow_duplicate=True),
    Input("play-btn", "n_clicks"),
    Input("pause-btn", "n_clicks"),
    State("result-store", "data"),
    prevent_initial_call=True,
)
def toggle_play(_play, _pause, result):
    if dash.ctx.triggered_id == "play-btn" and result.get("trajectory"):
        return False
    return True


@app.callback(
    Output("frame-store", "data"),
    Output("playback-timer", "disabled"),
    Input("playback-timer", "n_intervals"),
    State("frame-store", "data"),
    State("result-store", "data"),
    prevent_initial_call=True,
)
def next_frame(_tick, frame, result):
    trajectory = result.get("trajectory", [])
    if not trajectory:
        return 0, True
    next_index = min(int(frame or 0) + 3, len(trajectory) - 1)
    return next_index, next_index >= len(trajectory) - 1


@app.callback(
    Output("flight-graph", "figure"),
    Input("scene-store", "data"),
    Input("result-store", "data"),
    Input("view-store", "data"),
    Input("camera-store", "data"),
    Input("frame-store", "data"),
)
def refresh_flight(scene, result, view_mode, camera, frame):
    return build_3d_figure(scene, result, int(frame or 0), str(view_mode), camera)


@app.callback(
    Output("result-cards", "children"),
    Input("result-store", "data"),
)
def refresh_result_cards(result):
    return build_episode_summary(result)


@app.callback(
    Output("coordinate-table", "children"),
    Input("scene-store", "data"),
    Input("result-store", "data"),
)
def refresh_coordinate_table(scene, result):
    return build_coordinate_table(scene, result)


@app.callback(
    Output("training-graph", "figure"),
    Output("top-metrics", "children"),
    Input("metrics-refresh", "n_intervals"),
    Input("result-store", "data"),
)
def refresh_training_and_metrics(_refresh, result):
    return build_training_figure(), build_status_cards(result)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)

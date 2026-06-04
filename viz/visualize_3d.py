from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _draw_sphere(ax: plt.Axes, center: np.ndarray, radius: float) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 32)
    v = np.linspace(0.0, np.pi, 16)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="#ef4444", alpha=0.25, linewidth=0)


def save_episode_figure(
    trajectory: np.ndarray,
    obstacles: np.ndarray,
    goal: np.ndarray,
    output_path: str | Path,
    space_size: tuple[float, float, float] = (20.0, 20.0, 12.0),
    obstacle_radius: float = 1.5,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="#2563eb", linewidth=2.2, label="飞行轨迹")
    ax.scatter(*trajectory[0], color="#16a34a", s=80, label="起点")
    ax.scatter(*goal, color="#f59e0b", s=100, label="目标点")

    for obstacle in obstacles:
        _draw_sphere(ax, obstacle, obstacle_radius)

    ax.set_xlim(0, space_size[0])
    ax.set_ylim(0, space_size[1])
    ax.set_zlim(0, space_size[2])
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.set_title("四旋翼无人机三维导航轨迹")
    ax.legend(loc="upper left")
    ax.view_init(elev=24, azim=42)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path

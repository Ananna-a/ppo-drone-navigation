from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

from planner.task_planner import PlannerConfig, TaskPlanner


@dataclass(slots=True)
class CommandParserConfig:
    space_size: tuple[float, float, float] = (20.0, 20.0, 12.0)
    default_height: float = 6.0


@dataclass(slots=True)
class ParsedCommand:
    intent: str
    target: np.ndarray | None
    constraints: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    source: str = "本地规则解析器"

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "target": None if self.target is None else self.target.astype(float).tolist(),
            "constraints": self.constraints,
            "raw_text": self.raw_text,
            "source": self.source,
        }


class RuleBasedCommandParser:
    """本地自然语言解析器，同时作为后续 LLM 接口的降级方案。"""

    def __init__(self, config: CommandParserConfig | None = None) -> None:
        self.config = config or CommandParserConfig()
        planner_config = PlannerConfig(space_size=self.config.space_size, default_height=self.config.default_height)
        self.task_planner = TaskPlanner(planner_config)

    def parse(self, text: str) -> ParsedCommand:
        command = text.strip()
        if not command:
            return ParsedCommand(intent="noop", target=None, raw_text=text)

        if any(keyword in command for keyword in ("重置", "重新生成", "随机地图", "换地图")):
            return ParsedCommand(intent="reset_scene", target=None, raw_text=text)

        target = self._parse_coordinate_with_optional_height(command)
        if target is None:
            target = self.task_planner.parse(command)

        constraints: dict[str, Any] = {
            "avoid_obstacles": True,
            "smooth_path": True,
        }
        if any(keyword in command for keyword in ("高处", "高空", "顶部", "上方")):
            constraints["prefer_altitude"] = "high"
        if any(keyword in command for keyword in ("低处", "贴近地面", "低空")):
            constraints["prefer_altitude"] = "low"
        if any(keyword in command for keyword in ("保守", "安全", "远离障碍")):
            constraints["safety_margin"] = 1.0
        if any(keyword in command for keyword in ("快速", "最短", "尽快")):
            constraints["prefer_short_path"] = True

        return ParsedCommand(intent="navigate", target=target, constraints=constraints, raw_text=text)

    def _parse_coordinate_with_optional_height(self, command: str) -> np.ndarray | None:
        pattern = r"(-?\d+(?:\.\d+)?)\s*[,， ]\s*(-?\d+(?:\.\d+)?)(?:\s*[,， ]\s*(-?\d+(?:\.\d+)?))?"
        match = re.search(pattern, command)
        if not match:
            return None
        x = float(match.group(1))
        y = float(match.group(2))
        z = float(match.group(3)) if match.group(3) is not None else self.config.default_height
        point = np.array([x, y, z], dtype=np.float32)
        width, length, height = self.config.space_size
        point[0] = float(np.clip(point[0], 0.5, width - 0.5))
        point[1] = float(np.clip(point[1], 0.5, length - 0.5))
        point[2] = float(np.clip(point[2], 0.5, height))
        return point

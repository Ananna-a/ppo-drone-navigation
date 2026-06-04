from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class PlannerConfig:
    space_size: tuple[float, float, float] = (20.0, 20.0, 12.0)
    default_height: float = 6.0


class TaskPlanner:
    """将自然语言目标解析为环境中的三维坐标。"""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()

    def parse(self, instruction: str) -> np.ndarray:
        instruction = instruction.strip()
        direct_coordinate = self._parse_direct_coordinate(instruction)
        if direct_coordinate is not None:
            return direct_coordinate
        return self._parse_semantic_instruction(instruction)

    def _parse_direct_coordinate(self, instruction: str) -> np.ndarray | None:
        pattern = r"(-?\d+(?:\.\d+)?)\s*[,， ]\s*(-?\d+(?:\.\d+)?)\s*[,， ]\s*(-?\d+(?:\.\d+)?)"
        match = re.search(pattern, instruction)
        if not match:
            return None
        x, y, z = (float(match.group(i)) for i in range(1, 4))
        return self._clip(np.array([x, y, z], dtype=np.float32))

    def _parse_semantic_instruction(self, instruction: str) -> np.ndarray:
        width, length, height = self.config.space_size
        x = width / 2.0
        y = length / 2.0
        z = self.config.default_height

        if "左上角" in instruction:
            x = width * 0.2
            y = length * 0.8
        elif "右上角" in instruction:
            x = width * 0.8
            y = length * 0.8
        elif "左下角" in instruction:
            x = width * 0.2
            y = length * 0.2
        elif "右下角" in instruction:
            x = width * 0.8
            y = length * 0.2

        if "左" in instruction:
            x = width * 0.2
        if "右" in instruction:
            x = width * 0.8
        if "前" in instruction or "上方" in instruction or "上侧" in instruction or "上角" in instruction:
            y = length * 0.8
        if "后" in instruction or "下方" in instruction or "下侧" in instruction or "下角" in instruction:
            y = length * 0.2
        if "中" in instruction or "中心" in instruction:
            x = width * 0.5
            y = length * 0.5

        if "低" in instruction:
            z = height * 0.25
        elif "高" in instruction:
            z = height * 0.8
        elif "顶部" in instruction:
            z = height * 0.92

        return self._clip(np.array([x, y, z], dtype=np.float32))

    def _clip(self, coordinate: np.ndarray) -> np.ndarray:
        clipped = coordinate.astype(np.float32, copy=True)
        clipped[0] = float(np.clip(clipped[0], 0.5, self.config.space_size[0] - 0.5))
        clipped[1] = float(np.clip(clipped[1], 0.5, self.config.space_size[1] - 0.5))
        clipped[2] = float(np.clip(clipped[2], 0.5, self.config.space_size[2]))
        return clipped

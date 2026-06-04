from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .command_parser import ParsedCommand, RuleBasedCommandParser


def _load_local_env() -> dict[str, str]:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class LLMProvider(Protocol):
    """LLM 指令入口协议，后续可接 OpenAI、本地 Ollama 或课程平台接口。"""

    def parse_command(self, text: str, scene_context: dict[str, Any] | None = None) -> ParsedCommand:
        ...


class LocalRuleProvider:
    """默认使用本地规则解析，保证没有网络和密钥时也能完整演示。"""

    def __init__(self, parser: RuleBasedCommandParser | None = None) -> None:
        self.parser = parser or RuleBasedCommandParser()

    def parse_command(self, text: str, scene_context: dict[str, Any] | None = None) -> ParsedCommand:
        return self.parser.parse(text)


class DeepSeekProvider:
    """DeepSeek API 指令解析器，只负责把自然语言转成结构化导航任务。"""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        fallback: RuleBasedCommandParser | None = None,
        timeout: float = 12.0,
    ) -> None:
        local_env = _load_local_env()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or local_env.get("DEEPSEEK_API_KEY", "")
        self.model = model or os.environ.get("DEEPSEEK_MODEL") or local_env.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or local_env.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.fallback = fallback or RuleBasedCommandParser()
        self.timeout = timeout

    def parse_command(self, text: str, scene_context: dict[str, Any] | None = None) -> ParsedCommand:
        if not self.api_key:
            parsed = self.fallback.parse(text)
            parsed.source = "本地规则解析器（未配置 DEEPSEEK_API_KEY）"
            return parsed

        try:
            payload = self._request_json(text, scene_context=scene_context)
            parsed = self._payload_to_command(payload, raw_text=text)
            if scene_context is None and parsed.intent == "navigate" and parsed.target is None and text.strip():
                fallback_parsed = self.fallback.parse(text)
                fallback_parsed.source = f"DeepSeek API / {self.model} 已连接，但目标坐标由本地规则兜底"
                return fallback_parsed
            if scene_context is None and parsed.intent == "navigate" and any(keyword in text for keyword in ("左", "右", "上角", "下角", "高处", "低处", "中心")):
                corrected = self.fallback.parse(text)
                corrected.source = f"DeepSeek API / {self.model} 已连接，空间坐标由本地规则校正"
                return corrected
            parsed.source = f"DeepSeek API / {self.model}"
            return parsed
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            if scene_context is not None:
                return ParsedCommand(
                    intent="navigate",
                    target=None,
                    constraints={},
                    raw_text=text,
                    source=f"DeepSeek API 调用失败：{exc.__class__.__name__}",
                )
            parsed = self.fallback.parse(text)
            parsed.source = f"本地规则解析器（DeepSeek 解析失败：{exc.__class__.__name__}）"
            return parsed

    def _request_json(self, text: str, scene_context: dict[str, Any] | None = None) -> dict[str, Any]:
        system_prompt = (
            "你是无人机导航任务解析器。请只输出 json，不要输出解释。"
            "JSON 字段必须包含 intent、target、constraints，可选包含 waypoints。"
            "intent 只能是 navigate 或 reset_scene。除非用户明确要求重置地图，否则必须输出 navigate。"
            "target 是三维坐标数组 [x,y,z] 或 null，坐标范围 x/y 为 0 到 20，z 为 0.5 到 12。"
            "waypoints 是可选字段，表示多段任务航点数组，例如 [[x1,y1,z1],[x2,y2,z2]]。"
            "如果用户只要求飞到某处，waypoints 可以省略或为空；如果用户要求绕飞、环绕、先到某处再到某处，必须输出 waypoints，且 target 必须等于最后一个航点。"
            "如果用户文本包含“绕”“绕着”“环绕”“一圈”“先到”“再到”之一，waypoints 不得为空，不能只返回 current_goal。"
            "如果提供了当前地图坐标，你必须优先基于地图坐标推理，而不是套用固定默认点。"
            "current_goal 只是页面当前值，不是默认答案；除非用户明确要求保持当前目标，否则不要直接返回 current_goal。"
            "当前地图里 obstacle_1 到 obstacle_5 分别对应页面里的障碍1到障碍5。"
            "minimum_safe_distance_to_obstacle_center 表示目标点到任一障碍中心的最低安全距离，target 必须满足这个距离。"
            "当用户说“障碍1和障碍3中间”，target 应取两个障碍物中心坐标的中点。"
            "如果两个障碍物中点不满足 minimum_safe_distance_to_obstacle_center，你需要沿远离最近障碍的方向微调。"
            "当用户说“障碍3下方/上方”，下方和上方指 Z 高度方向，X/Y 通常接近该障碍中心。"
            "当用户说“障碍左/右/前/后”，左/右对应 X 变小/变大，后/前对应 Y 变小/变大。"
            "当用户说“绕着障碍N飞一圈”，请基于 obstacle_N 的中心生成 6 到 8 个安全航点，航点在该障碍物周围形成闭合环绕。"
            "环绕航点距离该障碍中心至少 recommended_orbit_radius_to_obstacle_center，不要把障碍中心作为 target 或最后航点。"
            "环绕任务的最后一个航点必须回到第一个安全航点，target 必须等于这个最后航点；绝对不要把 obstacle_N.center 当成环绕任务 target。"
            "如果目标落在障碍球体内部，可沿用户指定方向留出一点安全距离。"
            "如果用户说右上角、高处、低处、中心等语义位置，你必须推断一个合理坐标。"
            "constraints 是对象，可包含 avoid_obstacles、smooth_path、safety_margin、prefer_altitude、prefer_short_path、mission_type。"
            "可额外包含 reason 字段简短说明依据，但不要输出 json 以外的内容。"
            "示例 json：{\"intent\":\"navigate\",\"target\":[12,8,6],\"waypoints\":[],\"constraints\":{\"avoid_obstacles\":true,\"smooth_path\":true},\"reason\":\"根据地图坐标推理\"}"
        )
        user_content = text
        if scene_context is not None:
            user_content = (
                "当前地图坐标如下，请基于这些坐标推理目标点：\n"
                f"{json.dumps(scene_context, ensure_ascii=False)}\n"
                f"用户指令：{text}"
            )
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "temperature": 0.1,
            "max_tokens": 800,
            "stream": False,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(request_payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
        content = response_payload["choices"][0]["message"]["content"]
        return json.loads(content)

    def _payload_to_command(self, payload: dict[str, Any], raw_text: str) -> ParsedCommand:
        intent = str(payload.get("intent", "navigate"))
        raw_target = payload.get("target")
        target = None
        if raw_target is not None:
            target = np.asarray(raw_target, dtype=np.float32)
            if target.shape != (3,):
                raise ValueError("DeepSeek 返回的 target 不是三维坐标")
            target[0] = float(np.clip(target[0], 0.5, 19.5))
            target[1] = float(np.clip(target[1], 0.5, 19.5))
            target[2] = float(np.clip(target[2], 0.5, 12.0))

        constraints = payload.get("constraints") or {}
        if not isinstance(constraints, dict):
            constraints = {}
        raw_waypoints = payload.get("waypoints") or []
        waypoints: list[list[float]] = []
        if isinstance(raw_waypoints, list):
            for item in raw_waypoints:
                try:
                    waypoint = np.asarray(item, dtype=np.float32)
                except (TypeError, ValueError):
                    continue
                if waypoint.shape != (3,):
                    continue
                waypoint[0] = float(np.clip(waypoint[0], 0.5, 19.5))
                waypoint[1] = float(np.clip(waypoint[1], 0.5, 19.5))
                waypoint[2] = float(np.clip(waypoint[2], 0.5, 12.0))
                waypoints.append(waypoint.astype(float).tolist())
        if waypoints:
            constraints["waypoints"] = waypoints
        constraints.setdefault("avoid_obstacles", True)
        constraints.setdefault("smooth_path", True)
        if intent == "noop" and raw_text.strip():
            intent = "navigate"
        return ParsedCommand(intent=intent, target=target, constraints=constraints, raw_text=raw_text)

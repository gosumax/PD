"""Runtime settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal


VisionMode = Literal[
    "classic_only",
    "vision_only",
    "vision_first_then_classic",
    "classic_first_then_vision",
]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class VisionSettings:
    openai_api_key: str = ""
    gemini_api_key: str = ""
    model: str = "gpt-4.1-mini"
    mode: VisionMode = "classic_only"
    enabled_nicks: bool = False
    enabled_stacks: bool = False
    enabled_players_left: bool = False
    enabled_pot: bool = False
    enabled_chat: bool = False
    cache_enabled: bool = True
    debug_vision_artifacts: bool = False
    vision_timeout_sec: float = 20.0
    vision_max_retries: int = 2
    vision_retry_backoff_sec: float = 1.0
    chat_diff_threshold: float = 0.02
    stack_diff_threshold: float = 0.03
    nick_diff_threshold: float = 0.03
    players_left_diff_threshold: float = 0.02
    pot_diff_threshold: float = 0.02
    stack_resync_interval: int = 25
    pot_min_interval: int = 3
    players_left_min_interval: int = 15
    chat_min_interval: int = 2
    nick_min_interval: int = 20
    cost_input_per_1m: float = 0.8
    cost_output_per_1m: float = 3.2

    @property
    def vision_enabled(self) -> bool:
        return self.mode != "classic_only"


def load_vision_settings() -> VisionSettings:
    mode_raw = os.getenv("VISION_MODE", "classic_only").strip().lower()
    allowed_modes = {
        "classic_only",
        "vision_only",
        "vision_first_then_classic",
        "classic_first_then_vision",
        "hybrid",
    }
    if mode_raw not in allowed_modes:
        mode_raw = "classic_only"
    if mode_raw == "hybrid":
        mode_raw = "vision_first_then_classic"

    return VisionSettings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=os.getenv("VISION_MODEL", "gpt-4.1-mini").strip(),
        mode=mode_raw,  # type: ignore[arg-type]
        enabled_nicks=_env_bool("ENABLE_VISION_FOR_NICKS", False),
        enabled_stacks=_env_bool("ENABLE_VISION_FOR_STACKS", False),
        enabled_players_left=_env_bool("ENABLE_VISION_FOR_PLAYERS_LEFT", False),
        enabled_pot=_env_bool("ENABLE_VISION_FOR_POT", False),
        enabled_chat=_env_bool("ENABLE_VISION_FOR_CHAT", False),
        cache_enabled=_env_bool("CACHE_ENABLED", True),
        debug_vision_artifacts=_env_bool("DEBUG_VISION_ARTIFACTS", False),
        vision_timeout_sec=_env_float("VISION_TIMEOUT_SEC", 20.0),
        vision_max_retries=_env_int("VISION_MAX_RETRIES", 2),
        vision_retry_backoff_sec=_env_float("VISION_RETRY_BACKOFF_SEC", 1.0),
        chat_diff_threshold=_env_float("CHAT_DIFF_THRESHOLD", 0.02),
        stack_diff_threshold=_env_float("STACK_DIFF_THRESHOLD", 0.03),
        nick_diff_threshold=_env_float("NICK_DIFF_THRESHOLD", 0.03),
        players_left_diff_threshold=_env_float("PLAYERS_LEFT_DIFF_THRESHOLD", 0.02),
        pot_diff_threshold=_env_float("POT_DIFF_THRESHOLD", 0.02),
        stack_resync_interval=_env_int("STACK_RESYNC_INTERVAL", 25),
        pot_min_interval=_env_int("POT_MIN_INTERVAL", 3),
        players_left_min_interval=_env_int("PLAYERS_LEFT_MIN_INTERVAL", 15),
        chat_min_interval=_env_int("CHAT_MIN_INTERVAL", 2),
        nick_min_interval=_env_int("NICK_MIN_INTERVAL", 20),
        cost_input_per_1m=_env_float("VISION_COST_INPUT_PER_1M", 0.8),
        cost_output_per_1m=_env_float("VISION_COST_OUTPUT_PER_1M", 3.2),
    )

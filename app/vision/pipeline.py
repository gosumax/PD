"""Cost-aware Vision pipeline with cache, diff-detection, throttling and debug artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from app.config.settings import VisionSettings
from app.vision.client import OpenAIVisionClient, VisionApiResult
from app.vision.extractors import VisionExtractors, VisionFieldResult


@dataclass
class VisionZoneRuntime:
    last_hash: Optional[str] = None
    last_call_frame: Optional[int] = None
    last_img_small: Optional[np.ndarray] = None
    last_value: Any = None
    last_status: str = "empty"


@dataclass
class VisionCostStats:
    total_calls: int = 0
    cache_hits: int = 0
    skipped_by_diff: int = 0
    skipped_by_interval: int = 0
    skipped_by_mode: int = 0
    skipped_by_disabled_zone: int = 0
    failed_calls: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    calls_by_zone: Dict[str, int] = field(default_factory=dict)
    cache_hits_by_zone: Dict[str, int] = field(default_factory=dict)
    skipped_by_zone: Dict[str, int] = field(default_factory=dict)
    estimated_cost_total: float = 0.0
    estimated_cost_by_zone: Dict[str, float] = field(default_factory=dict)


class VisionPipeline:
    """Stateful, zone-aware vision reader for offline frame parsing."""

    def __init__(self, settings: VisionSettings, debug_output_dir: str = "debug") -> None:
        self.settings = settings
        provider = "gemini" if settings.model.strip().lower().startswith("gemini") else "openai"
        api_key = settings.gemini_api_key if provider == "gemini" else settings.openai_api_key
        self.client = OpenAIVisionClient(
            api_key=api_key,
            model=settings.model,
            provider=provider,
            timeout_sec=settings.vision_timeout_sec,
            max_retries=settings.vision_max_retries,
            retry_backoff_sec=settings.vision_retry_backoff_sec,
        )
        self.extractors = VisionExtractors(self.client)
        self.zone_state: Dict[str, VisionZoneRuntime] = {}
        self.zone_cache: Dict[str, VisionFieldResult] = {}
        self.stats = VisionCostStats()
        self.debug_dir = Path(debug_output_dir) / "vision_artifacts"
        if self.settings.debug_vision_artifacts:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

    @property
    def available(self) -> bool:
        return self.client.is_available

    def get_stats(self) -> Dict[str, Any]:
        in_cost = (self.stats.estimated_input_tokens / 1_000_000.0) * self.settings.cost_input_per_1m
        out_cost = (self.stats.estimated_output_tokens / 1_000_000.0) * self.settings.cost_output_per_1m
        self.stats.estimated_cost_total = round(in_cost + out_cost, 6)
        return {
            "enabled": self.settings.vision_enabled,
            "available": self.available,
            "mode": self.settings.mode,
            "model": self.settings.model,
            "total_calls": self.stats.total_calls,
            "calls_by_zone": self.stats.calls_by_zone,
            "failed_calls": self.stats.failed_calls,
            "cache_hits": self.stats.cache_hits,
            "cache_hits_by_zone": self.stats.cache_hits_by_zone,
            "skipped_by_diff": self.stats.skipped_by_diff,
            "skipped_by_interval": self.stats.skipped_by_interval,
            "skipped_by_mode": self.stats.skipped_by_mode,
            "skipped_by_disabled_zone": self.stats.skipped_by_disabled_zone,
            "skipped_by_zone": self.stats.skipped_by_zone,
            "estimated_input_tokens": self.stats.estimated_input_tokens,
            "estimated_output_tokens": self.stats.estimated_output_tokens,
            "estimated_cost_total": self.stats.estimated_cost_total,
            "estimated_cost_by_zone": self.stats.estimated_cost_by_zone,
        }

    def can_attempt(self, zone_type: str) -> bool:
        if not self.settings.vision_enabled:
            return False
        if self.settings.mode == "classic_only":
            return False
        if zone_type == "nick":
            return self.settings.enabled_nicks
        if zone_type == "stack":
            return self.settings.enabled_stacks
        if zone_type == "players_left":
            return self.settings.enabled_players_left
        if zone_type == "pot":
            return self.settings.enabled_pot
        if zone_type == "chat":
            return self.settings.enabled_chat
        return False

    def read_zone(
        self,
        zone_type: str,
        zone_id: str,
        crop: np.ndarray,
        frame_index: int,
        frame_hash: str,
    ) -> Optional[VisionFieldResult]:
        if crop is None or crop.size == 0:
            return None
        if not self.can_attempt(zone_type):
            self.stats.skipped_by_disabled_zone += 1
            self._inc(self.stats.skipped_by_zone, zone_type)
            return None
        if not self.available:
            return None

        crop_hash = self._hash_crop(crop)
        state = self.zone_state.setdefault(zone_id, VisionZoneRuntime())
        if self.settings.cache_enabled:
            cache_key = f"{zone_id}:{crop_hash}"
            cached = self.zone_cache.get(cache_key)
            if cached is not None:
                self.stats.cache_hits += 1
                self._inc(self.stats.cache_hits_by_zone, zone_type)
                state.last_hash = crop_hash
                state.last_value = cached.value
                state.last_status = cached.status
                state.last_call_frame = frame_index
                state.last_img_small = self._to_small_gray(crop)
                return cached

        should_call, skip_reason = self._should_call(zone_type, state, crop, crop_hash, frame_index)
        if not should_call:
            if skip_reason == "diff":
                self.stats.skipped_by_diff += 1
            elif skip_reason == "interval":
                self.stats.skipped_by_interval += 1
            self._inc(self.stats.skipped_by_zone, zone_type)
            if state.last_value is not None:
                return VisionFieldResult(
                    status=state.last_status,
                    raw_text=str(state.last_value),
                    value=state.last_value,
                    ok=True,
                )
            return None

        vision_result = self._invoke_extractor(zone_type, crop)
        self.stats.total_calls += 1
        self._inc(self.stats.calls_by_zone, zone_type)
        if vision_result.api_result:
            self.stats.estimated_input_tokens += vision_result.api_result.estimated_input_tokens
            self.stats.estimated_output_tokens += vision_result.api_result.estimated_output_tokens
            self._accumulate_zone_cost(zone_type, vision_result.api_result)
        if not vision_result.ok:
            self.stats.failed_calls += 1

        state.last_hash = crop_hash
        state.last_call_frame = frame_index
        state.last_img_small = self._to_small_gray(crop)
        if vision_result.value is not None:
            state.last_value = vision_result.value
            state.last_status = vision_result.status

        if self.settings.cache_enabled:
            self.zone_cache[f"{zone_id}:{crop_hash}"] = vision_result

        self._save_debug_artifacts(
            zone_type=zone_type,
            zone_id=zone_id,
            frame_hash=frame_hash,
            frame_index=frame_index,
            crop=crop,
            result=vision_result,
        )
        return vision_result

    def _invoke_extractor(self, zone_type: str, crop: np.ndarray) -> VisionFieldResult:
        if zone_type == "nick":
            return self.extractors.extract_nick(crop)
        if zone_type == "stack":
            return self.extractors.extract_stack_chips(crop)
        if zone_type == "players_left":
            return self.extractors.extract_players_left(crop)
        if zone_type == "pot":
            return self.extractors.extract_pot_chips(crop)
        if zone_type == "chat":
            return self.extractors.extract_chat_text(crop)
        return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error="unknown_zone_type")

    def _should_call(
        self,
        zone_type: str,
        state: VisionZoneRuntime,
        crop: np.ndarray,
        crop_hash: str,
        frame_index: int,
    ) -> Tuple[bool, Optional[str]]:
        if state.last_hash is None or state.last_call_frame is None:
            return True, None
        if crop_hash == state.last_hash:
            return False, "diff"

        diff = self._image_diff_ratio(state.last_img_small, crop)
        min_interval = self._min_interval(zone_type)
        max_interval = self._resync_interval(zone_type)
        frames_since = frame_index - state.last_call_frame

        if zone_type == "nick":
            if diff >= self.settings.nick_diff_threshold:
                return True, None
            if frames_since >= max_interval:
                return True, None
            return False, "diff"

        if zone_type == "stack":
            if diff >= self.settings.stack_diff_threshold and frames_since >= min_interval:
                return True, None
            if frames_since >= max_interval:
                return True, None
            if frames_since < min_interval:
                return False, "interval"
            return False, "diff"

        if zone_type == "players_left":
            if frames_since < min_interval:
                return False, "interval"
            if diff >= self.settings.players_left_diff_threshold:
                return True, None
            if frames_since >= max_interval:
                return True, None
            return False, "diff"

        if zone_type == "pot":
            if frames_since < min_interval:
                return False, "interval"
            if diff >= self.settings.pot_diff_threshold:
                return True, None
            if frames_since >= max_interval:
                return True, None
            return False, "diff"

        if zone_type == "chat":
            if frames_since < min_interval:
                return False, "interval"
            if diff >= self.settings.chat_diff_threshold:
                return True, None
            if frames_since >= max_interval:
                return True, None
            return False, "diff"

        return True, None

    def _min_interval(self, zone_type: str) -> int:
        if zone_type == "pot":
            return max(1, self.settings.pot_min_interval)
        if zone_type == "players_left":
            return max(1, self.settings.players_left_min_interval)
        if zone_type == "chat":
            return max(1, self.settings.chat_min_interval)
        if zone_type == "nick":
            return max(1, self.settings.nick_min_interval)
        return 1

    def _resync_interval(self, zone_type: str) -> int:
        if zone_type == "stack":
            return max(1, self.settings.stack_resync_interval)
        if zone_type == "nick":
            return max(1, self.settings.stack_resync_interval)
        if zone_type == "pot":
            return max(1, self.settings.pot_min_interval * 3)
        if zone_type == "players_left":
            return max(1, self.settings.players_left_min_interval * 3)
        if zone_type == "chat":
            return max(1, self.settings.chat_min_interval * 3)
        return 10

    def _to_small_gray(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        return cv2.resize(gray, (64, 24), interpolation=cv2.INTER_AREA)

    def _image_diff_ratio(self, prev_small: Optional[np.ndarray], current_crop: np.ndarray) -> float:
        if prev_small is None:
            return 1.0
        cur_small = self._to_small_gray(current_crop)
        diff = cv2.absdiff(prev_small, cur_small)
        return float(np.mean(diff) / 255.0)

    def _hash_crop(self, crop: np.ndarray) -> str:
        ok, enc = cv2.imencode(".png", crop)
        if not ok:
            return ""
        return hashlib.md5(enc.tobytes()).hexdigest()

    def _inc(self, target: Dict[str, int], key: str) -> None:
        target[key] = target.get(key, 0) + 1

    def _accumulate_zone_cost(self, zone_type: str, api_result: VisionApiResult) -> None:
        in_cost = (api_result.estimated_input_tokens / 1_000_000.0) * self.settings.cost_input_per_1m
        out_cost = (api_result.estimated_output_tokens / 1_000_000.0) * self.settings.cost_output_per_1m
        zone_cost = in_cost + out_cost
        self.stats.estimated_cost_by_zone[zone_type] = round(
            self.stats.estimated_cost_by_zone.get(zone_type, 0.0) + zone_cost,
            6,
        )

    def _save_debug_artifacts(
        self,
        zone_type: str,
        zone_id: str,
        frame_hash: str,
        frame_index: int,
        crop: np.ndarray,
        result: VisionFieldResult,
    ) -> None:
        if not self.settings.debug_vision_artifacts:
            return
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        name = f"{ts}_{frame_hash}_f{frame_index}_{zone_id.replace(':', '_')}"
        out_dir = self.debug_dir / zone_type
        out_dir.mkdir(parents=True, exist_ok=True)
        crop_path = out_dir / f"{name}_crop.png"
        cv2.imwrite(str(crop_path), crop)

        payload = {
            "zone_type": zone_type,
            "zone_id": zone_id,
            "frame_hash": frame_hash,
            "frame_index": frame_index,
            "status": result.status,
            "ok": result.ok,
            "value": result.value,
            "raw_text": result.raw_text,
            "error": result.error,
            "api_raw_text": result.api_result.raw_text if result.api_result else None,
            "api_error": result.api_result.error if result.api_result else None,
            "api_status_code": result.api_result.status_code if result.api_result else None,
            "api_response_json": result.api_result.response_json if result.api_result else None,
            "estimated_input_tokens": result.api_result.estimated_input_tokens if result.api_result else 0,
            "estimated_output_tokens": result.api_result.estimated_output_tokens if result.api_result else 0,
        }
        with open(out_dir / f"{name}_result.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

"""Exactly-once, hand-scoped roster/stack snapshots.

This module is deliberately downstream of HandEpoch creation and upstream of
hand aggregation.  It does not detect hands or replace frame-local OCR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import base64
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Protocol, Sequence
from urllib.parse import urlsplit

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.models.frame_record import FrameResult, SeatInfo
from app.roi.manual_table_roi import load_manual_table_roi


HAND_START_SNAPSHOT_SCHEMA_VERSION = "hand-start-snapshot.v2"
HAND_START_VISION_SCHEMA_VERSION = "hand-start-vision.v2"
HAND_START_VISUAL_EVIDENCE_VERSION = "hand-start-evidence.v2"


def load_local_env(path: Path = Path(".env.local")) -> None:
    """Load a simple local env file without overriding the process environment."""

    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (FileNotFoundError, OSError):
        return
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        name = name.strip()
        if not name or any(char.isspace() for char in name):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(name, value)


def normalized_endpoint_identity(base_url: str | None) -> str:
    """Return a credential-free stable endpoint identity for remote-result caches."""

    value = (base_url or "https://api.openai.com/v1").strip().rstrip("/")
    parsed = urlsplit(value)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.hostname.lower() if parsed.hostname else ''}{f':{parsed.port}' if parsed.port else ''}{parsed.path.rstrip('/')}"
    return value


class SnapshotMode(str, Enum):
    OFF = "off"
    SHADOW = "shadow"
    PREFER_API = "prefer_api"
    CONDITIONAL_API = "conditional_api"


class FieldConfidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SeatSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seat_id: int = Field(ge=1, le=8)
    occupied: bool | None
    nickname: str | None
    nickname_confidence: FieldConfidence
    nickname_uncertain_chars: str | None = None
    stack_text: str | None
    stack_value: int | None = Field(default=None, ge=0)
    stack_confidence: FieldConfidence
    nickname_visible: bool
    stack_visible: bool
    seat_state: str = "ACTIVE"
    stack_reason: str | None = None


class HandStartVisionResponse(BaseModel):
    """Provider-independent strict remote transcription schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["hand-start-vision.v2"] = HAND_START_VISION_SCHEMA_VERSION
    seats: tuple[SeatSnapshot, ...]

    @model_validator(mode="after")
    def _one_row_per_seat(self) -> "HandStartVisionResponse":
        ids = [row.seat_id for row in self.seats]
        if sorted(ids) != list(range(1, 9)):
            raise ValueError("response must contain exactly one row for seats 1..8")
        return self


class BoundaryVerdict(str, Enum):
    NEW_HAND = "new_hand"
    CONTINUATION_OR_REPLAY = "continuation_or_replay"
    UNCERTAIN = "uncertain"


class HandBoundaryVisionResponse(BaseModel):
    """Narrow arbitration result for one disputed local hand boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    verdict: BoundaryVerdict
    confidence: FieldConfidence
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class HandBoundaryRequest:
    boundary_key: str
    mosaic_bgr: np.ndarray
    evidence_frame_indices: tuple[int, ...]
    local_context: Mapping[str, Any]


@dataclass(frozen=True)
class BoundaryProviderResult:
    response: HandBoundaryVisionResponse
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    raw_usage: Mapping[str, Any] = field(default_factory=dict)


class HandStartSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["hand-start-snapshot.v2"] = HAND_START_SNAPSHOT_SCHEMA_VERSION
    epoch_id: str
    source_frame_index: int = Field(ge=0)
    source_timestamp: float | None = Field(default=None, ge=0.0)
    evidence_frames: tuple[int, ...]
    provider: str
    model: str
    seats: tuple[SeatSnapshot, ...]

    @model_validator(mode="after")
    def _one_row_per_seat(self) -> "HandStartSnapshot":
        ids = [row.seat_id for row in self.seats]
        if sorted(ids) != list(range(1, 9)):
            raise ValueError("snapshot must contain exactly one row for seats 1..8")
        return self


@dataclass(frozen=True)
class ProviderResult:
    response: HandStartVisionResponse
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_sec: float = 0.0
    raw_usage: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HandStartSnapshotRequest:
    epoch_id: str
    mosaic_bgr: np.ndarray
    evidence_frame_indices: tuple[int, ...]


class HandStartSnapshotProvider(Protocol):
    provider_name: str
    model: str

    def available(self) -> tuple[bool, str | None]: ...

    def acquire(self, request: HandStartSnapshotRequest) -> ProviderResult: ...


@dataclass
class HandStartSnapshotSettings:
    mode: SnapshotMode = SnapshotMode.OFF
    provider: str = "openai"
    model: str = "gpt-5.6-luna"
    cache_dir: Path = Path("data/hand_start_snapshots")
    debug_dir: Path = Path("debug/hand_start_snapshots")
    debug_artifacts: bool = False
    max_budget_usd: float = 0.0
    request_reserve_usd: float = 0.001
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    candidate_window_sec: float = 8.0
    timeout_sec: float = 30.0
    max_evidence_frames: int = 3
    conditional_min_local_confidence: float = 0.8

    @classmethod
    def from_env(cls) -> "HandStartSnapshotSettings":
        load_local_env()
        raw_mode = os.getenv("HAND_START_SNAPSHOT_MODE", "off").strip().lower()
        try:
            mode = SnapshotMode(raw_mode)
        except ValueError:
            mode = SnapshotMode.OFF
        provider = os.getenv("HAND_START_SNAPSHOT_PROVIDER", "openai").strip().lower()
        if provider not in {"openai", "gemini"}:
            provider = "openai"

        def number(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, str(default)))
            except ValueError:
                return default

        model = (
            os.getenv("OPENAI_MODEL", "gpt-5.6-luna")
            if provider == "openai"
            else os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        ).strip()
        price_prefix = "OPENAI" if provider == "openai" else "GEMINI"
        return cls(
            mode=mode,
            provider=provider,
            model=model or ("gpt-5.6-luna" if provider == "openai" else "gemini-3.5-flash-lite"),
            cache_dir=Path(os.getenv("HAND_START_SNAPSHOT_CACHE_DIR", "data/hand_start_snapshots")),
            debug_dir=Path(os.getenv("HAND_START_SNAPSHOT_DEBUG_DIR", "debug/hand_start_snapshots")),
            debug_artifacts=os.getenv("HAND_START_SNAPSHOT_DEBUG", "0").strip().lower()
            in {"1", "true", "yes", "on"},
            max_budget_usd=max(0.0, number("HAND_START_SNAPSHOT_MAX_BUDGET_USD", 0.0)),
            request_reserve_usd=max(0.0, number("HAND_START_SNAPSHOT_REQUEST_RESERVE_USD", 0.001)),
            input_cost_per_1m=max(0.0, number(f"{price_prefix}_INPUT_COST_PER_1M", 0.0)),
            output_cost_per_1m=max(0.0, number(f"{price_prefix}_OUTPUT_COST_PER_1M", 0.0)),
            candidate_window_sec=max(0.1, number("HAND_START_SNAPSHOT_WINDOW_SEC", 8.0)),
            timeout_sec=max(1.0, number("HAND_START_SNAPSHOT_TIMEOUT_SEC", 30.0)),
            max_evidence_frames=max(1, min(3, int(number("HAND_START_SNAPSHOT_MAX_EVIDENCE_FRAMES", 3)))),
            conditional_min_local_confidence=max(
                0.0,
                min(1.0, number("HAND_START_SNAPSHOT_MIN_LOCAL_CONFIDENCE", 0.8)),
            ),
        )


EXTRACTION_PROMPT = (
    "You are transcribing PokerDom player identity data from labelled image crops. "
    "The SEAT 1 through SEAT 8 labels are authoritative; return exactly all eight seats. "
    "For each seat determine occupied, then copy the nickname EXACTLY as visually displayed. "
    "Preserve case, digits, underscores, and punctuation. Never correct spelling or normalize "
    "a strange nickname. O/0, I/l/1, S/5, and B/8 are distinct. Compare every labelled "
    "evidence frame for the same seat and use the clearest visual evidence. If a character is "
    "genuinely uncertain, use low confidence and briefly identify it in nickname_uncertain_chars; "
    "never invent hidden characters. Read only the displayed stack text and integer chip value "
    "when visually supported. Do not calculate BB, infer poker actions, or use poker logic to "
    "invent visual text. This is visual transcription only."
)

BOUNDARY_PROMPT = (
    "You are arbitrating one disputed PokerDom hand boundary from three chronological "
    "screenshots labelled BEFORE, CANDIDATE, and AFTER. Decide only whether the candidate "
    "shows a genuinely new poker hand or delayed/replayed chat evidence from the current "
    "hand. Use visible table state, board, pot, stacks, dealer/blinds, and chat chronology. "
    "A repeated ante/blind line in a scrolling chat is not by itself a new hand. Return "
    "UNCERTAIN unless the visual evidence is strong. Do not reconstruct actions or invent text."
)


class OpenAIHandStartSnapshotProvider:
    """Official OpenAI Responses API with strict Pydantic Structured Outputs."""

    provider_name = "openai"

    def __init__(
        self, *, model: str, api_key: str | None = None,
        base_url: str | None = None, timeout_sec: float = 30.0
    ) -> None:
        self.model = model
        self._api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        configured_base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self._base_url = configured_base_url.strip().rstrip("/") or None
        self.endpoint_identity = normalized_endpoint_identity(self._base_url)
        self._timeout_sec = max(1.0, float(timeout_sec))

    def available(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "OPENAI_API_KEY_MISSING"
        try:
            import openai  # noqa: F401
        except ImportError:
            return False, "OPENAI_SDK_NOT_INSTALLED"
        return True, None

    def acquire(self, request: HandStartSnapshotRequest) -> ProviderResult:
        from openai import OpenAI

        ok, encoded = cv2.imencode(".png", request.mosaic_bgr)
        if not ok:
            raise ValueError("MOSAIC_PNG_ENCODING_FAILED")
        image_url = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        client_kwargs: dict[str, Any] = dict(
            api_key=self._api_key,
            timeout=self._timeout_sec,
            max_retries=0,
        )
        if self._base_url is not None:
            client_kwargs["base_url"] = self._base_url
        client = OpenAI(**client_kwargs)
        started = time.perf_counter()
        response = client.responses.parse(
            model=self.model,
            reasoning={"effort": "minimal"},
            input=[
                {"role": "developer", "content": EXTRACTION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Transcribe hand epoch {request.epoch_id}. The mosaic contains "
                                f"{len(request.evidence_frame_indices)} locally selected evidence frame(s)."
                            ),
                        },
                        {"type": "input_image", "image_url": image_url, "detail": "original"},
                    ],
                },
            ],
            text_format=HandStartVisionResponse,
        )
        latency = time.perf_counter() - started
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise ValueError("OPENAI_EMPTY_OR_REFUSED_RESPONSE")
        validated = (
            parsed
            if isinstance(parsed, HandStartVisionResponse)
            else HandStartVisionResponse.model_validate(parsed)
        )
        usage = getattr(response, "usage", None)
        dump = getattr(usage, "model_dump", None)
        usage_payload = dict(dump(mode="json") if callable(dump) else {})
        input_tokens = int(usage_payload.get("input_tokens") or 0)
        details = usage_payload.get("input_tokens_details") or {}
        cached_input_tokens = int(details.get("cached_tokens") or 0) if isinstance(details, Mapping) else 0
        output_tokens = int(usage_payload.get("output_tokens") or 0)
        total_tokens = int(usage_payload.get("total_tokens") or input_tokens + output_tokens)
        return ProviderResult(
            response=validated,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_sec=latency,
            raw_usage=usage_payload,
        )

    def acquire_boundary(self, request: HandBoundaryRequest) -> BoundaryProviderResult:
        from openai import OpenAI

        ok, encoded = cv2.imencode(".png", request.mosaic_bgr)
        if not ok:
            raise ValueError("BOUNDARY_MOSAIC_PNG_ENCODING_FAILED")
        image_url = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        client_kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": self._timeout_sec,
            "max_retries": 0,
        }
        if self._base_url is not None:
            client_kwargs["base_url"] = self._base_url
        started = time.perf_counter()
        response = OpenAI(**client_kwargs).responses.parse(
            model=self.model,
            reasoning={"effort": "minimal"},
            input=[
                {"role": "developer", "content": BOUNDARY_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                f"Boundary {request.boundary_key}; local trigger context: "
                                f"{json.dumps(dict(request.local_context), ensure_ascii=False)}"
                            ),
                        },
                        {"type": "input_image", "image_url": image_url, "detail": "original"},
                    ],
                },
            ],
            text_format=HandBoundaryVisionResponse,
        )
        latency = time.perf_counter() - started
        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise ValueError("OPENAI_EMPTY_OR_REFUSED_BOUNDARY_RESPONSE")
        validated = (
            parsed
            if isinstance(parsed, HandBoundaryVisionResponse)
            else HandBoundaryVisionResponse.model_validate(parsed)
        )
        usage = getattr(response, "usage", None)
        dump = getattr(usage, "model_dump", None)
        usage_payload = dict(dump(mode="json") if callable(dump) else {})
        input_tokens = int(usage_payload.get("input_tokens") or 0)
        details = usage_payload.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, Mapping) else 0
        output_tokens = int(usage_payload.get("output_tokens") or 0)
        total_tokens = int(usage_payload.get("total_tokens") or input_tokens + output_tokens)
        return BoundaryProviderResult(
            response=validated,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_sec=latency,
            raw_usage=usage_payload,
        )


class GeminiHandStartSnapshotProvider:
    """Official google-genai implementation with one SDK call and no retries."""

    provider_name = "gemini"

    def __init__(
        self, *, model: str, api_key: str | None = None, timeout_sec: float = 30.0
    ) -> None:
        self.model = model
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self._timeout_sec = max(1.0, float(timeout_sec))

    def available(self) -> tuple[bool, str | None]:
        if not self._api_key:
            return False, "GEMINI_API_KEY_MISSING"
        try:
            from google import genai  # noqa: F401
        except ImportError:
            return False, "GOOGLE_GENAI_NOT_INSTALLED"
        return True, None

    def acquire(self, request: HandStartSnapshotRequest) -> ProviderResult:
        from google import genai
        from google.genai import types

        ok, encoded = cv2.imencode(".png", request.mosaic_bgr)
        if not ok:
            raise ValueError("MOSAIC_PNG_ENCODING_FAILED")
        prompt = f"Hand epoch: {request.epoch_id}. {EXTRACTION_PROMPT}"
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=int(round(self._timeout_sec * 1000.0)),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        started = time.perf_counter()
        response = client.models.generate_content(
            model=self.model,
            contents=[
                prompt,
                types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=HandStartVisionResponse,
                temperature=0,
            ),
        )
        latency = time.perf_counter() - started
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, HandStartVisionResponse):
            validated = parsed
        elif parsed is not None:
            validated = HandStartVisionResponse.model_validate(parsed)
        else:
            text = str(getattr(response, "text", "") or "").strip()
            if not text:
                raise ValueError("GEMINI_EMPTY_RESPONSE")
            validated = HandStartVisionResponse.model_validate_json(text)
        usage = getattr(response, "usage_metadata", None)
        usage_payload: dict[str, Any] = {}
        if usage is not None:
            dump = getattr(usage, "model_dump", None)
            usage_payload = dict(dump(mode="json") if callable(dump) else {})
        input_tokens = int(
            usage_payload.get("prompt_token_count")
            or usage_payload.get("input_tokens")
            or 0
        )
        output_tokens = int(
            usage_payload.get("candidates_token_count")
            or usage_payload.get("output_tokens")
            or 0
        )
        return ProviderResult(
            response=validated,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_sec=latency,
            raw_usage=usage_payload,
        )

    def acquire_boundary(self, request: HandBoundaryRequest) -> BoundaryProviderResult:
        from google import genai
        from google.genai import types

        ok, encoded = cv2.imencode(".png", request.mosaic_bgr)
        if not ok:
            raise ValueError("BOUNDARY_MOSAIC_PNG_ENCODING_FAILED")
        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                timeout=int(round(self._timeout_sec * 1000.0)),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        started = time.perf_counter()
        response = client.models.generate_content(
            model=self.model,
            contents=[
                BOUNDARY_PROMPT,
                json.dumps(dict(request.local_context), ensure_ascii=False),
                types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=HandBoundaryVisionResponse,
                temperature=0,
            ),
        )
        latency = time.perf_counter() - started
        parsed = getattr(response, "parsed", None)
        validated = (
            parsed
            if isinstance(parsed, HandBoundaryVisionResponse)
            else HandBoundaryVisionResponse.model_validate(parsed)
            if parsed is not None
            else HandBoundaryVisionResponse.model_validate_json(str(getattr(response, "text", "")))
        )
        usage = getattr(response, "usage_metadata", None)
        dump = getattr(usage, "model_dump", None)
        usage_payload = dict(dump(mode="json") if callable(dump) else {}) if usage is not None else {}
        input_tokens = int(usage_payload.get("prompt_token_count") or usage_payload.get("input_tokens") or 0)
        output_tokens = int(usage_payload.get("candidates_token_count") or usage_payload.get("output_tokens") or 0)
        return BoundaryProviderResult(
            response=validated,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_sec=latency,
            raw_usage=usage_payload,
        )


class SnapshotCache:
    """Filesystem claim/cache. Creating the identity file is the request claim."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    @staticmethod
    def identity(
        *, source_id: str, table_id: str, epoch_id: str, provider: str, model: str,
        endpoint_identity: str = "",
        visual_evidence_version: str = HAND_START_VISUAL_EVIDENCE_VERSION,
    ) -> tuple[str, dict[str, str]]:
        payload = {
            "source_id": source_id,
            "table_id": table_id,
            "epoch_id": epoch_id,
            "provider": provider,
            "model": model,
            "endpoint_identity": endpoint_identity,
            "snapshot_schema_version": HAND_START_SNAPSHOT_SCHEMA_VERSION,
            "visual_evidence_version": visual_evidence_version,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest(), payload

    def path_for(self, identity_hash: str) -> Path:
        return self.directory / f"{identity_hash}.json"

    def read(self, identity_hash: str) -> dict[str, Any] | None:
        path = self.path_for(identity_hash)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def claim(self, identity_hash: str, payload: Mapping[str, Any]) -> bool:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path_for(identity_hash)
        try:
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(dict(payload), output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())
        return True

    def finish(self, identity_hash: str, payload: Mapping[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.path_for(identity_hash)
        temp = target.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
        temp.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, target)


def _safe_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _seat_map(frame: FrameResult) -> dict[int, SeatInfo]:
    return {int(row.seat_no): row for row in frame.seats}


def _frame_quality(frame: FrameResult) -> float:
    score = 0.0
    for seat in frame.seats:
        score += 2.0 if seat.nick else 0.0
        score += 2.0 if seat.stack_chips is not None or seat.stack_bb is not None else 0.0
        score += float(seat.confidence_score or 0.0)
        if seat.action_label_raw:
            score -= 0.75
    return score


def select_source_frames(
    epoch: Mapping[str, Any],
    frames: Sequence[FrameResult],
    *,
    fps: float,
    candidate_window_sec: float,
    first_voluntary_frame: int | None = None,
    max_frames: int = 3,
) -> tuple[FrameResult, ...]:
    start = _safe_int(dict(epoch.get("start_boundary") or {}).get("absolute_frame_index"))
    if start is None:
        return ()
    end = start + max(1, int(round(candidate_window_sec * max(fps, 1.0))))
    if first_voluntary_frame is not None and first_voluntary_frame > start:
        end = min(end, first_voluntary_frame - 1)
    candidates = [
        row
        for row in frames
        if start <= int(row.parser_meta.frame_index) <= end and row.parser_meta.image_path
    ]
    if not candidates:
        candidates = [
            row for row in frames if int(row.parser_meta.frame_index) >= start and row.parser_meta.image_path
        ][:1]
    ranked = sorted(
        candidates,
        key=lambda row: (-_frame_quality(row), int(row.parser_meta.frame_index)),
    )
    selected: list[FrameResult] = []
    minimum_gap = max(1, int(round(max(fps, 1.0) * 0.5)))
    for row in ranked:
        fi = int(row.parser_meta.frame_index)
        if not selected or all(abs(fi - int(other.parser_meta.frame_index)) >= minimum_gap for other in selected):
            selected.append(row)
        if len(selected) >= max(1, min(3, int(max_frames))):
            break
    if not selected and ranked:
        selected.append(ranked[0])
    return tuple(sorted(selected, key=lambda row: int(row.parser_meta.frame_index)))


def select_source_frame(
    epoch: Mapping[str, Any], frames: Sequence[FrameResult], *, fps: float,
    candidate_window_sec: float, first_voluntary_frame: int | None = None,
) -> FrameResult | None:
    """Backward-compatible best-frame helper."""
    rows = select_source_frames(
        epoch, frames, fps=fps, candidate_window_sec=candidate_window_sec,
        first_voluntary_frame=first_voluntary_frame, max_frames=1,
    )
    return rows[0] if rows else None


def build_seat_mosaic(
    frame_images_bgr: Sequence[np.ndarray] | np.ndarray,
    roi_template: Any,
    *,
    epoch_id: str,
    roi_reference: str | None = None,
) -> np.ndarray:
    """Build one deterministic labelled image from the parser's applied ROIs."""

    images = (
        [frame_images_bgr]
        if isinstance(frame_images_bgr, np.ndarray)
        else list(frame_images_bgr)
    )
    if not images:
        raise ValueError("at least one evidence image is required")
    panel_w, panel_h = 1120, 205
    canvas = np.full((55 + panel_h * 8, panel_w, 3), 245, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"HAND EPOCH: {epoch_id}",
        (16, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    manual_seats: Mapping[Any, Any] = {}
    if roi_reference:
        try:
            manual_seats = load_manual_table_roi(roi_reference).get("seats") or {}
        except (OSError, ValueError, json.JSONDecodeError):
            manual_seats = {}
    for seat_id in range(1, 9):
        top = 55 + (seat_id - 1) * panel_h
        cv2.rectangle(canvas, (0, top), (panel_w - 1, top + panel_h - 1), (90, 90, 90), 1)
        cv2.putText(canvas, f"SEAT {seat_id}", (12, top + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        zones = roi_template.get_all_seat_zones(seat_id)
        for label, zone_name, yoff in (("NICK", "name", 12), ("STACK", "stack_chips", 78)):
            manual = manual_seats.get(seat_id) or manual_seats.get(f"seat{seat_id}") or {}
            manual_rect = manual.get("nick" if zone_name == "name" else "stack") if isinstance(manual, Mapping) else None
            zone = zones.get(zone_name) or (zones.get("stack_bb") if zone_name == "stack_chips" else None)
            cv2.putText(canvas, label, (145, top + yoff + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
            for evidence_index, frame_bgr in enumerate(images[:3]):
                crop = None
                if isinstance(manual_rect, tuple) and len(manual_rect) == 4:
                    x1, y1, x2, y2 = (int(value) for value in manual_rect)
                    crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                elif zone is not None:
                    h, w = frame_bgr.shape[:2]
                    ref = getattr(roi_template, "resolution", {}) or {}
                    rw, rh = int(ref.get("width", w) or w), int(ref.get("height", h) or h)
                    x1 = max(0, min(w, int(round(zone.x * w / rw))))
                    y1 = max(0, min(h, int(round(zone.y * h / rh))))
                    x2 = max(x1, min(w, int(round((zone.x + zone.w) * w / rw))))
                    y2 = max(y1, min(h, int(round((zone.y + zone.h) * h / rh))))
                    crop = frame_bgr[y1:y2, x1:x2]
                if crop is not None and crop.size:
                    target_w, target_h = 270, 62
                    scale = min(target_w / crop.shape[1], target_h / crop.shape[0])
                    resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    yy, xx = top + yoff, 215 + evidence_index * 295
                    cv2.putText(canvas, chr(65 + evidence_index), (xx, yy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
                    canvas[yy : yy + resized.shape[0], xx + 18 : xx + 18 + resized.shape[1]] = resized
    return canvas


def build_boundary_mosaic(frames: Sequence[FrameResult]) -> np.ndarray:
    """Build a compact chronological visual for one disputed boundary."""

    panels: list[np.ndarray] = []
    labels = ("BEFORE", "CANDIDATE", "AFTER")
    for index, frame in enumerate(frames[:3]):
        image = cv2.imread(frame.parser_meta.image_path, cv2.IMREAD_COLOR)
        if image is None:
            continue
        resized = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, 0), (210, 38), (245, 245, 245), -1)
        cv2.putText(
            resized,
            f"{labels[min(index, 2)]} F{int(frame.parser_meta.frame_index)}",
            (8, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        panels.append(resized)
    if not panels:
        raise ValueError("NO_BOUNDARY_EVIDENCE_IMAGES")
    return np.vstack(panels)


class ConditionalBoundaryArbitrator:
    """One-call arbitration for internally contradictory HandEpoch starts."""

    def __init__(
        self,
        settings: HandStartSnapshotSettings,
        provider: HandStartSnapshotProvider,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.cache = SnapshotCache(settings.cache_dir)

    @staticmethod
    def _candidate_context(
        previous: Mapping[str, Any],
        current: Mapping[str, Any],
        blind_log: Sequence[Mapping[str, Any]],
        *,
        fps: float,
    ) -> dict[str, Any] | None:
        reasons = {
            str(row.get("reason") or "")
            for row in current.get("start_evidence") or []
            if isinstance(row, Mapping)
        }
        if "forced_bet_cycle" not in reasons:
            return None
        start = _safe_int(dict(current.get("start_boundary") or {}).get("absolute_frame_index"))
        if start is None:
            return None
        at_start = [row for row in blind_log if _safe_int(row.get("timestamp_frame")) == start]
        new_rows = [row for row in at_start if str(row.get("decision_class") or "") == "NEW"]
        if not new_rows:
            return None
        candidate = dict(new_rows[-1].get("candidate_signature") or {})
        window = max(1, int(round(max(fps, 1.0) * 6.0)))
        prior = []
        for row in blind_log:
            frame = _safe_int(row.get("timestamp_frame"))
            signature = dict(row.get("candidate_signature") or {})
            if frame is None or not (start - window <= frame < start):
                continue
            if (
                signature.get("sb_amount") == candidate.get("sb_amount")
                and signature.get("bb_amount") == candidate.get("bb_amount")
                and str(row.get("decision_class") or "") in {"HOLD_AMBIGUOUS", "REPLAY", "SAME"}
            ):
                prior.append(row)
        previous_partial = bool(dict(previous.get("start_boundary") or {}).get("partial"))
        if not prior and not previous_partial:
            return None
        return {
            "uncertainty_type": "suspected_new_hand_boundary",
            "trigger_reasons": [
                "delayed_complete_blind_signature_after_matching_prior_evidence"
                if prior else "forced_bet_boundary_after_partial_epoch"
            ],
            "candidate_frame": start,
            "candidate_signature": candidate,
            "prior_matching_frames": [int(row.get("timestamp_frame")) for row in prior],
            "previous_epoch_partial": previous_partial,
            "local_value_before_api": "new_hand",
        }

    @staticmethod
    def _select_frames(
        frames: Sequence[FrameResult], candidate_frame: int
    ) -> tuple[FrameResult, ...]:
        ordered = sorted(frames, key=lambda row: int(row.parser_meta.frame_index))
        before = [row for row in ordered if int(row.parser_meta.frame_index) < candidate_frame]
        after = [row for row in ordered if int(row.parser_meta.frame_index) > candidate_frame]
        exact = [row for row in ordered if int(row.parser_meta.frame_index) == candidate_frame]
        picked = ([before[-1]] if before else []) + (exact[:1] or []) + ([after[0]] if after else [])
        return tuple(picked)

    @staticmethod
    def _merge_continuation(previous: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(previous)
        merged["end_boundary"] = current.get("end_boundary")
        merged["status"] = current.get("status")
        merged["end_evidence"] = list(current.get("end_evidence") or [])
        merged["occurrence_refs"] = list(dict.fromkeys([
            *list(previous.get("occurrence_refs") or []),
            *list(current.get("occurrence_refs") or []),
        ]))
        merged["source_observation_refs"] = list(dict.fromkeys([
            *list(previous.get("source_observation_refs") or []),
            *list(current.get("source_observation_refs") or []),
        ]))
        merged["api_boundary_arbitration"] = {
            "suppressed_epoch_id": current.get("epoch_id"),
            "decision": "continuation_or_replay",
        }
        return merged

    def process(
        self,
        *,
        epochs: Sequence[Mapping[str, Any]],
        frames: Sequence[FrameResult],
        blind_log: Sequence[Mapping[str, Any]],
        source_id: str,
        table_id: str,
        fps: float,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        output = [dict(row) for row in epochs]
        audit: list[dict[str, Any]] = []
        if self.settings.mode is not SnapshotMode.CONDITIONAL_API:
            return output, {"calls": audit, "new_api_requests": 0}
        index = 1
        while index < len(output):
            previous, current = output[index - 1], output[index]
            context = self._candidate_context(previous, current, blind_log, fps=fps)
            if context is None:
                index += 1
                continue
            selected = self._select_frames(frames, int(context["candidate_frame"]))
            boundary_key = f"{previous.get('epoch_id')}->{current.get('epoch_id')}"
            identity_hash, identity = self.cache.identity(
                source_id=source_id,
                table_id=table_id,
                epoch_id=boundary_key,
                provider=str(getattr(self.provider, "provider_name", "unknown")),
                model=str(getattr(self.provider, "model", "unknown")),
                endpoint_identity=str(getattr(self.provider, "endpoint_identity", "")),
                visual_evidence_version="hand-boundary-evidence.v1",
            )
            cached = self.cache.read(identity_hash)
            cache_hit = cached is not None
            record: dict[str, Any]
            if cached is not None and cached.get("request_status") == "success":
                record = dict(cached)
            else:
                available, unavailable_reason = self.provider.available()
                if not available or not selected or not hasattr(self.provider, "acquire_boundary"):
                    audit.append({
                        **context,
                        "boundary_key": boundary_key,
                        "status": "unavailable",
                        "reason": unavailable_reason or "BOUNDARY_PROVIDER_UNAVAILABLE",
                        "cache_hit": False,
                        "api_changed_production": False,
                    })
                    index += 1
                    continue
                mosaic = build_boundary_mosaic(selected)
                claim = {
                    "identity": identity,
                    "boundary_key": boundary_key,
                    "request_status": "request_started",
                    "request_started_at_unix": time.time(),
                }
                if not self.cache.claim(identity_hash, claim):
                    record = self.cache.read(identity_hash) or claim
                    cache_hit = True
                else:
                    try:
                        result = self.provider.acquire_boundary(HandBoundaryRequest(
                            boundary_key=boundary_key,
                            mosaic_bgr=mosaic,
                            evidence_frame_indices=tuple(int(row.parser_meta.frame_index) for row in selected),
                            local_context=context,
                        ))
                        cost = (
                            result.input_tokens * self.settings.input_cost_per_1m
                            + result.output_tokens * self.settings.output_cost_per_1m
                        ) / 1_000_000.0
                        record = {
                            **claim,
                            "request_status": "success",
                            "response": result.response.model_dump(mode="json"),
                            "usage": dict(result.raw_usage),
                            "input_tokens": result.input_tokens,
                            "cached_input_tokens": result.cached_input_tokens,
                            "output_tokens": result.output_tokens,
                            "total_tokens": result.total_tokens,
                            "api_latency_sec": result.latency_sec,
                            "request_cost_estimate_usd": cost,
                            "evidence_frames": [int(row.parser_meta.frame_index) for row in selected],
                        }
                        self.cache.finish(identity_hash, record)
                    except Exception as exc:
                        record = {**claim, "request_status": "failed", "failure_reason": type(exc).__name__}
                        self.cache.finish(identity_hash, record)
            response = dict(record.get("response") or {})
            accepted = (
                response.get("verdict") == BoundaryVerdict.CONTINUATION_OR_REPLAY.value
                and response.get("confidence") == FieldConfidence.HIGH.value
            )
            call_audit = {
                **context,
                "boundary_key": boundary_key,
                "hand_or_epoch": current.get("epoch_id"),
                "source_frame_index": context["candidate_frame"],
                "source_timestamp": context["candidate_frame"] / fps if fps > 0 else None,
                "roi_type": "three_frame_table_and_chat_boundary_mosaic",
                "provider": getattr(self.provider, "provider_name", None),
                "model": getattr(self.provider, "model", None),
                "status": record.get("request_status"),
                "cache_hit": cache_hit,
                "input_tokens": int(record.get("input_tokens") or 0),
                "output_tokens": int(record.get("output_tokens") or 0),
                "total_tokens": int(record.get("total_tokens") or 0),
                "latency_sec": record.get("api_latency_sec"),
                "estimated_cost_usd": record.get("request_cost_estimate_usd"),
                "api_value": response.get("verdict"),
                "api_confidence": response.get("confidence"),
                "api_evidence": response.get("evidence") or [],
                "final_production_value": "continuation" if accepted else "new_hand",
                "api_changed_production": accepted,
            }
            audit.append(call_audit)
            if accepted:
                output[index - 1] = self._merge_continuation(previous, current)
                output.pop(index)
                continue
            index += 1
        return output, {
            "calls": audit,
            "new_api_requests": sum(not row.get("cache_hit") and row.get("status") == "success" for row in audit),
        }


def local_seat_snapshots(frame: FrameResult) -> tuple[SeatSnapshot, ...]:
    by_seat = _seat_map(frame)
    rows = []
    for seat_id in range(1, 9):
        seat = by_seat.get(seat_id)
        nick = str((seat.nick if seat else None) or "").strip() or None
        stack_text = str(
            ((seat.stack_chips_raw or seat.stack_bb_raw) if seat else None) or ""
        ).strip() or None
        hidden_stack = bool(
            seat
            and (
                str(getattr(seat, "seat_state", "") or "").upper() == "SITOUT"
                or getattr(seat, "stack_visible", None) is False
            )
        )
        stack = None if hidden_stack else (seat.stack_chips if seat else None)
        if hidden_stack:
            stack_text = None
        confidence = float(seat.confidence_score if seat else 0.0)
        level = FieldConfidence.HIGH if confidence >= 0.8 else (FieldConfidence.MEDIUM if confidence >= 0.5 else FieldConfidence.LOW)
        rows.append(SeatSnapshot(
            seat_id=seat_id,
            occupied=(bool(seat.seat_active or nick or stack is not None) if seat else False),
            nickname=nick,
            nickname_confidence=level,
            stack_text=stack_text,
            stack_value=stack,
            stack_confidence=level,
            nickname_visible=bool(nick),
            stack_visible=False if hidden_stack else bool(stack_text or stack is not None),
            seat_state=(str(getattr(seat, "seat_state", "ACTIVE") or "ACTIVE") if seat else "ACTIVE"),
            stack_reason=(getattr(seat, "stack_state_reason", None) if seat else None),
        ))
    return tuple(rows)


def reconcile_snapshot(
    local_rows: Sequence[SeatSnapshot], api_rows: Sequence[SeatSnapshot], *, mode: SnapshotMode,
    api_high_confidence_source: str = "OPENAI_HIGH_CONFIDENCE",
    local_history: Sequence[Sequence[SeatSnapshot]] = (),
    prior_api_rows: Mapping[int, SeatSnapshot] | None = None,
) -> list[dict[str, Any]]:
    local = {row.seat_id: row for row in local_rows}
    api = {row.seat_id: row for row in api_rows}
    output = []
    prior_api_rows = dict(prior_api_rows or {})
    for seat_id in range(1, 9):
        left, right = local[seat_id], api[seat_id]
        history_rows = [
            {row.seat_id: row for row in snapshot}.get(seat_id)
            for snapshot in local_history
        ]
        history_rows = [row for row in history_rows if row is not None]
        local_nicks = {
            str(row.nickname).strip()
            for row in history_rows
            if row.nickname is not None and str(row.nickname).strip()
        }
        local_occupancy = {row.occupied for row in history_rows}
        local_unstable = len(local_nicks) > 1 or len(local_occupancy) > 1
        prior_api = prior_api_rows.get(seat_id)
        local_sitout_hidden = bool(
            str(left.seat_state or "").upper() == "SITOUT"
            and left.stack_visible is False
        )
        if right.nickname is not None and left.nickname is not None and right.nickname != left.nickname:
            classification = "API_LOCAL_NICK_MISMATCH"
        elif right.stack_value is not None and left.stack_value is not None and right.stack_value != left.stack_value:
            classification = "API_LOCAL_STACK_MISMATCH"
        elif (right.nickname is not None or right.stack_value is not None) and (left.nickname is None and left.stack_value is None):
            classification = "API_ONLY_RESOLUTION"
        elif (left.nickname is not None or left.stack_value is not None) and (right.nickname is None and right.stack_value is None):
            classification = "LOCAL_ONLY_RESOLUTION"
        elif right.nickname is None and right.stack_value is None and left.nickname is None and left.stack_value is None:
            classification = "BOTH_UNRESOLVED"
        else:
            classification = "API_LOCAL_MATCH"
        conditional = mode is SnapshotMode.CONDITIONAL_API
        prefer_api = mode is SnapshotMode.PREFER_API
        strong_api_empty = (
            conditional
            and right.occupied is False
            and right.nickname is None
            and right.stack_value is None
            and not right.nickname_visible
            and not right.stack_visible
        )
        prior_stable_empty = (
            conditional
            and prior_api is not None
            and prior_api.occupied is False
            and right.stack_value is None
        )
        use_api_nick = (
            (prefer_api or conditional)
            and right.occupied is True
            and right.nickname is not None
            and right.nickname_confidence is FieldConfidence.HIGH
            and (
                prefer_api
                or left.nickname is None
                or left.nickname_confidence is not FieldConfidence.HIGH
                or local_unstable
                or (prior_api is not None and prior_api.nickname == right.nickname)
                or right.nickname == left.nickname
            )
            and not prior_stable_empty
        )
        use_api_stack = (
            (prefer_api or conditional)
            and not local_sitout_hidden
            and right.occupied is True
            and right.stack_value is not None
            and right.stack_confidence is FieldConfidence.HIGH
            and not prior_stable_empty
        )
        if use_api_nick:
            nickname_source = api_high_confidence_source
        elif left.nickname is None:
            nickname_source = "LOCAL_FALLBACK"
        elif right.nickname is None:
            nickname_source = "LOCAL_NO_API"
        else:
            nickname_source = "LOCAL_API_LOW_CONFIDENCE"
        occupancy_changed = bool(
            (strong_api_empty or prior_stable_empty) and left.occupied is not False
        )
        nickname_changed = bool(
            (strong_api_empty or prior_stable_empty) and left.nickname is not None
            or (use_api_nick and right.nickname != left.nickname)
        )
        stack_changed = bool(
            (strong_api_empty or prior_stable_empty) and left.stack_value is not None
            or (use_api_stack and right.stack_value != left.stack_value)
        )
        local_payload = left.model_dump(mode="json")
        api_payload = right.model_dump(mode="json")
        if not local_sitout_hidden:
            local_payload.pop("seat_state", None)
            local_payload.pop("stack_reason", None)
            api_payload.pop("seat_state", None)
            api_payload.pop("stack_reason", None)
        effective_payload = {
                "occupied": False if (strong_api_empty or prior_stable_empty) else (
                    True if (use_api_nick or use_api_stack) else left.occupied
                ),
                "occupancy_source": (
                    api_high_confidence_source
                    if (strong_api_empty or prior_stable_empty)
                    else "LOCAL_FALLBACK"
                ),
                "nickname": (
                    None if (strong_api_empty or prior_stable_empty)
                    else right.nickname if use_api_nick else left.nickname
                ),
                "nickname_source": (
                    api_high_confidence_source
                    if (strong_api_empty or prior_stable_empty)
                    else nickname_source
                ),
                "stack_value": (
                    None if (strong_api_empty or prior_stable_empty or local_sitout_hidden)
                    else right.stack_value if use_api_stack else left.stack_value
                ),
                "stack_text": (
                    None if (strong_api_empty or prior_stable_empty or local_sitout_hidden)
                    else right.stack_text if use_api_stack else left.stack_text
                ),
                "stack_source": (
                    "SITOUT_HIDDEN" if local_sitout_hidden
                    else api_high_confidence_source if (use_api_stack or strong_api_empty or prior_stable_empty)
                    else ("LOCAL_FALLBACK" if left.stack_value is not None else "LOCAL_NO_API")
                ),
                "occupancy_changed_production": occupancy_changed,
                "nickname_changed_production": nickname_changed,
                "stack_changed_production": stack_changed,
                "api_changed_production": bool(
                    occupancy_changed or nickname_changed or stack_changed
                ),
            }
        if local_sitout_hidden:
            effective_payload.update({
                "seat_state": "SITOUT",
                "stack_visible": False,
                "stack_reason": "sitout_overlay",
            })
        output.append({
            "seat_id": seat_id,
            "classification": classification,
            "nickname_comparison": (
                "EXACT_NICK_MATCH" if right.nickname is not None and right.nickname == left.nickname
                else "API_RESOLVED_LOCAL_UNRESOLVED" if right.nickname is not None and left.nickname is None
                else "API_LOCAL_MISMATCH" if right.nickname is not None and left.nickname is not None
                else "BOTH_UNRESOLVED" if right.nickname is None and left.nickname is None
                else "LOCAL_ONLY_RESOLUTION"
            ),
            "stack_text_exact_match": (
                right.stack_text is not None and right.stack_text == left.stack_text
            ),
            "stack_value_exact_match": (
                right.stack_value is not None and right.stack_value == left.stack_value
            ),
            "local": local_payload,
            "api": api_payload,
            "effective": effective_payload,
        })
    return output


class HandStartSnapshotManager:
    """Run-scoped orchestration and accounting around the persistent claim cache."""

    def __init__(self, settings: HandStartSnapshotSettings, provider: HandStartSnapshotProvider) -> None:
        self.settings = settings
        self.provider = provider
        self.cache = SnapshotCache(settings.cache_dir)
        self.stats: dict[str, Any] = {
            "provider": provider.provider_name, "model": provider.model,
            "eligible_epochs": 0, "cached_snapshots": 0, "new_api_requests": 0,
            "conditional_triggered_epochs": 0, "conditional_skipped_epochs": 0,
            "successful_requests": 0, "failed_requests": 0, "input_tokens": 0,
            "cached_input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "budget_reserved_usd": 0.0,
            "mosaic_preparation_sec": 0.0, "api_wall_latency_sec": 0.0,
            "evidence_selection_sec": 0.0,
        }
        self.results: dict[str, dict[str, Any]] = {}
        self._api_latencies: list[float] = []
        self._prior_api_by_seat: dict[int, SeatSnapshot] = {}
        self._first_real_epoch_id: str | None = None
        self._first_hand_identity: dict[str, Any] = {}

    def set_first_hand_identity(
        self, *, hand_number: str | None, frame_index: int | None
    ) -> None:
        """Attach already-stabilized local identity to initialization diagnostics."""

        self._first_hand_identity = {
            "hand_number": str(hand_number or "").strip() or None,
            "frame_index": _safe_int(frame_index),
        }

    def _critical_identity_triggers(
        self, selected: Sequence[FrameResult]
    ) -> list[dict[str, Any]]:
        """Return only hand-start uncertainties capable of changing identity/math."""

        snapshots = [local_seat_snapshots(frame) for frame in selected]
        triggers: list[dict[str, Any]] = []
        for seat_id in range(1, 9):
            rows = [{row.seat_id: row for row in snapshot}[seat_id] for snapshot in snapshots]
            occupied = {row.occupied for row in rows}
            nicks = {
                str(row.nickname).strip()
                for row in rows
                if row.nickname is not None and str(row.nickname).strip()
            }
            active_rows = [row for row in rows if row.occupied]
            if len(occupied) > 1:
                triggers.append({"seat_id": seat_id, "type": "seat_occupancy_conflict"})
            if len(nicks) > 1:
                triggers.append({
                    "seat_id": seat_id,
                    "type": "nickname_mutation_across_evidence",
                    "local_values": sorted(nicks),
                })
            if any(
                row.nickname is None
                or row.nickname_confidence is not FieldConfidence.HIGH
                for row in active_rows
            ):
                triggers.append({"seat_id": seat_id, "type": "nickname_unresolved_or_low_confidence"})
            if any(
                row.stack_value is None
                or row.stack_confidence is not FieldConfidence.HIGH
                for row in active_rows
            ):
                triggers.append({"seat_id": seat_id, "type": "starting_stack_unresolved_or_low_confidence"})
        return triggers

    def process(
        self,
        *,
        epochs: Sequence[Mapping[str, Any]],
        frames: Sequence[FrameResult],
        source_id: str,
        table_id: str,
        fps: float,
        roi_template: Any,
        roi_reference: str | None = None,
        occurrence_diagnostics: Sequence[Mapping[str, Any]] = (),
        occurrence_membership: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        if self.settings.mode is SnapshotMode.OFF:
            return {"mode": "off", "stats": dict(self.stats), "epochs": []}
        occurrence_to_epoch = {
            str(row.get("occurrence_ref") or ""): str(row.get("epoch_id") or "")
            for row in occurrence_membership
        }
        first_actions: dict[str, int] = {}
        for row in occurrence_diagnostics:
            if str(row.get("event_type") or "").lower() not in {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}:
                continue
            epoch_id = occurrence_to_epoch.get(str(row.get("occurrence_id") or ""))
            frame_index = _safe_int(row.get("first_absolute_frame_index"))
            if epoch_id and frame_index is not None:
                first_actions[epoch_id] = min(frame_index, first_actions.get(epoch_id, frame_index))
        seen_epoch_ids: set[str] = set()
        self._first_real_epoch_id = next(
            (
                str(row.get("epoch_id") or "").strip()
                for row in epochs
                if str(row.get("epoch_id") or "").strip()
                and not bool(dict(row.get("start_boundary") or {}).get("partial"))
            ),
            None,
        )
        for epoch in epochs:
            if bool(dict(epoch.get("start_boundary") or {}).get("partial")):
                continue
            epoch_id = str(epoch.get("epoch_id") or "").strip()
            if not epoch_id or epoch_id in seen_epoch_ids:
                continue
            seen_epoch_ids.add(epoch_id)
            self.stats["eligible_epochs"] += 1
            selection_started = time.perf_counter()
            selected = select_source_frames(
                epoch, frames, fps=fps, candidate_window_sec=self.settings.candidate_window_sec,
                first_voluntary_frame=first_actions.get(epoch_id),
                max_frames=self.settings.max_evidence_frames,
            )
            self.stats["evidence_selection_sec"] += time.perf_counter() - selection_started
            triggers = self._critical_identity_triggers(selected)
            if self.settings.mode is SnapshotMode.CONDITIONAL_API and not triggers:
                self.stats["conditional_skipped_epochs"] += 1
                primary_frame = max(selected, key=_frame_quality) if selected else None
                self.results[epoch_id] = {
                    "epoch_id": epoch_id,
                    "status": "not_requested",
                    "reason": "LOCAL_CRITICAL_FIELDS_CONFIDENT",
                    "cache_hit": False,
                    "trigger_reasons": [],
                    "local_fallback": (
                        [row.model_dump(mode="json") for row in local_seat_snapshots(primary_frame)]
                        if primary_frame is not None else []
                    ),
                }
                continue
            if self.settings.mode is SnapshotMode.CONDITIONAL_API:
                self.stats["conditional_triggered_epochs"] += 1
            result = self._acquire_one(
                epoch_id=epoch_id, frame=selected, source_id=source_id, table_id=table_id,
                fps=fps, roi_template=roi_template, roi_reference=roi_reference,
            )
            if selected:
                primary_frame = max(selected, key=_frame_quality)
                result["local_fallback"] = [
                    row.model_dump(mode="json")
                    for row in local_seat_snapshots(primary_frame)
                ]
                ante_debug = dict(primary_frame.parser_meta.ante_debug or {})
                result["ante_roi_evidence"] = {
                    "config_key": "global.ante",
                    "status": str(primary_frame.table_context.ante_status or "UNAVAILABLE"),
                    "visible": primary_frame.table_context.ante_visible,
                    "displayed_value": primary_frame.table_context.ante_amount,
                    "confidence": float(primary_frame.table_context.ante_confidence or 0.0),
                    "raw_ocr": str(ante_debug.get("raw_ocr") or ""),
                    "source_frame_index": int(primary_frame.parser_meta.frame_index),
                    "snapshot_frame_index": _safe_int(result.get("source_frame_index")),
                    "snapshot_timestamp_sec": result.get("source_timestamp"),
                    "ocr_performed": bool(ante_debug.get("ocr_performed")),
                    "interpretation": "displayed_aggregate_ante_pool",
                }
            # Cached snapshots are mode-independent.  Reconcile from the validated
            # snapshot on every run so a snapshot first stored in shadow mode can
            # become authoritative in prefer_api without another provider request.
            if result.get("status") == "success" and result.get("snapshot") and selected:
                snapshot = HandStartSnapshot.model_validate(result["snapshot"])
                primary_frame = max(selected, key=_frame_quality)
                result["comparison"] = reconcile_snapshot(
                    local_seat_snapshots(primary_frame),
                    snapshot.seats,
                    mode=self.settings.mode,
                    api_high_confidence_source=(
                        "OPENAI_HIGH_CONFIDENCE"
                        if self.provider.provider_name == "openai"
                        else "GEMINI_HIGH_CONFIDENCE"
                    ),
                    local_history=[local_seat_snapshots(frame) for frame in selected],
                    prior_api_rows=self._prior_api_by_seat,
                )
                self._prior_api_by_seat.update(
                    {row.seat_id: row for row in snapshot.seats}
                )
            result["trigger_reasons"] = triggers
            result["uncertainty_type"] = "hand_start_identity_or_stack"
            result["roi_type"] = "eight_seat_nickname_stack_mosaic"
            self.results[epoch_id] = result
        duration_hours = 0.0
        if frames and fps > 0:
            indices = [int(row.parser_meta.frame_index) for row in frames]
            duration_hours = max(indices) - min(indices)
            duration_hours = duration_hours / fps / 3600.0
        self.stats["projected_cost_per_video_hour_usd"] = (
            round(float(self.stats["estimated_cost_usd"]) / duration_hours, 8)
            if duration_hours > 0 else None
        )
        ordered_latencies = sorted(self._api_latencies)
        self.stats["average_api_latency_sec"] = (
            round(sum(ordered_latencies) / len(ordered_latencies), 6)
            if ordered_latencies else None
        )
        self.stats["p50_api_latency_sec"] = (
            round(ordered_latencies[(len(ordered_latencies) - 1) // 2], 6)
            if ordered_latencies else None
        )
        return {
            "mode": self.settings.mode.value,
            "stats": dict(self.stats),
            "epochs": list(self.results.values()),
            "first_hand_initialization": self.first_hand_initialization(),
        }

    def first_hand_initialization(self) -> dict[str, Any]:
        """Return a deterministic proof that resolution is terminal before assembly."""

        epoch_id = self._first_real_epoch_id
        result = dict(self.results.get(str(epoch_id)) or {}) if epoch_id else {}
        status = str(result.get("status") or "not_eligible")
        terminal = status in {"success", "not_requested", "unavailable", "failed"}
        if status == "success":
            source = "cache" if result.get("cache_hit") else "api"
            policy = "accepted_snapshot"
        elif status == "not_requested":
            source = "local_fallback"
            policy = str(result.get("reason") or "LOCAL_CRITICAL_FIELDS_CONFIDENT")
        else:
            source = "local_fallback"
            policy = str(result.get("reason") or status or "not_eligible")
        comparisons = list(result.get("comparison") or [])
        roster: dict[int, str] = {}
        stacks: dict[int, int] = {}
        for row in comparisons:
            effective = dict(row.get("effective") or {})
            nick = str(effective.get("nickname") or "").strip()
            stack = _safe_int(effective.get("stack_value"))
            if nick:
                roster[int(row["seat_id"])] = nick
            if stack is not None:
                stacks[int(row["seat_id"])] = stack
        if not comparisons:
            for row in result.get("local_fallback") or []:
                seat_id = _safe_int(row.get("seat_id"))
                nick = str(row.get("nickname") or "").strip()
                stack = _safe_int(row.get("stack_value"))
                if seat_id is None:
                    continue
                if nick:
                    roster[seat_id] = nick
                if stack is not None:
                    stacks[seat_id] = stack
        identity_frame = self._first_hand_identity.get("frame_index")
        timeline = [
            {
                "sequence": 1,
                "event": "FIRST_HAND_IDENTITY_STABLE",
                "frame_index": identity_frame,
                "hand_number": self._first_hand_identity.get("hand_number"),
                "epoch_id": epoch_id,
            },
            {
                "sequence": 2,
                "event": "START_SNAPSHOT_REQUESTED",
                "requested": status not in {"not_requested", "not_eligible"},
                "epoch_id": epoch_id,
            },
            {
                "sequence": 3,
                "event": (
                    "START_SNAPSHOT_CACHE_HIT"
                    if result.get("cache_hit")
                    else "START_SNAPSHOT_API_CALL"
                    if status == "success"
                    else "START_SNAPSHOT_LOCAL_FALLBACK"
                ),
                "source": source,
                "status": status,
            },
            {
                "sequence": 4,
                "event": "START_SNAPSHOT_ACCEPTED" if status == "success" else "START_SNAPSHOT_FALLBACK_EXHAUSTED",
                "accepted": status == "success",
                "terminal": terminal,
                "fallback_policy": policy,
                "source_frame_index": result.get("source_frame_index"),
            },
            {"sequence": 5, "event": "START_ROSTER_ESTABLISHED", "roster": roster},
            {"sequence": 6, "event": "START_STACKS_ESTABLISHED", "stacks": stacks},
        ]
        return {
            "epoch_id": epoch_id,
            "hand_number": self._first_hand_identity.get("hand_number"),
            "identity_frame_index": identity_frame,
            "snapshot_status": status,
            "snapshot_source": source,
            "cache_hit": bool(result.get("cache_hit")),
            "terminal_before_assembly": terminal,
            "fallback_policy": policy,
            "resolved_roster": roster,
            "accepted_starting_stacks": stacks,
            "timeline": timeline,
        }

    def _acquire_one(
        self, *, epoch_id: str, frame: Sequence[FrameResult], source_id: str,
        table_id: str, fps: float, roi_template: Any,
        roi_reference: str | None,
    ) -> dict[str, Any]:
        identity_hash, identity = self.cache.identity(
            source_id=source_id, table_id=table_id, epoch_id=epoch_id,
            provider=self.provider.provider_name, model=self.provider.model,
            endpoint_identity=str(getattr(self.provider, "endpoint_identity", "")),
        )
        cached = self.cache.read(identity_hash)
        if cached is not None:
            self.stats["cached_snapshots"] += 1
            if cached.get("identity") != identity:
                return {
                    "epoch_id": epoch_id, "status": "unavailable",
                    "reason": "INVALID_CACHED_IDENTITY", "cache_hit": True,
                }
            if cached.get("request_status") == "success":
                try:
                    validated_cached = HandStartSnapshot.model_validate(cached.get("snapshot"))
                except ValidationError:
                    return {
                        "epoch_id": epoch_id, "status": "unavailable",
                        "reason": "INVALID_CACHED_SNAPSHOT", "cache_hit": True,
                    }
                cached = {**cached, "snapshot": validated_cached.model_dump(mode="json")}
            return self._result_from_record(cached, cache_hit=True)
        if not frame:
            return {"epoch_id": epoch_id, "status": "unavailable", "reason": "NO_SOURCE_FRAME", "cache_hit": False}
        primary_frame = max(frame, key=_frame_quality)
        frame_index = int(primary_frame.parser_meta.frame_index)
        evidence_frame_indices = tuple(int(row.parser_meta.frame_index) for row in frame)
        timestamp = frame_index / fps if fps > 0 else None
        available, reason = self.provider.available()
        if not available:
            return {
                "epoch_id": epoch_id, "status": "unavailable", "reason": reason,
                "cache_hit": False, "source_frame_index": frame_index,
                "source_timestamp": timestamp,
                "evidence_frames": list(evidence_frame_indices),
            }
        reserved = float(self.stats["budget_reserved_usd"])
        if self.settings.max_budget_usd > 0 and reserved + self.settings.request_reserve_usd > self.settings.max_budget_usd:
            return {
                "epoch_id": epoch_id, "status": "unavailable",
                "reason": "API_BUDGET_EXHAUSTED", "cache_hit": False,
                "source_frame_index": frame_index, "source_timestamp": timestamp,
                "evidence_frames": list(evidence_frame_indices),
            }
        claim = {
            "identity": identity,
            "identity_hash": identity_hash,
            "epoch_id": epoch_id,
            "source_frame_index": frame_index,
            "source_timestamp": timestamp,
            "evidence_frames": list(evidence_frame_indices),
            "provider": self.provider.provider_name,
            "model": self.provider.model,
            "schema_version": HAND_START_SNAPSHOT_SCHEMA_VERSION,
            "request_status": "request_started",
            "request_started_at_unix": time.time(),
        }
        if not self.cache.claim(identity_hash, claim):
            cached = self.cache.read(identity_hash) or claim
            self.stats["cached_snapshots"] += 1
            return self._result_from_record(cached, cache_hit=True)
        started = time.perf_counter()
        images = [cv2.imread(row.parser_meta.image_path, cv2.IMREAD_COLOR) for row in frame]
        if any(image is None for image in images):
            record = {**claim, "request_status": "failed", "failure_reason": "SOURCE_FRAME_READ_FAILED"}
            self.cache.finish(identity_hash, record)
            self.stats["failed_requests"] += 1
            return self._result_from_record(record, cache_hit=False)
        mosaic = build_seat_mosaic(
            [image for image in images if image is not None], roi_template,
            epoch_id=epoch_id, roi_reference=roi_reference
        )
        self.stats["mosaic_preparation_sec"] += time.perf_counter() - started
        self.stats["new_api_requests"] += 1
        self.stats["budget_reserved_usd"] += self.settings.request_reserve_usd
        try:
            provider_result = self.provider.acquire(HandStartSnapshotRequest(
                epoch_id=epoch_id,
                mosaic_bgr=mosaic,
                evidence_frame_indices=evidence_frame_indices,
            ))
            snapshot = HandStartSnapshot(
                epoch_id=epoch_id, source_frame_index=frame_index,
                source_timestamp=timestamp, evidence_frames=evidence_frame_indices,
                provider=self.provider.provider_name,
                model=self.provider.model, seats=provider_result.response.seats,
            )
            cost = (
                provider_result.input_tokens * self.settings.input_cost_per_1m
                + provider_result.output_tokens * self.settings.output_cost_per_1m
            ) / 1_000_000.0
            local = local_seat_snapshots(primary_frame)
            comparison = reconcile_snapshot(local, snapshot.seats, mode=self.settings.mode)
            record = {
                **claim, "request_status": "success", "snapshot": snapshot.model_dump(mode="json"),
                "usage": dict(provider_result.raw_usage), "input_tokens": provider_result.input_tokens,
                "cached_input_tokens": provider_result.cached_input_tokens,
                "output_tokens": provider_result.output_tokens, "request_cost_estimate_usd": cost,
                "total_tokens": provider_result.total_tokens,
                "api_latency_sec": provider_result.latency_sec, "comparison": comparison,
            }
            self.cache.finish(identity_hash, record)
            self.stats["successful_requests"] += 1
            self.stats["input_tokens"] += provider_result.input_tokens
            self.stats["cached_input_tokens"] += provider_result.cached_input_tokens
            self.stats["output_tokens"] += provider_result.output_tokens
            self.stats["total_tokens"] += provider_result.total_tokens
            self.stats["estimated_cost_usd"] += cost
            self.stats["api_wall_latency_sec"] += provider_result.latency_sec
            self._api_latencies.append(provider_result.latency_sec)
            if self.settings.debug_artifacts:
                self._write_debug(identity_hash, mosaic, record)
            return self._result_from_record(record, cache_hit=False)
        except Exception as exc:
            record = {
                **claim, "request_status": "failed",
                # Provider exception messages can contain request internals. Keep
                # durable/debug metadata deliberately sanitized.
                "failure_reason": type(exc).__name__,
            }
            self.cache.finish(identity_hash, record)
            self.stats["failed_requests"] += 1
            return self._result_from_record(record, cache_hit=False)

    def _result_from_record(self, record: Mapping[str, Any], *, cache_hit: bool) -> dict[str, Any]:
        return {
            "epoch_id": record.get("epoch_id"), "status": record.get("request_status", "unavailable"),
            "reason": record.get("failure_reason"), "cache_hit": cache_hit,
            "source_frame_index": record.get("source_frame_index"),
            "source_timestamp": record.get("source_timestamp"),
            "evidence_frames": record.get("evidence_frames") or [],
            "snapshot": record.get("snapshot"), "comparison": record.get("comparison"),
            "usage": record.get("usage"), "request_cost_estimate_usd": record.get("request_cost_estimate_usd"),
            "api_latency_sec": record.get("api_latency_sec"),
        }

    def _write_debug(self, identity_hash: str, mosaic: np.ndarray, record: Mapping[str, Any]) -> None:
        out = self.settings.debug_dir / identity_hash
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "seat_mosaic.png"), mosaic)
        (out / "snapshot.json").write_text(json.dumps(dict(record), ensure_ascii=False, indent=2), encoding="utf-8")

    def apply_preferred_values(self, frames: Sequence[FrameResult], epochs: Sequence[Mapping[str, Any]]) -> None:
        """Apply only validated high-confidence effective values, scoped by epoch."""
        if self.settings.mode not in {SnapshotMode.PREFER_API, SnapshotMode.CONDITIONAL_API}:
            return
        ordered = sorted(
            [row for row in epochs if str(row.get("epoch_id") or "") in self.results],
            key=lambda row: int(dict(row.get("start_boundary") or {}).get("absolute_frame_index") or 0),
        )
        for index, epoch in enumerate(ordered):
            epoch_id = str(epoch.get("epoch_id"))
            result = self.results.get(epoch_id) or {}
            if result.get("status") != "success":
                continue
            comparisons = {int(row["seat_id"]): row for row in (result.get("comparison") or [])}
            start = int(dict(epoch.get("start_boundary") or {}).get("absolute_frame_index") or 0)
            next_start = (
                int(dict(ordered[index + 1].get("start_boundary") or {}).get("absolute_frame_index") or 0)
                if index + 1 < len(ordered) else None
            )
            for frame in frames:
                fi = int(frame.parser_meta.frame_index)
                if fi < start or (next_start is not None and fi >= next_start):
                    continue
                for seat in frame.seats:
                    effective = dict((comparisons.get(int(seat.seat_no)) or {}).get("effective") or {})
                    if (
                        effective.get("occupied") is False
                        and str(effective.get("occupancy_source") or "").endswith("_HIGH_CONFIDENCE")
                    ):
                        seat.seat_active = False
                        seat.nick = None
                        seat.nick_raw = None
                        seat.stack_chips = None
                        seat.stack_chips_raw = None
                        seat.stack_bb = None
                        seat.stack_bb_raw = None
                        continue
                    if str(effective.get("nickname_source") or "").endswith("_HIGH_CONFIDENCE"):
                        seat.nick = effective.get("nickname")
                        # Keep the local OCR observation intact.  ``nick`` is
                        # the resolved identity; the authoritative snapshot is
                        # not a raw nickname OCR reading from this frame.
                        seat.seat_active = True
                    # Stack is an initial displayed observation, not a value to
                    # freeze over every later action frame.
                    if (
                        str(effective.get("stack_source") or "").endswith("_HIGH_CONFIDENCE")
                        and str(getattr(seat, "seat_state", "") or "").upper() != "SITOUT"
                        and getattr(seat, "stack_visible", None) is not False
                        and (
                            self.settings.mode is SnapshotMode.PREFER_API
                            or bool(effective.get("stack_changed_production"))
                        )
                        and fi == _safe_int(result.get("source_frame_index"))
                    ):
                        seat.stack_chips = effective.get("stack_value")
                        seat.stack_chips_raw = effective.get("stack_text")
                resolved_by_seat = {
                    int(seat.seat_no): str(seat.nick or "").strip()
                    for seat in frame.seats
                    if str(seat.nick or "").strip()
                }
                for observation in frame.showdown_overlays:
                    resolved = resolved_by_seat.get(int(observation.seat_no))
                    if resolved:
                        observation.player = resolved

    def apply_to_hand_record(self, hand_record: Any) -> None:
        """Attach prefer-api initial observations to matching assembled hands."""
        if (
            self.settings.mode not in {SnapshotMode.PREFER_API, SnapshotMode.CONDITIONAL_API}
            or hand_record is None
        ):
            return
        for hand in list(getattr(hand_record, "assembled_hands", None) or []):
            epoch_id = str(
                hand.get("authoritative_epoch_id") or hand.get("hand_id") or ""
            )
            result = self.results.get(epoch_id) or {}
            is_first = epoch_id == self._first_real_epoch_id
            if is_first:
                hand["first_hand_initialization"] = self.first_hand_initialization()
            if result.get("status") != "success":
                continue
            snapshot_frame = _safe_int(result.get("source_frame_index"))
            evidence_frames = [
                int(frame)
                for value in list(result.get("evidence_frames") or [])
                if (frame := _safe_int(value)) is not None
            ]
            current_epoch_snapshot = bool(
                snapshot_frame is not None
                and evidence_frames
                and snapshot_frame in evidence_frames
            )
            comparisons = list(result.get("comparison") or [])
            preferred_stacks: dict[str, int] = {}
            empty_seats: set[int] = set()
            for row in comparisons:
                effective = dict(row.get("effective") or {})
                if (
                    effective.get("occupied") is False
                    and bool(effective.get("occupancy_changed_production"))
                ):
                    empty_seats.add(int(row["seat_id"]))
                nick = str(effective.get("nickname") or "").strip()
                stack = _safe_int(effective.get("stack_value"))
                if (
                    nick and stack is not None
                    and str(effective.get("stack_source") or "").endswith("_HIGH_CONFIDENCE")
                    and (
                        is_first
                        or
                        self.settings.mode is SnapshotMode.PREFER_API
                        or bool(effective.get("stack_changed_production"))
                        or current_epoch_snapshot
                    )
                ):
                    preferred_stacks[nick] = stack
            if preferred_stacks:
                normalized_seats = dict(
                    dict(hand.get("starting_stack_normalization") or {}).get("seats") or {}
                )
                for normalized in normalized_seats.values():
                    if not bool(normalized.get("trusted")):
                        continue
                    nick = str(normalized.get("nickname") or "").strip()
                    math_seed = _safe_int(normalized.get("math_seed"))
                    if nick and math_seed is not None:
                        preferred_stacks[nick] = math_seed
                starts = dict(hand.get("starting_stacks") or {})
                starts.update(preferred_stacks)
                hand["starting_stacks"] = starts
                stack_state = dict(hand.get("stack_state") or {})
                state_starts = dict(stack_state.get("starting_stacks") or {})
                state_starts.update(preferred_stacks)
                stack_state["starting_stacks"] = state_starts
                hand["stack_state"] = stack_state
            if empty_seats:
                seat_map = dict(hand.get("seat_map") or {})
                removed_players: set[str] = set()
                for seat_id in empty_seats:
                    removed = seat_map.pop(str(seat_id), None)
                    removed = seat_map.pop(seat_id, removed)
                    if removed:
                        removed_players.add(str(removed))
                hand["seat_map"] = seat_map
                hand["players"] = [
                    player for player in (hand.get("players") or [])
                    if str(player) not in removed_players
                ]
                for field in ("starting_stacks", "ending_stacks"):
                    values = dict(hand.get(field) or {})
                    for player in removed_players:
                        values.pop(player, None)
                    hand[field] = values
                stack_state = dict(hand.get("stack_state") or {})
                for field in ("starting_stacks", "ending_stacks"):
                    values = dict(stack_state.get(field) or {})
                    for player in removed_players:
                        values.pop(player, None)
                    stack_state[field] = values
                hand["stack_state"] = stack_state
            hand["hand_start_snapshot_provenance"] = {
                "epoch_id": epoch_id,
                "source_frame_index": result.get("source_frame_index"),
                "source_timestamp": result.get("source_timestamp"),
                "comparison": comparisons,
                "api_changed_production": any(
                    bool(dict(row.get("effective") or {}).get("api_changed_production"))
                    for row in comparisons
                ),
            }

    def epoch_production_values(self) -> dict[str, dict[str, dict[int, Any]]]:
        """Return validated prefer-api values keyed by authoritative epoch and seat."""
        if self.settings.mode not in {SnapshotMode.PREFER_API, SnapshotMode.CONDITIONAL_API}:
            return {}
        output: dict[str, dict[str, dict[int, Any]]] = {}
        for epoch_id, result in self.results.items():
            is_first = str(epoch_id) == str(self._first_real_epoch_id)
            initialization = self.first_hand_initialization() if is_first else {
                "epoch_id": epoch_id,
                "snapshot_status": result.get("status"),
                "snapshot_source": "cache" if result.get("cache_hit") else "api" if result.get("status") == "success" else "local_fallback",
                "terminal_before_assembly": str(result.get("status")) in {"success", "not_requested", "unavailable", "failed"},
            }
            if result.get("status") != "success":
                output[str(epoch_id)] = {
                    "roster": {}, "initial_stacks": {}, "empty_seats": [],
                    "provenance": {}, "seat_states": {}, "initialization": initialization,
                    "ante_roi_evidence": dict(result.get("ante_roi_evidence") or {}),
                }
                continue
            roster: dict[int, str] = {}
            stacks: dict[int, int] = {}
            empty_seats: list[int] = []
            provenance: dict[int, dict[str, Any]] = {}
            seat_states: dict[int, dict[str, Any]] = {}
            snapshot_frame = _safe_int(result.get("source_frame_index"))
            evidence_frames = [
                int(frame)
                for value in list(result.get("evidence_frames") or [])
                if (frame := _safe_int(value)) is not None
            ]
            current_epoch_snapshot = bool(
                snapshot_frame is not None
                and evidence_frames
                and snapshot_frame in evidence_frames
            )
            baseline_seats: dict[int, dict[str, Any]] = {}
            for row in result.get("comparison") or []:
                seat_id = int(row["seat_id"])
                effective = dict(row.get("effective") or {})
                if (
                    effective.get("occupied") is False
                    and bool(effective.get("occupancy_changed_production"))
                ):
                    empty_seats.append(seat_id)
                nick = str(effective.get("nickname") or "").strip()
                if nick and (
                    is_first
                    or
                    self.settings.mode is SnapshotMode.PREFER_API
                    or bool(effective.get("nickname_changed_production"))
                ):
                    roster[seat_id] = nick
                stack = _safe_int(effective.get("stack_value"))
                stack_authoritative = bool(
                    stack is not None
                    and effective.get("stack_visible") is not False
                    and str(effective.get("stack_source") or "").endswith(
                        "_HIGH_CONFIDENCE"
                    )
                    and (
                        is_first
                        or self.settings.mode is SnapshotMode.PREFER_API
                        or bool(effective.get("stack_changed_production"))
                        or current_epoch_snapshot
                    )
                )
                if stack_authoritative:
                    stacks[seat_id] = stack
                    api = dict(row.get("api") or {})
                    local = dict(row.get("local") or {})
                    baseline_seats[seat_id] = {
                        "seat_id": seat_id,
                        "nickname": nick or None,
                        "baseline_value": int(stack),
                        "observed_visual_stack": int(stack),
                        "baseline_source": "current_epoch_hand_start_snapshot",
                        "baseline_source_frame": snapshot_frame,
                        "baseline_confirmation_frame": (
                            max(evidence_frames) if evidence_frames else snapshot_frame
                        ),
                        "baseline_source_epoch": str(epoch_id),
                        "observation_semantics": "current_epoch_visual_stack",
                        "carry_from_previous_hand": False,
                        "forced_bets_already_reflected": None,
                        "stack_changed_production": bool(
                            effective.get("stack_changed_production")
                        ),
                        "confidence": str(
                            api.get("stack_confidence")
                            or local.get("stack_confidence")
                            or "high"
                        ),
                    }
                provenance[seat_id] = dict(row)
                if str(effective.get("seat_state") or "").upper() == "SITOUT":
                    seat_states[seat_id] = {
                        "seat_state": "SITOUT",
                        "stack_visible": False,
                        "reason": str(effective.get("stack_reason") or "sitout_overlay"),
                    }
            output[str(epoch_id)] = {
                "roster": roster,
                "initial_stacks": stacks,
                "empty_seats": empty_seats,
                "provenance": provenance,
                "seat_states": seat_states,
                "initialization": initialization,
                "ante_roi_evidence": dict(result.get("ante_roi_evidence") or {}),
                "stack_baseline": {
                    "epoch_id": str(epoch_id),
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "baseline_source_frame": snapshot_frame,
                    "baseline_confirmation_frame": (
                        max(evidence_frames) if evidence_frames else snapshot_frame
                    ),
                    "baseline_source_epoch": str(epoch_id),
                    "evidence_frames": evidence_frames,
                    "observation_semantics": "current_epoch_visual_stack",
                    "carry_from_previous_hand": False,
                    "forced_bets_already_reflected": None,
                    "confidence": "high",
                    "seats": baseline_seats,
                },
            }
        return output


# Public coordinator name; keep the original manager alias for compatibility.
HandStartSnapshotCoordinator = HandStartSnapshotManager


__all__ = [
    "BoundaryProviderResult", "BoundaryVerdict", "ConditionalBoundaryArbitrator",
    "FieldConfidence", "GeminiHandStartSnapshotProvider", "OpenAIHandStartSnapshotProvider",
    "HandBoundaryRequest", "HandBoundaryVisionResponse",
    "HandStartSnapshot", "HandStartSnapshotCoordinator", "HandStartSnapshotManager",
    "HandStartSnapshotProvider", "HandStartSnapshotRequest", "HandStartSnapshotSettings",
    "HandStartVisionResponse", "ProviderResult", "SeatSnapshot", "SnapshotCache",
    "load_local_env", "normalized_endpoint_identity",
    "SnapshotMode", "build_seat_mosaic", "local_seat_snapshots", "reconcile_snapshot",
    "select_source_frame", "select_source_frames",
]

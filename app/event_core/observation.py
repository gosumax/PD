"""Immutable source-evidence contract for the additive event core.

An Observation records only what an extractor actually observed.  Poker-state
inference, event classification, hand identity, and deduplication deliberately
do not belong in this model.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal, Mapping, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


OBSERVATION_SCHEMA_VERSION = "observation.v1"


class ObservationSource(str, Enum):
    """Mechanism that directly produced the evidence."""

    OCR = "ocr"
    VISION = "vision"
    PIXEL = "pixel"
    MANUAL = "manual"


class ObservationKind(str, Enum):
    """Small value-shape taxonomy, intentionally free of poker semantics."""

    TEXT = "text"
    NUMBER = "number"
    CARDS = "cards"
    PRESENCE = "presence"
    COLOR = "color"
    IMAGE_SIGNAL = "image_signal"


ObservationScalar: TypeAlias = StrictStr | StrictInt | StrictFloat | StrictBool
ObservationValue: TypeAlias = ObservationScalar | tuple[StrictStr, ...]


class RoiCoordinates(BaseModel):
    """Coordinate snapshot for the ROI used by an extractor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: Annotated[int, Field(strict=True, ge=0)]
    y: Annotated[int, Field(strict=True, ge=0)]
    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]


class DiagnosticEntry(BaseModel):
    """Immutable, bounded diagnostic metadata entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: Annotated[str, Field(strict=True, min_length=1)]
    value: ObservationValue

    @field_validator("key")
    @classmethod
    def _key_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("diagnostic key must not be blank")
        return value


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _canonical_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    return _enum_value(value)


def _canonical_roi_coordinates(value: RoiCoordinates | Mapping[str, Any] | None) -> Any:
    if isinstance(value, RoiCoordinates):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    return None


def build_source_id(
    stable_source_key: str,
    *,
    range_start_frame: int | None = None,
    range_end_frame: int | None = None,
) -> str:
    """Build the legacy Observation-v1 source/range token.

    This compatibility helper predates :class:`SourceIdentity` and intentionally
    retains its range-sensitive behavior for existing callers.  New identity
    code must use ``create_source_identity`` from ``app.event_core.identity`` so
    chunk/range boundaries never become canonical source identity.  Absolute
    paths remain rejected here because moving media must not change even the
    legacy token solely because of its local path.
    """

    if not isinstance(stable_source_key, str) or not stable_source_key.strip():
        raise ValueError("stable_source_key must be a non-empty string")
    source_key = stable_source_key.strip()
    if PureWindowsPath(source_key).is_absolute() or PurePosixPath(source_key).is_absolute():
        raise ValueError("stable_source_key must not be an absolute filesystem path")
    if range_start_frame is not None and (
        isinstance(range_start_frame, bool)
        or not isinstance(range_start_frame, int)
        or range_start_frame < 0
    ):
        raise ValueError("range_start_frame must be a non-negative integer")
    if range_end_frame is not None and (
        isinstance(range_end_frame, bool)
        or not isinstance(range_end_frame, int)
        or range_end_frame < 0
    ):
        raise ValueError("range_end_frame must be a non-negative integer")
    if range_end_frame is not None and range_start_frame is None:
        raise ValueError("range_end_frame requires range_start_frame")
    if (
        range_start_frame is not None
        and range_end_frame is not None
        and range_end_frame < range_start_frame
    ):
        raise ValueError("range_end_frame must be greater than or equal to range_start_frame")

    payload = {
        "range_end_frame": range_end_frame,
        "range_start_frame": range_start_frame,
        "stable_source_key": source_key,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return f"src_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


def build_observation_id(
    *,
    schema_version: str = OBSERVATION_SCHEMA_VERSION,
    source_id: str,
    frame_index: int,
    video_time_ms: int | None,
    roi_id: str | None,
    roi_coordinates: RoiCoordinates | Mapping[str, Any] | None = None,
    roi_profile_version: str | None = None,
    source: ObservationSource | str,
    kind: ObservationKind | str,
    raw_value: ObservationValue,
    normalized_value: ObservationValue | None,
    crop_hash: str | None,
    extractor_version: str,
    normalizer_version: str | None,
) -> str:
    """Return deterministic identity for one extraction at one source frame.

    Paths and downstream concepts are excluded.  Raw and normalized content are
    both included so a new immutable normalized representation cannot collide
    with an older one.
    """

    payload = {
        "crop_hash": crop_hash,
        "extractor_version": extractor_version,
        "frame_index": frame_index,
        "kind": _enum_value(kind),
        "normalized_value": _canonical_value(normalized_value),
        "normalizer_version": normalizer_version,
        "raw_value": _canonical_value(raw_value),
        "roi_coordinates": _canonical_roi_coordinates(roi_coordinates),
        "roi_id": roi_id,
        "roi_profile_version": roi_profile_version,
        "schema_version": schema_version,
        "source": _enum_value(source),
        "source_id": source_id,
        "video_time_ms": video_time_ms,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return f"obs_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


class Observation(BaseModel):
    """Strict, deeply immutable record of direct source evidence.

    ``frame_index`` is the absolute zero-based frame in ``source_id``.  Callers
    that only know a sampled/list/chunk-local position must use a typed identity
    adapter and must not put that position here.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["observation.v1"] = OBSERVATION_SCHEMA_VERSION
    observation_id: Annotated[str, Field(pattern=r"^obs_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(strict=True, min_length=1)]
    table_id: Annotated[str, Field(strict=True, min_length=1)] | None = None
    frame_index: Annotated[int, Field(strict=True, ge=0)]
    video_time_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    roi_id: Annotated[str, Field(strict=True, min_length=1)] | None = None
    roi_coordinates: RoiCoordinates | None = None
    roi_profile_version: Annotated[str, Field(strict=True, min_length=1)] | None = None
    source: ObservationSource
    kind: ObservationKind
    raw_value: ObservationValue
    normalized_value: ObservationValue | None = None
    confidence: Annotated[float, Field(strict=True, ge=0.0, le=1.0)] | None = None
    crop_ref: Annotated[str, Field(strict=True, min_length=1)] | None = None
    crop_hash: Annotated[str, Field(strict=True, min_length=1)] | None = None
    extractor_version: Annotated[str, Field(strict=True, min_length=1)]
    normalizer_version: Annotated[str, Field(strict=True, min_length=1)] | None = None
    semantic_hint: Annotated[str, Field(strict=True, min_length=1)] | None = None
    diagnostics: tuple[DiagnosticEntry, ...] = ()

    @field_validator(
        "source_id",
        "table_id",
        "roi_id",
        "roi_profile_version",
        "crop_ref",
        "crop_hash",
        "extractor_version",
        "normalizer_version",
        "semantic_hint",
    )
    @classmethod
    def _strings_must_not_be_whitespace(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("source_id")
    @classmethod
    def _source_id_must_be_portable(cls, value: str) -> str:
        if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
            raise ValueError("source_id must not be an absolute filesystem path")
        return value

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_identity(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        identity_fields = (
            "source_id",
            "frame_index",
            "source",
            "kind",
            "raw_value",
            "extractor_version",
        )
        if any(field not in data for field in identity_fields):
            return data
        derived = build_observation_id(
            schema_version=data.get("schema_version", OBSERVATION_SCHEMA_VERSION),
            source_id=data["source_id"],
            frame_index=data["frame_index"],
            video_time_ms=data.get("video_time_ms"),
            roi_id=data.get("roi_id"),
            roi_coordinates=data.get("roi_coordinates"),
            roi_profile_version=data.get("roi_profile_version"),
            source=data["source"],
            kind=data["kind"],
            raw_value=data["raw_value"],
            normalized_value=data.get("normalized_value"),
            crop_hash=data.get("crop_hash"),
            extractor_version=data["extractor_version"],
            normalizer_version=data.get("normalizer_version"),
        )
        supplied = data.get("observation_id")
        if supplied is not None and supplied != derived:
            raise ValueError("observation_id does not match the deterministic identity payload")
        data["observation_id"] = derived
        return data

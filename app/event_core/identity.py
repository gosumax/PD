"""Stable, immutable identities for source evidence and processing ranges.

The models in this module describe where evidence came from.  They deliberately
exclude poker semantics, hand state, event identity, and deduplication policy.
Chunk fields are processing provenance only; a chunk never participates in a
source-frame ID.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal, Mapping, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


IDENTITY_SCHEMA_VERSION = "identity.v1"
SOURCE_IDENTITY_VERSION = "source.v1"
SESSION_IDENTITY_VERSION = "session.v1"
TABLE_IDENTITY_VERSION = "table.v1"
FRAME_IDENTITY_VERSION = "frame.v1"
CHUNK_IDENTITY_VERSION = "chunk.v1"
LIGHTWEIGHT_FINGERPRINT_VERSION = "sampled-sha256.v1"


NonNegativeDecimal = Annotated[Decimal, Field(ge=Decimal("0"), allow_inf_nan=False)]


class SourceKind(str, Enum):
    """Physical or logical kind of frame source."""

    VIDEO_FILE = "video_file"
    RECORDING = "recording"
    STREAM = "stream"
    SYNTHETIC = "synthetic"
    OTHER = "other"


class SessionKind(str, Enum):
    """Kind of logical ingest/processing session."""

    INGEST = "ingest"
    RECORDING = "recording"
    PROCESSING = "processing"


class VideoTimeBasis(str, Enum):
    """Provenance of a source-video timestamp."""

    DECODER_PTS = "decoder_pts"
    CFR_FRAME_RATE = "cfr_frame_rate"


def _canonical_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical_value(value.model_dump(mode="python"))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        text = format(value, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    if isinstance(value, Mapping):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    return value


def _derive_id(prefix: str, payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _canonical_value(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return f"{prefix}_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


def _require_non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_portable_key(value: str, *, field_name: str) -> str:
    key = _require_non_blank(value, field_name=field_name)
    if PureWindowsPath(key).is_absolute() or PurePosixPath(key).is_absolute():
        raise ValueError(f"{field_name} must not be an absolute filesystem path")
    return key


class FrameRate(BaseModel):
    """Exact rational frames-per-second value for CFR media."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    numerator: Annotated[int, Field(strict=True, gt=0)]
    denominator: Annotated[int, Field(strict=True, gt=0)] = 1

    @property
    def decimal(self) -> Decimal:
        return Decimal(self.numerator) / Decimal(self.denominator)


class FrameSize(BaseModel):
    """Intrinsic source-frame dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]


class FrameRegion(BaseModel):
    """Optional diagnostic table region; it is not canonical table identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: Annotated[int, Field(strict=True, ge=0)]
    y: Annotated[int, Field(strict=True, ge=0)]
    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]


def build_source_identity_id(
    *,
    stable_key: str,
    source_kind: SourceKind | str = SourceKind.VIDEO_FILE,
    source_identity_version: str = SOURCE_IDENTITY_VERSION,
    content_fingerprint: str | None = None,
    file_size_bytes: int | None = None,
    duration_ms: Decimal | int | str | None = None,
    frame_rate: FrameRate | Mapping[str, Any] | None = None,
    frame_size: FrameSize | Mapping[str, Any] | None = None,
) -> str:
    """Derive a source ID from portable, intrinsic or caller-owned metadata.

    A filename and local path are intentionally absent.  The explicit stable
    key is the primary collision boundary.  A sampled content fingerprint and
    intrinsic media metadata can strengthen it without mandatory full-file
    hashing.
    """

    key = _require_portable_key(stable_key, field_name="stable_key")
    version = _require_non_blank(source_identity_version, field_name="source_identity_version")
    fingerprint = None
    if content_fingerprint is not None:
        fingerprint = _require_non_blank(content_fingerprint, field_name="content_fingerprint")
    payload = {
        "content_fingerprint": fingerprint,
        "duration_ms": duration_ms,
        "file_size_bytes": file_size_bytes,
        "frame_rate": frame_rate,
        "frame_size": frame_size,
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "source_identity_version": version,
        "source_kind": source_kind,
        "stable_key": key,
    }
    return _derive_id("src", payload)


class SourceIdentity(BaseModel):
    """Portable identity of an original video, recording, or frame source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["identity.v1"] = IDENTITY_SCHEMA_VERSION
    source_identity_version: Annotated[str, Field(strict=True, min_length=1)] = SOURCE_IDENTITY_VERSION
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    source_kind: SourceKind = SourceKind.VIDEO_FILE
    stable_key: Annotated[str, Field(strict=True, min_length=1)]
    content_fingerprint: Annotated[str, Field(strict=True, min_length=1)] | None = None
    filename_hint: Annotated[str, Field(strict=True, min_length=1)] | None = None
    file_size_bytes: Annotated[int, Field(strict=True, ge=0)] | None = None
    duration_ms: NonNegativeDecimal | None = None
    frame_rate: FrameRate | None = None
    frame_size: FrameSize | None = None

    @field_validator("source_identity_version", "stable_key", "content_fingerprint", "filename_hint")
    @classmethod
    def _strings_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("stable_key")
    @classmethod
    def _stable_key_must_be_portable(cls, value: str) -> str:
        return _require_portable_key(value, field_name="stable_key")

    @field_validator("filename_hint")
    @classmethod
    def _filename_hint_must_not_be_a_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if PureWindowsPath(value).name != value or PurePosixPath(value).name != value:
            raise ValueError("filename_hint must be a filename, not a path")
        return value

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_id(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "stable_key" not in value:
            return value
        data = dict(value)
        derived = build_source_identity_id(
            stable_key=data["stable_key"],
            source_kind=data.get("source_kind", SourceKind.VIDEO_FILE),
            source_identity_version=data.get("source_identity_version", SOURCE_IDENTITY_VERSION),
            content_fingerprint=data.get("content_fingerprint"),
            file_size_bytes=data.get("file_size_bytes"),
            duration_ms=data.get("duration_ms"),
            frame_rate=data.get("frame_rate"),
            frame_size=data.get("frame_size"),
        )
        supplied = data.get("source_id")
        if supplied is not None and supplied != derived:
            raise ValueError("source_id does not match the deterministic identity payload")
        data["source_id"] = derived
        return data


def create_source_identity(
    *,
    stable_key: str,
    source_kind: SourceKind = SourceKind.VIDEO_FILE,
    source_identity_version: str = SOURCE_IDENTITY_VERSION,
    content_fingerprint: str | None = None,
    filename_hint: str | None = None,
    file_size_bytes: int | None = None,
    duration_ms: Decimal | int | str | None = None,
    frame_rate: FrameRate | None = None,
    frame_size: FrameSize | None = None,
) -> SourceIdentity:
    """Official constructor for portable source identity."""

    return SourceIdentity(
        stable_key=stable_key,
        source_kind=source_kind,
        source_identity_version=source_identity_version,
        content_fingerprint=content_fingerprint,
        filename_hint=filename_hint,
        file_size_bytes=file_size_bytes,
        duration_ms=duration_ms,
        frame_rate=frame_rate,
        frame_size=frame_size,
    )


def build_lightweight_content_fingerprint(
    path: str | Path,
    *,
    sample_size_bytes: int = 64 * 1024,
) -> str:
    """Hash fixed beginning/middle/end samples instead of an entire large file.

    The result is path-independent and includes file size and sample offsets.
    It is deliberately a lightweight collision-reduction signal, not a claim of
    whole-file cryptographic equality.
    """

    if isinstance(sample_size_bytes, bool) or not isinstance(sample_size_bytes, int) or sample_size_bytes <= 0:
        raise ValueError("sample_size_bytes must be a positive integer")
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    size = source_path.stat().st_size
    offsets = sorted(
        {
            0,
            max(0, (size - sample_size_bytes) // 2),
            max(0, size - sample_size_bytes),
        }
    )
    digest = hashlib.sha256()
    digest.update(f"{LIGHTWEIGHT_FINGERPRINT_VERSION}\0{size}\0{sample_size_bytes}\0".encode("ascii"))
    with source_path.open("rb") as stream:
        for offset in offsets:
            stream.seek(offset)
            block = stream.read(sample_size_bytes)
            digest.update(f"{offset}\0{len(block)}\0".encode("ascii"))
            digest.update(block)
    return f"{LIGHTWEIGHT_FINGERPRINT_VERSION}:{digest.hexdigest()}"


def create_source_identity_from_file(
    path: str | Path,
    *,
    stable_key: str,
    source_kind: SourceKind = SourceKind.VIDEO_FILE,
    source_identity_version: str = SOURCE_IDENTITY_VERSION,
    include_lightweight_fingerprint: bool = True,
    sample_size_bytes: int = 64 * 1024,
    duration_ms: Decimal | int | str | None = None,
    frame_rate: FrameRate | None = None,
    frame_size: FrameSize | None = None,
) -> SourceIdentity:
    """Create source identity from explicit ingest key plus cheap file metadata."""

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"source file not found: {source_path}")
    fingerprint = (
        build_lightweight_content_fingerprint(source_path, sample_size_bytes=sample_size_bytes)
        if include_lightweight_fingerprint
        else None
    )
    return create_source_identity(
        stable_key=stable_key,
        source_kind=source_kind,
        source_identity_version=source_identity_version,
        content_fingerprint=fingerprint,
        filename_hint=source_path.name,
        file_size_bytes=source_path.stat().st_size,
        duration_ms=duration_ms,
        frame_rate=frame_rate,
        frame_size=frame_size,
    )


def build_session_identity_id(
    *,
    source_id: str,
    stable_session_key: str,
    session_kind: SessionKind | str = SessionKind.PROCESSING,
    session_identity_version: str = SESSION_IDENTITY_VERSION,
    layout_profile: str | None = None,
    processing_context: str | None = None,
) -> str:
    key = _require_portable_key(stable_session_key, field_name="stable_session_key")
    return _derive_id(
        "ses",
        {
            "layout_profile": layout_profile,
            "processing_context": processing_context,
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "session_identity_version": _require_non_blank(
                session_identity_version,
                field_name="session_identity_version",
            ),
            "session_kind": session_kind,
            "source_id": source_id,
            "stable_session_key": key,
        },
    )


class SessionIdentity(BaseModel):
    """Logical ingest/processing session associated with one source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["identity.v1"] = IDENTITY_SCHEMA_VERSION
    session_identity_version: Annotated[str, Field(strict=True, min_length=1)] = SESSION_IDENTITY_VERSION
    session_id: Annotated[str, Field(pattern=r"^ses_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    stable_session_key: Annotated[str, Field(strict=True, min_length=1)]
    session_kind: SessionKind = SessionKind.PROCESSING
    layout_profile: Annotated[str, Field(strict=True, min_length=1)] | None = None
    processing_context: Annotated[str, Field(strict=True, min_length=1)] | None = None

    @field_validator(
        "session_identity_version",
        "stable_session_key",
        "layout_profile",
        "processing_context",
    )
    @classmethod
    def _strings_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("stable_session_key")
    @classmethod
    def _stable_session_key_must_be_portable(cls, value: str) -> str:
        return _require_portable_key(value, field_name="stable_session_key")

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_id(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not {"source_id", "stable_session_key"}.issubset(value):
            return value
        data = dict(value)
        derived = build_session_identity_id(
            source_id=data["source_id"],
            stable_session_key=data["stable_session_key"],
            session_kind=data.get("session_kind", SessionKind.PROCESSING),
            session_identity_version=data.get("session_identity_version", SESSION_IDENTITY_VERSION),
            layout_profile=data.get("layout_profile"),
            processing_context=data.get("processing_context"),
        )
        supplied = data.get("session_id")
        if supplied is not None and supplied != derived:
            raise ValueError("session_id does not match the deterministic identity payload")
        data["session_id"] = derived
        return data


def create_session_identity(
    source: SourceIdentity,
    *,
    stable_session_key: str,
    session_kind: SessionKind = SessionKind.PROCESSING,
    session_identity_version: str = SESSION_IDENTITY_VERSION,
    layout_profile: str | None = None,
    processing_context: str | None = None,
) -> SessionIdentity:
    """Official constructor for a logical source session."""

    return SessionIdentity(
        source_id=source.source_id,
        stable_session_key=stable_session_key,
        session_kind=session_kind,
        session_identity_version=session_identity_version,
        layout_profile=layout_profile,
        processing_context=processing_context,
    )


def build_table_identity_id(
    *,
    source_id: str,
    table_slot: int,
    layout_profile: str,
    session_id: str | None = None,
    table_identity_version: str = TABLE_IDENTITY_VERSION,
) -> str:
    return _derive_id(
        "tbl",
        {
            "layout_profile": _require_non_blank(layout_profile, field_name="layout_profile"),
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "session_id": session_id,
            "source_id": source_id,
            "table_identity_version": _require_non_blank(
                table_identity_version,
                field_name="table_identity_version",
            ),
            "table_slot": table_slot,
        },
    )


class TableIdentity(BaseModel):
    """Stable table slot inside a source/session and layout profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["identity.v1"] = IDENTITY_SCHEMA_VERSION
    table_identity_version: Annotated[str, Field(strict=True, min_length=1)] = TABLE_IDENTITY_VERSION
    table_id: Annotated[str, Field(pattern=r"^tbl_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    session_id: Annotated[str, Field(pattern=r"^ses_[0-9a-f]{64}$")] | None = None
    table_slot: Annotated[int, Field(strict=True, ge=0)]
    layout_profile: Annotated[str, Field(strict=True, min_length=1)]
    region: FrameRegion | None = None
    region_reference: Annotated[str, Field(strict=True, min_length=1)] | None = None

    @field_validator("table_identity_version", "layout_profile", "region_reference")
    @classmethod
    def _strings_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("value must not be blank")
        return value

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_id(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not {"source_id", "table_slot", "layout_profile"}.issubset(value):
            return value
        data = dict(value)
        derived = build_table_identity_id(
            source_id=data["source_id"],
            session_id=data.get("session_id"),
            table_slot=data["table_slot"],
            layout_profile=data["layout_profile"],
            table_identity_version=data.get("table_identity_version", TABLE_IDENTITY_VERSION),
        )
        supplied = data.get("table_id")
        if supplied is not None and supplied != derived:
            raise ValueError("table_id does not match the deterministic identity payload")
        data["table_id"] = derived
        return data


def create_table_identity(
    source: SourceIdentity,
    *,
    table_slot: int,
    layout_profile: str,
    session: SessionIdentity | None = None,
    table_identity_version: str = TABLE_IDENTITY_VERSION,
    region: FrameRegion | None = None,
    region_reference: str | None = None,
) -> TableIdentity:
    """Official table constructor, safe for future multiple table slots."""

    if session is not None and session.source_id != source.source_id:
        raise ValueError("session and table source_id values must match")
    return TableIdentity(
        source_id=source.source_id,
        session_id=session.session_id if session is not None else None,
        table_slot=table_slot,
        layout_profile=layout_profile,
        table_identity_version=table_identity_version,
        region=region,
        region_reference=region_reference,
    )


def create_single_table_identity(
    source: SourceIdentity,
    *,
    layout_profile: str,
    session: SessionIdentity | None = None,
    region: FrameRegion | None = None,
    region_reference: str | None = None,
) -> TableIdentity:
    """Single-table MVP adapter; slot zero is explicit rather than inferred."""

    return create_table_identity(
        source,
        session=session,
        table_slot=0,
        layout_profile=layout_profile,
        region=region,
        region_reference=region_reference,
    )


def build_chunk_identity_id(
    *,
    source_id: str,
    start_absolute_frame: int,
    end_absolute_frame_exclusive: int,
    overlap_before_frames: int = 0,
    overlap_after_frames: int = 0,
    chunk_identity_version: str = CHUNK_IDENTITY_VERSION,
) -> str:
    return _derive_id(
        "chk",
        {
            "chunk_identity_version": _require_non_blank(
                chunk_identity_version,
                field_name="chunk_identity_version",
            ),
            "end_absolute_frame_exclusive": end_absolute_frame_exclusive,
            "overlap_after_frames": overlap_after_frames,
            "overlap_before_frames": overlap_before_frames,
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "source_id": source_id,
            "start_absolute_frame": start_absolute_frame,
        },
    )


class ChunkIdentity(BaseModel):
    """Technical processing range with half-open absolute source boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["identity.v1"] = IDENTITY_SCHEMA_VERSION
    chunk_identity_version: Annotated[str, Field(strict=True, min_length=1)] = CHUNK_IDENTITY_VERSION
    chunk_id: Annotated[str, Field(pattern=r"^chk_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    chunk_ordinal: Annotated[int, Field(strict=True, ge=0)] | None = None
    start_absolute_frame: Annotated[int, Field(strict=True, ge=0)]
    end_absolute_frame_exclusive: Annotated[int, Field(strict=True, gt=0)]
    overlap_before_frames: Annotated[int, Field(strict=True, ge=0)] = 0
    overlap_after_frames: Annotated[int, Field(strict=True, ge=0)] = 0
    start_video_time_ms: NonNegativeDecimal | None = None
    end_video_time_ms_exclusive: NonNegativeDecimal | None = None
    overlap_before_ms: NonNegativeDecimal | None = None
    overlap_after_ms: NonNegativeDecimal | None = None

    @field_validator("chunk_identity_version")
    @classmethod
    def _version_must_not_be_blank(cls, value: str) -> str:
        return _require_non_blank(value, field_name="chunk_identity_version")

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_id(cls, value: Any) -> Any:
        required = {"source_id", "start_absolute_frame", "end_absolute_frame_exclusive"}
        if not isinstance(value, Mapping) or not required.issubset(value):
            return value
        data = dict(value)
        derived = build_chunk_identity_id(
            source_id=data["source_id"],
            start_absolute_frame=data["start_absolute_frame"],
            end_absolute_frame_exclusive=data["end_absolute_frame_exclusive"],
            overlap_before_frames=data.get("overlap_before_frames", 0),
            overlap_after_frames=data.get("overlap_after_frames", 0),
            chunk_identity_version=data.get("chunk_identity_version", CHUNK_IDENTITY_VERSION),
        )
        supplied = data.get("chunk_id")
        if supplied is not None and supplied != derived:
            raise ValueError("chunk_id does not match the deterministic identity payload")
        data["chunk_id"] = derived
        return data

    @model_validator(mode="after")
    def _ranges_must_be_consistent(self) -> "ChunkIdentity":
        if self.end_absolute_frame_exclusive <= self.start_absolute_frame:
            raise ValueError("end_absolute_frame_exclusive must be greater than start_absolute_frame")
        frame_count = self.end_absolute_frame_exclusive - self.start_absolute_frame
        if self.overlap_before_frames + self.overlap_after_frames > frame_count:
            raise ValueError("combined frame overlap must not exceed the chunk frame range")

        has_start_time = self.start_video_time_ms is not None
        has_end_time = self.end_video_time_ms_exclusive is not None
        if has_start_time != has_end_time:
            raise ValueError("chunk video time boundaries must be both present or both absent")
        if has_start_time and self.end_video_time_ms_exclusive <= self.start_video_time_ms:  # type: ignore[operator]
            raise ValueError("end_video_time_ms_exclusive must be greater than start_video_time_ms")

        overlap_times = (self.overlap_before_ms, self.overlap_after_ms)
        if any(value is not None for value in overlap_times) and not has_start_time:
            raise ValueError("time overlap requires chunk video time boundaries")
        if has_start_time:
            duration = self.end_video_time_ms_exclusive - self.start_video_time_ms  # type: ignore[operator]
            total_overlap = (self.overlap_before_ms or Decimal(0)) + (
                self.overlap_after_ms or Decimal(0)
            )
            if total_overlap > duration:
                raise ValueError("combined time overlap must not exceed the chunk time range")
        return self

    @property
    def primary_start_absolute_frame(self) -> int:
        return self.start_absolute_frame + self.overlap_before_frames

    @property
    def primary_end_absolute_frame_exclusive(self) -> int:
        return self.end_absolute_frame_exclusive - self.overlap_after_frames

    def contains_absolute_frame(self, absolute_frame_index: int) -> bool:
        return self.start_absolute_frame <= absolute_frame_index < self.end_absolute_frame_exclusive


def create_chunk_identity(
    source: SourceIdentity,
    *,
    start_absolute_frame: int,
    end_absolute_frame_exclusive: int,
    overlap_before_frames: int = 0,
    overlap_after_frames: int = 0,
    chunk_ordinal: int | None = None,
    start_video_time_ms: Decimal | int | str | None = None,
    end_video_time_ms_exclusive: Decimal | int | str | None = None,
    overlap_before_ms: Decimal | int | str | None = None,
    overlap_after_ms: Decimal | int | str | None = None,
    chunk_identity_version: str = CHUNK_IDENTITY_VERSION,
) -> ChunkIdentity:
    """Official constructor for a technical half-open processing range."""

    return ChunkIdentity(
        source_id=source.source_id,
        chunk_identity_version=chunk_identity_version,
        chunk_ordinal=chunk_ordinal,
        start_absolute_frame=start_absolute_frame,
        end_absolute_frame_exclusive=end_absolute_frame_exclusive,
        overlap_before_frames=overlap_before_frames,
        overlap_after_frames=overlap_after_frames,
        start_video_time_ms=start_video_time_ms,
        end_video_time_ms_exclusive=end_video_time_ms_exclusive,
        overlap_before_ms=overlap_before_ms,
        overlap_after_ms=overlap_after_ms,
    )


def build_frame_identity_id(
    *,
    source_id: str,
    absolute_frame_index: int,
    frame_identity_version: str = FRAME_IDENTITY_VERSION,
) -> str:
    """Derive source-moment identity without sampled or chunk-local context."""

    return _derive_id(
        "frm",
        {
            "absolute_frame_index": absolute_frame_index,
            "frame_identity_version": _require_non_blank(
                frame_identity_version,
                field_name="frame_identity_version",
            ),
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "source_id": source_id,
        },
    )


class FrameIdentity(BaseModel):
    """One absolute frame/moment in the original source.

    ``sampled_ordinal`` and ``chunk_local_ordinal`` are zero-based processing
    provenance.  Neither participates in ``frame_id``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["identity.v1"] = IDENTITY_SCHEMA_VERSION
    frame_identity_version: Annotated[str, Field(strict=True, min_length=1)] = FRAME_IDENTITY_VERSION
    frame_id: Annotated[str, Field(pattern=r"^frm_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    table_id: Annotated[str, Field(pattern=r"^tbl_[0-9a-f]{64}$")] | None = None
    absolute_frame_index: Annotated[int, Field(strict=True, ge=0)]
    video_time_ms: NonNegativeDecimal | None = None
    video_time_basis: VideoTimeBasis | None = None
    sampled_ordinal: Annotated[int, Field(strict=True, ge=0)] | None = None
    chunk_id: Annotated[str, Field(pattern=r"^chk_[0-9a-f]{64}$")] | None = None
    chunk_local_ordinal: Annotated[int, Field(strict=True, ge=0)] | None = None

    @field_validator("frame_identity_version")
    @classmethod
    def _version_must_not_be_blank(cls, value: str) -> str:
        return _require_non_blank(value, field_name="frame_identity_version")

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_id(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not {"source_id", "absolute_frame_index"}.issubset(value):
            return value
        data = dict(value)
        derived = build_frame_identity_id(
            source_id=data["source_id"],
            absolute_frame_index=data["absolute_frame_index"],
            frame_identity_version=data.get("frame_identity_version", FRAME_IDENTITY_VERSION),
        )
        supplied = data.get("frame_id")
        if supplied is not None and supplied != derived:
            raise ValueError("frame_id does not match the deterministic identity payload")
        data["frame_id"] = derived
        return data

    @model_validator(mode="after")
    def _provenance_must_be_consistent(self) -> "FrameIdentity":
        if (self.video_time_ms is None) != (self.video_time_basis is None):
            raise ValueError("video_time_ms and video_time_basis must be both present or both absent")
        if (self.chunk_id is None) != (self.chunk_local_ordinal is None):
            raise ValueError("chunk_id and chunk_local_ordinal must be both present or both absent")
        return self

    @property
    def source_moment_key(self) -> tuple[str, int]:
        return (self.source_id, self.absolute_frame_index)


def create_frame_identity(
    source: SourceIdentity,
    *,
    absolute_frame_index: int,
    table: TableIdentity | None = None,
    decoder_timestamp_ms: Decimal | int | str | None = None,
    cfr_frame_rate: FrameRate | None = None,
    sampled_ordinal: int | None = None,
    chunk: ChunkIdentity | None = None,
    chunk_local_ordinal: int | None = None,
    frame_identity_version: str = FRAME_IDENTITY_VERSION,
) -> FrameIdentity:
    """Create a frame identity from an explicit absolute source-frame index.

    A decoder timestamp is the source of truth when supplied.  Frame/FPS time
    is only available through the explicitly named CFR fallback.  No sampled or
    chunk-local ordinal is ever promoted to an absolute frame.
    """

    if table is not None and table.source_id != source.source_id:
        raise ValueError("table and frame source_id values must match")
    if chunk is not None and chunk.source_id != source.source_id:
        raise ValueError("chunk and frame source_id values must match")
    if decoder_timestamp_ms is not None and cfr_frame_rate is not None:
        raise ValueError("use decoder_timestamp_ms or cfr_frame_rate, not both")
    if chunk is None and chunk_local_ordinal is not None:
        raise ValueError("chunk_local_ordinal requires chunk")
    if chunk is not None and chunk_local_ordinal is None:
        raise ValueError("chunk requires explicit zero-based chunk_local_ordinal")
    if chunk is not None and not chunk.contains_absolute_frame(absolute_frame_index):
        raise ValueError("absolute_frame_index is outside the chunk range")

    video_time_ms: Decimal | int | str | None = None
    time_basis: VideoTimeBasis | None = None
    if decoder_timestamp_ms is not None:
        video_time_ms = decoder_timestamp_ms
        time_basis = VideoTimeBasis.DECODER_PTS
    elif cfr_frame_rate is not None:
        video_time_ms = (
            Decimal(absolute_frame_index)
            * Decimal(1000)
            * Decimal(cfr_frame_rate.denominator)
            / Decimal(cfr_frame_rate.numerator)
        )
        time_basis = VideoTimeBasis.CFR_FRAME_RATE

    return FrameIdentity(
        source_id=source.source_id,
        table_id=table.table_id if table is not None else None,
        absolute_frame_index=absolute_frame_index,
        video_time_ms=video_time_ms,
        video_time_basis=time_basis,
        sampled_ordinal=sampled_ordinal,
        chunk_id=chunk.chunk_id if chunk is not None else None,
        chunk_local_ordinal=chunk_local_ordinal,
        frame_identity_version=frame_identity_version,
    )


def adapt_extracted_keyframe_identity(
    source: SourceIdentity,
    *,
    source_frame_index: int,
    local_index_one_based: int,
    table: TableIdentity | None = None,
    chunk: ChunkIdentity | None = None,
    decoder_timestamp_ms: Decimal | int | str | None = None,
    cfr_frame_rate: FrameRate | None = None,
) -> FrameIdentity:
    """Map current extractor metadata to the unambiguous frame contract.

    The parallel runner emits ``source_frame_index`` as a zero-based absolute
    decoder position and ``local_index`` as a one-based sampled position inside
    a chunk.  Both are required under names that expose their semantics; this
    adapter never derives the absolute frame from the local sampled index.
    """

    if (
        isinstance(local_index_one_based, bool)
        or not isinstance(local_index_one_based, int)
        or local_index_one_based <= 0
    ):
        raise ValueError("local_index_one_based must be a positive integer")
    zero_based_ordinal = local_index_one_based - 1
    return create_frame_identity(
        source,
        table=table,
        chunk=chunk,
        absolute_frame_index=source_frame_index,
        decoder_timestamp_ms=decoder_timestamp_ms,
        cfr_frame_rate=cfr_frame_rate,
        sampled_ordinal=zero_based_ordinal,
        chunk_local_ordinal=zero_based_ordinal if chunk is not None else None,
    )


def normalize_source_moments(frames: Sequence[FrameIdentity]) -> frozenset[tuple[str, int]]:
    """Drop processing context and retain only absolute source moments."""

    return frozenset(frame.source_moment_key for frame in frames)


__all__ = [
    "CHUNK_IDENTITY_VERSION",
    "FRAME_IDENTITY_VERSION",
    "IDENTITY_SCHEMA_VERSION",
    "LIGHTWEIGHT_FINGERPRINT_VERSION",
    "SESSION_IDENTITY_VERSION",
    "SOURCE_IDENTITY_VERSION",
    "TABLE_IDENTITY_VERSION",
    "ChunkIdentity",
    "FrameIdentity",
    "FrameRate",
    "FrameRegion",
    "FrameSize",
    "SessionIdentity",
    "SessionKind",
    "SourceIdentity",
    "SourceKind",
    "TableIdentity",
    "VideoTimeBasis",
    "adapt_extracted_keyframe_identity",
    "build_chunk_identity_id",
    "build_frame_identity_id",
    "build_lightweight_content_fingerprint",
    "build_session_identity_id",
    "build_source_identity_id",
    "build_table_identity_id",
    "create_chunk_identity",
    "create_frame_identity",
    "create_session_identity",
    "create_single_table_identity",
    "create_source_identity",
    "create_source_identity_from_file",
    "create_table_identity",
    "normalize_source_moments",
]

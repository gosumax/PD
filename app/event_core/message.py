"""Immutable dealer-chat message occurrence identity.

This layer groups source observations that show one visual chat-message
occurrence.  It does not parse poker actions, assign hands, or deduplicate
poker events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import re
from typing import Annotated, Any, Literal, Mapping, Sequence
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .identity import FRAME_IDENTITY_VERSION, build_frame_identity_id
from .observation import Observation, ObservationKind


MESSAGE_SCHEMA_VERSION = "message.v1"
MESSAGE_OBSERVATION_VERSION = "message-observation.v1"
MESSAGE_OCCURRENCE_VERSION = "message-occurrence.v1"

_TIMESTAMP_PREFIX_RE = re.compile(
    r"^\s*\[?(?P<hour>\d{1,3})[:°](?P<minute>\d{2})\]?\s*",
    re.IGNORECASE,
)

MessageObservationRef = Annotated[str, Field(pattern=r"^msgobs_[0-9a-f]{64}$")]
SourceObservationRef = Annotated[str, Field(pattern=r"^obs_[0-9a-f]{64}$")]


def _canonical_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical_value(value.model_dump(mode="python"))
    if isinstance(value, Enum):
        return value.value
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


def _non_blank(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def normalize_message_text(value: str) -> str:
    """Apply cheap structural Unicode/whitespace normalization only."""

    if not isinstance(value, str):
        raise TypeError("message text must be a string")
    normalized = unicodedata.normalize("NFKC", value).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def message_match_key(value: str) -> str:
    """Return a comparison key without applying poker-specific correction."""

    return normalize_message_text(value).casefold().replace("ё", "е")


def extract_chat_timestamp(value: str) -> str | None:
    """Extract the legacy-compatible leading structural timestamp, if present."""

    match = _TIMESTAMP_PREFIX_RE.match(str(value or "").replace("В°", ":").replace("в°", ":"))
    if match is None:
        return None
    return f"{match.group('hour')}:{match.group('minute')}"


class MessagePosition(BaseModel):
    """Optional message-level positional evidence actually supplied upstream."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    block_id: Annotated[str, Field(strict=True, min_length=1)] | None = None
    block_order: Annotated[int, Field(strict=True, ge=0)] | None = None
    line_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    message_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    y_coordinate: Annotated[int, Field(strict=True, ge=0)] | None = None

    @field_validator("block_id")
    @classmethod
    def _block_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("block_id must not be blank")
        return value

    @model_validator(mode="after")
    def _at_least_one_anchor_is_required(self) -> "MessagePosition":
        if all(
            value is None
            for value in (
                self.block_id,
                self.block_order,
                self.line_index,
                self.message_index,
                self.y_coordinate,
            )
        ):
            raise ValueError("message position requires at least one positional anchor")
        return self


class MessageLineRole(str, Enum):
    """Structural role of one factual OCR line part in reconstruction."""

    HEAD = "head"
    CONTINUATION = "continuation"


class MessageVisibilityState(str, Enum):
    """Evidence-only viewport state; never a poker replay conclusion."""

    OBSERVED = "observed_in_current_frame"
    CONTINUED = "continued_visibility"
    ABSENT = "absent_after_previous_visibility"
    REAPPEARED = "reappeared_after_absence"
    UNKNOWN = "unknown"


class MessageBoundingBox(BaseModel):
    """Known block-level visual bounds in runtime frame coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x1: Annotated[int, Field(strict=True, ge=0)]
    y1: Annotated[int, Field(strict=True, ge=0)]
    x2: Annotated[int, Field(strict=True, ge=1)]
    y2: Annotated[int, Field(strict=True, ge=1)]
    top: Annotated[int, Field(strict=True, ge=0)]
    bottom: Annotated[int, Field(strict=True, ge=1)]
    center_y: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def _coordinates_must_be_consistent(self) -> "MessageBoundingBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("message bbox must have positive width and height")
        if self.top != self.y1 or self.bottom != self.y2:
            raise ValueError("message bbox top/bottom must match y1/y2")
        if self.center_y != (self.y1 + self.y2) / 2.0:
            raise ValueError("message bbox center_y must be derived from y1/y2")
        return self


class MessageSourceLine(BaseModel):
    """Reference to an actually observed ordered line and its used text part."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_line_index: Annotated[int, Field(strict=True, ge=0)]
    source_frame_index: Annotated[int, Field(strict=True, ge=0)]
    block_id: Annotated[str, Field(strict=True, min_length=1)]
    block_order: Annotated[int, Field(strict=True, ge=0)]
    block_line_index: Annotated[int, Field(strict=True, ge=0)]
    chunk_index: Annotated[int, Field(strict=True, ge=0)]
    role: MessageLineRole
    raw_text: Annotated[str, Field(strict=True, min_length=1)]
    raw_text_part: Annotated[str, Field(strict=True, min_length=1)]
    normalized_line_text: Annotated[str, Field(strict=True, min_length=1)]
    reconstruction_line_text: Annotated[str, Field(strict=True, min_length=1)]
    text_part: Annotated[str, Field(strict=True, min_length=1)]
    observed_in_current_frame: bool
    block_bbox: MessageBoundingBox | None = None

    @field_validator(
        "block_id",
        "raw_text",
        "raw_text_part",
        "normalized_line_text",
        "reconstruction_line_text",
        "text_part",
    )
    @classmethod
    def _source_strings_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source-line strings must not be blank")
        return value


class MessageReconstructionLineage(BaseModel):
    """Serializable message-to-lines reconstruction record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["message-reconstruction-evidence.v1"] = (
        "message-reconstruction-evidence.v1"
    )
    source_id: Annotated[str, Field(strict=True, min_length=1)]
    table_id: Annotated[str, Field(strict=True, min_length=1)] | None = None
    operation: Annotated[str, Field(strict=True, min_length=1)]
    source_block_refs: tuple[Annotated[str, Field(strict=True, min_length=1)], ...]
    ordered_source_lines: tuple[MessageSourceLine, ...]
    source_line_count: Annotated[int, Field(strict=True, ge=1)]
    head_source_line_indices: tuple[Annotated[int, Field(strict=True, ge=0)], ...]
    continuation_source_line_indices: tuple[
        Annotated[int, Field(strict=True, ge=0)], ...
    ] = ()
    timestamp_source_line_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    raw_text_parts: tuple[Annotated[str, Field(strict=True, min_length=1)], ...]
    reconstruction_text_parts: tuple[
        Annotated[str, Field(strict=True, min_length=1)], ...
    ]
    reconstructed_text: Annotated[str, Field(strict=True, min_length=1)]
    normalized_text: Annotated[str, Field(strict=True, min_length=1)]
    bbox: MessageBoundingBox | None = None

    @model_validator(mode="after")
    def _lineage_must_match_its_source_lines(self) -> "MessageReconstructionLineage":
        physical_indices = tuple(
            dict.fromkeys(line.source_line_index for line in self.ordered_source_lines)
        )
        if self.source_line_count != len(physical_indices):
            raise ValueError("source_line_count must count unique physical source lines")
        if not self.ordered_source_lines or not self.head_source_line_indices:
            raise ValueError("reconstruction lineage requires source and head lines")
        known_indices = set(physical_indices)
        if not set(self.head_source_line_indices).issubset(known_indices):
            raise ValueError("head line indices must reference ordered source lines")
        if not set(self.continuation_source_line_indices).issubset(known_indices):
            raise ValueError("continuation indices must reference ordered source lines")
        if (
            self.timestamp_source_line_index is not None
            and self.timestamp_source_line_index not in known_indices
        ):
            raise ValueError("timestamp source must reference an ordered source line")
        actual_blocks = tuple(
            dict.fromkeys(line.block_id for line in self.ordered_source_lines)
        )
        if self.source_block_refs != actual_blocks:
            raise ValueError("source_block_refs must preserve first-seen source order")
        if len(self.raw_text_parts) != len(self.ordered_source_lines):
            raise ValueError("raw_text_parts must map one-to-one to used line parts")
        if len(self.reconstruction_text_parts) != len(self.ordered_source_lines):
            raise ValueError(
                "reconstruction_text_parts must map one-to-one to used line parts"
            )
        if normalize_message_text(
            " ".join(self.reconstruction_text_parts)
        ) != normalize_message_text(self.reconstructed_text):
            raise ValueError("reconstruction parts must reconstruct reconstructed_text")
        if normalize_message_text(self.reconstructed_text) != self.normalized_text:
            raise ValueError("normalized_text must match reconstructed_text")
        return self


class MessageVisibilityEvidence(BaseModel):
    """Known frame-to-frame visual evidence for one reconstructed message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: MessageVisibilityState
    observed_in_current_frame: bool
    previous_frame_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    last_visible_frame_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    gap_start_frame_index: Annotated[int, Field(strict=True, ge=0)] | None = None
    possible_viewport_change: bool | None = None

    @model_validator(mode="after")
    def _state_must_match_available_evidence(self) -> "MessageVisibilityEvidence":
        if self.state is MessageVisibilityState.UNKNOWN and self.observed_in_current_frame:
            raise ValueError("unknown visibility cannot claim a current observation")
        if self.state is MessageVisibilityState.ABSENT and self.observed_in_current_frame:
            raise ValueError("absent visibility cannot claim a current observation")
        if self.state is MessageVisibilityState.CONTINUED and self.previous_frame_index is None:
            raise ValueError("continued visibility requires a previous frame")
        if self.state is MessageVisibilityState.REAPPEARED:
            if not self.observed_in_current_frame:
                raise ValueError("reappearance requires a current observation")
            if self.gap_start_frame_index is None or self.last_visible_frame_index is None:
                raise ValueError("reappearance requires explicit visibility-gap evidence")
        return self


def build_message_observation_id(
    *,
    observation_ref: str,
    frame_id: str,
    normalized_text: str,
    raw_text_lines: Sequence[str],
    chat_timestamp: str | None,
    position: MessagePosition | Mapping[str, Any] | None,
    lineage_key: str | None = None,
    message_observation_version: str = MESSAGE_OBSERVATION_VERSION,
) -> str:
    return _derive_id(
        "msgobs",
        {
            "chat_timestamp": chat_timestamp,
            "frame_id": frame_id,
            "lineage_key": lineage_key,
            "message_observation_version": _non_blank(
                message_observation_version,
                field_name="message_observation_version",
            ),
            "normalized_text": normalize_message_text(normalized_text),
            "observation_ref": observation_ref,
            "position": position,
            "raw_text_lines": tuple(raw_text_lines),
            "schema_version": MESSAGE_SCHEMA_VERSION,
        },
    )


class MessageObservation(BaseModel):
    """One reconstructed dealer-chat message seen on one absolute source frame.

    The nested Observation remains the immutable raw evidence.  This wrapper
    adds only message-level structural provenance that Observation v1 lacks.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["message.v1"] = MESSAGE_SCHEMA_VERSION
    message_observation_version: Annotated[str, Field(strict=True, min_length=1)] = (
        MESSAGE_OBSERVATION_VERSION
    )
    message_observation_id: MessageObservationRef
    observation: Observation
    frame_id: Annotated[str, Field(pattern=r"^frm_[0-9a-f]{64}$")]
    normalized_text: Annotated[str, Field(strict=True, min_length=1)]
    raw_text_lines: tuple[Annotated[str, Field(strict=True, min_length=1)], ...]
    chat_timestamp: Annotated[str, Field(strict=True, min_length=1)] | None = None
    starts_new_message: bool = False
    position: MessagePosition | None = None
    lineage_key: Annotated[str, Field(strict=True, min_length=1)] | None = None
    reconstruction_mode: Annotated[str, Field(strict=True, min_length=1)] | None = None
    # Additive evidence stays outside the message-observation.v1 ID payload so
    # enrichment cannot silently migrate already-issued deterministic IDs.
    reconstruction_lineage: MessageReconstructionLineage | None = None
    visibility: MessageVisibilityEvidence | None = None
    visibility_break_before: bool = False

    @field_validator(
        "message_observation_version",
        "normalized_text",
        "chat_timestamp",
        "lineage_key",
        "reconstruction_mode",
    )
    @classmethod
    def _strings_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("raw_text_lines")
    @classmethod
    def _raw_lines_must_not_be_empty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or any(not line.strip() for line in value):
            raise ValueError("raw_text_lines must contain non-blank evidence")
        return value

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_identity(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "observation" not in value:
            return value
        data = dict(value)
        observation = (
            data["observation"]
            if isinstance(data["observation"], Observation)
            else Observation.model_validate(data["observation"])
        )
        raw_value = observation.raw_value
        if not isinstance(raw_value, str):
            return data

        frame_id = data.get("frame_id") or build_frame_identity_id(
            source_id=observation.source_id,
            absolute_frame_index=observation.frame_index,
            frame_identity_version=FRAME_IDENTITY_VERSION,
        )
        normalized_value = observation.normalized_value
        default_normalized = normalized_value if isinstance(normalized_value, str) else raw_value
        normalized_text = data.get("normalized_text") or normalize_message_text(default_normalized)
        raw_text_lines = data.get("raw_text_lines")
        if raw_text_lines is None:
            raw_text_lines = tuple(line for line in raw_value.splitlines() if line.strip()) or (raw_value,)
        chat_timestamp = data.get("chat_timestamp")
        if chat_timestamp is None:
            chat_timestamp = extract_chat_timestamp(str(normalized_text))
        if "starts_new_message" not in data:
            data["starts_new_message"] = chat_timestamp is not None

        derived = build_message_observation_id(
            observation_ref=observation.observation_id,
            frame_id=frame_id,
            normalized_text=normalized_text,
            raw_text_lines=raw_text_lines,
            chat_timestamp=chat_timestamp,
            position=data.get("position"),
            lineage_key=data.get("lineage_key"),
            message_observation_version=data.get(
                "message_observation_version",
                MESSAGE_OBSERVATION_VERSION,
            ),
        )
        supplied = data.get("message_observation_id")
        if supplied is not None and supplied != derived:
            raise ValueError(
                "message_observation_id does not match the deterministic identity payload"
            )
        data.update(
            {
                "chat_timestamp": chat_timestamp,
                "frame_id": frame_id,
                "message_observation_id": derived,
                "normalized_text": normalized_text,
                "observation": observation,
                "raw_text_lines": tuple(raw_text_lines),
            }
        )
        return data

    @model_validator(mode="after")
    def _evidence_must_be_textual_and_consistent(self) -> "MessageObservation":
        if self.observation.kind is not ObservationKind.TEXT:
            raise ValueError("MessageObservation requires a text Observation")
        if not isinstance(self.observation.raw_value, str):
            raise ValueError("MessageObservation requires string raw evidence")
        expected_frame_id = build_frame_identity_id(
            source_id=self.observation.source_id,
            absolute_frame_index=self.observation.frame_index,
        )
        if self.frame_id != expected_frame_id:
            raise ValueError("frame_id does not match the source Observation frame")
        return self

    @property
    def source_id(self) -> str:
        return self.observation.source_id

    @property
    def table_id(self) -> str | None:
        return self.observation.table_id

    @property
    def absolute_frame_index(self) -> int:
        return self.observation.frame_index

    @property
    def video_time_ms(self) -> int | None:
        return self.observation.video_time_ms

    @property
    def raw_text(self) -> str:
        return "\n".join(self.raw_text_lines)


def create_message_observation(
    observation: Observation,
    *,
    raw_text_lines: Sequence[str] | None = None,
    normalized_text: str | None = None,
    chat_timestamp: str | None = None,
    starts_new_message: bool | None = None,
    position: MessagePosition | None = None,
    lineage_key: str | None = None,
    reconstruction_mode: str | None = None,
    reconstruction_lineage: MessageReconstructionLineage | None = None,
    visibility: MessageVisibilityEvidence | None = None,
    visibility_break_before: bool = False,
) -> MessageObservation:
    """Create message-level structural evidence from an immutable Observation."""

    payload: dict[str, Any] = {
        "observation": observation,
        "position": position,
        "lineage_key": lineage_key,
        "reconstruction_mode": reconstruction_mode,
        "reconstruction_lineage": reconstruction_lineage,
        "visibility": visibility,
        "visibility_break_before": visibility_break_before,
    }
    if raw_text_lines is not None:
        payload["raw_text_lines"] = tuple(raw_text_lines)
    if normalized_text is not None:
        payload["normalized_text"] = normalized_text
    if chat_timestamp is not None:
        payload["chat_timestamp"] = chat_timestamp
    if starts_new_message is not None:
        payload["starts_new_message"] = starts_new_message
    return MessageObservation(**payload)


class OccurrenceStatus(str, Enum):
    """Minimal visual relationship, intentionally not a poker conclusion."""

    FRESH = "fresh_occurrence"
    CONTINUED = "continued_visibility"
    REPLAY_CANDIDATE = "replay_candidate"


def build_message_occurrence_id(
    *,
    source_id: str,
    table_id: str | None,
    normalized_text: str,
    observation_refs: Sequence[str],
    message_occurrence_version: str = MESSAGE_OCCURRENCE_VERSION,
) -> str:
    if not observation_refs:
        raise ValueError("observation_refs must not be empty")
    return _derive_id(
        "msgocc",
        {
            "message_occurrence_version": _non_blank(
                message_occurrence_version,
                field_name="message_occurrence_version",
            ),
            "normalized_text": normalize_message_text(normalized_text),
            "observation_refs": tuple(observation_refs),
            "schema_version": MESSAGE_SCHEMA_VERSION,
            "source_id": source_id,
            "table_id": table_id,
        },
    )


class MessageOccurrence(BaseModel):
    """Immutable visual dealer-chat occurrence assembled from observations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["message.v1"] = MESSAGE_SCHEMA_VERSION
    message_occurrence_version: Annotated[str, Field(strict=True, min_length=1)] = (
        MESSAGE_OCCURRENCE_VERSION
    )
    message_occurrence_id: Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")]
    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    table_id: Annotated[str, Field(pattern=r"^tbl_[0-9a-f]{64}$")] | None = None
    first_frame_id: Annotated[str, Field(pattern=r"^frm_[0-9a-f]{64}$")]
    last_frame_id: Annotated[str, Field(pattern=r"^frm_[0-9a-f]{64}$")]
    first_absolute_frame_index: Annotated[int, Field(strict=True, ge=0)]
    last_absolute_frame_index: Annotated[int, Field(strict=True, ge=0)]
    first_video_time_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    last_video_time_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    normalized_text: Annotated[str, Field(strict=True, min_length=1)]
    raw_text_variants: tuple[Annotated[str, Field(strict=True, min_length=1)], ...]
    raw_text_line_variants: tuple[tuple[Annotated[str, Field(strict=True, min_length=1)], ...], ...]
    observation_refs: tuple[MessageObservationRef, ...]
    source_observation_refs: tuple[SourceObservationRef, ...]
    chat_timestamps: tuple[Annotated[str, Field(strict=True, min_length=1)], ...] = ()
    positions: tuple[MessagePosition, ...] = ()
    lineage_keys: tuple[Annotated[str, Field(strict=True, min_length=1)], ...] = ()
    status: OccurrenceStatus
    replay_candidate_of: Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")] | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_identity(cls, value: Any) -> Any:
        required = {"source_id", "normalized_text", "observation_refs"}
        if not isinstance(value, Mapping) or not required.issubset(value):
            return value
        data = dict(value)
        derived = build_message_occurrence_id(
            source_id=data["source_id"],
            table_id=data.get("table_id"),
            normalized_text=data["normalized_text"],
            observation_refs=data["observation_refs"],
            message_occurrence_version=data.get(
                "message_occurrence_version",
                MESSAGE_OCCURRENCE_VERSION,
            ),
        )
        supplied = data.get("message_occurrence_id")
        if supplied is not None and supplied != derived:
            raise ValueError(
                "message_occurrence_id does not match the deterministic identity payload"
            )
        data["message_occurrence_id"] = derived
        return data

    @model_validator(mode="after")
    def _bounds_and_relationship_must_be_consistent(self) -> "MessageOccurrence":
        if self.last_absolute_frame_index < self.first_absolute_frame_index:
            raise ValueError("last absolute frame must not precede first absolute frame")
        if (
            self.first_video_time_ms is not None
            and self.last_video_time_ms is not None
            and self.last_video_time_ms < self.first_video_time_ms
        ):
            raise ValueError("last video time must not precede first video time")
        if not self.raw_text_variants or not self.raw_text_line_variants:
            raise ValueError("message occurrence must preserve raw evidence variants")
        if not self.observation_refs or not self.source_observation_refs:
            raise ValueError("message occurrence must reference source evidence")
        if self.status is OccurrenceStatus.REPLAY_CANDIDATE:
            if self.replay_candidate_of is None:
                raise ValueError("replay_candidate status requires replay_candidate_of")
        elif self.replay_candidate_of is not None:
            raise ValueError("replay_candidate_of is only valid for replay candidates")
        if self.replay_candidate_of == self.message_occurrence_id:
            raise ValueError("message occurrence cannot replay itself")
        return self


@dataclass
class _OccurrenceGroup:
    observations: list[MessageObservation] = field(default_factory=list)

    @property
    def first(self) -> MessageObservation:
        return self.observations[0]

    @property
    def last(self) -> MessageObservation:
        return self.observations[-1]

    @property
    def match_key(self) -> str:
        return message_match_key(self.first.normalized_text)


def _unique_in_order(values: Sequence[Any], *, key: Any = None) -> tuple[Any, ...]:
    seen: set[Any] = set()
    out: list[Any] = []
    key_fn = key or (lambda value: value)
    for value in values:
        marker = key_fn(value)
        if marker in seen:
            continue
        seen.add(marker)
        out.append(value)
    return tuple(out)


class MessageOccurrenceBuilder:
    """Deterministic, stream-scoped visual continuity builder."""

    def __init__(
        self,
        *,
        source_id: str,
        table_id: str | None,
        max_continuity_frame_gap: int = 2,
        max_continuity_time_ms: int = 2_000,
        replay_candidate_frame_window: int = 300,
    ) -> None:
        self.source_id = _non_blank(source_id, field_name="source_id")
        self.table_id = (
            _non_blank(table_id, field_name="table_id")
            if table_id is not None
            else None
        )
        if not isinstance(max_continuity_frame_gap, int) or isinstance(
            max_continuity_frame_gap, bool
        ) or max_continuity_frame_gap < 0:
            raise ValueError("max_continuity_frame_gap must be a non-negative integer")
        if not isinstance(max_continuity_time_ms, int) or isinstance(
            max_continuity_time_ms, bool
        ) or max_continuity_time_ms < 0:
            raise ValueError("max_continuity_time_ms must be a non-negative integer")
        if (
            not isinstance(replay_candidate_frame_window, int)
            or isinstance(replay_candidate_frame_window, bool)
            or replay_candidate_frame_window <= max_continuity_frame_gap
        ):
            raise ValueError(
                "replay_candidate_frame_window must exceed the continuity frame gap"
            )
        self.max_continuity_frame_gap = int(max_continuity_frame_gap)
        self.max_continuity_time_ms = int(max_continuity_time_ms)
        self.replay_candidate_frame_window = int(replay_candidate_frame_window)

    def build(
        self,
        observations: Sequence[MessageObservation],
    ) -> tuple[MessageOccurrence, ...]:
        """Group ordered observations without mutating or discarding evidence."""

        rows = list(observations)
        if not rows:
            return ()

        groups: list[_OccurrenceGroup] = []
        groups_by_match_key: dict[str, list[_OccurrenceGroup]] = {}
        seen_observation_ids: set[str] = set()
        last_frame_index = -1

        for observation in rows:
            if not isinstance(observation, MessageObservation):
                raise TypeError("builder input must contain MessageObservation objects")
            self._validate_stream_ownership(observation)
            if observation.absolute_frame_index < last_frame_index:
                raise ValueError("message observations must be ordered by absolute source frame")
            last_frame_index = observation.absolute_frame_index

            # Identical source evidence repeated by overlapping chunks is one
            # processing copy, not a second visual observation.
            if observation.message_observation_id in seen_observation_ids:
                continue
            seen_observation_ids.add(observation.message_observation_id)

            match_key = message_match_key(observation.normalized_text)
            target: _OccurrenceGroup | None = None
            for candidate in reversed(groups_by_match_key.get(match_key, [])):
                frame_gap = observation.absolute_frame_index - candidate.last.absolute_frame_index
                if frame_gap > self.max_continuity_frame_gap:
                    break
                if self._can_continue(candidate.last, observation):
                    target = candidate
                    break

            if target is None:
                target = _OccurrenceGroup(observations=[observation])
                groups.append(target)
                groups_by_match_key.setdefault(match_key, []).append(target)
            else:
                target.observations.append(observation)

        occurrence_ids = [self._group_occurrence_id(group) for group in groups]
        occurrences: list[MessageOccurrence] = []
        previous_by_match_key: dict[str, list[int]] = {}

        for index, group in enumerate(groups):
            replay_index = self._find_replay_candidate(
                group,
                groups=groups,
                previous_indices=previous_by_match_key.get(group.match_key, []),
            )
            replay_of = occurrence_ids[replay_index] if replay_index is not None else None
            if replay_of is not None:
                status = OccurrenceStatus.REPLAY_CANDIDATE
            elif len(group.observations) > 1:
                status = OccurrenceStatus.CONTINUED
            else:
                status = OccurrenceStatus.FRESH
            occurrences.append(
                self._materialize_occurrence(
                    group,
                    status=status,
                    replay_candidate_of=replay_of,
                )
            )
            previous_by_match_key.setdefault(group.match_key, []).append(index)

        return tuple(occurrences)

    def _validate_stream_ownership(self, observation: MessageObservation) -> None:
        if observation.source_id != self.source_id:
            raise ValueError("message observation belongs to another source")
        if observation.table_id != self.table_id:
            raise ValueError("message observation belongs to another table")

    def _can_continue(
        self,
        previous: MessageObservation,
        current: MessageObservation,
    ) -> bool:
        if current.visibility_break_before:
            return False
        frame_gap = current.absolute_frame_index - previous.absolute_frame_index
        if frame_gap < 0 or frame_gap > self.max_continuity_frame_gap:
            return False
        if message_match_key(previous.normalized_text) != message_match_key(current.normalized_text):
            return False
        if not self._timestamps_compatible(previous, current):
            return False
        if not self._lineage_compatible(previous, current):
            return False
        if previous.video_time_ms is not None and current.video_time_ms is not None:
            time_gap = current.video_time_ms - previous.video_time_ms
            if time_gap < 0 or time_gap > self.max_continuity_time_ms:
                return False
        if frame_gap == 0 and previous.message_observation_id != current.message_observation_id:
            if previous.position is None or current.position is None:
                return False
        return self._positions_compatible(previous, current)

    @staticmethod
    def _timestamps_compatible(
        previous: MessageObservation,
        current: MessageObservation,
    ) -> bool:
        return not (
            previous.chat_timestamp is not None
            and current.chat_timestamp is not None
            and previous.chat_timestamp != current.chat_timestamp
        )

    @staticmethod
    def _lineage_compatible(
        previous: MessageObservation,
        current: MessageObservation,
    ) -> bool:
        return not (
            previous.lineage_key is not None
            and current.lineage_key is not None
            and previous.lineage_key != current.lineage_key
        )

    @staticmethod
    def _positions_compatible(
        previous: MessageObservation,
        current: MessageObservation,
    ) -> bool:
        previous_lineage = previous.reconstruction_lineage
        current_lineage = current.reconstruction_lineage
        if previous_lineage is not None and current_lineage is not None:
            previous_anchor = tuple(
                (line.block_id, line.block_line_index, line.chunk_index)
                for line in previous_lineage.ordered_source_lines
            )
            current_anchor = tuple(
                (line.block_id, line.block_line_index, line.chunk_index)
                for line in current_lineage.ordered_source_lines
            )
            if previous_anchor != current_anchor:
                return False

        left = previous.position
        right = current.position
        if left is None or right is None:
            return True
        if previous.lineage_key is not None and previous.lineage_key == current.lineage_key:
            return True
        if previous.absolute_frame_index == current.absolute_frame_index:
            return left == right

        comparisons = (
            (left.message_index, right.message_index, 1),
            (left.block_order, right.block_order, 1),
            (left.line_index, right.line_index, 2),
            (left.y_coordinate, right.y_coordinate, 64),
        )
        for left_value, right_value, tolerance in comparisons:
            if left_value is not None and right_value is not None:
                if abs(left_value - right_value) > tolerance:
                    return False
        if (
            left.block_id is not None
            and right.block_id is not None
            and left.block_id != right.block_id
            and left.block_order is None
            and right.block_order is None
        ):
            return False
        return True

    def _find_replay_candidate(
        self,
        group: _OccurrenceGroup,
        *,
        groups: Sequence[_OccurrenceGroup],
        previous_indices: Sequence[int],
    ) -> int | None:
        for index in reversed(previous_indices):
            previous = groups[index]
            frame_gap = group.first.absolute_frame_index - previous.last.absolute_frame_index
            if (
                frame_gap <= self.max_continuity_frame_gap
                and not group.first.visibility_break_before
            ):
                continue
            if frame_gap > self.replay_candidate_frame_window:
                break
            if not self._timestamps_compatible(previous.last, group.first):
                continue
            if not self._lineage_compatible(previous.last, group.first):
                continue
            return int(index)
        return None

    def _group_occurrence_id(self, group: _OccurrenceGroup) -> str:
        return build_message_occurrence_id(
            source_id=self.source_id,
            table_id=self.table_id,
            normalized_text=group.first.normalized_text,
            observation_refs=[row.message_observation_id for row in group.observations],
        )

    def _materialize_occurrence(
        self,
        group: _OccurrenceGroup,
        *,
        status: OccurrenceStatus,
        replay_candidate_of: str | None,
    ) -> MessageOccurrence:
        rows = group.observations
        raw_text_variants = _unique_in_order([row.raw_text for row in rows])
        raw_line_variants = _unique_in_order([row.raw_text_lines for row in rows])
        timestamps = _unique_in_order(
            [row.chat_timestamp for row in rows if row.chat_timestamp is not None]
        )
        positions = _unique_in_order(
            [row.position for row in rows if row.position is not None],
            key=lambda position: json.dumps(
                position.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
            ),
        )
        lineage_keys = _unique_in_order(
            [row.lineage_key for row in rows if row.lineage_key is not None]
        )
        return MessageOccurrence(
            source_id=self.source_id,
            table_id=self.table_id,
            first_frame_id=rows[0].frame_id,
            last_frame_id=rows[-1].frame_id,
            first_absolute_frame_index=rows[0].absolute_frame_index,
            last_absolute_frame_index=rows[-1].absolute_frame_index,
            first_video_time_ms=rows[0].video_time_ms,
            last_video_time_ms=rows[-1].video_time_ms,
            normalized_text=rows[0].normalized_text,
            raw_text_variants=raw_text_variants,
            raw_text_line_variants=raw_line_variants,
            observation_refs=tuple(row.message_observation_id for row in rows),
            source_observation_refs=_unique_in_order(
                [row.observation.observation_id for row in rows]
            ),
            chat_timestamps=timestamps,
            positions=positions,
            lineage_keys=lineage_keys,
            status=status,
            replay_candidate_of=replay_candidate_of,
        )


__all__ = [
    "MESSAGE_OBSERVATION_VERSION",
    "MESSAGE_OCCURRENCE_VERSION",
    "MESSAGE_SCHEMA_VERSION",
    "MessageObservation",
    "MessageOccurrence",
    "MessageOccurrenceBuilder",
    "MessageBoundingBox",
    "MessageLineRole",
    "MessagePosition",
    "MessageReconstructionLineage",
    "MessageSourceLine",
    "MessageVisibilityEvidence",
    "MessageVisibilityState",
    "OccurrenceStatus",
    "build_message_observation_id",
    "build_message_occurrence_id",
    "create_message_observation",
    "extract_chat_timestamp",
    "message_match_key",
    "normalize_message_text",
]

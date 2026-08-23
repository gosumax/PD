"""Immutable identity and provenance contracts for shadow poker-hand epochs.

An epoch answers only which chronological evidence belongs to the same real
hand.  It deliberately carries no action classification, stack arithmetic, or
other poker analytics.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json
from typing import Annotated, Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.inference.models import InferenceEventStatus

from .identity import TableIdentity


HAND_EPOCH_SCHEMA_VERSION = "hand-epoch.v1"
HAND_EPOCH_IDENTITY_VERSION = "hand-epoch-identity.v1"

# Boundary decisions use the existing confirmed/derived/ambiguous framework.
BoundaryConfidence = InferenceEventStatus


class HandEpochAuthorityMode(str, Enum):
    """Production authority selected for event-to-hand membership."""

    OFF = "OFF"
    SHADOW = "SHADOW"
    AUTHORITATIVE_HANDEPOCH = "AUTHORITATIVE_HANDEPOCH"


class HandEpochAuthorityStatus(str, Enum):
    """Explicit provenance/status published by the boundary authority layer."""

    AUTHORITATIVE_HANDEPOCH = "AUTHORITATIVE_HANDEPOCH"
    BOUNDARY_UNRESOLVED = "BOUNDARY_UNRESOLVED"
    LEGACY_DIAGNOSTIC = "LEGACY_DIAGNOSTIC"


class HandEpochStatus(str, Enum):
    """Lifecycle state of one real-hand identity."""

    OPEN = "open"
    CLOSED = "closed"
    AMBIGUOUS = "ambiguous"


class HandBoundaryReason(str, Enum):
    """Explainable structural reasons understood by the shadow tracker."""

    EXPLICIT_HAND_START = "explicit_hand_start"
    HAND_NUMBER_CHANGE = "hand_number_change"
    FORCED_BET_CYCLE = "forced_bet_cycle"
    INCOMPLETE_FORCED_BET_PREFIX = "incomplete_forced_bet_prefix"
    PREVIOUS_HAND_CLOSED = "previous_hand_closed"
    EXPLICIT_RESULT = "explicit_result"
    BOARD_RESET = "board_reset"
    POT_RESET = "pot_reset"
    STRONG_TABLE_ANCHOR = "strong_table_anchor"
    CHRONOLOGICAL_DISCONTINUITY = "chronological_discontinuity"
    INFERRED_AFTER_GAP = "inferred_after_gap"
    PARTIAL_STREAM_START = "partial_stream_start"
    NEXT_HAND_START = "next_hand_start"
    END_OF_STREAM = "end_of_stream"


class MembershipRelationship(str, Enum):
    """Why an occurrence is attached to an epoch."""

    DIRECT = "direct"
    REPLAY = "replay"
    OVERLAP_DUPLICATE = "overlap_duplicate"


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


def build_hand_epoch_id(
    *,
    table_id: str,
    sequence_ordinal: int,
    hand_epoch_identity_version: str = HAND_EPOCH_IDENTITY_VERSION,
) -> str:
    """Derive replay-stable identity inside one canonical table stream."""

    if not isinstance(table_id, str) or not table_id.strip():
        raise ValueError("table_id must be a non-empty string")
    if isinstance(sequence_ordinal, bool) or not isinstance(sequence_ordinal, int) or sequence_ordinal < 0:
        raise ValueError("sequence_ordinal must be a non-negative integer")
    if not isinstance(hand_epoch_identity_version, str) or not hand_epoch_identity_version.strip():
        raise ValueError("hand_epoch_identity_version must be a non-empty string")
    payload = {
        "hand_epoch_identity_version": hand_epoch_identity_version.strip(),
        "schema_version": HAND_EPOCH_SCHEMA_VERSION,
        "sequence_ordinal": sequence_ordinal,
        "table_id": table_id.strip(),
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return f"hepoch_{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


class HandEpochBoundary(BaseModel):
    """Observed source/frame location used as an epoch boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: Annotated[str, Field(pattern=r"^src_[0-9a-f]{64}$")]
    table_id: Annotated[str, Field(pattern=r"^tbl_[0-9a-f]{64}$")]
    frame_id: Annotated[str, Field(pattern=r"^frm_[0-9a-f]{64}$")]
    absolute_frame_index: Annotated[int, Field(strict=True, ge=0)]
    video_time_ms: Annotated[int, Field(strict=True, ge=0)] | None = None
    occurrence_ref: Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")]
    partial: bool = False


class HandBoundaryEvidence(BaseModel):
    """Structured explanation and source references for a boundary decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: HandBoundaryReason
    confidence: BoundaryConfidence
    occurrence_refs: tuple[
        Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")], ...
    ]
    source_observation_refs: tuple[
        Annotated[str, Field(pattern=r"^obs_[0-9a-f]{64}$")], ...
    ] = ()
    detail: Annotated[str, Field(strict=True, min_length=1)] | None = None

    @field_validator("detail")
    @classmethod
    def _detail_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("detail must not be blank")
        return value

    @model_validator(mode="after")
    def _must_reference_occurrence_evidence(self) -> "HandBoundaryEvidence":
        if not self.occurrence_refs:
            raise ValueError("boundary evidence must reference at least one occurrence")
        if len(set(self.occurrence_refs)) != len(self.occurrence_refs):
            raise ValueError("boundary occurrence references must be unique")
        if len(set(self.source_observation_refs)) != len(self.source_observation_refs):
            raise ValueError("boundary source-observation references must be unique")
        return self


class HandEpoch(BaseModel):
    """Immutable snapshot of one table-local real-hand identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["hand-epoch.v1"] = HAND_EPOCH_SCHEMA_VERSION
    hand_epoch_identity_version: Annotated[str, Field(strict=True, min_length=1)] = (
        HAND_EPOCH_IDENTITY_VERSION
    )
    epoch_id: Annotated[str, Field(pattern=r"^hepoch_[0-9a-f]{64}$")]
    table_identity: TableIdentity
    sequence_ordinal: Annotated[int, Field(strict=True, ge=0)]
    start_boundary: HandEpochBoundary
    end_boundary: HandEpochBoundary | None = None
    status: HandEpochStatus
    confidence: BoundaryConfidence
    occurrence_refs: tuple[
        Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")], ...
    ] = ()
    source_observation_refs: tuple[
        Annotated[str, Field(pattern=r"^obs_[0-9a-f]{64}$")], ...
    ] = ()
    start_evidence: tuple[HandBoundaryEvidence, ...]
    end_evidence: tuple[HandBoundaryEvidence, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_identity(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not {"table_identity", "sequence_ordinal"}.issubset(value):
            return value
        data = dict(value)
        table = (
            data["table_identity"]
            if isinstance(data["table_identity"], TableIdentity)
            else TableIdentity.model_validate(data["table_identity"])
        )
        derived = build_hand_epoch_id(
            table_id=table.table_id,
            sequence_ordinal=data["sequence_ordinal"],
            hand_epoch_identity_version=data.get(
                "hand_epoch_identity_version",
                HAND_EPOCH_IDENTITY_VERSION,
            ),
        )
        supplied = data.get("epoch_id")
        if supplied is not None and supplied != derived:
            raise ValueError("epoch_id does not match the deterministic identity payload")
        data["epoch_id"] = derived
        data["table_identity"] = table
        return data

    @model_validator(mode="after")
    def _lifecycle_and_provenance_must_be_consistent(self) -> "HandEpoch":
        if self.start_boundary.table_id != self.table_identity.table_id:
            raise ValueError("start boundary belongs to another table")
        if self.start_boundary.source_id != self.table_identity.source_id:
            raise ValueError("start boundary belongs to another source")
        if self.end_boundary is not None:
            if self.end_boundary.table_id != self.table_identity.table_id:
                raise ValueError("end boundary belongs to another table")
            if self.end_boundary.source_id != self.table_identity.source_id:
                raise ValueError("end boundary belongs to another source")
            if self.end_boundary.absolute_frame_index < self.start_boundary.absolute_frame_index:
                raise ValueError("end boundary must not precede start boundary")
        if self.status is HandEpochStatus.OPEN and self.end_boundary is not None:
            raise ValueError("open epoch must not have an end boundary")
        if self.status is HandEpochStatus.CLOSED and self.end_boundary is None:
            raise ValueError("closed epoch requires an end boundary")
        if not self.start_evidence:
            raise ValueError("epoch requires start boundary evidence")
        if len(set(self.occurrence_refs)) != len(self.occurrence_refs):
            raise ValueError("epoch occurrence references must be unique")
        if len(set(self.source_observation_refs)) != len(self.source_observation_refs):
            raise ValueError("epoch source-observation references must be unique")
        return self


class HandOccurrenceMembership(BaseModel):
    """Deterministic occurrence-to-epoch assignment for diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurrence_ref: Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")]
    epoch_id: Annotated[str, Field(pattern=r"^hepoch_[0-9a-f]{64}$")]
    table_id: Annotated[str, Field(pattern=r"^tbl_[0-9a-f]{64}$")]
    event_type: Annotated[str, Field(strict=True, min_length=1)]
    relationship: MembershipRelationship

    @field_validator("event_type")
    @classmethod
    def _event_type_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("event_type must not be blank")
        return value.strip().lower()


class HandTrackingSnapshot(BaseModel):
    """Serializable, immutable shadow diagnostics without a new I/O path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    epochs: tuple[HandEpoch, ...]
    occurrence_membership: tuple[HandOccurrenceMembership, ...]
    pending_occurrence_refs: tuple[
        Annotated[str, Field(pattern=r"^msgocc_[0-9a-f]{64}$")], ...
    ] = ()


def unique_in_order(values: Sequence[str]) -> tuple[str, ...]:
    """Keep stable evidence order while removing processing duplicates."""

    return tuple(dict.fromkeys(str(value) for value in values))


__all__ = [
    "BoundaryConfidence",
    "HAND_EPOCH_IDENTITY_VERSION",
    "HAND_EPOCH_SCHEMA_VERSION",
    "HandBoundaryEvidence",
    "HandBoundaryReason",
    "HandEpochAuthorityMode",
    "HandEpochAuthorityStatus",
    "HandEpoch",
    "HandEpochBoundary",
    "HandEpochStatus",
    "HandOccurrenceMembership",
    "HandTrackingSnapshot",
    "MembershipRelationship",
    "build_hand_epoch_id",
]

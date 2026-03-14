"""Scaffold models for inference-layer state and events.

Step 1 scope:
- keep structures explicit and isolated from hand assembly pipeline
- support confirmed/derived/ambiguous separation
- carry reason-codes and confidence flags for traceability
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set


class InferenceEventStatus(str, Enum):
    """Evidence status for an event in the inference-layer."""

    CONFIRMED = "confirmed"
    DERIVED = "derived"
    AMBIGUOUS = "ambiguous"


class ConfidenceStatus(str, Enum):
    """Confidence status for fields/events inside inference state."""

    CONFIRMED = "confirmed"
    DERIVED = "derived"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


class ReasonCode(str, Enum):
    """Reason codes for derived decisions and skeleton guards."""

    DERIVED_FROM_BLIND_RATIO = "derived_from_blind_ratio"
    DERIVED_FROM_START_POT = "derived_from_start_pot"
    DERIVED_FROM_POT_DELTA = "derived_from_pot_delta"
    DERIVED_FROM_ACTOR_ORDER = "derived_from_actor_order"
    DERIVED_FROM_REMAINING_ACTIVE = "derived_from_remaining_active"
    DERIVED_FROM_FORCED_STRUCTURE = "derived_from_forced_structure"
    LEGALITY_CHECK_SKIPPED_SKELETON = "legality_check_skipped_skeleton"
    LEGALITY_NEGATIVE_AMOUNT = "legality_negative_amount"
    LEGALITY_ACTOR_NOT_ACTIVE = "legality_actor_not_active"
    LEGALITY_ACTOR_ALREADY_FOLDED = "legality_actor_already_folded"
    STATE_UPDATE_UNKNOWN_STATUS = "state_update_unknown_status"
    FORCED_GUARDRAIL_SB_BB_RATIO_INVALID = "forced_guardrail_sb_bb_ratio_invalid"
    FORCED_GUARDRAIL_RESIDUAL_NONZERO = "forced_guardrail_residual_nonzero"
    FORCED_GUARDRAIL_ANTE_NON_POSITIVE = "forced_guardrail_ante_non_positive"
    FORCED_GUARDRAIL_ACTIVE_COUNT_OUT_OF_RANGE = "forced_guardrail_active_count_out_of_range"
    FORCED_GUARDRAIL_ACTIVE_SEATS_UNKNOWN = "forced_guardrail_active_seats_unknown"
    MISSING_ANCHOR_CONFIG = "missing_anchor_config"
    CONFLICTING_TABLE_ANCHORS = "conflicting_table_anchors"
    LOW_CONFIDENCE_TABLE_SIGNAL = "low_confidence_table_signal"
    DERIVED_FROM_TABLE_ANCHOR = "derived_from_table_anchor"
    TABLE_SIGNAL_UNCERTAIN = "table_signal_uncertain"


@dataclass
class ConfidenceFlag:
    """Per-field or per-event confidence state."""

    status: ConfidenceStatus = ConfidenceStatus.UNKNOWN
    score: Optional[float] = None
    reason_codes: List[ReasonCode] = field(default_factory=list)
    note: Optional[str] = None


@dataclass
class InferenceEvent:
    """Generic event row used by the inference-layer."""

    event_type: str
    street: str = "preflop"
    actor: Optional[str] = None
    seat_no: Optional[int] = None
    amount: Optional[int] = None
    status: InferenceEventStatus = InferenceEventStatus.CONFIRMED
    reason_codes: List[ReasonCode] = field(default_factory=list)
    confidence: ConfidenceFlag = field(default_factory=ConfidenceFlag)
    event_id: Optional[str] = None
    source_ref: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DerivedEvent(InferenceEvent):
    """Explicit derived-event model requested by TZ."""

    status: InferenceEventStatus = InferenceEventStatus.DERIVED


@dataclass
class LegalityCheckResult:
    """Result of skeleton legality checks."""

    is_legal: bool
    checked: bool
    reason_codes: List[ReasonCode] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class HandInferenceState:
    """Hand-level inference state container."""

    hand_id: Optional[str] = None
    street: str = "preflop"
    start_pot: Optional[int] = None
    current_pot: Optional[int] = None
    seat_to_player: Dict[int, str] = field(default_factory=dict)
    active_seats: Set[int] = field(default_factory=set)
    active_player_count: Optional[int] = None
    folded_seats: Set[int] = field(default_factory=set)
    button_seat: Optional[int] = None
    sb_seat: Optional[int] = None
    bb_seat: Optional[int] = None
    sb_amount: Optional[int] = None
    bb_amount: Optional[int] = None
    ante_amount: Optional[int] = None
    detected_bb_seat: Optional[int] = None
    detected_sb_seat: Optional[int] = None
    detected_street: Optional[str] = None
    detected_pot: Optional[int] = None
    detected_bet_amount_by_seat: Dict[int, int] = field(default_factory=dict)
    detected_active_seat_signals: Dict[int, bool] = field(default_factory=dict)
    detected_action_highlight_seat: Optional[int] = None
    detected_cards_present_by_seat: Dict[int, bool] = field(default_factory=dict)
    anchor_issues: List[str] = field(default_factory=list)
    anchor_by_merge_frame_pos: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    current_to_call: Optional[int] = None
    opened_aggression: bool = False
    invested_by_seat_by_street: Dict[int, Dict[str, int]] = field(default_factory=dict)
    next_actor_seat: Optional[int] = None
    confirmed_events: List[InferenceEvent] = field(default_factory=list)
    derived_events: List[DerivedEvent] = field(default_factory=list)
    ambiguous_events: List[InferenceEvent] = field(default_factory=list)
    field_confidence: Dict[str, ConfidenceFlag] = field(default_factory=dict)
    event_confidence: Dict[str, ConfidenceFlag] = field(default_factory=dict)

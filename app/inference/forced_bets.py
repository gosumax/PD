"""Step-3 forced-bet inference helpers (isolated from pipeline integration)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from app.inference.api import set_field_confidence, update_hand_inference_state
from app.inference.models import (
    ConfidenceStatus,
    DerivedEvent,
    HandInferenceState,
    InferenceEvent,
    InferenceEventStatus,
    ReasonCode,
)


DEFAULT_MAX_REASONABLE_ANTE = 1_000_000


def _all_events(state: HandInferenceState) -> Iterable[InferenceEvent]:
    for bucket in (state.confirmed_events, state.derived_events, state.ambiguous_events):
        for event in bucket:
            yield event


def _has_event(state: HandInferenceState, event_type: str, *, seat_no: Optional[int] = None) -> bool:
    normalized_type = str(event_type or "").strip().lower()
    for event in _all_events(state):
        if str(event.event_type or "").strip().lower() != normalized_type:
            continue
        if seat_no is None or event.seat_no is None:
            return True
        if int(event.seat_no) == int(seat_no):
            return True
    return False


def _append_ambiguous_forced_note(
    state: HandInferenceState,
    *,
    issue: str,
    reason_code: ReasonCode,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    event = InferenceEvent(
        event_type="forced_bet_inference_ambiguous",
        street="preflop",
        status=InferenceEventStatus.AMBIGUOUS,
        reason_codes=[reason_code],
        metadata={
            "issue": str(issue),
            "details": dict(details or {}),
        },
    )
    update_hand_inference_state(state, event)


def _derive_sb_from_bb(
    state: HandInferenceState,
    *,
    confirmed_blind_ratio: tuple[int, int] | None,
) -> bool:
    if state.bb_amount is None or state.sb_amount is not None:
        return False
    if not confirmed_blind_ratio:
        return False
    sb_units, bb_units = map(int, confirmed_blind_ratio)
    if sb_units <= 0 or bb_units <= 0:
        return False
    bb = int(state.bb_amount)
    numerator = bb * sb_units
    if bb <= 0 or numerator % bb_units != 0:
        _append_ambiguous_forced_note(
            state,
            issue="cannot_derive_sb_from_bb",
            reason_code=ReasonCode.FORCED_GUARDRAIL_SB_BB_RATIO_INVALID,
            details={"bb_amount": bb, "confirmed_blind_ratio": [sb_units, bb_units]},
        )
        return False

    state.sb_amount = numerator // bb_units
    set_field_confidence(
        state,
        "sb_amount",
        status=ConfidenceStatus.DERIVED,
        score=0.9,
        reason_codes=[ReasonCode.DERIVED_FROM_BLIND_RATIO],
    )
    if state.sb_seat is not None and not _has_event(state, "posts_small_blind", seat_no=state.sb_seat):
        update_hand_inference_state(
            state,
            DerivedEvent(
                event_type="posts_small_blind",
                street="preflop",
                actor=state.seat_to_player.get(int(state.sb_seat)),
                seat_no=int(state.sb_seat),
                amount=int(state.sb_amount),
                reason_codes=[ReasonCode.DERIVED_FROM_BLIND_RATIO],
                metadata={"generated_by": "forced_bet_inference"},
            ),
        )
    return True


def _derive_bb_from_sb(
    state: HandInferenceState,
    *,
    confirmed_blind_ratio: tuple[int, int] | None,
) -> bool:
    if state.sb_amount is None or state.bb_amount is not None:
        return False
    if not confirmed_blind_ratio:
        return False
    sb_units, bb_units = map(int, confirmed_blind_ratio)
    if sb_units <= 0 or bb_units <= 0:
        return False
    sb = int(state.sb_amount)
    numerator = sb * bb_units
    if sb <= 0 or numerator % sb_units != 0:
        _append_ambiguous_forced_note(
            state,
            issue="cannot_derive_bb_from_sb",
            reason_code=ReasonCode.FORCED_GUARDRAIL_SB_BB_RATIO_INVALID,
            details={"sb_amount": sb, "confirmed_blind_ratio": [sb_units, bb_units]},
        )
        return False

    state.bb_amount = numerator // sb_units
    set_field_confidence(
        state,
        "bb_amount",
        status=ConfidenceStatus.DERIVED,
        score=0.9,
        reason_codes=[ReasonCode.DERIVED_FROM_BLIND_RATIO],
    )
    if state.bb_seat is not None and not _has_event(state, "posts_big_blind", seat_no=state.bb_seat):
        update_hand_inference_state(
            state,
            DerivedEvent(
                event_type="posts_big_blind",
                street="preflop",
                actor=state.seat_to_player.get(int(state.bb_seat)),
                seat_no=int(state.bb_seat),
                amount=int(state.bb_amount),
                reason_codes=[ReasonCode.DERIVED_FROM_BLIND_RATIO],
                metadata={"generated_by": "forced_bet_inference"},
            ),
        )
    return True


def _active_seats_for_forced_part(state: HandInferenceState) -> List[int]:
    seats = sorted({int(s) for s in state.active_seats if int(s) not in state.folded_seats})
    if seats:
        return seats
    if state.active_player_count is None:
        return []
    count = int(state.active_player_count)
    if count <= 0:
        return []
    occupied = sorted(int(seat_no) for seat_no in state.seat_to_player.keys())
    if len(occupied) < count:
        return []
    return occupied[:count]


def _ensure_forced_blind_events(state: HandInferenceState) -> int:
    added = 0
    if (
        state.sb_seat is not None
        and state.sb_amount is not None
        and int(state.sb_amount) > 0
        and not _has_event(state, "posts_small_blind", seat_no=state.sb_seat)
    ):
        update_hand_inference_state(
            state,
            DerivedEvent(
                event_type="posts_small_blind",
                street="preflop",
                actor=state.seat_to_player.get(int(state.sb_seat)),
                seat_no=int(state.sb_seat),
                amount=int(state.sb_amount),
                reason_codes=[ReasonCode.DERIVED_FROM_FORCED_STRUCTURE],
                metadata={"generated_by": "forced_bet_inference", "anchor": "blind_structure"},
            ),
        )
        added += 1

    if (
        state.bb_seat is not None
        and state.bb_amount is not None
        and int(state.bb_amount) > 0
        and not _has_event(state, "posts_big_blind", seat_no=state.bb_seat)
    ):
        update_hand_inference_state(
            state,
            DerivedEvent(
                event_type="posts_big_blind",
                street="preflop",
                actor=state.seat_to_player.get(int(state.bb_seat)),
                seat_no=int(state.bb_seat),
                amount=int(state.bb_amount),
                reason_codes=[ReasonCode.DERIVED_FROM_FORCED_STRUCTURE],
                metadata={"generated_by": "forced_bet_inference", "anchor": "blind_structure"},
            ),
        )
        added += 1
    return added


def infer_forced_bets(
    state: HandInferenceState,
    *,
    max_reasonable_ante: int = DEFAULT_MAX_REASONABLE_ANTE,
    confirmed_blind_ratio: tuple[int, int] | None = None,
    allow_personal_ante_events: bool = False,
    diagnostic_only: bool = False,
) -> Dict[str, Any]:
    """Run step-3 forced-bet inference on state.

    Scope of this helper:
    - SB <-> BB derivation
    - ante derivation from start-pot math
    - active-player-count derivation from forced math
    - derived ante contribution generation for active seats
    """

    report: Dict[str, Any] = {
        "sb_derived": False,
        "bb_derived": False,
        "ante_derived": False,
        "active_player_count_derived": False,
        "forced_blind_events_added": 0,
        "forced_ante_events_added": 0,
        "unattributed_ante_preserved": False,
        "confirmed_blind_ratio": (
            list(confirmed_blind_ratio) if confirmed_blind_ratio else None
        ),
        "diagnostic_only": bool(diagnostic_only),
        "ambiguous_flags": [],
    }

    if diagnostic_only:
        report["canonical_start_state_locked"] = True
        report["late_state_rewrite_allowed"] = False
        return report

    if state.active_player_count is None and state.active_seats:
        state.active_player_count = len(state.active_seats)

    if _derive_sb_from_bb(
        state, confirmed_blind_ratio=confirmed_blind_ratio
    ):
        report["sb_derived"] = True
    if _derive_bb_from_sb(
        state, confirmed_blind_ratio=confirmed_blind_ratio
    ):
        report["bb_derived"] = True
    report["forced_blind_events_added"] = _ensure_forced_blind_events(state)

    can_use_forced_math = (
        state.start_pot is not None
        and state.sb_amount is not None
        and state.bb_amount is not None
    )

    if can_use_forced_math:
        start_pot = int(state.start_pot)
        sb = int(state.sb_amount)
        bb = int(state.bb_amount)
        residual = start_pot - sb - bb

        inferred_active_count = state.active_player_count
        if inferred_active_count is None and state.active_seats:
            inferred_active_count = len(state.active_seats)

        if state.ante_amount is None and inferred_active_count is not None:
            active_count = int(inferred_active_count)
            if residual > 0 and active_count > 0 and residual % active_count == 0:
                ante = residual // active_count
                if ante > 0 and ante <= int(max_reasonable_ante):
                    state.ante_amount = ante
                    report["ante_derived"] = True
                    set_field_confidence(
                        state,
                        "ante_amount",
                        status=ConfidenceStatus.DERIVED,
                        score=0.85,
                        reason_codes=[ReasonCode.DERIVED_FROM_START_POT, ReasonCode.DERIVED_FROM_FORCED_STRUCTURE],
                    )
                else:
                    _append_ambiguous_forced_note(
                        state,
                        issue="ante_not_positive_or_reasonable",
                        reason_code=ReasonCode.FORCED_GUARDRAIL_ANTE_NON_POSITIVE,
                        details={"ante": ante, "residual": residual, "active_count": active_count},
                    )
                    report["ambiguous_flags"].append("ante_not_positive_or_reasonable")
            else:
                _append_ambiguous_forced_note(
                    state,
                    issue="residual_not_divisible_by_active_count",
                    reason_code=ReasonCode.FORCED_GUARDRAIL_RESIDUAL_NONZERO,
                    details={"residual": residual, "active_count": inferred_active_count},
                )
                report["ambiguous_flags"].append("residual_not_divisible_by_active_count")

        if state.active_player_count is None and state.ante_amount is not None:
            ante = int(state.ante_amount)
            if ante > 0 and residual > 0 and residual % ante == 0:
                derived_count = residual // ante
                occupied_count = len(state.seat_to_player) if state.seat_to_player else derived_count
                if 2 <= derived_count <= occupied_count:
                    state.active_player_count = int(derived_count)
                    report["active_player_count_derived"] = True
                    set_field_confidence(
                        state,
                        "active_player_count",
                        status=ConfidenceStatus.DERIVED,
                        score=0.8,
                        reason_codes=[ReasonCode.DERIVED_FROM_START_POT, ReasonCode.DERIVED_FROM_FORCED_STRUCTURE],
                    )
                else:
                    _append_ambiguous_forced_note(
                        state,
                        issue="derived_active_count_out_of_range",
                        reason_code=ReasonCode.FORCED_GUARDRAIL_ACTIVE_COUNT_OUT_OF_RANGE,
                        details={
                            "derived_active_count": derived_count,
                            "occupied_count": occupied_count,
                        },
                    )
                    report["ambiguous_flags"].append("derived_active_count_out_of_range")
            else:
                _append_ambiguous_forced_note(
                    state,
                    issue="residual_not_divisible_by_ante",
                    reason_code=ReasonCode.FORCED_GUARDRAIL_RESIDUAL_NONZERO,
                    details={"residual": residual, "ante": state.ante_amount},
                )
                report["ambiguous_flags"].append("residual_not_divisible_by_ante")

        if state.ante_amount is not None and state.active_player_count is not None:
            ante = int(state.ante_amount)
            active_count = int(state.active_player_count)
            if ante > 0 and active_count > 0:
                if (ante * active_count) != residual:
                    _append_ambiguous_forced_note(
                        state,
                        issue="forced_math_inconsistent",
                        reason_code=ReasonCode.FORCED_GUARDRAIL_RESIDUAL_NONZERO,
                        details={
                            "residual": residual,
                            "ante": ante,
                            "active_count": active_count,
                        },
                    )
                    report["ambiguous_flags"].append("forced_math_inconsistent")

    if (
        state.ante_amount is not None
        and int(state.ante_amount) > 0
        and not allow_personal_ante_events
    ):
        report["unattributed_ante_preserved"] = True

    if (
        state.ante_amount is not None
        and int(state.ante_amount) > 0
        and allow_personal_ante_events
    ):
        active_seats = _active_seats_for_forced_part(state)
        if not active_seats:
            _append_ambiguous_forced_note(
                state,
                issue="active_seats_unknown_for_forced_ante_generation",
                reason_code=ReasonCode.FORCED_GUARDRAIL_ACTIVE_SEATS_UNKNOWN,
            )
            report["ambiguous_flags"].append("active_seats_unknown_for_forced_ante_generation")
            return report

        if state.active_player_count is not None and len(active_seats) != int(state.active_player_count):
            _append_ambiguous_forced_note(
                state,
                issue="active_seat_count_mismatch",
                reason_code=ReasonCode.FORCED_GUARDRAIL_ACTIVE_COUNT_OUT_OF_RANGE,
                details={
                    "active_seats_detected": len(active_seats),
                    "active_player_count": state.active_player_count,
                },
            )
            report["ambiguous_flags"].append("active_seat_count_mismatch")
            return report

        for seat_no in active_seats:
            if _has_event(state, "posts_ante", seat_no=seat_no):
                continue
            event = DerivedEvent(
                event_type="posts_ante",
                street="preflop",
                actor=state.seat_to_player.get(int(seat_no)),
                seat_no=int(seat_no),
                amount=int(state.ante_amount),
                reason_codes=[ReasonCode.DERIVED_FROM_FORCED_STRUCTURE],
                metadata={"generated_by": "forced_bet_inference", "forced_part": True},
            )
            update_hand_inference_state(state, event)
            report["forced_ante_events_added"] = int(report["forced_ante_events_added"]) + 1

    return report

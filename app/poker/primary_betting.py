"""Primary visual/math betting-action reconstruction.

This module deliberately consumes table observations rather than chat events.
Chat betting lines are attached after reconstruction as secondary hints only;
they never advance the betting model or create an action.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from itertools import combinations, permutations
import json
import re
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from app.poker.expected_actor import clockwise_after, derive_button_seat
from app.poker.canonical_hand_start import (
    canonical_forced_bets,
    canonical_monetary_start_stacks,
    canonical_pre_forced_stacks,
    get_canonical_hand_start_state,
)
from app.poker.primary_ledger_projection import (
    aggregate_ante_pool,
    project_primary_ledger_events,
    stable_primary_event_id,
)
from app.poker.settlement_boundary import (
    AUTHORITATIVE_SETTLEMENT_STATUSES,
    stable_settlement_event_id,
)
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.local_evidence import (
    LocalFactKind,
    LocalFrameObservation,
    TemporalRelation,
)
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.seat_timeline_evidence import (
    SeatTimelineEvidence,
    apply_seat_timeline_candidate,
)
from app.poker.shadow_validation.math_engine import (
    ContinuousChipAccountingEngine,
    HypothesisChipConstraints,
    KnownChipEvent,
    TrustedChipAnchor,
    build_stage6_effective_reconstruction_stack_view,
)
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    ActionHypothesis,
    ActionResolution,
    ActionResolutionReason,
    ActionResolutionStatus,
    BettingRoundReconstructionEngine,
    ConsequenceActionResolver,
    DownstreamConsequence,
    MandatoryMissingActionSlot,
)


STREETS = ("preflop", "flop", "turn", "river")
_FUTURE_STACK_SETTLEMENT_STATUSES = (
    AUTHORITATIVE_SETTLEMENT_STATUSES | frozenset({"SUPPORTED", "DERIVED"})
)
CHAT_BETTING_TYPES = {
    "folds",
    "checks",
    "calls",
    "calls_all_in",
    "bets",
    "raises",
    "raises_to",
    "raises_to_all_in",
    "all_in",
    "is_all_in",
}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _certified_current_hand_identity_by_seat(
    hand: Mapping[str, Any],
    *,
    seats: Mapping[int, str],
    active_seats: Iterable[int],
) -> dict[int, str]:
    """Return identity bindings that are independently current-hand facts.

    This certifies only the seat occupant.  It must not by itself certify a
    monetary stack pair: identity and stack-observation timing are separate
    evidence dimensions.
    """

    active = {int(seat) for seat in active_seats}
    certified: dict[int, str] = {}
    for raw_seat, raw_identity in dict(
        hand.get("identity_by_seat") or {}
    ).items():
        seat = _safe_int(raw_seat)
        if seat not in active or not isinstance(raw_identity, Mapping):
            continue
        actor = str(raw_identity.get("actor") or "").strip()
        provenance = str(raw_identity.get("provenance") or "").strip().upper()
        try:
            confidence = float(raw_identity.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        if (
            actor
            and actor == str(seats.get(int(seat)) or "")
            and str(raw_identity.get("status") or "").strip().upper()
            == "RESOLVED"
            and confidence >= 0.99
            and (
                provenance.startswith("CURRENT_HAND_")
                or provenance.startswith("DIRECT_")
            )
        ):
            certified[int(seat)] = actor
    return certified


def _merge_action_evidence(
    previous: ActionEvidence | None,
    current: ActionEvidence,
) -> ActionEvidence:
    """Keep stronger same-street facts when a later sample is weaker."""

    if previous is None or previous.actor != current.actor:
        return current
    current_stack_trusted = bool(
        current.stack_confirmed
        or current.visual_all_in
        or "trusted_pre_action_stack_cap" in current.evidence
    )
    previous_stack_trusted = bool(
        previous.stack_confirmed
        or previous.visual_all_in
        or "trusted_pre_action_stack_cap" in previous.evidence
    )
    use_current_stack = current_stack_trusted or not previous_stack_trusted
    current_semantic = bool(
        current.semantic_confirmed and current.semantic_type is not None
    )
    previous_semantic = bool(
        previous.semantic_confirmed and previous.semantic_type is not None
    )
    source_is_current = bool(current.has_independent_evidence)
    return ActionEvidence(
        actor=current.actor,
        seat=current.seat if current.seat is not None else previous.seat,
        semantic_type=(
            current.semantic_type
            if current_semantic or not previous_semantic
            else previous.semantic_type
        ),
        semantic_confirmed=current_semantic or previous_semantic,
        stack_before=(
            current.stack_before if use_current_stack else previous.stack_before
        ),
        stack_after=(
            current.stack_after if use_current_stack else previous.stack_after
        ),
        stack_delta=(
            current.stack_delta if use_current_stack else previous.stack_delta
        ),
        stack_confirmed=(
            current.stack_confirmed
            if use_current_stack
            else previous.stack_confirmed
        ),
        contribution_after=(
            current.contribution_after
            if current.contribution_after is not None
            else previous.contribution_after
        ),
        sizing_total=(
            current.sizing_total
            if current.sizing_total is not None
            else previous.sizing_total
        ),
        candidate_totals=tuple(
            sorted(set(previous.candidate_totals) | set(current.candidate_totals))
        ),
        ledger_contribution_after=(
            current.ledger_contribution_after
            if current.ledger_contribution_after is not None
            else previous.ledger_contribution_after
        ),
        pot_contribution_after=(
            current.pot_contribution_after
            if current.pot_contribution_after is not None
            else previous.pot_contribution_after
        ),
        downstream_call_target=(
            current.downstream_call_target
            if current.downstream_call_target is not None
            else previous.downstream_call_target
        ),
        final_contribution_after=(
            current.final_contribution_after
            if current.final_contribution_after is not None
            else previous.final_contribution_after
        ),
        next_hand_contribution_after=(
            current.next_hand_contribution_after
            if current.next_hand_contribution_after is not None
            else previous.next_hand_contribution_after
        ),
        uncalled_return_after=(
            current.uncalled_return_after
            if current.uncalled_return_after is not None
            else previous.uncalled_return_after
        ),
        sizing_confidence=max(
            float(previous.sizing_confidence),
            float(current.sizing_confidence),
        ),
        action_roi_changed=(
            previous.action_roi_changed or current.action_roi_changed
        ),
        visual_all_in=previous.visual_all_in or current.visual_all_in,
        source_frame_index=(
            current.source_frame_index
            if source_is_current
            else previous.source_frame_index
        ),
        merge_frame_pos=(
            current.merge_frame_pos
            if source_is_current
            else previous.merge_frame_pos
        ),
        evidence=tuple(dict.fromkeys(previous.evidence + current.evidence)),
        seat_state=(
            current.seat_state
            if current.seat_status_confirmed
            else previous.seat_state
        ),
        seat_status_confirmed=(
            previous.seat_status_confirmed or current.seat_status_confirmed
        ),
        seat_status_confidence=max(
            float(previous.seat_status_confidence),
            float(current.seat_status_confidence),
        ),
        seat_status_source_frames=tuple(
            sorted(
                set(previous.seat_status_source_frames)
                | set(current.seat_status_source_frames)
            )
        ),
    )


def _terminal_aggressor_evidence(
    *,
    actor: str,
    seat: int | None,
    prior: ActionEvidence | None,
    tracked_stack: int | None,
    aggressive_total: int,
    source_frame_index: int | None,
) -> ActionEvidence:
    """Combine settlement math with a trusted pre-action stack cap."""

    trusted_cap = None
    if prior is not None and (
        prior.stack_confirmed
        or "trusted_pre_action_stack_cap" in prior.evidence
    ):
        trusted_cap = (
            prior.stack_before
            if prior.stack_before is not None
            else prior.stack_after
        )
    if trusted_cap is None:
        trusted_cap = tracked_stack
    terminal_reasons = (
        "explicit_uncalled_return",
        "return_plus_highest_opponent_contribution",
        "uncontested_winner",
        "settlement_temporally_current",
    )
    if trusted_cap is not None:
        terminal_reasons += ("trusted_pre_action_stack_cap",)
    return ActionEvidence(
        actor=actor,
        seat=seat if seat is not None else (prior.seat if prior else None),
        stack_before=trusted_cap,
        # A pre-action cap distinguishes ordinary from all-in semantics but
        # does not fabricate a post-action observation or stack delta.
        stack_after=(
            0
            if prior is not None
            and (prior.visual_all_in or prior.stack_after == 0)
            else None
        ),
        stack_confirmed=False,
        contribution_after=int(aggressive_total),
        sizing_total=int(aggressive_total),
        sizing_confidence=1.0,
        visual_all_in=bool(prior and prior.visual_all_in),
        source_frame_index=source_frame_index,
        evidence=tuple(
            dict.fromkeys((prior.evidence if prior else ()) + terminal_reasons)
        ),
        seat_state=prior.seat_state if prior else "ACTIVE",
        seat_status_confirmed=bool(prior and prior.seat_status_confirmed),
        seat_status_confidence=(
            float(prior.seat_status_confidence) if prior else 0.0
        ),
        seat_status_source_frames=(
            prior.seat_status_source_frames if prior else ()
        ),
    )


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _number_map(row: Mapping[str, Any], key: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for raw_seat, raw_value in dict(row.get(key) or {}).items():
        seat = _safe_int(raw_seat)
        value = _safe_int(raw_value)
        if seat is not None and value is not None:
            out[int(seat)] = int(value)
    return out


def _float_map(row: Mapping[str, Any], key: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for raw_seat, raw_value in dict(row.get(key) or {}).items():
        seat = _safe_int(raw_seat)
        value = _safe_float(raw_value)
        if seat is not None and value is not None:
            out[int(seat)] = float(value)
    return out


def _value_map(row: Mapping[str, Any], key: str) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for raw_seat, value in dict(row.get(key) or {}).items():
        seat = _safe_int(raw_seat)
        if seat is not None:
            out[int(seat)] = value
    return out


def _forced_seat(hand: Mapping[str, Any], event_type: str) -> int | None:
    for event in hand.get("forced_bets") or []:
        if str(event.get("event_type") or "") == event_type:
            seat = _safe_int(event.get("actor_seat"))
            if seat is not None:
                return int(seat)
    return None


def _row_street(row: Mapping[str, Any]) -> str | None:
    value = str(row.get("street") or "").strip().lower()
    return value if value in STREETS else None


def _row_physical_street(row: Mapping[str, Any]) -> str | None:
    value = str(row.get("physical_board_street") or "").strip().lower()
    return value if value in STREETS else None


def _same_street_local_observations(
    *,
    hand: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    street: str,
    actor: str,
    seat: int | None,
    after_source_frame_index: int | None,
    before_source_frame_index: int | None,
) -> tuple[list[LocalFrameObservation], bool]:
    """Project cached primary anchors into bounded Stage 7 observations.

    ``rows`` is already restricted to one authoritative hand epoch by
    :meth:`PrimaryBettingReconstructor._rows`.  This adapter adds the stricter
    physical-street stability and temporal-side requirements.  Logical street
    comes from the current BettingRound target; physical street comes only
    from the independently cached board signal.  It never runs OCR and never
    interprets a number as a poker action.
    """

    target_street = str(street or "").strip().lower()
    if target_street not in STREETS or seat is None:
        return [], False
    hand_id = str(
        hand.get("hand_id") or hand.get("authoritative_epoch_id") or ""
    ).strip()
    epoch_id = str(hand.get("authoritative_epoch_id") or hand_id).strip()
    if not hand_id or not epoch_id:
        return [], False

    ordered = sorted(
        (
            dict(row)
            for row in rows
            if _safe_int(row.get("source_frame_index")) is not None
        ),
        key=lambda row: int(_safe_int(row.get("source_frame_index")) or 0),
    )
    safe_frames: set[int] = set()
    for index in range(1, len(ordered) - 1):
        triplet = ordered[index - 1 : index + 2]
        if all(
            _row_physical_street(row) == target_street for row in triplet
        ):
            frame = _safe_int(ordered[index].get("source_frame_index"))
            if frame is not None:
                safe_frames.add(int(frame))

    def in_gap(frame: int) -> bool:
        return (
            after_source_frame_index is None
            or int(frame) >= int(after_source_frame_index)
        ) and (
            before_source_frame_index is None
            or int(frame) <= int(before_source_frame_index)
        )

    observations: list[LocalFrameObservation] = []
    actor_action_frames: list[int] = []
    for row in ordered:
        frame = int(_safe_int(row.get("source_frame_index")) or 0)
        physical_street = _row_physical_street(row)
        stable = frame in safe_frames
        relation = (
            TemporalRelation.EVENT_VISIBLE
            if in_gap(frame)
            else TemporalRelation.UNKNOWN
        )
        sizing = _number_map(row, "sizing_candidate_by_seat").get(int(seat))
        sizing_raw = _value_map(row, "sizing_raw_text_by_seat").get(int(seat))
        sizing_confidence = _float_map(
            row, "sizing_confidence_by_seat"
        ).get(int(seat), 0.0)
        changed = bool(
            _value_map(row, "action_bet_changed_by_seat").get(int(seat))
        )
        if in_gap(frame) and (changed or sizing is not None):
            actor_action_frames.append(frame)
        if sizing is None:
            continue
        observations.append(
            LocalFrameObservation(
                hand_id=hand_id,
                hand_epoch_id=epoch_id,
                street=target_street,
                physical_street=physical_street,
                actor=str(actor),
                seat=int(seat),
                frame_index=frame,
                roi_type="action_sizing",
                fact_kind=LocalFactKind.SIZING_TOTAL,
                raw_value=str(sizing_raw or ""),
                normalized_value=int(sizing),
                confidence=float(sizing_confidence),
                temporal_relation=relation,
                hand_identity_confirmed=True,
                street_identity_confirmed=True,
                transition_ambiguous=bool(
                    physical_street == target_street and not stable
                ),
                ocr_performed=False,
                source="cached_primary_anchor_action_sizing",
            )
        )

    safe_action_frames = sorted(
        frame for frame in set(actor_action_frames) if frame in safe_frames
    )
    if safe_action_frames:
        event_start = min(safe_action_frames)
        event_end = max(safe_action_frames)

        def trusted_stack_row(
            row: Mapping[str, Any], *, before: bool
        ) -> bool:
            frame = int(_safe_int(row.get("source_frame_index")) or 0)
            state = str(
                _value_map(row, "stack_observation_state_by_seat").get(
                    int(seat), ""
                )
            ).upper()
            stack = _number_map(row, "stack_chips_by_seat").get(int(seat))
            if frame not in safe_frames or stack is None:
                return False
            if state != "VALID_STACK_OBSERVATION":
                return False
            return (
                frame < event_start and event_start - frame <= 60
                if before
                else frame > event_end and frame - event_end <= 60
            )

        before_rows = [
            row for row in ordered if trusted_stack_row(row, before=True)
        ]
        after_rows = [
            row for row in ordered if trusted_stack_row(row, before=False)
        ]
        bound_rows: list[
            tuple[dict[str, Any], LocalFactKind, TemporalRelation, str]
        ] = []
        if before_rows:
            bound_rows.append(
                (
                    max(
                        before_rows,
                        key=lambda row: int(
                            _safe_int(row.get("source_frame_index")) or 0
                        ),
                    ),
                    LocalFactKind.STACK_BEFORE,
                    TemporalRelation.BEFORE_ACTION,
                    "stack_before",
                )
            )
        if after_rows:
            bound_rows.append(
                (
                    min(
                        after_rows,
                        key=lambda row: int(
                            _safe_int(row.get("source_frame_index")) or 0
                        ),
                    ),
                    LocalFactKind.STACK_AFTER,
                    TemporalRelation.AFTER_ACTION,
                    "stack_after",
                )
            )
        for row, fact, relation, roi_type in bound_rows:
            frame = int(_safe_int(row.get("source_frame_index")) or 0)
            stack = int(
                _number_map(row, "stack_chips_by_seat")[int(seat)]
            )
            parser_confidence = float(
                _float_map(row, "stack_confidence_by_seat").get(
                    int(seat), 0.0
                )
            )
            observations.append(
                LocalFrameObservation(
                    hand_id=hand_id,
                    hand_epoch_id=epoch_id,
                    street=target_street,
                    physical_street=_row_physical_street(row),
                    actor=str(actor),
                    seat=int(seat),
                    frame_index=frame,
                    roi_type=roi_type,
                    fact_kind=fact,
                    raw_value=str(stack),
                    normalized_value=stack,
                    # stack_chips_by_seat is emitted only for stack_trusted
                    # SeatInfo values; retain the parser score but do not let
                    # its cache-reuse default erase that explicit trust gate.
                    confidence=max(0.9, parser_confidence),
                    temporal_relation=relation,
                    hand_identity_confirmed=True,
                    street_identity_confirmed=True,
                    transition_ambiguous=False,
                    ocr_performed=False,
                    source="cached_primary_anchor_temporally_bound_stack",
                )
            )

    boundary_safe = any(
        frame in safe_frames and in_gap(frame)
        for frame in (
            int(_safe_int(row.get("source_frame_index")) or 0)
            for row in ordered
        )
    )
    return observations, bool(boundary_safe)


def _stage6_transition_chip_constraints(
    *,
    hand: Mapping[str, Any],
    model: BettingRound,
    row: Mapping[str, Any],
    row_stack_evidence: Mapping[int, Mapping[str, Any]],
    player_to_seat: Mapping[str, int],
    canonical_stacks: Mapping[str, int | None],
    trusted_pot: int | None,
    pot_evidence_confident: bool,
) -> list[HypothesisChipConstraints]:
    """Build hard constraints only from the already cached transition row.

    No OCR or action interpretation occurs here.  A stack anchor requires the
    existing identity-bound fresh observation contract; a pot anchor requires
    the existing calibrated/timing-safe pot gate.  Missing trust fields merely
    withhold the constraint.
    """

    pending = sorted(model.pending_responders & model.eligible_players)
    constraints: list[HypothesisChipConstraints] = []
    for actor in pending:
        seat = player_to_seat.get(actor)
        stack_row = dict(row_stack_evidence.get(int(seat), {})) if seat is not None else {}
        stack_value = _safe_int(
            stack_row.get("certified_after")
            if bool(stack_row.get("certified"))
            else stack_row.get("after")
        )
        identity_actor = str(stack_row.get("identity_actor") or "").strip()
        stack_trusted = bool(
            seat is not None
            and stack_value is not None
            and bool(stack_row.get("certified"))
            and bool(stack_row.get("confirmed"))
            and str(stack_row.get("provenance") or "")
            == "current_epoch_fresh_stack_ocr_pair"
            and identity_actor == actor
        )
        anchors: list[TrustedChipAnchor] = []
        if stack_trusted:
            anchors.append(
                TrustedChipAnchor(
                    anchor_id=(
                        f"{hand.get('authoritative_epoch_id') or hand.get('hand_id')}:"
                        f"{model.street}:{actor}:stack:"
                        f"{_safe_int(row.get('source_frame_index'))}"
                    ),
                    kind="STACK",
                    value=int(stack_value),
                    actor=actor,
                    seat=int(seat),
                    phase="SAME_HAND_FUTURE_STACK",
                    source="cached_identity_bound_transition_stack",
                    confidence=max(
                        0.75, float(_safe_float(stack_row.get("confidence")) or 0.0)
                    ),
                    timing_proven=True,
                    identity_continuity_proven=True,
                    complete_accounting=True,
                )
            )
        if actor == model.next_actor() and pot_evidence_confident and trusted_pot is not None:
            anchors.append(
                TrustedChipAnchor(
                    anchor_id=(
                        f"{hand.get('authoritative_epoch_id') or hand.get('hand_id')}:"
                        f"{model.street}:pot:{_safe_int(row.get('source_frame_index'))}"
                    ),
                    kind="POT",
                    value=int(trusted_pot),
                    actor=None,
                    phase="STREET_TRANSITION_POT",
                    source="cached_calibrated_transition_pot",
                    confidence=1.0,
                    timing_proven=True,
                    identity_continuity_proven=True,
                    complete_accounting=True,
                )
            )
        if not anchors:
            continue
        constraints.append(
            HypothesisChipConstraints(
                hand_id=str(hand.get("hand_id") or ""),
                epoch_id=(
                    str(hand.get("authoritative_epoch_id") or "").strip() or None
                ),
                street=model.street,
                actor=actor,
                seat=seat,
                canonical_start_stack=_safe_int(canonical_stacks.get(actor)),
                anchors=tuple(anchors),
                allow_amount_derivation=True,
                single_missing_action=len(pending) == 1,
                source="primary_cached_transition_chip_constraints",
            )
        )
    return constraints


def _street_transition_decision(
    *,
    current_street: str,
    observed_street: str,
    model: BettingRound,
) -> dict[str, Any]:
    """Classify physical street evidence without mutating betting state."""

    current_index = STREETS.index(current_street)
    observed_index = STREETS.index(observed_street)
    pending = sorted(
        str(player)
        for player in (model.pending_responders & model.eligible_players)
    )
    evidence = {
        "current_street": current_street,
        "observed_street": observed_street,
        "round_closed": bool(model.closed),
        "pending_responders": pending,
        "eligible_players": sorted(str(player) for player in model.eligible_players),
        "all_in_lock": bool(model.all_in_lock),
    }
    if observed_index == current_index:
        return {
            **evidence,
            "decision": "IGNORED_DUPLICATE",
            "reason": "same_street_observation",
        }
    if observed_index < current_index:
        return {
            **evidence,
            "decision": "IGNORED_STALE",
            "reason": "observed_street_precedes_authoritative_street",
        }
    if observed_index != current_index + 1:
        return {
            **evidence,
            "decision": "REJECTED_STRUCTURAL_GAP",
            "reason": "non_adjacent_street_observation",
        }
    if not model.closed or pending:
        return {
            **evidence,
            "decision": "REJECTED_PREVIOUS_ROUND_OPEN",
            "reason": "previous_betting_round_not_closed",
        }
    return {
        **evidence,
        "decision": "APPLIED",
        "reason": "adjacent_street_after_closed_betting_round",
    }


def _aggressive_settlement_conflicts(
    events: Sequence[Mapping[str, Any]],
    settlement_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reject terminal aggression that no payout/return can explain."""

    payout_types = {
        "wins_main_pot",
        "collected_main_pot",
        "collected_main_pot_with_hand",
        "wins_side_pot",
        "collected_side_pot",
    }
    authoritative = {"APPLIED", "ALREADY_APPLIED"}
    unusable_observation_statuses = {
        "REJECTED_WRONG_HAND",
        "REJECTED_NO_SOURCE_EVIDENCE",
        "UNRESOLVED_ACTOR",
        "UNRESOLVED_NUMERIC",
    }
    # A current, source-backed payout remains downstream evidence even when
    # its amount cannot yet be admitted to the ledger.  In reconstruction that
    # amount mismatch is often precisely the evidence that a mandatory action
    # is absent.  It must not be silently discarded before the missing slot is
    # tested.
    payout_total = sum(
        int(_safe_int(row.get("resolved_amount")) or 0)
        for row in settlement_rows
        if str(row.get("event_type") or "") in payout_types
        and str(row.get("settlement_status") or "")
        not in unusable_observation_statuses
    )
    supported_return_total = sum(
        int(_safe_int(row.get("resolved_amount")) or 0)
        for row in settlement_rows
        if str(row.get("event_type") or "") == "uncalled_bet_returned"
        and str(row.get("settlement_status") or "") in authoritative
    )
    explainable = int(payout_total + supported_return_total)
    conflicts: list[dict[str, Any]] = []
    if payout_total > 0:
        for event in events:
            semantic = str(event.get("semantic_action") or "").upper()
            if semantic not in {
                "BET",
                "BET_ALL_IN",
                "RAISE_TO",
                "RAISE_TO_ALL_IN",
            }:
                continue
            contribution = int(_safe_int(event.get("incremental_amount")) or 0)
            if contribution <= explainable:
                continue
            conflicts.append(
                {
                    "code": (
                        "AGGRESSIVE_CONTRIBUTION_EXCEEDS_EXPLAINABLE_FINAL_POT"
                    ),
                    "actor": event.get("actor"),
                    "actor_seat": _safe_int(event.get("actor_seat")),
                    "street": event.get("street"),
                    "aggressive_increment": contribution,
                    "aggressive_total": _safe_int(
                        event.get("total_street_contribution")
                    ),
                    "source_frame_index": _safe_int(
                        event.get("source_frame_index")
                    ),
                    "sizing_raw_text": event.get("sizing_raw_text"),
                    "sizing_candidate": _safe_int(
                        event.get("sizing_candidate")
                    ),
                    "observed_payout_total": int(payout_total),
                    "supported_return_total": int(supported_return_total),
                    "explainable_terminal_chips": explainable,
                }
            )
    return {
        "status": "CONTRADICTED" if conflicts else (
            "SUPPORTED" if payout_total > 0 else "UNRESOLVED_NO_PAYOUT"
        ),
        "observed_payout_total": int(payout_total),
        "supported_return_total": int(supported_return_total),
        "explainable_terminal_chips": explainable,
        "conflicts": conflicts,
    }


def _latest_terminal_evidence_cluster(
    rows: Sequence[Mapping[str, Any]],
    *,
    source_fps: float | None = None,
    window_sec: float = 3.0,
) -> list[dict[str, Any]]:
    """Keep the latest compact return/payout cluster.

    Completed-hand chat remains visible after a new PokerDom hand starts, so
    epoch membership alone does not make a repeated payout current.  Returns,
    main/side-pot payouts and split payouts belonging to one settlement occur
    in one bounded cluster.  When framed evidence exists, unframed rows cannot
    outrank it.
    """

    normalized = [dict(row) for row in rows if isinstance(row, Mapping)]
    framed = [
        (frame, row)
        for row in normalized
        if (frame := _safe_int(row.get("source_frame_index"))) is not None
    ]
    if not framed:
        return normalized
    latest_frame = max(frame for frame, _ in framed)
    fps = float(source_fps) if source_fps and source_fps > 0 else 20.0
    window_frames = max(1, int(round(fps * max(1.0, float(window_sec)))))
    lower_bound = int(latest_frame - window_frames)
    return [row for frame, row in framed if int(frame) >= lower_bound]


def _model_stacks_before_reflected_forced_bets(
    hand: Mapping[str, Any],
) -> dict[str, int | None]:
    """Convert post-forced visual stacks to pre-forced engine stacks."""

    stacks: dict[str, int | None] = {
        str(actor): (_safe_int(value) if value is not None else None)
        for actor, value in dict(hand.get("starting_stacks") or {}).items()
        if str(actor or "").strip()
    }
    reflected = bool(
        (hand.get("hand_start_stack_baseline") or {}).get(
            "forced_bets_already_reflected"
        )
    )
    if not reflected:
        return stacks
    # During early reconstruction ``starting_stacks`` can still contain a
    # pre-blind math seed, while the finalized hand later exposes the visual
    # post-forced value.  The baseline certificate is stable across both
    # phases, so prefer its actual table observation before adding forced bets
    # back for the rules engine.
    for raw in dict(
        (hand.get("hand_start_stack_baseline") or {}).get("seats") or {}
    ).values():
        if not isinstance(raw, Mapping):
            continue
        actor = str(raw.get("nickname") or "").strip()
        observed = _safe_int(raw.get("observed_visual_stack"))
        if actor in stacks and observed is not None:
            stacks[actor] = int(observed)
    for event in hand.get("forced_bets") or []:
        if not isinstance(event, Mapping):
            continue
        actor = str(event.get("actor") or "").strip()
        amount = _safe_int(event.get("amount"))
        if (
            actor not in stacks
            or stacks[actor] is None
            or amount is None
            or amount <= 0
        ):
            continue
        stacks[actor] = int(stacks[actor] or 0) + int(amount)
    return stacks


def _recover_seat_bound_action(
    model: BettingRound,
    *,
    expected_actor: str,
    expected_seat: int,
    rejected_event: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    source_actions: Sequence[Mapping[str, Any]],
    window_after_frame: int | None,
    window_before_frame: int | None,
    explainable_terminal_chips: int | None,
) -> dict[str, Any]:
    """Reconsider actor-specific evidence after transactional rollback.

    Values are never moved between seats.  The returned hypothesis is legal in
    a clone of ``model`` and must fit the terminal settlement bound.  The caller
    remains responsible for applying it and rebuilding the dependent suffix.
    """

    actor = str(expected_actor)
    seat = int(expected_seat)
    player = model.players.get(actor)
    audit: dict[str, Any] = {
        "status": "SIZING_UNRESOLVED",
        "expected_actor": actor,
        "expected_actor_seat": seat,
        "rejected_observation": dict(rejected_event),
        "bad_sizing": _safe_int(rejected_event.get("raise_to"))
        or _safe_int(rejected_event.get("total_street_contribution"))
        or _safe_int(rejected_event.get("incremental_amount")),
        "window_after_frame": window_after_frame,
        "window_before_frame": window_before_frame,
        "candidate_evidence": [],
        "rejected_candidates": [],
        "cross_seat_observations": [],
        "replacement_sizing": None,
        "source_frames": [],
        "hypothesis": None,
    }
    if player is None or model.next_actor() != actor:
        audit["rejected_candidates"].append(
            {
                "reason": "EXPECTED_ACTOR_STATE_MISMATCH",
                "model_expected_actor": model.next_actor(),
            }
        )
        return audit

    contribution = int(player.street_contribution)
    target = int(model.current_target)
    bad_total = _safe_int(audit["bad_sizing"])
    by_total: dict[int, dict[str, Any]] = {}

    def in_window(frame: int | None) -> bool:
        if frame is None:
            return True
        if window_after_frame is not None and frame <= int(window_after_frame):
            return False
        if window_before_frame is not None and frame > int(window_before_frame):
            return False
        return True

    def add(total: int | None, *, method: str, frame: int | None, evidence: Any) -> None:
        if total is None or int(total) <= contribution:
            return
        value = int(total)
        row = by_total.setdefault(
            value,
            {"total": value, "methods": set(), "source_frames": set(), "evidence": []},
        )
        row["methods"].add(str(method))
        if frame is not None:
            row["source_frames"].add(int(frame))
        row["evidence"].append(evidence)

    for raw in rows:
        if str(_row_street(raw) or model.street) != str(model.street):
            continue
        frame = _safe_int(raw.get("source_frame_index"))
        if not in_window(frame):
            continue
        sizing = _number_map(raw, "sizing_candidate_by_seat")
        raw_text = _value_map(raw, "sizing_raw_text_by_seat")
        confidence = _float_map(raw, "sizing_confidence_by_seat")
        changed = _value_map(raw, "action_bet_changed_by_seat")
        for observed_seat, value in sizing.items():
            if observed_seat != seat:
                audit["cross_seat_observations"].append(
                    {
                        "seat": int(observed_seat),
                        "actor": None,
                        "value": int(value),
                        "source_frame_index": frame,
                        "disposition": "NOT_REBOUND_TO_EXPECTED_ACTOR",
                    }
                )
                continue
            if (
                not bool(changed.get(seat))
                or float(confidence.get(seat, 0.0)) < 0.45
                or not _numeric_grouping_valid(raw_text.get(seat))
            ):
                audit["rejected_candidates"].append(
                    {
                        "total": int(value),
                        "source_frame_index": frame,
                        "reason": "SEAT_ROI_NOT_STABLE_OR_READABLE",
                    }
                )
                continue
            add(
                int(value),
                method="seat_action_bet_roi",
                frame=frame,
                evidence={
                    "seat": seat,
                    "raw_text": raw_text.get(seat),
                    "confidence": float(confidence.get(seat, 0.0)),
                },
            )

        stack_deltas = _number_map(raw, "stack_delta_by_seat")
        if int(stack_deltas.get(seat, 0)) < 0:
            add(
                contribution + abs(int(stack_deltas[seat])),
                method="same_seat_stack_delta",
                frame=frame,
                evidence={"seat": seat, "stack_delta": int(stack_deltas[seat])},
            )

    for source in source_actions:
        if str(source.get("actor") or "") != actor:
            continue
        actor_seat = _safe_int(source.get("actor_seat"))
        if actor_seat is not None and int(actor_seat) != seat:
            audit["rejected_candidates"].append(
                {
                    "reason": "SOURCE_ACTION_SEAT_MISMATCH",
                    "actor": actor,
                    "actor_seat": actor_seat,
                    "expected_seat": seat,
                }
            )
            continue
        if str(source.get("source_street") or "") != str(model.street):
            continue
        frame = _safe_int(source.get("event_source_frame"))
        if not in_window(frame):
            continue
        amount = _safe_int(source.get("amount"))
        event_type = str(source.get("event_type") or "").lower()
        if amount is None or amount <= 0:
            continue
        total = (
            contribution + int(amount)
            if event_type in {"calls", "calls_all_in"}
            else int(amount)
        )
        add(
            total,
            method="actor_bound_source_action",
            frame=frame,
            evidence={
                "candidate_id": source.get("candidate_id"),
                "event_type": event_type,
                "actor": actor,
                "actor_seat": actor_seat,
                "amount": int(amount),
            },
        )

    survivors: list[tuple[int, int, ActionHypothesis, dict[str, Any]]] = []
    for total, candidate in sorted(by_total.items()):
        public_candidate = {
            "total": int(total),
            "methods": sorted(candidate["methods"]),
            "source_frames": sorted(candidate["source_frames"]),
            "evidence": list(candidate["evidence"]),
        }
        audit["candidate_evidence"].append(public_candidate)
        if bad_total is not None and int(total) == int(bad_total):
            audit["rejected_candidates"].append(
                {**public_candidate, "reason": "ORIGINAL_CONTRADICTED_SIZING"}
            )
            continue
        incremental = int(total - contribution)
        if (
            explainable_terminal_chips is not None
            and int(explainable_terminal_chips) > 0
            and incremental > int(explainable_terminal_chips)
        ):
            audit["rejected_candidates"].append(
                {**public_candidate, "reason": "EXCEEDS_TERMINAL_SETTLEMENT_BOUND"}
            )
            continue
        if target == 0:
            semantic = SemanticType.BET
            amount_for_model = incremental
        elif total == target and target > contribution:
            semantic = SemanticType.CALL
            amount_for_model = incremental
        elif total > target:
            semantic = SemanticType.RAISE_TO
            amount_for_model = total
        else:
            audit["rejected_candidates"].append(
                {**public_candidate, "reason": "NOT_A_LEGAL_PROGRESSING_TOTAL"}
            )
            continue
        branch = deepcopy(model)
        applied = branch.apply(semantic, actor, amount_for_model)
        if applied.status is not ValidationStatus.SUPPORTED:
            audit["rejected_candidates"].append(
                {
                    **public_candidate,
                    "reason": "RULES_ILLEGAL_AFTER_ROLLBACK",
                    "contradictions": list(applied.contradictions),
                }
            )
            continue
        methods = set(candidate["methods"])
        score = (
            3 * ("actor_bound_source_action" in methods)
            + 2 * ("seat_action_bet_roi" in methods)
            + 2 * ("same_seat_stack_delta" in methods)
            + min(2, len(candidate["source_frames"]) - 1)
        )
        hypothesis = ActionHypothesis(
            actor=actor,
            seat=seat,
            semantic_type=semantic,
            amount_for_model=amount_for_model,
            incremental_amount=incremental,
            contribution_before=contribution,
            contribution_after=total,
            current_bet_before=target,
            owed_before=max(0, target - contribution),
            stack_before=player.stack_remaining,
            stack_after=(
                None
                if player.stack_remaining is None
                else int(player.stack_remaining - incremental)
            ),
            evidence=tuple(
                ["expected_actor", "same_seat_action_window", "settlement_bound"]
                + sorted(methods)
            ),
            reason_code="RECOVERED_AFTER_CONTRADICTED_ACTOR_SIZING",
        )
        survivors.append((score, total, hypothesis, public_candidate))

    if not survivors:
        return audit
    survivors.sort(key=lambda row: (-row[0], row[1]))
    best_score = survivors[0][0]
    best = [row for row in survivors if row[0] == best_score]
    if len({row[1] for row in best}) != 1 or best_score < 3:
        audit["rejected_candidates"].append(
            {
                "reason": "MULTIPLE_OR_WEAK_REPLACEMENT_SIZINGS",
                "best_score": best_score,
                "totals": [row[1] for row in best],
            }
        )
        return audit
    _, total, hypothesis, public_candidate = best[0]
    audit.update(
        {
            "status": "RECOVERED",
            "replacement_sizing": int(total),
            "source_frames": list(public_candidate["source_frames"]),
            "hypothesis": hypothesis,
        }
    )
    return audit


def _recover_ordered_suffix_to_return_aggressor(
    model: BettingRound,
    *,
    street_events: Sequence[Mapping[str, Any]],
    seat_by_actor: Mapping[str, int],
    return_actor: str | None,
    return_amount: int | None,
    winner_actor: str | None,
    window_after_frame: int | None,
    window_before_frame: int | None,
    explainable_terminal_chips: int | None,
) -> dict[str, Any]:
    """Replay actor-bound folds until an uncalled-return equation is legal.

    This is the cross-actor recovery path needed when a stale observation was
    bound to an early seat but the real aggressor acts later in the same orbit.
    It never transfers a numeric ROI between seats.  Earlier actors advance
    only through their own canonical fold observations; the replacement raise
    is admitted only when the same actor is both the supported return recipient
    and the uncontested winner.
    """

    audit: dict[str, Any] = {
        "status": "SIZING_UNRESOLVED",
        "candidate_evidence": [],
        "rejected_candidates": [],
        "replacement_sizing": None,
        "source_frames": [],
        "hypothesis": None,
        "sequence": [],
        "recovery_method": (
            "ordered_actor_replay+uncalled_return_equation"
        ),
    }
    actor = str(return_actor or "").strip()
    winner = str(winner_actor or "").strip()
    unmatched = _safe_int(return_amount)
    if (
        not actor
        or actor != winner
        or actor not in model.players
        or unmatched is None
        or unmatched <= 0
    ):
        audit["rejected_candidates"].append(
            {
                "reason": "RETURN_AGGRESSOR_NOT_UNIQUELY_SETTLEMENT_BOUND",
                "return_actor": actor or None,
                "winner_actor": winner or None,
                "return_amount": unmatched,
            }
        )
        return audit

    def event_frame(event: Mapping[str, Any]) -> int | None:
        source = event.get("source")
        return _safe_int(event.get("source_frame_index")) or _safe_int(
            source.get("source_frame_index")
            if isinstance(source, Mapping)
            else None
        )

    def in_window(frame: int | None) -> bool:
        if frame is None:
            return False
        if window_after_frame is not None and frame <= int(window_after_frame):
            return False
        if window_before_frame is not None and frame > int(window_before_frame):
            return False
        return True

    fold_by_actor: dict[str, list[Mapping[str, Any]]] = {}
    for event in street_events:
        if str(event.get("event_type") or "").strip().lower() != "folds":
            continue
        event_actor = str(event.get("actor") or "").strip()
        frame = event_frame(event)
        if event_actor in model.players and in_window(frame):
            fold_by_actor.setdefault(event_actor, []).append(event)

    branch = deepcopy(model)
    sequence: list[ActionHypothesis] = []
    frames: list[int] = []
    for _ in range(len(branch.players) + 2):
        expected = branch.next_actor()
        if expected is None:
            break
        expected = str(expected)
        player = branch.players[expected]
        contribution = int(player.street_contribution)
        target = int(branch.current_target)
        if expected == actor:
            total = int(target + unmatched)
            incremental = int(total - contribution)
            if incremental <= 0:
                audit["rejected_candidates"].append(
                    {
                        "reason": "RETURN_EQUATION_NON_PROGRESSING",
                        "target": target,
                        "return_amount": unmatched,
                        "actor_contribution": contribution,
                    }
                )
                return audit
            if (
                explainable_terminal_chips is not None
                and int(explainable_terminal_chips) > 0
                and incremental
                > int(explainable_terminal_chips) + int(unmatched)
            ):
                audit["rejected_candidates"].append(
                    {
                        "reason": "RETURN_EQUATION_EXCEEDS_SETTLEMENT_BOUND",
                        "incremental": incremental,
                    }
                )
                return audit
            applied = branch.apply(
                SemanticType.RAISE_TO, expected, int(total)
            )
            if applied.status is not ValidationStatus.SUPPORTED:
                audit["rejected_candidates"].append(
                    {
                        "reason": "RETURN_EQUATION_RULES_ILLEGAL",
                        "contradictions": list(applied.contradictions),
                    }
                )
                return audit
            hypothesis = ActionHypothesis(
                actor=expected,
                seat=_safe_int(seat_by_actor.get(expected)),
                semantic_type=SemanticType.RAISE_TO,
                amount_for_model=int(total),
                incremental_amount=incremental,
                contribution_before=contribution,
                contribution_after=int(total),
                current_bet_before=target,
                owed_before=max(0, target - contribution),
                stack_before=player.stack_remaining,
                stack_after=(
                    None
                    if player.stack_remaining is None
                    else int(player.stack_remaining - incremental)
                ),
                evidence=(
                    "expected_actor_after_ordered_replay",
                    "same_actor_uncalled_return",
                    "same_actor_uncontested_winner",
                    "uncalled_return_raise_equation",
                ),
                reason_code=(
                    "RECOVERED_RAISE_TO_FROM_UNCALLED_RETURN"
                ),
            )
            sequence.append(hypothesis)
            audit["candidate_evidence"].append(
                {
                    "actor": expected,
                    "seat": seat_by_actor.get(expected),
                    "total": int(total),
                    "current_target": target,
                    "uncalled_return": int(unmatched),
                    "equation": "raise_to=current_target+uncalled_return",
                }
            )
            audit.update(
                {
                    "status": "RECOVERED",
                    "replacement_sizing": int(total),
                    "source_frames": sorted(set(frames)),
                    "hypothesis": hypothesis,
                    "sequence": sequence,
                }
            )
            return audit

        folds = sorted(
            fold_by_actor.get(expected, []),
            key=lambda event: event_frame(event) or 10**12,
        )
        if not folds:
            audit["rejected_candidates"].append(
                {
                    "reason": "ORDERED_REPLAY_EXPECTED_ACTOR_UNPROVEN",
                    "expected_actor": expected,
                    "expected_seat": seat_by_actor.get(expected),
                }
            )
            return audit
        fold_event = folds[0]
        frame = event_frame(fold_event)
        applied = branch.apply(SemanticType.FOLD, expected)
        if applied.status is not ValidationStatus.SUPPORTED:
            audit["rejected_candidates"].append(
                {
                    "reason": "ORDERED_REPLAY_FOLD_RULES_ILLEGAL",
                    "expected_actor": expected,
                    "contradictions": list(applied.contradictions),
                }
            )
            return audit
        if frame is not None:
            frames.append(int(frame))
        sequence.append(
            ActionHypothesis(
                actor=expected,
                seat=_safe_int(seat_by_actor.get(expected)),
                semantic_type=SemanticType.FOLD,
                amount_for_model=None,
                incremental_amount=0,
                contribution_before=contribution,
                contribution_after=contribution,
                current_bet_before=target,
                owed_before=max(0, target - contribution),
                stack_before=player.stack_remaining,
                stack_after=player.stack_remaining,
                evidence=(
                    "expected_actor",
                    "actor_bound_fold_source",
                    "ordered_suffix_replay",
                ),
                reason_code=(
                    "RECOVERED_PREFIX_FOLD_FROM_ACTOR_BOUND_SOURCE"
                ),
            )
        )
        audit["candidate_evidence"].append(
            {
                "actor": expected,
                "seat": seat_by_actor.get(expected),
                "semantic_action": "FOLD",
                "source_frame_index": frame,
            }
        )

    audit["rejected_candidates"].append(
        {"reason": "ORDERED_REPLAY_DID_NOT_REACH_RETURN_ACTOR"}
    )
    return audit


def _replay_primary_tail_from_checkpoint(
    *,
    initial_model: BettingRound,
    events: Sequence[Mapping[str, Any]],
    target_street: str,
    postflop_order: Sequence[str],
    seat_by_actor: Mapping[str, int],
    hand_id: str,
    completion_engine: BettingRoundReconstructionEngine,
    prior_slots: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay the accepted tail from the last reliable hand-start state.

    This is the backward-revisit commit boundary.  It never edits a prior slot
    inside stale future state: every accepted event is reapplied in order to a
    fresh clone of ``initial_model``.  A DIRECT or previously accepted DERIVED
    event that no longer validates aborts the rebuild.
    """

    replay = deepcopy(initial_model)
    rebuilt_slots: list[MandatoryMissingActionSlot] = []
    trace: list[dict[str, Any]] = []
    previous_event: dict[str, Any] | None = None
    target = str(target_street or "preflop").lower()

    def advance_to(street: str) -> dict[str, Any] | None:
        requested = str(street or "").lower()
        if requested not in STREETS or replay.street not in STREETS:
            return {
                "reason_code": "REPLAY_STREET_UNKNOWN",
                "current_street": replay.street,
                "requested_street": requested,
            }
        while STREETS.index(replay.street) < STREETS.index(requested):
            if not replay.closed or replay.hand_result:
                return {
                    "reason_code": "REPLAY_STREET_TRANSITION_WITH_OPEN_ROUND",
                    "current_street": replay.street,
                    "requested_street": requested,
                    "pending_responders": sorted(replay.pending_responders),
                }
            next_street = STREETS[STREETS.index(replay.street) + 1]
            first = next(
                (
                    name
                    for name in postflop_order
                    if name in replay.eligible_players
                ),
                None,
            )
            replay.start_new_street(
                next_street,
                action_order=postflop_order,
                first_actor=first,
            )
        if replay.street != requested:
            return {
                "reason_code": "REPLAY_STREET_WENT_BACKWARD",
                "current_street": replay.street,
                "requested_street": requested,
            }
        return None

    for event_index, raw_event in enumerate(events):
        event = dict(raw_event)
        street = str(event.get("street") or replay.street).lower()
        transition_error = advance_to(street)
        if transition_error is not None:
            return {
                "status": "REJECTED",
                "reason": transition_error,
                "trace": trace,
            }
        actor = str(event.get("actor") or "").strip()
        semantic_raw = str(event.get("semantic_action") or "").upper()
        try:
            semantic = SemanticType(semantic_raw)
        except ValueError:
            return {
                "status": "REJECTED",
                "reason": {
                    "reason_code": "REPLAY_SEMANTIC_UNKNOWN",
                    "semantic_action": semantic_raw,
                    "event_index": event_index,
                },
                "trace": trace,
            }
        expected = replay.next_actor()
        if expected != actor:
            return {
                "status": "REJECTED",
                "reason": {
                    "reason_code": "REPLAY_DIRECT_OR_DERIVED_ACTOR_CONFLICT",
                    "event_index": event_index,
                    "expected_actor": expected,
                    "observed_actor": actor,
                    "event": event,
                },
                "trace": trace,
            }
        amount = (
            _safe_int(event.get("raise_to"))
            if semantic in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
            else _safe_int(event.get("incremental_amount"))
            if semantic
            in {
                SemanticType.CALL,
                SemanticType.CALL_ALL_IN,
                SemanticType.BET,
                SemanticType.BET_ALL_IN,
                SemanticType.ALL_IN,
            }
            else None
        )
        before = replay.public()
        slot = None
        if str(event.get("derivation_category") or "") == "DERIVED_MISSING_SLOT":
            slot = completion_engine.materialize_slot(
                replay,
                hand_id=hand_id,
                seat_by_actor=seat_by_actor,
                action_order_index=event_index,
                source_gap_boundaries={
                    "after_source_frame_index": (
                        previous_event.get("source_frame_index")
                        if previous_event is not None
                        else None
                    ),
                    "before_source_frame_index": event.get(
                        "source_frame_index"
                    ),
                    "rebuild_source": "HAND_START_AUTHORITATIVE_BETTING_STATE",
                },
                previous_canonical_action=previous_event,
                next_observed_event={
                    "type": "CANONICAL_TAIL_REPLAY",
                    "source_frame_index": event.get("source_frame_index"),
                },
                evidence={
                    "actor": actor,
                    "seat": event.get("actor_seat"),
                    "stack_before": event.get("stack_before"),
                    "stack_after": event.get("stack_after"),
                    "stack_delta": event.get("stack_delta"),
                    "stack_confirmed": event.get("stack_before") is not None,
                    "contribution_after": event.get(
                        "total_street_contribution"
                    ),
                    "sizing_total": (
                        event.get("raise_to")
                        if semantic
                        in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
                        else event.get("total_street_contribution")
                    ),
                    "evidence": list(event.get("evidence") or []),
                },
            )
        candidate = deepcopy(replay)
        stack_before = _safe_int(event.get("stack_before"))
        if stack_before is not None:
            candidate.players[actor].stack_remaining = int(stack_before)
        applied = candidate.apply(semantic, actor, amount)
        trace.append(
            {
                "event_index": event_index,
                "street": street,
                "actor": actor,
                "semantic_action": semantic.value,
                "amount_for_model": amount,
                "provenance_status": event.get("provenance_status"),
                "state_before": before,
                "apply_status": applied.status.value,
                "state_after": candidate.public(),
            }
        )
        if applied.status is not ValidationStatus.SUPPORTED:
            return {
                "status": "REJECTED",
                "reason": {
                    "reason_code": "REPLAY_ACCEPTED_EVENT_NOT_SUPPORTED",
                    "event_index": event_index,
                    "event": event,
                    "validation": applied.to_dict(),
                },
                "trace": trace,
            }
        replay = candidate
        if slot is not None:
            hypothesis = ActionHypothesis(
                actor=actor,
                seat=_safe_int(event.get("actor_seat")),
                semantic_type=semantic,
                amount_for_model=amount,
                incremental_amount=int(
                    applied.contribution_after - applied.contribution_before
                ),
                contribution_before=int(applied.contribution_before),
                contribution_after=int(applied.contribution_after),
                current_bet_before=int(applied.target_before),
                owed_before=max(
                    0,
                    int(applied.target_before - applied.contribution_before),
                ),
                stack_before=stack_before,
                stack_after=_safe_int(event.get("stack_after")),
                evidence=tuple(str(row) for row in event.get("evidence") or ()),
                automatic=bool(event.get("automatic")),
                seat_state=(
                    str(event.get("seat_state"))
                    if event.get("seat_state") is not None
                    else None
                ),
            )
            slot.final_resolution = hypothesis.public()
            slot.provenance = "DERIVED_MISSING_SLOT"
            slot.confidence = float(event.get("sizing_confidence") or 0.82)
            slot.blocker = False
            slot.automatic = bool(hypothesis.automatic)
            slot.fixpoint_iteration = _safe_int(
                event.get("fixpoint_iteration")
            )
            slot.missing_evidence_requirements = []
            rebuilt_slots.append(slot)
        previous_event = event

    transition_error = advance_to(target)
    if transition_error is not None:
        return {
            "status": "REJECTED",
            "reason": transition_error,
            "trace": trace,
        }
    if not replay.closed and replay.next_actor() is not None:
        expected = str(replay.next_actor())
        matching_prior = next(
            (
                dict(slot)
                for slot in prior_slots
                if isinstance(slot, Mapping)
                and bool(slot.get("blocker"))
                and str(slot.get("street") or "") == replay.street
                and str(slot.get("actor") or "") == expected
                and _safe_int(slot.get("current_bet"))
                == int(replay.current_target)
                and _safe_int(slot.get("actor_contribution"))
                == int(replay.players[expected].street_contribution)
            ),
            None,
        )
        final_slot = completion_engine.materialize_slot(
            replay,
            hand_id=hand_id,
            seat_by_actor=seat_by_actor,
            action_order_index=len(events),
            source_gap_boundaries=(
                matching_prior.get("source_gap_boundaries")
                if matching_prior is not None
                else {"before": "END_OF_REBUILT_TAIL"}
            ),
            previous_canonical_action=previous_event,
            next_observed_event=(
                matching_prior.get("next_observed_event")
                if matching_prior is not None
                else {"type": "END_OF_REBUILT_TAIL"}
            ),
            evidence=(
                (matching_prior.get("evidence") or [None])[0]
                if matching_prior is not None
                and list(matching_prior.get("evidence") or [])
                else None
            ),
        )
        if final_slot is not None:
            final_slot.provenance = (
                str(matching_prior.get("provenance") or "UNRESOLVED")
                if matching_prior is not None
                else "UNRESOLVED"
            )
            final_slot.rejection_reasons = list(
                matching_prior.get("rejection_reasons") or []
            ) if matching_prior is not None else []
            final_slot.fixpoint_iteration = _safe_int(
                matching_prior.get("fixpoint_iteration")
            ) if matching_prior is not None else 1
            rebuilt_slots.append(final_slot)

    return {
        "status": "SUPPORTED",
        "model": replay,
        "slots": rebuilt_slots,
        "trace": trace,
        "reason": None,
    }


def _row_time(row: Mapping[str, Any], *, source_fps: float | None) -> float | None:
    for key in ("timestamp_sec", "source_timestamp_sec"):
        value = _safe_float(row.get(key))
        if value is not None:
            return float(value)
    frame = _safe_int(row.get("source_frame_index"))
    if frame is not None and source_fps is not None and source_fps > 0:
        return float(frame) / float(source_fps)
    return None


def _event_type(semantic: SemanticType) -> str:
    return {
        SemanticType.FOLD: "folds",
        SemanticType.CHECK: "checks",
        SemanticType.CALL: "calls",
        SemanticType.CALL_ALL_IN: "calls",
        SemanticType.BET: "bets",
        SemanticType.BET_ALL_IN: "bets",
        SemanticType.RAISE_TO: "raises_to",
        SemanticType.RAISE_TO_ALL_IN: "raises_to",
    }[semantic]


def _base_semantic_name(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if "FOLD" in raw:
        return "FOLD"
    if "CHECK" in raw:
        return "CHECK"
    if "CALL" in raw:
        return "CALL"
    if "BET" in raw:
        return "BET"
    if "RAISE" in raw:
        return "RAISE_TO"
    if "ALL_IN" in raw or raw in {"ALLIN", "IS_ALL_IN"}:
        return "ALL_IN"
    return raw


def _chat_semantic(event_type: Any) -> str:
    return {
        "folds": "FOLD",
        "checks": "CHECK",
        "calls": "CALL",
        "calls_all_in": "CALL",
        "bets": "BET",
        "raises": "RAISE_TO",
        "raises_to": "RAISE_TO",
        "raises_to_all_in": "RAISE_TO",
        "all_in": "ALL_IN",
        "is_all_in": "ALL_IN",
    }.get(str(event_type or "").strip().lower(), "")


def _numeric_grouping_valid(text: Any) -> bool:
    raw = str(text or "").strip()
    if not re.search(r"\d\s+\d", raw):
        return True
    groups = re.findall(r"\d+", raw)
    return bool(
        len(groups) >= 2
        and 1 <= len(groups[0]) <= 3
        and all(len(group) == 3 for group in groups[1:])
    )


@dataclass
class StackWatch:
    last_confirmed_stack: int | None = None
    current_stack: int | None = None
    stack_delta: int | None = None
    stack_change_timestamp: float | None = None
    confidence: float = 0.0
    occlusion_open: bool = False
    occlusion_started_frame: int | None = None
    occlusion_started_timestamp: float | None = None
    last_independent_stack: int | None = None
    last_independent_frame: int | None = None
    last_independent_confidence: float = 0.0
    non_betting_quarantine_open: bool = False


@dataclass
class PendingActionCandidate:
    """Source-backed action waiting for delayed physical confirmation."""

    actor: str
    actor_seat: int
    candidate_id: str
    source_street: str
    semantic_type: SemanticType
    event_type: str
    incremental_amount: int
    total_street_contribution: int
    previous_street_contribution: int
    current_bet_before: int
    event_source_frame: int | None
    event_source_merge_pos: int | None
    event_source_timestamp: float | None
    source: dict[str, Any]
    top_live_pot_chips: int
    expected_total_pot: int
    transition_frame: int | None = None
    transition_merge_pos: int | None = None
    confirmation_street: str | None = None


def derive_action_from_amounts(
    *,
    previous_street_contribution: int,
    current_bet: int,
    sizing_candidate: int | None,
    sizing_confidence: float = 0.0,
    stack_delta: int | None = None,
    stack_before: int | None = None,
    stack_after: int | None = None,
    available_stack: int | None = None,
    center_collected_pot_chips: int | None = None,
    top_live_pot_chips: int | None = None,
    other_outstanding_bets_chips: int = 0,
    pot_evidence_confident: bool = False,
    pot_derivation_unambiguous: bool = True,
    exact_visible_pot_checkpoint: bool = False,
    chat_numeric_hint: int | None = None,
    stack_evidence_certified: bool = False,
    stack_scope: str = "NO_STACK_EVIDENCE",
    stack_provenance: str | None = None,
    stack_confirmation_frame: int | None = None,
    source_numeric_candidate: int | None = None,
    source_numeric_action_type: str | None = None,
    source_numeric_exact_pot_validated: bool = False,
) -> dict[str, Any]:
    """Reconcile sizing-as-total with stack-delta-as-incremental evidence.

    ``chat_numeric_hint`` is a synchronized secondary witness only.  It may
    confirm or contradict a value chosen by physical evidence, but it cannot
    produce an action or select an amount by itself.
    """

    previous = max(0, int(previous_street_contribution))
    target = max(0, int(current_bet))
    raw_sizing_ocr = _safe_int(sizing_candidate)
    sizing_total = (
        int(sizing_candidate)
        if sizing_candidate is not None and int(sizing_candidate) > previous
        else None
    )
    incremental_from_stack = (
        abs(int(stack_delta)) if stack_delta is not None and int(stack_delta) < 0 else None
    )
    stack_total = (
        previous + int(incremental_from_stack)
        if incremental_from_stack is not None and incremental_from_stack > 0
        else None
    )
    remaining_before = (
        int(available_stack)
        if available_stack is not None
        else int(stack_before)
        if stack_before is not None
        else None
    )
    stack_exhausted = bool(
        stack_after == 0
        or (
            remaining_before is not None
            and incremental_from_stack is not None
            and incremental_from_stack >= remaining_before
        )
        or (
            remaining_before is not None
            and sizing_total is not None
            and int(sizing_total - previous) >= remaining_before
        )
    )
    center_pot = _safe_int(center_collected_pot_chips)
    top_pot = _safe_int(top_live_pot_chips)
    other_outstanding = max(0, int(other_outstanding_bets_chips or 0))
    pot_derived_total = (
        int(top_pot - center_pot - other_outstanding)
        if bool(pot_evidence_confident)
        and bool(pot_derivation_unambiguous)
        and top_pot is not None
        and center_pot is not None
        else None
    )
    if pot_derived_total is not None and pot_derived_total <= previous:
        pot_derived_total = None
    chat_total = (
        int(chat_numeric_hint)
        if chat_numeric_hint is not None and int(chat_numeric_hint) > previous
        else None
    )
    source_numeric_total = (
        int(source_numeric_candidate)
        if source_numeric_candidate is not None
        and int(source_numeric_candidate) > previous
        else None
    )

    def plausible(total: int | None, *, all_in: bool) -> bool:
        if total is None or int(total) <= previous:
            return False
        owed = max(0, target - previous)
        if owed > 0 and int(total) < target:
            return bool(all_in)
        return True

    sizing_ok = plausible(sizing_total, all_in=stack_exhausted)
    stack_ok = plausible(stack_total, all_in=stack_exhausted)
    selected_total: int | None = None
    source = "none"
    status = "UNRESOLVED"
    sizing_status = "UNRESOLVED" if sizing_total is None else "SUPPORTED"
    stack_status = "UNRESOLVED" if stack_total is None else "SUPPORTED"
    chat_status = "UNRESOLVED" if chat_total is None else "SECONDARY_ONLY"
    contradictions: list[dict[str, Any]] = []
    pot_scope_status: str | None = None
    normalized_stack_scope = str(stack_scope or "NO_STACK_EVIDENCE").upper()
    admission_total = sizing_total if sizing_total is not None else source_numeric_total
    expected_increment = (
        int(admission_total - previous) if admission_total is not None else None
    )
    observed_increment = (
        -int(stack_delta) if stack_delta is not None else None
    )
    owed = max(0, target - previous)
    if source_numeric_action_type and sizing_total is None:
        source_action_type = str(source_numeric_action_type).upper()
    elif sizing_total is None:
        source_action_type = None
    elif owed > 0 and sizing_total <= target:
        source_action_type = "CALL_ALL_IN" if stack_exhausted else "CALL"
    elif target == 0:
        source_action_type = "BET_ALL_IN" if stack_exhausted else "BET"
    else:
        source_action_type = (
            "RAISE_TO_ALL_IN" if stack_exhausted else "RAISE_TO"
        )
    if not stack_evidence_certified or stack_delta is None:
        compatibility_status = "NO_STACK_EVIDENCE"
    elif normalized_stack_scope in {"STACK_SCOPE_AMBIGUOUS", "BATCH_LEVEL_ONLY"}:
        compatibility_status = normalized_stack_scope
    elif admission_total is None:
        compatibility_status = "NO_SOURCE_AMOUNT"
    elif expected_increment == observed_increment:
        compatibility_status = "COMPATIBLE"
    else:
        compatibility_status = "CONTRADICTED"
        sizing_status = "CONTRADICTED"
        stack_status = "CONTRADICTED"
        contradictions.append(
            {
                "code": "SIZING_CONTRADICTED_BY_CERTIFIED_STACK",
                "source_amount": int(admission_total),
                "action_type": source_action_type,
                "actor_contribution_before": previous,
                "current_target_before": target,
                "expected_increment": expected_increment,
                "certified_stack_before": stack_before,
                "certified_stack_after": stack_after,
                "certified_stack_delta": int(stack_delta),
                "observed_increment": observed_increment,
                "stack_provenance": stack_provenance,
                "stack_confirmation_frame": stack_confirmation_frame,
                "stack_scope": normalized_stack_scope,
            }
        )
        # Two independent authoritative monetary witnesses disagree.  Neither
        # amount is allowed to win admission, and stack delta is not converted
        # into a replacement sizing amount.
        sizing_total = None
        source_numeric_total = None
        stack_total = None
        sizing_ok = False
        stack_ok = False

    if sizing_total is not None and (
        not stack_evidence_certified
        or normalized_stack_scope in {"STACK_SCOPE_AMBIGUOUS", "BATCH_LEVEL_ONLY"}
    ):
        # Uncertified or interval-aggregate stack evidence is diagnostic only
        # for this individual source action.  It may still be used by the
        # existing delayed/batch paths, but cannot replace or veto the source
        # amount here.  Production current-epoch changes without an independent
        # actor-bound pair are quarantined before this resolver is reached.
        stack_total = None
        stack_ok = False

    stack_delta_exceeds_cap = bool(
        available_stack is not None
        and incremental_from_stack is not None
        and int(incremental_from_stack) > int(available_stack)
    )
    if stack_delta_exceeds_cap:
        stack_status = "CONTRADICTED"
        stack_total = None
        stack_ok = False
        contradictions.append(
            {
                "code": "stack_delta_exceeds_authoritative_remaining_stack",
                "stack_derived_increment": int(incremental_from_stack or 0),
                "authoritative_remaining_stack": int(available_stack or 0),
                "stack_before_observation": stack_before,
                "stack_after_observation": stack_after,
                "stack_provenance": stack_provenance,
            }
        )

    # A sizing label may become visible one sampled frame before the stack
    # catches up.  When that label conflicts with an exactly synchronized chat
    # amount *and* the physical stack was confirmed unchanged, retain the
    # observation as unresolved instead of letting the unconfirmed number
    # mutate the betting state.  Chat is only a veto here: it does not select
    # an amount or create an action.
    if (
        sizing_total is not None
        and stack_delta is not None
        and int(stack_delta) == 0
        and chat_total is not None
        and int(chat_total) != int(sizing_total)
    ):
        sizing_status = "CONTRADICTED"
        contradictions.append(
            {
                "code": "sizing_contradicted_by_unchanged_stack_and_chat",
                "raw_sizing_ocr": int(sizing_total),
                "chat_numeric_hint": int(chat_total),
                "stack_delta": 0,
            }
        )
        sizing_total = None
        sizing_ok = False

    # This is a synchronized physical equation, not a post-hoc ledger repair:
    # TOP = CENTER + other seat bets + this actor's full street contribution.
    # It can reject a readable but numerically impossible sizing OCR before the
    # candidate is applied to the betting model.
    if pot_derived_total is not None and sizing_total is not None and sizing_total != pot_derived_total:
        sizing_status = "CONTRADICTED"
        contradictions.append(
            {
                "code": "sizing_contradicted_by_live_pot",
                "raw_sizing_ocr": sizing_total,
                "pot_derived_outstanding": pot_derived_total,
                "center_collected_pot_chips": center_pot,
                "top_live_pot_chips": top_pot,
                "other_outstanding_bets_chips": other_outstanding,
            }
        )
        sizing_total = None

    # A synchronized visible TOP/CENTER equation can veto a transient stack
    # OCR jump even when the central ROI's classifier confidence is below the
    # threshold required to *supply* a positive amount.  When TOP already
    # accounts exactly for the collected pot and every other modeled bet, it
    # physically contains none of this actor's claimed new contribution.
    # This is a narrow contradiction/quarantine rule, never an amount source.
    pot_checkpoint_actor_total = (
        int(top_pot - center_pot - other_outstanding)
        if bool(exact_visible_pot_checkpoint)
        and top_pot is not None
        and center_pot is not None
        else None
    )
    if (
        selected_total is None
        and sizing_total is None
        and source_numeric_total is None
        and stack_total is not None
        and pot_checkpoint_actor_total == previous
    ):
        stack_status = "CONTRADICTED"
        contradictions.append(
            {
                "code": "stack_delta_contradicted_by_unchanged_visible_pot_checkpoint",
                "stack_derived_total": int(stack_total),
                "pot_checkpoint_actor_total": int(pot_checkpoint_actor_total),
                "center_collected_pot_chips": center_pot,
                "top_live_pot_chips": top_pot,
                "other_outstanding_bets_chips": other_outstanding,
            }
        )
        stack_total = None
        stack_ok = False

    if (
        selected_total is None
        and source_numeric_total is not None
        and bool(source_numeric_exact_pot_validated)
        and raw_sizing_ocr is not None
        and int(raw_sizing_ocr) != int(source_numeric_total)
        and compatibility_status != "CONTRADICTED"
    ):
        selected_total = int(source_numeric_total)
        source = "source_numeric+exact_pot"
        status = "SUPPORTED"
        if sizing_total is not None and sizing_total != selected_total:
            sizing_status = "CONTRADICTED"
            contradictions.append(
                {
                    "code": "sizing_contradicted_by_exact_source_and_live_pot",
                    "sizing_total": int(sizing_total),
                    "source_total": int(selected_total),
                }
            )
        if pot_derived_total is not None and pot_derived_total != selected_total:
            pot_scope_status = "BATCH_LEVEL_ONLY"

    if (
        selected_total is None
        and source_numeric_total is not None
        and sizing_total is None
        and stack_evidence_certified
        and stack_total == source_numeric_total
        and compatibility_status in {"COMPATIBLE", "BATCH_LEVEL_ONLY"}
    ):
        selected_total = int(source_numeric_total)
        source = "source_numeric+stack"
        status = "SUPPORTED"
        if pot_derived_total is not None and pot_derived_total != selected_total:
            # TOP-CENTER can contain more than this actor's contribution when
            # multiple actions land inside one sampled interval.  The exact
            # actor-bound source+stack pair remains ledger-grade; retain TOP as
            # batch-level diagnostics without labeling the action itself
            # contradictory (the physical ledger rejects any contradiction).
            pot_scope_status = "BATCH_LEVEL_ONLY"

    if (
        selected_total is None
        and pot_derived_total is not None
        and compatibility_status != "CONTRADICTED"
    ):
        if stack_total is None or stack_total == pot_derived_total:
            selected_total = pot_derived_total
            source = "live_pot" if stack_total is None else "live_pot+stack"
            status = "SUPPORTED"
        else:
            selected_total = pot_derived_total
            source = "live_pot"
            status = "DERIVED"
            stack_status = "CONTRADICTED"
            contradictions.append(
                {
                    "code": "stack_delta_contradicted_by_live_pot",
                    "stack_derived_total": stack_total,
                    "pot_derived_outstanding": pot_derived_total,
                }
            )

    if selected_total is None and sizing_total is not None and stack_total is not None:
        if int(sizing_total) == int(stack_total):
            selected_total = int(stack_total)
            source = "sizing+stack"
            status = "SUPPORTED"
        elif stack_ok:
            selected_total = int(stack_total)
            source = "stack_delta"
            status = "DERIVED"
            sizing_status = "CONTRADICTED"
            contradictions.append(
                {
                    "code": "sizing_contradicted_by_stack_delta",
                    "sizing_total": int(sizing_total),
                    "stack_derived_total": int(stack_total),
                }
            )
        elif sizing_ok:
            selected_total = int(sizing_total)
            source = "sizing"
            status = "SUPPORTED"
            stack_status = "CONTRADICTED"
            contradictions.append(
                {
                    "code": "stack_delta_illegal_for_poker_state",
                    "sizing_total": int(sizing_total),
                    "stack_derived_total": int(stack_total),
                }
            )
    elif selected_total is None and stack_ok:
        selected_total = int(stack_total or 0)
        source = "stack_delta"
        status = "DERIVED"
    elif selected_total is None and sizing_ok:
        selected_total = int(sizing_total or 0)
        source = "sizing"
        status = "SUPPORTED"

    if selected_total is None:
        return {
            "semantic_type": None,
            "status": "UNRESOLVED",
            "source": source,
            "previous_street_contribution": previous,
            "current_bet_before": target,
            "incremental_amount": None,
            "total_street_contribution": None,
            "raise_to": None,
            "all_in": stack_exhausted,
            "sizing_status": sizing_status,
            "raw_sizing_ocr": raw_sizing_ocr,
            "stack_status": stack_status,
            "chat_numeric_hint": chat_total,
            "chat_numeric_status": chat_status,
            "pot_derived_outstanding": pot_derived_total,
            "source_amount": admission_total,
            "action_type": source_action_type,
            "actor_contribution_before": previous,
            "expected_increment": expected_increment,
            "certified_stack_before": stack_before if stack_evidence_certified else None,
            "certified_stack_after": stack_after if stack_evidence_certified else None,
            "certified_stack_delta": stack_delta if stack_evidence_certified else None,
            "stack_provenance": stack_provenance,
            "stack_confirmation_frame": stack_confirmation_frame,
            "stack_scope": normalized_stack_scope,
            "compatibility_status": compatibility_status,
            "pot_scope_status": pot_scope_status,
            "rejection_reason": (
                "SIZING_CONTRADICTED_BY_CERTIFIED_STACK"
                if compatibility_status == "CONTRADICTED"
                else "STACK_DELTA_EXCEEDS_AUTHORITATIVE_REMAINING_STACK"
                if stack_delta_exceeds_cap
                else None
            ),
            "contradictions": contradictions,
        }

    total = int(selected_total)
    if chat_total is not None:
        chat_status = "CONFIRMED" if chat_total == total else "CONTRADICTED"
        if chat_status == "CONTRADICTED":
            contradictions.append(
                {
                    "code": "chat_numeric_hint_contradicted_by_primary_evidence",
                    "chat_numeric_hint": chat_total,
                    "resolved_amount": total,
                }
            )
    incremental = int(total - previous)
    if owed > 0 and total <= target:
        semantic = SemanticType.CALL_ALL_IN if stack_exhausted else SemanticType.CALL
    elif target == 0:
        semantic = SemanticType.BET_ALL_IN if stack_exhausted else SemanticType.BET
    else:
        semantic = SemanticType.RAISE_TO_ALL_IN if stack_exhausted else SemanticType.RAISE_TO

    return {
        "semantic_type": semantic,
        "status": status,
        "source": source,
        "previous_street_contribution": previous,
        "current_bet_before": target,
        "incremental_amount": incremental,
        "total_street_contribution": total,
        "raise_to": total if semantic in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN} else None,
        "all_in": semantic in {
            SemanticType.CALL_ALL_IN,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO_ALL_IN,
        },
        "sizing_status": sizing_status,
        "raw_sizing_ocr": raw_sizing_ocr,
        "stack_status": stack_status,
        "chat_numeric_hint": chat_total,
        "chat_numeric_status": chat_status,
        "sizing_confidence": float(max(0.0, sizing_confidence)),
        "pot_derived_outstanding": pot_derived_total,
        "center_collected_pot_chips": center_pot,
        "top_live_pot_chips": top_pot,
        "other_outstanding_bets_chips": other_outstanding,
        "source_amount": (
            source_numeric_total
            if source.startswith("source_numeric")
            else admission_total
        ),
        "action_type": source_action_type or semantic.value,
        "actor_contribution_before": previous,
        "expected_increment": incremental,
        "certified_stack_before": stack_before if stack_evidence_certified else None,
        "certified_stack_after": stack_after if stack_evidence_certified else None,
        "certified_stack_delta": stack_delta if stack_evidence_certified else None,
        "stack_provenance": stack_provenance,
        "stack_confirmation_frame": stack_confirmation_frame,
        "stack_scope": normalized_stack_scope,
        "compatibility_status": compatibility_status,
        "pot_scope_status": pot_scope_status,
        "rejection_reason": None,
        "contradictions": contradictions,
    }


class PrimaryBettingReconstructor:
    """Run one expected-actor window at a time over visual observations."""

    def __init__(
        self,
        *,
        actor_timeout_sec: float = 240.0,
        source_fps: float | None = None,
        min_sizing_confidence: float = 0.45,
        transition_confirmation_max_rows: int = 4,
        transition_confirmation_max_sec: float = 10.0,
    ) -> None:
        self.actor_timeout_sec = max(1.0, float(actor_timeout_sec))
        self.source_fps = float(source_fps) if source_fps and source_fps > 0 else None
        self.min_sizing_confidence = min(1.0, max(0.0, float(min_sizing_confidence)))
        self.transition_confirmation_max_rows = max(
            1, int(transition_confirmation_max_rows)
        )
        self.transition_confirmation_max_sec = max(
            1.0, float(transition_confirmation_max_sec)
        )

    def reconstruct(
        self,
        hand: MutableMapping[str, Any],
        *,
        anchors: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
        start_merge_pos: int | None = None,
        end_merge_pos_exclusive: int | None = None,
        chip_constraints: Sequence[
            HypothesisChipConstraints | Mapping[str, Any]
        ] = (),
    ) -> dict[str, Any]:
        canonical_start = get_canonical_hand_start_state(hand)
        seats = {
            int(seat): str(name)
            for seat, name in dict(
                canonical_start.get("seat_to_player") or {}
            ).items()
            if _safe_int(seat) is not None and str(name or "").strip()
        }
        active_names = {
            str(name)
            for name in canonical_start.get("active_players") or seats.values()
            if str(name or "").strip()
        }
        active_seats = sorted(seat for seat, name in seats.items() if name in active_names)
        player_to_seat = {name: seat for seat, name in seats.items()}
        sb_seat = _safe_int((canonical_start.get("small_blind") or {}).get("seat"))
        bb_seat = _safe_int((canonical_start.get("big_blind") or {}).get("seat"))
        button_seat = _safe_int(canonical_start.get("button_seat"))
        canonical_forced = canonical_forced_bets(hand)
        canonical_stacks = canonical_pre_forced_stacks(hand)
        monetary_stacks = canonical_monetary_start_stacks(hand)
        stage6_carry_projection = dict(
            hand.get("stage6_previous_hand_carry_projection") or {}
        )
        stage6_stack_view = build_stage6_effective_reconstruction_stack_view(
            monetary_stacks,
            stage6_carry_projection,
            active_players=active_names,
        )
        stage6_effective_stacks = dict(
            stage6_stack_view["effective_reconstruction_stacks"]
        )
        carry_quarantine_players = set(stage6_stack_view["blocked_players"])
        external_chip_constraints = tuple(
            row
            if isinstance(row, HypothesisChipConstraints)
            else HypothesisChipConstraints.from_mapping(row)
            for row in chip_constraints
            if isinstance(row, (HypothesisChipConstraints, Mapping))
        )

        rows = self._rows(
            anchors,
            start_merge_pos=start_merge_pos,
            end_merge_pos_exclusive=end_merge_pos_exclusive,
        )
        report: dict[str, Any] = {
            "version": "primary_visual_math_v1",
            "source": "expected_actor+sizing+stack+poker_math",
            "chat_role": "secondary_only",
            "actor_timeout_sec": float(self.actor_timeout_sec),
            "min_sizing_confidence": float(self.min_sizing_confidence),
            "disabled_reason": None,
            "primary_actions_emitted": 0,
            "actions_supported_by_sizing_and_stack": 0,
            "actions_read_from_sizing": 0,
            "actions_derived_from_stack_delta": 0,
            "sizing_candidates_corrected_by_live_pot": 0,
            "inferred_folds": 0,
            "inferred_checks": 0,
            "derived_actions": 0,
            "contradicted_actions": 0,
            "rejected_illegal_actions": 0,
            "unresolved_actions": 0,
            "actor_timeouts": 0,
            "illegal_transitions": 0,
            "stale_epoch_street_observations_ignored": 0,
            "street_transitions_applied": 0,
            "street_transitions_rejected": 0,
            "street_transition_duplicate_observations_ignored": 0,
            "street_transition_stale_observations_ignored": 0,
            "street_transition_observations": [],
            "sitout_auto_folds": 0,
            "sitout_auto_checks": 0,
            "seat_status_observations": [],
            "duplicate_betting_events": 0,
            "actions_from_folded_players": 0,
            "stale_chat_betting_events_ignored": 0,
            "chat_confirmations": 0,
            "chat_contradictions": 0,
            "pending_source_candidates": 0,
            "delayed_stack_confirmations": 0,
            "source_confirmations_from_physical_transition": 0,
            "prior_stack_confirmations": 0,
            "prior_stack_confirmation_attempts": [],
            "late_physical_confirmations_of_primary": 0,
            "stack_occluded_observations": 0,
            "occluded_sizing_candidates_deferred": 0,
            "delayed_occlusion_confirmations": 0,
            "unresolved_occlusion_deltas": 0,
            "cross_transition_confirmations": 0,
            "expired_pending_candidates": 0,
            "rejected_pending_candidates": 0,
            "source_action_batches": [],
            "consequence_resolutions": [],
            "reconstruction_fixpoint_trace": [],
            "reconstruction_fixpoint_summary": {},
            "chip_math_constraint_contract": {
                "version": "original_stage6_continuous_chip_constraints_v1",
                "engine": "ContinuousChipAccountingEngine",
                "state_owner": "PRIMARY_BettingRound",
                "candidate_state_transactional": True,
                "authoritative_state_mutated_during_evaluation": False,
                "external_constraint_count": len(external_chip_constraints),
                "previous_hand_carry_quarantine_players": sorted(
                    carry_quarantine_players
                ),
                "stage5_canonical_start_rewritten": False,
            },
            "backward_revisit_trace": [],
            "contradicted_action_recovery": [],
            "mandatory_missing_action_slots": [],
            "expected_actor_flow": [],
            "expected_actor_contract": {
                "version": "stage2_same_pass_v1",
                "state_owner": "PRIMARY_BettingRound",
                "actor_order_authority": (
                    "BettingRound.next_actor/current_reconstruction_state"
                ),
                "computed_before_required_response_resolution": True,
                "accepted_actions_recompute_expected_actor_same_pass": True,
                "forward_pass_only": False,
                "fixpoint_enabled": True,
                "fixpoint_contract": {
                    "version": "stage4_true_reconstruction_fixpoint_v1",
                    "state_owner": "PRIMARY_BettingRound",
                    "one_supported_action_per_iteration": True,
                    "recompute_slot_after_every_supported_action": True,
                    "stale_hypotheses_reused": False,
                    "backward_revisit_rebuilds_from_hand_start": True,
                    "direct_actions_immutable": True,
                    "unresolved_actions_mutate_state": False,
                    "contradicted_actions_mutate_state": False,
                },
                "full_legal_hypothesis_expansion_added": True,
                "legal_hypothesis_contract": {
                    "version": "stage3_state_before_slot_v1",
                    "rules_authority": "BettingRound",
                    "state_source": "state_before_slot",
                    "evidence_independent": True,
                    "unknown_stack_preserved_as_domain": True,
                    "ordinary_all_in_semantics_disjoint": True,
                    "evidence_filter": "ConsequenceActionResolver._candidates",
                },
                "legacy_order_authoritative": False,
            },
            "street_start_states": {},
            "betting_round_completion_audit": {},
            "non_betting_visual_events": [],
            "sizing_candidates_quarantined": 0,
            "stack_evidence_quarantined": 0,
            "source_action_batches_validated": 0,
            "source_action_legal_prefix_batches_committed": 0,
            "transition_source_suffix_batches_validated": 0,
            "terminal_source_suffix_batches_validated": 0,
            "source_actions_accepted_from_batches": 0,
            "passive_source_actions_accepted": 0,
            "sizing_roi_cheap_checks": 0,
            "sizing_ocr_calls": 0,
            "stack_roi_cheap_checks": 0,
            "stack_ocr_calls": 0,
            "stack_cache_reuse": 0,
            "stack_baselines_seeded": 0,
            "monitored_seats_preflop": [],
            "monitored_seats_postflop": {},
            "waiting_states": [],
            "events": [],
            "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
            "primary_start_state": {
                "seat_to_player": deepcopy(canonical_start.get("seat_to_player") or {}),
                "starting_stacks_pre_forced": deepcopy(canonical_stacks),
                "monetary_calculation_stacks": deepcopy(monetary_stacks),
                "stage6_effective_reconstruction_stacks": deepcopy(
                    stage6_effective_stacks
                ),
                "forced_bets": deepcopy(canonical_forced),
                "ante": deepcopy(canonical_start.get("ante") or {}),
                "small_blind": deepcopy(canonical_start.get("small_blind") or {}),
                "big_blind": deepcopy(canonical_start.get("big_blind") or {}),
                "active_players": list(canonical_start.get("active_players") or []),
                "sitting_out_players": list(canonical_start.get("sitting_out_players") or []),
                "button_seat": canonical_start.get("button_seat"),
                "positions": deepcopy(canonical_start.get("positions") or {}),
            },
        }
        if hand.get("seat_timeline_apply_candidates"):
            report["seat_timeline_application"] = {
                "enabled": True,
                "state_owner": "PRIMARY_BettingRound",
                "candidate_state_transactional": True,
                "attempted": 0,
                "supported": 0,
                "contradicted": 0,
                "unresolved": 0,
                "rows": [],
            }
        forced_by_type: dict[str, list[Mapping[str, Any]]] = {}
        for forced in canonical_forced:
            if not isinstance(forced, Mapping):
                continue
            forced_by_type.setdefault(
                str(forced.get("event_type") or ""), []
            ).append(forced)

        def required_blind_complete(
            event_type: str, seat: int | None
        ) -> bool:
            rows_for_role = forced_by_type.get(event_type, [])
            if seat is None or len(rows_for_role) != 1:
                return False
            forced = rows_for_role[0]
            actor = str(forced.get("actor") or "").strip()
            amount = _safe_int(forced.get("amount"))
            return bool(
                actor in active_names
                and _safe_int(forced.get("actor_seat")) == int(seat)
                and amount is not None
                and int(amount) > 0
            )

        small_blind_complete = required_blind_complete(
            "posts_small_blind", sb_seat
        )
        dead_small_blind = dict(hand.get("dead_small_blind_evidence") or {})
        if (
            str(dead_small_blind.get("status") or "").upper() == "SUPPORTED"
            and dead_small_blind.get("small_blind_posted") is False
        ):
            # A proven dead/non-posting SB is a complete structural fact, not
            # an unknown monetary contribution.
            small_blind_complete = True
        big_blind_complete = required_blind_complete(
            "posts_big_blind", bb_seat
        )
        missing_role = (
            "big_blind"
            if not big_blind_complete
            else "small_blind"
            if not small_blind_complete
            else None
        )
        if missing_role is not None:
            report["disabled_reason"] = f"required_{missing_role}_unresolved"
        report["preflop_start_state_invariant"] = {
            "status": (
                "VOLUNTARY_RECONSTRUCTION_BLOCKED"
                if missing_role is not None
                else "COMPLETE"
            ),
            "reason": report["disabled_reason"],
            "small_blind_complete": small_blind_complete,
            "big_blind_complete": big_blind_complete,
            "unknown_is_zero": False,
            "current_target": (
                None
                if missing_role is not None
                else _safe_int(
                    (canonical_start.get("big_blind") or {}).get(
                        "forced_contribution"
                    )
                )
            ),
            "voluntary_reconstruction_blocked": missing_role is not None,
        }
        if len(active_seats) < 2 or bb_seat is None or button_seat is None:
            if missing_role is None:
                report["disabled_reason"] = "position_basis_missing"
            self._publish(hand, report)
            return report

        preflop_seats = list(
            (canonical_start.get("positions") or {}).get("preflop_order_seats")
            or clockwise_after(int(bb_seat), active_seats)
        )
        preflop_order = [seats[seat] for seat in preflop_seats]
        model = BettingRound(
            [seats[seat] for seat in active_seats],
            street="preflop",
            stacks=stage6_effective_stacks,
            action_order=preflop_order,
            first_actor=preflop_order[0],
            enforce_action_order=True,
            minimum_open_size=int(
                (canonical_start.get("big_blind") or {}).get("level_amount")
                or 0
            ),
        )
        nominal_big_blind_level = int(
            (canonical_start.get("big_blind") or {}).get("level_amount") or 0
        )
        for forced in canonical_forced:
            actor = str(forced.get("actor") or "").strip()
            amount = _safe_int(forced.get("amount"))
            semantic = {
                "posts_ante": SemanticType.ANTE,
                "posts_small_blind": SemanticType.SMALL_BLIND,
                "posts_big_blind": SemanticType.BIG_BLIND,
            }.get(str(forced.get("event_type") or ""))
            if semantic is not None and actor in model.players and amount is not None:
                model.observe_forced_bet(
                    semantic,
                    actor,
                    amount,
                    level_amount=(
                        nominal_big_blind_level
                        if semantic is SemanticType.BIG_BLIND
                        else None
                    ),
                )
        carry_quarantine_audit: list[dict[str, Any]] = []
        for actor in sorted(carry_quarantine_players):
            player = model.players.get(actor)
            if player is None:
                continue
            canonical_value = monetary_stacks.get(actor)
            carry_quarantine_audit.append(
                {
                    "actor": actor,
                    "canonical_stage5_pre_forced_stack": canonical_stacks.get(actor),
                    "canonical_monetary_seed": canonical_value,
                    "betting_state_stack_after_forced": player.stack_remaining,
                    "stage6_carry_authority_stack": stage6_effective_stacks.get(
                        actor
                    ),
                    "decision": "MATH_UNCLOSED_PREVIOUS_HAND_CARRY_BLOCKED",
                    "canonical_start_rewritten": False,
                }
            )
        report["stage6_previous_hand_carry_quarantine"] = {
            "blocked_players": sorted(carry_quarantine_players),
            "fresh_current_hand_players": list(
                stage6_stack_view["fresh_current_hand_players"]
            ),
            "stage6_effective_starting_stacks": deepcopy(
                stage6_effective_stacks
            ),
            "priority": stage6_stack_view["priority"],
            "stack_view_decisions": deepcopy(stage6_stack_view["decisions"]),
            "decisions": carry_quarantine_audit,
            "canonical_start_rewritten": False,
        }
        model.enable_expected_actor_trace(seat_by_actor=player_to_seat)
        report["expected_actor_state_at_reconstruction_start"] = (
            model.expected_actor_snapshot()
        )
        report["betting_round_start_state"] = {
            "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
            "starting_stacks_pre_forced": deepcopy(canonical_stacks),
            "monetary_calculation_stacks": deepcopy(monetary_stacks),
            "stage6_effective_reconstruction_stacks": deepcopy(
                stage6_effective_stacks
            ),
            "forced_bets_applied_once": deepcopy(canonical_forced),
            "active_players": list(canonical_start.get("active_players") or []),
            "seat_to_player": deepcopy(canonical_start.get("seat_to_player") or {}),
            "positions": deepcopy(canonical_start.get("positions") or {}),
            "state_after_forced_bets": model.public(),
        }
        if missing_role is not None:
            # Preserve the proven partial forced state for consumers, but do
            # not let a missing required post become a zero betting target.
            self._publish(hand, report)
            return report
        unattributed_ante = int(
            (canonical_start.get("ante") or {}).get("unattributed") or 0
        )
        initial_betting_model = deepcopy(model)

        report["monitored_seats_preflop"] = list(preflop_seats)
        stack_watch = {seat: StackWatch() for seat in active_seats}
        baseline_seats = dict(
            (hand.get("hand_start_stack_baseline") or {}).get("seats") or {}
        )
        baseline_supported = bool(
            (hand.get("hand_start_stack_baseline") or {}).get(
                "forced_bets_already_reflected"
            )
        )
        authoritative_epoch_id = str(hand.get("authoritative_epoch_id") or "")
        current_hand_stack_cap_identity_by_seat = (
            _certified_current_hand_identity_by_seat(
                hand,
                seats=seats,
                active_seats=active_seats,
            )
        )
        # A current-hand roster can bind a previously observed stack value to
        # the occupant for use as a conservative cap.  Only a locked,
        # current-epoch hand-start snapshot certifies the monetary baseline
        # needed to turn a later OCR difference into an action delta.
        certified_stack_identity_by_seat: dict[int, str] = {}
        for raw_seat, raw_baseline in baseline_seats.items():
            seat = _safe_int(raw_seat)
            if seat not in stack_watch or not isinstance(raw_baseline, Mapping):
                continue
            baseline_actor = str(raw_baseline.get("nickname") or "").strip()
            if (
                baseline_actor
                and baseline_actor == str(seats.get(int(seat)) or "")
                and str(raw_baseline.get("baseline_source") or "")
                == "current_epoch_hand_start_snapshot"
                and str(raw_baseline.get("baseline_source_epoch") or "")
                == authoritative_epoch_id
                and str(raw_baseline.get("confidence") or "").lower() == "high"
                and not bool(raw_baseline.get("carry_from_previous_hand"))
            ):
                certified_stack_identity_by_seat[int(seat)] = baseline_actor
                current_hand_stack_cap_identity_by_seat[int(seat)] = baseline_actor
        for raw_seat, raw_baseline in baseline_seats.items():
            seat = _safe_int(raw_seat)
            if seat not in stack_watch or not isinstance(raw_baseline, Mapping):
                continue
            if (
                not baseline_supported
                or
                str(raw_baseline.get("baseline_source") or "")
                != "current_epoch_hand_start_snapshot"
                or str(raw_baseline.get("baseline_source_epoch") or "")
                != str(hand.get("authoritative_epoch_id") or "")
            ):
                continue
            observed = _safe_int(raw_baseline.get("observed_visual_stack"))
            if observed is None:
                continue
            confidence = (
                0.95
                if str(raw_baseline.get("confidence") or "").lower() == "high"
                else 0.75
            )
            stack_watch[int(seat)] = StackWatch(
                last_confirmed_stack=int(observed),
                current_stack=int(observed),
                confidence=confidence,
                last_independent_stack=(
                    int(observed)
                    if int(seat) in certified_stack_identity_by_seat
                    else None
                ),
                last_independent_frame=(
                    _safe_int(raw_baseline.get("baseline_confirmation_frame"))
                    if int(seat) in certified_stack_identity_by_seat
                    else None
                ),
                last_independent_confidence=(
                    confidence
                    if int(seat) in certified_stack_identity_by_seat
                    else 0.0
                ),
            )
            report["stack_baselines_seeded"] += 1
        normalization_seats = dict(
            (hand.get("starting_stack_normalization") or {}).get("seats") or {}
        )
        sitout_names = set(canonical_start.get("sitting_out_players") or [])
        current_street = "preflop"
        current_street_index = 0
        current_street_start_frame = _safe_int(
            hand.get("authoritative_epoch_start_frame")
        )
        epoch_observation_seen = False
        window_actor: str | None = None
        window_started: float | None = None
        timeout_recorded_for: tuple[str, str] | None = None
        pending_candidate: PendingActionCandidate | None = None
        prior_unresolved_stack_by_seat: dict[int, dict[str, Any]] = {}
        latest_action_evidence_by_actor: dict[str, ActionEvidence] = {}
        last_observation_row: dict[str, Any] = {}
        consequence_resolver = ConsequenceActionResolver()
        completion_engine = BettingRoundReconstructionEngine(
            resolver=consequence_resolver
        )
        consumed_source_candidates: set[str] = set()
        seat_timeline_candidates = sorted(
            [
                SeatTimelineEvidence.from_mapping(row)
                for row in list(hand.get("seat_timeline_apply_candidates") or [])
                if isinstance(row, Mapping)
            ],
            key=lambda candidate: (
                int(candidate.representative_frame),
                int(candidate.seat),
                str(candidate.occurrence_id),
            ),
        )
        processed_seat_timeline: set[str] = set()
        previous_observation_frame: int | None = None
        source_actions = self._source_action_candidates(
            hand,
            include_passive=True,
        )
        transition_source_actions = self._source_action_candidates(
            hand,
            include_passive=True,
            include_unanchored_derived=True,
        )
        baseline_confirmation_merge_pos = _safe_int(
            (hand.get("hand_start_stack_baseline") or {}).get(
                "baseline_confirmation_merge_pos"
            )
        )

        def remember_street_start(street: str) -> None:
            report["street_start_states"][street] = {
                "starting_active_actors": [
                    name for name in model.action_order if name in model.live_players
                ],
                "starting_eligible_actors": [
                    name for name in model.action_order if name in model.eligible_players
                ],
                "first_expected_actor": model.next_actor(),
                "first_actor": model.first_actor,
                "all_in_lock": bool(model.all_in_lock),
            }

        remember_street_start("preflop")

        def start_observed_street(observed: str) -> None:
            nonlocal current_street, current_street_index
            nonlocal window_actor, window_started, timeout_recorded_for
            current_street_index = STREETS.index(observed)
            current_street = observed
            postflop_order_seats = clockwise_after(int(button_seat), active_seats)
            postflop_order = [seats[seat] for seat in postflop_order_seats]
            first = next(
                (name for name in postflop_order if name in model.eligible_players),
                None,
            )
            model.start_new_street(
                current_street,
                action_order=postflop_order,
                first_actor=first,
            )
            survivor_seats = [
                player_to_seat[name]
                for name in postflop_order
                if name in model.eligible_players
            ]
            report["monitored_seats_postflop"][current_street] = survivor_seats
            remember_street_start(current_street)
            window_actor = None
            window_started = None
            timeout_recorded_for = None
            latest_action_evidence_by_actor.clear()

        def apply_street_transition_if_legal(
            observed: str,
            row: Mapping[str, Any],
        ) -> bool:
            nonlocal current_street_start_frame
            decision = _street_transition_decision(
                current_street=current_street,
                observed_street=observed,
                model=model,
            )
            diagnostic = {
                **decision,
                "source_frame_index": _safe_int(row.get("source_frame_index")),
                "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                "timestamp_sec": _row_time(row, source_fps=self.source_fps),
                "street_confidence": _safe_float(row.get("street_confidence")),
                "physical_street_retained": True,
            }
            report["street_transition_observations"].append(diagnostic)
            if decision["decision"] != "APPLIED":
                report["street_transitions_rejected"] += 1
                report["waiting_states"].append(
                    {
                        "state": "STREET_TRANSITION_REJECTED",
                        "primary_path_status": decision["decision"],
                        **diagnostic,
                    }
                )
                return False
            start_observed_street(observed)
            current_street_start_frame = _safe_int(
                row.get("source_frame_index")
            )
            report["street_transitions_applied"] += 1
            return True

        def previous_canonical_action() -> dict[str, Any] | None:
            previous = next(
                (
                    dict(event)
                    for event in reversed(report["events"])
                    if str(event.get("status") or "SUPPORTED").upper()
                    in {"SUPPORTED", "DERIVED"}
                    and str(event.get("provenance_status") or "").upper()
                    not in {
                        ActionResolutionStatus.CONTRADICTED.value,
                        ActionResolutionStatus.REJECTED_ILLEGAL.value,
                        ActionResolutionStatus.UNRESOLVED.value,
                    }
                ),
                None,
            )
            if previous is None:
                return None
            return {
                "street": previous.get("street"),
                "actor": previous.get("actor"),
                "semantic_action": previous.get("semantic_action"),
                "incremental_amount": previous.get("incremental_amount"),
                "total_street_contribution": previous.get(
                    "total_street_contribution"
                ),
                "source_frame_index": previous.get("source_frame_index"),
            }

        def apply_due_seat_timeline_candidates(
            *,
            through_frame: int | None,
            row: Mapping[str, Any],
        ) -> None:
            """Commit exact DIRECT candidates through the sole state owner."""

            nonlocal pending_candidate, window_actor, window_started
            nonlocal timeout_recorded_for
            if through_frame is None or not seat_timeline_candidates:
                return
            application = report["seat_timeline_application"]
            for candidate in seat_timeline_candidates:
                if (
                    candidate.occurrence_id in processed_seat_timeline
                    or int(candidate.representative_frame) > int(through_frame)
                ):
                    continue
                processed_seat_timeline.add(candidate.occurrence_id)
                application["attempted"] += 1
                diagnostic: dict[str, Any] = {
                    "occurrence_id": candidate.occurrence_id,
                    "source": candidate.source,
                    "provenance_status": candidate.provenance_status,
                    "representative_frame": int(candidate.representative_frame),
                    "seat": int(candidate.seat),
                    "actor": candidate.player,
                    "action": candidate.action,
                    "bound_hand_epoch_id": candidate.hand_epoch_id,
                    "bound_street": candidate.street,
                    "current_street": current_street,
                    "status": ValidationStatus.UNRESOLVED.value,
                    "rejection_reasons": [],
                    "state_mutated": False,
                }
                if (
                    str(candidate.hand_epoch_id or "")
                    != str(hand.get("authoritative_epoch_id") or "")
                ):
                    diagnostic["rejection_reasons"].append(
                        "BOUND_HAND_NOT_CURRENT"
                    )
                    application["unresolved"] += 1
                    application["rows"].append(diagnostic)
                    continue
                if str(candidate.street or "").lower() != current_street:
                    diagnostic["rejection_reasons"].append(
                        "BOUND_STREET_NOT_CURRENT"
                    )
                    application["unresolved"] += 1
                    application["rows"].append(diagnostic)
                    continue

                actor = str(candidate.player or "").strip()
                state_before = model.players.get(actor)
                contribution_before = (
                    int(state_before.street_contribution)
                    if state_before is not None
                    else None
                )
                target_before = int(model.current_target)
                expected_before = model.next_actor()
                applied = apply_seat_timeline_candidate(model, candidate)
                diagnostic.update(applied)
                diagnostic["state_mutated"] = (
                    str(applied.get("status") or "")
                    == ValidationStatus.SUPPORTED.value
                )
                if applied.get("status") != ValidationStatus.SUPPORTED.value:
                    counter = (
                        "contradicted"
                        if applied.get("status")
                        == ValidationStatus.CONTRADICTED.value
                        else "unresolved"
                    )
                    application[counter] += 1
                    application["rows"].append(diagnostic)
                    continue

                semantic = SemanticType(str(applied["semantic_action"]))
                state_after = model.players[actor]
                event = {
                    "primary": True,
                    "primary_path_status": "PRIMARY_ACCEPTED",
                    "provenance_status": ActionResolutionStatus.DIRECT_VISUAL.value,
                    "derivation_category": "DIRECT_VISUAL",
                    "street": current_street,
                    "event_type": _event_type(semantic),
                    "semantic_action": semantic.value,
                    "actor": actor,
                    "actor_seat": int(candidate.seat),
                    "expected_actor": expected_before,
                    "expected_actor_seat": player_to_seat.get(expected_before),
                    "timestamp_sec": candidate.timestamp_sec,
                    "source_frame_index": int(candidate.representative_frame),
                    "event_source_frame": int(candidate.representative_frame),
                    "confirmation_frame": _safe_int(row.get("source_frame_index")),
                    "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    "source_street": current_street,
                    "confirmation_street": current_street,
                    "bound_street": current_street,
                    "binding_reason": "same_hand_same_street_seat_timeline_direct",
                    "seat_timeline_occurrence_id": candidate.occurrence_id,
                    "source_action_evidence": candidate.public(),
                    "evidence_source": candidate.source,
                    "sizing_raw_text": None,
                    "sizing_candidate": None,
                    "sizing_used_candidate": None,
                    "sizing_confidence": 0.0,
                    "sizing_status": "NOT_APPLICABLE_DIRECT_ACTION_LABEL",
                    "stack_before": candidate.stack_before,
                    "stack_after": candidate.stack_after,
                    "stack_delta": candidate.stack_delta,
                    "stack_confidence": min(
                        float(candidate.action_confidence),
                        float(candidate.visual_confidence),
                    ),
                    "stack_validation": applied.get("stack_validation"),
                    "previous_street_contribution": contribution_before,
                    "current_bet_before": target_before,
                    "incremental_amount": _safe_int(
                        applied.get("incremental_amount")
                    ),
                    "total_street_contribution": int(
                        state_after.street_contribution
                    ),
                    "raise_to": (
                        int(state_after.street_contribution)
                        if semantic
                        in {
                            SemanticType.RAISE_TO,
                            SemanticType.RAISE_TO_ALL_IN,
                        }
                        else None
                    ),
                    "all_in": semantic
                    in {
                        SemanticType.CALL_ALL_IN,
                        SemanticType.BET_ALL_IN,
                        SemanticType.RAISE_TO_ALL_IN,
                    },
                    "status": ValidationStatus.SUPPORTED.value,
                    "reason_codes": [
                        "DIRECT_SEAT_TIMELINE_VISUAL",
                        "BETTING_ROUND_SUPPORTED",
                    ],
                    "contradictions": list(applied.get("contradictions") or []),
                    "poker_math": dict(applied.get("poker_math") or {}),
                }
                report["events"].append(event)
                report["primary_actions_emitted"] += 1
                application["supported"] += 1
                application["rows"].append(diagnostic)
                if (
                    pending_candidate is not None
                    and pending_candidate.actor == actor
                ):
                    pending_candidate = None
                window_actor = None
                window_started = None
                timeout_recorded_for = None

        def append_mandatory_slots(
            slots: Sequence[MandatoryMissingActionSlot],
        ) -> None:
            def slot_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
                return (
                    row.get("street"),
                    row.get("actor"),
                    row.get("action_order_index"),
                    row.get("current_bet"),
                    row.get("actor_contribution"),
                )

            existing = {
                slot_key(row): index
                for index, row in enumerate(
                    report["mandatory_missing_action_slots"]
                )
                if isinstance(row, Mapping)
            }
            for slot in slots:
                public = slot.public()
                key = slot_key(public)
                existing_index = existing.get(key)
                if existing_index is None:
                    report["mandatory_missing_action_slots"].append(public)
                    existing[key] = len(
                        report["mandatory_missing_action_slots"]
                    ) - 1
                else:
                    old = report["mandatory_missing_action_slots"][
                        existing_index
                    ]
                    # A later downstream consequence may close a slot first
                    # seen as ambiguous.  Preserve one structural slot and
                    # upgrade it to the final resolved record.
                    if bool(old.get("blocker")) and not bool(
                        public.get("blocker")
                    ):
                        report["mandatory_missing_action_slots"][
                            existing_index
                        ] = public

        def downstream_showdown_participants() -> set[str]:
            latest_primary_frame = max(
                (
                    _safe_int(event.get("source_frame_index")) or -1
                    for event in report["events"]
                ),
                default=-1,
            )
            participants: set[str] = set()
            for row in hand.get("shown_cards") or []:
                if not isinstance(row, Mapping):
                    continue
                actor = str(row.get("player") or "").strip()
                frames = [
                    int(frame)
                    for value in row.get("source_frames") or []
                    if (frame := _safe_int(value)) is not None
                ]
                if (
                    actor in model.players
                    and (not frames or max(frames) >= latest_primary_frame)
                ):
                    participants.add(actor)
            for event in hand.get("showdown_events") or []:
                if not isinstance(event, Mapping):
                    continue
                actor = str(event.get("actor") or "").strip()
                source = event.get("source") if isinstance(event.get("source"), Mapping) else {}
                frame = _safe_int(event.get("source_frame_index"))
                if frame is None:
                    frame = _safe_int(source.get("source_frame_index"))
                if (
                    actor in model.players
                    and (frame is None or frame >= latest_primary_frame)
                ):
                    participants.add(actor)
            return participants

        def downstream_action_participants(
            *,
            after_frame: int | None,
            after_street: str,
        ) -> set[str]:
            """Actors proven live by a later-street, actor-bound action.

            Source actions are collected before reconstruction starts, so they
            are legitimate downstream evidence even when the current passive
            street has no readable action labels.  They are used only to rule
            out an otherwise-ambiguous zero-cost fold; they never supply the
            missing passive action itself.
            """

            try:
                current_rank = STREETS.index(str(after_street))
            except ValueError:
                return set()
            participants: set[str] = set()
            for action in source_actions:
                actor = str(action.get("actor") or "").strip()
                source_street = str(
                    action.get("source_street") or ""
                ).strip().lower()
                frame = _safe_int(action.get("event_source_frame"))
                if (
                    actor not in model.players
                    or source_street not in STREETS
                    or STREETS.index(source_street) <= current_rank
                    or (
                        after_frame is not None
                        and frame is not None
                        and frame <= int(after_frame)
                    )
                ):
                    continue
                participants.add(actor)
            return participants

        def downstream_frame_action_participants(
            *,
            after_frame: int | None,
        ) -> set[str]:
            """Actors proven live by a new actor-bound action after a frame.

            Chat street labels can lag by more than one street, so physical
            frame order is the authoritative boundary here.  A semantic line
            already seen at or before the boundary is excluded as persistent
            chat-panel noise; only a new later fold or monetary action proves
            that the actor survived the earlier zero-cost decision.
            """

            if after_frame is None:
                return set()
            prior_semantics = {
                (
                    str(action.get("actor") or "").strip(),
                    str(action.get("event_type") or "").strip().lower(),
                    int(_safe_int(action.get("amount")) or 0),
                )
                for action in transition_source_actions
                if (_safe_int(action.get("event_source_frame")) or 10**12)
                <= int(after_frame)
            }
            participants: set[str] = set()
            for action in transition_source_actions:
                actor = str(action.get("actor") or "").strip()
                event_type = str(action.get("event_type") or "").strip().lower()
                frame = _safe_int(action.get("event_source_frame"))
                signature = (
                    actor,
                    event_type,
                    int(_safe_int(action.get("amount")) or 0),
                )
                if (
                    actor not in model.players
                    or frame is None
                    or int(frame) <= int(after_frame)
                    or event_type == "checks"
                    or signature in prior_semantics
                ):
                    continue
                participants.add(actor)
            return participants

        for row in rows:
            interval_start_frame = previous_observation_frame
            current_observation_frame = _safe_int(row.get("source_frame_index"))
            if current_observation_frame is not None:
                previous_observation_frame = int(current_observation_frame)
            observed_street = _row_street(row) or current_street
            # The first table sample of a new epoch can still carry the board
            # label cached from the previous hand.  PREFLOP is authoritative
            # until a later sample belonging to this epoch confirms advance.
            if not epoch_observation_seen:
                epoch_observation_seen = True
                row_merge_pos = _safe_int(row.get("merge_frame_pos"))
                boundary_sample = bool(
                    start_merge_pos is not None
                    and row_merge_pos is not None
                    and row_merge_pos <= int(start_merge_pos)
                )
                if observed_street != "preflop" and boundary_sample:
                    observed_street = "preflop"
                    report["stale_epoch_street_observations_ignored"] += 1
                    # Do not let action/stack deltas carried by that same stale
                    # boundary sample seed the new hand either.
                    continue
            row_merge_pos = _safe_int(row.get("merge_frame_pos"))
            if (
                baseline_supported
                and baseline_confirmation_merge_pos is not None
                and row_merge_pos is not None
                and row_merge_pos < baseline_confirmation_merge_pos
            ):
                # The snapshot may be confirmed from a short multi-frame hand-
                # start mosaic.  Earlier rows can still show the previous-hand
                # payout state; they cannot become current-hand stack deltas.
                report["stale_epoch_street_observations_ignored"] += 1
                continue
            observed_index = STREETS.index(observed_street)
            if observed_index < current_street_index:
                decision = _street_transition_decision(
                    current_street=current_street,
                    observed_street=observed_street,
                    model=model,
                )
                report["street_transition_stale_observations_ignored"] += 1
                report["street_transition_observations"].append(
                    {
                        **decision,
                        "source_frame_index": _safe_int(row.get("source_frame_index")),
                        "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                        "timestamp_sec": _row_time(row, source_fps=self.source_fps),
                        "street_confidence": _safe_float(row.get("street_confidence")),
                        "physical_street_retained": True,
                    }
                )
                continue
            if observed_index == current_street_index:
                report["street_transition_duplicate_observations_ignored"] += 1
            transition_street = (
                observed_street if observed_index > current_street_index else None
            )
            if (
                transition_street is not None
                and pending_candidate is None
                and model.closed
            ):
                if not apply_street_transition_if_legal(transition_street, row):
                    continue
                transition_street = None

            apply_due_seat_timeline_candidates(
                through_frame=current_observation_frame,
                row=row,
            )

            seat_states = {
                int(seat): str(value or "").upper()
                for seat, value in _value_map(row, "seat_state_by_seat").items()
            }
            seat_status_evidence = {
                int(seat): dict(value)
                for seat, value in _value_map(
                    row, "seat_status_evidence_by_seat"
                ).items()
                if isinstance(value, Mapping)
            }
            for seat, state in seat_states.items():
                actor = seats.get(int(seat))
                evidence = seat_status_evidence.get(int(seat), {})
                confirmed = bool(evidence.get("confirmed"))
                if actor and state == "SITOUT" and confirmed:
                    sitout_names.add(actor)
                elif (
                    actor
                    and state == "ACTIVE"
                    and str(evidence.get("transition") or "")
                    == "SITOUT_TO_ACTIVE_CONFIRMED"
                ):
                    sitout_names.discard(actor)
                if evidence:
                    report["seat_status_observations"].append(
                        {
                            "seat": int(seat),
                            "actor": actor,
                            "street": current_street,
                            "source_frame_index": _safe_int(
                                row.get("source_frame_index")
                            ),
                            **evidence,
                        }
                    )

            monitored = {
                player_to_seat[name]
                for name in model.eligible_players
                if name in player_to_seat
            }
            report["sizing_roi_cheap_checks"] += len(monitored)
            report["stack_roi_cheap_checks"] += len(monitored)

            sizing_candidates = _number_map(row, "sizing_candidate_by_seat")
            sizing_confidence = _float_map(row, "sizing_confidence_by_seat")
            sizing_raw = _value_map(row, "sizing_raw_text_by_seat")
            sizing_status = _value_map(row, "sizing_status_by_seat")
            changed = {
                int(seat)
                for seat, flag in _value_map(row, "action_bet_changed_by_seat").items()
                if bool(flag)
            }
            report["sizing_ocr_calls"] += sum(
                1 for seat in monitored if seat in sizing_status or seat in sizing_candidates
            )
            usable_sizing_candidates = {
                seat: candidate
                for seat, candidate in sizing_candidates.items()
                if float(sizing_confidence.get(seat, 0.0))
                >= self.min_sizing_confidence
                and _numeric_grouping_valid(sizing_raw.get(seat))
            }
            table_visual_events = [
                dict(event)
                for event in list(row.get("table_visual_events") or [])
                if isinstance(event, Mapping)
            ]
            sizing_quarantine_seats: set[int] = set()
            stack_quarantine_seats: set[int] = set()
            for table_event in table_visual_events:
                affected = {
                    int(seat)
                    for value in list(table_event.get("affected_seats") or [])
                    if (seat := _safe_int(value)) is not None
                }
                scope = affected or set(monitored)
                if bool(table_event.get("excludes_betting_sizing", True)):
                    sizing_quarantine_seats.update(scope)
                if bool(table_event.get("excludes_stack_reconstruction", False)):
                    stack_quarantine_seats.update(scope)
                report["non_betting_visual_events"].append(
                    {
                        **table_event,
                        "street": current_street,
                        "source_frame_index": _safe_int(row.get("source_frame_index")),
                        "quarantined_sizing_seats": sorted(scope),
                    }
                )
            quarantined_candidates = {
                seat: usable_sizing_candidates[seat]
                for seat in sizing_quarantine_seats
                if seat in usable_sizing_candidates
            }
            for seat in sizing_quarantine_seats:
                usable_sizing_candidates.pop(seat, None)
                changed.discard(seat)
            if quarantined_candidates:
                report["sizing_candidates_quarantined"] += len(quarantined_candidates)
                report["waiting_states"].append(
                    {
                        "state": "NON_BETTING_OVERLAY_QUARANTINE",
                        "primary_path_status": "REJECTED_NON_BETTING_VISUAL_EVENT",
                        "provenance_status": ActionResolutionStatus.REJECTED_ILLEGAL.value,
                        "street": current_street,
                        "sizing_candidates": quarantined_candidates,
                        "table_visual_events": table_visual_events,
                        "source_frame_index": _safe_int(row.get("source_frame_index")),
                        "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                        "drop_reason": "numeric_overlay_is_not_betting_action",
                    }
                )
            # Preserve monetary-looking OCR that failed conservative numeric
            # grouping.  It is not a candidate and cannot advance PRIMARY, but
            # the existing waiting-state diagnostics must explain where it
            # stopped (for example raw ``700 2.``).
            expected_before_row = model.next_actor()
            expected_seat_before_row = (
                player_to_seat.get(str(expected_before_row))
                if expected_before_row is not None
                else None
            )
            for seat, raw_text in sizing_raw.items():
                raw_value = str(raw_text or "").strip()
                if not re.search(r"\d", raw_value) or _numeric_grouping_valid(raw_value):
                    continue
                report["waiting_states"].append(
                    {
                        "state": "UNRESOLVED_ACTION_EVIDENCE",
                        "primary_path_status": "SIZING_UNRESOLVED",
                        "street": current_street,
                        "actor": seats.get(seat),
                        "actor_seat": int(seat),
                        "actor_resolution_status": (
                            "RESOLVED_EXPECTED"
                            if int(seat) == expected_seat_before_row
                            else "RESOLVED_NOT_EXPECTED"
                        ),
                        "expected_actor": expected_before_row,
                        "expected_actor_seat": expected_seat_before_row,
                        "sizing_raw_text": raw_value,
                        "sizing_candidate": sizing_candidates.get(seat),
                        "sizing_confidence": float(sizing_confidence.get(seat, 0.0)),
                        "sizing_status": sizing_status.get(seat),
                        "numeric_resolution_status": "INVALID_GROUPING",
                        "drop_reason": "invalid_numeric_grouping",
                        "source_frame_index": _safe_int(row.get("source_frame_index")),
                        "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    }
                )
            center_collected_pot = _safe_int(row.get("pot_center_observed_chips"))
            top_live_pot = _safe_int(row.get("pot_top_observed_chips"))
            top_raw = row.get("pot_top_raw_text")
            top_visible_numeric = bool(
                str(row.get("pot_top_status") or "").upper() == "VISIBLE"
                and top_live_pot is not None
                and _numeric_grouping_valid(top_raw)
            )
            center_raw = row.get("pot_center_raw_text")
            center_visible_numeric = bool(
                center_collected_pot is not None
                and (
                    float(
                        _safe_float(row.get("pot_center_confidence")) or 0.0
                    )
                    >= 0.70
                    or (
                        str(row.get("pot_center_status") or "").upper()
                        == "VISIBLE"
                        and _numeric_grouping_valid(center_raw)
                    )
                )
            )
            pot_evidence_confident = bool(
                center_collected_pot is not None
                and top_live_pot is not None
                and float(_safe_float(row.get("pot_center_confidence")) or 0.0) >= 0.70
                # The legacy top ROI reports VISIBLE parsed integers but does
                # not always emit a confidence score.  A visible, correctly
                # grouped value is a calibrated numeric observation, not an
                # invitation to trust unreadable OCR.
                and (
                    float(_safe_float(row.get("pot_top_confidence")) or 0.0) >= 0.70
                    or top_visible_numeric
                )
            )

            row_time = _row_time(row, source_fps=self.source_fps)
            current_stacks = _number_map(row, "stack_chips_by_seat")
            explicit_stack_deltas = _number_map(row, "stack_delta_by_seat")
            stack_observation_states = _value_map(
                row, "stack_observation_state_by_seat"
            )
            for seat in stack_quarantine_seats:
                stack_observation_states[seat] = "STACK_NON_BETTING_EVENT"
            stack_confidence = _float_map(row, "stack_confidence_by_seat")
            stack_ocr_ran = _value_map(row, "stack_ocr_ran_by_seat")
            stack_cache_reused = _value_map(row, "stack_cache_reused_by_seat")
            report["stack_ocr_calls"] += sum(
                1 for seat in monitored if bool(stack_ocr_ran.get(seat))
            )
            report["stack_cache_reuse"] += sum(
                1 for seat in monitored if bool(stack_cache_reused.get(seat))
            )

            row_stack_evidence: dict[int, dict[str, Any]] = {}
            for seat in monitored:
                watch = stack_watch.setdefault(seat, StackWatch())
                before = watch.last_confirmed_stack
                independent_before = watch.last_independent_stack
                independent_before_frame = watch.last_independent_frame
                observation_state = str(
                    stack_observation_states.get(seat) or ""
                ).upper()
                if observation_state == "STACK_NON_BETTING_EVENT":
                    watch.non_betting_quarantine_open = True
                    watch.stack_delta = None
                    report["stack_evidence_quarantined"] += 1
                    row_stack_evidence[seat] = {
                        "before": before,
                        "after": None,
                        "delta": None,
                        "confidence": watch.confidence,
                        "confirmed": False,
                        "observation_state": observation_state,
                        "delayed_after_occlusion": False,
                        "certified": False,
                        "scope": "NO_STACK_EVIDENCE",
                        "provenance": "non_betting_table_visual_event",
                    }
                    continue
                is_occluded_observation = observation_state in {
                    "STACK_OCCLUDED",
                    "STACK_OVERLAY_CONTAMINATED",
                }
                if is_occluded_observation:
                    if not watch.occlusion_open:
                        watch.occlusion_started_frame = _safe_int(
                            row.get("source_frame_index")
                        )
                        watch.occlusion_started_timestamp = row_time
                    watch.occlusion_open = True
                    watch.stack_delta = None
                    report["stack_occluded_observations"] += 1
                    row_stack_evidence[seat] = {
                        "before": before,
                        "after": None,
                        "delta": None,
                        "confidence": watch.confidence,
                        "confirmed": False,
                        "observation_state": observation_state,
                        "delayed_after_occlusion": False,
                        "occlusion_started_frame": watch.occlusion_started_frame,
                        "certified": False,
                        "scope": "NO_STACK_EVIDENCE",
                        "provenance": "overlay_or_occluded_stack_roi",
                    }
                    continue
                after = current_stacks.get(seat)
                if watch.non_betting_quarantine_open:
                    if after is not None:
                        # Reward/payout changes are real stack observations but
                        # are not voluntary chip commitments.  Rebase once and
                        # withhold the cross-overlay delta from action inference.
                        watch.current_stack = int(after)
                        watch.last_confirmed_stack = int(after)
                        watch.last_independent_stack = int(after)
                        watch.last_independent_frame = _safe_int(
                            row.get("source_frame_index")
                        )
                        watch.confidence = float(stack_confidence.get(seat, 0.75))
                        watch.non_betting_quarantine_open = False
                    row_stack_evidence[seat] = {
                        "before": before,
                        "after": after,
                        "delta": None,
                        "confidence": watch.confidence,
                        "confirmed": False,
                        "observation_state": "POST_NON_BETTING_EVENT_REBASE",
                        "delayed_after_occlusion": False,
                        "certified": False,
                        "scope": "NO_STACK_EVIDENCE",
                        "provenance": "post_non_betting_event_rebaseline",
                    }
                    continue
                if (
                    authoritative_epoch_id
                    and before is None
                    and after is not None
                    and bool(stack_cache_reused.get(seat))
                    and not bool(stack_ocr_ran.get(seat))
                ):
                    # A parser history-cache value may belong to the previous
                    # hand.  Until this epoch has either its certified visual
                    # baseline or a fresh OCR observation, it cannot become
                    # the ``before`` side of a monetary stack delta.
                    row_stack_evidence[seat] = {
                        "before": None,
                        "after": None,
                        "delta": None,
                        "confidence": float(
                            stack_confidence.get(seat, watch.confidence)
                        ),
                        "confirmed": False,
                        "observation_state": "EPOCH_INITIAL_CACHE_WITHHELD",
                        "delayed_after_occlusion": False,
                        "certified": False,
                        "scope": "NO_STACK_EVIDENCE",
                        "provenance": "prior_epoch_stack_cache_not_observation",
                        "quality": "UNRESOLVED",
                        "quality_reason": "no_current_epoch_before",
                        "ocr_ran": False,
                        "cache_reused": True,
                        "identity_actor": current_hand_stack_cap_identity_by_seat.get(
                            seat
                        ),
                    }
                    continue
                delta: int | None = None
                confirmed = False
                delayed_after_occlusion = bool(
                    watch.occlusion_open and after is not None
                )
                if after is not None and before is not None and int(after) != int(before):
                    delta = int(after - before)
                    confirmed = True
                elif after is not None and before is not None:
                    delta = 0
                    confirmed = True
                elif seat in explicit_stack_deltas and (
                    before is not None or not authoritative_epoch_id
                ):
                    delta = int(explicit_stack_deltas[seat])
                    confirmed = True
                    if after is None and before is not None:
                        after = int(before + delta)
                confidence = float(stack_confidence.get(seat, watch.confidence))
                fresh_independent_observation = bool(
                    after is not None
                    and seat in certified_stack_identity_by_seat
                    and observation_state
                    in {"VALID_STACK_OBSERVATION", "UNCHANGED_STACK"}
                    and bool(stack_ocr_ran.get(seat))
                    and not bool(stack_cache_reused.get(seat))
                    and confidence >= 0.50
                )
                untrusted_authoritative_change = bool(
                    authoritative_epoch_id
                    and delta is not None
                    and int(delta) != 0
                    and not fresh_independent_observation
                )
                if untrusted_authoritative_change:
                    # A numeric change without a current-epoch identity-bound
                    # OCR pair may be the action label covering the stack.  It
                    # is neither an action amount nor a new stack baseline.
                    row_stack_evidence[seat] = {
                        "before": before,
                        "after": after,
                        "delta": None,
                        "confidence": confidence,
                        "confirmed": False,
                        "observation_state": observation_state,
                        "delayed_after_occlusion": delayed_after_occlusion,
                        "certified": False,
                        "scope": "NO_STACK_EVIDENCE",
                        "provenance": (
                            "uncertified_current_epoch_stack_change_quarantined"
                        ),
                        "quality": "UNRESOLVED",
                        "quality_reason": "no_current_epoch_identity_bound_pair",
                        "ocr_ran": bool(stack_ocr_ran.get(seat)),
                        "cache_reused": bool(stack_cache_reused.get(seat)),
                        "identity_actor": current_hand_stack_cap_identity_by_seat.get(
                            seat
                        ),
                    }
                    report["stack_evidence_quarantined"] += 1
                    continue
                if after is not None:
                    watch.current_stack = int(after)
                    watch.last_confirmed_stack = int(after)
                    watch.confidence = confidence
                    watch.occlusion_open = False
                    watch.occlusion_started_frame = None
                    watch.occlusion_started_timestamp = None
                certified_delta = (
                    int(after - independent_before)
                    if fresh_independent_observation
                    and independent_before is not None
                    else None
                )
                certified = bool(certified_delta is not None)
                if fresh_independent_observation:
                    watch.last_independent_stack = int(after)
                    watch.last_independent_frame = _safe_int(
                        row.get("source_frame_index")
                    )
                    watch.last_independent_confidence = confidence
                watch.stack_delta = delta
                if delta is not None:
                    watch.stack_change_timestamp = row_time
                row_stack_evidence[seat] = {
                    "before": before,
                    "after": after,
                    "delta": delta,
                    "confidence": float(stack_confidence.get(seat, watch.confidence)),
                    "confirmed": bool(confirmed),
                    "observation_state": observation_state,
                    "delayed_after_occlusion": delayed_after_occlusion,
                    "certified": certified,
                    "certified_before": independent_before,
                    "certified_after": int(after) if certified else None,
                    "certified_delta": certified_delta,
                    "certified_before_frame": independent_before_frame,
                    "confirmation_frame": _safe_int(row.get("source_frame_index")),
                    "scope": "INDIVIDUAL_ACTION" if certified else "NO_STACK_EVIDENCE",
                    "provenance": (
                        "current_epoch_fresh_stack_ocr_pair"
                        if certified
                        else "no_independent_stack_pair"
                    ),
                    "quality": (
                        "STABLE"
                        if confirmed and before is not None
                        else "UNRESOLVED"
                    ),
                    "quality_reason": (
                        "same_epoch_before_after_pair"
                        if confirmed and before is not None
                        else "legacy_unbounded_delta_compatibility"
                        if confirmed and not authoritative_epoch_id
                        else "explicit_delta_without_same_epoch_before"
                        if seat in explicit_stack_deltas and before is None
                        else "no_confirmed_pair"
                    ),
                    "ocr_ran": bool(stack_ocr_ran.get(seat)),
                    "cache_reused": bool(stack_cache_reused.get(seat)),
                    "identity_actor": current_hand_stack_cap_identity_by_seat.get(
                        seat
                    ),
                }

            row_action_evidence: dict[str, ActionEvidence] = {}
            for seat in monitored:
                actor = seats.get(seat)
                if not actor:
                    continue
                stack_row = row_stack_evidence.get(seat) or {}
                certified = bool(stack_row.get("certified"))
                stack_before = _safe_int(
                    stack_row.get("certified_before")
                    if certified
                    else stack_row.get("before")
                )
                stack_after = _safe_int(
                    stack_row.get("certified_after")
                    if certified
                    else stack_row.get("after")
                )
                stack_delta = _safe_int(
                    stack_row.get("certified_delta")
                    if certified
                    else stack_row.get("delta")
                )
                trusted_pre_action_cap = bool(
                    stack_before is not None
                    and str(stack_row.get("identity_actor") or "") == actor
                    and str(stack_row.get("provenance") or "")
                    == "uncertified_current_epoch_stack_change_quarantined"
                )
                if trusted_pre_action_cap:
                    # The changed after-value is quarantined, but the before
                    # value was already established by a fresh identity-bound
                    # observation in this epoch and remains a safe stack cap.
                    stack_after = None
                    stack_delta = None
                action_evidence = ActionEvidence(
                    actor=actor,
                    seat=int(seat),
                    stack_before=stack_before,
                    stack_after=stack_after,
                    stack_delta=stack_delta,
                    stack_confirmed=bool(stack_row.get("confirmed")),
                    sizing_total=usable_sizing_candidates.get(seat),
                    sizing_confidence=float(sizing_confidence.get(seat, 0.0)),
                    action_roi_changed=seat in changed,
                    visual_all_in=bool(stack_after == 0 and stack_before is not None),
                    source_frame_index=_safe_int(row.get("source_frame_index")),
                    merge_frame_pos=_safe_int(row.get("merge_frame_pos")),
                    evidence=tuple(
                        item
                        for item, present in (
                            ("physical_board_transition", transition_street is not None),
                            ("fresh_stack_pair", certified),
                            ("stable_stack_observation", bool(stack_row.get("confirmed"))),
                            ("action_bet_roi_changed", seat in changed),
                            ("action_bet_sizing", seat in usable_sizing_candidates),
                            (
                                "trusted_pre_action_stack_cap",
                                trusted_pre_action_cap,
                            ),
                        )
                        if present
                    ),
                    seat_state=seat_states.get(int(seat), "ACTIVE"),
                    seat_status_confirmed=bool(
                        seat_status_evidence.get(int(seat), {}).get("confirmed")
                    ),
                    seat_status_confidence=float(
                        _safe_float(
                            seat_status_evidence.get(int(seat), {}).get(
                                "confidence"
                            )
                        )
                        or 0.0
                    ),
                    seat_status_source_frames=tuple(
                        int(frame)
                        for frame in seat_status_evidence.get(
                            int(seat), {}
                        ).get("source_frames", [])
                        if _safe_int(frame) is not None
                    ),
                )
                row_action_evidence[actor] = action_evidence
                latest_action_evidence_by_actor[actor] = _merge_action_evidence(
                    latest_action_evidence_by_actor.get(actor),
                    action_evidence,
                )
            last_observation_row = dict(row)

            # A physical next street is downstream proof, not merely a marker
            # to reject.  Give the existing formal BettingRound a chance to
            # close the missing response cycle from stack/contribution/ROI
            # evidence before classifying the transition as illegal.
            if (
                transition_street is not None
                and pending_candidate is None
                and not model.closed
            ):
                subsequent_event = {
                    "type": "PHYSICAL_STREET_APPEARED",
                    "street": transition_street,
                    "source_frame_index": _safe_int(row.get("source_frame_index")),
                    "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                }
                transition_source_batch = self._reconcile_transition_source_suffix(
                    transition_source_actions,
                    model=model,
                    player_to_seat=player_to_seat,
                    current_street=current_street,
                    row=row,
                    row_time=row_time,
                    unattributed_ante=unattributed_ante,
                    consumed_source_candidates=consumed_source_candidates,
                    authoritative_epoch_id=str(
                        hand.get("authoritative_epoch_id") or ""
                    ),
                    interval_start_frame=None,
                    current_street_start_frame=current_street_start_frame,
                    passive_survival_actors=(
                        downstream_showdown_participants()
                        | downstream_frame_action_participants(
                            after_frame=_safe_int(row.get("source_frame_index")),
                        )
                    ),
                )
                if transition_source_batch is not None:
                    candidates, batch_complete = self._source_batch_commit_decision(
                        transition_source_batch
                    )
                    transition_diagnostic = dict(
                        transition_source_batch["diagnostic"]
                    )
                    report["source_action_batches"].append(transition_diagnostic)
                    if candidates:
                        for batch_index, candidate in enumerate(candidates):
                            event = self._emit_source_batch_action(
                                model=model,
                                candidate=candidate,
                                row=row,
                                row_time=row_time,
                                row_stack_evidence=row_stack_evidence,
                                batch_id=str(transition_diagnostic["batch_id"]),
                                batch_index=batch_index,
                                batch_size=len(candidates),
                                predicted_final_top=_safe_int(
                                    transition_diagnostic.get(
                                        "predicted_final_top"
                                    )
                                ),
                                observed_final_top=_safe_int(
                                    transition_diagnostic.get(
                                        "observed_final_top"
                                    )
                                ),
                            )
                            event["binding_reason"] = (
                                "physical_transition_source_suffix_exact_pot"
                                if batch_complete
                                else "physical_transition_source_legal_prefix"
                            )
                            report["events"].append(event)
                            consumed_source_candidates.add(
                                candidate.candidate_id
                            )
                            report["primary_actions_emitted"] += 1
                            report["source_actions_accepted_from_batches"] += 1
                        if batch_complete:
                            report["source_action_batches_validated"] += 1
                            report[
                                "transition_source_suffix_batches_validated"
                            ] += 1
                            if apply_street_transition_if_legal(
                                transition_street, row
                            ):
                                continue
                        else:
                            report[
                                "source_action_legal_prefix_batches_committed"
                            ] += 1
                previous = previous_canonical_action()
                # Preserve a seat-bound stack delta observed immediately after
                # an action-overlay occlusion.  A later unchanged sample must
                # not overwrite that stronger evidence before the structural
                # next-street consequence is resolved.
                completion_evidence = dict(latest_action_evidence_by_actor)
                for prior_seat, prior in prior_unresolved_stack_by_seat.items():
                    prior_actor = str(prior.get("actor") or "").strip()
                    prior_stack = dict(prior.get("stack") or {})
                    if (
                        str(prior.get("street") or "") != current_street
                        or prior_actor not in model.players
                        or _safe_int(prior_stack.get("delta")) is None
                    ):
                        continue
                    status = seat_status_evidence.get(int(prior_seat), {})
                    completion_evidence[prior_actor] = ActionEvidence(
                        actor=prior_actor,
                        seat=int(prior_seat),
                        stack_before=_safe_int(prior_stack.get("before")),
                        stack_after=_safe_int(prior_stack.get("after")),
                        stack_delta=_safe_int(prior_stack.get("delta")),
                        stack_confirmed=bool(prior_stack.get("confirmed")),
                        source_frame_index=_safe_int(
                            (prior.get("row") or {}).get(
                                "source_frame_index"
                            )
                        ),
                        merge_frame_pos=_safe_int(
                            prior.get("merge_frame_pos")
                        ),
                        evidence=(
                            "actor_bound_same_street",
                            "delayed_stack_delta_after_occlusion",
                            "physical_board_transition",
                        ),
                        seat_state=seat_states.get(
                            int(prior_seat), "ACTIVE"
                        ),
                        seat_status_confirmed=bool(
                            status.get("confirmed")
                        ),
                        seat_status_confidence=float(
                            _safe_float(status.get("confidence")) or 0.0
                        ),
                        seat_status_source_frames=tuple(
                            int(frame)
                            for frame in status.get("source_frames", [])
                            if _safe_int(frame) is not None
                        ),
                    )

                # A physical pot increase equal to the exact amount owed by
                # the sole pending responder is actor-bound contribution
                # evidence.  This remains usable when an all-in animation
                # covers both the action label and the stack ROI.
                pending_now = sorted(
                    model.pending_responders & model.eligible_players
                )
                observed_terminal_pot = (
                    top_live_pot
                    if top_visible_numeric and top_live_pot is not None
                    else center_collected_pot
                    if center_collected_pot is not None
                    else None
                )
                if len(pending_now) == 1 and observed_terminal_pot is not None:
                    pending_actor = pending_now[0]
                    pending_player = model.players[pending_actor]
                    owed = max(
                        0,
                        int(
                            model.current_target
                            - pending_player.street_contribution
                        ),
                    )
                    accounted_before = sum(
                        int(player.total_hand_contribution)
                        for player in model.players.values()
                    )
                    if (
                        owed > 0
                        and int(observed_terminal_pot)
                        == int(accounted_before + owed)
                    ):
                        completion_evidence[pending_actor] = ActionEvidence(
                            actor=pending_actor,
                            seat=player_to_seat.get(pending_actor),
                            stack_before=pending_player.stack_remaining,
                            contribution_after=int(model.current_target),
                            source_frame_index=_safe_int(
                                row.get("source_frame_index")
                            ),
                            merge_frame_pos=_safe_int(
                                row.get("merge_frame_pos")
                            ),
                            evidence=(
                                "physical_next_street",
                                "sole_pending_responder",
                                "exact_pot_conservation",
                            ),
                        )

                transition_frame = _safe_int(row.get("source_frame_index"))
                must_remain_live = (
                    downstream_showdown_participants()
                    | downstream_action_participants(
                        after_frame=transition_frame,
                        after_street=current_street,
                    )
                    | {
                        seats[seat]
                        for seat, present in _value_map(
                            row, "cards_present_by_seat"
                        ).items()
                        if bool(present)
                        and seat in seats
                        and float(
                            _float_map(
                                row, "cards_present_confidence_by_seat"
                            ).get(seat, 0.0)
                        )
                        >= 0.55
                    }
                )
                highlighted_seat = _safe_int(
                    row.get("action_highlight_seat")
                )
                if (
                    highlighted_seat in seats
                    and float(
                        _safe_float(
                            row.get("action_highlight_confidence")
                        )
                        or 0.0
                    )
                    >= 0.55
                ):
                    # On the first physical sample of the next street, a
                    # reliable action highlight proves that seat survived the
                    # passive round which is being closed now.
                    must_remain_live.add(seats[int(highlighted_seat)])
                gap_after_frame = (
                    _safe_int(previous.get("source_frame_index"))
                    if previous
                    else None
                )
                gap_before_frame = _safe_int(row.get("source_frame_index"))
                local_observations, local_boundary_safe = (
                    _same_street_local_observations(
                        hand=hand,
                        rows=rows,
                        street=current_street,
                        actor=str(model.next_actor() or ""),
                        seat=player_to_seat.get(str(model.next_actor() or "")),
                        after_source_frame_index=gap_after_frame,
                        before_source_frame_index=gap_before_frame,
                    )
                )
                transition_chip_constraints = (
                    *external_chip_constraints,
                    *_stage6_transition_chip_constraints(
                        hand=hand,
                        model=model,
                        row=row,
                        row_stack_evidence=row_stack_evidence,
                        player_to_seat=player_to_seat,
                        canonical_stacks=canonical_stacks,
                        trusted_pot=(
                            observed_terminal_pot
                            if pot_evidence_confident
                            else None
                        ),
                        pot_evidence_confident=pot_evidence_confident,
                    ),
                )
                completion = completion_engine.complete_with_local_evidence(
                    model,
                    hand_id=str(
                        hand.get("hand_id")
                        or hand.get("authoritative_epoch_id")
                        or "unknown"
                    ),
                    hand_epoch_id=str(
                        hand.get("authoritative_epoch_id")
                        or hand.get("hand_id")
                        or "unknown"
                    ),
                    hand_start_frame=_safe_int(
                        hand.get("authoritative_epoch_start_frame")
                    ),
                    hand_end_frame=_safe_int(
                        hand.get("authoritative_epoch_end_frame")
                    ),
                    street_boundary_safe=local_boundary_safe,
                    seat_by_actor=player_to_seat,
                    evidence_by_actor=completion_evidence,
                    consequence=DownstreamConsequence.NEXT_STREET,
                    local_observations=local_observations,
                    chip_constraints=transition_chip_constraints,
                    source_gap_boundaries={
                        "after_source_frame_index": gap_after_frame,
                        "before_source_frame_index": gap_before_frame,
                        "before_merge_frame_pos": _safe_int(
                            row.get("merge_frame_pos")
                        ),
                    },
                    previous_canonical_action=previous,
                    next_observed_event=subsequent_event,
                    action_order_start=len(report["events"]),
                    must_remain_live=sorted(must_remain_live),
                )
                if completion.local_recovery_results:
                    report.setdefault("local_evidence_recovery", []).extend(
                        {
                            "trigger": "PHYSICAL_NEXT_STREET",
                            **dict(local_row),
                        }
                        for local_row in completion.local_recovery_results
                    )
                append_mandatory_slots(completion.slots)
                report["reconstruction_fixpoint_trace"].extend(
                    {
                        **dict(trace_row),
                        "hand": hand.get("hand_id"),
                        "epoch": hand.get("authoritative_epoch_id"),
                        "trigger": "PHYSICAL_NEXT_STREET",
                        "fixpoint_run_index": len(
                            report["consequence_resolutions"]
                        ),
                    }
                    for trace_row in completion.iteration_trace
                )
                consequence = completion.resolution
                consequence_report = consequence.public()
                consequence_report.update(
                    {
                        "hand": hand.get("hand_id"),
                        "epoch": hand.get("authoritative_epoch_id"),
                        "street": current_street,
                        "subsequent_event": subsequent_event,
                        "mandatory_slots": [
                            slot.public() for slot in completion.slots
                        ],
                        "round_closed": completion.round_closed,
                        "transition_allowed": completion.transition_allowed,
                        "fixpoint_stop_reason": completion.stop_reason,
                        "fixpoint_iteration_trace": list(
                            completion.iteration_trace
                        ),
                    }
                )
                report["consequence_resolutions"].append(consequence_report)
                if completion.resolved_sequence:
                    for hypothesis, applied in zip(
                        completion.resolved_sequence,
                        completion.applied_validations,
                    ):
                        prior_seat = player_to_seat.get(hypothesis.actor)
                        prior = (
                            prior_unresolved_stack_by_seat.pop(
                                int(prior_seat), None
                            )
                            if prior_seat is not None
                            else None
                        )
                        if prior is not None:
                            for waiting in reversed(
                                report["waiting_states"]
                            ):
                                if (
                                    waiting.get("state")
                                    == "STACK_DELTA_AFTER_OCCLUSION_UNRESOLVED"
                                    and _safe_int(
                                        waiting.get("expected_actor_seat")
                                    )
                                    == int(prior_seat)
                                    and not waiting.get("resolved")
                                ):
                                    waiting.update(
                                        {
                                            "resolved": True,
                                            "primary_path_status": (
                                                "RESOLVED_BY_NEXT_STREET_"
                                                "ACTOR_BOUND_STACK_DELTA"
                                            ),
                                            "drop_reason": None,
                                        }
                                    )
                                    report[
                                        "unresolved_occlusion_deltas"
                                    ] = max(
                                        0,
                                        int(
                                            report[
                                                "unresolved_occlusion_deltas"
                                            ]
                                        )
                                        - 1,
                                    )
                                    break
                        if applied.status is not ValidationStatus.SUPPORTED:
                            raise AssertionError(
                                "consequence-derived action was not SUPPORTED by BettingRound"
                            )
                        event = self._emit_consequence_derived(
                            hypothesis=hypothesis,
                            resolution=consequence,
                            applied=applied,
                            street=current_street,
                            row=row,
                            row_time=row_time,
                            subsequent_event=subsequent_event,
                        )
                        matching_slot = next(
                            (
                                slot
                                for slot in completion.slots
                                if not slot.blocker
                                and slot.actor == hypothesis.actor
                                and slot.final_resolution
                                == hypothesis.public()
                            ),
                            None,
                        )
                        event["fixpoint_iteration"] = (
                            matching_slot.fixpoint_iteration
                            if matching_slot is not None
                            else None
                        )
                        if event.get("actor_seat") is None:
                            event["actor_seat"] = player_to_seat.get(
                                hypothesis.actor
                            )
                            event["expected_actor_seat"] = event[
                                "actor_seat"
                            ]
                        report["events"].append(event)
                        report["primary_actions_emitted"] += 1
                        report["derived_actions"] += 1
                        self._mark_consequence_resolution(
                            report,
                            actor=hypothesis.actor,
                            street=current_street,
                            resolution_frame=_safe_int(
                                row.get("source_frame_index")
                            ),
                        )
                        if hypothesis.semantic_type is SemanticType.FOLD:
                            report["inferred_folds"] += 1
                        elif hypothesis.semantic_type is SemanticType.CHECK:
                            report["inferred_checks"] += 1
                if completion.transition_allowed:
                    if apply_street_transition_if_legal(transition_street, row):
                        # The transition frame supplied evidence for the round
                        # that just closed; its pixels cannot also create a
                        # second action on the newly opened street.
                        continue
                if not completion.transition_allowed:
                    if consequence.status is ActionResolutionStatus.CONTRADICTED:
                        report["contradicted_actions"] += 1
                    else:
                        report["unresolved_actions"] += 1
                    report["waiting_states"].append(
                        {
                            "state": "MISSING_ACTION_CONSEQUENCE_UNRESOLVED",
                            "primary_path_status": consequence.status.value,
                            "provenance_status": consequence.status.value,
                            "street": current_street,
                            "expected_actor": consequence.expected_actor,
                            "expected_actor_seat": player_to_seat.get(
                                str(consequence.expected_actor or "")
                            ),
                            "candidate_actions_before": list(
                                consequence.candidate_actions_before
                            ),
                            "mandatory_slot": (
                                completion.slots[-1].public()
                                if completion.slots
                                else None
                            ),
                            "rejected_candidates": list(
                                consequence.rejected_candidates
                            ),
                            "surviving_sequences": list(
                                consequence.surviving_sequences
                            ),
                            "reason_codes": list(consequence.reason_codes),
                            "subsequent_event": consequence_report[
                                "subsequent_event"
                            ],
                        }
                    )
                    apply_street_transition_if_legal(transition_street, row)
                    continue

            row_source_actions = self._source_actions_for_row(source_actions, row)
            row_source_actions = self._physically_rebind_source_actions(
                row_source_actions,
                current_street=current_street,
                current_street_start_frame=current_street_start_frame,
                row=row,
            )
            row_frame = _safe_int(row.get("source_frame_index"))
            for seat, evidence in row_stack_evidence.items():
                if not bool(evidence.get("certified")):
                    continue
                if bool(evidence.get("delayed_after_occlusion")):
                    evidence["scope"] = "STACK_SCOPE_AMBIGUOUS"
                    continue
                interval_start = _safe_int(evidence.get("certified_before_frame"))
                actor_source_actions = [
                    action
                    for action in source_actions
                    if _safe_int(action.get("actor_seat")) == int(seat)
                    and (
                        interval_start is None
                        or int(_safe_int(action.get("event_source_frame")) or -1)
                        > interval_start
                    )
                    and (
                        row_frame is None
                        or int(_safe_int(action.get("event_source_frame")) or 10**12)
                        <= row_frame
                    )
                ]
                prior_primary_actions = [
                    event
                    for event in report["events"]
                    if _safe_int(event.get("actor_seat")) == int(seat)
                    and int(_safe_int(event.get("incremental_amount")) or 0) > 0
                    and (
                        interval_start is None
                        or int(_safe_int(event.get("confirmation_frame")) or -1)
                        > interval_start
                    )
                    and (
                        row_frame is None
                        or int(_safe_int(event.get("confirmation_frame")) or 10**12)
                        < row_frame
                    )
                ]
                bounded_action_count = len(actor_source_actions) + len(
                    prior_primary_actions
                )
                if seat in usable_sizing_candidates and not actor_source_actions:
                    bounded_action_count += 1
                if bounded_action_count > 1:
                    evidence["scope"] = "BATCH_LEVEL_ONLY"
            consumed_stack_seats: set[int] = set()
            if pending_candidate is not None:
                row_merge_pos = _safe_int(row.get("merge_frame_pos"))
                row_frame = _safe_int(row.get("source_frame_index"))
                if transition_street is not None:
                    if pending_candidate.transition_frame is None:
                        pending_candidate.transition_frame = row_frame
                        pending_candidate.transition_merge_pos = row_merge_pos
                    pending_candidate.confirmation_street = transition_street

                pending_stack = row_stack_evidence.get(
                    pending_candidate.actor_seat
                ) or {}
                transition_confirmation_model = deepcopy(model)
                transition_confirmation_amount = (
                    pending_candidate.total_street_contribution
                    if pending_candidate.semantic_type
                    in {
                        SemanticType.RAISE_TO,
                        SemanticType.RAISE_TO_ALL_IN,
                    }
                    else pending_candidate.incremental_amount
                )
                transition_confirmation_apply = (
                    transition_confirmation_model.apply(
                        pending_candidate.semantic_type,
                        pending_candidate.actor,
                        transition_confirmation_amount,
                    )
                    if transition_street is not None
                    and model.next_actor() == pending_candidate.actor
                    and current_street == pending_candidate.source_street
                    else None
                )
                transition_negative_seats = {
                    seat
                    for seat, evidence in row_stack_evidence.items()
                    if int(_safe_int(evidence.get("delta")) or 0) < 0
                }
                transition_competing_source = bool(
                    transition_street is not None
                    and any(
                        str(action.get("source_street") or "")
                        == transition_street
                        for action in row_source_actions
                    )
                )
                transition_survival_actors = (
                    downstream_showdown_participants()
                    | downstream_frame_action_participants(
                        after_frame=row_frame
                    )
                )
                source_and_transition_close_round = bool(
                    transition_confirmation_apply is not None
                    and transition_confirmation_apply.status
                    is ValidationStatus.SUPPORTED
                    and transition_confirmation_model.closed
                    and not transition_negative_seats
                    and not transition_competing_source
                    and pending_candidate.actor in transition_survival_actors
                )
                if source_and_transition_close_round:
                    event = self._emit_source_batch_action(
                        model=model,
                        candidate=pending_candidate,
                        row=row,
                        row_time=row_time,
                        row_stack_evidence={},
                        batch_id=(
                            "source+exact-pot+physical-transition"
                        ),
                        batch_index=0,
                        batch_size=1,
                        predicted_final_top=(
                            pending_candidate.expected_total_pot
                        ),
                        observed_final_top=(
                            pending_candidate.top_live_pot_chips
                        ),
                    )
                    event.update(
                        {
                            "binding_reason": (
                                "source_exact_pot_confirmed_by_physical_next_street"
                            ),
                            "confirmation_street": transition_street,
                            "cross_transition_confirmation": True,
                            "reason_codes": [
                                "EXACT_SOURCE_POT_AND_NEXT_STREET_CLOSE_ROUND"
                            ],
                        }
                    )
                    report["events"].append(event)
                    consumed_source_candidates.add(
                        pending_candidate.candidate_id
                    )
                    report["primary_actions_emitted"] += 1
                    report["source_confirmations_from_physical_transition"] += 1
                    pending_candidate = None
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    apply_street_transition_if_legal(
                        str(transition_street), row
                    )
                    continue
                pending_delta = _safe_int(pending_stack.get("delta"))
                negative_seats = {
                    seat
                    for seat, evidence in row_stack_evidence.items()
                    if int(_safe_int(evidence.get("delta")) or 0) < 0
                }
                competing_current_source = bool(
                    transition_street is not None
                    and any(
                        str(action.get("source_street") or "")
                        == transition_street
                        for action in row_source_actions
                    )
                )
                actor_mismatch = bool(
                    negative_seats
                    and negative_seats != {pending_candidate.actor_seat}
                )
                amount_mismatch = bool(
                    pending_delta is not None
                    and pending_delta < 0
                    and abs(int(pending_delta))
                    != int(pending_candidate.incremental_amount)
                )
                row_gap = (
                    int(row_merge_pos - pending_candidate.event_source_merge_pos)
                    if row_merge_pos is not None
                    and pending_candidate.event_source_merge_pos is not None
                    else None
                )
                time_gap = (
                    float(row_time - pending_candidate.event_source_timestamp)
                    if row_time is not None
                    and pending_candidate.event_source_timestamp is not None
                    else None
                )
                expired = bool(
                    (row_gap is not None and row_gap > self.transition_confirmation_max_rows)
                    or (
                        time_gap is not None
                        and time_gap > self.transition_confirmation_max_sec
                    )
                )
                exact_confirmation = bool(
                    pending_delta is not None
                    and int(pending_delta)
                    == -int(pending_candidate.incremental_amount)
                    and not actor_mismatch
                    and not competing_current_source
                    and not expired
                    and model.next_actor() == pending_candidate.actor
                    and current_street == pending_candidate.source_street
                )
                if exact_confirmation:
                    event = self._emit_pending_confirmation(
                        model=model,
                        candidate=pending_candidate,
                        confirmation_row=row,
                        confirmation_time=row_time,
                        confirmation_stack=pending_stack,
                        confirmation_street=(
                            transition_street or current_street
                        ),
                    )
                    report["events"].append(event)
                    report["primary_actions_emitted"] += 1
                    report["delayed_stack_confirmations"] += 1
                    for diagnostic in reversed(report["waiting_states"]):
                        if (
                            diagnostic.get("state")
                            == "UNRESOLVED_ACTION_EVIDENCE"
                            and _safe_int(
                                diagnostic.get("expected_actor_seat")
                            )
                            == pending_candidate.actor_seat
                            and _safe_int(
                                diagnostic.get("event_source_frame")
                            )
                            == pending_candidate.event_source_frame
                        ):
                            diagnostic.update(
                                {
                                    "state": "ACTION_EVIDENCE_RESOLVED",
                                    "primary_path_status": (
                                        "RESOLVED_BY_DELAYED_STACK_"
                                        "CONFIRMATION"
                                    ),
                                    "resolved": True,
                                    "resolution_confirmation_frame": (
                                        row_frame
                                    ),
                                    "drop_reason": None,
                                }
                            )
                            report["unresolved_actions"] = max(
                                0, int(report["unresolved_actions"]) - 1
                            )
                            break
                    if bool(pending_stack.get("delayed_after_occlusion")):
                        report["delayed_occlusion_confirmations"] += 1
                    if event["cross_transition_confirmation"]:
                        report["cross_transition_confirmations"] += 1
                    consumed_source_candidates.add(pending_candidate.candidate_id)
                    consumed_stack_seats.add(pending_candidate.actor_seat)
                    pending_candidate = None
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    if transition_street is not None:
                        if not apply_street_transition_if_legal(transition_street, row):
                            continue
                elif actor_mismatch or amount_mismatch or competing_current_source or expired:
                    reason = (
                        "competing_current_street_action"
                        if competing_current_source
                        else "actor_mismatch"
                        if actor_mismatch
                        else "amount_mismatch"
                        if amount_mismatch
                        else "confirmation_window_expired"
                    )
                    report["waiting_states"].append(
                        {
                            "state": "PREVIOUS_STREET_CONFIRMATION_REJECTED",
                            "primary_path_status": "SOURCE_CANDIDATE_UNRESOLVED",
                            "street": pending_candidate.source_street,
                            "expected_actor": pending_candidate.actor,
                            "expected_actor_seat": pending_candidate.actor_seat,
                            "event_source_frame": pending_candidate.event_source_frame,
                            "confirmation_frame": row_frame,
                            "source_street": pending_candidate.source_street,
                            "confirmation_street": observed_street,
                            "stack_delta": pending_delta,
                            "drop_reason": reason,
                        }
                    )
                    if expired:
                        report["expired_pending_candidates"] += 1
                    else:
                        report["rejected_pending_candidates"] += 1
                    pending_candidate = None
                    if transition_street is not None:
                        if not apply_street_transition_if_legal(transition_street, row):
                            continue
                elif transition_street is not None:
                    # Keep the previous betting round authoritative only for
                    # the bounded confirmation window.  No current-street row
                    # is interpreted through previous-street state while the
                    # exact source-backed candidate remains unresolved.
                    continue

            batch = self._reconcile_source_action_batch(
                row_source_actions,
                model=model,
                player_to_seat=player_to_seat,
                current_street=current_street,
                row=row,
                row_time=row_time,
                unattributed_ante=unattributed_ante,
                consumed_source_candidates=consumed_source_candidates,
                authoritative_epoch_id=str(
                    hand.get("authoritative_epoch_id") or ""
                ),
                interval_start_frame=interval_start_frame,
            )
            if batch is not None:
                candidates, batch_complete = self._source_batch_commit_decision(
                    batch
                )
                report["source_action_batches"].append(
                    dict(batch["diagnostic"])
                )
                if candidates:
                    for batch_index, candidate in enumerate(candidates):
                        event = self._emit_source_batch_action(
                            model=model,
                            candidate=candidate,
                            row=row,
                            row_time=row_time,
                            row_stack_evidence=row_stack_evidence,
                            batch_id=str(batch["diagnostic"]["batch_id"]),
                            batch_index=batch_index,
                            batch_size=len(candidates),
                            predicted_final_top=_safe_int(
                                batch["diagnostic"].get("predicted_final_top")
                            ),
                            observed_final_top=_safe_int(
                                batch["diagnostic"].get("observed_final_top")
                            ),
                        )
                        if not batch_complete:
                            event["binding_reason"] = (
                                "ordered_source_batch_legal_prefix"
                            )
                        report["events"].append(event)
                        consumed_source_candidates.add(candidate.candidate_id)
                        report["primary_actions_emitted"] += 1
                        report["source_actions_accepted_from_batches"] += 1
                    if batch_complete:
                        report["source_action_batches_validated"] += 1
                    else:
                        report[
                            "source_action_legal_prefix_batches_committed"
                        ] += 1
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    # The synchronized visual row is the checkpoint for the
                    # whole ordered source sequence.  Do not reinterpret the
                    # same sizing/stack pixels as an additional action.
                    continue
                if batch["diagnostic"]["batch_status"] == "CONTRADICTED":
                    report["contradicted_actions"] += 1

            source_candidate: PendingActionCandidate | None = None
            legal_source_candidates = [
                candidate
                for action in row_source_actions
                if (
                    candidate := self._reachable_source_candidate(
                        action,
                        model=model,
                        player_to_seat=player_to_seat,
                        current_street=current_street,
                        row=row,
                        row_time=row_time,
                        unattributed_ante=unattributed_ante,
                    )
                )
                is not None
                and candidate.candidate_id not in consumed_source_candidates
            ]
            if len(legal_source_candidates) == 1:
                source_candidate = legal_source_candidates[0]

            strong_seats: set[int] = set()
            unresolved_occlusion_seats: set[int] = set()
            for seat in monitored:
                player_name = seats.get(seat)
                player = model.players.get(player_name) if player_name else None
                candidate = usable_sizing_candidates.get(seat)
                sizing_is_structurally_plausible = False
                if (
                    player is not None
                    and candidate is not None
                ):
                    contribution = int(player.street_contribution)
                    target = int(model.current_target)
                    candidate_total = int(candidate)
                    sizing_is_structurally_plausible = bool(
                        candidate_total > contribution
                        and (target <= contribution or candidate_total >= target)
                    )
                    if sizing_is_structurally_plausible and candidate_total > target:
                        minimum_raise = int(
                            model.last_full_raise_size
                            or model.minimum_open_size
                            or target
                            or 1
                        )
                        if target == 0:
                            sizing_is_structurally_plausible = bool(
                                candidate_total - contribution >= model.minimum_open_size
                            )
                        else:
                            sizing_is_structurally_plausible = bool(
                                candidate_total - target >= minimum_raise
                            )
                stack_row = row_stack_evidence.get(seat) or {}
                matching_source = bool(
                    source_candidate is not None
                    and source_candidate.actor_seat == seat
                )
                if (
                    sizing_is_structurally_plausible
                    and str(stack_row.get("observation_state") or "").upper()
                    in {"STACK_OCCLUDED", "STACK_OVERLAY_CONTAMINATED"}
                    and not matching_source
                ):
                    # The same visual overlay can feed both the stack and sizing
                    # OCR paths.  When it physically hides the stack, a sizing
                    # number is not independently corroborated and must wait for
                    # a source candidate or later certified stack observation.
                    sizing_is_structurally_plausible = False
                    report["occluded_sizing_candidates_deferred"] += 1
                if (
                    baseline_supported
                    and sizing_is_structurally_plausible
                    and bool(stack_row.get("confirmed"))
                    and int(stack_row.get("delta") or 0) == 0
                    and (
                        source_candidate is None
                        or source_candidate.actor_seat != seat
                    )
                ):
                    # With a certified current-epoch baseline, an unchanged
                    # physical stack disproves a sizing-only monetary action.
                    # This prevents a stale action-chip overlay from reopening
                    # the new hand after the cross-hand payout boundary.
                    sizing_is_structurally_plausible = False
                delayed_stack_delta = bool(stack_row.get("delayed_after_occlusion"))
                negative_stack_delta = int(stack_row.get("delta") or 0) < 0
                if (
                    delayed_stack_delta
                    and negative_stack_delta
                    and not sizing_is_structurally_plausible
                    and not matching_source
                ):
                    # A gap caused by an unreadable/covered stack can bridge two
                    # certified values, but it cannot timestamp or identify an
                    # action by itself.  Keep the monetary observation waiting
                    # unless an independently sourced action/sizing candidate is
                    # present in the bounded reconstruction window.
                    unresolved_occlusion_seats.add(seat)
                elif sizing_is_structurally_plausible or negative_stack_delta:
                    strong_seats.add(seat)
            strong_seats.update(
                candidate.actor_seat for candidate in legal_source_candidates
            )
            strong_seats.difference_update(consumed_stack_seats)
            for seat in sorted(unresolved_occlusion_seats):
                if seat in consumed_stack_seats:
                    # This exact physical observation already confirmed the
                    # pending source candidate above; it cannot simultaneously
                    # be a new unresolved action.
                    continue
                stack_row = row_stack_evidence.get(seat) or {}
                stack_delta = _safe_int(stack_row.get("delta"))
                row_merge = _safe_int(row.get("merge_frame_pos"))
                matched_primary: dict[str, Any] | None = None
                if stack_delta is not None and stack_delta < 0:
                    for accepted in reversed(report["events"]):
                        accepted_merge = _safe_int(
                            accepted.get("merge_frame_pos")
                        )
                        merge_gap = (
                            int(row_merge - accepted_merge)
                            if row_merge is not None
                            and accepted_merge is not None
                            else None
                        )
                        if (
                            _safe_int(accepted.get("actor_seat")) == seat
                            and str(accepted.get("street") or "")
                            == current_street
                            and _safe_int(
                                accepted.get("incremental_amount")
                            )
                            == abs(int(stack_delta))
                            and not accepted.get(
                                "delayed_physical_confirmation_frame"
                            )
                            and merge_gap is not None
                            and 0
                            <= merge_gap
                            <= self.transition_confirmation_max_rows
                        ):
                            matched_primary = accepted
                            break
                if matched_primary is not None:
                    confirmation_frame = _safe_int(
                        row.get("source_frame_index")
                    )
                    matched_primary.update(
                        {
                            "delayed_physical_confirmation_frame": (
                                confirmation_frame
                            ),
                            "delayed_physical_confirmation_direction": (
                                "PRIMARY_BEFORE_STACK"
                            ),
                            "delayed_physical_confirmation_stack": dict(
                                stack_row
                            ),
                        }
                    )
                    report["late_physical_confirmations_of_primary"] += 1
                    report["waiting_states"].append(
                        {
                            "state": (
                                "STACK_DELTA_AFTER_OCCLUSION_RESOLVED"
                            ),
                            "primary_path_status": (
                                "RESOLVED_AS_DELAYED_CONFIRMATION_OF_"
                                "ACCEPTED_PRIMARY"
                            ),
                            "street": current_street,
                            "expected_actor": seats.get(seat),
                            "expected_actor_seat": seat,
                            "stack_before": stack_row.get("before"),
                            "stack_after": stack_row.get("after"),
                            "stack_delta": stack_delta,
                            "source_frame_index": confirmation_frame,
                            "merge_frame_pos": row_merge,
                            "resolved": True,
                            "resolution_primary_event_frame": (
                                matched_primary.get("event_source_frame")
                            ),
                            "drop_reason": None,
                        }
                    )
                    continue
                prior_unresolved_stack_by_seat[seat] = {
                    "actor": seats.get(seat),
                    "street": current_street,
                    "row": {
                        "source_frame_index": _safe_int(
                            row.get("source_frame_index")
                        ),
                        "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    },
                    "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    "timestamp_sec": row_time,
                    "stack": dict(stack_row),
                }
                report["unresolved_actions"] += 1
                report["unresolved_occlusion_deltas"] += 1
                report["waiting_states"].append(
                    {
                        "state": "STACK_DELTA_AFTER_OCCLUSION_UNRESOLVED",
                        "primary_path_status": "SOURCE_CANDIDATE_REQUIRED",
                        "street": current_street,
                        "expected_actor": seats.get(seat),
                        "expected_actor_seat": seat,
                        "stack_before": stack_row.get("before"),
                        "stack_after": stack_row.get("after"),
                        "stack_delta": stack_row.get("delta"),
                        "source_frame_index": _safe_int(
                            row.get("source_frame_index")
                        ),
                        "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                        "drop_reason": "source_action_required_after_stack_occlusion",
                    }
                )
            processed_this_row: set[int] = set()

            while model.next_actor() is not None:
                expected = model.next_actor()
                expected_seat = player_to_seat.get(str(expected)) if expected else None
                if expected is None or expected_seat is None:
                    break
                if expected in sitout_names:
                    player = model.players[expected]
                    owed = max(0, int(model.current_target - player.street_contribution))
                    status_evidence = seat_status_evidence.get(
                        int(expected_seat), {}
                    )
                    auto_reason = (
                        ActionResolutionReason.
                        DERIVED_AUTO_FOLD_SITOUT_FACING_BET.value
                        if owed > 0
                        else ActionResolutionReason.
                        DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED.value
                    )
                    auto_evidence = ActionEvidence(
                        actor=expected,
                        seat=int(expected_seat),
                        stack_before=player.stack_remaining,
                        stack_after=player.stack_remaining,
                        stack_delta=None,
                        stack_confirmed=False,
                        source_frame_index=_safe_int(
                            row.get("source_frame_index")
                        ),
                        merge_frame_pos=_safe_int(row.get("merge_frame_pos")),
                        evidence=(
                            "expected_actor",
                            "sitout_visual_confirmed",
                            "automatic_pokerdom_action",
                        ),
                        seat_state="SITOUT",
                        seat_status_confirmed=True,
                        seat_status_confidence=float(
                            _safe_float(status_evidence.get("confidence")) or 1.0
                        ),
                        seat_status_source_frames=tuple(
                            int(frame)
                            for frame in status_evidence.get("source_frames", [])
                            if _safe_int(frame) is not None
                        ),
                    )
                    slot = completion_engine.materialize_slot(
                        model,
                        hand_id=str(
                            hand.get("hand_id")
                            or hand.get("authoritative_epoch_id")
                            or "unknown"
                        ),
                        seat_by_actor=player_to_seat,
                        action_order_index=len(report["events"]),
                        source_gap_boundaries={
                            "before_source_frame_index": _safe_int(
                                row.get("source_frame_index")
                            )
                        },
                        previous_canonical_action=previous_canonical_action(),
                        next_observed_event={
                            "type": "SITOUT_AUTOMATIC_ACTION",
                            "amount_to_call": owed,
                        },
                        evidence=auto_evidence,
                    )
                    inferred = self._emit_zero_contribution(
                        model=model,
                        actor=expected,
                        seat=expected_seat,
                        street=current_street,
                        row=row,
                        row_time=row_time,
                        evidence_source="sitout_visual_consensus+poker_math",
                    )
                    inferred.update(
                        {
                            "automatic": True,
                            "seat_state": "SITOUT",
                            "operational_action": (
                                "SITOUT_AUTO_FOLD"
                                if owed > 0
                                else "SITOUT_AUTO_CHECK"
                            ),
                            "reason_codes": [auto_reason],
                            "seat_status_evidence": dict(status_evidence),
                        }
                    )
                    if slot is not None:
                        slot.final_resolution = {
                            "semantic_action": inferred["semantic_action"],
                            "actor": expected,
                            "automatic": True,
                            "seat_state": "SITOUT",
                            "reason": auto_reason,
                        }
                        slot.provenance = "DERIVED_MISSING_SLOT"
                        slot.confidence = min(
                            0.99,
                            max(
                                0.82,
                                float(
                                    _safe_float(
                                        status_evidence.get("confidence")
                                    )
                                    or 0.99
                                ),
                            ),
                        )
                        slot.blocker = False
                        slot.automatic = True
                        slot.seat_status = "SITOUT"
                        append_mandatory_slots([slot])
                    report["events"].append(inferred)
                    report["primary_actions_emitted"] += 1
                    if owed > 0:
                        report["inferred_folds"] += 1
                        report["sitout_auto_folds"] += 1
                    else:
                        report["inferred_checks"] += 1
                        report["sitout_auto_checks"] += 1
                    continue
                if not (strong_seats - processed_this_row):
                    break
                # A contradictory monetary observation does not advance the
                # betting model.  Never replay that already-closed observation
                # while other seats also changed in the same sampled frame.
                if expected_seat in processed_this_row:
                    break
                if expected_seat not in strong_seats:
                    path = self._pending_seat_path(model, player_to_seat)
                    later = next(
                        (
                            seat
                            for seat in path[1:]
                            if seat in strong_seats and seat not in processed_this_row
                        ),
                        None,
                    )
                    if later is None:
                        break
                    later_name = seats.get(later)
                    if later_name is None or not self._can_reach_later_actor(
                        model, later_name
                    ):
                        # A sizing/stack blip on the sole would-be survivor is
                        # not proof that every preceding player folded.  The
                        # target must remain a legal next actor after all skips.
                        break
                    skipped_stack = row_stack_evidence.get(expected_seat) or {}
                    if not bool(skipped_stack.get("confirmed")) or int(
                        skipped_stack.get("delta") or 0
                    ) != 0:
                        # Absence of OCR is not proof of an unchanged stack.
                        # Skipped-seat fold/check inference requires an actual
                        # stable observation or explicit zero delta.
                        break
                    skipped_player = model.players[expected]
                    skipped_owed = max(
                        0,
                        int(
                            model.current_target
                            - skipped_player.street_contribution
                        ),
                    )
                    if skipped_owed == 0:
                        # With no chips owed, unchanged stack plus a later actor
                        # is compatible with both CHECK and a legal FOLD.  Do
                        # not preserve the old implicit CHECK guess; a later
                        # street/continued participation may resolve it.
                        downstream_survival = (
                            downstream_showdown_participants()
                            | downstream_frame_action_participants(
                                after_frame=_safe_int(
                                    row.get("source_frame_index")
                                )
                            )
                        )
                        if expected in downstream_survival:
                            slot = completion_engine.materialize_slot(
                                model,
                                hand_id=str(
                                    hand.get("hand_id")
                                    or hand.get("authoritative_epoch_id")
                                    or "unknown"
                                ),
                                seat_by_actor=player_to_seat,
                                action_order_index=len(report["events"]),
                                source_gap_boundaries={
                                    "before_source_frame_index": _safe_int(
                                        row.get("source_frame_index")
                                    )
                                },
                                previous_canonical_action=(
                                    previous_canonical_action()
                                ),
                                next_observed_event={
                                    "type": "DOWNSTREAM_ACTOR_SURVIVAL",
                                    "actor": expected,
                                    "source_frame_index": _safe_int(
                                        row.get("source_frame_index")
                                    ),
                                },
                                evidence={
                                    "stack_before": skipped_stack.get("before"),
                                    "stack_after": skipped_stack.get("after"),
                                    "stack_delta": skipped_stack.get("delta"),
                                    "stack_confirmed": skipped_stack.get("confirmed"),
                                },
                            )
                            inferred = self._emit_zero_contribution(
                                model=model,
                                actor=expected,
                                seat=expected_seat,
                                street=current_street,
                                row=row,
                                row_time=row_time,
                                evidence_source=(
                                    "stable_stack+later_actor_survival+poker_math"
                                ),
                            )
                            if inferred["semantic_action"] != "CHECK":
                                raise AssertionError(
                                    "downstream survival must resolve a zero-cost slot as CHECK"
                                )
                            inferred.update(
                                {
                                    "binding_reason": (
                                        "downstream_actor_survival_rejects_fold"
                                    ),
                                    "reason_codes": [
                                        "REJECTED_FOLD_CONTRADICTS_LATER_ACTION"
                                    ],
                                }
                            )
                            if slot is not None:
                                slot.final_resolution = {
                                    "semantic_action": "CHECK",
                                    "actor": expected,
                                }
                                slot.provenance = "DERIVED_MISSING_SLOT"
                                slot.confidence = 0.99
                                slot.blocker = False
                                slot.rejection_reasons.append(
                                    {
                                        "actor": expected,
                                        "candidate": "FOLD",
                                        "reason_code": (
                                            "REJECTED_FOLD_CONTRADICTS_LATER_ACTION"
                                        ),
                                    }
                                )
                                append_mandatory_slots([slot])
                            report["events"].append(inferred)
                            report["inferred_checks"] += 1
                            report["primary_actions_emitted"] += 1
                            window_actor = None
                            window_started = None
                            timeout_recorded_for = None
                            continue
                        ambiguity_key = (current_street, str(expected))
                        already_reported = any(
                            row.get("ambiguity_key") == list(ambiguity_key)
                            and not row.get("resolved")
                            for row in report["waiting_states"]
                        )
                        if not already_reported:
                            report["unresolved_actions"] += 1
                            report["waiting_states"].append(
                                {
                                    "state": "MISSING_ACTION_HYPOTHESES_UNRESOLVED",
                                    "primary_path_status": "UNRESOLVED",
                                    "provenance_status": ActionResolutionStatus.UNRESOLVED.value,
                                    "street": current_street,
                                    "expected_actor": expected,
                                    "expected_actor_seat": expected_seat,
                                    "ambiguity_key": list(ambiguity_key),
                                    "candidate_actions_before": [
                                        "FOLD",
                                        "CHECK",
                                    ],
                                    "rejected_candidates": [],
                                    "surviving_candidates": [
                                        "FOLD",
                                        "CHECK",
                                    ],
                                    "reason_codes": [
                                        "UNRESOLVED_MULTIPLE_LEGAL_HYPOTHESES"
                                    ],
                                    "stack_before": skipped_stack.get("before"),
                                    "stack_after": skipped_stack.get("after"),
                                    "stack_delta": skipped_stack.get("delta"),
                                    "subsequent_event": {
                                        "type": "LATER_ACTOR_EVIDENCE",
                                        "actor": later_name,
                                        "seat": later,
                                    },
                                }
                            )
                        break
                    if expected in downstream_showdown_participants():
                        slot = completion_engine.materialize_slot(
                            model,
                            hand_id=str(
                                hand.get("hand_id")
                                or hand.get("authoritative_epoch_id")
                                or "unknown"
                            ),
                            seat_by_actor=player_to_seat,
                            action_order_index=len(report["events"]),
                            source_gap_boundaries={
                                "before_source_frame_index": _safe_int(
                                    row.get("source_frame_index")
                                )
                            },
                            previous_canonical_action=previous_canonical_action(),
                            next_observed_event={
                                "type": "SHOWDOWN_PARTICIPATION",
                                "actor": expected,
                                "source_frame_index": _safe_int(
                                    row.get("source_frame_index")
                                ),
                            },
                            evidence={
                                "stack_before": skipped_stack.get("before"),
                                "stack_after": skipped_stack.get("after"),
                                "stack_delta": skipped_stack.get("delta"),
                                "stack_confirmed": skipped_stack.get("confirmed"),
                            },
                        )
                        if slot is not None:
                            slot.rejection_reasons.append(
                                {
                                    "actor": expected,
                                    "candidate": "FOLD",
                                    "reason_code": (
                                        ActionResolutionReason.
                                        REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
                                    ),
                                }
                            )
                            append_mandatory_slots([slot])
                        break
                    slot = completion_engine.materialize_slot(
                        model,
                        hand_id=str(
                            hand.get("hand_id")
                            or hand.get("authoritative_epoch_id")
                            or "unknown"
                        ),
                        seat_by_actor=player_to_seat,
                        action_order_index=len(report["events"]),
                        source_gap_boundaries={
                            "before_source_frame_index": _safe_int(
                                row.get("source_frame_index")
                            )
                        },
                        previous_canonical_action=previous_canonical_action(),
                        next_observed_event={
                            "type": "LATER_ACTOR_EVIDENCE",
                            "actor": later_name,
                            "seat": later,
                        },
                        evidence={
                            "stack_before": skipped_stack.get("before"),
                            "stack_after": skipped_stack.get("after"),
                            "stack_delta": skipped_stack.get("delta"),
                            "stack_confirmed": skipped_stack.get("confirmed"),
                        },
                    )
                    inferred = self._emit_zero_contribution(
                        model=model,
                        actor=expected,
                        seat=expected_seat,
                        street=current_street,
                        row=row,
                        row_time=row_time,
                    )
                    if slot is not None:
                        slot.final_resolution = {
                            "semantic_action": inferred["semantic_action"],
                            "actor": expected,
                        }
                        slot.provenance = "DERIVED_MISSING_SLOT"
                        slot.confidence = 0.95
                        slot.blocker = False
                        append_mandatory_slots([slot])
                    report["events"].append(inferred)
                    if inferred["semantic_action"] == "FOLD":
                        report["inferred_folds"] += 1
                    else:
                        report["inferred_checks"] += 1
                    report["primary_actions_emitted"] += 1
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    continue

                player = model.players[expected]
                stack_ev = row_stack_evidence.get(expected_seat) or {}
                actor_bound_source_candidates = [
                    candidate
                    for candidate in legal_source_candidates
                    if candidate.actor_seat == expected_seat
                ]
                admission_source_candidate = (
                    source_candidate
                    if source_candidate is not None
                    and source_candidate.actor_seat == expected_seat
                    else actor_bound_source_candidates[0]
                    if len(actor_bound_source_candidates) == 1
                    else None
                )
                if (
                    admission_source_candidate is not None
                    and admission_source_candidate.semantic_type
                    in {SemanticType.FOLD, SemanticType.CHECK}
                ):
                    # A passive room-log action has no sizing delta.  Admit it
                    # only after _legal_source_candidate has independently
                    # verified actor order, NLHE legality and an exact unchanged
                    # TOP checkpoint.  Keeping passive evidence in the ordinary
                    # actor loop prevents a later missing/noisy observation from
                    # transactionally discarding an already proven prefix.
                    passive = self._emit_source_batch_action(
                        model=model,
                        candidate=admission_source_candidate,
                        row=row,
                        row_time=row_time,
                        row_stack_evidence=row_stack_evidence,
                        batch_id="passive-source+exact-top",
                        batch_index=0,
                        batch_size=1,
                        predicted_final_top=(
                            admission_source_candidate.expected_total_pot
                        ),
                        observed_final_top=(
                            admission_source_candidate.top_live_pot_chips
                        ),
                    )
                    passive.update(
                        {
                            "binding_reason": (
                                "actor_ordered_passive_source_exact_top"
                            ),
                            "reason_codes": [
                                "PASSIVE_SOURCE_CONFIRMED_BY_RULES_AND_EXACT_TOP"
                            ],
                            "evidence_source": (
                                "actor_bound_source+rules+unchanged_top"
                            ),
                        }
                    )
                    report["events"].append(passive)
                    report["primary_actions_emitted"] += 1
                    report["passive_source_actions_accepted"] += 1
                    consumed_source_candidates.add(
                        admission_source_candidate.candidate_id
                    )
                    processed_this_row.add(expected_seat)
                    legal_source_candidates = [
                        candidate
                        for candidate in legal_source_candidates
                        if candidate.candidate_id
                        != admission_source_candidate.candidate_id
                    ]
                    if (
                        source_candidate is not None
                        and source_candidate.candidate_id
                        == admission_source_candidate.candidate_id
                    ):
                        source_candidate = None
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    continue
                # The table overlay and room log are sampled independently.
                # Reconcile the bounded stack-then-source direction only after
                # any independently proven zero-contribution actors preceding
                # this source actor have advanced the betting model.  The
                # candidate already passed order reachability, street, amount,
                # poker legality and exact TOP contribution checks.
                if admission_source_candidate is not None:
                    prior = prior_unresolved_stack_by_seat.get(expected_seat)
                    if prior is not None:
                        prior_merge = _safe_int(prior.get("merge_frame_pos"))
                        prior_time = _safe_float(prior.get("timestamp_sec"))
                        current_merge = _safe_int(row.get("merge_frame_pos"))
                        merge_gap = (
                            int(current_merge - prior_merge)
                            if current_merge is not None
                            and prior_merge is not None
                            else None
                        )
                        time_gap = (
                            float(row_time - prior_time)
                            if row_time is not None and prior_time is not None
                            else None
                        )
                        within_window = bool(
                            (merge_gap is not None or time_gap is not None)
                            and
                            (
                                merge_gap is None
                                or 0
                                <= merge_gap
                                <= self.transition_confirmation_max_rows
                            )
                            and (
                                time_gap is None
                                or 0.0
                                <= time_gap
                                <= self.transition_confirmation_max_sec
                            )
                        )
                        prior_stack = dict(prior.get("stack") or {})
                        prior_delta = _safe_int(prior_stack.get("delta"))
                        exact_prior_confirmation = bool(
                            str(prior.get("street") or "")
                            == admission_source_candidate.source_street
                            and str(prior.get("actor") or "")
                            == admission_source_candidate.actor
                            and prior_delta
                            == -int(
                                admission_source_candidate.incremental_amount
                            )
                            and model.next_actor()
                            == admission_source_candidate.actor
                            and within_window
                        )
                        report["prior_stack_confirmation_attempts"].append(
                            {
                                "source_candidate_id": (
                                    admission_source_candidate.candidate_id
                                ),
                                "actor": admission_source_candidate.actor,
                                "actor_seat": (
                                    admission_source_candidate.actor_seat
                                ),
                                "street": (
                                    admission_source_candidate.source_street
                                ),
                                "source_frame": (
                                    admission_source_candidate.event_source_frame
                                ),
                                "prior_frame": _safe_int(
                                    (prior.get("row") or {}).get(
                                        "source_frame_index"
                                    )
                                ),
                                "prior_actor": prior.get("actor"),
                                "prior_street": prior.get("street"),
                                "prior_delta": prior_delta,
                                "expected_increment": (
                                    admission_source_candidate.incremental_amount
                                ),
                                "model_next_actor": model.next_actor(),
                                "merge_gap": merge_gap,
                                "time_gap_sec": time_gap,
                                "within_window": within_window,
                                "status": (
                                    "CONFIRMED"
                                    if exact_prior_confirmation
                                    else "REJECTED"
                                ),
                            }
                        )
                        if exact_prior_confirmation:
                            event = self._emit_pending_confirmation(
                                model=model,
                                candidate=admission_source_candidate,
                                confirmation_row=dict(prior.get("row") or {}),
                                confirmation_time=prior_time,
                                confirmation_stack=prior_stack,
                                confirmation_street=(
                                    admission_source_candidate.source_street
                                ),
                            )
                            event.update(
                                {
                                    "binding_reason": (
                                        "bounded_prior_stack_confirmation_of_"
                                        "source_candidate"
                                    ),
                                    "confirmation_direction": (
                                        "STACK_BEFORE_SOURCE"
                                    ),
                                    "evidence_source": (
                                        "source_action+prior_stack_delta+"
                                        "top_live_pot"
                                    ),
                                }
                            )
                            report["events"].append(event)
                            report["primary_actions_emitted"] += 1
                            report["prior_stack_confirmations"] += 1
                            for diagnostic in reversed(
                                report["waiting_states"]
                            ):
                                if (
                                    diagnostic.get("state")
                                    == "STACK_DELTA_AFTER_OCCLUSION_UNRESOLVED"
                                    and _safe_int(
                                        diagnostic.get("expected_actor_seat")
                                    )
                                    == expected_seat
                                    and _safe_int(
                                        diagnostic.get("source_frame_index")
                                    )
                                    == _safe_int(
                                        (prior.get("row") or {}).get(
                                            "source_frame_index"
                                        )
                                    )
                                ):
                                    diagnostic.update(
                                        {
                                            "state": (
                                                "STACK_DELTA_AFTER_OCCLUSION_"
                                                "RESOLVED"
                                            ),
                                            "primary_path_status": (
                                                "RESOLVED_BY_BOUNDED_LATER_"
                                                "SOURCE"
                                            ),
                                            "resolved": True,
                                            "resolution_source_candidate_id": (
                                                admission_source_candidate.candidate_id
                                            ),
                                            "resolution_source_frame": (
                                                admission_source_candidate.event_source_frame
                                            ),
                                            "drop_reason": None,
                                        }
                                    )
                                    report["unresolved_actions"] = max(
                                        0,
                                        int(report["unresolved_actions"]) - 1,
                                    )
                                    report["unresolved_occlusion_deltas"] = max(
                                        0,
                                        int(
                                            report[
                                                "unresolved_occlusion_deltas"
                                            ]
                                        )
                                        - 1,
                                    )
                                    break
                            consumed_source_candidates.add(
                                admission_source_candidate.candidate_id
                            )
                            prior_unresolved_stack_by_seat.pop(
                                expected_seat, None
                            )
                            processed_this_row.add(expected_seat)
                            legal_source_candidates = [
                                candidate
                                for candidate in legal_source_candidates
                                if candidate.candidate_id
                                != admission_source_candidate.candidate_id
                            ]
                            if (
                                source_candidate is not None
                                and source_candidate.candidate_id
                                == admission_source_candidate.candidate_id
                            ):
                                source_candidate = None
                            window_actor = None
                            window_started = None
                            timeout_recorded_for = None
                            continue
                actor_bound_raw_sources = [
                    action
                    for action in row_source_actions
                    if _safe_int(action.get("actor_seat")) == expected_seat
                    and str(action.get("actor") or "") == str(expected)
                    and str(action.get("source_street") or "") == current_street
                ]
                raw_source_total: int | None = None
                raw_source_action_type: str | None = None
                if len(row_source_actions) > 1 and len(actor_bound_raw_sources) == 1:
                    raw_source = actor_bound_raw_sources[0]
                    raw_amount = _safe_int(raw_source.get("amount"))
                    raw_event_type = str(raw_source.get("event_type") or "").lower()
                    if raw_amount is not None and raw_amount > 0:
                        if raw_event_type in {"calls", "calls_all_in"}:
                            raw_source_total = int(
                                player.street_contribution + raw_amount
                            )
                            raw_source_action_type = "CALL"
                        elif raw_event_type == "bets":
                            raw_source_total = int(raw_amount)
                            raw_source_action_type = "BET"
                        elif raw_event_type in {
                            "raises",
                            "raises_to",
                            "raises_to_all_in",
                        }:
                            raw_source_total = int(raw_amount)
                            raw_source_action_type = "RAISE_TO"
                other_outstanding = sum(
                    int(other.street_contribution)
                    for actor, other in model.players.items()
                    if actor != expected and int(other.street_contribution) > 0
                )
                decision = derive_action_from_amounts(
                    previous_street_contribution=int(player.street_contribution),
                    current_bet=int(model.current_target),
                    sizing_candidate=usable_sizing_candidates.get(expected_seat),
                    sizing_confidence=float(sizing_confidence.get(expected_seat, 0.0)),
                    stack_delta=(
                        _safe_int(stack_ev.get("certified_delta"))
                        if bool(stack_ev.get("certified"))
                        else _safe_int(stack_ev.get("delta"))
                    ),
                    stack_before=(
                        _safe_int(stack_ev.get("certified_before"))
                        if bool(stack_ev.get("certified"))
                        else _safe_int(stack_ev.get("before"))
                    ),
                    stack_after=(
                        _safe_int(stack_ev.get("certified_after"))
                        if bool(stack_ev.get("certified"))
                        else _safe_int(stack_ev.get("after"))
                    ),
                    available_stack=player.stack_remaining,
                    center_collected_pot_chips=center_collected_pot,
                    top_live_pot_chips=top_live_pot,
                    other_outstanding_bets_chips=other_outstanding,
                    pot_evidence_confident=pot_evidence_confident,
                    exact_visible_pot_checkpoint=(
                        top_visible_numeric and center_visible_numeric
                    ),
                    chat_numeric_hint=(
                        admission_source_candidate.total_street_contribution
                        if admission_source_candidate is not None
                        else raw_source_total
                        if raw_source_total is not None
                        else self._synchronized_chat_numeric_hint(
                            hand,
                            street=current_street,
                            actor=str(expected),
                            row=row,
                        )
                    ),
                    stack_evidence_certified=bool(stack_ev.get("certified")),
                    stack_scope=str(stack_ev.get("scope") or "NO_STACK_EVIDENCE"),
                    stack_provenance=str(stack_ev.get("provenance") or "") or None,
                    stack_confirmation_frame=_safe_int(
                        stack_ev.get("confirmation_frame")
                    ),
                    source_numeric_candidate=(
                        admission_source_candidate.total_street_contribution
                        if admission_source_candidate is not None
                        else raw_source_total
                    ),
                    source_numeric_action_type=(
                        admission_source_candidate.semantic_type.value
                        if admission_source_candidate is not None
                        else raw_source_action_type
                    ),
                    source_numeric_exact_pot_validated=(
                        admission_source_candidate is not None
                    ),
                )
                processed_this_row.add(expected_seat)
                semantic = decision.get("semantic_type")
                if not isinstance(semantic, SemanticType):
                    if (
                        source_candidate is not None
                        and source_candidate.actor_seat == expected_seat
                    ):
                        pending_candidate = source_candidate
                        report["pending_source_candidates"] += 1
                    report["unresolved_actions"] += 1
                    report["waiting_states"].append(
                        {
                            "state": "UNRESOLVED_ACTION_EVIDENCE",
                            "primary_path_status": (
                                "SIZING_UNRESOLVED"
                                if str(sizing_raw.get(expected_seat) or "").strip()
                                or sizing_candidates.get(expected_seat) is not None
                                else "OBSERVED_NO_CANDIDATE"
                            ),
                            "street": current_street,
                            "expected_actor": expected,
                            "expected_actor_seat": expected_seat,
                            "sizing_raw_text": sizing_raw.get(expected_seat),
                            "sizing_candidate": sizing_candidates.get(expected_seat),
                            "sizing_used_candidate": usable_sizing_candidates.get(expected_seat),
                            "sizing_confidence": float(
                                sizing_confidence.get(expected_seat, 0.0)
                            ),
                            "stack_delta": stack_ev.get("delta"),
                            "source_amount": decision.get("source_amount"),
                            "action_type": decision.get("action_type"),
                            "actor_contribution_before": decision.get(
                                "actor_contribution_before"
                            ),
                            "expected_increment": decision.get("expected_increment"),
                            "certified_stack_before": decision.get(
                                "certified_stack_before"
                            ),
                            "certified_stack_after": decision.get(
                                "certified_stack_after"
                            ),
                            "certified_stack_delta": decision.get(
                                "certified_stack_delta"
                            ),
                            "stack_provenance": decision.get("stack_provenance"),
                            "stack_confirmation_frame": decision.get(
                                "stack_confirmation_frame"
                            ),
                            "stack_scope": decision.get("stack_scope"),
                            "compatibility_status": decision.get(
                                "compatibility_status"
                            ),
                            "pot_scope_status": decision.get("pot_scope_status"),
                            "rejection_reason": decision.get("rejection_reason"),
                            "contradictions": list(decision.get("contradictions") or []),
                            "drop_reason": "numeric_or_physical_evidence_unresolved",
                            "source_frame_index": _safe_int(row.get("source_frame_index")),
                            "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                            "event_source_frame": (
                                source_candidate.event_source_frame
                                if source_candidate is not None
                                else _safe_int(row.get("source_frame_index"))
                            ),
                            "source_street": current_street,
                            "binding_reason": (
                                "awaiting_delayed_stack_confirmation"
                                if pending_candidate is not None
                                else None
                            ),
                        }
                    )
                    continue

                amount_for_model = (
                    decision.get("raise_to")
                    if semantic in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
                    else decision.get("incremental_amount")
                )
                candidate_model = deepcopy(model)
                candidate_applied = candidate_model.apply(
                    semantic, expected, _safe_int(amount_for_model)
                )
                if candidate_applied.status is not ValidationStatus.SUPPORTED:
                    contradicted = (
                        candidate_applied.status is ValidationStatus.CONTRADICTED
                    )
                    if contradicted:
                        report["illegal_transitions"] += 1
                        report["rejected_illegal_actions"] += 1
                    report["unresolved_actions"] += 1
                    report["waiting_states"].append(
                        {
                            "state": (
                                "UNRESOLVED_ILLEGAL_AMOUNT_EVIDENCE"
                                if contradicted
                                else "UNRESOLVED_RULES_APPLICATION_STATE_UNCHANGED"
                            ),
                            "primary_path_status": candidate_applied.status.value,
                            "provenance_status": (
                                ActionResolutionStatus.REJECTED_ILLEGAL.value
                                if contradicted
                                else ActionResolutionStatus.UNRESOLVED.value
                            ),
                            "street": current_street,
                            "expected_actor": expected,
                            "expected_actor_seat": expected_seat,
                            "sizing_candidate": sizing_candidates.get(expected_seat),
                            "stack_delta": stack_ev.get("delta"),
                            "contradictions": list(candidate_applied.contradictions),
                            "unresolved": list(candidate_applied.unresolved),
                            "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                        }
                    )
                    # Unsupported evidence is diagnostic only.  It must not
                    # mutate contributions/order or fabricate an action.
                    break

                applied = candidate_applied
                model.__dict__.clear()
                model.__dict__.update(candidate_model.__dict__)
                status = str(decision.get("status") or "UNRESOLVED")

                event = {
                    "primary": True,
                    "primary_path_status": "PRIMARY_ACCEPTED",
                    "street": current_street,
                    "event_type": _event_type(semantic),
                    "semantic_action": semantic.value,
                    "actor": expected,
                    "actor_seat": expected_seat,
                    "expected_actor": expected,
                    "expected_actor_seat": expected_seat,
                    "timestamp_sec": row_time,
                    "source_frame_index": _safe_int(row.get("source_frame_index")),
                    "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    "event_source_frame": (
                        admission_source_candidate.event_source_frame
                        if admission_source_candidate is not None
                        else _safe_int(row.get("source_frame_index"))
                    ),
                    "confirmation_frame": _safe_int(row.get("source_frame_index")),
                    "source_street": current_street,
                    "confirmation_street": observed_street,
                    "bound_street": current_street,
                    "cross_transition_confirmation": False,
                    "binding_reason": (
                        "authoritative_current_round_source_rebind"
                        if admission_source_candidate is not None
                        and admission_source_candidate.source.get(
                            "logical_street_rebound_from"
                        )
                        else "same_row_primary_evidence"
                    ),
                    "observed_source_street": (
                        admission_source_candidate.source.get(
                            "observed_source_street"
                        )
                        if admission_source_candidate is not None
                        else None
                    ),
                    "source_action_evidence": (
                        dict(admission_source_candidate.source)
                        if admission_source_candidate is not None
                        else None
                    ),
                    "sizing_raw_text": sizing_raw.get(expected_seat),
                    "sizing_candidate": sizing_candidates.get(expected_seat),
                    "raw_sizing_ocr": decision.get("raw_sizing_ocr"),
                    "sizing_used_candidate": usable_sizing_candidates.get(expected_seat),
                    "sizing_confidence": float(sizing_confidence.get(expected_seat, 0.0)),
                    "sizing_status": decision.get("sizing_status"),
                    "chat_numeric_hint": decision.get("chat_numeric_hint"),
                    "chat_numeric_status": decision.get("chat_numeric_status"),
                    "stack_before": stack_ev.get("before"),
                    "stack_after": stack_ev.get("after"),
                    "stack_delta": stack_ev.get("delta"),
                    "stack_confidence": stack_ev.get("confidence"),
                    "source_amount": decision.get("source_amount"),
                    "action_type": decision.get("action_type"),
                    "actor_contribution_before": decision.get(
                        "actor_contribution_before"
                    ),
                    "expected_increment": decision.get("expected_increment"),
                    "certified_stack_before": decision.get(
                        "certified_stack_before"
                    ),
                    "certified_stack_after": decision.get("certified_stack_after"),
                    "certified_stack_delta": decision.get("certified_stack_delta"),
                    "stack_provenance": decision.get("stack_provenance"),
                    "stack_confirmation_frame": decision.get(
                        "stack_confirmation_frame"
                    ),
                    "stack_scope": decision.get("stack_scope"),
                    "compatibility_status": decision.get("compatibility_status"),
                    "pot_scope_status": decision.get("pot_scope_status"),
                    "rejection_reason": decision.get("rejection_reason"),
                    "center_collected_pot_chips": decision.get("center_collected_pot_chips"),
                    "top_live_pot_chips": decision.get("top_live_pot_chips"),
                    "other_outstanding_bets_chips": decision.get("other_outstanding_bets_chips"),
                    "pot_derived_outstanding": decision.get("pot_derived_outstanding"),
                    "previous_street_contribution": decision.get("previous_street_contribution"),
                    "current_bet_before": decision.get("current_bet_before"),
                    "incremental_amount": decision.get("incremental_amount"),
                    "total_street_contribution": decision.get("total_street_contribution"),
                    "raise_to": decision.get("raise_to"),
                    "all_in": bool(decision.get("all_in")),
                    "status": status,
                    "provenance_status": (
                        ActionResolutionStatus.DIRECT_VISUAL.value
                        if decision.get("source") in {"sizing", "sizing+stack"}
                        else ActionResolutionStatus.DERIVED_MATH.value
                        if decision.get("source") == "stack_delta"
                        else ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value
                    ),
                    "reason_codes": [
                        "DIRECT_ACTION_BET_ROI"
                        if decision.get("source") in {"sizing", "sizing+stack"}
                        else "DERIVED_FROM_STACK_DELTA"
                        if decision.get("source") == "stack_delta"
                        else "RESOLVED_FROM_PRIMARY_EVIDENCE_FUSION"
                    ],
                    "evidence_source": decision.get("source"),
                    "contradictions": list(decision.get("contradictions") or [])
                    + list(applied.contradictions),
                    "poker_math": applied.to_dict(),
                }
                report["events"].append(event)
                if source_candidate is not None:
                    consumed_source_candidates.add(source_candidate.candidate_id)
                report["primary_actions_emitted"] += 1
                if (
                    decision.get("sizing_status") == "CONTRADICTED"
                    and decision.get("pot_derived_outstanding") is not None
                ):
                    report["sizing_candidates_corrected_by_live_pot"] += 1
                if decision.get("source") == "sizing+stack":
                    report["actions_supported_by_sizing_and_stack"] += 1
                    report["actions_read_from_sizing"] += 1
                elif decision.get("source") == "sizing":
                    report["actions_read_from_sizing"] += 1
                elif decision.get("source") == "stack_delta":
                    report["actions_derived_from_stack_delta"] += 1
                elif str(decision.get("source") or "").startswith("live_pot"):
                    report["actions_derived_from_stack_delta"] += 0
                window_actor = None
                window_started = None
                timeout_recorded_for = None

            expected = model.next_actor()
            if expected != window_actor:
                window_actor = expected
                window_started = row_time
                timeout_recorded_for = None
            elif (
                expected is not None
                and row_time is not None
                and window_started is not None
                and row_time - window_started >= self.actor_timeout_sec
                and timeout_recorded_for != (current_street, expected)
            ):
                timeout_recorded_for = (current_street, expected)
                report["actor_timeouts"] += 1
                report["unresolved_actions"] += 1
                report["waiting_states"].append(
                    {
                        "state": "ACTOR_TIMEOUT_UNRESOLVED",
                        "street": current_street,
                        "expected_actor": expected,
                        "expected_actor_seat": player_to_seat.get(expected),
                        "waited_sec": float(row_time - window_started),
                        "forced_action": None,
                    }
                )

        for candidate in seat_timeline_candidates:
            if candidate.occurrence_id in processed_seat_timeline:
                continue
            processed_seat_timeline.add(candidate.occurrence_id)
            application = report["seat_timeline_application"]
            application["attempted"] += 1
            application["unresolved"] += 1
            application["rows"].append(
                {
                    "occurrence_id": candidate.occurrence_id,
                    "source": candidate.source,
                    "provenance_status": candidate.provenance_status,
                    "representative_frame": int(candidate.representative_frame),
                    "seat": int(candidate.seat),
                    "actor": candidate.player,
                    "action": candidate.action,
                    "bound_hand_epoch_id": candidate.hand_epoch_id,
                    "bound_street": candidate.street,
                    "status": ValidationStatus.UNRESOLVED.value,
                    "rejection_reasons": [
                        "NOT_REACHED_BY_PRODUCTION_FRAME_STREAM"
                    ],
                    "state_mutated": False,
                }
            )

        # Settlement is a downstream consequence just like a board street.
        # Reuse the production settlement boundary so stale prior-hand rows do
        # not suppress a valid current winner/return inference.
        settlement_hand = dict(hand)
        settlement_hand["primary_betting_events"] = list(report["events"])
        settlement_projection = project_primary_ledger_events(settlement_hand)
        settlement_rows = [
            dict(row)
            for row in settlement_projection.get("settlement_projection") or []
            if isinstance(row, Mapping)
            and str(row.get("temporal_binding") or "") == "CURRENT_EPOCH"
        ]
        payout_types = {
            "wins_main_pot",
            "collected_main_pot",
            "collected_main_pot_with_hand",
            "wins_side_pot",
            "collected_side_pot",
        }
        winner_rows = [
            row
            for row in settlement_rows
            if str(row.get("event_type") or "") in payout_types
            and str(row.get("settlement_status") or "")
            not in {
                "REJECTED_WRONG_HAND",
                "REJECTED_NO_SOURCE_EVIDENCE",
                "UNRESOLVED_ACTOR",
                "UNRESOLVED_NUMERIC",
            }
            and str(row.get("actor") or "").strip() in model.players
        ]
        winner_names = {
            str(event.get("actor") or "").strip() for event in winner_rows
        }
        unique_winner = next(iter(winner_names)) if len(winner_names) == 1 else None
        epoch_start_frame = _safe_int(
            hand.get("authoritative_epoch_start_frame")
        )
        epoch_end_frame = _safe_int(hand.get("authoritative_epoch_end_frame"))

        def hand_event_frame(event: Mapping[str, Any]) -> int | None:
            source = event.get("source")
            return _safe_int(event.get("source_frame_index")) or _safe_int(
                source.get("source_frame_index")
                if isinstance(source, Mapping)
                else None
            )

        def frame_in_epoch(frame: int | None) -> bool:
            return bool(
                frame is not None
                and (
                    epoch_start_frame is None
                    or frame >= int(epoch_start_frame)
                )
                and (
                    epoch_end_frame is None
                    or frame <= int(epoch_end_frame)
                )
            )

        # A hand boundary frame can still contain the final chat row of the
        # preceding hand.  Epoch membership alone is therefore not sufficient
        # for terminal evidence: require a payout/return to occur strictly
        # after the first canonical betting action reconstructed in this hand.
        # Later passive actions can be confirmed by a coarse sample after an
        # already-visible return, so the latest sampled action is not a safe
        # lower bound for terminal chat evidence.
        # This is deliberately actor/value agnostic and prevents a stale split
        # payout at the boundary from making the real current winner ambiguous.
        first_primary_action_frame = min(
            (
                frame
                for event in report["events"]
                if (
                    frame := _safe_int(event.get("source_frame_index"))
                )
                is not None
            ),
            default=epoch_start_frame,
        )

        def is_current_terminal_event(event: Mapping[str, Any]) -> bool:
            frame = hand_event_frame(event)
            return bool(
                frame_in_epoch(frame)
                and (
                    first_primary_action_frame is None
                    or (
                        frame is not None
                        and frame > int(first_primary_action_frame)
                    )
                )
            )

        def is_current_terminal_settlement_row(
            row: Mapping[str, Any],
        ) -> bool:
            frame = _safe_int(row.get("source_frame_index"))
            # A projection row with no source frame has already passed the
            # CURRENT_EPOCH ledger gate.  Framed rows must additionally clear
            # the post-action terminal boundary used for direct evidence.
            return bool(
                frame is None
                or (
                    frame_in_epoch(frame)
                    and (
                        first_primary_action_frame is None
                        or frame > int(first_primary_action_frame)
                    )
                )
            )

        direct_terminal_settlement_rows: list[dict[str, Any]] = []
        for event in hand.get("winner_events") or []:
            if not isinstance(event, Mapping):
                continue
            actor = str(event.get("actor") or "").strip()
            amount = _safe_int(event.get("amount"))
            if (
                actor not in model.players
                or amount is None
                or amount <= 0
                or not is_current_terminal_event(event)
            ):
                continue
            direct_terminal_settlement_rows.append(
                {
                    "event_type": str(
                        event.get("event_type") or "collected_main_pot"
                    ),
                    "actor": actor,
                    "resolved_amount": int(amount),
                    "source_frame_index": hand_event_frame(event),
                    "settlement_status": (
                        "DIRECT_CURRENT_EPOCH_SOURCE_EVIDENCE"
                    ),
                    "temporal_binding": "CURRENT_EPOCH",
                    "evidence_source": "direct_terminal_event_after_action",
                }
            )
        for event in hand.get("uncalled_bet_returned_events") or []:
            if not isinstance(event, Mapping):
                continue
            actor = str(event.get("actor") or "").strip()
            amount = _safe_int(event.get("amount"))
            if (
                actor not in model.players
                or amount is None
                or amount <= 0
                or not is_current_terminal_event(event)
            ):
                continue
            direct_terminal_settlement_rows.append(
                {
                    "event_type": "uncalled_bet_returned",
                    "actor": actor,
                    "resolved_amount": int(amount),
                    "source_frame_index": hand_event_frame(event),
                    # The source event carries an observed stack credit and is
                    # safe as a settlement bound even when the ledger rejected
                    # it only because the betting suffix is contradictory.
                    "settlement_status": "ALREADY_APPLIED",
                    "temporal_binding": "CURRENT_EPOCH",
                    "evidence_source": "direct_terminal_event_after_action",
                }
            )

        def append_unique_settlement_rows(
            target: list[dict[str, Any]],
            additions: Sequence[Mapping[str, Any]],
        ) -> None:
            positions = {
                (
                    str(row.get("event_type") or ""),
                    str(row.get("actor") or ""),
                    _safe_int(row.get("resolved_amount")),
                    _safe_int(row.get("source_frame_index")),
                ): index
                for index, row in enumerate(target)
            }
            for addition in additions:
                key = (
                    str(addition.get("event_type") or ""),
                    str(addition.get("actor") or ""),
                    _safe_int(addition.get("resolved_amount")),
                    _safe_int(addition.get("source_frame_index")),
                )
                existing_index = positions.get(key)
                if existing_index is not None:
                    existing_status = str(
                        target[existing_index].get("settlement_status") or ""
                    )
                    addition_status = str(
                        addition.get("settlement_status") or ""
                    )
                    if (
                        existing_status.startswith("REJECTED_")
                        or existing_status
                        in {"UNRESOLVED_ACTOR", "UNRESOLVED_NUMERIC"}
                    ) and not addition_status.startswith("REJECTED_"):
                        target[existing_index] = dict(addition)
                    continue
                target.append(dict(addition))
                positions[key] = len(target) - 1

        append_unique_settlement_rows(
            settlement_rows, direct_terminal_settlement_rows
        )
        settlement_rows = _latest_terminal_evidence_cluster(
            settlement_rows,
            source_fps=self.source_fps,
        )
        winner_rows = [
            row
            for row in settlement_rows
            if str(row.get("event_type") or "") in payout_types
            and str(row.get("settlement_status") or "")
            not in {
                "REJECTED_WRONG_HAND",
                "REJECTED_NO_SOURCE_EVIDENCE",
                "UNRESOLVED_ACTOR",
                "UNRESOLVED_NUMERIC",
            }
            and str(row.get("actor") or "").strip() in model.players
            and is_current_terminal_settlement_row(row)
        ]
        winner_names = {
            str(event.get("actor") or "").strip() for event in winner_rows
        }
        unique_winner = (
            next(iter(winner_names)) if len(winner_names) == 1 else None
        )

        if unique_winner is None:
            direct_winners = {
                str(event.get("actor") or "").strip()
                for event in hand.get("winner_events") or []
                if isinstance(event, Mapping)
                and str(event.get("actor") or "").strip() in model.players
                and _safe_int(event.get("amount")) is not None
                and is_current_terminal_event(event)
            }
            unique_winner = (
                next(iter(direct_winners))
                if len(direct_winners) == 1
                else None
            )
        return_rows = [
            row
            for row in settlement_rows
            if str(row.get("event_type") or "") == "uncalled_bet_returned"
            and str(row.get("actor") or "").strip() in model.players
            and _safe_int(row.get("resolved_amount")) is not None
            and not str(row.get("settlement_status") or "").startswith(
                ("REJECTED_WRONG_HAND", "REJECTED_NO_SOURCE_EVIDENCE")
            )
            and is_current_terminal_settlement_row(row)
        ]
        return_row = (
            next(
                (
                    row
                    for row in reversed(return_rows)
                    if str(row.get("actor") or "").strip() == unique_winner
                ),
                None,
            )
            if unique_winner is not None
            else return_rows[0]
            if len(return_rows) == 1
            else None
        )
        return_actor = (
            str(return_row.get("actor") or "").strip()
            if return_row is not None
            else None
        )
        return_amount = (
            _safe_int(return_row.get("resolved_amount"))
            if return_row is not None
            else None
        )
        return_source_frame = (
            _safe_int(return_row.get("source_frame_index"))
            if return_row is not None
            else None
        )
        if return_row is None:
            direct_returns = [
                event
                for event in hand.get("uncalled_bet_returned_events") or []
                if isinstance(event, Mapping)
                and str(event.get("actor") or "").strip() in model.players
                and _safe_int(event.get("amount")) is not None
                and is_current_terminal_event(event)
            ]
            if len(direct_returns) == 1:
                direct_return = direct_returns[0]
                return_actor = str(direct_return.get("actor") or "").strip()
                return_amount = _safe_int(direct_return.get("amount"))
                return_source_frame = hand_event_frame(direct_return)
        showdown_participants = downstream_showdown_participants()
        highest_other_terminal_contribution = max(
            (
                int(state.street_contribution)
                for actor, state in model.players.items()
                if actor != return_actor
            ),
            default=0,
        )
        return_only_terminal = bool(
            not winner_rows
            and return_actor in model.players
            and return_amount is not None
            and int(return_amount) > 0
            and model.next_actor() is not None
            and model.next_actor() != return_actor
            and int(return_amount)
            == max(
                0,
                int(model.players[str(return_actor)].street_contribution)
                - int(highest_other_terminal_contribution),
            )
            and not (showdown_participants - {return_actor})
        )
        terminal_source_eligible = bool(
            not model.closed
            and model.next_actor() is not None
            and (
                (
                    unique_winner
                    and return_actor == unique_winner
                    and winner_rows
                )
                or return_only_terminal
            )
            and return_amount is not None
            and not (showdown_participants - {unique_winner, return_actor})
        )
        report["terminal_source_reconciliation"] = {
            "eligible": terminal_source_eligible,
            "unique_winner": unique_winner,
            "winner_row_count": len(winner_rows),
            "return_actor": return_actor,
            "return_amount": return_amount,
            "return_only_terminal": return_only_terminal,
            "highest_other_terminal_contribution": (
                highest_other_terminal_contribution
            ),
            "current_street": current_street,
            "current_street_start_frame": current_street_start_frame,
            "next_actor": model.next_actor(),
        }
        if terminal_source_eligible:
            winner_row = winner_rows[-1] if winner_rows else None
            payout_amount = (
                _safe_int(winner_row.get("resolved_amount"))
                if winner_row is not None
                else None
            )
            terminal_base_pot = (
                int(payout_amount)
                if payout_amount is not None and payout_amount > 0
                else _safe_int(last_observation_row.get("pot_top_observed_chips"))
            )
            terminal_base_visible = bool(
                payout_amount is not None
                and payout_amount > 0
                or str(last_observation_row.get("pot_top_status") or "").upper()
                == "VISIBLE"
                and terminal_base_pot is not None
                and _numeric_grouping_valid(
                    last_observation_row.get("pot_top_raw_text")
                )
            )
            if terminal_base_visible and terminal_base_pot is not None:
                terminal_checkpoint = dict(last_observation_row)
                terminal_live_pot = int(
                    terminal_base_pot + int(return_amount or 0)
                )
                terminal_frames = [
                    frame
                    for frame in (
                        _safe_int(winner_row.get("source_frame_index"))
                        if winner_row is not None
                        else None,
                        return_source_frame,
                    )
                    if frame is not None
                ]
                terminal_checkpoint.update(
                    {
                        "source_frame_index": (
                            min(terminal_frames)
                            if terminal_frames
                            else _safe_int(
                                last_observation_row.get("source_frame_index")
                            )
                        ),
                        "pot_top_observed_chips": terminal_live_pot,
                        "pot_top_raw_text": str(terminal_live_pot),
                        "pot_top_status": "VISIBLE",
                    }
                )
                terminal_source_batch = self._reconcile_transition_source_suffix(
                    transition_source_actions,
                    model=model,
                    player_to_seat=player_to_seat,
                    current_street=current_street,
                    row=terminal_checkpoint,
                    row_time=_row_time(
                        last_observation_row,
                        source_fps=self.source_fps,
                    ),
                    unattributed_ante=unattributed_ante,
                    consumed_source_candidates=consumed_source_candidates,
                    authoritative_epoch_id=str(
                        hand.get("authoritative_epoch_id") or ""
                    ),
                    interval_start_frame=None,
                    current_street_start_frame=current_street_start_frame,
                    allow_terminal_fold_only=return_only_terminal,
                )
                if terminal_source_batch is not None:
                    candidates, batch_complete = self._source_batch_commit_decision(
                        terminal_source_batch
                    )
                    terminal_diagnostic = dict(
                        terminal_source_batch["diagnostic"]
                    )
                    terminal_diagnostic["binding_scope"] = (
                        "uncontested_terminal_source_suffix"
                    )
                    terminal_diagnostic["terminal_payout"] = (
                        int(payout_amount)
                        if payout_amount is not None
                        else None
                    )
                    terminal_diagnostic["uncalled_return"] = int(
                        return_amount or 0
                    )
                    report["source_action_batches"].append(
                        terminal_diagnostic
                    )
                    if candidates:
                        for batch_index, candidate in enumerate(candidates):
                            event = self._emit_source_batch_action(
                                model=model,
                                candidate=candidate,
                                row=terminal_checkpoint,
                                row_time=_row_time(
                                    last_observation_row,
                                    source_fps=self.source_fps,
                                ),
                                row_stack_evidence={},
                                batch_id=str(terminal_diagnostic["batch_id"]),
                                batch_index=batch_index,
                                batch_size=len(candidates),
                                predicted_final_top=_safe_int(
                                    terminal_diagnostic.get(
                                        "predicted_final_top"
                                    )
                                ),
                                observed_final_top=_safe_int(
                                    terminal_diagnostic.get(
                                        "observed_final_top"
                                    )
                                ),
                            )
                            event["binding_reason"] = (
                                "uncontested_terminal_source_suffix_exact_pot"
                                if batch_complete
                                else "uncontested_terminal_source_legal_prefix"
                            )
                            report["events"].append(event)
                            consumed_source_candidates.add(
                                candidate.candidate_id
                            )
                            report["primary_actions_emitted"] += 1
                            report["source_actions_accepted_from_batches"] += 1
                        if batch_complete:
                            report["source_action_batches_validated"] += 1
                            report[
                                "terminal_source_suffix_batches_validated"
                            ] += 1
                        else:
                            report[
                                "source_action_legal_prefix_batches_committed"
                            ] += 1
        # A passive final-street cycle has no uncalled return.  Its physical
        # consequence is instead an unchanged final pot followed by
        # showdown/award.  Reconcile a complete actor-ordered CHECK suffix
        # before mandatory blockers are published.  Legacy-rejected raw
        # observations still have to pass this fresh BettingRound simulation.
        passive_terminal_eligible = bool(
            not model.closed
            and model.next_actor() is not None
            and int(model.current_target) == 0
            and (winner_rows or showdown_participants)
        )
        report["terminal_source_reconciliation"][
            "passive_cycle_eligible"
        ] = passive_terminal_eligible
        if passive_terminal_eligible:
            terminal_winner_row = winner_rows[-1] if winner_rows else None
            terminal_pot = (
                _safe_int(terminal_winner_row.get("resolved_amount"))
                if terminal_winner_row is not None
                else _safe_int(last_observation_row.get("pot_top_observed_chips"))
            )
            terminal_frames = [
                frame
                for frame in (
                    _safe_int(terminal_winner_row.get("source_frame_index"))
                    if terminal_winner_row is not None
                    else None,
                    *[
                        _safe_int(event.get("source_frame_index"))
                        or _safe_int(
                            (event.get("source") or {}).get(
                                "source_frame_index"
                            )
                        )
                        for event in hand.get("showdown_events") or []
                        if isinstance(event, Mapping)
                    ],
                    *[
                        _safe_int(frame)
                        for shown in hand.get("shown_cards") or []
                        if isinstance(shown, Mapping)
                        for frame in shown.get("source_frames") or []
                    ],
                )
                if frame is not None
            ]
            physically_bound_passive_actors = {
                str(action.get("actor") or "").strip()
                for action in transition_source_actions
                if str(action.get("event_type") or "").lower() == "checks"
                and str(
                    (action.get("source") or {}).get("physical_board_street")
                    or ""
                ).lower()
                == current_street
                and (
                    current_street_start_frame is None
                    or int(_safe_int(action.get("event_source_frame")) or -1)
                    >= int(current_street_start_frame)
                )
            }
            if terminal_pot is not None and terminal_pot >= 0:
                passive_checkpoint = dict(last_observation_row)
                passive_checkpoint.update(
                    {
                        "source_frame_index": (
                            max(terminal_frames)
                            if terminal_frames
                            else _safe_int(
                                last_observation_row.get("source_frame_index")
                            )
                        ),
                        "pot_top_observed_chips": int(terminal_pot),
                        "pot_top_raw_text": str(int(terminal_pot)),
                        "pot_top_status": "VISIBLE",
                    }
                )
                passive_source_batch = self._reconcile_transition_source_suffix(
                    transition_source_actions,
                    model=model,
                    player_to_seat=player_to_seat,
                    current_street=current_street,
                    row=passive_checkpoint,
                    row_time=_row_time(
                        last_observation_row,
                        source_fps=self.source_fps,
                    ),
                    unattributed_ante=unattributed_ante,
                    consumed_source_candidates=consumed_source_candidates,
                    authoritative_epoch_id=str(
                        hand.get("authoritative_epoch_id") or ""
                    ),
                    interval_start_frame=None,
                    current_street_start_frame=current_street_start_frame,
                    passive_survival_actors=(
                        set(showdown_participants)
                        | physically_bound_passive_actors
                    ),
                )
                if passive_source_batch is not None:
                    candidates, batch_complete = self._source_batch_commit_decision(
                        passive_source_batch
                    )
                    passive_diagnostic = dict(
                        passive_source_batch["diagnostic"]
                    )
                    passive_diagnostic["binding_scope"] = (
                        "terminal_passive_source_cycle"
                    )
                    passive_diagnostic["terminal_payout"] = (
                        int(terminal_pot)
                        if terminal_winner_row is not None
                        else None
                    )
                    report["source_action_batches"].append(
                        passive_diagnostic
                    )
                    report["terminal_source_reconciliation"][
                        "passive_cycle_status"
                    ] = passive_diagnostic.get("batch_status")
                    if candidates:
                        for batch_index, candidate in enumerate(candidates):
                            event = self._emit_source_batch_action(
                                model=model,
                                candidate=candidate,
                                row=passive_checkpoint,
                                row_time=_row_time(
                                    last_observation_row,
                                    source_fps=self.source_fps,
                                ),
                                row_stack_evidence={},
                                batch_id=str(passive_diagnostic["batch_id"]),
                                batch_index=batch_index,
                                batch_size=len(candidates),
                                predicted_final_top=_safe_int(
                                    passive_diagnostic.get(
                                        "predicted_final_top"
                                    )
                                ),
                                observed_final_top=_safe_int(
                                    passive_diagnostic.get(
                                        "observed_final_top"
                                    )
                                ),
                            )
                            event["binding_reason"] = (
                                "terminal_passive_source_cycle_exact_pot"
                                if batch_complete
                                else "terminal_passive_source_legal_prefix"
                            )
                            report["events"].append(event)
                            consumed_source_candidates.add(
                                candidate.candidate_id
                            )
                            report["primary_actions_emitted"] += 1
                            report["source_actions_accepted_from_batches"] += 1
                        if batch_complete:
                            report["source_action_batches_validated"] += 1
                            report[
                                "terminal_source_suffix_batches_validated"
                            ] += 1
                        else:
                            report[
                                "source_action_legal_prefix_batches_committed"
                            ] += 1
        uncontested_tail = bool(
            not model.closed
            and model.next_actor() is not None
            and winner_rows
            and unique_winner
            and return_actor == unique_winner
            and not (showdown_participants - {unique_winner})
        )
        if uncontested_tail:
            winner_row = winner_rows[-1]
            winner_frame = _safe_int(winner_row.get("source_frame_index"))
            return_frame = _safe_int(
                (return_row or {}).get("source_frame_index")
            )
            terminal_evidence_frames = [
                frame
                for frame in (winner_frame, return_frame)
                if frame is not None
            ]
            subsequent_event = {
                "type": "UNCALLED_RETURN_AND_UNCONTESTED_WINNER_OBSERVED",
                "actor": unique_winner,
                "amount": _safe_int(winner_row.get("resolved_amount")),
                # Every reconstructed action precedes both terminal facts.
                # Bind the missing-slot boundary to the earlier observation so
                # neither the return nor payout becomes falsely stale later.
                "source_frame_index": (
                    min(terminal_evidence_frames)
                    if terminal_evidence_frames
                    else None
                ),
                "payout_source_frame_index": winner_frame,
                "uncalled_return_source_frame_index": return_frame,
                "uncalled_return_actor": return_actor,
                "uncalled_return_amount": return_amount,
            }
            tail_evidence = dict(latest_action_evidence_by_actor)
            if (
                return_actor is not None
                and return_amount is not None
                and return_actor != model.current_aggressor
            ):
                return_player = model.players[return_actor]
                matched_contribution = max(
                    (
                        int(player.street_contribution)
                        for actor, player in model.players.items()
                        if actor != return_actor
                    ),
                    default=0,
                )
                reconstructed_aggressive_total = int(
                    matched_contribution + int(return_amount)
                )
                tail_evidence[return_actor] = _terminal_aggressor_evidence(
                    actor=return_actor,
                    seat=player_to_seat.get(return_actor),
                    prior=tail_evidence.get(return_actor),
                    tracked_stack=return_player.stack_remaining,
                    aggressive_total=reconstructed_aggressive_total,
                    source_frame_index=_safe_int(
                        return_row.get("source_frame_index")
                    ),
                )
            previous = previous_canonical_action()
            terminal_gap_after = (
                _safe_int(previous.get("source_frame_index"))
                if previous
                else None
            )
            terminal_gap_before = _safe_int(
                subsequent_event.get("source_frame_index")
            )
            local_observations, local_boundary_safe = (
                _same_street_local_observations(
                    hand=hand,
                    rows=rows,
                    street=current_street,
                    actor=str(model.next_actor() or ""),
                    seat=player_to_seat.get(str(model.next_actor() or "")),
                    after_source_frame_index=terminal_gap_after,
                    before_source_frame_index=terminal_gap_before,
                )
            )
            completion = completion_engine.complete_with_local_evidence(
                model,
                hand_id=str(
                    hand.get("hand_id")
                    or hand.get("authoritative_epoch_id")
                    or "unknown"
                ),
                hand_epoch_id=str(
                    hand.get("authoritative_epoch_id")
                    or hand.get("hand_id")
                    or "unknown"
                ),
                hand_start_frame=_safe_int(
                    hand.get("authoritative_epoch_start_frame")
                ),
                hand_end_frame=_safe_int(
                    hand.get("authoritative_epoch_end_frame")
                ),
                street_boundary_safe=local_boundary_safe,
                seat_by_actor=player_to_seat,
                evidence_by_actor=tail_evidence,
                consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
                local_observations=local_observations,
                chip_constraints=external_chip_constraints,
                winner_actor=unique_winner,
                must_remain_live=sorted(showdown_participants),
                required_uncalled_return_actor=return_actor,
                required_uncalled_return_amount=return_amount,
                source_gap_boundaries={
                    "after_source_frame_index": terminal_gap_after,
                    "before_source_frame_index": terminal_gap_before,
                },
                previous_canonical_action=previous,
                next_observed_event=subsequent_event,
                action_order_start=len(report["events"]),
            )
            if completion.local_recovery_results:
                report.setdefault("local_evidence_recovery", []).extend(
                    {
                        "trigger": "TERMINAL_HAND_FACT",
                        **dict(local_row),
                    }
                    for local_row in completion.local_recovery_results
                )
            append_mandatory_slots(completion.slots)
            report["reconstruction_fixpoint_trace"].extend(
                {
                    **dict(trace_row),
                    "hand": hand.get("hand_id"),
                    "epoch": hand.get("authoritative_epoch_id"),
                    "trigger": "TERMINAL_HAND_FACT",
                    "fixpoint_run_index": len(
                        report["consequence_resolutions"]
                    ),
                }
                for trace_row in completion.iteration_trace
            )
            consequence = completion.resolution
            consequence_report = consequence.public()
            consequence_report.update(
                {
                    "hand": hand.get("hand_id"),
                    "epoch": hand.get("authoritative_epoch_id"),
                    "street": current_street,
                    "subsequent_event": subsequent_event,
                    "mandatory_slots": [
                        slot.public() for slot in completion.slots
                    ],
                    "round_closed": completion.round_closed,
                    "hand_end_allowed": completion.transition_allowed,
                    "fixpoint_stop_reason": completion.stop_reason,
                    "fixpoint_iteration_trace": list(
                        completion.iteration_trace
                    ),
                }
            )
            report["consequence_resolutions"].append(consequence_report)
            if completion.resolved_sequence:
                tail_time = _row_time(
                    last_observation_row,
                    source_fps=self.source_fps,
                )
                tail_action_row = dict(last_observation_row)
                settlement_frame = _safe_int(
                    subsequent_event.get("source_frame_index")
                )
                observation_frame = _safe_int(
                    tail_action_row.get("source_frame_index")
                )
                if (
                    settlement_frame is not None
                    and observation_frame is not None
                    and observation_frame > settlement_frame
                ):
                    # The slot is semantically before the settlement used to
                    # resolve it.  Do not stamp it with a later sampling frame,
                    # which would make that same settlement look stale.
                    tail_action_row["source_frame_index"] = settlement_frame
                for hypothesis, applied in zip(
                    completion.resolved_sequence,
                    completion.applied_validations,
                ):
                    if applied.status is not ValidationStatus.SUPPORTED:
                        raise AssertionError(
                            "terminal consequence-derived action was not SUPPORTED by BettingRound"
                        )
                    event = self._emit_consequence_derived(
                        hypothesis=hypothesis,
                        resolution=consequence,
                        applied=applied,
                        street=current_street,
                        row=tail_action_row,
                        row_time=tail_time,
                        subsequent_event=subsequent_event,
                    )
                    matching_slot = next(
                        (
                            slot
                            for slot in completion.slots
                            if not slot.blocker
                            and slot.actor == hypothesis.actor
                            and slot.final_resolution == hypothesis.public()
                        ),
                        None,
                    )
                    event["fixpoint_iteration"] = (
                        matching_slot.fixpoint_iteration
                        if matching_slot is not None
                        else None
                    )
                    if event.get("actor_seat") is None:
                        event["actor_seat"] = player_to_seat.get(
                            hypothesis.actor
                        )
                        event["expected_actor_seat"] = event["actor_seat"]
                    report["events"].append(event)
                    report["primary_actions_emitted"] += 1
                    report["derived_actions"] += 1
                    self._mark_consequence_resolution(
                        report,
                        actor=hypothesis.actor,
                        street=current_street,
                        resolution_frame=_safe_int(
                            subsequent_event.get("source_frame_index")
                        ),
                    )
                    if hypothesis.semantic_type is SemanticType.FOLD:
                        report["inferred_folds"] += 1
                    elif hypothesis.semantic_type is SemanticType.CHECK:
                        report["inferred_checks"] += 1
            if not completion.transition_allowed and consequence.status is ActionResolutionStatus.CONTRADICTED:
                report["contradicted_actions"] += 1
            elif not completion.transition_allowed:
                report["unresolved_actions"] += 1
            if not completion.transition_allowed:
                report["waiting_states"].append(
                    {
                        "state": "HAND_END_BLOCKED_REQUIRED_ACTION",
                        "primary_path_status": consequence.status.value,
                        "provenance_status": consequence.status.value,
                        "street": current_street,
                        "expected_actor": model.next_actor(),
                        "expected_actor_seat": player_to_seat.get(
                            str(model.next_actor() or "")
                        ),
                        "mandatory_slot": (
                            completion.slots[-1].public()
                            if completion.slots
                            else None
                        ),
                        "subsequent_event": subsequent_event,
                    }
                )

        # A terminal payout bounds the chips that can be explained by the
        # observed settlement.  Quarantine an oversized aggressive action
        # unless a current-epoch supported return/refund accounts for it.
        final_settlement_hand = dict(hand)
        final_settlement_hand["primary_betting_events"] = list(report["events"])
        final_projection = project_primary_ledger_events(final_settlement_hand)
        final_settlement_rows = [
            dict(row)
            for row in final_projection.get("settlement_projection") or []
            if isinstance(row, Mapping)
            and str(row.get("temporal_binding") or "") == "CURRENT_EPOCH"
            and is_current_terminal_settlement_row(row)
        ]
        append_unique_settlement_rows(
            final_settlement_rows, direct_terminal_settlement_rows
        )
        final_settlement_rows = _latest_terminal_evidence_cluster(
            final_settlement_rows,
            source_fps=self.source_fps,
        )
        report["settlement_consistency"] = _aggressive_settlement_conflicts(
            report["events"], final_settlement_rows
        )
        conflicting_aggression = list(
            report["settlement_consistency"].get("conflicts") or []
        )
        first_conflict_index: int | None = None
        for conflict in conflicting_aggression:
            for event_index, event in enumerate(report["events"]):
                if (
                    event.get("actor") == conflict.get("actor")
                    and event.get("street") == conflict.get("street")
                    and int(_safe_int(event.get("incremental_amount")) or 0)
                    == int(conflict.get("aggressive_increment") or 0)
                ):
                    event["status"] = "CONTRADICTED"
                    event["provenance_status"] = (
                        ActionResolutionStatus.CONTRADICTED.value
                    )
                    event.setdefault("contradictions", []).append(conflict)
                    event.setdefault("reason_codes", []).append(conflict["code"])
                    if first_conflict_index is None:
                        first_conflict_index = event_index
                    else:
                        first_conflict_index = min(
                            first_conflict_index, event_index
                        )
                    break
        if conflicting_aggression:
            report["contradicted_actions"] += len(conflicting_aggression)

        if first_conflict_index is not None:
            conflict_index = int(first_conflict_index)
            rejected_suffix = deepcopy(report["events"][conflict_index:])
            for dependent in report["events"][conflict_index + 1 :]:
                dependent["status"] = "CONTRADICTED"
                dependent["provenance_status"] = (
                    ActionResolutionStatus.CONTRADICTED.value
                )
                dependent.setdefault("reason_codes", []).append(
                    "DEPENDENT_ON_REJECTED_AGGRESSIVE_ACTION"
                )
                dependent.setdefault("contradictions", []).append(
                    {
                        "code": "DEPENDENT_ON_REJECTED_AGGRESSIVE_ACTION",
                        "rejected_action_order_index": conflict_index,
                    }
                )

            # Rebuild the authoritative rules state only through the accepted
            # prefix.  Every later inference was evaluated against the now
            # rejected aggression and cannot remain canonical on its own.
            replay = deepcopy(initial_betting_model)
            replay_street_index = 0
            postflop_order_seats = clockwise_after(
                int(button_seat), active_seats
            )
            postflop_order = [seats[seat] for seat in postflop_order_seats]
            for accepted in report["events"][:conflict_index]:
                target_street = str(accepted.get("street") or "preflop")
                target_index = STREETS.index(target_street)
                while replay_street_index < target_index:
                    replay_street_index += 1
                    replay_street = STREETS[replay_street_index]
                    first = next(
                        (
                            name
                            for name in postflop_order
                            if name in replay.eligible_players
                        ),
                        None,
                    )
                    replay.start_new_street(
                        replay_street,
                        action_order=postflop_order,
                        first_actor=first,
                    )
                semantic = SemanticType(
                    str(accepted.get("semantic_action") or "")
                )
                amount = (
                    _safe_int(accepted.get("raise_to"))
                    if semantic
                    in {
                        SemanticType.RAISE_TO,
                        SemanticType.RAISE_TO_ALL_IN,
                    }
                    else _safe_int(accepted.get("incremental_amount"))
                    if semantic
                    in {
                        SemanticType.CALL,
                        SemanticType.CALL_ALL_IN,
                        SemanticType.BET,
                        SemanticType.BET_ALL_IN,
                    }
                    else None
                )
                stack_before = _safe_int(accepted.get("stack_before"))
                actor = str(accepted.get("actor") or "")
                if stack_before is not None and actor in replay.players:
                    replay.players[actor].stack_remaining = stack_before
                applied = replay.apply(semantic, actor, amount)
                if applied.status is not ValidationStatus.SUPPORTED:
                    raise AssertionError(
                        "accepted primary prefix was not SUPPORTED during deterministic replay"
                    )
            model = replay
            current_street = model.street
            current_street_index = STREETS.index(current_street)
            report["mandatory_missing_action_slots"] = [
                slot
                for slot in report["mandatory_missing_action_slots"]
                if int(_safe_int(slot.get("action_order_index")) or 0)
                < conflict_index
            ]
            rejected_event = dict(rejected_suffix[0])
            prefix_frame = (
                _safe_int(report["events"][conflict_index - 1].get("source_frame_index"))
                if conflict_index > 0
                else None
            )
            conflict_frame = _safe_int(rejected_event.get("source_frame_index"))
            next_suffix_frame = next(
                (
                    frame
                    for event in rejected_suffix[1:]
                    if (frame := _safe_int(event.get("source_frame_index")))
                    is not None
                    and (conflict_frame is None or frame >= conflict_frame)
                ),
                conflict_frame,
            )
            expected_after_rollback = model.next_actor()
            expected_after_rollback_seat = player_to_seat.get(
                str(expected_after_rollback or "")
            )
            recovery = (
                _recover_seat_bound_action(
                    model,
                    expected_actor=str(expected_after_rollback),
                    expected_seat=int(expected_after_rollback_seat),
                    rejected_event=rejected_event,
                    rows=rows,
                    source_actions=source_actions,
                    window_after_frame=prefix_frame,
                    window_before_frame=next_suffix_frame,
                    explainable_terminal_chips=_safe_int(
                        report["settlement_consistency"].get(
                            "explainable_terminal_chips"
                        )
                    ),
                )
                if expected_after_rollback is not None
                and expected_after_rollback_seat is not None
                else {
                    "status": "SIZING_UNRESOLVED",
                    "rejected_candidates": [
                        {"reason": "ROLLBACK_EXPECTED_ACTOR_UNAVAILABLE"}
                    ],
                    "hypothesis": None,
                }
            )
            if recovery.get("status") != "RECOVERED":
                # Several logically ordered missing actions can be derived at
                # one coarse visual checkpoint and therefore share the same
                # frame as the contradicted observation.  For actor-bound fold
                # replay, use the last prefix frame *strictly before* that
                # checkpoint; otherwise a real intervening chat fold would be
                # excluded merely because earlier inferred folds were stamped
                # with the later sampling frame.
                ordered_window_after_frame = max(
                    (
                        frame
                        for event in report["events"][:conflict_index]
                        if (
                            frame := _safe_int(
                                event.get("source_frame_index")
                            )
                        )
                        is not None
                        and (
                            conflict_frame is None
                            or frame < int(conflict_frame)
                        )
                    ),
                    default=epoch_start_frame,
                )
                ordered_recovery = _recover_ordered_suffix_to_return_aggressor(
                    model,
                    street_events=[
                        event
                        for event in hand.get(
                            f"{current_street}_events"
                        )
                        or []
                        if isinstance(event, Mapping)
                    ],
                    seat_by_actor=player_to_seat,
                    return_actor=return_actor,
                    return_amount=return_amount,
                    winner_actor=unique_winner,
                    window_after_frame=ordered_window_after_frame,
                    window_before_frame=max(
                        frame
                        for frame in (
                            next_suffix_frame,
                            return_source_frame,
                        )
                        if frame is not None
                    )
                    if any(
                        frame is not None
                        for frame in (
                            next_suffix_frame,
                            return_source_frame,
                        )
                    )
                    else None,
                    explainable_terminal_chips=_safe_int(
                        report["settlement_consistency"].get(
                            "explainable_terminal_chips"
                        )
                    ),
                )
                if ordered_recovery.get("status") == "RECOVERED":
                    ordered_recovery["failed_same_seat_attempt"] = {
                        key: value
                        for key, value in recovery.items()
                        if key != "hypothesis"
                    }
                    if return_source_frame is not None:
                        ordered_recovery["source_frames"] = sorted(
                            set(
                                list(
                                    ordered_recovery.get(
                                        "source_frames"
                                    )
                                    or []
                                )
                                + [int(return_source_frame)]
                            )
                        )
                    recovery = ordered_recovery
            recovery_sequence = list(recovery.pop("sequence", []) or [])
            recovered_hypothesis = recovery.pop("hypothesis", None)
            if (
                isinstance(recovered_hypothesis, ActionHypothesis)
                and not recovery_sequence
            ):
                recovery_sequence = [recovered_hypothesis]
            recovery_audit = {
                **recovery,
                "rejection_reason": list(
                    rejected_event.get("reason_codes") or []
                ),
                "actor_originally_bound": rejected_event.get("actor"),
                "corrected_actor": (
                    recovered_hypothesis.actor
                    if isinstance(recovered_hypothesis, ActionHypothesis)
                    else expected_after_rollback
                ),
                "rollback_point": {
                    "accepted_prefix_length": conflict_index,
                    "street": current_street,
                    "expected_actor": expected_after_rollback,
                    "source_frame_index": prefix_frame,
                },
                "rebuilt_suffix": [],
            }

            if isinstance(recovered_hypothesis, ActionHypothesis):
                recovery_row = next(
                    (
                        row
                        for row in rows
                        if _safe_int(row.get("source_frame_index"))
                        == max(recovery.get("source_frames") or [-1])
                    ),
                    next(
                        (
                            row
                            for row in rows
                            if _safe_int(row.get("source_frame_index"))
                            == conflict_frame
                        ),
                        last_observation_row,
                    ),
                )
                replacement_model = deepcopy(model)
                replacement_events: list[dict[str, Any]] = []
                replacement_apply_failure: dict[str, Any] | None = None
                for sequence_index, hypothesis in enumerate(
                    recovery_sequence
                ):
                    applied_replacement = replacement_model.apply(
                        hypothesis.semantic_type,
                        hypothesis.actor,
                        hypothesis.amount_for_model,
                    )
                    if (
                        applied_replacement.status
                        is not ValidationStatus.SUPPORTED
                    ):
                        replacement_apply_failure = {
                            "actor": hypothesis.actor,
                            "semantic_action": (
                                hypothesis.semantic_type.value
                            ),
                            "contradictions": list(
                                applied_replacement.contradictions
                            ),
                        }
                        break
                    source_detail = next(
                        (
                            detail
                            for detail in recovery.get(
                                "candidate_evidence", []
                            )
                            if str(detail.get("actor") or "")
                            == hypothesis.actor
                        ),
                        {},
                    )
                    source_frame = _safe_int(
                        source_detail.get("source_frame_index")
                    )
                    if (
                        source_frame is None
                        and hypothesis is recovered_hypothesis
                    ):
                        source_frame = return_source_frame
                    old_template = next(
                        (
                            old
                            for old in rejected_suffix
                            if str(old.get("actor") or "")
                            == hypothesis.actor
                        ),
                        rejected_event,
                    )
                    is_aggressive = hypothesis.semantic_type in {
                        SemanticType.BET,
                        SemanticType.BET_ALL_IN,
                        SemanticType.RAISE_TO,
                        SemanticType.RAISE_TO_ALL_IN,
                    }
                    replacement_events.append(
                        {
                            **old_template,
                            "actor": hypothesis.actor,
                            "actor_seat": hypothesis.seat,
                            "expected_actor": hypothesis.actor,
                            "expected_actor_seat": hypothesis.seat,
                            "semantic_action": (
                                hypothesis.semantic_type.value
                            ),
                            "event_type": _event_type(
                                hypothesis.semantic_type
                            ),
                            "incremental_amount": (
                                hypothesis.incremental_amount
                            ),
                            "previous_street_contribution": (
                                hypothesis.contribution_before
                            ),
                            "actor_contribution_before": (
                                hypothesis.contribution_before
                            ),
                            "current_bet_before": (
                                hypothesis.current_bet_before
                            ),
                            "owed_before": hypothesis.owed_before,
                            "expected_increment": (
                                hypothesis.incremental_amount
                                if is_aggressive
                                else 0
                            ),
                            "total_street_contribution": (
                                hypothesis.contribution_after
                            ),
                            "raise_to": (
                                hypothesis.contribution_after
                                if hypothesis.semantic_type
                                in {
                                    SemanticType.RAISE_TO,
                                    SemanticType.RAISE_TO_ALL_IN,
                                }
                                else None
                            ),
                            "stack_before": hypothesis.stack_before,
                            "stack_after": hypothesis.stack_after,
                            "stack_delta": (
                                -hypothesis.incremental_amount
                            ),
                            "sizing_candidate": (
                                recovery.get("replacement_sizing")
                                if is_aggressive
                                else None
                            ),
                            "sizing_used_candidate": (
                                recovery.get("replacement_sizing")
                                if is_aggressive
                                else None
                            ),
                            "raw_sizing_ocr": None,
                            "sizing_status": (
                                "RECOVERED_AFTER_CONTRADICTION"
                            ),
                            "source_frame_index": (
                                source_frame
                                if source_frame is not None
                                else conflict_frame
                            ),
                            "status": "DERIVED",
                            "provenance_status": (
                                ActionResolutionStatus.
                                DERIVED_MULTI_EVIDENCE.value
                            ),
                            "derivation_category": (
                                "DERIVED_EXISTING_SLOT"
                            ),
                            "binding_reason": (
                                "rollback+ordered_expected_actor+"
                                "actor_bound_evidence"
                            ),
                            "reason_codes": [
                                hypothesis.reason_code
                                or (
                                    "RECOVERED_AFTER_CONTRADICTED_"
                                    "ACTOR_SIZING"
                                )
                            ],
                            "evidence": list(hypothesis.evidence),
                            "evidence_source": (
                                "actor_specific_order+return+rules+"
                                "settlement"
                            ),
                            "rejected_observation": rejected_event,
                            "contradictions": [],
                            "poker_math": applied_replacement.to_dict(),
                        }
                    )

                if replacement_apply_failure is not None:
                    recovery_audit["status"] = "SIZING_UNRESOLVED"
                    recovery_audit.setdefault("rejected_candidates", []).append(
                        {
                            "reason": "REPLACEMENT_FAILED_AUTHORITATIVE_APPLY",
                            **replacement_apply_failure,
                        }
                    )
                    recovered_hypothesis = None
                else:
                    model = replacement_model
                    rebuilt_suffix: list[dict[str, Any]] = list(
                        replacement_events
                    )

                    def append_recovered_sitout_actions() -> None:
                        while (
                            model.next_actor() is not None
                            and str(model.next_actor()) in sitout_names
                        ):
                            sitout_actor = str(model.next_actor())
                            sitout_seat = player_to_seat[sitout_actor]
                            sitout_player = model.players[sitout_actor]
                            sitout_owed = max(
                                0,
                                int(
                                    model.current_target
                                    - sitout_player.street_contribution
                                ),
                            )
                            auto = self._emit_zero_contribution(
                                model=model,
                                actor=sitout_actor,
                                seat=sitout_seat,
                                street=model.street,
                                row=recovery_row,
                                row_time=_row_time(
                                    recovery_row, source_fps=self.source_fps
                                ),
                                evidence_source=(
                                    "sitout_visual_consensus+recovered_rules_state"
                                ),
                            )
                            auto_reason = (
                                ActionResolutionReason.
                                DERIVED_AUTO_FOLD_SITOUT_FACING_BET.value
                                if sitout_owed > 0
                                else ActionResolutionReason.
                                DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED.value
                            )
                            auto.update(
                                {
                                    "automatic": True,
                                    "seat_state": "SITOUT",
                                    "operational_action": (
                                        "SITOUT_AUTO_FOLD"
                                        if sitout_owed > 0
                                        else "SITOUT_AUTO_CHECK"
                                    ),
                                    "reason_codes": [auto_reason],
                                    "binding_reason": (
                                        "rebuilt_after_contradicted_action"
                                    ),
                                }
                            )
                            rebuilt_suffix.append(auto)

                    append_recovered_sitout_actions()
                    skipped_suffix: list[dict[str, Any]] = []
                    for old in rejected_suffix[1:]:
                        old_actor = str(old.get("actor") or "")
                        if any(
                            event.get("actor") == old_actor
                            and event.get("semantic_action")
                            == old.get("semantic_action")
                            for event in rebuilt_suffix
                        ):
                            continue
                        old_street = str(old.get("street") or model.street)
                        if old_street != model.street:
                            if (
                                old_street in STREETS
                                and STREETS.index(old_street)
                                == STREETS.index(model.street) + 1
                                and model.closed
                            ):
                                first = next(
                                    (
                                        name
                                        for name in postflop_order
                                        if name in model.eligible_players
                                    ),
                                    None,
                                )
                                model.start_new_street(
                                    old_street,
                                    action_order=postflop_order,
                                    first_actor=first,
                                )
                                append_recovered_sitout_actions()
                            else:
                                skipped_suffix.append(
                                    {
                                        "actor": old_actor,
                                        "reason": "STREET_NOT_REBUILDABLE",
                                    }
                                )
                                continue
                        if model.next_actor() != old_actor:
                            skipped_suffix.append(
                                {
                                    "actor": old_actor,
                                    "expected_actor": model.next_actor(),
                                    "reason": "ACTOR_ORDER_NOT_REBUILDABLE",
                                }
                            )
                            continue
                        try:
                            old_semantic = SemanticType(
                                str(old.get("semantic_action") or "")
                            )
                        except ValueError:
                            continue
                        old_amount = (
                            _safe_int(old.get("raise_to"))
                            if old_semantic
                            in {
                                SemanticType.RAISE_TO,
                                SemanticType.RAISE_TO_ALL_IN,
                            }
                            else _safe_int(old.get("incremental_amount"))
                            if old_semantic
                            in {
                                SemanticType.CALL,
                                SemanticType.CALL_ALL_IN,
                                SemanticType.BET,
                                SemanticType.BET_ALL_IN,
                            }
                            else None
                        )
                        applied_old = model.apply(
                            old_semantic, old_actor, old_amount
                        )
                        if applied_old.status is not ValidationStatus.SUPPORTED:
                            skipped_suffix.append(
                                {
                                    "actor": old_actor,
                                    "reason": "RULES_REJECTED_DURING_REBUILD",
                                    "contradictions": list(
                                        applied_old.contradictions
                                    ),
                                }
                            )
                            continue
                        rebuilt = {
                            **old,
                            "status": "DERIVED",
                            "provenance_status": (
                                ActionResolutionStatus.
                                DERIVED_MULTI_EVIDENCE.value
                            ),
                            "binding_reason": (
                                "dependent_suffix_replayed_after_rollback"
                            ),
                            "reason_codes": [
                                "DEPENDENT_SUFFIX_REBUILT_FROM_CORRECTED_STATE"
                            ],
                            "contradictions": [],
                            "poker_math": applied_old.to_dict(),
                        }
                        rebuilt_suffix.append(rebuilt)
                        append_recovered_sitout_actions()

                    report["events"] = (
                        report["events"][:conflict_index] + rebuilt_suffix
                    )
                    recovery_audit.update(
                        {
                            "status": "RECOVERED",
                            "replacement_sizing": recovery.get(
                                "replacement_sizing"
                            ),
                            "source_frames": list(
                                recovery.get("source_frames") or []
                            ),
                            "rebuilt_suffix": [
                                {
                                    "actor": event.get("actor"),
                                    "seat": event.get("actor_seat"),
                                    "street": event.get("street"),
                                    "semantic_action": event.get(
                                        "semantic_action"
                                    ),
                                    "amount": event.get(
                                        "total_street_contribution"
                                    ),
                                    "automatic": bool(
                                        event.get("automatic")
                                    ),
                                }
                                for event in rebuilt_suffix
                            ],
                            "skipped_dependent_observations": skipped_suffix,
                        }
                    )
                    report["settlement_consistency"] = (
                        _aggressive_settlement_conflicts(
                            report["events"], final_settlement_rows
                        )
                    )

            current_street = model.street
            current_street_index = STREETS.index(current_street)
            report["contradicted_action_recovery"].append(recovery_audit)
            recovery_succeeded = recovery_audit.get("status") == "RECOVERED"
            report["waiting_states"].append(
                {
                    "state": (
                        "PRIMARY_SUFFIX_REBUILT_AFTER_SETTLEMENT_CONFLICT"
                        if recovery_succeeded
                        else "PRIMARY_SUFFIX_QUARANTINED_AFTER_SETTLEMENT_CONFLICT"
                    ),
                    "primary_path_status": (
                        "RECOVERED"
                        if recovery_succeeded
                        else "SIZING_UNRESOLVED"
                    ),
                    "street": current_street,
                    "expected_actor": model.next_actor(),
                    "rejected_action_order_index": conflict_index,
                    "quarantined_action_count": (
                        0 if recovery_succeeded else len(rejected_suffix)
                    ),
                    "replacement_sizing": recovery_audit.get(
                        "replacement_sizing"
                    ),
                }
            )

        if not model.closed and model.next_actor() is not None:
            expected = str(model.next_actor())
            already_blocked = any(
                bool(slot.get("blocker"))
                and str(slot.get("street") or "") == current_street
                and str(slot.get("actor") or "") == expected
                for slot in report["mandatory_missing_action_slots"]
                if isinstance(slot, Mapping)
            )
            if not already_blocked:
                final_slot = completion_engine.materialize_slot(
                    model,
                    hand_id=str(
                        hand.get("hand_id")
                        or hand.get("authoritative_epoch_id")
                        or "unknown"
                    ),
                    seat_by_actor=player_to_seat,
                    action_order_index=(
                        int(first_conflict_index)
                        if first_conflict_index is not None
                        else len(report["events"])
                    ),
                    source_gap_boundaries={
                        "after_source_frame_index": (
                            (previous_canonical_action() or {}).get(
                                "source_frame_index"
                            )
                        ),
                        "before": "END_OF_OBSERVATION_RANGE",
                    },
                    previous_canonical_action=previous_canonical_action(),
                    next_observed_event={"type": "HAND_END_OBSERVED"},
                    evidence=latest_action_evidence_by_actor.get(expected),
                )
                if final_slot is not None:
                    append_mandatory_slots([final_slot])

        self._attach_chat_hints(hand, report)
        # Do not patch an old slot inside a state that was already calculated
        # without it.  Later canonical facts are consumed by the bounded
        # backward-revisit coordinator below, which reruns this reconstruction
        # from the immutable hand-start BettingRound and replays the whole tail.
        backward_tail = _replay_primary_tail_from_checkpoint(
            initial_model=initial_betting_model,
            events=[
                event
                for event in report["events"]
                if isinstance(event, Mapping)
                and str(event.get("status") or "SUPPORTED").upper()
                not in {"CONTRADICTED", "UNRESOLVED"}
            ],
            target_street=current_street,
            postflop_order=[
                seats[seat]
                for seat in clockwise_after(int(button_seat), active_seats)
            ],
            seat_by_actor=player_to_seat,
            hand_id=str(
                hand.get("hand_id")
                or hand.get("authoritative_epoch_id")
                or "unknown"
            ),
            completion_engine=completion_engine,
            prior_slots=[
                slot
                for slot in report["mandatory_missing_action_slots"]
                if isinstance(slot, Mapping)
            ],
        )
        report["backward_tail_replay"] = {
            "status": backward_tail.get("status"),
            "reason": backward_tail.get("reason"),
            "checkpoint": "HAND_START_AUTHORITATIVE_BETTING_STATE",
            "old_slots_mutated_in_place": False,
            "direct_actions_immutable": True,
            "events_replayed": len(backward_tail.get("trace") or []),
            "trace": list(backward_tail.get("trace") or []),
        }
        if backward_tail.get("status") == "SUPPORTED":
            rebuilt_model = backward_tail.get("model")
            if isinstance(rebuilt_model, BettingRound):
                model.__dict__.clear()
                model.__dict__.update(rebuilt_model.__dict__)
                current_street = str(model.street)
            report["mandatory_missing_action_slots"] = [
                slot.public()
                for slot in backward_tail.get("slots") or []
                if isinstance(slot, MandatoryMissingActionSlot)
            ]

        # A slot is not unresolved when the authoritative replay already
        # contains a SUPPORTED event at that exact action position.  This can
        # happen when an earlier observation created the slot before a later
        # source batch proved the action.  Reconcile the diagnostic with the
        # accepted timeline before blocker metrics and publication are built.
        report["accepted_event_slot_reconciliation"] = (
            _reconcile_primary_slots_with_accepted_events(report)
        )

        # Legacy ``unresolved_actions`` counts observation frames and is kept
        # for backward-compatible diagnostics.  Publish a second, deduplicated
        # action-slot metric for quality/smoke comparisons.
        slot_resolutions: dict[tuple[Any, ...], dict[str, Any]] = {}
        for resolution in report["consequence_resolutions"]:
            candidates = list(resolution.get("candidate_actions_before") or [])
            first_candidate = candidates[0] if candidates else {}
            subsequent = dict(resolution.get("subsequent_event") or {})
            slot_key = (
                str(resolution.get("street") or ""),
                str(resolution.get("expected_actor") or ""),
                str(resolution.get("consequence") or ""),
                str(subsequent.get("type") or ""),
                str(subsequent.get("street") or ""),
                _safe_int(first_candidate.get("current_bet_before"))
                if isinstance(first_candidate, Mapping)
                else None,
                _safe_int(first_candidate.get("contribution_before"))
                if isinstance(first_candidate, Mapping)
                else None,
            )
            slot_resolutions[slot_key] = {
                "street": slot_key[0],
                "expected_actor": slot_key[1] or None,
                "consequence": slot_key[2],
                "subsequent_event": subsequent,
                "status": str(resolution.get("status") or "UNRESOLVED"),
                "reason_codes": list(resolution.get("reason_codes") or []),
                "candidate_actions_before": candidates,
                "rejected_candidates": list(
                    resolution.get("rejected_candidates") or []
                ),
                "resolved_sequence": list(
                    resolution.get("resolved_sequence") or []
                ),
            }
        for slot in report["mandatory_missing_action_slots"]:
            if not isinstance(slot, Mapping):
                continue
            provenance = str(slot.get("provenance") or "UNRESOLVED")
            status = (
                ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value
                if provenance == "DERIVED_MISSING_SLOT"
                else provenance
            )
            slot_key = (
                "MANDATORY_MISSING_ACTION",
                str(slot.get("street") or ""),
                str(slot.get("actor") or ""),
                _safe_int(slot.get("action_order_index")),
                str((slot.get("next_observed_event") or {}).get("type") or ""),
            )
            slot_resolutions[slot_key] = {
                **dict(slot),
                "expected_actor": slot.get("actor"),
                "consequence": str(
                    (slot.get("next_observed_event") or {}).get("type") or ""
                ),
                "subsequent_event": dict(
                    slot.get("next_observed_event") or {}
                ),
                "status": status,
                "derivation_category": (
                    "DERIVED_MISSING_SLOT"
                    if provenance == "DERIVED_MISSING_SLOT"
                    else None
                ),
                "candidate_actions_before": list(
                    slot.get("legal_action_hypotheses") or []
                ),
                "rejected_candidates": list(
                    slot.get("rejection_reasons") or []
                ),
                "resolved_sequence": (
                    [dict(slot.get("final_resolution") or {})]
                    if slot.get("final_resolution")
                    else []
                ),
            }
        final_expected = model.next_actor()
        if final_expected is not None and not model.closed:
            already_represented = any(
                row["street"] == current_street
                and row.get("expected_actor") == final_expected
                and row["status"]
                in {
                    ActionResolutionStatus.UNRESOLVED.value,
                    ActionResolutionStatus.CONTRADICTED.value,
                }
                for row in slot_resolutions.values()
            )
            if not already_represented:
                slot_resolutions[
                    (
                        current_street,
                        final_expected,
                        "OPEN_HAND_END",
                        "END_OF_OBSERVATION_RANGE",
                        "",
                        int(model.current_target),
                        int(model.players[final_expected].street_contribution),
                    )
                ] = {
                    "street": current_street,
                    "expected_actor": final_expected,
                    "consequence": "OPEN_HAND_END",
                    "subsequent_event": {"type": "END_OF_OBSERVATION_RANGE"},
                    "status": ActionResolutionStatus.UNRESOLVED.value,
                    "reason_codes": [
                        ActionResolutionReason.UNRESOLVED_INSUFFICIENT_EVIDENCE.value
                    ],
                    "candidate_actions_before": [],
                    "rejected_candidates": [],
                    "resolved_sequence": [],
                }
        action_slot_rows = list(slot_resolutions.values())
        report["action_slot_resolutions"] = action_slot_rows
        report["legacy_unresolved_observations"] = int(report["unresolved_actions"])
        report["legacy_contradicted_observations"] = int(report["contradicted_actions"])
        report["unresolved_action_slots"] = sum(
            row["status"] == ActionResolutionStatus.UNRESOLVED.value
            for row in action_slot_rows
        )
        report["contradicted_action_slots"] = sum(
            row["status"] == ActionResolutionStatus.CONTRADICTED.value
            for row in action_slot_rows
        )
        resolution_counts = {
            status.value: 0 for status in ActionResolutionStatus
        }
        derived_existing_slot = 0
        derived_missing_slot = 0
        derived_by_action = {
            "DERIVED_FOLD": 0,
            "DERIVED_CALL": 0,
            "DERIVED_CHECK": 0,
            "DERIVED_BET": 0,
            "DERIVED_RAISE": 0,
            "DERIVED_ALL_IN": 0,
        }
        for event in report["events"]:
            provenance = str(
                event.get("provenance_status")
                or ActionResolutionStatus.DIRECT_PRIMARY.value
            )
            event["provenance_status"] = provenance
            if provenance in resolution_counts:
                resolution_counts[provenance] += 1
            if provenance in {
                ActionResolutionStatus.DERIVED_RULES.value,
                ActionResolutionStatus.DERIVED_MATH.value,
                ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
            }:
                category = str(
                    event.get("derivation_category")
                    or "DERIVED_EXISTING_SLOT"
                )
                event["derivation_category"] = category
                if category == "DERIVED_MISSING_SLOT":
                    derived_missing_slot += 1
                else:
                    derived_existing_slot += 1
                semantic = str(event.get("semantic_action") or "").upper()
                if "ALL_IN" in semantic:
                    derived_by_action["DERIVED_ALL_IN"] += 1
                elif semantic == "FOLD":
                    derived_by_action["DERIVED_FOLD"] += 1
                elif semantic == "CHECK":
                    derived_by_action["DERIVED_CHECK"] += 1
                elif semantic == "CALL":
                    derived_by_action["DERIVED_CALL"] += 1
                elif semantic == "BET":
                    derived_by_action["DERIVED_BET"] += 1
                elif semantic.startswith("RAISE"):
                    derived_by_action["DERIVED_RAISE"] += 1
        resolution_counts[ActionResolutionStatus.UNRESOLVED.value] = int(
            report["unresolved_action_slots"]
        )
        resolution_counts[ActionResolutionStatus.CONTRADICTED.value] = int(
            max(
                report["contradicted_action_slots"],
                sum(
                    str(event.get("provenance_status") or "")
                    == ActionResolutionStatus.CONTRADICTED.value
                    for event in report["events"]
                ),
            )
        )
        resolution_counts[ActionResolutionStatus.REJECTED_ILLEGAL.value] = int(
            report["rejected_illegal_actions"]
        )
        report["resolution_counts"] = resolution_counts
        report["direct_actions"] = sum(
            resolution_counts[status.value]
            for status in (
                ActionResolutionStatus.DIRECT_VISUAL,
                ActionResolutionStatus.DIRECT_PRIMARY,
            )
        )
        report["derived_actions"] = sum(
            resolution_counts[status.value]
            for status in (
                ActionResolutionStatus.DERIVED_RULES,
                ActionResolutionStatus.DERIVED_MATH,
                ActionResolutionStatus.DERIVED_MULTI_EVIDENCE,
            )
        )
        report["resolution_category_counts"] = {
            "DIRECT": int(report["direct_actions"]),
            "DERIVED_EXISTING_SLOT": int(derived_existing_slot),
            "DERIVED_MISSING_SLOT": int(derived_missing_slot),
            **derived_by_action,
            "UNRESOLVED": int(report["unresolved_action_slots"]),
            "CONTRADICTED": int(
                resolution_counts[ActionResolutionStatus.CONTRADICTED.value]
            ),
            "REJECTED": int(report["rejected_illegal_actions"]),
        }

        audits: dict[str, dict[str, Any]] = {}
        for street in STREETS:
            street_actions = [
                {
                    "order": index,
                    "actor": event.get("actor"),
                    "semantic_action": event.get("semantic_action"),
                    "status": event.get("status"),
                    "provenance": event.get("provenance_status"),
                    "derivation_category": event.get("derivation_category"),
                    "pending_responders_after": list(
                        (event.get("poker_math") or {}).get("pending_after") or []
                    ),
                    "round_closed_after": bool(
                        (event.get("poker_math") or {}).get(
                            "betting_round_closed"
                        )
                    ),
                }
                for index, event in enumerate(report["events"])
                if str(event.get("street") or "") == street
            ]
            street_slots = [
                dict(slot)
                for slot in report["mandatory_missing_action_slots"]
                if isinstance(slot, Mapping)
                and str(slot.get("street") or "") == street
            ]
            applied_transition = next(
                (
                    dict(row)
                    for row in report["street_transition_observations"]
                    if str(row.get("current_street") or "") == street
                    and str(row.get("decision") or "") == "APPLIED"
                ),
                None,
            )
            reached = bool(
                street in report["street_start_states"]
                or street_actions
                or street_slots
            )
            round_closed = bool(
                applied_transition is not None
                or (street == current_street and model.closed)
                or (
                    (report["street_start_states"].get(street) or {}).get(
                        "all_in_lock"
                    )
                    and not street_slots
                )
            )
            blockers = [slot for slot in street_slots if bool(slot.get("blocker"))]
            audits[street] = {
                **dict(report["street_start_states"].get(street) or {}),
                "reached": reached,
                "observed_actions": street_actions,
                "missing_mandatory_slots": street_slots,
                "missing_slots_created": len(street_slots),
                "missing_slots_resolved": sum(
                    not bool(slot.get("blocker")) for slot in street_slots
                ),
                "pending_responders_final": (
                    sorted(model.pending_responders & model.eligible_players)
                    if street == current_street
                    else []
                ),
                "round_closed": round_closed,
                "canonical_street_transition": (
                    applied_transition.get("observed_street")
                    if applied_transition is not None
                    else None
                ),
                "canonical_transition_validated": bool(
                    applied_transition is not None
                    and not applied_transition.get("pending_responders")
                ),
                "remaining_blockers": blockers,
                "validation_status": (
                    "NOT_REACHED"
                    if not reached
                    else "BLOCKED"
                    if blockers or not round_closed
                    else "VALIDATED"
                ),
            }
        report["betting_round_completion_audit"] = audits

        pending_final = sorted(model.pending_responders & model.eligible_players)
        lifecycle_closed = bool((hand.get("lifecycle") or {}).get("hand_closed"))
        hand_end_allowed = bool(model.closed and not pending_final)
        showdown_participants_final = downstream_showdown_participants()
        folded_final = {
            name for name, player in model.players.items() if player.folded
        }
        aggressive_events = [
            event
            for event in report["events"]
            if str(event.get("semantic_action") or "").upper()
            in {"BET", "BET_ALL_IN", "RAISE_TO", "RAISE_TO_ALL_IN"}
        ]
        invariant_values = {
            "no_street_transition_with_pending_responders": all(
                str(row.get("decision") or "") != "APPLIED"
                or not row.get("pending_responders")
                for row in report["street_transition_observations"]
            ),
            "no_hand_end_with_pending_required_action": bool(
                not lifecycle_closed
                or hand_end_allowed
                or any(
                    bool(slot.get("blocker"))
                    and str(slot.get("actor") or "")
                    == str(model.next_actor() or "")
                    for slot in report["mandatory_missing_action_slots"]
                    if isinstance(slot, Mapping)
                )
            ),
            "expected_actor_must_be_resolved_or_explicit_blocker": bool(
                not pending_final
                or any(
                    bool(slot.get("blocker"))
                    and str(slot.get("actor") or "") == str(model.next_actor() or "")
                    for slot in report["mandatory_missing_action_slots"]
                    if isinstance(slot, Mapping)
                )
            ),
            "aggressive_action_creates_pending_responses": all(
                bool((event.get("poker_math") or {}).get("pending_after"))
                or bool((event.get("poker_math") or {}).get("hand_result"))
                or bool((event.get("poker_math") or {}).get("all_in_lock"))
                for event in aggressive_events
                if str(event.get("status") or "").upper() != "CONTRADICTED"
            ),
            "derived_action_must_be_rules_legal": all(
                str((event.get("poker_math") or {}).get("status") or "")
                == ValidationStatus.SUPPORTED.value
                for event in report["events"]
                if str(event.get("status") or "").upper() == "DERIVED"
            ),
            "derived_action_must_be_math_compatible": all(
                not event.get("contradictions")
                for event in report["events"]
                if str(event.get("status") or "").upper() == "DERIVED"
            ),
            "showdown_player_cannot_have_folded": not bool(
                showdown_participants_final & folded_final
            ),
            "all_in_player_cannot_act_again": not any(
                any(
                    str(row.get("code") or "") == "action_from_all_in_player"
                    for row in event.get("contradictions") or []
                    if isinstance(row, Mapping)
                )
                for event in report["events"]
            ),
            "folded_player_cannot_act_again": not any(
                any(
                    str(row.get("code") or "") == "action_from_folded_player"
                    for row in event.get("contradictions") or []
                    if isinstance(row, Mapping)
                )
                for event in report["events"]
            ),
            "street_order_monotonic": all(
                STREETS.index(str(left.get("street") or "preflop"))
                <= STREETS.index(str(right.get("street") or "preflop"))
                for left, right in zip(report["events"], report["events"][1:])
            ),
            "no_action_after_hand_end": True,
            "canonical_HH_action_order_matches_rules_order": not any(
                any(
                    str(row.get("code") or "") == "action_out_of_turn"
                    for row in event.get("contradictions") or []
                    if isinstance(row, Mapping)
                )
                for event in report["events"]
            ),
            "aggressive_contribution_explainable_by_settlement": bool(
                not (
                    final_conflicts := list(
                        report.get("settlement_consistency", {}).get(
                            "conflicts"
                        )
                        or []
                    )
                )
                or all(
                    any(
                        str(event.get("actor") or "")
                        == str(conflict.get("actor") or "")
                        and str(event.get("street") or "")
                        == str(conflict.get("street") or "")
                        and str(event.get("status") or "").upper()
                        == "CONTRADICTED"
                        for event in report["events"]
                    )
                    for conflict in final_conflicts
                )
            ),
        }
        report["state_invariants"] = invariant_values
        expected_actor_flow = model.expected_actor_trace()
        report["expected_actor_flow"] = expected_actor_flow
        report["expected_actor_contract"].update(
            {
                "transition_step_count": len(expected_actor_flow),
                "all_steps_use_same_state_authority": all(
                    str(step.get("actor_order_authority") or "")
                    == "BettingRound.next_actor/current_reconstruction_state"
                    for step in expected_actor_flow
                ),
                "all_accepted_steps_advance_from_recorded_before_state": all(
                    step.get("state_before") is not None
                    and step.get("state_after") is not None
                    for step in expected_actor_flow
                    if str(step.get("action_disposition") or "") == "ACCEPTED"
                ),
                "actor_conflicts_recorded_without_rewrite": sum(
                    bool(step.get("actor_conflict"))
                    for step in expected_actor_flow
                ),
            }
        )
        invariant_values["expected_actor_agrees_with_pending_and_closure"] = all(
            bool((step.get("state_before") or {}).get("closure_consistent"))
            and bool((step.get("state_after") or {}).get("closure_consistent"))
            for step in expected_actor_flow
        ) and bool(model.expected_actor_snapshot().get("closure_consistent"))
        invariant_values["mandatory_slot_actor_known_at_creation_when_unique"] = all(
            bool(slot.get("actor_known_at_slot_creation"))
            and bool(slot.get("expected_actor"))
            and slot.get("expected_actor_seat") is not None
            for slot in report["mandatory_missing_action_slots"]
            if bool(
                (slot.get("state_before_slot") or {}).get(
                    "actor_order_authoritative"
                )
            )
            and bool((slot.get("state_before_slot") or {}).get("pending_responders"))
        )
        report["lifecycle_gate"] = {
            "pending_responders": pending_final,
            "expected_actor": model.next_actor(),
            "hand_end_observed": lifecycle_closed,
            "hand_end_allowed": hand_end_allowed,
            "showdown_observed": bool(showdown_participants_final),
            "showdown_allowed": bool(hand_end_allowed),
            "canonical_lifecycle_status": (
                "VALIDATED"
                if hand_end_allowed
                else "BLOCKED_REQUIRED_ACTION"
            ),
        }
        report["final_state"] = model.public()
        fixpoint_rows = list(report["reconstruction_fixpoint_trace"])
        derived_by_iteration: dict[str, int] = {}
        for row in fixpoint_rows:
            if not row.get("derived_action") or not row.get("progress_made"):
                continue
            key = str(int(row.get("iteration_index") or 0))
            derived_by_iteration[key] = int(
                derived_by_iteration.get(key, 0)
            ) + 1
        stop_counts: dict[str, int] = {}
        for row in fixpoint_rows:
            reason = str(row.get("stop_reason") or "")
            if reason:
                stop_counts[reason] = int(stop_counts.get(reason, 0)) + 1
        report["reconstruction_fixpoint_summary"] = {
            "iteration_count": len(fixpoint_rows),
            "run_count": len(
                {
                    int(row.get("fixpoint_run_index") or 0)
                    for row in fixpoint_rows
                }
            ),
            "max_iteration": max(
                (int(row.get("iteration_index") or 0) for row in fixpoint_rows),
                default=0,
            ),
            "derived_by_iteration": derived_by_iteration,
            "derived_on_iteration_2_plus": sum(
                count
                for iteration, count in derived_by_iteration.items()
                if int(iteration) >= 2
            ),
            "slots_resolved_after_previous_derived": sum(
                bool(row.get("derived_action"))
                and bool(row.get("progress_made"))
                and int(row.get("iteration_index") or 0) >= 2
                for row in fixpoint_rows
            ),
            "stop_reasons": stop_counts,
            "no_progress_stops": int(
                stop_counts.get("NO_PROGRESS", 0)
            ),
            "iteration_limit_stops": int(
                stop_counts.get("ITERATION_LIMIT", 0)
            ),
        }
        chip_math_audits = [
            dict(audit)
            for resolution in report["consequence_resolutions"]
            if isinstance(resolution, Mapping)
            for audit in resolution.get("math_candidate_audits") or []
            if isinstance(audit, Mapping)
        ]
        chip_math_status_counts = Counter(
            str(
                audit.get("candidate_math_status")
                or audit.get("status")
                or "UNCLASSIFIED"
            )
            for audit in chip_math_audits
        )
        chip_math_reason_counts = Counter(
            str(reason)
            for audit in chip_math_audits
            for reason in audit.get("reason_codes") or []
        )
        report["chip_math_constraint_summary"] = {
            "candidate_evaluation_count": len(chip_math_audits),
            "status_counts": dict(sorted(chip_math_status_counts.items())),
            "reason_counts": dict(sorted(chip_math_reason_counts.items())),
            "unique_math_survivors": int(
                chip_math_reason_counts.get("MATH_UNIQUE_SURVIVOR", 0)
            ),
            "unsafe_constraints": int(
                chip_math_reason_counts.get("MATH_CONSTRAINT_UNSAFE", 0)
            ),
            "math_state_overwrite_count": sum(
                bool(audit.get("math_state_overwritten"))
                for audit in chip_math_audits
            ),
            "candidate_audits": chip_math_audits,
        }
        self._publish(hand, report)
        return report

    @staticmethod
    def _source_action_candidates(
        hand: Mapping[str, Any],
        *,
        include_passive: bool = False,
        include_unanchored_derived: bool = False,
    ) -> list[dict[str, Any]]:
        monetary_types = {
            "calls",
            "calls_all_in",
            "bets",
            "raises",
            "raises_to",
            "raises_to_all_in",
        }
        passive_types = {"folds", "checks"}
        accepted_types = monetary_types | (passive_types if include_passive else set())
        source_rows: list[
            tuple[Mapping[str, Any], str | None, int | None]
        ] = []
        canonical_positions: dict[str, tuple[str, int]] = {}
        for street in STREETS:
            for position, event in enumerate(
                hand.get(f"{street}_events") or []
            ):
                if not isinstance(event, Mapping):
                    continue
                source = dict(event.get("source") or {})
                identity = str(
                    event.get("action_occurrence_id")
                    or event.get("occurrence_id")
                    or source.get("action_occurrence_id")
                    or source.get("occurrence_id")
                    or source.get("event_id")
                    or ""
                )
                if identity:
                    canonical_positions.setdefault(
                        identity, (street, int(position))
                    )
        internal = hand.get("_internal") or {}
        if isinstance(internal, Mapping):
            source_rows.extend(
                (event, None, None)
                for event in internal.get("all_events") or []
                if isinstance(event, Mapping)
            )
        for street in STREETS:
            source_rows.extend(
                (event, street, int(position))
                for position, event in enumerate(
                    hand.get(f"{street}_events") or []
                )
                if isinstance(event, Mapping)
            )
        # A legacy street-local legality pass may reject an observation from
        # its own canonical stream, but that must not destroy the raw,
        # actor-bound occurrence.  PRIMARY can bind it to a later physical
        # board interval and re-run order, pot and NLHE legality from scratch.
        preflop_legality = hand.get("preflop_legality")
        if isinstance(preflop_legality, Mapping):
            for diagnostic in preflop_legality.get("diagnostics") or []:
                if not isinstance(diagnostic, Mapping):
                    continue
                original = diagnostic.get("original_event")
                if (
                    str(diagnostic.get("status") or "").upper() != "REJECTED"
                    or not isinstance(original, Mapping)
                ):
                    continue
                recovered = deepcopy(dict(original))
                recovered_source = dict(recovered.get("source") or {})
                recovered_source.update(
                    {
                        "legacy_preflop_rejection_reason": str(
                            diagnostic.get("reason") or ""
                        )
                        or None,
                        "recovered_for_primary_reconciliation": True,
                    }
                )
                recovered["source"] = recovered_source
                source_rows.append((recovered, "preflop", None))

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source_order, (
            event,
            fallback_street,
            canonical_position,
        ) in enumerate(source_rows):
            event_type = str(event.get("event_type") or "").strip().lower()
            actor = str(event.get("actor") or "").strip()
            amount = _safe_int(event.get("amount"))
            street = str(event.get("street") or fallback_street or "").strip().lower()
            if event_type in passive_types:
                amount = 0
            if (
                event_type not in accepted_types
                or not actor
                or amount is None
                or (event_type in monetary_types and amount <= 0)
                or street not in STREETS
            ):
                continue
            source = dict(event.get("source") or {})
            frame = _safe_int(
                source.get("source_frame_index")
                if source.get("source_frame_index") is not None
                else event.get("_source_frame_index")
            )
            merge_pos = _safe_int(
                source.get("merge_frame_pos")
                if source.get("merge_frame_pos") is not None
                else event.get("_merge_frame_pos")
            )
            candidate_id = str(
                event.get("action_occurrence_id")
                or event.get("occurrence_id")
                or source.get("action_occurrence_id")
                or source.get("occurrence_id")
                or source.get("event_id")
                or source.get("event_index")
                or (
                    f"canonical:{street}:{canonical_position}:"
                    f"{actor}:{event_type}:{amount}"
                )
            )
            canonical_identity = canonical_positions.get(candidate_id)
            if canonical_position is None and canonical_identity is not None:
                canonical_street, canonical_position = canonical_identity
                if not fallback_street:
                    fallback_street = canonical_street
            unanchored_derived = bool(
                frame is None
                and merge_pos is None
                and include_unanchored_derived
                and canonical_position is not None
                and event_type in passive_types
                and bool(event.get("inferred") or event.get("inferred_reason"))
                and str(event.get("legality_status") or "ACCEPTED").upper()
                == "ACCEPTED"
            )
            if frame is None and merge_pos is None and not unanchored_derived:
                continue
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            out.append(
                {
                    "candidate_id": candidate_id,
                    "event_type": event_type,
                    "actor": actor,
                    "actor_seat": _safe_int(event.get("actor_seat")),
                    "amount": int(amount),
                    "status_flag": str(event.get("status_flag") or "") or None,
                    "source_street": street,
                    "event_source_frame": frame,
                    "event_source_merge_pos": merge_pos,
                    "canonical_street_position": canonical_position,
                    "canonical_unanchored": unanchored_derived,
                    "authoritative_epoch_id": str(
                        event.get("authoritative_epoch_id")
                        or source.get("authoritative_epoch_id")
                        or ""
                    )
                    or None,
                    "source_order": {
                        "stream_position": int(source_order),
                        "source_frame_index": frame,
                        "merge_frame_pos": merge_pos,
                        "merge_event_pos": _safe_int(source.get("merge_event_pos")),
                        "event_index": _safe_int(source.get("event_index")),
                    },
                    "source": {
                        **source,
                        "event_type": event_type,
                        "amount": int(amount),
                        "raw_line": event.get("raw_line") or event.get("raw_ocr"),
                        "action_occurrence_id": event.get("action_occurrence_id"),
                        "canonical_unanchored": unanchored_derived,
                        "canonical_inferred_reason": event.get(
                            "inferred_reason"
                        ),
                    },
                }
            )
        return sorted(out, key=PrimaryBettingReconstructor._source_action_order_key)

    @staticmethod
    def _source_action_order_key(action: Mapping[str, Any]) -> tuple[int, ...]:
        order = dict(action.get("source_order") or {})

        def value(key: str) -> int:
            parsed = _safe_int(order.get(key))
            return int(parsed) if parsed is not None else 10**12

        canonical_position = _safe_int(
            action.get("canonical_street_position")
        )
        street = str(action.get("source_street") or "").lower()
        street_index = STREETS.index(street) if street in STREETS else len(STREETS)
        if canonical_position is not None:
            return (
                street_index,
                0,
                int(canonical_position),
                value("merge_event_pos"),
                value("event_index"),
                value("stream_position"),
            )
        return (
            street_index,
            1,
            value("merge_frame_pos"),
            value("source_frame_index"),
            value("merge_event_pos"),
            value("event_index"),
            value("stream_position"),
        )

    @staticmethod
    def _source_actions_for_row(
        source_actions: Sequence[Mapping[str, Any]],
        row: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        row_frame = _safe_int(row.get("source_frame_index"))
        row_merge = _safe_int(row.get("merge_frame_pos"))
        return sorted([
            dict(action)
            for action in source_actions
            if (
                row_frame is not None
                and _safe_int(action.get("event_source_frame")) == row_frame
            )
            or (
                row_merge is not None
                and _safe_int(action.get("event_source_merge_pos")) == row_merge
            )
        ], key=PrimaryBettingReconstructor._source_action_order_key)

    @staticmethod
    def _physically_rebind_source_actions(
        actions: Sequence[Mapping[str, Any]],
        *,
        current_street: str,
        current_street_start_frame: int | None,
        row: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Bind same-frame source lines to the physical betting street.

        The scrollable PokerDom log can retain an old logical street label long
        after the board has advanced.  Rebinding is permitted only inside the
        physically observed street interval; rules order and exact TOP still
        gate admission downstream.
        """

        row_frame = _safe_int(row.get("source_frame_index"))
        rebound: list[dict[str, Any]] = []
        for source_action in actions:
            action = dict(source_action)
            frame = _safe_int(action.get("event_source_frame"))
            declared = str(action.get("source_street") or "").strip().lower()
            physically_inside = bool(
                row_frame is not None
                and frame is not None
                and int(frame) == int(row_frame)
                and current_street_start_frame is not None
                and int(frame) > int(current_street_start_frame)
            )
            if declared != current_street and physically_inside:
                action["source_street_rebound_from"] = declared
                action["source_street"] = current_street
                action["source"] = {
                    **dict(action.get("source") or {}),
                    "observed_source_street": declared,
                    "logical_street_rebound_from": declared,
                    "logical_street_rebound_to": current_street,
                    "logical_street_binding_source": (
                        "AUTHORITATIVE_CURRENT_BETTING_ROUND"
                    ),
                    "physical_street_interval_rebound": True,
                }
            rebound.append(action)
        return sorted(
            rebound,
            key=PrimaryBettingReconstructor._source_action_order_key,
        )

    @classmethod
    def _reconcile_source_action_batch(
        cls,
        actions: Sequence[Mapping[str, Any]],
        *,
        model: BettingRound,
        player_to_seat: Mapping[str, int],
        current_street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        unattributed_ante: int,
        consumed_source_candidates: set[str],
        authoritative_epoch_id: str,
        interval_start_frame: int | None,
        _preserve_input_order: bool = False,
        _try_same_checkpoint_reorder: bool = True,
        _require_round_closed: bool = False,
        _allow_single_action: bool = False,
    ) -> dict[str, Any] | None:
        """Validate an ordered N-action source batch at one visual checkpoint."""

        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        source_sequence = (
            list(actions)
            if _preserve_input_order
            else sorted(actions, key=cls._source_action_order_key)
        )
        for raw in source_sequence:
            action = dict(raw)
            candidate_id = str(action.get("candidate_id") or "").strip()
            if not candidate_id or candidate_id in seen:
                continue
            seen.add(candidate_id)
            if candidate_id in consumed_source_candidates:
                continue
            ordered.append(action)
        if len(ordered) < (1 if _allow_single_action else 2):
            return None

        row_frame = _safe_int(row.get("source_frame_index"))
        row_merge = _safe_int(row.get("merge_frame_pos"))
        ids = [str(action["candidate_id"]) for action in ordered]
        batch_digest = hashlib.sha256("|".join(ids).encode("utf-8")).hexdigest()[:20]
        diagnostic: dict[str, Any] = {
            "batch_id": f"source-batch:{batch_digest}",
            "interval_start_frame": interval_start_frame,
            "interval_end_frame": row_frame,
            "source_event_ids": ids,
            "source_order": [dict(action.get("source_order") or {}) for action in ordered],
            "initial_target": int(model.current_target),
            "initial_contributions": {
                actor: int(player.street_contribution)
                for actor, player in model.players.items()
            },
            "events": [],
            "predicted_final_top": None,
            "observed_final_top": _safe_int(row.get("pot_top_observed_chips")),
            "batch_status": "UNRESOLVED",
            "rejection_reason": None,
        }
        prior_frames = [
            _safe_int(action.get("event_source_frame")) for action in ordered
        ]
        known_frames = [frame for frame in prior_frames if frame is not None]
        if known_frames and diagnostic["interval_start_frame"] is None:
            diagnostic["interval_start_frame"] = min(known_frames)

        source_streets = {
            str(action.get("source_street") or "").strip().lower()
            for action in ordered
        }
        if source_streets != {current_street}:
            diagnostic.update({
                "batch_status": "UNRESOLVED",
                "rejection_reason": "cross_street_source_batch",
            })
            return {"candidates": [], "diagnostic": diagnostic}
        if authoritative_epoch_id and any(
            str(action.get("authoritative_epoch_id") or "")
            not in {"", authoritative_epoch_id}
            for action in ordered
        ):
            diagnostic.update({
                "batch_status": "UNRESOLVED",
                "rejection_reason": "cross_epoch_source_batch",
            })
            return {"candidates": [], "diagnostic": diagnostic}

        temporary = deepcopy(model)
        candidates: list[PendingActionCandidate] = []
        rejection_reason: str | None = None
        for action in ordered:
            actor = str(action.get("actor") or "").strip()
            actor_seat = player_to_seat.get(actor)
            amount = _safe_int(action.get("amount"))
            event_type = str(action.get("event_type") or "").strip().lower()
            source_all_in = bool(
                str(action.get("status_flag") or "").strip().lower() == "all_in"
                or event_type.endswith("_all_in")
            )
            expected = temporary.next_actor()
            target_before = int(temporary.current_target)
            player = temporary.players.get(actor)
            contribution_before = (
                int(player.street_contribution) if player is not None else None
            )
            owed_before = (
                max(0, target_before - int(contribution_before))
                if contribution_before is not None else None
            )
            temporary_pot_before = sum(
                int(state.total_hand_contribution)
                for state in temporary.players.values()
            ) + max(0, int(unattributed_ante))
            event_diagnostic = {
                "source_event_id": str(action.get("candidate_id") or ""),
                "actor": actor or None,
                "action": event_type or None,
                "amount": amount,
                "target_before": target_before,
                "target_after": target_before,
                "contribution_before": contribution_before,
                "owed_before": owed_before,
                "legality": "UNRESOLVED",
                "temporary_pot_before": temporary_pot_before,
                "temporary_pot_after": temporary_pot_before,
            }
            diagnostic["events"].append(event_diagnostic)
            if (
                not actor
                or actor_seat is None
                or player is None
                or amount is None
                or (
                    event_type not in {"folds", "checks"}
                    and amount <= 0
                )
            ):
                rejection_reason = "unresolved_source_action_fields"
                break
            if expected != actor:
                rejection_reason = "source_actor_order_conflict"
                event_diagnostic["legality"] = "CONTRADICTED"
                break

            if event_type == "folds":
                semantic = SemanticType.FOLD
                incremental = 0
                total = int(contribution_before)
                amount_for_model = None
            elif event_type == "checks":
                if owed_before is None or owed_before != 0:
                    rejection_reason = "illegal_source_check_state"
                    event_diagnostic["legality"] = "CONTRADICTED"
                    break
                semantic = SemanticType.CHECK
                incremental = 0
                total = int(contribution_before)
                amount_for_model = None
            elif event_type in {"calls", "calls_all_in"}:
                short_all_in_call = bool(
                    source_all_in
                    and player.stack_remaining is not None
                    and int(amount) == int(player.stack_remaining)
                    and owed_before is not None
                    and 0 < int(amount) <= int(owed_before)
                )
                if (
                    owed_before is None
                    or owed_before <= 0
                    or (amount != owed_before and not short_all_in_call)
                ):
                    rejection_reason = "illegal_source_call_amount"
                    event_diagnostic["legality"] = "CONTRADICTED"
                    break
                semantic = (
                    SemanticType.CALL_ALL_IN if source_all_in else SemanticType.CALL
                )
                incremental = int(amount)
                total = int(contribution_before + incremental)
                amount_for_model = incremental
            elif event_type == "bets":
                if target_before != 0 or contribution_before != 0:
                    rejection_reason = "illegal_source_bet_state"
                    event_diagnostic["legality"] = "CONTRADICTED"
                    break
                semantic = (
                    SemanticType.BET_ALL_IN if source_all_in else SemanticType.BET
                )
                incremental = int(amount)
                total = int(amount)
                amount_for_model = incremental
            elif event_type in {"raises", "raises_to", "raises_to_all_in"}:
                if amount <= target_before or amount <= int(contribution_before):
                    rejection_reason = "illegal_source_raise_target"
                    event_diagnostic["legality"] = "CONTRADICTED"
                    break
                semantic = (
                    SemanticType.RAISE_TO_ALL_IN
                    if source_all_in else SemanticType.RAISE_TO
                )
                total = int(amount)
                incremental = int(total - int(contribution_before))
                amount_for_model = total
            else:
                rejection_reason = "unsupported_source_batch_action"
                break

            applied = temporary.apply(semantic, actor, amount_for_model)
            if applied.status is not ValidationStatus.SUPPORTED:
                rejection_reason = "source_action_rules_not_supported"
                event_diagnostic["legality"] = applied.status.value
                event_diagnostic["contradictions"] = list(applied.contradictions)
                event_diagnostic["unresolved"] = list(applied.unresolved)
                break
            predicted_after = sum(
                int(state.total_hand_contribution)
                for state in temporary.players.values()
            ) + max(0, int(unattributed_ante))
            event_diagnostic.update({
                "target_after": int(temporary.current_target),
                "legality": applied.status.value,
                "temporary_pot_after": predicted_after,
            })
            candidates.append(PendingActionCandidate(
                actor=actor,
                actor_seat=int(actor_seat),
                candidate_id=str(action.get("candidate_id") or ""),
                source_street=current_street,
                semantic_type=semantic,
                event_type=event_type,
                incremental_amount=incremental,
                total_street_contribution=total,
                previous_street_contribution=int(contribution_before),
                current_bet_before=target_before,
                event_source_frame=_safe_int(action.get("event_source_frame")),
                event_source_merge_pos=_safe_int(action.get("event_source_merge_pos")),
                event_source_timestamp=row_time,
                source=dict(action.get("source") or {}),
                top_live_pot_chips=0,
                expected_total_pot=predicted_after,
            ))

        predicted_final = sum(
            int(state.total_hand_contribution)
            for state in temporary.players.values()
        ) + max(0, int(unattributed_ante))
        diagnostic["predicted_final_top"] = int(predicted_final)
        if rejection_reason is not None:
            checkpoints = {
                (
                    _safe_int(action.get("event_source_frame")),
                    _safe_int(action.get("event_source_merge_pos")),
                )
                for action in ordered
            }
            if (
                rejection_reason == "source_actor_order_conflict"
                and _try_same_checkpoint_reorder
                and len(checkpoints) == 1
                and 2 <= len(ordered) <= 6
            ):
                validated_orders: list[dict[str, Any]] = []
                original_ids = tuple(ids)
                for alternative in permutations(ordered):
                    if tuple(
                        str(action.get("candidate_id") or "")
                        for action in alternative
                    ) == original_ids:
                        continue
                    result = cls._reconcile_source_action_batch(
                        alternative,
                        model=model,
                        player_to_seat=player_to_seat,
                        current_street=current_street,
                        row=row,
                        row_time=row_time,
                        unattributed_ante=unattributed_ante,
                        consumed_source_candidates=consumed_source_candidates,
                        authoritative_epoch_id=authoritative_epoch_id,
                        interval_start_frame=interval_start_frame,
                        _preserve_input_order=True,
                        _try_same_checkpoint_reorder=False,
                        _require_round_closed=_require_round_closed,
                        _allow_single_action=_allow_single_action,
                    )
                    if (
                        result is not None
                        and str(
                            (result.get("diagnostic") or {}).get("batch_status")
                            or ""
                        ).upper()
                        == "VALIDATED"
                    ):
                        validated_orders.append(result)
                if len(validated_orders) == 1:
                    resolved = validated_orders[0]
                    resolved_diagnostic = resolved["diagnostic"]
                    resolved_diagnostic.update(
                        {
                            "source_order_reconciled": True,
                            "source_order_resolution": (
                                "UNIQUE_LEGAL_ORDER_AT_SAME_VISUAL_CHECKPOINT"
                            ),
                            "original_visual_source_event_ids": list(ids),
                        }
                    )
                    return resolved
                if len(validated_orders) > 1:
                    diagnostic.update(
                        {
                            "batch_status": "UNRESOLVED",
                            "rejection_reason": "ambiguous_same_checkpoint_order",
                            "valid_source_order_count": len(validated_orders),
                        }
                    )
                    return {"candidates": [], "diagnostic": diagnostic}
            unresolved_rules_application = any(
                str(event.get("legality") or "").upper()
                == ValidationStatus.UNRESOLVED.value
                for event in diagnostic["events"]
            )
            diagnostic.update({
                "batch_status": (
                    "PARTIAL_UNRESOLVED"
                    if candidates
                    else "UNRESOLVED"
                    if unresolved_rules_application
                    else "CONTRADICTED"
                ),
                "rejection_reason": rejection_reason,
            })
            return {"candidates": candidates, "diagnostic": diagnostic}

        diagnostic["round_closed_after_batch"] = bool(temporary.closed)
        diagnostic["pending_responders_after_batch"] = sorted(
            temporary.pending_responders & temporary.eligible_players
        )
        if _require_round_closed and not temporary.closed:
            diagnostic["rejection_reason"] = "source_batch_does_not_close_round"
            return {"candidates": candidates, "diagnostic": diagnostic}

        top = _safe_int(row.get("pot_top_observed_chips"))
        top_visible = bool(
            str(row.get("pot_top_status") or "").upper() == "VISIBLE"
            and top is not None
            and _numeric_grouping_valid(row.get("pot_top_raw_text"))
        )
        if not top_visible:
            diagnostic["rejection_reason"] = "final_top_checkpoint_unavailable"
            return {"candidates": candidates, "diagnostic": diagnostic}
        if int(top) != int(predicted_final):
            diagnostic.update({
                "batch_status": "CONTRADICTED",
                "rejection_reason": "final_top_checkpoint_mismatch",
            })
            return {"candidates": candidates, "diagnostic": diagnostic}
        for candidate in candidates:
            candidate.top_live_pot_chips = int(top)
            candidate.expected_total_pot = int(predicted_final)
        diagnostic["batch_status"] = "VALIDATED"
        return {"candidates": candidates, "diagnostic": diagnostic}

    @classmethod
    def _reconcile_transition_source_suffix(
        cls,
        actions: Sequence[Mapping[str, Any]],
        *,
        model: BettingRound,
        player_to_seat: Mapping[str, int],
        current_street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        unattributed_ante: int,
        consumed_source_candidates: set[str],
        authoritative_epoch_id: str,
        interval_start_frame: int | None,
        current_street_start_frame: int | None = None,
        passive_survival_actors: set[str] | None = None,
        allow_terminal_fold_only: bool = False,
    ) -> dict[str, Any] | None:
        """Validate an unresolved source suffix against a physical transition.

        Passive source lines can bridge the formal actor order.  A passive-only
        check sequence additionally requires later survival evidence for every
        actor; a passive-only fold sequence is reserved for a terminal exact
        uncalled-return proof.  Exact final pot and a closed BettingRound are
        always required.
        """

        expected = model.next_actor()
        row_frame = _safe_int(row.get("source_frame_index"))
        if not expected or row_frame is None:
            return None
        bounded: list[dict[str, Any]] = []
        for source_action in actions:
            action = dict(source_action)
            frame = _safe_int(action.get("event_source_frame"))
            canonical_unanchored = bool(action.get("canonical_unanchored"))
            if (
                str(action.get("candidate_id") or "")
                in consumed_source_candidates
                or (frame is None and not canonical_unanchored)
                or (frame is not None and int(frame) > int(row_frame))
                or (
                    frame is not None
                    and
                    current_street_start_frame is not None
                    and int(frame) <= int(current_street_start_frame)
                )
            ):
                continue
            declared_street = str(
                action.get("source_street") or ""
            ).strip().lower()
            physically_inside_street = bool(
                current_street_start_frame is not None
                and frame is not None
                and int(frame) > int(current_street_start_frame)
            )
            if declared_street != current_street and not physically_inside_street:
                continue
            if declared_street != current_street:
                action["source_street_rebound_from"] = declared_street
                action["source_street"] = current_street
                action["source"] = {
                    **dict(action.get("source") or {}),
                    "declared_source_street": declared_street,
                    "physical_source_street": current_street,
                    "street_binding_reason": (
                        "after_authoritative_physical_street_transition"
                    ),
                }
            bounded.append(action)
        bounded.sort(key=cls._source_action_order_key)
        # Persistent chat rows can be re-read after a scroll or OCR spelling
        # change.  Do not discard repeated semantics before actor-order
        # simulation: the first observed copy may be inserted ahead of the
        # preceding actor while a later copy is physically order-compatible.
        # Equivalent validated sequences are collapsed below, after fresh
        # NLHE legality and exact-pot checks have run.
        attempts: list[dict[str, Any]] = []
        validated: list[dict[str, Any]] = []
        source_sequences: list[list[dict[str, Any]]] = []
        survival_actors = set(passive_survival_actors or set())

        def passive_sequence_admissible(
            sequence: Sequence[Mapping[str, Any]],
        ) -> bool:
            event_types = {
                str(candidate.get("event_type") or "").strip().lower()
                for candidate in sequence
            }
            actors = {
                str(candidate.get("actor") or "").strip()
                for candidate in sequence
            }
            if event_types == {"checks"}:
                return bool(actors and actors <= survival_actors)
            if allow_terminal_fold_only and event_types == {"folds"}:
                return True
            return False

        if len(bounded) <= 10:
            for size in range(1, len(bounded) + 1):
                for indexes in combinations(range(len(bounded)), size):
                    sequence = [bounded[index] for index in indexes]
                    if str(sequence[0].get("actor") or "").strip() != expected:
                        continue
                    if not any(
                        int(_safe_int(candidate.get("amount")) or 0) > 0
                        for candidate in sequence
                    ) and not passive_sequence_admissible(sequence):
                        continue
                    source_sequences.append(sequence)
        else:
            for index, action in enumerate(bounded):
                if str(action.get("actor") or "").strip() != expected:
                    continue
                sequence = bounded[index:]
                if any(
                    int(_safe_int(candidate.get("amount")) or 0) > 0
                    for candidate in sequence
                ) or passive_sequence_admissible(sequence):
                    source_sequences.append(sequence)

        for suffix in source_sequences:
            result = cls._reconcile_source_action_batch(
                suffix,
                model=model,
                player_to_seat=player_to_seat,
                current_street=current_street,
                row=row,
                row_time=row_time,
                unattributed_ante=unattributed_ante,
                consumed_source_candidates=consumed_source_candidates,
                authoritative_epoch_id=authoritative_epoch_id,
                interval_start_frame=interval_start_frame,
                _require_round_closed=True,
                _allow_single_action=(
                    allow_terminal_fold_only and len(suffix) == 1
                ),
            )
            if result is None:
                continue
            diagnostic = dict(result.get("diagnostic") or {})
            diagnostic["binding_scope"] = "physical_transition_source_suffix"
            result["diagnostic"] = diagnostic
            attempts.append(result)
            if str(diagnostic.get("batch_status") or "").upper() == "VALIDATED":
                validated.append(result)

        unique_validated: dict[
            tuple[tuple[str, str, int, int], ...], dict[str, Any]
        ] = {}
        equivalent_source_sequences: dict[
            tuple[tuple[str, str, int, int], ...], list[tuple[str, ...]]
        ] = {}
        for result in validated:
            key = tuple(
                (
                    str(candidate.actor),
                    str(candidate.semantic_type.value),
                    int(candidate.incremental_amount),
                    int(candidate.total_street_contribution),
                )
                for candidate in result.get("candidates") or []
            )
            source_key = tuple(
                str(candidate.candidate_id)
                for candidate in result.get("candidates") or []
            )
            equivalent_source_sequences.setdefault(key, []).append(source_key)
            # combinations() is deterministic and source ordered, so the
            # first proof is the earliest complete physical proof.
            unique_validated.setdefault(key, result)
        if len(unique_validated) == 1:
            semantic_key, resolved = next(iter(unique_validated.items()))
            equivalent_sequences = equivalent_source_sequences.get(
                semantic_key, []
            )
            if len(equivalent_sequences) > 1:
                resolved["diagnostic"].update(
                    {
                        "equivalent_source_sequence_count": len(
                            equivalent_sequences
                        ),
                        "equivalent_source_event_ids": [
                            list(source_ids)
                            for source_ids in equivalent_sequences
                        ],
                        "equivalent_source_resolution": (
                            "SAME_SEMANTIC_SEQUENCE_AFTER_RULES_AND_EXACT_POT"
                        ),
                    }
                )
            used_ids = {
                str(candidate.candidate_id)
                for candidate in resolved.get("candidates") or []
            }
            excluded_ids = [
                str(action.get("candidate_id") or "")
                for action in bounded
                if str(action.get("candidate_id") or "") not in used_ids
            ]
            if excluded_ids:
                resolved["diagnostic"].update(
                    {
                        "source_noise_event_ids_excluded": excluded_ids,
                        "source_noise_resolution": (
                            "UNIQUE_RULES_AND_EXACT_POT_VALIDATED_SUBSEQUENCE"
                        ),
                    }
                )
            used_candidates = list(resolved.get("candidates") or [])
            if used_candidates and not any(
                int(candidate.incremental_amount) > 0
                for candidate in used_candidates
            ):
                resolved["diagnostic"].update(
                    {
                        "passive_source_sequence_validated": True,
                        "passive_source_survival_actors": sorted(
                            survival_actors
                        ),
                        "terminal_fold_only_validated": bool(
                            allow_terminal_fold_only
                        ),
                    }
                )
            return resolved
        if len(unique_validated) > 1:
            return {
                "candidates": [],
                "diagnostic": {
                    "batch_id": "transition-source-suffix:ambiguous",
                    "batch_status": "UNRESOLVED",
                    "binding_scope": "physical_transition_source_suffix",
                    "rejection_reason": "ambiguous_valid_transition_source_suffix",
                    "valid_suffix_count": len(unique_validated),
                    "valid_source_event_ids": [
                        [
                            str(candidate.candidate_id)
                            for candidate in result.get("candidates") or []
                        ]
                        for _, result in sorted(unique_validated.items())
                    ],
                },
            }
        if attempts:
            # Keep the most advanced failed attempt as a bounded diagnostic;
            # no source action is emitted from it.
            return attempts[-1]
        return None

    @staticmethod
    def _source_batch_commit_decision(
        batch: Mapping[str, Any],
    ) -> tuple[list[PendingActionCandidate], bool]:
        """Return the transactionally committable source-action prefix.

        ``_reconcile_source_action_batch`` simulates on a clone.  Therefore
        every returned candidate before a late failure is already actor-ordered
        and rules-legal.  A late conflicting observation must remain in the
        diagnostic, but it must not roll that proven prefix back.  Pot
        checkpoint mismatches and genuinely ambiguous batches are deliberately
        excluded from this gate.
        """

        diagnostic = dict(batch.get("diagnostic") or {})
        status = str(diagnostic.get("batch_status") or "").upper()
        candidates = [
            candidate
            for candidate in batch.get("candidates") or []
            if isinstance(candidate, PendingActionCandidate)
        ]
        complete = status == "VALIDATED"
        if not complete and status != "PARTIAL_UNRESOLVED":
            return [], False
        if not candidates:
            return [], complete
        if not complete and candidates[-1].semantic_type in {
            SemanticType.BET,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO,
            SemanticType.RAISE_TO_ALL_IN,
        }:
            # Aggression and its first required response form one proof
            # boundary.  Do not publish an isolated raise/bet merely because
            # the later responder is absent.
            return [], False
        if not complete:
            diagnostic.update(
                {
                    "legal_prefix_committed": True,
                    "legal_prefix_action_count": len(candidates),
                    "legal_prefix_source_event_ids": [
                        candidate.candidate_id for candidate in candidates
                    ],
                    "legal_prefix_boundary": "BEFORE_LATE_CONFLICT",
                }
            )
            if isinstance(batch, MutableMapping):
                batch["diagnostic"] = diagnostic
        return candidates, complete

    @staticmethod
    def _emit_source_batch_action(
        *,
        model: BettingRound,
        candidate: PendingActionCandidate,
        row: Mapping[str, Any],
        row_time: float | None,
        row_stack_evidence: Mapping[int, Mapping[str, Any]],
        batch_id: str,
        batch_index: int,
        batch_size: int,
        predicted_final_top: int | None,
        observed_final_top: int | None,
    ) -> dict[str, Any]:
        amount_for_model = (
            candidate.total_street_contribution
            if candidate.semantic_type in {
                SemanticType.RAISE_TO,
                SemanticType.RAISE_TO_ALL_IN,
            }
            else None
            if candidate.semantic_type in {
                SemanticType.FOLD,
                SemanticType.CHECK,
            }
            else candidate.incremental_amount
        )
        candidate_model = deepcopy(model)
        applied = candidate_model.apply(
            candidate.semantic_type,
            candidate.actor,
            int(amount_for_model) if amount_for_model is not None else None,
        )
        if applied.status is not ValidationStatus.SUPPORTED:
            raise AssertionError(
                "validated source-batch action was not SUPPORTED by BettingRound"
            )
        model.__dict__.clear()
        model.__dict__.update(candidate_model.__dict__)
        stack = dict(row_stack_evidence.get(candidate.actor_seat) or {})
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_ACCEPTED",
            "provenance_status": ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
            "derivation_category": "DERIVED_EXISTING_SLOT",
            "street": candidate.source_street,
            "event_type": _event_type(candidate.semantic_type),
            "semantic_action": candidate.semantic_type.value,
            "actor": candidate.actor,
            "actor_seat": candidate.actor_seat,
            "expected_actor": candidate.actor,
            "expected_actor_seat": candidate.actor_seat,
            "timestamp_sec": candidate.event_source_timestamp,
            "source_frame_index": candidate.event_source_frame,
            "merge_frame_pos": candidate.event_source_merge_pos,
            "event_source_frame": candidate.event_source_frame,
            "confirmation_frame": _safe_int(row.get("source_frame_index")),
            "source_street": candidate.source_street,
            "confirmation_street": candidate.source_street,
            "bound_street": candidate.source_street,
            "cross_transition_confirmation": False,
            "binding_reason": "ordered_source_batch_final_checkpoint",
            "source_action_evidence": dict(candidate.source),
            "source_action_batch_id": batch_id,
            "source_action_batch_index": int(batch_index),
            "source_action_batch_size": int(batch_size),
            "predicted_final_top": predicted_final_top,
            "observed_final_top": observed_final_top,
            "sizing_raw_text": None,
            "sizing_candidate": None,
            "raw_sizing_ocr": None,
            "sizing_used_candidate": None,
            "sizing_confidence": 0.0,
            "sizing_status": "UNAVAILABLE_OR_BATCHED",
            "chat_numeric_hint": (
                candidate.total_street_contribution
                if candidate.incremental_amount > 0
                else None
            ),
            "chat_numeric_status": (
                "CONFIRMED" if candidate.incremental_amount > 0 else "NOT_APPLICABLE"
            ),
            "stack_before": _safe_int(stack.get("before")),
            "stack_after": _safe_int(stack.get("after")),
            "stack_delta": _safe_int(stack.get("delta")),
            "stack_confidence": _safe_float(stack.get("confidence")),
            "center_collected_pot_chips": _safe_int(
                row.get("pot_center_observed_chips")
            ),
            "top_live_pot_chips": observed_final_top,
            "other_outstanding_bets_chips": None,
            "pot_derived_outstanding": None,
            "previous_street_contribution": candidate.previous_street_contribution,
            "current_bet_before": candidate.current_bet_before,
            "incremental_amount": candidate.incremental_amount,
            "total_street_contribution": candidate.total_street_contribution,
            "raise_to": (
                candidate.total_street_contribution
                if candidate.semantic_type in {
                    SemanticType.RAISE_TO,
                    SemanticType.RAISE_TO_ALL_IN,
                }
                else None
            ),
            "all_in": candidate.semantic_type in {
                SemanticType.CALL_ALL_IN,
                SemanticType.BET_ALL_IN,
                SemanticType.RAISE_TO_ALL_IN,
            },
            "status": "SUPPORTED",
            "reason_codes": ["SOURCE_BATCH_CONFIRMED_BY_FINAL_POT_CHECKPOINT"],
            "candidate_actions_before": [candidate.semantic_type.value],
            "rejected_candidates": [],
            "surviving_candidate": candidate.semantic_type.value,
            "final_resolved_action": candidate.semantic_type.value,
            "subsequent_event_used_as_evidence": {
                "type": "FINAL_TOP_POT_CHECKPOINT",
                "predicted": predicted_final_top,
                "observed": observed_final_top,
            },
            "evidence_source": "ordered_source_batch+final_top",
            "chat_hint": {
                "role": "secondary_source_candidate",
                "status": "CONFIRMATION",
                "event_type": candidate.event_type,
                "amount": _safe_int(candidate.source.get("amount")),
                "source": dict(candidate.source),
            },
            "contradictions": list(applied.contradictions),
            "poker_math": applied.to_dict(),
            "confirmation_timestamp_sec": row_time,
        }

    @classmethod
    def _reachable_source_candidate(
        cls,
        action: Mapping[str, Any],
        *,
        model: BettingRound,
        player_to_seat: Mapping[str, int],
        current_street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        unattributed_ante: int,
    ) -> PendingActionCandidate | None:
        actor = str(action.get("actor") or "").strip()
        actor_seat = player_to_seat.get(actor)
        if actor_seat is None or actor not in model.players:
            return None
        candidate_model = deepcopy(model)
        direct_expected_actor = candidate_model.next_actor() == actor
        for _ in range(len(candidate_model.players) + 1):
            expected = candidate_model.next_actor()
            if expected is None:
                return None
            if expected == actor:
                return cls._legal_source_candidate(
                    action,
                    model=candidate_model,
                    expected_actor=actor,
                    expected_seat=int(actor_seat),
                    current_street=current_street,
                    row=row,
                    row_time=row_time,
                    unattributed_ante=unattributed_ante,
                    allow_authoritative_street_rebind=direct_expected_actor,
                )
            player = candidate_model.players[expected]
            owed = max(
                0,
                int(candidate_model.current_target - player.street_contribution),
            )
            semantic = SemanticType.FOLD if owed > 0 else SemanticType.CHECK
            applied = candidate_model.apply(semantic, expected)
            if applied.status is not ValidationStatus.SUPPORTED:
                return None
        return None

    @staticmethod
    def _legal_source_candidate(
        action: Mapping[str, Any],
        *,
        model: BettingRound,
        expected_actor: str,
        expected_seat: int,
        current_street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        unattributed_ante: int,
        allow_authoritative_street_rebind: bool = False,
    ) -> PendingActionCandidate | None:
        actor = str(action.get("actor") or "").strip()
        observed_source_street = str(
            action.get("source_street") or ""
        ).strip().lower()
        source_street = observed_source_street
        actor_seat = _safe_int(action.get("actor_seat"))
        amount = _safe_int(action.get("amount"))
        event_type = str(action.get("event_type") or "").lower()
        source_frame = _safe_int(action.get("event_source_frame"))
        source_merge = _safe_int(action.get("event_source_merge_pos"))
        row_frame = _safe_int(row.get("source_frame_index"))
        row_merge = _safe_int(row.get("merge_frame_pos"))
        same_observation = bool(
            (source_frame is not None and source_frame == row_frame)
            or (source_merge is not None and source_merge == row_merge)
        )
        adjacent_stale_label = bool(
            observed_source_street in STREETS
            and current_street in STREETS
            and STREETS.index(observed_source_street) + 1
            == STREETS.index(current_street)
        )
        authoritative_street_rebound = bool(
            observed_source_street != current_street
            and allow_authoritative_street_rebind
            and actor_seat is not None
            and int(actor_seat) == int(expected_seat)
            and _row_street(row) == current_street
            and same_observation
            and adjacent_stale_label
        )
        if authoritative_street_rebound:
            source_street = current_street
        if (
            actor != expected_actor
            or source_street != current_street
            or amount is None
            or (event_type not in {"folds", "checks"} and amount <= 0)
            or (actor_seat is not None and int(actor_seat) != int(expected_seat))
            or actor not in model.players
        ):
            return None

        player = model.players[actor]
        previous = int(player.street_contribution)
        target = int(model.current_target)
        owed = max(0, target - previous)
        if event_type == "folds":
            semantic = SemanticType.FOLD
            incremental = 0
            total = int(previous)
            amount_for_model = None
        elif event_type == "checks":
            if owed != 0:
                return None
            semantic = SemanticType.CHECK
            incremental = 0
            total = int(previous)
            amount_for_model = None
        elif event_type in {"calls", "calls_all_in"}:
            if owed <= 0 or int(amount) != owed:
                return None
            semantic = SemanticType.CALL
            incremental = int(amount)
            total = int(previous + incremental)
            amount_for_model = incremental
        elif event_type == "bets":
            if target != 0 or previous != 0:
                return None
            semantic = SemanticType.BET
            incremental = int(amount)
            total = int(amount)
            amount_for_model = incremental
        elif event_type in {"raises", "raises_to", "raises_to_all_in"}:
            if target <= 0 or int(amount) <= target or int(amount) <= previous:
                return None
            semantic = SemanticType.RAISE_TO
            total = int(amount)
            incremental = int(total - previous)
            amount_for_model = total
        else:
            return None

        candidate_model = deepcopy(model)
        applied = candidate_model.apply(semantic, actor, amount_for_model)
        if applied.status is not ValidationStatus.SUPPORTED:
            return None

        top_pot = _safe_int(row.get("pot_top_observed_chips"))
        top_raw = row.get("pot_top_raw_text")
        top_visible = bool(
            str(row.get("pot_top_status") or "").upper() == "VISIBLE"
            and top_pot is not None
            and _numeric_grouping_valid(top_raw)
        )
        expected_total_pot = sum(
            int(state.total_hand_contribution)
            for state in candidate_model.players.values()
        ) + max(0, int(unattributed_ante))
        # Chat/action evidence is never sufficient by itself.  The candidate
        # enters the pending window only when the synchronized TOP observation
        # exactly equals the legal post-action contribution total.
        if not top_visible or int(top_pot) != int(expected_total_pot):
            return None

        source_evidence = dict(action.get("source") or {})
        if authoritative_street_rebound:
            source_evidence.update({
                "observed_source_street": observed_source_street,
                "logical_street_rebound_from": observed_source_street,
                "logical_street_rebound_to": current_street,
                "logical_street_binding_source": (
                    "AUTHORITATIVE_CURRENT_BETTING_ROUND"
                ),
            })
        return PendingActionCandidate(
            actor=actor,
            actor_seat=int(expected_seat),
            candidate_id=str(action.get("candidate_id") or ""),
            source_street=source_street,
            semantic_type=semantic,
            event_type=event_type,
            incremental_amount=incremental,
            total_street_contribution=total,
            previous_street_contribution=previous,
            current_bet_before=target,
            event_source_frame=_safe_int(action.get("event_source_frame")),
            event_source_merge_pos=_safe_int(action.get("event_source_merge_pos")),
            event_source_timestamp=row_time,
            source=source_evidence,
            top_live_pot_chips=int(top_pot),
            expected_total_pot=int(expected_total_pot),
        )

    @staticmethod
    def _emit_pending_confirmation(
        *,
        model: BettingRound,
        candidate: PendingActionCandidate,
        confirmation_row: Mapping[str, Any],
        confirmation_time: float | None,
        confirmation_stack: Mapping[str, Any],
        confirmation_street: str,
    ) -> dict[str, Any]:
        amount_for_model = (
            candidate.total_street_contribution
            if candidate.semantic_type
            in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
            else candidate.incremental_amount
        )
        candidate_model = deepcopy(model)
        applied = candidate_model.apply(
            candidate.semantic_type,
            candidate.actor,
            int(amount_for_model),
        )
        if applied.status is not ValidationStatus.SUPPORTED:
            raise AssertionError(
                "pending confirmation action was not SUPPORTED by BettingRound"
            )
        model.__dict__.clear()
        model.__dict__.update(candidate_model.__dict__)
        cross_transition = bool(
            str(confirmation_street) != candidate.source_street
        )
        binding_reason = (
            "delayed_stack_confirmation_of_previous_street_candidate"
            if cross_transition
            else "delayed_stack_confirmation_of_same_street_candidate"
        )
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_ACCEPTED",
            "provenance_status": ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
            "street": candidate.source_street,
            "event_type": _event_type(candidate.semantic_type),
            "semantic_action": candidate.semantic_type.value,
            "actor": candidate.actor,
            "actor_seat": candidate.actor_seat,
            "expected_actor": candidate.actor,
            "expected_actor_seat": candidate.actor_seat,
            "timestamp_sec": candidate.event_source_timestamp,
            "source_frame_index": candidate.event_source_frame,
            "merge_frame_pos": candidate.event_source_merge_pos,
            "event_source_frame": candidate.event_source_frame,
            "confirmation_frame": _safe_int(
                confirmation_row.get("source_frame_index")
            ),
            "source_street": candidate.source_street,
            "confirmation_street": str(confirmation_street),
            "bound_street": candidate.source_street,
            "cross_transition_confirmation": cross_transition,
            "binding_reason": binding_reason,
            "transition_frame": candidate.transition_frame,
            "transition_merge_frame_pos": candidate.transition_merge_pos,
            "source_action_evidence": dict(candidate.source),
            "sizing_raw_text": None,
            "sizing_candidate": None,
            "raw_sizing_ocr": None,
            "sizing_used_candidate": None,
            "sizing_confidence": 0.0,
            "sizing_status": "UNRESOLVED",
            "chat_numeric_hint": candidate.total_street_contribution,
            "chat_numeric_status": "CONFIRMED",
            "stack_before": _safe_int(confirmation_stack.get("before")),
            "stack_after": _safe_int(confirmation_stack.get("after")),
            "stack_delta": _safe_int(confirmation_stack.get("delta")),
            "stack_confidence": _safe_float(
                confirmation_stack.get("confidence")
            ),
            "center_collected_pot_chips": None,
            "top_live_pot_chips": candidate.top_live_pot_chips,
            "other_outstanding_bets_chips": None,
            "pot_derived_outstanding": None,
            "previous_street_contribution": (
                candidate.previous_street_contribution
            ),
            "current_bet_before": candidate.current_bet_before,
            "incremental_amount": candidate.incremental_amount,
            "total_street_contribution": (
                candidate.total_street_contribution
            ),
            "raise_to": (
                candidate.total_street_contribution
                if candidate.semantic_type
                in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
                else None
            ),
            "all_in": candidate.semantic_type
            in {
                SemanticType.CALL_ALL_IN,
                SemanticType.BET_ALL_IN,
                SemanticType.RAISE_TO_ALL_IN,
            },
            "status": "SUPPORTED",
            "reason_codes": ["SOURCE_ACTION_CONFIRMED_BY_DELAYED_STACK_DELTA"],
            "candidate_actions_before": [candidate.semantic_type.value],
            "rejected_candidates": [],
            "surviving_candidate": candidate.semantic_type.value,
            "final_resolved_action": candidate.semantic_type.value,
            "subsequent_event_used_as_evidence": {
                "type": "DELAYED_STACK_CONFIRMATION",
                "source_frame_index": _safe_int(
                    confirmation_row.get("source_frame_index")
                ),
                "street": str(confirmation_street),
            },
            "evidence_source": (
                "source_action+top_pot+delayed_stack_confirmation"
            ),
            "chat_hint": {
                "role": "secondary_source_candidate",
                "status": "CONFIRMATION",
                "event_type": candidate.event_type,
                "amount": _safe_int(candidate.source.get("amount")),
                "source": dict(candidate.source),
            },
            "contradictions": list(applied.contradictions),
            "poker_math": applied.to_dict(),
            "confirmation_timestamp_sec": confirmation_time,
        }

    @staticmethod
    def _synchronized_chat_numeric_hint(
        hand: Mapping[str, Any],
        *,
        street: str,
        actor: str,
        row: Mapping[str, Any],
    ) -> int | None:
        """Return an amount only for an exactly co-timestamped chat witness.

        Chat is intentionally not searched by proximity: an old visible line
        is common in PokerDom's chat overlay and must never steer the primary
        visual betting state.
        """

        row_frame = _safe_int(row.get("source_frame_index"))
        row_merge = _safe_int(row.get("merge_frame_pos"))
        if row_frame is None and row_merge is None:
            return None
        matches: set[int] = set()
        for event in hand.get(f"{street}_events") or []:
            if str(event.get("actor") or "").strip() != actor:
                continue
            source = dict(event.get("source") or {})
            event_frame = _safe_int(source.get("source_frame_index"))
            event_merge = _safe_int(source.get("merge_frame_pos"))
            synchronized = (
                row_frame is not None and event_frame == row_frame
            ) or (
                row_merge is not None and event_merge == row_merge
            )
            amount = _safe_int(event.get("amount"))
            if synchronized and amount is not None and amount > 0:
                matches.add(int(amount))
        return next(iter(matches)) if len(matches) == 1 else None

    @staticmethod
    def _rows(
        anchors: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
        *,
        start_merge_pos: int | None,
        end_merge_pos_exclusive: int | None,
    ) -> list[dict[str, Any]]:
        if isinstance(anchors, Mapping):
            source: Iterable[tuple[int, Mapping[str, Any]]] = sorted(
                (
                    (int(pos), row)
                    for pos, row in anchors.items()
                    if _safe_int(pos) is not None and isinstance(row, Mapping)
                ),
                key=lambda item: item[0],
            )
        else:
            source = enumerate(row for row in anchors if isinstance(row, Mapping))
        rows: list[dict[str, Any]] = []
        for position, raw in source:
            merge_pos = _safe_int(raw.get("merge_frame_pos"))
            if merge_pos is None:
                merge_pos = int(position)
            if start_merge_pos is not None and merge_pos < int(start_merge_pos):
                continue
            if end_merge_pos_exclusive is not None and merge_pos >= int(end_merge_pos_exclusive):
                continue
            row = dict(raw)
            row["merge_frame_pos"] = int(merge_pos)
            rows.append(row)
        return rows

    @staticmethod
    def _pending_seat_path(model: BettingRound, player_to_seat: Mapping[str, int]) -> list[int]:
        expected = model.next_actor()
        if expected is None or expected not in model.action_order:
            return []
        start = model.action_order.index(expected)
        ordered = list(model.action_order[start:]) + list(model.action_order[:start])
        return [
            int(player_to_seat[name])
            for name in ordered
            if name in model.pending_responders and name in player_to_seat
        ]

    @staticmethod
    def _can_reach_later_actor(model: BettingRound, target_actor: str) -> bool:
        candidate = deepcopy(model)
        for _ in range(len(candidate.players) + 1):
            expected = candidate.next_actor()
            if expected is None:
                return False
            if expected == target_actor:
                return True
            player = candidate.players[expected]
            owed = max(0, int(candidate.current_target - player.street_contribution))
            semantic = SemanticType.FOLD if owed > 0 else SemanticType.CHECK
            applied = candidate.apply(semantic, expected)
            if applied.status is not ValidationStatus.SUPPORTED:
                return False
        return False

    @staticmethod
    def _emit_zero_contribution(
        *,
        model: BettingRound,
        actor: str,
        seat: int,
        street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        evidence_source: str = "later_actor_progression+poker_math+unchanged_stack",
    ) -> dict[str, Any]:
        player = model.players[actor]
        contribution = int(player.street_contribution)
        target = int(model.current_target)
        owed = max(0, target - contribution)
        semantic = SemanticType.FOLD if owed > 0 else SemanticType.CHECK
        candidate_model = deepcopy(model)
        applied = candidate_model.apply(semantic, actor)
        if applied.status is not ValidationStatus.SUPPORTED:
            raise AssertionError(
                "derived zero-contribution action was not SUPPORTED by BettingRound"
            )
        model.__dict__.clear()
        model.__dict__.update(candidate_model.__dict__)
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_ACCEPTED",
            "provenance_status": ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
            "derivation_category": "DERIVED_MISSING_SLOT",
            "street": street,
            "event_type": _event_type(semantic),
            "semantic_action": semantic.value,
            "actor": actor,
            "actor_seat": int(seat),
            "expected_actor": actor,
            "expected_actor_seat": int(seat),
            "timestamp_sec": row_time,
            "source_frame_index": _safe_int(row.get("source_frame_index")),
            "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
            "sizing_raw_text": None,
            "sizing_candidate": None,
            "sizing_confidence": 0.0,
            "sizing_status": "UNRESOLVED",
            "stack_before": None,
            "stack_after": None,
            "stack_delta": 0,
            "previous_street_contribution": contribution,
            "current_bet_before": target,
            "owed_before": owed,
            "incremental_amount": 0,
            "total_street_contribution": contribution,
            "raise_to": None,
            "all_in": False,
            "status": "DERIVED",
            "reason_codes": [
                "DERIVED_FOLD_FROM_UNCHANGED_STACK_AND_LATER_ACTOR"
                if semantic is SemanticType.FOLD
                else "DERIVED_CHECK_FROM_UNCHANGED_STACK_AND_ACTION_ORDER"
            ],
            "candidate_actions_before": [semantic.value],
            "rejected_candidates": [],
            "surviving_candidate": semantic.value,
            "final_resolved_action": semantic.value,
            "subsequent_event_used_as_evidence": {
                "type": "LATER_ACTOR_PROGRESSION",
                "source_frame_index": _safe_int(row.get("source_frame_index")),
            },
            "evidence_source": evidence_source,
            "contradictions": list(applied.contradictions),
            "poker_math": applied.to_dict(),
        }

    @staticmethod
    def _emit_consequence_derived(
        *,
        hypothesis: ActionHypothesis,
        resolution: ActionResolution,
        applied: Any,
        street: str,
        row: Mapping[str, Any],
        row_time: float | None,
        subsequent_event: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Publish a derived event with a complete, reviewable evidence trail."""

        semantic = hypothesis.semantic_type
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_DERIVED_CONSEQUENCE",
            "provenance_status": ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
            "derivation_category": "DERIVED_MISSING_SLOT",
            "street": street,
            "event_type": _event_type(semantic),
            "semantic_action": semantic.value,
            "actor": hypothesis.actor,
            "actor_seat": hypothesis.seat,
            "expected_actor": hypothesis.actor,
            "expected_actor_seat": hypothesis.seat,
            "timestamp_sec": row_time,
            "source_frame_index": _safe_int(row.get("source_frame_index")),
            "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
            "event_source_frame": _safe_int(row.get("source_frame_index")),
            "confirmation_frame": _safe_int(row.get("source_frame_index")),
            "source_street": street,
            "confirmation_street": str(
                subsequent_event.get("street") or street
            ),
            "bound_street": street,
            "stack_before": hypothesis.stack_before,
            "stack_after": hypothesis.stack_after,
            "stack_delta": (
                -int(hypothesis.incremental_amount)
                if hypothesis.incremental_amount
                else 0
            ),
            "previous_street_contribution": hypothesis.contribution_before,
            "current_bet_before": hypothesis.current_bet_before,
            "owed_before": hypothesis.owed_before,
            "incremental_amount": hypothesis.incremental_amount,
            "total_street_contribution": hypothesis.contribution_after,
            "raise_to": (
                hypothesis.contribution_after
                if semantic
                in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
                else None
            ),
            "all_in": hypothesis.all_in,
            "status": "DERIVED",
            "evidence_source": (
                "poker_rules+stack_contribution+action_bet_roi+"
                "downstream_consequence"
            ),
            "evidence": list(hypothesis.evidence),
            "reason_codes": list(resolution.reason_codes),
            "candidate_actions_before": list(
                resolution.candidate_actions_before
            ),
            "rejected_candidates": list(resolution.rejected_candidates),
            "surviving_sequences": list(resolution.surviving_sequences),
            "surviving_candidate": hypothesis.public(),
            "final_resolved_action": semantic.value,
            "subsequent_event_used_as_evidence": dict(subsequent_event),
            "contradictions": list(getattr(applied, "contradictions", [])),
            "poker_math": applied.to_dict(),
        }

    @staticmethod
    def _mark_consequence_resolution(
        report: MutableMapping[str, Any],
        *,
        actor: str,
        street: str,
        resolution_frame: int | None,
    ) -> None:
        """Close one earlier unresolved action diagnostic without erasing it."""

        resolvable_states = {
            "UNRESOLVED_ACTION_EVIDENCE",
            "ACTOR_TIMEOUT_UNRESOLVED",
            "STACK_DELTA_AFTER_OCCLUSION_UNRESOLVED",
        }
        for diagnostic in reversed(list(report.get("waiting_states") or [])):
            if diagnostic.get("state") not in resolvable_states:
                continue
            diagnostic_actor = str(
                diagnostic.get("expected_actor")
                or diagnostic.get("actor")
                or ""
            )
            if diagnostic_actor != actor or str(diagnostic.get("street") or "") != street:
                continue
            if diagnostic.get("resolved"):
                continue
            diagnostic.update(
                {
                    "state": "ACTION_EVIDENCE_RESOLVED",
                    "primary_path_status": "RESOLVED_BY_DOWNSTREAM_CONSEQUENCE",
                    "provenance_status": ActionResolutionStatus.DERIVED_MULTI_EVIDENCE.value,
                    "resolved": True,
                    "resolution_confirmation_frame": resolution_frame,
                    "drop_reason": None,
                }
            )
            report["unresolved_actions"] = max(
                0,
                int(report.get("unresolved_actions") or 0) - 1,
            )
            break

    @staticmethod
    def _attach_chat_hints(hand: Mapping[str, Any], report: MutableMapping[str, Any]) -> None:
        primary = list(report.get("events") or [])
        used_primary: set[int] = set()
        chat_events: list[Mapping[str, Any]] = []
        for street in STREETS:
            for event in hand.get(f"{street}_events") or []:
                if str(event.get("event_type") or "").strip().lower() in CHAT_BETTING_TYPES:
                    chat_events.append({**event, "_street": street})

        for chat in chat_events:
            actor = str(chat.get("actor") or "").strip()
            street = str(chat.get("_street") or "")
            candidates = [
                (idx, event)
                for idx, event in enumerate(primary)
                if idx not in used_primary
                and str(event.get("street") or "") == street
                and actor
                and str(event.get("actor") or "") == actor
            ]
            if not candidates:
                report["stale_chat_betting_events_ignored"] = int(
                    report.get("stale_chat_betting_events_ignored") or 0
                ) + 1
                continue
            idx, event = candidates[0]
            primary_semantic = _base_semantic_name(event.get("semantic_action"))
            chat_semantic = _chat_semantic(chat.get("event_type"))
            matches = bool(
                primary_semantic == chat_semantic
                or (chat_semantic == "ALL_IN" and bool(event.get("all_in")))
            )
            event["chat_hint"] = {
                "role": "secondary_only",
                "status": "CONFIRMATION" if matches else "CONTRADICTION",
                "event_type": chat.get("event_type"),
                "amount": _safe_int(chat.get("amount")),
                "source": dict(chat.get("source") or {}),
            }
            used_primary.add(idx)
            key = "chat_confirmations" if matches else "chat_contradictions"
            report[key] = int(report.get(key) or 0) + 1

        report["events"] = primary

    @staticmethod
    def _publish(hand: MutableMapping[str, Any], report: Mapping[str, Any]) -> None:
        events = [dict(event) for event in report.get("events") or []]
        epoch_id = str(
            hand.get("authoritative_epoch_id")
            or hand.get("epoch_id")
            or hand.get("hand_id")
            or "unknown"
        )
        for event in events:
            event["epoch_id"] = epoch_id
            event["primary_event_id"] = stable_primary_event_id(
                event, epoch_id=epoch_id
            )
            event["projection_status"] = "PENDING"
        by_street = {
            street: [event for event in events if event.get("street") == street]
            for street in STREETS
        }
        hand["betting_action_source"] = "visual_math_primary"
        hand["primary_betting_events"] = events
        hand["primary_betting_by_street"] = by_street
        hand["primary_betting_report"] = dict(report)


def apply_primary_betting_reconstruction(
    hand: MutableMapping[str, Any],
    *,
    anchors: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    start_merge_pos: int | None = None,
    end_merge_pos_exclusive: int | None = None,
    actor_timeout_sec: float = 240.0,
    source_fps: float | None = None,
    min_sizing_confidence: float = 0.45,
    chip_constraints: Sequence[
        HypothesisChipConstraints | Mapping[str, Any]
    ] = (),
) -> dict[str, Any]:
    return PrimaryBettingReconstructor(
        actor_timeout_sec=actor_timeout_sec,
        source_fps=source_fps,
        min_sizing_confidence=min_sizing_confidence,
    ).reconstruct(
        hand,
        anchors=anchors,
        start_merge_pos=start_merge_pos,
        end_merge_pos_exclusive=end_merge_pos_exclusive,
        chip_constraints=chip_constraints,
    )


def _primary_event_reconciliation_signature(
    event: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Stable semantic identity used by the monotonic reconciliation gate."""

    return (
        str(event.get("street") or ""),
        _safe_int(event.get("actor_seat")),
        str(event.get("actor") or ""),
        _base_semantic_name(event.get("semantic_action")),
        _safe_int(event.get("incremental_amount")),
        _safe_int(event.get("total_street_contribution")),
    )


def _accepted_primary_events(
    events: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        event
        for event in events
        if isinstance(event, Mapping)
        and str(event.get("status") or "SUPPORTED").upper()
        not in {"CONTRADICTED", "UNRESOLVED"}
    ]


def _primary_slot_structural_signature(
    slot: Mapping[str, Any],
) -> tuple[Any, ...]:
    return (
        str(slot.get("street") or ""),
        str(slot.get("actor") or ""),
        _safe_int(slot.get("action_order_index")),
    )


def _primary_slot_matches_accepted_event(
    slot: Mapping[str, Any],
    event: Mapping[str, Any],
    *,
    event_index: int,
) -> bool:
    slot_index = _safe_int(slot.get("action_order_index"))
    if slot_index != int(event_index):
        return False
    if str(slot.get("street") or "") != str(event.get("street") or ""):
        return False
    if str(slot.get("actor") or "") != str(event.get("actor") or ""):
        return False
    slot_seat = _safe_int(slot.get("seat"))
    event_seat = _safe_int(event.get("actor_seat"))
    if slot_seat is not None and event_seat is not None and slot_seat != event_seat:
        return False
    slot_target = _safe_int(slot.get("current_bet"))
    event_target = _safe_int(event.get("current_bet_before"))
    if (
        slot_target is not None
        and event_target is not None
        and slot_target != event_target
    ):
        return False
    slot_contribution = _safe_int(slot.get("actor_contribution"))
    event_contribution = _safe_int(event.get("previous_street_contribution"))
    if (
        slot_contribution is not None
        and event_contribution is not None
        and slot_contribution != event_contribution
    ):
        return False
    return True


def _reconcile_primary_slots_with_accepted_events(
    report: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Resolve stale blocker rows already proved by the accepted replay.

    The accepted event stream is authoritative only after each event has been
    replayed through ``BettingRound``.  Matching by action position, actor,
    street and available state values prevents a blocker from being cleared by
    an unrelated later event.
    """

    events = list(report.get("events") or [])
    reconciled: list[dict[str, Any]] = []
    resolved: list[list[Any]] = []
    for raw_slot in report.get("mandatory_missing_action_slots") or []:
        if not isinstance(raw_slot, Mapping):
            continue
        slot = dict(raw_slot)
        slot_index = _safe_int(slot.get("action_order_index"))
        event = (
            events[slot_index]
            if slot_index is not None and 0 <= slot_index < len(events)
            else None
        )
        if (
            bool(slot.get("blocker"))
            and isinstance(event, Mapping)
            and str(event.get("status") or "SUPPORTED").upper()
            not in {"CONTRADICTED", "UNRESOLVED"}
            and _primary_slot_matches_accepted_event(
                slot,
                event,
                event_index=int(slot_index),
            )
        ):
            slot.update(
                {
                    "final_resolution": {
                        "actor": event.get("actor"),
                        "seat": event.get("actor_seat"),
                        "semantic_action": event.get("semantic_action"),
                        "incremental_amount": event.get("incremental_amount"),
                        "contribution_before": event.get(
                            "previous_street_contribution"
                        ),
                        "contribution_after": event.get(
                            "total_street_contribution"
                        ),
                        "current_bet_before": event.get("current_bet_before"),
                    },
                    "provenance": "DERIVED_MISSING_SLOT",
                    "resolution_status": "SUPPORTED",
                    "blocker": False,
                    "missing_evidence_requirements": [],
                    "resolved_by_accepted_event": True,
                }
            )
            resolved.append(list(_primary_slot_structural_signature(slot)))
        reconciled.append(slot)
    report["mandatory_missing_action_slots"] = reconciled
    return {
        "resolved_count": len(resolved),
        "resolved_slot_signatures": resolved,
        "matching_policy": (
            "action_order_index+street+actor+seat+available_state"
        ),
    }


def _is_ordered_subsequence(
    protected: Sequence[tuple[Any, ...]],
    candidate: Sequence[tuple[Any, ...]],
) -> bool:
    protected_index = 0
    for signature in candidate:
        if (
            protected_index < len(protected)
            and signature == protected[protected_index]
        ):
            protected_index += 1
    return protected_index == len(protected)


def _false_primary_invariant_count(report: Mapping[str, Any]) -> int:
    return sum(
        not bool(value)
        for value in dict(report.get("state_invariants") or {}).values()
    )


def _primary_reconstruction_fixpoint_projection(
    report: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "canonical_accepted_actions": [
            list(_primary_event_reconciliation_signature(event))
            + [str(event.get("provenance_status") or "")]
            for event in events
            if isinstance(event, Mapping)
            and str(event.get("status") or "SUPPORTED").upper()
            not in {"CONTRADICTED", "UNRESOLVED"}
        ],
        "mandatory_unresolved_slots": [
            {
                "street": slot.get("street"),
                "actor": slot.get("actor"),
                "action_order_index": slot.get("action_order_index"),
                "current_bet": slot.get("current_bet"),
                "actor_contribution": slot.get("actor_contribution"),
                "amount_to_call": slot.get("amount_to_call"),
                "legal_action_hypotheses": list(
                    slot.get("legal_action_hypotheses") or []
                ),
            }
            for slot in report.get("mandatory_missing_action_slots") or []
            if isinstance(slot, Mapping) and bool(slot.get("blocker"))
        ],
        "final_state": dict(report.get("final_state") or {}),
        "expected_actor": (
            (report.get("lifecycle_gate") or {}).get("expected_actor")
            if isinstance(report.get("lifecycle_gate"), Mapping)
            else None
        ),
        "state_invariants": dict(report.get("state_invariants") or {}),
    }


def _primary_reconstruction_fixpoint_fingerprint(
    report: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
) -> str:
    encoded = json.dumps(
        _primary_reconstruction_fixpoint_projection(report, events),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _direct_primary_signatures(
    events: Sequence[Mapping[str, Any]],
) -> Counter[tuple[Any, ...]]:
    return Counter(
        _primary_event_reconciliation_signature(event)
        for event in events
        if isinstance(event, Mapping)
        and (
            not str(event.get("provenance_status") or "").strip()
            or str(event.get("provenance_status") or "").upper().startswith(
                "DIRECT_"
            )
        )
    )


def reconcile_primary_betting_after_canonical_inference(
    hand: MutableMapping[str, Any],
    *,
    anchors: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    start_merge_pos: int | None = None,
    end_merge_pos_exclusive: int | None = None,
    actor_timeout_sec: float = 240.0,
    source_fps: float | None = None,
    min_sizing_confidence: float = 0.45,
    max_iterations: int = 16,
    chip_constraints: Sequence[
        HypothesisChipConstraints | Mapping[str, Any]
    ] = (),
) -> dict[str, Any]:
    """Reach a backward-reconstruction fixpoint from the hand-start state.

    Every pass invokes the same primary reconstructor, which creates a fresh
    ``BettingRound`` from forced bets and replays the dependent tail.  Earlier
    blockers are never edited in place.  DIRECT actions are immutable across
    passes; a candidate rebuild that drops or rewrites one is rejected.
    """

    published_fields = (
        "betting_action_source",
        "primary_betting_events",
        "primary_betting_by_street",
        "primary_betting_report",
    )
    original_values = {
        field: deepcopy(hand.get(field)) for field in published_fields
    }
    original_report = dict(original_values.get("primary_betting_report") or {})
    original_events = list(original_values.get("primary_betting_events") or [])
    original_blockers = [
        dict(slot)
        for slot in original_report.get("mandatory_missing_action_slots") or []
        if isinstance(slot, Mapping) and bool(slot.get("blocker"))
    ]
    iteration_limit = max(1, int(max_iterations))
    original_fingerprint = _primary_reconstruction_fixpoint_fingerprint(
        original_report,
        original_events,
    )
    audit: dict[str, Any] = {
        "status": "SKIPPED_NO_PRIMARY_BLOCKERS",
        "accepted": False,
        "original_event_count": len(original_events),
        "candidate_event_count": len(original_events),
        "original_blocker_count": len(original_blockers),
        "candidate_blocker_count": len(original_blockers),
        "original_false_invariant_count": _false_primary_invariant_count(
            original_report
        ),
        "candidate_false_invariant_count": _false_primary_invariant_count(
            original_report
        ),
        "lost_event_signatures": [],
        "decision_reasons": ["no_primary_blockers"],
        "fingerprint_before": original_fingerprint,
        "fingerprint_after": original_fingerprint,
        "stop_reason": "NO_EARLIER_UNRESOLVED_SLOTS",
        "iteration_limit": iteration_limit,
        "iteration_limit_reached": False,
        "iterations": [],
        "rebuild_contract": {
            "checkpoint": "HAND_START_AUTHORITATIVE_BETTING_STATE",
            "tail_policy": "REPLAY_ALL_DIRECT_AND_ACCEPTED_DERIVED_EVENTS",
            "direct_actions_immutable": True,
            "old_slots_mutated_in_place": False,
        },
    }
    if not original_blockers:
        original_report["canonical_secondary_reconciliation"] = dict(audit)
        hand["primary_betting_report"] = original_report
        hand["primary_betting_reconciliation"] = dict(audit)
        return audit

    current_values = deepcopy(original_values)
    current_report = original_report
    current_events = original_events
    current_blockers = original_blockers
    current_fingerprint = original_fingerprint
    current_false_invariants = _false_primary_invariant_count(current_report)
    any_progress = False
    fatal_stop = False
    stop_reason = "NO_PROGRESS"
    trace: list[dict[str, Any]] = []
    lost_accepted_signatures: list[tuple[Any, ...]] = []

    for iteration_index in range(1, iteration_limit + 1):
        before_projection = _primary_reconstruction_fixpoint_projection(
            current_report,
            current_events,
        )
        before_values = {
            field: deepcopy(hand.get(field)) for field in published_fields
        }
        apply_primary_betting_reconstruction(
            hand,
            anchors=anchors,
            start_merge_pos=start_merge_pos,
            end_merge_pos_exclusive=end_merge_pos_exclusive,
            actor_timeout_sec=actor_timeout_sec,
            source_fps=source_fps,
            min_sizing_confidence=min_sizing_confidence,
            chip_constraints=chip_constraints,
        )
        candidate_report = dict(hand.get("primary_betting_report") or {})
        candidate_events = list(hand.get("primary_betting_events") or [])
        candidate_blockers = [
            dict(slot)
            for slot in candidate_report.get("mandatory_missing_action_slots") or []
            if isinstance(slot, Mapping) and bool(slot.get("blocker"))
        ]
        candidate_fingerprint = _primary_reconstruction_fixpoint_fingerprint(
            candidate_report,
            candidate_events,
        )
        candidate_false_invariants = _false_primary_invariant_count(
            candidate_report
        )
        protected_direct = _direct_primary_signatures(current_events)
        candidate_direct = _direct_primary_signatures(candidate_events)
        lost_direct = list((protected_direct - candidate_direct).elements())
        protected_accepted_events = _accepted_primary_events(current_events)
        candidate_accepted_events = _accepted_primary_events(candidate_events)
        protected_accepted_sequence = [
            _primary_event_reconciliation_signature(event)
            for event in protected_accepted_events
        ]
        candidate_accepted_sequence = [
            _primary_event_reconciliation_signature(event)
            for event in candidate_accepted_events
        ]
        protected_accepted = Counter(protected_accepted_sequence)
        candidate_accepted = Counter(candidate_accepted_sequence)
        lost_accepted = list(
            (protected_accepted - candidate_accepted).elements()
        )
        added_accepted = list(
            (candidate_accepted - protected_accepted).elements()
        )
        accepted_order_preserved = _is_ordered_subsequence(
            protected_accepted_sequence,
            candidate_accepted_sequence,
        )
        protected_resolved_slots = {
            _primary_slot_structural_signature(slot)
            for slot in current_report.get("mandatory_missing_action_slots") or []
            if isinstance(slot, Mapping) and not bool(slot.get("blocker"))
        }
        resolved_slots_regressed = [
            _primary_slot_structural_signature(slot)
            for slot in candidate_blockers
            if _primary_slot_structural_signature(slot)
            in protected_resolved_slots
        ]
        blockers_inside_accepted_timeline = [
            _primary_slot_structural_signature(slot)
            for slot in candidate_blockers
            if (
                (slot_index := _safe_int(slot.get("action_order_index")))
                is None
                or slot_index < len(candidate_accepted_events)
            )
        ]
        blocker_count_increased = len(candidate_blockers) > len(current_blockers)
        blocker_growth_has_independent_progress = bool(
            added_accepted
            and accepted_order_preserved
            and not blockers_inside_accepted_timeline
            and not resolved_slots_regressed
        )
        blockers_not_worse = bool(
            not resolved_slots_regressed
            and not blockers_inside_accepted_timeline
            and (
                not blocker_count_increased
                or blocker_growth_has_independent_progress
            )
        )
        invariants_not_worse = (
            candidate_false_invariants <= current_false_invariants
        )
        changed = candidate_fingerprint != current_fingerprint
        accepted_iteration = bool(
            changed
            and not lost_accepted
            and accepted_order_preserved
            and invariants_not_worse
            and blockers_not_worse
        )

        previous_slot_keys = {
            (
                slot.get("street"),
                slot.get("actor"),
                slot.get("action_order_index"),
                slot.get("current_bet"),
                slot.get("actor_contribution"),
            )
            for slot in current_blockers
        }
        candidate_slot_keys = {
            (
                slot.get("street"),
                slot.get("actor"),
                slot.get("action_order_index"),
                slot.get("current_bet"),
                slot.get("actor_contribution"),
            )
            for slot in candidate_blockers
        }
        iteration_stop: str | None = None
        reasons: list[str] = []
        if lost_accepted:
            reasons.append("previous_primary_events_lost")
            iteration_stop = "ACCEPTED_EVENT_REGRESSION"
        if not accepted_order_preserved:
            reasons.append("previous_primary_event_order_changed")
            iteration_stop = "ACCEPTED_EVENT_REGRESSION"
        if lost_direct:
            reasons.append("previous_direct_events_lost_or_rewritten")
            iteration_stop = "DIRECT_CONFLICT"
        if not invariants_not_worse:
            reasons.append("state_invariants_regressed")
            iteration_stop = iteration_stop or "INVARIANT_REGRESSION"
        if not blockers_not_worse:
            if resolved_slots_regressed:
                reasons.append("previously_resolved_slots_became_blockers")
            if blockers_inside_accepted_timeline:
                reasons.append("blocker_inside_accepted_timeline")
            if blocker_count_increased and not added_accepted:
                reasons.append("primary_blocker_count_increased_without_progress")
            iteration_stop = iteration_stop or "BLOCKER_REGRESSION"
        elif blocker_count_increased:
            reasons.append(
                "primary_blocker_count_increased_with_independent_progress"
            )
        if not changed:
            reasons.append("formal_state_did_not_advance")
            iteration_stop = "NO_PROGRESS"
        if accepted_iteration:
            reasons.append("authoritative_replay_progress")

        trace.append(
            {
                "iteration_index": int(iteration_index),
                "checkpoint": "HAND_START_AUTHORITATIVE_BETTING_STATE",
                "state_before": before_projection,
                "earlier_unresolved_slots_before": current_blockers,
                "direct_event_count_before": sum(protected_direct.values()),
                "replay_event_count_after": len(candidate_events),
                "state_after": _primary_reconstruction_fixpoint_projection(
                    candidate_report,
                    candidate_events,
                ),
                "earlier_unresolved_slots_after": candidate_blockers,
                "slots_disappeared_or_resolved": [
                    list(key)
                    for key in sorted(
                        previous_slot_keys - candidate_slot_keys,
                        key=str,
                    )
                ],
                "slots_created_or_changed": [
                    list(key)
                    for key in sorted(
                        candidate_slot_keys - previous_slot_keys,
                        key=str,
                    )
                ],
                "lost_direct_event_signatures": [
                    list(signature) for signature in lost_direct
                ],
                "lost_accepted_event_signatures": [
                    list(signature) for signature in lost_accepted
                ],
                "added_accepted_event_signatures": [
                    list(signature) for signature in added_accepted
                ],
                "accepted_event_order_preserved": bool(
                    accepted_order_preserved
                ),
                "resolved_slot_regressions": [
                    list(signature) for signature in resolved_slots_regressed
                ],
                "blockers_inside_accepted_timeline": [
                    list(signature)
                    for signature in blockers_inside_accepted_timeline
                ],
                "fingerprint_before": current_fingerprint,
                "fingerprint_after": candidate_fingerprint,
                "progress_made": bool(changed),
                "accepted": bool(accepted_iteration),
                "decision_reasons": reasons,
                "stop_reason": iteration_stop,
            }
        )

        if accepted_iteration:
            any_progress = True
            current_values = {
                field: deepcopy(hand.get(field)) for field in published_fields
            }
            current_report = candidate_report
            current_events = candidate_events
            current_blockers = candidate_blockers
            current_fingerprint = candidate_fingerprint
            current_false_invariants = candidate_false_invariants
            if iteration_index == iteration_limit:
                stop_reason = "ITERATION_LIMIT"
                trace[-1]["stop_reason"] = stop_reason
                fatal_stop = True
                break
            continue

        # A stable candidate is the expected terminal condition.  A rejected
        # candidate is rolled back to the last fully accepted reconstruction.
        if changed:
            fatal_stop = True
            stop_reason = iteration_stop or "REJECTED_NON_MONOTONIC"
            lost_accepted_signatures = list(lost_accepted)
            for field, value in current_values.items():
                hand[field] = deepcopy(value)
        else:
            stop_reason = "NO_PROGRESS"
            for field, value in current_values.items():
                hand[field] = deepcopy(value)
        break

    accepted = bool(any_progress and not fatal_stop)
    final_report = dict(hand.get("primary_betting_report") or {})
    final_events = list(hand.get("primary_betting_events") or [])
    final_blockers = [
        dict(slot)
        for slot in final_report.get("mandatory_missing_action_slots") or []
        if isinstance(slot, Mapping) and bool(slot.get("blocker"))
    ]
    decision_reasons = list(
        dict.fromkeys(
            reason
            for row in trace
            for reason in row.get("decision_reasons") or []
        )
    )
    if accepted:
        decision_reasons.append("reconstruction_fixpoint_reached")
    audit = {
        "status": (
            "ITERATION_LIMIT"
            if stop_reason == "ITERATION_LIMIT"
            else "ACCEPTED"
            if accepted
            else "REJECTED_NON_MONOTONIC"
        ),
        "accepted": accepted,
        "original_event_count": len(original_events),
        "candidate_event_count": len(final_events),
        "original_blocker_count": len(original_blockers),
        "candidate_blocker_count": len(final_blockers),
        "original_false_invariant_count": _false_primary_invariant_count(
            original_report
        ),
        "candidate_false_invariant_count": _false_primary_invariant_count(
            final_report
        ),
        "lost_event_signatures": [
            list(signature) for signature in lost_accepted_signatures
        ],
        "decision_reasons": decision_reasons,
        "fingerprint_before": original_fingerprint,
        "fingerprint_after": _primary_reconstruction_fixpoint_fingerprint(
            final_report,
            final_events,
        ),
        "stop_reason": stop_reason,
        "iteration_limit": iteration_limit,
        "iteration_limit_reached": stop_reason == "ITERATION_LIMIT",
        "iterations": trace,
        "rebuild_contract": {
            "checkpoint": "HAND_START_AUTHORITATIVE_BETTING_STATE",
            "tail_policy": "REPLAY_ALL_DIRECT_AND_ACCEPTED_DERIVED_EVENTS",
            "direct_actions_immutable": True,
            "old_slots_mutated_in_place": False,
        },
    }
    selected_report = final_report
    selected_report["backward_revisit_trace"] = list(trace)
    selected_report["canonical_secondary_reconciliation"] = dict(audit)
    hand["primary_betting_report"] = selected_report
    hand["primary_betting_reconciliation"] = dict(audit)
    return audit


def _future_stack_occupant_continuity(
    previous_hand: Mapping[str, Any],
    next_hand: Mapping[str, Any],
    *,
    seat: int,
) -> tuple[bool, str]:
    strict = bool(
        previous_hand.get("occupant_continuity_contract")
        or next_hand.get("occupant_continuity_contract")
        or previous_hand.get("occupant_by_seat")
        or next_hand.get("occupant_by_seat")
    )
    if not strict:
        return True, "legacy_identity_contract_not_present"
    previous = dict(
        dict(previous_hand.get("occupant_by_seat") or {}).get(int(seat))
        or dict(previous_hand.get("occupant_by_seat") or {}).get(str(int(seat)))
        or {}
    )
    following = dict(
        dict(next_hand.get("occupant_by_seat") or {}).get(int(seat))
        or dict(next_hand.get("occupant_by_seat") or {}).get(str(int(seat)))
        or {}
    )
    if (
        str(previous.get("status") or "").upper() != "PROVEN"
        or str(following.get("status") or "").upper() != "PROVEN"
        or not str(previous.get("interval_id") or "")
        or not str(following.get("interval_id") or "")
    ):
        return False, "occupant_continuity_unresolved"
    if str(previous.get("source_identity") or "") != str(
        following.get("source_identity") or ""
    ):
        return False, "source_identity_changed"
    if str(previous.get("interval_id")) != str(following.get("interval_id")):
        return False, "occupant_interval_changed"
    return True, "same_proven_occupant_interval"


def build_future_hand_stack_constraints(
    previous_hand: Mapping[str, Any],
    next_hand: Mapping[str, Any],
) -> tuple[list[HypothesisChipConstraints], dict[str, Any]]:
    """Build conservative next-hand anchors for previous unresolved slots."""

    previous_start = get_canonical_hand_start_state(previous_hand)
    next_start = get_canonical_hand_start_state(next_hand)
    previous_seats = {
        str(actor): int(seat)
        for seat, actor in dict(previous_start.get("seat_to_player") or {}).items()
        if _safe_int(seat) is not None and str(actor or "")
    }
    next_occupants = {
        int(seat): str(actor)
        for seat, actor in dict(next_start.get("seat_to_player") or {}).items()
        if _safe_int(seat) is not None and str(actor or "")
    }
    next_baseline_seats = {
        int(seat): dict(row)
        for seat, row in dict(
            (next_hand.get("hand_start_stack_baseline") or {}).get("seats") or {}
        ).items()
        if _safe_int(seat) is not None and isinstance(row, Mapping)
    }
    blockers = [
        dict(slot)
        for slot in (
            (previous_hand.get("primary_betting_report") or {}).get(
                "mandatory_missing_action_slots", []
            )
        )
        if isinstance(slot, Mapping)
        and bool(slot.get("blocker"))
        and str(slot.get("actor") or "")
    ]
    blockers_by_actor: dict[str, list[dict[str, Any]]] = {}
    for blocker in blockers:
        blockers_by_actor.setdefault(str(blocker["actor"]), []).append(blocker)

    primary_events = [
        dict(row)
        for row in previous_hand.get("primary_betting_events") or []
        if isinstance(row, Mapping)
    ]
    constraints: list[HypothesisChipConstraints] = []
    decisions: list[dict[str, Any]] = []
    for actor, actor_blockers in sorted(blockers_by_actor.items()):
        if len(actor_blockers) != 1:
            decisions.append(
                {
                    "actor": actor,
                    "decision": "MATH_CONSTRAINT_UNSAFE",
                    "reason": "multiple_unresolved_actions_for_player",
                }
            )
            continue
        blocker = actor_blockers[0]
        seat = previous_seats.get(actor)
        occupant_continuity, occupant_reason = (
            _future_stack_occupant_continuity(
                previous_hand,
                next_hand,
                seat=int(seat),
            )
            if seat is not None
            else (False, "previous_actor_seat_missing")
        )
        if (
            seat is None
            or next_occupants.get(seat) != actor
            or not occupant_continuity
        ):
            decisions.append(
                {
                    "actor": actor,
                    "seat": seat,
                    "decision": "MATH_IDENTITY_CONTINUITY_UNPROVEN",
                    "reason": (
                        "seat_occupant_changed_or_missing"
                        if seat is None or next_occupants.get(seat) != actor
                        else occupant_reason
                    ),
                }
            )
            continue
        next_seat = dict((next_start.get("seats") or {}).get(seat) or {})
        next_stack = _safe_int(next_seat.get("pre_forced_stack"))
        baseline = next_baseline_seats.get(seat, {})
        baseline_source = str(baseline.get("baseline_source") or "")
        stack_provenance = str(next_seat.get("stack_provenance") or "")
        fresh_stack = bool(
            next_stack is not None
            and not bool(baseline.get("carry_from_previous_hand"))
            and (
                baseline_source == "current_epoch_hand_start_snapshot"
                or stack_provenance.startswith("trusted_")
            )
            and str(next_seat.get("stack_confidence") or "").upper()
            in {"HIGH", "TRUSTED"}
        )
        if not fresh_stack:
            decisions.append(
                {
                    "actor": actor,
                    "seat": seat,
                    "decision": "MATH_CONSTRAINT_UNSAFE",
                    "reason": "next_hand_stack_not_fresh_trusted_observation",
                    "stack_provenance": stack_provenance,
                    "baseline_source": baseline_source,
                }
            )
            continue

        slot_index = _safe_int(blocker.get("action_order_index"))
        intervening_events = []
        unknown_intervening = False

        def append_known_event(value: Mapping[str, Any]) -> None:
            nonlocal unknown_intervening
            known = KnownChipEvent.from_mapping(value)
            stack_delta, pot_delta = ContinuousChipAccountingEngine._event_deltas(
                known
            )
            if (
                not known.event_id
                or not known.trusted
                or stack_delta is None
                or pot_delta is None
            ):
                unknown_intervening = True
            intervening_events.append(known.public())

        previous_epoch_id = str(
            previous_hand.get("authoritative_epoch_id")
            or previous_hand.get("hand_id")
            or ""
        )
        for index, event in enumerate(primary_events):
            # A missing slot has no row in the accepted stream.  Therefore the
            # first known action after it can occupy the same list position as
            # ``action_order_index`` and must be included in the bridge.
            if slot_index is not None and index < int(slot_index):
                continue
            if str(event.get("actor") or "") != actor:
                continue
            if str(event.get("status") or "SUPPORTED").upper() in {
                "CONTRADICTED", "UNRESOLVED"
            }:
                unknown_intervening = True
                continue
            append_known_event(
                {
                    "event_id": stable_primary_event_id(
                        event, epoch_id=previous_epoch_id
                    ),
                    "event_type": str(event.get("semantic_action") or "UNKNOWN"),
                    "actor": actor,
                    "amount": _safe_int(event.get("incremental_amount")),
                    "amount_kind": "INCREMENTAL",
                    "trusted": True,
                    "source": "accepted_later_primary_action",
                }
            )

        for key in ("uncalled_bet_returned_events", "winner_events"):
            for event in previous_hand.get(key) or []:
                if not isinstance(event, Mapping) or str(event.get("actor") or "") != actor:
                    continue
                status = str(
                    event.get("settlement_status")
                    or event.get("status")
                    or ""
                ).upper()
                if status and status not in _FUTURE_STACK_SETTLEMENT_STATUSES:
                    continue
                amount = _safe_int(event.get("amount"))
                append_known_event(
                    {
                        "event_id": stable_settlement_event_id(
                            event, epoch_id=previous_epoch_id
                        ),
                        "event_type": str(event.get("event_type") or "UNKNOWN"),
                        "actor": actor,
                        "amount": amount,
                        "amount_kind": "INCREMENTAL",
                        "trusted": True,
                        "source": "accepted_previous_hand_settlement",
                    }
                )

        constraint = HypothesisChipConstraints.from_mapping(
            {
                "hand_id": str(previous_hand.get("hand_id") or ""),
                "epoch_id": str(
                    previous_hand.get("authoritative_epoch_id") or ""
                ),
                "street": str(blocker.get("street") or "preflop"),
                "actor": actor,
                "seat": seat,
                "canonical_start_stack": (
                    previous_start.get("starting_stacks_pre_forced") or {}
                ).get(actor),
                "single_missing_action": True,
                "source": "future_hand_trusted_stack_inverse_constraint",
                "anchors": [
                    {
                        "anchor_id": (
                            f"{next_hand.get('authoritative_epoch_id') or next_hand.get('hand_id')}:"
                            f"seat:{seat}:pre_forced_stack"
                        ),
                        "kind": "STACK",
                        "value": int(next_stack),
                        "actor": actor,
                        "seat": seat,
                        "phase": "NEXT_HAND_FUTURE_STACK",
                        "source": "fresh_next_hand_canonical_pre_forced_stack",
                        "trusted": True,
                        "confidence": 1.0,
                        "timing_proven": True,
                        "identity_continuity_proven": True,
                        "complete_accounting": not unknown_intervening,
                        "unknown_intervening_event": unknown_intervening,
                        "intervening_events": intervening_events,
                    }
                ],
            }
        )
        constraints.append(constraint)
        decisions.append(
            {
                "actor": actor,
                "seat": seat,
                "decision": (
                    "MATH_UNKNOWN_INTERVENING_EVENT"
                    if unknown_intervening
                    else "FUTURE_HAND_STACK_CONSTRAINT_READY"
                ),
                "next_hand_stack": int(next_stack),
                "known_intervening_event_count": len(intervening_events),
                "next_hand_forced_contributions_applied": 0,
            }
        )
    return constraints, {
        "previous_hand": previous_hand.get("hand_id"),
        "next_hand": next_hand.get("hand_id"),
        "constraint_count": len(constraints),
        "future_constraints_blocked_identity": sum(
            str(row.get("decision") or "")
            == "MATH_IDENTITY_CONTINUITY_UNPROVEN"
            for row in decisions
        ),
        "decisions": decisions,
        "canonical_start_rewritten": False,
    }


def reconcile_previous_hand_with_future_stack(
    previous_hand: MutableMapping[str, Any],
    next_hand: Mapping[str, Any],
    *,
    anchors: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    start_merge_pos: int | None = None,
    end_merge_pos_exclusive: int | None = None,
) -> dict[str, Any]:
    """Run the existing monotonic PRIMARY replay with next-hand stack anchors."""

    constraints, constraint_report = build_future_hand_stack_constraints(
        previous_hand, next_hand
    )
    fingerprint_before = str(
        (previous_hand.get("canonical_hand_start_state") or {}).get("fingerprint")
        or ""
    )
    if not constraints or not any(
        not anchor.unknown_intervening_event
        and anchor.complete_accounting
        and anchor.identity_continuity_proven
        for constraint in constraints
        for anchor in constraint.anchors
    ):
        audit = {
            "status": "SKIPPED_NO_SAFE_FUTURE_HAND_STACK_CONSTRAINT",
            "accepted": False,
            "constraint_report": constraint_report,
            "canonical_start_fingerprint_before": fingerprint_before,
            "canonical_start_fingerprint_after": fingerprint_before,
        }
        previous_hand["stage6_future_hand_reconciliation"] = dict(audit)
        return audit
    replay = reconcile_primary_betting_after_canonical_inference(
        previous_hand,
        anchors=anchors,
        start_merge_pos=start_merge_pos,
        end_merge_pos_exclusive=end_merge_pos_exclusive,
        chip_constraints=constraints,
    )
    fingerprint_after = str(
        (previous_hand.get("canonical_hand_start_state") or {}).get("fingerprint")
        or ""
    )
    audit = {
        **dict(replay),
        "constraint_report": constraint_report,
        "canonical_start_fingerprint_before": fingerprint_before,
        "canonical_start_fingerprint_after": fingerprint_after,
        "canonical_start_rewritten": fingerprint_before != fingerprint_after,
    }
    if fingerprint_before != fingerprint_after:
        raise AssertionError(
            "Stage 6 future-hand reconciliation rewrote locked canonical start"
        )
    previous_hand["stage6_future_hand_reconciliation"] = dict(audit)
    return audit


__all__ = [
    "PrimaryBettingReconstructor",
    "StackWatch",
    "_latest_terminal_evidence_cluster",
    "_model_stacks_before_reflected_forced_bets",
    "apply_primary_betting_reconstruction",
    "build_future_hand_stack_constraints",
    "derive_action_from_amounts",
    "reconcile_primary_betting_after_canonical_inference",
    "reconcile_previous_hand_with_future_stack",
]

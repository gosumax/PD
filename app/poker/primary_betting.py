"""Primary visual/math betting-action reconstruction.

This module deliberately consumes table observations rather than chat events.
Chat betting lines are attached after reconstruction as secondary hints only;
they never advance the betting model or create an action.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import re
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from app.poker.expected_actor import clockwise_after, derive_button_seat
from app.poker.primary_ledger_projection import aggregate_ante_pool, stable_primary_event_id
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus


STREETS = ("preflop", "flop", "turn", "river")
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
    chat_numeric_hint: int | None = None,
    stack_evidence_certified: bool = False,
    stack_scope: str = "NO_STACK_EVIDENCE",
    stack_provenance: str | None = None,
    stack_confirmation_frame: int | None = None,
    source_numeric_candidate: int | None = None,
    source_numeric_action_type: str | None = None,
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
        int(stack_before)
        if stack_before is not None
        else int(available_stack)
        if available_stack is not None
        else None
    )
    stack_exhausted = bool(
        stack_after == 0
        or (
            remaining_before is not None
            and incremental_from_stack is not None
            and incremental_from_stack >= remaining_before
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
        # amount here.
        stack_total = None
        stack_ok = False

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

    if (
        selected_total is None
        and source_numeric_total is not None
        and sizing_total is None
        and compatibility_status == "COMPATIBLE"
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
        "source_amount": admission_total,
        "action_type": source_action_type or semantic.value,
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
    ) -> dict[str, Any]:
        seats = {
            int(seat): str(name)
            for seat, name in dict(hand.get("seat_map") or {}).items()
            if _safe_int(seat) is not None and str(name or "").strip()
        }
        active_names = {
            str(name)
            for name in hand.get("active_players_at_hand_start") or seats.values()
            if str(name or "").strip()
        }
        active_seats = sorted(seat for seat, name in seats.items() if name in active_names)
        player_to_seat = {name: seat for seat, name in seats.items()}
        sb_seat = _forced_seat(hand, "posts_small_blind")
        bb_seat = _forced_seat(hand, "posts_big_blind")
        button_seat = derive_button_seat(active_seats=active_seats, sb_seat=sb_seat)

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
            "duplicate_betting_events": 0,
            "actions_from_folded_players": 0,
            "stale_chat_betting_events_ignored": 0,
            "chat_confirmations": 0,
            "chat_contradictions": 0,
            "pending_source_candidates": 0,
            "delayed_stack_confirmations": 0,
            "stack_occluded_observations": 0,
            "occluded_sizing_candidates_deferred": 0,
            "delayed_occlusion_confirmations": 0,
            "unresolved_occlusion_deltas": 0,
            "cross_transition_confirmations": 0,
            "expired_pending_candidates": 0,
            "rejected_pending_candidates": 0,
            "source_action_batches": [],
            "source_action_batches_validated": 0,
            "source_actions_accepted_from_batches": 0,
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
        }
        if len(active_seats) < 2 or bb_seat is None or button_seat is None:
            report["disabled_reason"] = "position_basis_missing"
            self._publish(hand, report)
            return report

        preflop_seats = clockwise_after(int(bb_seat), active_seats)
        preflop_order = [seats[seat] for seat in preflop_seats]
        model = BettingRound(
            [seats[seat] for seat in active_seats],
            street="preflop",
            stacks=dict(hand.get("starting_stacks") or {}),
            action_order=preflop_order,
            first_actor=preflop_order[0],
            enforce_action_order=True,
            minimum_open_size=int((hand.get("blinds") or {}).get("big_blind") or 0),
        )
        for forced in hand.get("forced_bets") or []:
            actor = str(forced.get("actor") or "").strip()
            amount = _safe_int(forced.get("amount"))
            semantic = {
                "posts_ante": SemanticType.ANTE,
                "posts_small_blind": SemanticType.SMALL_BLIND,
                "posts_big_blind": SemanticType.BIG_BLIND,
            }.get(str(forced.get("event_type") or ""))
            if semantic is not None and actor in model.players and amount is not None:
                model.observe_forced_bet(semantic, actor, amount)
        unattributed_ante = int(
            aggregate_ante_pool(
                hand,
                [
                    event
                    for event in hand.get("forced_bets") or []
                    if isinstance(event, Mapping)
                ],
            )["ante_unattributed_chips"]
        )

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
            )
            report["stack_baselines_seeded"] += 1
        normalization_seats = dict(
            (hand.get("starting_stack_normalization") or {}).get("seats") or {}
        )
        sitout_names = {
            seats[seat]
            for raw_seat, state in normalization_seats.items()
            if (seat := _safe_int(raw_seat)) in seats
            and isinstance(state, Mapping)
            and str(state.get("seat_state") or "").upper() == "SITOUT"
        }
        current_street = "preflop"
        current_street_index = 0
        epoch_observation_seen = False
        window_actor: str | None = None
        window_started: float | None = None
        timeout_recorded_for: tuple[str, str] | None = None
        pending_candidate: PendingActionCandidate | None = None
        consumed_source_candidates: set[str] = set()
        previous_observation_frame: int | None = None
        source_actions = self._source_action_candidates(hand)
        baseline_confirmation_merge_pos = _safe_int(
            (hand.get("hand_start_stack_baseline") or {}).get(
                "baseline_confirmation_merge_pos"
            )
        )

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
            window_actor = None
            window_started = None
            timeout_recorded_for = None

        def apply_street_transition_if_legal(
            observed: str,
            row: Mapping[str, Any],
        ) -> bool:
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
            report["street_transitions_applied"] += 1
            return True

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
            if transition_street is not None and pending_candidate is None:
                if not apply_street_transition_if_legal(transition_street, row):
                    continue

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
                elif seat in explicit_stack_deltas:
                    delta = int(explicit_stack_deltas[seat])
                    confirmed = True
                    if after is None and before is not None:
                        after = int(before + delta)
                if after is not None:
                    watch.current_stack = int(after)
                    watch.last_confirmed_stack = int(after)
                    watch.confidence = float(stack_confidence.get(seat, 0.75))
                    watch.occlusion_open = False
                    watch.occlusion_started_frame = None
                    watch.occlusion_started_timestamp = None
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
                    "ocr_ran": bool(stack_ocr_ran.get(seat)),
                    "cache_reused": bool(stack_cache_reused.get(seat)),
                    "identity_actor": certified_stack_identity_by_seat.get(seat),
                }

            row_source_actions = self._source_actions_for_row(source_actions, row)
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
                report["source_action_batches"].append(
                    dict(batch["diagnostic"])
                )
                if batch["diagnostic"]["batch_status"] == "VALIDATED":
                    candidates = list(batch["candidates"])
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
                        report["events"].append(event)
                        consumed_source_candidates.add(candidate.candidate_id)
                        report["primary_actions_emitted"] += 1
                        report["source_actions_accepted_from_batches"] += 1
                    report["source_action_batches_validated"] += 1
                    window_actor = None
                    window_started = None
                    timeout_recorded_for = None
                    # The synchronized visual row is the checkpoint for the
                    # whole ordered source sequence.  Do not reinterpret the
                    # same sizing/stack pixels as an additional action.
                    continue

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
            if source_candidate is not None:
                strong_seats.add(source_candidate.actor_seat)
            strong_seats.difference_update(consumed_stack_seats)
            for seat in sorted(unresolved_occlusion_seats):
                stack_row = row_stack_evidence.get(seat) or {}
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
                    if owed > 0:
                        inferred = self._emit_zero_contribution(
                            model=model,
                            actor=expected,
                            seat=expected_seat,
                            street=current_street,
                            row=row,
                            row_time=row_time,
                            evidence_source="sitout+owed_positive",
                        )
                        inferred["operational_action"] = "SITOUT_AUTO_FOLD"
                        report["events"].append(inferred)
                        report["inferred_folds"] += 1
                        report["sitout_auto_folds"] += 1
                        report["primary_actions_emitted"] += 1
                        continue
                    # With nothing owed, SITOUT alone is not enough to create a
                    # check.  Fall through to the ordinary later-actor + stable
                    # stack proof below; previously this branch stopped the
                    # whole expected-actor window before that evidence could be
                    # evaluated.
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
                    inferred = self._emit_zero_contribution(
                        model=model,
                        actor=expected,
                        seat=expected_seat,
                        street=current_street,
                        row=row,
                        row_time=row_time,
                    )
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
                if candidate_applied.status is ValidationStatus.CONTRADICTED:
                    report["illegal_transitions"] += 1
                    report["unresolved_actions"] += 1
                    report["waiting_states"].append(
                        {
                            "state": "UNRESOLVED_ILLEGAL_AMOUNT_EVIDENCE",
                            "primary_path_status": "LEGALITY_REJECTED",
                            "street": current_street,
                            "expected_actor": expected,
                            "expected_actor_seat": expected_seat,
                            "sizing_candidate": sizing_candidates.get(expected_seat),
                            "stack_delta": stack_ev.get("delta"),
                            "contradictions": list(candidate_applied.contradictions),
                            "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                        }
                    )
                    # Illegal evidence is diagnostic only.  It must not mutate
                    # contributions/order or fabricate a semantic action.
                    break

                applied = model.apply(semantic, expected, _safe_int(amount_for_model))
                status = str(decision.get("status") or "UNRESOLVED")
                if applied.status is ValidationStatus.UNRESOLVED and status == "SUPPORTED":
                    status = "UNRESOLVED"
                    report["unresolved_actions"] += 1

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

        self._attach_chat_hints(hand, report)
        report["final_state"] = model.public()
        self._publish(hand, report)
        return report

    @staticmethod
    def _source_action_candidates(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
        monetary_types = {
            "calls",
            "calls_all_in",
            "bets",
            "raises",
            "raises_to",
            "raises_to_all_in",
        }
        source_rows: list[tuple[Mapping[str, Any], str | None]] = []
        internal = hand.get("_internal") or {}
        if isinstance(internal, Mapping):
            source_rows.extend(
                (event, None)
                for event in internal.get("all_events") or []
                if isinstance(event, Mapping)
            )
        for street in STREETS:
            source_rows.extend(
                (event, street)
                for event in hand.get(f"{street}_events") or []
                if isinstance(event, Mapping)
            )

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source_order, (event, fallback_street) in enumerate(source_rows):
            event_type = str(event.get("event_type") or "").strip().lower()
            actor = str(event.get("actor") or "").strip()
            amount = _safe_int(event.get("amount"))
            street = str(event.get("street") or fallback_street or "").strip().lower()
            if (
                event_type not in monetary_types
                or not actor
                or amount is None
                or amount <= 0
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
            if frame is None and merge_pos is None:
                continue
            candidate_id = str(
                event.get("action_occurrence_id")
                or event.get("occurrence_id")
                or source.get("action_occurrence_id")
                or source.get("occurrence_id")
                or source.get("event_id")
                or source.get("event_index")
                or f"{street}:{actor}:{event_type}:{amount}:{frame}:{merge_pos}"
            )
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

        return (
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
    ) -> dict[str, Any] | None:
        """Validate an ordered N-action source batch at one visual checkpoint."""

        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in sorted(actions, key=cls._source_action_order_key):
            action = dict(raw)
            candidate_id = str(action.get("candidate_id") or "").strip()
            if not candidate_id or candidate_id in seen:
                continue
            seen.add(candidate_id)
            if candidate_id in consumed_source_candidates:
                continue
            ordered.append(action)
        if len(ordered) < 2:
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
                or amount <= 0
            ):
                rejection_reason = "unresolved_source_action_fields"
                break
            if expected != actor:
                rejection_reason = "source_actor_order_conflict"
                event_diagnostic["legality"] = "CONTRADICTED"
                break

            if event_type in {"calls", "calls_all_in"}:
                if owed_before is None or owed_before <= 0 or amount != owed_before:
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
            if applied.status is ValidationStatus.CONTRADICTED:
                rejection_reason = "source_action_legality_contradicted"
                event_diagnostic["legality"] = "CONTRADICTED"
                event_diagnostic["contradictions"] = list(applied.contradictions)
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
            diagnostic.update({
                "batch_status": "PARTIAL_UNRESOLVED" if candidates else "CONTRADICTED",
                "rejection_reason": rejection_reason,
            })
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
            else candidate.incremental_amount
        )
        applied = model.apply(
            candidate.semantic_type, candidate.actor, int(amount_for_model)
        )
        stack = dict(row_stack_evidence.get(candidate.actor_seat) or {})
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_ACCEPTED",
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
            "chat_numeric_hint": candidate.total_street_contribution,
            "chat_numeric_status": "CONFIRMED",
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
            if applied.status is ValidationStatus.CONTRADICTED:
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
            or amount <= 0
            or (actor_seat is not None and int(actor_seat) != int(expected_seat))
            or actor not in model.players
        ):
            return None

        player = model.players[actor]
        previous = int(player.street_contribution)
        target = int(model.current_target)
        owed = max(0, target - previous)
        event_type = str(action.get("event_type") or "").lower()
        if event_type in {"calls", "calls_all_in"}:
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
        if applied.status is ValidationStatus.CONTRADICTED:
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
        applied = model.apply(
            candidate.semantic_type,
            candidate.actor,
            int(amount_for_model),
        )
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
            if applied.status is ValidationStatus.CONTRADICTED:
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
        applied = model.apply(semantic, actor)
        return {
            "primary": True,
            "primary_path_status": "PRIMARY_ACCEPTED",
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
            "evidence_source": evidence_source,
            "contradictions": list(applied.contradictions),
            "poker_math": applied.to_dict(),
        }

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
    )


__all__ = [
    "PrimaryBettingReconstructor",
    "StackWatch",
    "apply_primary_betting_reconstruction",
    "derive_action_from_amounts",
]

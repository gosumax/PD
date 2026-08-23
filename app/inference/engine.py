"""Inference-layer engine (steps 4-9) with conservative fallback behavior.

Design goals:
- keep current hand-assembly logic untouched
- run as additive layer over assembled hand
- separate confirmed/derived/ambiguous evidence
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.inference.api import (
    build_actor_candidates_skeleton,
    check_event_legality_skeleton,
    initialize_hand_inference_state,
    set_field_confidence,
    update_hand_inference_state,
)
from app.inference.forced_bets import infer_forced_bets
from app.inference.models import (
    ConfidenceStatus,
    DerivedEvent,
    HandInferenceState,
    InferenceEvent,
    InferenceEventStatus,
    ReasonCode,
)


FORCED_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
STREET_MARKERS = {"street_flop": "flop", "street_turn": "turn", "street_river": "river"}
BETTING_STREETS = {"preflop", "flop", "turn", "river"}


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _resolve_vote(counter: Dict[Any, int]) -> Tuple[Optional[Any], float, bool]:
    if not counter:
        return None, 0.0, False
    ordered = sorted(counter.items(), key=lambda row: int(row[1]), reverse=True)
    top_value, top_count = ordered[0]
    tie = bool(len(ordered) >= 2 and int(ordered[1][1]) == int(top_count))
    total = int(sum(counter.values()))
    confidence = float(top_count) / float(max(1, total))
    return top_value, float(round(confidence, 4)), tie


def _event_index(event: Dict[str, Any], fallback: int) -> Tuple[int, int]:
    src = dict(event.get("source") or {})
    idx = _safe_int(src.get("event_index"))
    if idx is None:
        idx = _safe_int(event.get("line_index"))
    if idx is None:
        idx = 10**9
    return int(idx), int(fallback)


def _event_type(event: Dict[str, Any]) -> str:
    return str(event.get("event_type") or "").strip().lower()


def _event_street(event: Dict[str, Any], default: str) -> str:
    street = str(event.get("street") or "").strip().lower()
    if street in BETTING_STREETS or street == "showdown":
        return street
    return default


def _seat_for_actor(state: HandInferenceState, actor: Optional[str], actor_seat: Optional[int]) -> Optional[int]:
    if actor_seat is not None:
        return int(actor_seat)
    actor_name = str(actor or "").strip()
    if not actor_name:
        return None
    for seat_no, name in state.seat_to_player.items():
        if str(name or "").strip() == actor_name:
            return int(seat_no)
    return None


def _active_cycle(state: HandInferenceState) -> List[int]:
    return sorted({int(seat) for seat in state.active_seats if int(seat) not in state.folded_seats})


def _next_active_seat(state: HandInferenceState, seat_no: int) -> Optional[int]:
    cycle = _active_cycle(state)
    if not cycle:
        return None
    if int(seat_no) not in cycle:
        return cycle[0]
    idx = cycle.index(int(seat_no))
    return cycle[(idx + 1) % len(cycle)]


def _prev_active_seat(state: HandInferenceState, seat_no: int) -> Optional[int]:
    cycle = _active_cycle(state)
    if not cycle:
        return None
    if int(seat_no) not in cycle:
        return cycle[-1]
    idx = cycle.index(int(seat_no))
    return cycle[(idx - 1) % len(cycle)]


def _invested_on_street(state: HandInferenceState, seat_no: int, street: str) -> int:
    row = dict(state.invested_by_seat_by_street.get(int(seat_no)) or {})
    return int(row.get(str(street), 0) or 0)


def _set_invested_on_street(state: HandInferenceState, seat_no: int, street: str, value: int) -> None:
    seat = int(seat_no)
    if seat not in state.invested_by_seat_by_street:
        state.invested_by_seat_by_street[seat] = {}
    state.invested_by_seat_by_street[seat][str(street)] = int(max(0, value))


def _raw_delta_for_event(
    state: HandInferenceState,
    *,
    event_type: str,
    street: str,
    seat_no: Optional[int],
    amount: Optional[int],
) -> Optional[int]:
    if amount is None:
        return 0 if event_type == "checks" else None
    val = int(amount)
    if event_type in {"posts_ante", "posts_small_blind", "posts_big_blind", "calls", "bets", "is_all_in"}:
        return val
    if event_type == "raises_to":
        if seat_no is None:
            return None
        already = _invested_on_street(state, int(seat_no), street)
        return max(0, int(val) - int(already))
    if event_type == "uncalled_bet_returned":
        return -int(val)
    return None


def _normalize_action_type(value: str) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"call", "calls"}:
        return "calls"
    if raw in {"raise", "raises_to", "raise_to"}:
        return "raises_to"
    if raw in {"check", "checks"}:
        return "checks"
    if raw in {"bet", "bets"}:
        return "bets"
    if raw in {"fold", "folds"}:
        return "folds"
    if raw in {"is_all_in", "all_in", "all-in"}:
        return "is_all_in"
    return raw


def _event_exists(state: HandInferenceState, *, event_type: str, street: str, seat_no: Optional[int]) -> bool:
    target_type = _normalize_action_type(event_type)
    target_street = str(street)
    for bucket in (state.confirmed_events, state.derived_events, state.ambiguous_events):
        for ev in bucket:
            if _normalize_action_type(ev.event_type) != target_type:
                continue
            if str(ev.street or "") != target_street:
                continue
            if seat_no is None or ev.seat_no is None:
                return True
            if int(ev.seat_no) == int(seat_no):
                return True
    return False


def _classify_action_from_delta(
    *,
    street: str,
    actor_is_bb: bool,
    round_unopened: bool,
    delta: Optional[int],
    needed_call: int,
) -> str:
    if delta is None:
        return "ambiguous"
    d = int(delta)
    n = int(max(0, needed_call))

    if street == "preflop":
        if d < 0:
            return "invalid"
        if d == 0:
            if actor_is_bb and round_unopened and n == 0:
                return "checks"
            return "folds"
        if d == n:
            return "calls"
        if d > n:
            return "raises_to"
        return "ambiguous"

    if d < 0:
        return "invalid"
    if not round_unopened:
        # street already opened by aggression
        if d == 0:
            return "ambiguous"
        if d == n:
            return "calls"
        if d > n:
            return "raises_to"
        return "ambiguous"

    # unopened postflop branch
    if d == 0:
        return "checks"
    if d > 0:
        return "bets"
    return "ambiguous"


def _apply_event_to_state(state: HandInferenceState, ev: InferenceEvent) -> None:
    event_type = _normalize_action_type(ev.event_type)
    street = str(ev.street or state.street or "preflop")
    seat_no = _safe_int(ev.seat_no)
    amount = _safe_int(ev.amount)

    if street in BETTING_STREETS:
        state.street = street

    if event_type in STREET_MARKERS:
        target = STREET_MARKERS[event_type]
        state.street = target
        state.current_to_call = 0
        state.opened_aggression = False
        return

    delta = _raw_delta_for_event(
        state,
        event_type=event_type,
        street=street,
        seat_no=seat_no,
        amount=amount,
    )

    if delta is not None:
        if state.current_pot is None:
            state.current_pot = 0
        state.current_pot = int(state.current_pot) + int(delta)

    if seat_no is not None and delta is not None and event_type in (
        FORCED_EVENT_TYPES | {"calls", "bets", "is_all_in", "raises_to"}
    ):
        current = _invested_on_street(state, int(seat_no), street)
        _set_invested_on_street(state, int(seat_no), street, int(current) + int(max(0, delta)))

    if event_type == "posts_small_blind" and amount is not None:
        state.sb_amount = int(amount)
        if seat_no is not None:
            state.sb_seat = int(seat_no)
    elif event_type == "posts_big_blind" and amount is not None:
        state.bb_amount = int(amount)
        if seat_no is not None:
            state.bb_seat = int(seat_no)
        state.current_to_call = int(max(state.current_to_call or 0, amount))
    elif event_type == "posts_ante" and amount is not None and state.ante_amount is None:
        state.ante_amount = int(amount)

    if event_type == "folds" and seat_no is not None:
        state.folded_seats.add(int(seat_no))
        state.active_seats.discard(int(seat_no))

    if seat_no is not None and event_type in {"bets", "raises_to", "is_all_in"}:
        invested_now = _invested_on_street(state, int(seat_no), street)
        state.current_to_call = int(max(state.current_to_call or 0, invested_now))
        if event_type in {"bets", "raises_to"}:
            state.opened_aggression = True
        if event_type == "is_all_in" and amount is not None and amount > max(0, (state.current_to_call or 0) - invested_now):
            state.opened_aggression = True

    if seat_no is not None:
        state.next_actor_seat = _next_active_seat(state, int(seat_no))


def _to_serializable_event(ev: InferenceEvent) -> Dict[str, Any]:
    return {
        "event_id": ev.event_id,
        "event_type": str(ev.event_type),
        "street": str(ev.street),
        "actor": ev.actor,
        "seat_no": _safe_int(ev.seat_no),
        "amount": _safe_int(ev.amount),
        "status": str(ev.status.value),
        "reason_codes": [str(code.value if hasattr(code, "value") else code) for code in list(ev.reason_codes or [])],
        "source_ref": ev.source_ref,
        "metadata": dict(ev.metadata or {}),
    }


def _to_serializable_state(state: HandInferenceState) -> Dict[str, Any]:
    return {
        "hand_id": state.hand_id,
        "street": state.street,
        "start_pot": state.start_pot,
        "current_pot": state.current_pot,
        "seat_to_player": {int(k): v for k, v in dict(state.seat_to_player or {}).items()},
        "active_seats": sorted(int(s) for s in set(state.active_seats or set())),
        "active_player_count": _safe_int(state.active_player_count),
        "folded_seats": sorted(int(s) for s in set(state.folded_seats or set())),
        "button_seat": _safe_int(state.button_seat),
        "sb_seat": _safe_int(state.sb_seat),
        "bb_seat": _safe_int(state.bb_seat),
        "sb_amount": _safe_int(state.sb_amount),
        "bb_amount": _safe_int(state.bb_amount),
        "ante_amount": _safe_int(state.ante_amount),
        "detected_bb_seat": _safe_int(state.detected_bb_seat),
        "detected_sb_seat": _safe_int(state.detected_sb_seat),
        "detected_street": str(state.detected_street) if state.detected_street is not None else None,
        "detected_pot": _safe_int(state.detected_pot),
        "detected_bet_amount_by_seat": {int(k): int(v) for k, v in dict(state.detected_bet_amount_by_seat or {}).items()},
        "detected_active_seat_signals": {int(k): bool(v) for k, v in dict(state.detected_active_seat_signals or {}).items()},
        "detected_action_highlight_seat": _safe_int(state.detected_action_highlight_seat),
        "detected_cards_present_by_seat": {
            int(k): bool(v) for k, v in dict(state.detected_cards_present_by_seat or {}).items()
        },
        "anchor_issues": [str(v) for v in list(state.anchor_issues or []) if str(v).strip()],
        "current_to_call": _safe_int(state.current_to_call),
        "opened_aggression": bool(state.opened_aggression),
        "invested_by_seat_by_street": {
            int(seat): {str(street): int(amount) for street, amount in dict(by_street or {}).items()}
            for seat, by_street in dict(state.invested_by_seat_by_street or {}).items()
        },
        "next_actor_seat": _safe_int(state.next_actor_seat),
        "field_confidence": {
            str(field): {
                "status": str(flag.status.value),
                "score": flag.score,
                "reason_codes": [str(code.value if hasattr(code, "value") else code) for code in list(flag.reason_codes or [])],
                "note": flag.note,
            }
            for field, flag in dict(state.field_confidence or {}).items()
        },
        "event_confidence": {
            str(event_id): {
                "status": str(flag.status.value),
                "score": flag.score,
                "reason_codes": [str(code.value if hasattr(code, "value") else code) for code in list(flag.reason_codes or [])],
                "note": flag.note,
            }
            for event_id, flag in dict(state.event_confidence or {}).items()
        },
    }


def _derive_positions_and_order(state: HandInferenceState) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "sb_derived_from_bb": False,
        "bb_derived_from_sb": False,
        "button_derived": False,
        "preflop_first_actor_seat": None,
        "postflop_first_actor_seat": None,
    }
    cycle = _active_cycle(state)
    if len(cycle) < 2:
        return report

    if state.bb_seat is not None and state.sb_seat is None:
        prev_sb = _prev_active_seat(state, int(state.bb_seat))
        if prev_sb is not None:
            state.sb_seat = int(prev_sb)
            report["sb_derived_from_bb"] = True
            set_field_confidence(
                state,
                "sb_seat",
                status=ConfidenceStatus.DERIVED,
                score=0.85,
                reason_codes=[ReasonCode.DERIVED_FROM_ACTOR_ORDER],
            )

    if state.sb_seat is not None and state.bb_seat is None:
        next_bb = _next_active_seat(state, int(state.sb_seat))
        if next_bb is not None:
            state.bb_seat = int(next_bb)
            report["bb_derived_from_sb"] = True
            set_field_confidence(
                state,
                "bb_seat",
                status=ConfidenceStatus.DERIVED,
                score=0.85,
                reason_codes=[ReasonCode.DERIVED_FROM_ACTOR_ORDER],
            )

    if state.sb_seat is not None and state.button_seat is None:
        btn = _prev_active_seat(state, int(state.sb_seat))
        if btn is not None:
            state.button_seat = int(btn)
            report["button_derived"] = True
            set_field_confidence(
                state,
                "button_seat",
                status=ConfidenceStatus.DERIVED,
                score=0.8,
                reason_codes=[ReasonCode.DERIVED_FROM_ACTOR_ORDER],
            )

    if state.bb_seat is not None:
        preflop_first = _next_active_seat(state, int(state.bb_seat))
        report["preflop_first_actor_seat"] = _safe_int(preflop_first)
        if state.next_actor_seat is None and preflop_first is not None:
            state.next_actor_seat = int(preflop_first)

    if state.button_seat is not None:
        postflop_first = _next_active_seat(state, int(state.button_seat))
        report["postflop_first_actor_seat"] = _safe_int(postflop_first)

    return report


def _bridge_table_anchors_into_state(state: HandInferenceState, hand: Dict[str, Any]) -> Dict[str, Any]:
    anchors = dict(hand.get("table_anchor_signals") or {})
    report: Dict[str, Any] = {
        "available": bool(anchors),
        "used": False,
        "issues": [],
        "applied_fields": [],
    }
    if not anchors:
        report["issues"].append("table_anchor_signals_missing")
        return report

    issues = [str(v) for v in list(anchors.get("issues") or []) if str(v).strip()]
    state.anchor_issues = list(issues)
    report["issues"] = list(issues)

    missing_config_issues = [row for row in issues if row.startswith("missing_anchor_config:")]
    if missing_config_issues:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="table_anchor_config_missing",
                street=str(state.street or "preflop"),
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.MISSING_ANCHOR_CONFIG],
                metadata={"issues": list(missing_config_issues)},
            ),
        )
    conflicting_issues = [row for row in issues if row.startswith("conflicting_")]
    if conflicting_issues:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="table_anchor_conflicting_signals",
                street=str(state.street or "preflop"),
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.CONFLICTING_TABLE_ANCHORS],
                metadata={"issues": list(conflicting_issues)},
            ),
        )
    uncertain_issues = [row for row in issues if "uncertain" in row or "low_confidence" in row]
    if uncertain_issues:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="table_anchor_uncertain_signals",
                street=str(state.street or "preflop"),
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.TABLE_SIGNAL_UNCERTAIN, ReasonCode.LOW_CONFIDENCE_TABLE_SIGNAL],
                metadata={"issues": list(uncertain_issues)},
            ),
        )

    by_merge = dict(anchors.get("by_merge_frame_pos") or {})
    normalized_by_merge: Dict[int, Dict[str, Any]] = {}
    for key, value in by_merge.items():
        merge_pos = _safe_int(key)
        if merge_pos is None or not isinstance(value, dict):
            continue
        normalized_by_merge[int(merge_pos)] = dict(value)
    state.anchor_by_merge_frame_pos = normalized_by_merge

    bb_anchor = _safe_int(anchors.get("bb_seat"))
    bb_conf = float(_safe_float(anchors.get("bb_seat_confidence")) or 0.0)
    if bb_anchor is not None:
        state.detected_bb_seat = int(bb_anchor)
        report["used"] = True
        report["applied_fields"].append("detected_bb_seat")
        if state.bb_seat is None and bb_conf >= 0.55:
            state.bb_seat = int(bb_anchor)
            report["applied_fields"].append("bb_seat")
            set_field_confidence(
                state,
                "bb_seat",
                status=ConfidenceStatus.DERIVED,
                score=bb_conf,
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )
        elif state.bb_seat is not None and int(state.bb_seat) != int(bb_anchor):
            update_hand_inference_state(
                state,
                InferenceEvent(
                    event_type="table_anchor_conflict_bb_seat",
                    street=str(state.street or "preflop"),
                    status=InferenceEventStatus.AMBIGUOUS,
                    reason_codes=[ReasonCode.CONFLICTING_TABLE_ANCHORS],
                    metadata={"state_bb_seat": int(state.bb_seat), "anchor_bb_seat": int(bb_anchor), "confidence": bb_conf},
                ),
            )

    sb_anchor = _safe_int(anchors.get("sb_seat"))
    sb_conf = float(_safe_float(anchors.get("sb_seat_confidence")) or 0.0)
    if sb_anchor is not None:
        state.detected_sb_seat = int(sb_anchor)
        report["used"] = True
        report["applied_fields"].append("detected_sb_seat")
        if state.sb_seat is None and sb_conf >= 0.55:
            state.sb_seat = int(sb_anchor)
            report["applied_fields"].append("sb_seat")
            set_field_confidence(
                state,
                "sb_seat",
                status=ConfidenceStatus.DERIVED,
                score=sb_conf,
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )
        elif state.sb_seat is not None and int(state.sb_seat) != int(sb_anchor):
            update_hand_inference_state(
                state,
                InferenceEvent(
                    event_type="table_anchor_conflict_sb_seat",
                    street=str(state.street or "preflop"),
                    status=InferenceEventStatus.AMBIGUOUS,
                    reason_codes=[ReasonCode.CONFLICTING_TABLE_ANCHORS],
                    metadata={"state_sb_seat": int(state.sb_seat), "anchor_sb_seat": int(sb_anchor), "confidence": sb_conf},
                ),
            )

    detected_street = str(anchors.get("street") or "").strip().lower()
    street_conf = float(_safe_float(anchors.get("street_confidence")) or 0.0)
    if detected_street in BETTING_STREETS:
        state.detected_street = detected_street
        report["used"] = True
        report["applied_fields"].append("detected_street")
        if street_conf >= 0.55 and str(state.street or "preflop") == "preflop":
            state.street = detected_street
            report["applied_fields"].append("street")
            set_field_confidence(
                state,
                "street",
                status=ConfidenceStatus.DERIVED,
                score=street_conf,
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )

    detected_pot = _safe_int(anchors.get("current_pot"))
    pot_conf = float(_safe_float(anchors.get("pot_confidence")) or 0.0)
    if detected_pot is not None and detected_pot > 0:
        state.detected_pot = int(detected_pot)
        report["used"] = True
        report["applied_fields"].append("detected_pot")
        if pot_conf > 0 and pot_conf < 0.55:
            update_hand_inference_state(
                state,
                InferenceEvent(
                    event_type="table_anchor_pot_low_confidence",
                    street=str(state.street or "preflop"),
                    status=InferenceEventStatus.AMBIGUOUS,
                    reason_codes=[ReasonCode.LOW_CONFIDENCE_TABLE_SIGNAL],
                    metadata={"detected_pot": int(detected_pot), "confidence": pot_conf},
                ),
            )
        if state.start_pot is None and pot_conf >= 0.55:
            state.start_pot = int(detected_pot)
            report["applied_fields"].append("start_pot")
        if state.current_pot is None and pot_conf >= 0.55:
            state.current_pot = int(detected_pot)
            report["applied_fields"].append("current_pot")

    bet_map: Dict[int, int] = {}
    for seat_no, amount in dict(anchors.get("bet_amount_by_seat") or {}).items():
        seat_idx = _safe_int(seat_no)
        chips = _safe_int(amount)
        if seat_idx is None or chips is None or chips <= 0:
            continue
        bet_map[int(seat_idx)] = int(chips)
    if bet_map:
        state.detected_bet_amount_by_seat = dict(bet_map)
        report["used"] = True
        report["applied_fields"].append("detected_bet_amount_by_seat")
        if state.bb_seat is not None and int(state.bb_seat) in bet_map and state.bb_amount is None:
            state.bb_amount = int(bet_map[int(state.bb_seat)])
            report["applied_fields"].append("bb_amount")
            set_field_confidence(
                state,
                "bb_amount",
                status=ConfidenceStatus.DERIVED,
                score=0.6,
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )
        if state.sb_seat is not None and int(state.sb_seat) in bet_map and state.sb_amount is None:
            state.sb_amount = int(bet_map[int(state.sb_seat)])
            report["applied_fields"].append("sb_amount")
            set_field_confidence(
                state,
                "sb_amount",
                status=ConfidenceStatus.DERIVED,
                score=0.6,
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )
        if state.current_to_call is None and state.bb_amount is not None:
            state.current_to_call = int(max(0, state.bb_amount))
            report["applied_fields"].append("current_to_call")

    active_map: Dict[int, bool] = {}
    for seat_no, flag in dict(anchors.get("active_seat_signals") or {}).items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None:
            continue
        active_map[int(seat_idx)] = bool(flag)
    if active_map:
        state.detected_active_seat_signals = dict(active_map)
        report["used"] = True
        report["applied_fields"].append("detected_active_seat_signals")
        active_from_anchor = {int(seat_no) for seat_no, flag in active_map.items() if bool(flag)}
        if len(active_from_anchor) >= 2:
            state.active_seats = set(state.active_seats or set()) | set(active_from_anchor)
            state.active_player_count = len(state.active_seats)
            report["applied_fields"].append("active_seats")
            set_field_confidence(
                state,
                "active_seats",
                status=ConfidenceStatus.DERIVED,
                score=min(1.0, 0.6 + 0.05 * float(len(active_from_anchor))),
                reason_codes=[ReasonCode.DERIVED_FROM_TABLE_ANCHOR],
            )
        elif len(active_from_anchor) == 1:
            update_hand_inference_state(
                state,
                InferenceEvent(
                    event_type="table_anchor_active_seats_uncertain",
                    street=str(state.street or "preflop"),
                    status=InferenceEventStatus.AMBIGUOUS,
                    reason_codes=[ReasonCode.TABLE_SIGNAL_UNCERTAIN, ReasonCode.LOW_CONFIDENCE_TABLE_SIGNAL],
                    metadata={"active_seat_signals": sorted(active_from_anchor)},
                ),
            )

    cards_map: Dict[int, bool] = {}
    for seat_no, flag in dict(anchors.get("cards_present_by_seat") or {}).items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None:
            continue
        cards_map[int(seat_idx)] = bool(flag)
    if cards_map:
        state.detected_cards_present_by_seat = dict(cards_map)
        report["used"] = True
        report["applied_fields"].append("detected_cards_present_by_seat")

    action_highlight = _safe_int(anchors.get("action_highlight_seat"))
    action_conf = float(_safe_float(anchors.get("action_highlight_confidence")) or 0.0)
    if action_highlight is not None:
        state.detected_action_highlight_seat = int(action_highlight)
        report["used"] = True
        report["applied_fields"].append("detected_action_highlight_seat")
        if action_conf < 0.55:
            update_hand_inference_state(
                state,
                InferenceEvent(
                    event_type="table_anchor_action_highlight_low_confidence",
                    street=str(state.street or "preflop"),
                    status=InferenceEventStatus.AMBIGUOUS,
                    reason_codes=[ReasonCode.LOW_CONFIDENCE_TABLE_SIGNAL],
                    metadata={"seat_no": int(action_highlight), "confidence": action_conf},
                ),
            )

    return report


def _infer_skipped_actors_until(
    state: HandInferenceState,
    *,
    target_seat: int,
    street: str,
    report: Dict[str, Any],
) -> None:
    if state.next_actor_seat is None:
        return
    cycle = _active_cycle(state)
    if not cycle or int(target_seat) not in cycle or int(state.next_actor_seat) not in cycle:
        return

    cursor = int(state.next_actor_seat)
    guard = 0
    max_guard = len(cycle) + 1
    while cursor != int(target_seat) and guard < max_guard:
        guard += 1
        if int(cursor) in state.folded_seats:
            nxt = _next_active_seat(state, int(cursor))
            if nxt is None:
                break
            cursor = int(nxt)
            continue

        needed_call = max(0, int(state.current_to_call or 0) - _invested_on_street(state, int(cursor), street))
        actor_name = state.seat_to_player.get(int(cursor))

        if street == "preflop":
            if needed_call > 0:
                inferred_type = "folds"
            else:
                inferred_type = "checks" if (state.bb_seat is not None and int(cursor) == int(state.bb_seat) and not state.opened_aggression) else "folds"
        else:
            if not state.opened_aggression and needed_call == 0:
                inferred_type = "checks"
            elif state.opened_aggression and needed_call > 0:
                inferred_type = "ambiguous"
            else:
                inferred_type = "ambiguous"

        if inferred_type == "ambiguous":
            ambiguous = InferenceEvent(
                event_type="action_gap_ambiguous",
                street=street,
                actor=actor_name,
                seat_no=int(cursor),
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.DERIVED_FROM_ACTOR_ORDER],
                metadata={"issue": "skipped_actor_with_no_safe_forced_action"},
            )
            update_hand_inference_state(state, ambiguous)
            report["ambiguous_gap_events"] = int(report.get("ambiguous_gap_events", 0) or 0) + 1
        else:
            if not _event_exists(state, event_type=inferred_type, street=street, seat_no=int(cursor)):
                derived = DerivedEvent(
                    event_type=inferred_type,
                    street=street,
                    actor=actor_name,
                    seat_no=int(cursor),
                    amount=None,
                    reason_codes=[ReasonCode.DERIVED_FROM_ACTOR_ORDER, ReasonCode.DERIVED_FROM_REMAINING_ACTIVE],
                    metadata={"generated_by": "inference_gap_fill"},
                )
                legality = check_event_legality_skeleton(state, derived)
                if legality.is_legal:
                    update_hand_inference_state(state, derived)
                    _apply_event_to_state(state, derived)
                    if street == "preflop":
                        report["derived_preflop_gap_events"] = int(report.get("derived_preflop_gap_events", 0) or 0) + 1
                    else:
                        report["derived_postflop_gap_events"] = int(report.get("derived_postflop_gap_events", 0) or 0) + 1
                else:
                    ambiguous = InferenceEvent(
                        event_type="gap_event_illegal",
                        street=street,
                        actor=actor_name,
                        seat_no=int(cursor),
                        status=InferenceEventStatus.AMBIGUOUS,
                        reason_codes=list(legality.reason_codes),
                    )
                    update_hand_inference_state(state, ambiguous)
                    report["ambiguous_gap_events"] = int(report.get("ambiguous_gap_events", 0) or 0) + 1

        nxt = _next_active_seat(state, int(cursor))
        if nxt is None:
            break
        cursor = int(nxt)


def _infer_ambiguous_action_candidate(
    state: HandInferenceState,
    *,
    raw_event: Dict[str, Any],
    street: str,
    report: Dict[str, Any],
    anchor_snapshot: Optional[Dict[str, Any]] = None,
) -> None:
    candidates = build_actor_candidates_skeleton(state, next_actor_hint=state.next_actor_seat)
    amount = _safe_int(raw_event.get("amount"))
    event_type_hint = _normalize_action_type(raw_event.get("event_type"))

    anchor_action_seat = None
    anchor_action_conf = 0.0
    if isinstance(anchor_snapshot, dict):
        anchor_action_seat = _safe_int(anchor_snapshot.get("action_highlight_seat"))
        anchor_action_conf = float(_safe_float(anchor_snapshot.get("action_highlight_confidence")) or 0.0)
    if anchor_action_seat is not None and anchor_action_conf >= 0.55:
        if int(anchor_action_seat) in set(candidates):
            candidates = [int(anchor_action_seat)]
            report["narrowed_by_action_highlight"] = int(report.get("narrowed_by_action_highlight", 0) or 0) + 1

    if not candidates:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="unresolved_action_no_candidates",
                street=street,
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.DERIVED_FROM_REMAINING_ACTIVE],
                metadata={"event_type_hint": event_type_hint},
            ),
        )
        report["ambiguous_events"] = int(report.get("ambiguous_events", 0) or 0) + 1
        return

    if len(candidates) > 1:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="unresolved_action_multiple_candidates",
                street=street,
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.DERIVED_FROM_REMAINING_ACTIVE],
                metadata={"candidates": list(candidates), "event_type_hint": event_type_hint},
            ),
        )
        report["ambiguous_events"] = int(report.get("ambiguous_events", 0) or 0) + 1
        return

    seat_no = int(candidates[0])
    actor_name = state.seat_to_player.get(int(seat_no))
    needed_call = max(0, int(state.current_to_call or 0) - _invested_on_street(state, seat_no, street))
    delta_raw = _raw_delta_for_event(
        state,
        event_type=(event_type_hint if event_type_hint in ACTION_EVENT_TYPES else "calls"),
        street=street,
        seat_no=seat_no,
        amount=amount,
    )
    anchor_delta: Optional[int] = None
    anchor_pot = None
    if isinstance(anchor_snapshot, dict):
        anchor_pot = _safe_int(anchor_snapshot.get("current_pot"))
    if anchor_pot is not None and state.current_pot is not None:
        anchor_delta = int(anchor_pot) - int(state.current_pot)
        if anchor_delta < 0:
            anchor_delta = None

    delta = delta_raw
    delta_source = "event_amount"
    if delta is None and anchor_delta is not None:
        delta = int(anchor_delta)
        delta_source = "table_pot_delta"
    if delta_raw is not None and anchor_delta is not None and int(delta_raw) != int(anchor_delta):
        report["delta_source_conflicts"] = int(report.get("delta_source_conflicts", 0) or 0) + 1
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="table_anchor_pot_delta_conflict",
                street=street,
                actor=actor_name,
                seat_no=int(seat_no),
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.CONFLICTING_TABLE_ANCHORS, ReasonCode.DERIVED_FROM_POT_DELTA],
                metadata={"event_delta": int(delta_raw), "anchor_delta": int(anchor_delta)},
            ),
        )

    inferred_action = _classify_action_from_delta(
        street=street,
        actor_is_bb=(state.bb_seat is not None and int(seat_no) == int(state.bb_seat)),
        round_unopened=not bool(state.opened_aggression),
        delta=delta,
        needed_call=needed_call,
    )

    if inferred_action in {"ambiguous", "invalid"}:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="unresolved_action_delta_ambiguous",
                street=street,
                actor=actor_name,
                seat_no=int(seat_no),
                amount=amount,
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=[ReasonCode.DERIVED_FROM_POT_DELTA],
                metadata={"delta": delta, "needed_call": needed_call, "delta_source": delta_source},
            ),
        )
        report["ambiguous_events"] = int(report.get("ambiguous_events", 0) or 0) + 1
        return

    derived_reason_codes = [ReasonCode.DERIVED_FROM_POT_DELTA, ReasonCode.DERIVED_FROM_REMAINING_ACTIVE]
    if delta_source == "table_pot_delta" or (anchor_action_seat is not None and len(candidates) == 1 and int(candidates[0]) == int(anchor_action_seat)):
        derived_reason_codes.append(ReasonCode.DERIVED_FROM_TABLE_ANCHOR)

    derived = DerivedEvent(
        event_type=str(inferred_action),
        street=street,
        actor=actor_name,
        seat_no=int(seat_no),
        amount=(int(amount) if amount is not None else None),
        reason_codes=derived_reason_codes,
        metadata={
            "delta": delta,
            "needed_call": needed_call,
            "generated_by": "ambiguous_action_solver",
            "delta_source": delta_source,
        },
    )
    legality = check_event_legality_skeleton(state, derived)
    if legality.is_legal:
        update_hand_inference_state(state, derived)
        _apply_event_to_state(state, derived)
        report["derived_from_ambiguous"] = int(report.get("derived_from_ambiguous", 0) or 0) + 1
    else:
        update_hand_inference_state(
            state,
            InferenceEvent(
                event_type="unresolved_action_illegal_candidate",
                street=street,
                actor=actor_name,
                seat_no=int(seat_no),
                amount=amount,
                status=InferenceEventStatus.AMBIGUOUS,
                reason_codes=list(legality.reason_codes),
            ),
        )
        report["ambiguous_events"] = int(report.get("ambiguous_events", 0) or 0) + 1


def _collect_source_events(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    internal = dict(hand.get("_internal") or {})
    events = [row for row in list(internal.get("all_events") or []) if isinstance(row, dict)]
    if events:
        events.sort(key=lambda row: _event_index(row, 0))
        return events

    # Finalized hands may not carry `_internal`. Reconstruct a conservative
    # source stream from serialized hand buckets so merge-level re-inference can
    # reuse bridged anchors without re-running full assembly.
    fallback_events: List[Dict[str, Any]] = []
    seen: set[Tuple[Any, ...]] = set()

    def _append_event(raw_event: Any, *, default_street: str) -> None:
        if not isinstance(raw_event, dict):
            return
        row = dict(raw_event)
        if not str(row.get("event_type") or "").strip():
            return
        street = str(row.get("street") or "").strip().lower()
        if street not in BETTING_STREETS and street != "showdown":
            row["street"] = str(default_street)
        row["source"] = dict(row.get("source") or {})
        sig = (
            str(row.get("event_type") or "").strip().lower(),
            _safe_int((row.get("source") or {}).get("event_index")),
            _safe_int((row.get("source") or {}).get("line_index")),
            str(row.get("actor") or row.get("actor_raw") or "").strip(),
            _safe_int(row.get("amount")),
        )
        if sig in seen:
            return
        seen.add(sig)
        fallback_events.append(row)

    for key, street in (
        ("forced_bets", "preflop"),
        ("preflop_events", "preflop"),
        ("flop_events", "flop"),
        ("turn_events", "turn"),
        ("river_events", "river"),
        ("showdown_events", "showdown"),
        ("winner_events", "showdown"),
        ("uncalled_bet_returned_events", "showdown"),
    ):
        for item in list(hand.get(key) or []):
            _append_event(item, default_street=street)

    for marker_key, street in (("flop_marker", "flop"), ("turn_marker", "turn"), ("river_marker", "river")):
        marker = hand.get(marker_key)
        if isinstance(marker, dict):
            _append_event(marker, default_street=street)

    fallback_events.sort(key=lambda row: _event_index(row, 0))
    return fallback_events


def _build_deep_path_precheck(
    *,
    hand: Dict[str, Any],
    state: HandInferenceState,
    source_events: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    anchors = dict(hand.get("table_anchor_signals") or {})
    anchor_strength = bool(
        _safe_int(anchors.get("bb_seat")) is not None
        or _safe_int(anchors.get("sb_seat")) is not None
        or _safe_int(anchors.get("current_pot")) is not None
        or _safe_int(anchors.get("action_highlight_seat")) is not None
        or bool(dict(anchors.get("bet_amount_by_seat") or {}))
        or bool(dict(anchors.get("active_seat_signals") or {}))
        or bool(dict(state.anchor_by_merge_frame_pos or {}))
    )

    action_events = [row for row in list(source_events or []) if _event_type(row) in ACTION_EVENT_TYPES]
    unresolved_action_events = [
        row
        for row in action_events
        if bool(row.get("unresolved_actor"))
        or (
            _event_type(row) in {"calls", "raises_to", "bets", "is_all_in"}
            and _safe_int(row.get("amount")) is None
        )
    ]
    actor_order_context_ready = bool(
        state.next_actor_seat is not None
        or state.bb_seat is not None
        or state.sb_seat is not None
    )

    enable_gap_fill = bool(action_events) and bool(actor_order_context_ready)
    enable_ambiguous_solver = bool(unresolved_action_events) and bool(anchor_strength)
    can_attempt_derived = bool(enable_gap_fill or enable_ambiguous_solver)

    skip_reasons: List[str] = []
    if not anchor_strength:
        skip_reasons.append("insufficient_anchor_data_for_deep_rescue")
    if not unresolved_action_events:
        skip_reasons.append("no_unresolved_action_candidates")
    if not action_events:
        skip_reasons.append("no_action_events_in_source_stream")
    if not actor_order_context_ready:
        skip_reasons.append("actor_order_context_missing")
    if can_attempt_derived:
        skip_reasons = []

    return {
        "anchor_strength": bool(anchor_strength),
        "action_events_count": int(len(action_events)),
        "unresolved_action_events_count": int(len(unresolved_action_events)),
        "enable_gap_fill": bool(enable_gap_fill),
        "enable_ambiguous_solver": bool(enable_ambiguous_solver),
        "can_attempt_derived": bool(can_attempt_derived),
        "skip_reasons": skip_reasons,
    }


def _build_initial_state(hand: Dict[str, Any]) -> HandInferenceState:
    bridge_state = dict(hand.get("inference_bridge_state") or {})
    canonical_start = (
        dict(hand.get("canonical_hand_start_state") or {})
        if isinstance(hand.get("canonical_hand_start_state"), dict)
        else {}
    )
    seat_map_source = canonical_start.get("seat_to_player") or hand.get("seat_map") or {}
    seat_map = {int(k): str(v) for k, v in dict(seat_map_source).items() if str(v or "").strip()}
    bridge_seat_map = {
        int(k): str(v)
        for k, v in dict(bridge_state.get("seat_to_player") or {}).items()
        if _safe_int(k) is not None and str(v or "").strip()
    }
    if not seat_map and bridge_seat_map:
        seat_map = dict(bridge_seat_map)
    elif bridge_seat_map:
        for seat_no, player in bridge_seat_map.items():
            seat_map.setdefault(int(seat_no), str(player))

    active_names = [
        str(p)
        for p in list(
            canonical_start.get("active_players")
            or hand.get("active_players_at_hand_start")
            or []
        )
        if str(p or "").strip()
    ]
    active_seats = [seat for seat, name in seat_map.items() if name in set(active_names)]
    if not active_seats:
        active_seats = sorted(seat_map.keys())
    if len(active_seats) < 2:
        bridged_active = sorted(
            {
                int(v)
                for v in list(bridge_state.get("active_seats") or [])
                if _safe_int(v) is not None
            }
        )
        if len(bridged_active) >= 2:
            active_seats = list(bridged_active)

    blinds = dict(hand.get("blinds") or {})
    sb_amount = _safe_int((canonical_start.get("small_blind") or {}).get("amount"))
    bb_amount = _safe_int((canonical_start.get("big_blind") or {}).get("amount"))
    ante_amount = _safe_int((canonical_start.get("ante") or {}).get("unit_amount"))
    if sb_amount is None:
        sb_amount = _safe_int(blinds.get("small_blind"))
    if bb_amount is None:
        bb_amount = _safe_int(blinds.get("big_blind"))
    if ante_amount is None:
        ante_amount = _safe_int(hand.get("ante"))
    if sb_amount is None:
        sb_amount = _safe_int(bridge_state.get("sb_amount"))
    if bb_amount is None:
        bb_amount = _safe_int(bridge_state.get("bb_amount"))

    forced_rows = [
        row
        for row in list(
            canonical_start.get("forced_bets") or hand.get("forced_bets") or []
        )
        if isinstance(row, dict)
    ]
    start_pot = 0
    has_start_pot = False
    for row in forced_rows:
        amount = _safe_int(row.get("amount"))
        if amount is None:
            continue
        has_start_pot = True
        start_pot += int(amount)

    state = initialize_hand_inference_state(
        hand_id=str(hand.get("hand_id") or "") or None,
        street="preflop",
        start_pot=(int(start_pot) if has_start_pot else None),
        current_pot=(int(start_pot) if has_start_pot else None),
        seat_to_player=seat_map,
        active_seats=active_seats,
        folded_seats=[],
        button_seat=_safe_int(canonical_start.get("button_seat")),
        sb_seat=(
            _safe_int((canonical_start.get("small_blind") or {}).get("seat"))
            if canonical_start
            else _safe_int(bridge_state.get("sb_seat"))
        ),
        bb_seat=(
            _safe_int((canonical_start.get("big_blind") or {}).get("seat"))
            if canonical_start
            else _safe_int(bridge_state.get("bb_seat"))
        ),
        sb_amount=sb_amount,
        bb_amount=bb_amount,
        ante_amount=ante_amount,
        current_to_call=bb_amount if bb_amount is not None else 0,
    )

    for row in forced_rows:
        et = _event_type(row)
        seat_no = _safe_int(row.get("actor_seat"))
        if et == "posts_small_blind" and seat_no is not None:
            state.sb_seat = int(seat_no)
        elif et == "posts_big_blind" and seat_no is not None:
            state.bb_seat = int(seat_no)

    if state.bb_seat is None and _safe_int(bridge_state.get("bb_seat")) is not None:
        state.bb_seat = int(_safe_int(bridge_state.get("bb_seat")) or 0)
    if state.sb_seat is None and _safe_int(bridge_state.get("sb_seat")) is not None:
        state.sb_seat = int(_safe_int(bridge_state.get("sb_seat")) or 0)

    bridge_anchor_by_merge = dict(bridge_state.get("anchor_by_merge_frame_pos") or {})
    if bridge_anchor_by_merge:
        normalized_anchor_by_merge: Dict[int, Dict[str, Any]] = {}
        for key, value in bridge_anchor_by_merge.items():
            merge_pos = _safe_int(key)
            if merge_pos is None or not isinstance(value, dict):
                continue
            normalized_anchor_by_merge[int(merge_pos)] = dict(value)
        if normalized_anchor_by_merge:
            state.anchor_by_merge_frame_pos = normalized_anchor_by_merge

    bridge_active_signals = {
        int(k): bool(v)
        for k, v in dict(bridge_state.get("active_seat_signals") or {}).items()
        if _safe_int(k) is not None
    }
    if bridge_active_signals:
        state.detected_active_seat_signals = dict(bridge_active_signals)
        state.active_seats = set(state.active_seats or set()) | {
            int(seat_no) for seat_no, flag in bridge_active_signals.items() if bool(flag)
        }
        if state.active_seats:
            state.active_player_count = len(state.active_seats)

    bridge_bet_map = {
        int(k): int(v)
        for k, v in dict(bridge_state.get("bet_amount_by_seat") or {}).items()
        if _safe_int(k) is not None and _safe_int(v) is not None
    }
    if bridge_bet_map:
        state.detected_bet_amount_by_seat = dict(bridge_bet_map)
        if state.bb_seat is not None and int(state.bb_seat) in bridge_bet_map and state.bb_amount is None:
            state.bb_amount = int(bridge_bet_map[int(state.bb_seat)])
        if state.sb_seat is not None and int(state.sb_seat) in bridge_bet_map and state.sb_amount is None:
            state.sb_amount = int(bridge_bet_map[int(state.sb_seat)])
        if state.current_to_call is None and state.bb_amount is not None:
            state.current_to_call = int(max(0, state.bb_amount))

    bridge_issues = [str(v) for v in list(bridge_state.get("issues") or []) if str(v).strip()]
    if bridge_issues:
        state.anchor_issues = sorted(set(list(state.anchor_issues or []) + bridge_issues))

    bridge_unlock = dict(bridge_state.get("preflop_unlock") or {})
    if state.next_actor_seat is None and _safe_int(bridge_unlock.get("next_actor_seat")) is not None:
        state.next_actor_seat = int(_safe_int(bridge_unlock.get("next_actor_seat")) or 0)

    return state


def run_hand_inference_layer(hand: Dict[str, Any]) -> Dict[str, Any]:
    """Build additive inference-layer artifact for an assembled hand."""

    state = _build_initial_state(hand)

    reports: Dict[str, Any] = {
        "table_anchor_bridge": {},
        "forced_bets": {},
        "positions_and_order": {},
        "preflop_inference": {"derived_preflop_gap_events": 0, "ambiguous_gap_events": 0},
        "postflop_inference": {"derived_postflop_gap_events": 0, "ambiguous_gap_events": 0},
        "ambiguous_solver": {"derived_from_ambiguous": 0, "ambiguous_events": 0, "narrowed_by_action_highlight": 0},
    }
    consistency: Dict[str, Any] = {
        "matches": 0,
        "conflicts": 0,
        "conflict_rows": [],
        "derived_fallback_applied": 0,
        "direct_weak_inferred_strong": 0,
    }

    reports["table_anchor_bridge"] = _bridge_table_anchors_into_state(state, hand)
    canonical_start = hand.get("canonical_hand_start_state")
    if isinstance(canonical_start, dict) and canonical_start.get("fingerprint"):
        reports["forced_bets"] = infer_forced_bets(state, diagnostic_only=True)
        reports["forced_bets"].update(
            {
                "canonical_fingerprint": canonical_start.get("fingerprint"),
                "competing_canonical_state_created": False,
                "late_evidence_disposition": "DIAGNOSTIC_OR_REBUILD_REQUIRED",
            }
        )
        reports["positions_and_order"] = {
            "source": "canonical_hand_start_state",
            "button_seat": canonical_start.get("button_seat"),
            "small_blind_seat": (
                canonical_start.get("small_blind") or {}
            ).get("seat"),
            "big_blind_seat": (
                canonical_start.get("big_blind") or {}
            ).get("seat"),
            "preflop_order": list(
                (canonical_start.get("positions") or {}).get("preflop_order")
                or []
            ),
            "postflop_order": list(
                (canonical_start.get("positions") or {}).get("postflop_order")
                or []
            ),
            "late_state_rewrite_allowed": False,
        }
    else:
        pre_forced_order = _derive_positions_and_order(state)
        reports["forced_bets"] = infer_forced_bets(state)
        reports["positions_and_order"] = _derive_positions_and_order(state)
        reports["positions_and_order"]["pre_forced"] = pre_forced_order

    source_events = _collect_source_events(hand)
    anchor_by_merge_pos = dict(state.anchor_by_merge_frame_pos or {})
    deep_path_precheck = _build_deep_path_precheck(
        hand=hand,
        state=state,
        source_events=source_events,
    )
    reports["runtime_precheck"] = deep_path_precheck

    # Replay direct stream and add fallback-derived events when needed.
    for raw in source_events:
        event_type = _event_type(raw)
        if not event_type:
            continue

        street = _event_street(raw, state.street)
        source_payload = dict(raw.get("source") or {})
        merge_frame_pos = _safe_int(source_payload.get("merge_frame_pos"))
        anchor_snapshot = (
            dict(anchor_by_merge_pos.get(int(merge_frame_pos)) or {})
            if merge_frame_pos is not None and int(merge_frame_pos) in anchor_by_merge_pos
            else None
        )

        unresolved_actor = bool(raw.get("unresolved_actor"))
        unresolved_amount = bool(event_type in (FORCED_EVENT_TYPES | {"calls", "raises_to", "bets", "is_all_in"}) and raw.get("amount") is None)
        was_inferred = bool(raw.get("inferred"))

        status = InferenceEventStatus.CONFIRMED
        if unresolved_actor or unresolved_amount:
            status = InferenceEventStatus.AMBIGUOUS
        elif was_inferred:
            status = InferenceEventStatus.DERIVED

        actor = str(raw.get("actor") or "").strip() or None
        seat_no = _seat_for_actor(state, actor, _safe_int(raw.get("actor_seat")))
        amount = _safe_int(raw.get("amount"))

        if (
            bool(deep_path_precheck.get("enable_gap_fill"))
            and event_type in ACTION_EVENT_TYPES
            and seat_no is not None
            and state.next_actor_seat is not None
        ):
            if int(seat_no) != int(state.next_actor_seat):
                if street == "preflop":
                    _infer_skipped_actors_until(state, target_seat=int(seat_no), street=street, report=reports["preflop_inference"])
                elif street in {"flop", "turn", "river"}:
                    _infer_skipped_actors_until(state, target_seat=int(seat_no), street=street, report=reports["postflop_inference"])

        event_payload = InferenceEvent(
            event_type=event_type,
            street=street,
            actor=actor,
            seat_no=seat_no,
            amount=amount,
            status=status,
            source_ref=str((raw.get("source") or {}).get("line_hash") or (raw.get("source") or {}).get("event_index") or "") or None,
            metadata={
                "event_index": _safe_int((raw.get("source") or {}).get("event_index")),
                "raw_line": (raw.get("source") or {}).get("raw_line"),
                "unresolved_actor": bool(unresolved_actor),
                "unresolved_amount": bool(unresolved_amount),
                "merge_frame_pos": merge_frame_pos,
            },
        )
        if was_inferred:
            event_payload.reason_codes = [ReasonCode.DERIVED_FROM_ACTOR_ORDER]

        consistency_probe: Optional[Dict[str, Any]] = None
        if status == InferenceEventStatus.CONFIRMED and event_type in ACTION_EVENT_TYPES and seat_no is not None:
            needed_call = max(0, int(state.current_to_call or 0) - _invested_on_street(state, int(seat_no), street))
            delta = _raw_delta_for_event(state, event_type=event_type, street=street, seat_no=int(seat_no), amount=amount)
            inferred_type = _classify_action_from_delta(
                street=street,
                actor_is_bb=(state.bb_seat is not None and int(seat_no) == int(state.bb_seat)),
                round_unopened=not bool(state.opened_aggression),
                delta=delta,
                needed_call=needed_call,
            )
            consistency_probe = {
                "needed_call": int(needed_call),
                "delta": delta,
                "inferred_type": str(inferred_type),
            }

        update_hand_inference_state(state, event_payload)

        if status != InferenceEventStatus.AMBIGUOUS:
            _apply_event_to_state(state, event_payload)

        if consistency_probe is not None:
            needed_call = int(consistency_probe.get("needed_call") or 0)
            delta = consistency_probe.get("delta")
            inferred_type = str(consistency_probe.get("inferred_type") or "")
            direct_norm = _normalize_action_type(event_type)
            if inferred_type not in {"ambiguous", "invalid", "is_all_in"}:
                if direct_norm == inferred_type or direct_norm == "is_all_in":
                    consistency["matches"] = int(consistency["matches"]) + 1
                else:
                    consistency["conflicts"] = int(consistency["conflicts"]) + 1
                    consistency["conflict_rows"].append(
                        {
                            "event_index": _safe_int((raw.get("source") or {}).get("event_index")),
                            "street": street,
                            "actor": actor,
                            "direct_event_type": direct_norm,
                            "inferred_event_type": inferred_type,
                            "delta": delta,
                            "needed_call": needed_call,
                        }
                    )

        if (
            bool(deep_path_precheck.get("enable_ambiguous_solver"))
            and status == InferenceEventStatus.AMBIGUOUS
            and event_type in ACTION_EVENT_TYPES
        ):
            before_derived = int(reports["ambiguous_solver"].get("derived_from_ambiguous", 0) or 0)
            _infer_ambiguous_action_candidate(
                state,
                raw_event=raw,
                street=street,
                report=reports["ambiguous_solver"],
                anchor_snapshot=anchor_snapshot,
            )
            after_derived = int(reports["ambiguous_solver"].get("derived_from_ambiguous", 0) or 0)
            if after_derived > before_derived:
                consistency["derived_fallback_applied"] = int(consistency.get("derived_fallback_applied", 0) or 0) + int(after_derived - before_derived)
                consistency["direct_weak_inferred_strong"] = int(consistency.get("direct_weak_inferred_strong", 0) or 0) + int(after_derived - before_derived)

        if event_type in STREET_MARKERS:
            target_street = STREET_MARKERS[event_type]
            state.street = target_street
            state.current_to_call = 0
            state.opened_aggression = False
            if reports["positions_and_order"].get("postflop_first_actor_seat") is not None:
                state.next_actor_seat = int(reports["positions_and_order"]["postflop_first_actor_seat"])

    if consistency["matches"] > 0:
        set_field_confidence(
            state,
            "consistency_matches",
            status=ConfidenceStatus.DERIVED,
            score=min(1.0, 0.5 + (0.02 * int(consistency["matches"]))),
            reason_codes=[ReasonCode.DERIVED_FROM_POT_DELTA],
            note="direct and delta-based inference aligned",
        )

    if consistency["conflicts"] > 0:
        set_field_confidence(
            state,
            "consistency_conflicts",
            status=ConfidenceStatus.AMBIGUOUS,
            score=max(0.0, 0.8 - (0.05 * int(consistency["conflicts"]))),
            reason_codes=[ReasonCode.DERIVED_FROM_POT_DELTA],
            note="direct and delta-based inference conflict",
        )

    return {
        "enabled": True,
        "version": "1.0.0",
        "confirmed_events": [_to_serializable_event(ev) for ev in list(state.confirmed_events or [])],
        "derived_events": [_to_serializable_event(ev) for ev in list(state.derived_events or [])],
        "ambiguous_events": [_to_serializable_event(ev) for ev in list(state.ambiguous_events or [])],
        "state": _to_serializable_state(state),
        "reports": reports,
        "consistency": consistency,
    }

"""Step-1 helper API for inference-layer state scaffolding."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from app.inference.models import (
    ConfidenceFlag,
    ConfidenceStatus,
    DerivedEvent,
    HandInferenceState,
    InferenceEvent,
    InferenceEventStatus,
    LegalityCheckResult,
    ReasonCode,
)


def _normalize_reason_codes(reason_codes: Optional[Sequence[Union[ReasonCode, str]]]) -> List[ReasonCode]:
    out: List[ReasonCode] = []
    for item in reason_codes or []:
        if isinstance(item, ReasonCode):
            out.append(item)
            continue
        raw = str(item or "").strip()
        if not raw:
            continue
        try:
            out.append(ReasonCode(raw))
        except ValueError:
            continue
    return out


def _resolve_actor_seat(state: HandInferenceState, event: InferenceEvent) -> Optional[int]:
    if event.seat_no is not None:
        return int(event.seat_no)
    actor = str(event.actor or "").strip()
    if not actor:
        return None
    for seat_no, player in state.seat_to_player.items():
        if str(player or "").strip() == actor:
            return int(seat_no)
    return None


def _to_confidence_status(event_status: InferenceEventStatus) -> ConfidenceStatus:
    if event_status == InferenceEventStatus.CONFIRMED:
        return ConfidenceStatus.CONFIRMED
    if event_status == InferenceEventStatus.DERIVED:
        return ConfidenceStatus.DERIVED
    if event_status == InferenceEventStatus.AMBIGUOUS:
        return ConfidenceStatus.AMBIGUOUS
    return ConfidenceStatus.UNKNOWN


def _next_event_id(state: HandInferenceState, status: InferenceEventStatus) -> str:
    if status == InferenceEventStatus.CONFIRMED:
        index = len(state.confirmed_events) + 1
    elif status == InferenceEventStatus.DERIVED:
        index = len(state.derived_events) + 1
    else:
        index = len(state.ambiguous_events) + 1
    return f"{status.value}:{index}"


def _parse_event_status(raw_status: Any) -> InferenceEventStatus:
    raw = str(raw_status or InferenceEventStatus.CONFIRMED.value).strip().lower()
    try:
        return InferenceEventStatus(raw)
    except ValueError:
        return InferenceEventStatus.AMBIGUOUS


def _coerce_event(
    event: Union[InferenceEvent, Dict[str, Any]],
    *,
    status: Optional[InferenceEventStatus] = None,
    reason_codes: Optional[Sequence[Union[ReasonCode, str]]] = None,
) -> InferenceEvent:
    if isinstance(event, InferenceEvent):
        ev = event
    else:
        ev = InferenceEvent(
            event_type=str(event.get("event_type") or "").strip(),
            street=str(event.get("street") or "preflop").strip().lower() or "preflop",
            actor=str(event.get("actor") or "").strip() or None,
            seat_no=int(event["seat_no"]) if event.get("seat_no") is not None else None,
            amount=int(event["amount"]) if event.get("amount") is not None else None,
            status=_parse_event_status(event.get("status")),
            event_id=str(event.get("event_id") or "").strip() or None,
            source_ref=str(event.get("source_ref") or "").strip() or None,
            metadata=dict(event.get("metadata") or {}),
        )
        ev.reason_codes = _normalize_reason_codes(event.get("reason_codes"))
        raw_status = str(event.get("status") or "").strip().lower()
        if raw_status and raw_status not in {item.value for item in InferenceEventStatus}:
            ev.reason_codes.append(ReasonCode.STATE_UPDATE_UNKNOWN_STATUS)
    if status is not None:
        ev.status = status
    extra_codes = _normalize_reason_codes(reason_codes)
    if extra_codes:
        ev.reason_codes = list(ev.reason_codes) + list(extra_codes)
    return ev


def initialize_hand_inference_state(
    *,
    hand_id: Optional[str] = None,
    street: str = "preflop",
    start_pot: Optional[int] = None,
    current_pot: Optional[int] = None,
    seat_to_player: Optional[Dict[int, str]] = None,
    active_seats: Optional[Iterable[int]] = None,
    folded_seats: Optional[Iterable[int]] = None,
    button_seat: Optional[int] = None,
    sb_seat: Optional[int] = None,
    bb_seat: Optional[int] = None,
    sb_amount: Optional[int] = None,
    bb_amount: Optional[int] = None,
    ante_amount: Optional[int] = None,
    current_to_call: Optional[int] = None,
) -> HandInferenceState:
    """Initialize hand-level inference state skeleton."""

    seat_map = {int(k): str(v) for k, v in dict(seat_to_player or {}).items() if str(v or "").strip()}
    active = {int(seat) for seat in active_seats} if active_seats is not None else set(seat_map.keys())
    folded = {int(seat) for seat in (folded_seats or [])}
    normalized_active = set(active) - set(folded)
    state = HandInferenceState(
        hand_id=str(hand_id) if hand_id is not None else None,
        street=str(street or "preflop").strip().lower() or "preflop",
        start_pot=int(start_pot) if start_pot is not None else None,
        current_pot=int(current_pot) if current_pot is not None else (int(start_pot) if start_pot is not None else None),
        seat_to_player=seat_map,
        active_seats=normalized_active,
        active_player_count=(len(normalized_active) if normalized_active else None),
        folded_seats=folded,
        button_seat=int(button_seat) if button_seat is not None else None,
        sb_seat=int(sb_seat) if sb_seat is not None else None,
        bb_seat=int(bb_seat) if bb_seat is not None else None,
        sb_amount=int(sb_amount) if sb_amount is not None else None,
        bb_amount=int(bb_amount) if bb_amount is not None else None,
        ante_amount=int(ante_amount) if ante_amount is not None else None,
        current_to_call=int(current_to_call) if current_to_call is not None else None,
    )
    for seat in state.active_seats | state.folded_seats:
        state.invested_by_seat_by_street[int(seat)] = {}
    return state


def set_field_confidence(
    state: HandInferenceState,
    field_name: str,
    *,
    status: ConfidenceStatus,
    score: Optional[float] = None,
    reason_codes: Optional[Sequence[Union[ReasonCode, str]]] = None,
    note: Optional[str] = None,
) -> ConfidenceFlag:
    """Set confidence for an inference-state field."""

    flag = ConfidenceFlag(
        status=status,
        score=float(score) if score is not None else None,
        reason_codes=_normalize_reason_codes(reason_codes),
        note=str(note) if note is not None else None,
    )
    state.field_confidence[str(field_name)] = flag
    return flag


def update_hand_inference_state(
    state: HandInferenceState,
    event: Union[InferenceEvent, Dict[str, Any]],
    *,
    status: Optional[InferenceEventStatus] = None,
    reason_codes: Optional[Sequence[Union[ReasonCode, str]]] = None,
    confidence_score: Optional[float] = None,
) -> InferenceEvent:
    """Append an event into confirmed/derived/ambiguous state buckets."""

    ev = _coerce_event(event, status=status, reason_codes=reason_codes)
    if not ev.event_id:
        ev.event_id = _next_event_id(state, ev.status)
    if ev.status == InferenceEventStatus.CONFIRMED:
        state.confirmed_events.append(ev)
    elif ev.status == InferenceEventStatus.DERIVED:
        if not isinstance(ev, DerivedEvent):
            ev = DerivedEvent(**ev.__dict__)
        state.derived_events.append(ev)
    elif ev.status == InferenceEventStatus.AMBIGUOUS:
        state.ambiguous_events.append(ev)
    else:
        ev.status = InferenceEventStatus.AMBIGUOUS
        ev.reason_codes.append(ReasonCode.STATE_UPDATE_UNKNOWN_STATUS)
        state.ambiguous_events.append(ev)
    event_flag = ConfidenceFlag(
        status=_to_confidence_status(ev.status),
        score=float(confidence_score) if confidence_score is not None else ev.confidence.score,
        reason_codes=list(ev.reason_codes),
    )
    state.event_confidence[str(ev.event_id)] = event_flag

    event_type = str(ev.event_type or "").strip().lower()
    if event_type in {"fold", "folds"}:
        seat_no = _resolve_actor_seat(state, ev)
        if seat_no is not None:
            state.folded_seats.add(int(seat_no))
            state.active_seats.discard(int(seat_no))
            if state.active_seats:
                state.active_player_count = len(state.active_seats)
            elif state.active_player_count is not None:
                state.active_player_count = max(0, int(state.active_player_count) - 1)
    return ev


def check_event_legality_skeleton(
    state: HandInferenceState,
    event: Union[InferenceEvent, Dict[str, Any]],
) -> LegalityCheckResult:
    """Basic legality skeleton with only safe and obvious checks."""

    ev = _coerce_event(event)
    reasons: List[ReasonCode] = []
    if ev.amount is not None and int(ev.amount) < 0:
        reasons.append(ReasonCode.LEGALITY_NEGATIVE_AMOUNT)
    seat_no = _resolve_actor_seat(state, ev)
    if seat_no is not None:
        if int(seat_no) in state.folded_seats:
            reasons.append(ReasonCode.LEGALITY_ACTOR_ALREADY_FOLDED)
        elif int(seat_no) not in state.active_seats:
            reasons.append(ReasonCode.LEGALITY_ACTOR_NOT_ACTIVE)
    if reasons:
        return LegalityCheckResult(is_legal=False, checked=True, reason_codes=reasons)
    return LegalityCheckResult(
        is_legal=True,
        checked=False,
        reason_codes=[ReasonCode.LEGALITY_CHECK_SKIPPED_SKELETON],
        notes=["Only skeleton guards applied; full legality not implemented yet."],
    )


def build_actor_candidates_skeleton(
    state: HandInferenceState,
    *,
    next_actor_hint: Optional[int] = None,
) -> List[int]:
    """Actor-candidate skeleton: active minus folded, with optional pointer rotation."""

    candidates = sorted({int(seat) for seat in state.active_seats if int(seat) not in state.folded_seats})
    if not candidates:
        return []
    pivot = next_actor_hint if next_actor_hint is not None else state.next_actor_seat
    if pivot is None or int(pivot) not in candidates:
        return candidates
    pivot = int(pivot)
    idx = candidates.index(pivot)
    return candidates[idx:] + candidates[:idx]

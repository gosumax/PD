"""Read-only adapter from assembled authoritative hands to shadow rules input."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence

from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.settlement_boundary import stable_settlement_event_id

from .engine import RulesConfig, ShadowNLHERulesEngine
from .models import RuleAction, RuleEvent


ACTION_MAP = {
    "FOLD": RuleAction.FOLD,
    "CHECK": RuleAction.CHECK,
    "CALL": RuleAction.CALL,
    "CALL_ALL_IN": RuleAction.CALL_ALL_IN,
    "BET": RuleAction.BET,
    "BET_ALL_IN": RuleAction.BET_ALL_IN,
    "RAISE_TO": RuleAction.RAISE_TO,
    "RAISE_TO_ALL_IN": RuleAction.RAISE_TO_ALL_IN,
}
FORCED_MAP = {
    "posts_ante": RuleAction.ANTE,
    "posts_small_blind": RuleAction.SMALL_BLIND,
    "posts_big_blind": RuleAction.BIG_BLIND,
}
RETURN_TYPES = {"uncalled_bet_returned"}
AUTHORITATIVE_SETTLEMENT_STATUSES = {"APPLIED", "ALREADY_APPLIED"}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _semantic_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _seat_map(hand: Mapping[str, Any]) -> dict[int, str]:
    return {
        int(seat): str(actor).strip()
        for seat, actor in dict(hand.get("seat_map") or {}).items()
        if _safe_int(seat) is not None and str(actor or "").strip()
    }


def _clockwise_after(seat: int, active_seats: Sequence[int]) -> list[int]:
    ordered = sorted(set(int(value) for value in active_seats))
    return [value for value in ordered if value > seat] + [value for value in ordered if value <= seat]


def _source(event: Mapping[str, Any]) -> Mapping[str, Any]:
    return event.get("source") if isinstance(event.get("source"), Mapping) else {}


def _forced_event_id(event: Mapping[str, Any], epoch: str, ordinal: int) -> str:
    source = _source(event)
    identity = source.get("chip_occurrence_id") or source.get("occurrence_id") or event.get("line_hash")
    if identity:
        return f"forced:{identity}"
    return f"forced:{epoch}:{ordinal}:{event.get('event_type')}:{event.get('actor')}:{event.get('amount')}"


def validate_authoritative_hand(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Copy and validate one hand; assert the caller-owned object is untouched."""

    before = _semantic_hash(hand)
    frozen = deepcopy(dict(hand))
    epoch = str(
        frozen.get("authoritative_epoch_id")
        or frozen.get("epoch_id")
        or frozen.get("hand_id")
        or "unknown"
    )
    seats = _seat_map(frozen)
    active = [
        str(actor).strip()
        for actor in list(frozen.get("active_players_at_hand_start") or [])
        if str(actor or "").strip()
    ]
    if not active:
        active = list(seats.values())
    seat_by_player = {actor: seat for seat, actor in seats.items() if actor in active}
    active_seats = sorted(seat for actor, seat in seat_by_player.items() if actor in active)
    forced = [dict(row) for row in frozen.get("forced_bets") or [] if isinstance(row, Mapping)]
    sb_seat = next(
        (_safe_int(row.get("actor_seat")) for row in forced if str(row.get("event_type") or "").lower() == "posts_small_blind" and _safe_int(row.get("actor_seat")) is not None),
        None,
    )
    bb_seat = next(
        (_safe_int(row.get("actor_seat")) for row in forced if str(row.get("event_type") or "").lower() == "posts_big_blind" and _safe_int(row.get("actor_seat")) is not None),
        None,
    )
    button_seat = _safe_int(frozen.get("button_seat"))
    preflop_seats = _clockwise_after(int(bb_seat), active_seats) if bb_seat is not None else active_seats
    postflop_seats = _clockwise_after(int(button_seat), active_seats) if button_seat is not None else active_seats
    preflop_order = [seats[seat] for seat in preflop_seats if seat in seats and seats[seat] in active]
    postflop_order = [seats[seat] for seat in postflop_seats if seat in seats and seats[seat] in active]
    blinds = frozen.get("blinds") if isinstance(frozen.get("blinds"), Mapping) else {}
    config = RulesConfig(
        epoch_id=epoch,
        players=tuple(active),
        seat_by_player=seat_by_player,
        starting_stacks=dict(frozen.get("starting_stacks") or {}),
        big_blind=_safe_int(blinds.get("big_blind")) or 0,
        action_order_by_street={
            "preflop": preflop_order,
            "flop": postflop_order,
            "turn": postflop_order,
            "river": postflop_order,
        },
        order_authoritative_by_street={
            "preflop": bool(bb_seat is not None and len(preflop_order) == len(active)),
            "flop": bool(button_seat is not None and len(postflop_order) == len(active)),
            "turn": bool(button_seat is not None and len(postflop_order) == len(active)),
            "river": bool(button_seat is not None and len(postflop_order) == len(active)),
        },
        forced_bets_already_reflected=bool(
            (frozen.get("hand_start_stack_baseline") or {}).get("forced_bets_already_reflected")
        ),
    )
    engine = ShadowNLHERulesEngine(config)
    order = 0
    for ordinal, row in enumerate(forced):
        action = FORCED_MAP.get(str(row.get("event_type") or "").lower())
        if action is None:
            continue
        engine.apply(RuleEvent(
            event_id=_forced_event_id(row, epoch, ordinal), order=order, action=action,
            actor=str(row.get("actor") or "").strip() or None,
            seat=_safe_int(row.get("actor_seat")), street="preflop",
            amount=_safe_int(row.get("amount")), source=row,
        ))
        order += 1
    primary = [dict(row) for row in frozen.get("primary_betting_events") or [] if isinstance(row, Mapping)]
    ledger = project_primary_ledger_events(frozen)
    ledger_by_id = {
        str(row.get("primary_event_id")): str(row.get("projection_status"))
        for row in ledger.get("projection_table") or []
    }
    for row in primary:
        semantic = str(row.get("semantic_action") or "").upper()
        action = ACTION_MAP.get(semantic)
        if action is None:
            continue
        event_id = str(row.get("primary_event_id") or f"primary:{epoch}:{order}")
        result = engine.apply(RuleEvent(
            event_id=event_id, order=order, action=action,
            actor=str(row.get("actor") or "").strip() or None,
            seat=_safe_int(row.get("actor_seat")),
            street=str(row.get("street") or "preflop").lower(),
            amount=_safe_int(row.get("incremental_amount")),
            target=_safe_int(row.get("raise_to")),
            authoritative_stack_before=_safe_int(row.get("stack_before")),
            source=row,
        ))
        result.details.update({
            "primary_status": row.get("primary_path_status") or row.get("status"),
            "physical_ledger_status": ledger_by_id.get(event_id),
            "source_frame_index": row.get("source_frame_index"),
        })
        order += 1
    settlement_diagnostics: list[dict[str, Any]] = []
    settlement_ids_with_verdict: set[str] = set()
    projected_return_ids: set[str] = set()
    for settlement_row in ledger.get("settlement_projection") or []:
        if not isinstance(settlement_row, Mapping):
            continue
        diagnostic = deepcopy(dict(settlement_row))
        event_id = str(diagnostic.get("settlement_event_id") or "").strip()
        if event_id:
            settlement_ids_with_verdict.add(event_id)
        event_type = str(diagnostic.get("event_type") or "").strip().lower()
        status = str(diagnostic.get("settlement_status") or "").strip().upper()
        authoritative = status in AUTHORITATIVE_SETTLEMENT_STATUSES
        should_project = bool(
            event_type in RETURN_TYPES
            and authoritative
            and event_id
            and event_id not in projected_return_ids
        )
        if event_type not in RETURN_TYPES:
            classification = "NOT_A_RULES_EVENT"
        elif should_project:
            classification = "PROJECTED_AUTHORITATIVE_RETURN"
        elif authoritative:
            classification = "SKIPPED_DUPLICATE_AUTHORITATIVE_RETURN"
        elif status.startswith("REJECTED_"):
            classification = "UPSTREAM_REJECTED_RETURN"
        else:
            classification = "UPSTREAM_NON_AUTHORITATIVE_RETURN"
        diagnostic.update({
            "projected_to_rules": should_project,
            "rules_adapter_classification": classification,
        })
        settlement_diagnostics.append(diagnostic)
        if not should_project:
            continue
        projected_return_ids.add(event_id)
        result = engine.apply(RuleEvent(
            event_id=event_id, order=order, action=RuleAction.RETURN,
            actor=str(diagnostic.get("actor") or "").strip() or None,
            seat=_safe_int(diagnostic.get("seat")),
            street=str(diagnostic.get("street") or engine.current_street).lower(),
            amount=_safe_int(diagnostic.get("resolved_amount")), source=diagnostic,
        ))
        result.details.update({
            "primary_status": None,
            "physical_ledger_status": status,
            "settlement_reason": diagnostic.get("reason"),
            "rules_adapter_classification": classification,
        })
        order += 1

    # In legacy/no-PRIMARY mode no authoritative settlement verdict exists.
    # Preserve the observation for diagnostics, but never promote it to a
    # Rules event merely because it survived canonical assembly.
    for row in frozen.get("uncalled_bet_returned_events") or []:
        if not isinstance(row, Mapping) or str(row.get("event_type") or "").lower() not in RETURN_TYPES:
            continue
        event_id = stable_settlement_event_id(row, epoch_id=epoch)
        if event_id in settlement_ids_with_verdict:
            continue
        source = _source(row)
        settlement_diagnostics.append({
            "hand": str(frozen.get("hand_id") or epoch),
            "epoch_id": epoch,
            "settlement_event_id": event_id,
            "event_type": str(row.get("event_type") or "").lower(),
            "actor": str(row.get("actor") or "").strip() or None,
            "seat": _safe_int(row.get("actor_seat")),
            "street": str(row.get("street") or "preflop").lower(),
            "source_frame_index": _safe_int(row.get("source_frame_index")) or _safe_int(source.get("source_frame_index")),
            "timestamp": source.get("timestamp"),
            "raw_source_text": source.get("raw_line"),
            "normalized_source_text": source.get("normalized_line"),
            "resolved_amount": _safe_int(row.get("amount")),
            "occurrence_id": source.get("chip_occurrence_id") or source.get("occurrence_id"),
            "settlement_status": None,
            "validation_status": "UNRESOLVED",
            "reason": "authoritative_settlement_verdict_unavailable",
            "projected_to_rules": False,
            "rules_adapter_classification": "UPSTREAM_NON_AUTHORITATIVE_RETURN",
        })
    report = engine.final_report()
    report["production_semantic_hash_before"] = before
    report["production_semantic_hash_after"] = _semantic_hash(hand)
    report["production_output_unchanged"] = report["production_semantic_hash_before"] == report["production_semantic_hash_after"]
    report["adapter"] = {
        "authoritative_roster": active,
        "seat_by_player": seat_by_player,
        "button_seat": button_seat,
        "small_blind_seat": sb_seat,
        "big_blind_seat": bb_seat,
        "preflop_order_authoritative": config.order_authoritative_by_street["preflop"],
        "postflop_order_authoritative": config.order_authoritative_by_street["flop"],
        "ordered_primary_event_count": len(primary),
        "settlement_projection_diagnostics": settlement_diagnostics,
        "authoritative_return_ids_projected": sorted(projected_return_ids),
        "projected_return_count": len(projected_return_ids),
        "rejected_return_count": sum(
            1
            for row in settlement_diagnostics
            if str(row.get("settlement_status") or "").startswith("REJECTED_")
            and str(row.get("event_type") or "").lower() in RETURN_TYPES
        ),
        "forced_bets_already_reflected_in_starting_stacks": config.forced_bets_already_reflected,
    }
    return report


__all__ = ["ACTION_MAP", "validate_authoritative_hand"]

"""Admission boundary for legacy-observed poker settlement events.

Voluntary betting is authoritative only after PRIMARY projection.  A chat
return or payout therefore cannot mutate chip accounting merely because it
survived canonical assembly: it must be compatible with the contributions
that already exist in that authoritative stream.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence


RETURN_TYPES = {"uncalled_bet_returned"}
PAYOUT_TYPES = {
    "wins_main_pot",
    "collected_main_pot",
    "collected_main_pot_with_hand",
    "wins_side_pot",
    "collected_side_pot",
}
SETTLEMENT_TYPES = RETURN_TYPES | PAYOUT_TYPES
AUTHORITATIVE_SETTLEMENT_STATUSES = frozenset(
    {"APPLIED", "ALREADY_APPLIED"}
)
FORCED_STREET_TYPES = {"posts_small_blind", "posts_big_blind"}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _source(event: Mapping[str, Any]) -> Mapping[str, Any]:
    value = event.get("source")
    return value if isinstance(value, Mapping) else {}


def _source_frame(event: Mapping[str, Any]) -> int | None:
    direct = _safe_int(event.get("source_frame_index"))
    return direct if direct is not None else _safe_int(
        _source(event).get("source_frame_index")
    )


def _source_position(event: Mapping[str, Any], fallback: int) -> tuple[int, int, int]:
    source = _source(event)
    merge = _safe_int(event.get("merge_frame_pos"))
    if merge is None:
        merge = _safe_int(source.get("merge_frame_pos"))
    frame = _source_frame(event)
    index = _safe_int(source.get("event_index"))
    return (
        merge if merge is not None else 10**9,
        frame if frame is not None else 10**9,
        index if index is not None else fallback,
    )


def stable_settlement_event_id(event: Mapping[str, Any], *, epoch_id: str) -> str:
    """Return an identity stable across adjacent OCR observations.

    Source frame and OCR occurrence ids are intentionally excluded.  Within
    one authoritative epoch the same physical row can be rediscovered with a
    fresh occurrence after a viewport transition; one actor cannot receive
    the same uncalled amount twice on the same betting street.  Cross-epoch
    stale rows are rejected by temporal/contribution validation instead.
    """

    existing = str(event.get("settlement_event_id") or "").strip()
    if existing:
        return existing
    payload = {
        "epoch_id": str(epoch_id),
        "event_type": str(event.get("event_type") or "").strip().lower(),
        "actor": str(event.get("actor") or event.get("actor_raw") or "").strip(),
        "seat": _safe_int(event.get("actor_seat")),
        "amount": _safe_int(event.get("amount")),
        "street": str(event.get("street") or "").strip().lower(),
        "pot_type": str(event.get("pot_type") or "").strip().lower(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    return f"settlement:{digest}"


def _ante_pool(hand: Mapping[str, Any], retained: Sequence[Mapping[str, Any]]) -> int:
    normalization = hand.get("starting_stack_normalization")
    normalization = normalization if isinstance(normalization, Mapping) else {}
    displayed = _safe_int(normalization.get("displayed_ante_pool")) or 0
    attributed = sum(
        max(0, _safe_int(event.get("amount")) or 0)
        for event in retained
        if str(event.get("event_type") or "").strip().lower() == "posts_ante"
        and str(event.get("actor") or "").strip()
    )
    return max(displayed, attributed)


def _contribution_state(
    retained: Sequence[Mapping[str, Any]],
    projected: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    by_street: dict[str, dict[str, int]] = defaultdict(dict)
    for event in retained:
        event_type = str(event.get("event_type") or "").strip().lower()
        if event_type not in FORCED_STREET_TYPES:
            continue
        actor = str(event.get("actor") or "").strip()
        amount = _safe_int(event.get("amount"))
        if not actor or amount is None or amount <= 0:
            continue
        street = "preflop"
        by_street[street][actor] = int(by_street[street].get(actor, 0) + amount)

    for event in projected:
        actor = str(event.get("actor") or "").strip()
        street = str(event.get("street") or "preflop").strip().lower()
        total = _safe_int(event.get("total_street_contribution"))
        if not actor or total is None or total < 0:
            continue
        # PRIMARY totals already include any blind previously posted by the
        # same actor.  Replace the street total; never add it a second time.
        by_street[street][actor] = max(int(by_street[street].get(actor, 0)), int(total))
    return {street: dict(values) for street, values in by_street.items()}


def _return_physical_evidence(
    hand: Mapping[str, Any],
    primary_events: Sequence[Mapping[str, Any]],
    event: Mapping[str, Any],
    amount: int,
) -> dict[str, Any]:
    actor = str(event.get("actor") or "").strip()
    street = str(event.get("street") or "preflop").strip().lower()
    settlement_frame = _source_frame(event)
    monetary = {
        "CALL", "CALL_ALL_IN", "BET", "BET_ALL_IN",
        "RAISE_TO", "RAISE_TO_ALL_IN", "ALL_IN",
    }
    candidates = [
        row
        for row in primary_events
        if str(row.get("actor") or "").strip() == actor
        and str(row.get("street") or "preflop").strip().lower() == street
        and str(row.get("semantic_action") or "").strip().upper() in monetary
        and str(row.get("status") or "").strip().upper() in {"SUPPORTED", "DERIVED"}
        and (
            settlement_frame is None
            or _source_frame(row) is None
            or int(_source_frame(row) or 0) <= settlement_frame
        )
    ]
    action = max(candidates, key=lambda row: _source_position(row, 0), default=None)
    action_top = _safe_int((action or {}).get("top_live_pot_chips"))
    action_center = _safe_int((action or {}).get("center_collected_pot_chips"))
    action_outstanding = (
        max(0, action_top - action_center)
        if action_top is not None and action_center is not None
        else None
    )

    observations = [
        row
        for row in hand.get("pot_observations") or []
        if isinstance(row, Mapping)
        and str(row.get("street") or "").strip().lower() == street
        and (
            settlement_frame is None
            or _safe_int(row.get("source_frame_index")) is None
            or int(_safe_int(row.get("source_frame_index")) or 0) <= settlement_frame
        )
    ]
    post = max(
        observations,
        key=lambda row: _safe_int(row.get("source_frame_index")) or -1,
        default=None,
    )
    post_top = _safe_int((post or {}).get("pot_top_observed_chips"))
    post_center = _safe_int((post or {}).get("pot_center_observed_chips"))
    observed_drop = (
        action_top - post_top
        if action_top is not None and post_top is not None and action_top >= post_top
        else None
    )

    status = "UNRESOLVED"
    if observed_drop is not None:
        status = "SUPPORTED" if observed_drop == amount else "CONTRADICTED"
    elif action_outstanding is not None:
        if action_outstanding == amount:
            status = "SUPPORTED"
        elif action_outstanding < amount:
            status = "CONTRADICTED"

    return {
        "status": status,
        "action_source_frame_index": _source_frame(action or {}),
        "settlement_source_frame_index": settlement_frame,
        "top_before_return": action_top,
        "center_before_return": action_center,
        "outstanding_before_return": action_outstanding,
        "top_after_return": post_top,
        "center_after_return": post_center,
        "observed_top_drop": observed_drop,
    }


def validate_settlement_events(
    hand: Mapping[str, Any],
    *,
    retained: Sequence[Mapping[str, Any]],
    projected: Sequence[Mapping[str, Any]],
    primary_events: Sequence[Mapping[str, Any]],
    epoch_id: str,
) -> dict[str, Any]:
    """Filter settlements against already-authoritative chip contributions."""

    base_events = [deepcopy(dict(row)) for row in retained if isinstance(row, Mapping)]
    candidates = [
        row
        for row in base_events
        if str(row.get("event_type") or "").strip().lower() in SETTLEMENT_TYPES
    ]
    kept = [
        row
        for row in base_events
        if str(row.get("event_type") or "").strip().lower() not in SETTLEMENT_TYPES
    ]
    contributions = _contribution_state(kept, projected)
    gross_ledger = int(
        _ante_pool(hand, kept)
        + sum(sum(street.values()) for street in contributions.values())
    )
    ledger_running = gross_ledger
    payout_remaining = gross_ledger
    last_primary_frame = max(
        (_source_frame(row) or -1 for row in primary_events),
        default=-1,
    )
    epoch_start = _safe_int(hand.get("authoritative_epoch_start_frame"))
    epoch_end = _safe_int(hand.get("authoritative_epoch_end_frame"))
    seen: set[str] = set()
    table: list[dict[str, Any]] = []
    visual_showdown = [
        dict(row)
        for row in list(hand.get("visual_showdown_observations") or [])
        if isinstance(row, Mapping)
    ]
    seat_map = dict(hand.get("seat_map") or {})
    player_to_seat = {
        str(player).strip(): _safe_int(seat)
        for seat, player in seat_map.items()
        if str(player or "").strip()
    }

    for ordinal, event in enumerate(sorted(candidates, key=lambda row: _source_position(row, 0))):
        event_type = str(event.get("event_type") or "").strip().lower()
        actor = str(event.get("actor") or "").strip()
        amount = _safe_int(event.get("amount"))
        street = str(event.get("street") or "preflop").strip().lower()
        frame = _source_frame(event)
        event_id = stable_settlement_event_id(event, epoch_id=epoch_id)
        source = _source(event)
        actor_seat = _safe_int(event.get("actor_seat"))
        if actor_seat is None:
            actor_seat = player_to_seat.get(actor)
        visual_winner_evidence = [
            row
            for row in visual_showdown
            if bool(row.get("winner_marker"))
            and (
                (actor and str(row.get("player") or "").strip() == actor)
                or (
                    actor_seat is not None
                    and _safe_int(row.get("seat_no")) == actor_seat
                )
            )
        ] if event_type in PAYOUT_TYPES else []
        visual_split_evidence = [
            row
            for row in visual_showdown
            if bool(row.get("split_marker"))
            and (
                actor_seat is None
                or _safe_int(row.get("seat_no")) == actor_seat
            )
        ] if event_type in PAYOUT_TYPES else []
        # Additive support only: these fields are intentionally absent from
        # every admission/status/amount condition below.
        if visual_winner_evidence:
            event["visual_winner_evidence"] = visual_winner_evidence
        if visual_split_evidence:
            event["visual_split_evidence"] = visual_split_evidence
        source_epoch = str(
            event.get("authoritative_epoch_id")
            or source.get("authoritative_epoch_id")
            or ""
        ).strip()
        has_source = bool(
            source
            and (
                _safe_int(source.get("event_index")) is not None
                or str(source.get("raw_line") or "").strip()
                or str(source.get("occurrence_id") or source.get("chip_occurrence_id") or "").strip()
            )
        )
        wrong_hand = bool(
            (source_epoch and source_epoch != epoch_id)
            or (frame is not None and epoch_start is not None and frame < epoch_start)
            or (frame is not None and epoch_end is not None and frame > epoch_end)
            # Settlement is a tail event.  A result line observed before a
            # later PRIMARY action is a stale overlay from the previous hand.
            or (frame is not None and last_primary_frame >= 0 and frame < last_primary_frame)
        )
        status = "APPLIED"
        reason = "authoritative_settlement_supported"
        expected_unmatched: int | None = None
        actor_contribution: int | None = None
        max_other: int | None = None
        physical: dict[str, Any] = {"status": "UNRESOLVED"}

        if event_id in seen:
            status = "ALREADY_APPLIED"
            reason = "stable_settlement_event_id_already_applied"
        elif wrong_hand:
            status = "REJECTED_WRONG_HAND"
            reason = "settlement_precedes_later_primary_action_or_epoch_mismatch"
        elif not has_source:
            status = "REJECTED_NO_SOURCE_EVIDENCE"
            reason = "settlement_has_no_observation_identity"
        elif not actor:
            status = "UNRESOLVED_ACTOR"
            reason = "settlement_actor_unresolved"
        elif amount is None or amount <= 0:
            status = "UNRESOLVED_NUMERIC"
            reason = "settlement_amount_unresolved"
        elif event_type in RETURN_TYPES:
            street_values = contributions.setdefault(street, {})
            actor_contribution = int(street_values.get(actor, 0))
            max_other = max(
                (int(value) for name, value in street_values.items() if name != actor),
                default=0,
            )
            expected_unmatched = max(0, actor_contribution - max_other)
            physical = _return_physical_evidence(
                hand, primary_events, event, int(amount)
            )
            if expected_unmatched <= 0:
                status = "REJECTED_NO_SOURCE_CONTRIBUTION"
                reason = "authoritative_ledger_has_no_unmatched_actor_contribution"
            elif int(amount) > expected_unmatched:
                status = "REJECTED_AMOUNT_TOO_LARGE"
                reason = "return_exceeds_authoritative_unmatched_contribution"
            elif int(amount) < expected_unmatched:
                status = "REJECTED_AMOUNT_MISMATCH"
                reason = "return_does_not_resolve_full_unmatched_contribution"
            elif str(physical.get("status")) == "CONTRADICTED":
                status = "REJECTED_PHYSICAL_CONTRADICTION"
                reason = "top_center_continuity_contradicts_return"
        elif event_type in PAYOUT_TYPES and int(amount or 0) > payout_remaining:
            status = "REJECTED_AMOUNT_TOO_LARGE"
            reason = "payout_exceeds_authoritative_settlement_balance"

        before = ledger_running
        after = before
        if status == "APPLIED":
            seen.add(event_id)
            event["settlement_event_id"] = event_id
            event["settlement_status"] = "APPLIED"
            event["settlement_validation_status"] = "SUPPORTED"
            event["settlement_reason"] = reason
            if event_type in RETURN_TYPES:
                value = int(amount or 0)
                contributions[street][actor] = max(
                    0, int(contributions[street].get(actor, 0)) - value
                )
                ledger_running -= value
                payout_remaining -= value
                after = ledger_running
            else:
                payout_remaining -= int(amount or 0)
            kept.append(event)

        validation_status = (
            "SUPPORTED"
            if status in {"APPLIED", "ALREADY_APPLIED"}
            else "UNRESOLVED"
            if status.startswith("UNRESOLVED")
            else "CONTRADICTED"
        )
        table.append(
            {
                "hand": str(hand.get("hand_id") or epoch_id),
                "epoch_id": epoch_id,
                "settlement_event_id": event_id,
                "event_type": event_type,
                "actor": actor or None,
                "seat": _safe_int(event.get("actor_seat")),
                "street": street,
                "source_frame_index": frame,
                "timestamp": source.get("timestamp"),
                "raw_source_text": source.get("raw_line"),
                "normalized_source_text": source.get("normalized_line"),
                "normalized_amount_candidate": event.get("normalized_amount_candidate"),
                "raw_amount_candidate": event.get("raw_amount_candidate"),
                "resolved_amount": amount,
                "amount_resolution_source": event.get("amount_resolution_source"),
                "parse_confidence": event.get("parse_confidence"),
                "source_type": "explicit_canonical_observation" if has_source else None,
                "occurrence_id": source.get("chip_occurrence_id") or source.get("occurrence_id"),
                "temporal_binding": "REJECTED" if wrong_hand else "CURRENT_EPOCH",
                "actor_street_contribution": actor_contribution,
                "max_other_street_contribution": max_other,
                "expected_unmatched": expected_unmatched,
                "physical_evidence": physical,
                "visual_winner_evidence": visual_winner_evidence,
                "visual_split_evidence": visual_split_evidence,
                "ledger_before": before,
                "ledger_after": after,
                "settlement_status": status,
                "validation_status": validation_status,
                "reason": reason,
            }
        )

    return {
        "events": kept,
        "settlement_projection": table,
        "gross_authoritative_ledger": gross_ledger,
        "net_authoritative_ledger_after_returns": ledger_running,
        "remaining_payout_balance": payout_remaining,
    }


__all__ = [
    "AUTHORITATIVE_SETTLEMENT_STATUSES",
    "PAYOUT_TYPES",
    "RETURN_TYPES",
    "SETTLEMENT_TYPES",
    "stable_settlement_event_id",
    "validate_settlement_events",
]

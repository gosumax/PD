"""Read-only adapter from assembled authoritative hands to shadow rules input."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from app.poker.canonical_hand_start import (
    canonical_monetary_start_stacks,
    get_canonical_hand_start_state,
)
from app.poker.primary_ledger_projection import (
    project_primary_ledger_events,
    stable_primary_event_id,
)
from app.poker.settlement_boundary import (
    AUTHORITATIVE_SETTLEMENT_STATUSES,
    stable_settlement_event_id,
)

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


def _primary_provenance(event: Mapping[str, Any]) -> str:
    tokens = "|".join(
        str(event.get(key) or "").upper()
        for key in (
            "provenance_status",
            "derivation_category",
            "primary_path_status",
            "status",
        )
    )
    if "DERIVED" in tokens:
        return "PRIMARY_DERIVED"
    if "DIRECT" in tokens:
        return "PRIMARY_DIRECT"
    return "PRIMARY_UNKNOWN"


def _rules_input_row(
    event: RuleEvent,
    *,
    category: str,
    event_type: str,
    provenance: str,
    incremental_amount: int | None,
    total_street_contribution: int | None,
    admission_status: str,
) -> dict[str, Any]:
    """Expose the exact immutable event contract passed to NEW Rules."""

    return {
        "event_id": event.event_id,
        "category": category,
        "event_type": str(event_type or "").strip().lower() or None,
        "street": event.street,
        "actor": event.actor,
        "actor_seat": event.seat,
        "semantic_action": event.action.value,
        "incremental_amount": incremental_amount,
        "raise_to": event.target,
        "total_street_contribution": total_street_contribution,
        "rules_amount": event.amount,
        "provenance": provenance,
        "admission_status": admission_status,
    }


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


def _forced_source_identity(event: Mapping[str, Any]) -> str | None:
    source = _source(event)
    identity = source.get("chip_occurrence_id") or source.get("occurrence_id") or event.get("line_hash")
    return str(identity).strip() if identity is not None and str(identity).strip() else None


def _raw_roster_actor(event: Mapping[str, Any], active: Sequence[str]) -> str | None:
    raw = str(_source(event).get("raw_line") or "").casefold()
    if not raw:
        return None
    matches = [
        actor
        for actor in active
        if re.search(
            rf"(?<![\w]){re.escape(str(actor).casefold())}(?![\w])",
            raw,
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _forced_logical_identity(
    event: Mapping[str, Any],
    *,
    epoch: str,
    active: Sequence[str],
    seat_by_player: Mapping[str, int],
) -> tuple[str, str | None, int | None]:
    event_type = str(event.get("event_type") or "").strip().lower()
    actor = str(event.get("actor") or "").strip() or None
    if actor not in active:
        actor = _raw_roster_actor(event, active)
    seat = _safe_int(event.get("actor_seat"))
    if actor in seat_by_player:
        seat = int(seat_by_player[actor])
    actor_key = f"seat:{seat}" if seat is not None else f"actor:{actor or 'unbound'}"
    return f"{epoch}|{event_type}|{actor_key}", actor, seat


def stable_forced_event_id(
    event: Mapping[str, Any], epoch: str, logical_identity: str
) -> str:
    identity = _forced_source_identity(event)
    if identity:
        return f"forced:{identity}"
    stable_payload = "|".join((
        epoch,
        logical_identity,
        str(_safe_int(event.get("amount"))),
        str(event.get("inferred_reason") or ""),
    ))
    return f"forced:logical:{hashlib.sha256(stable_payload.encode('utf-8')).hexdigest()}"


def project_authoritative_forced_bets(
    rows: Sequence[Mapping[str, Any]],
    *,
    epoch: str,
    active: Sequence[str],
    seat_by_player: Mapping[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate canonical forced semantics from raw/diagnostic observations.

    Exact replay suppression is based on the epoch-local forced-bet role identity,
    not merely amount or OCR actor text. Different amounts for the same role stay
    projected so contradictory authoritative evidence remains visible to Rules.
    """

    prepared: list[dict[str, Any]] = []
    for ordinal, source_row in enumerate(rows):
        row = dict(source_row)
        logical_identity, bound_actor, bound_seat = _forced_logical_identity(
            row,
            epoch=epoch,
            active=active,
            seat_by_player=seat_by_player,
        )
        actor = str(row.get("actor") or "").strip() or None
        explicit_non_authoritative = (
            row.get("actor_resolved") is False
            or bool(row.get("unresolved_actor"))
            or actor not in active
        )
        authoritative = not explicit_non_authoritative
        prepared.append({
            "ordinal": ordinal,
            "row": row,
            "logical_identity": logical_identity,
            "bound_actor": bound_actor,
            "bound_seat": bound_seat,
            "authoritative": authoritative,
            "amount": _safe_int(row.get("amount")),
        })

    # Replayed authoritative rows with the same role and amount are one semantic
    # event. Prefer direct observations, then stable occurrences, then resolved
    # seat evidence; source order is the deterministic final tie-breaker.
    selected_by_claim: dict[tuple[str, int | None], dict[str, Any]] = {}
    for item in prepared:
        if not item["authoritative"]:
            continue
        row = item["row"]
        claim = (str(item["logical_identity"]), item["amount"])
        rank = (
            1 if not bool(row.get("inferred")) else 0,
            1 if _forced_source_identity(row) else 0,
            1 if _safe_int(row.get("actor_seat")) is not None else 0,
            -int(item["ordinal"]),
        )
        previous = selected_by_claim.get(claim)
        if previous is None or rank > previous["rank"]:
            selected_by_claim[claim] = {**item, "rank": rank}

    selected_ordinals = {
        int(item["ordinal"])
        for item in selected_by_claim.values()
    }
    selected_claims = set(selected_by_claim)
    selected_identity_amounts: dict[str, set[int | None]] = {}
    for logical_identity, amount in selected_claims:
        selected_identity_amounts.setdefault(logical_identity, set()).add(amount)

    projected: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for item in prepared:
        row = item["row"]
        ordinal = int(item["ordinal"])
        logical_identity = str(item["logical_identity"])
        amount = item["amount"]
        is_projected = ordinal in selected_ordinals
        if is_projected:
            classification = "PROJECTED_AUTHORITATIVE_FORCED_BET"
            projected.append(row)
        elif item["authoritative"]:
            classification = "SKIPPED_DUPLICATE_AUTHORITATIVE_FORCED_BET"
        elif amount in selected_identity_amounts.get(logical_identity, set()):
            classification = "NON_AUTHORITATIVE_DUPLICATE_OBSERVATION"
        elif logical_identity in selected_identity_amounts:
            classification = "NON_AUTHORITATIVE_CONTRADICTORY_OBSERVATION"
        else:
            classification = "NON_AUTHORITATIVE_UNBOUND_OBSERVATION"
        diagnostics.append({
            "source_ordinal": ordinal,
            "event_type": str(row.get("event_type") or "").strip().lower(),
            "actor": str(row.get("actor") or "").strip() or None,
            "actor_seat": _safe_int(row.get("actor_seat")),
            "raw_roster_actor": item["bound_actor"],
            "logical_actor_seat": item["bound_seat"],
            "amount": amount,
            "logical_identity": logical_identity,
            "source_occurrence_id": _forced_source_identity(row),
            "raw_source_text": _source(row).get("raw_line"),
            "normalized_source_text": _source(row).get("normalized_line"),
            "projected_to_rules": is_projected,
            "rules_adapter_classification": classification,
            "forced_event_id": (
                stable_forced_event_id(row, epoch, logical_identity)
                if is_projected
                else None
            ),
        })
    return projected, diagnostics


def validate_authoritative_hand(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Copy and validate one hand; assert the caller-owned object is untouched."""

    before = _semantic_hash(hand)
    frozen = deepcopy(dict(hand))
    canonical_start = get_canonical_hand_start_state(frozen)
    monetary_stacks = canonical_monetary_start_stacks(frozen)
    epoch = str(
        frozen.get("authoritative_epoch_id")
        or frozen.get("epoch_id")
        or frozen.get("hand_id")
        or "unknown"
    )
    seats = {
        int(seat): str(actor)
        for seat, actor in dict(
            canonical_start.get("seat_to_player") or {}
        ).items()
        if _safe_int(seat) is not None and str(actor or "").strip()
    }
    active = [
        str(actor).strip()
        for actor in list(canonical_start.get("active_players") or [])
        if str(actor or "").strip()
    ]
    if not active:
        active = list(seats.values())
    players = [
        str(actor).strip()
        for actor in canonical_start.get("players") or active
        if str(actor or "").strip()
    ]
    seat_by_player = {actor: seat for seat, actor in seats.items() if actor in players}
    sitting_out = set(canonical_start.get("sitting_out_players") or [])
    sitting_out.update(actor for actor in players if actor not in set(active))
    active_seats = sorted(
        seat for actor, seat in seat_by_player.items() if actor in active
    )
    forced_rows = [
        dict(row)
        for row in canonical_start.get("forced_bets") or []
        if isinstance(row, Mapping)
    ]
    forced, forced_diagnostics = project_authoritative_forced_bets(
        forced_rows,
        epoch=epoch,
        active=players,
        seat_by_player=seat_by_player,
    )
    accepted_forced_signatures = {
        (
            str(row.get("event_type") or "").lower(),
            _safe_int(row.get("actor_seat")),
            str(row.get("actor") or "").strip() or None,
            _safe_int(row.get("amount")),
        )
        for row in forced_rows
    }
    raw_forced_observations = [
        dict(row)
        for row in (
            frozen.get("forced_bet_observations")
            or frozen.get("forced_bets")
            or []
        )
        if isinstance(row, Mapping)
    ]
    for raw_ordinal, row in enumerate(raw_forced_observations):
        signature = (
            str(row.get("event_type") or "").lower(),
            _safe_int(row.get("actor_seat")),
            str(row.get("actor") or "").strip() or None,
            _safe_int(row.get("amount")),
        )
        if signature in accepted_forced_signatures:
            continue
        source = _source(row)
        forced_diagnostics.append(
            {
                "source_ordinal": len(forced_rows) + raw_ordinal,
                "event_type": signature[0],
                "actor": signature[2],
                "actor_seat": signature[1],
                "raw_roster_actor": (
                    seats.get(int(signature[1]))
                    if signature[1] is not None
                    else None
                ),
                "logical_actor_seat": signature[1],
                "amount": signature[3],
                "logical_identity": "canonical_start_rejected_observation",
                "source_occurrence_id": _forced_source_identity(row),
                "raw_source_text": source.get("raw_line"),
                "normalized_source_text": source.get("normalized_line"),
                "projected_to_rules": False,
                "rules_adapter_classification": (
                    "CANONICAL_START_REJECTED_FORCED_BET_OBSERVATION"
                ),
                "forced_event_id": None,
            }
        )
    sb_seat = next(
        (_safe_int(row.get("actor_seat")) for row in forced if str(row.get("event_type") or "").lower() == "posts_small_blind" and _safe_int(row.get("actor_seat")) is not None),
        None,
    )
    bb_seat = next(
        (_safe_int(row.get("actor_seat")) for row in forced if str(row.get("event_type") or "").lower() == "posts_big_blind" and _safe_int(row.get("actor_seat")) is not None),
        None,
    )
    button_seat = _safe_int(canonical_start.get("button_seat"))
    preflop_order = list(
        (canonical_start.get("positions") or {}).get("preflop_order") or []
    )
    postflop_order = list(
        (canonical_start.get("positions") or {}).get("postflop_order") or []
    )
    if not preflop_order:
        preflop_seats = _clockwise_after(int(bb_seat), active_seats) if bb_seat is not None else active_seats
        preflop_order = [
            seats[seat]
            for seat in preflop_seats
            if seat in seats and seats[seat] in active
        ]
    if not postflop_order:
        postflop_seats = _clockwise_after(int(button_seat), active_seats) if button_seat is not None else active_seats
        postflop_order = [
            seats[seat]
            for seat in postflop_seats
            if seat in seats and seats[seat] in active
        ]
    config = RulesConfig(
        epoch_id=epoch,
        players=tuple(players),
        seat_by_player=seat_by_player,
        starting_stacks=monetary_stacks,
        big_blind=_safe_int(
            (canonical_start.get("big_blind") or {}).get("amount")
        ) or 0,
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
        forced_bets_already_reflected=False,
        sitting_out_players=tuple(sorted(sitting_out)),
    )
    engine = ShadowNLHERulesEngine(config)
    order = 0
    authoritative_input_events: list[dict[str, Any]] = []
    forced_logical_by_ordinal = {
        int(row["source_ordinal"]): str(row["logical_identity"])
        for row in forced_diagnostics
        if bool(row.get("projected_to_rules"))
    }
    projected_source_ordinals = [
        int(row["source_ordinal"])
        for row in forced_diagnostics
        if bool(row.get("projected_to_rules"))
    ]
    for ordinal, row in zip(projected_source_ordinals, forced):
        action = FORCED_MAP.get(str(row.get("event_type") or "").lower())
        if action is None:
            continue
        rule_event = RuleEvent(
            event_id=stable_forced_event_id(
                row, epoch, forced_logical_by_ordinal[ordinal]
            ), order=order, action=action,
            actor=str(row.get("actor") or "").strip() or None,
            seat=_safe_int(row.get("actor_seat")), street="preflop",
            amount=_safe_int(row.get("amount")), source=row,
        )
        authoritative_input_events.append(
            _rules_input_row(
                rule_event,
                category="FORCED_BET",
                event_type=str(row.get("event_type") or ""),
                provenance=(
                    "FORCED_BET_DERIVED"
                    if bool(row.get("inferred"))
                    else "FORCED_BET_OBSERVED"
                ),
                incremental_amount=_safe_int(row.get("amount")),
                total_street_contribution=None,
                admission_status="CANONICAL_FORCED_BET",
            )
        )
        engine.apply(rule_event)
        order += 1
    primary = [dict(row) for row in frozen.get("primary_betting_events") or [] if isinstance(row, Mapping)]
    ledger = project_primary_ledger_events(frozen)
    projection_table = [
        dict(row)
        for row in ledger.get("projection_table") or []
        if isinstance(row, Mapping)
    ]
    projection_cardinality_valid = len(projection_table) == len(primary)
    skipped_primary: list[dict[str, Any]] = []
    admitted_primary_by_id: dict[str, dict[str, Any]] = {}
    for ordinal, row in enumerate(primary):
        semantic = str(row.get("semantic_action") or "").upper()
        action = ACTION_MAP.get(semantic)
        if action is None:
            continue
        table_row = projection_table[ordinal] if projection_cardinality_valid else {}
        event_id = str(
            table_row.get("primary_event_id")
            or stable_primary_event_id(row, epoch_id=epoch)
        )
        projection_status = str(
            table_row.get("projection_status")
            or "REJECTED_PROJECTION_CARDINALITY"
        ).upper()
        # ALREADY_APPLIED is evidence that the logical event is already in the
        # authoritative stream, never authority to send a second Rules input.
        if projection_status != "APPLIED":
            skipped_primary.append({
                "primary_event_id": event_id,
                "actor": row.get("actor"),
                "street": row.get("street"),
                "semantic_action": semantic,
                "projection_status": projection_status,
                "reason": "noncanonical_primary_action_not_applied_to_rules",
            })
            continue
        admitted_primary_by_id[event_id] = row
    ledger_betting_input_events: list[dict[str, Any]] = []
    for ledger_event in ledger.get("events") or []:
        if not isinstance(ledger_event, Mapping) or not bool(
            ledger_event.get("primary")
        ):
            continue
        event_id = str(ledger_event.get("primary_event_id") or "").strip()
        row = admitted_primary_by_id.get(event_id)
        if not event_id or row is None:
            continue
        semantic = str(row.get("semantic_action") or "").upper()
        action = ACTION_MAP.get(semantic)
        if action is None:
            continue
        rule_event = RuleEvent(
            event_id=event_id,
            order=order,
            action=action,
            actor=str(ledger_event.get("actor") or "").strip() or None,
            seat=_safe_int(row.get("actor_seat")),
            street=str(ledger_event.get("street") or "preflop").lower(),
            amount=_safe_int(ledger_event.get("incremental_amount")),
            target=_safe_int(ledger_event.get("raise_to")),
            authoritative_stack_before=_safe_int(row.get("stack_before")),
            source=row,
        )
        input_row = _rules_input_row(
            rule_event,
            category="BETTING_ACTION",
            event_type=str(ledger_event.get("event_type") or ""),
            provenance=_primary_provenance(row),
            incremental_amount=_safe_int(
                ledger_event.get("incremental_amount")
            ),
            total_street_contribution=_safe_int(
                ledger_event.get("total_street_contribution")
            ),
            admission_status=str(
                ledger_event.get("projection_status") or "APPLIED"
            ).upper(),
        )
        ledger_betting_input_events.append(dict(input_row))
        authoritative_input_events.append(input_row)
        result = engine.apply(rule_event)
        result.details.update({
            "primary_status": row.get("primary_path_status") or row.get("status"),
            "physical_ledger_status": "APPLIED",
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
        rule_event = RuleEvent(
            event_id=event_id, order=order, action=RuleAction.RETURN,
            actor=str(diagnostic.get("actor") or "").strip() or None,
            seat=_safe_int(diagnostic.get("seat")),
            street=str(diagnostic.get("street") or engine.current_street).lower(),
            amount=_safe_int(diagnostic.get("resolved_amount")), source=diagnostic,
        )
        authoritative_input_events.append(
            _rules_input_row(
                rule_event,
                category="UNCALLED_RETURN",
                event_type=event_type,
                provenance="UNCALLED_RETURN_SUPPORTED",
                incremental_amount=None,
                total_street_contribution=None,
                admission_status=status,
            )
        )
        result = engine.apply(rule_event)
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

    rules_betting_input_events = [
        dict(row)
        for row in authoritative_input_events
        if row.get("category") == "BETTING_ACTION"
    ]
    ledger_forced_semantics = [
        {
            "event_type": str(row.get("event_type") or "").lower(),
            "actor": str(row.get("actor") or "").strip() or None,
            "actor_seat": _safe_int(row.get("actor_seat")),
            "amount": _safe_int(row.get("amount")),
        }
        for row in ledger.get("ledger_forced_bets") or []
        if isinstance(row, Mapping)
    ]
    rules_forced_semantics = [
        {
            "event_type": row.get("event_type"),
            "actor": row.get("actor"),
            "actor_seat": row.get("actor_seat"),
            "amount": row.get("incremental_amount"),
        }
        for row in authoritative_input_events
        if row.get("category") == "FORCED_BET"
    ]
    event_ids = [str(row.get("event_id") or "") for row in authoritative_input_events]
    duplicate_event_ids = sorted(
        event_id
        for event_id in set(event_ids)
        if event_id and event_ids.count(event_id) > 1
    )
    report = engine.final_report()
    report["production_semantic_hash_before"] = before
    report["production_semantic_hash_after"] = _semantic_hash(hand)
    report["production_output_unchanged"] = report["production_semantic_hash_before"] == report["production_semantic_hash_after"]
    report["adapter"] = {
        "authoritative_input_contract": (
            "canonical_start_forced_bets_plus_primary_ledger_APPLIED_"
            "plus_authoritative_uncalled_returns"
        ),
        "authoritative_input_events": deepcopy(authoritative_input_events),
        "authoritative_input_fingerprint_sha256": _semantic_hash(
            authoritative_input_events
        ),
        "authoritative_input_duplicate_event_ids": duplicate_event_ids,
        "ledger_betting_input_parity": {
            "ledger_event_count": len(ledger_betting_input_events),
            "new_rules_event_count": len(rules_betting_input_events),
            "ledger_fingerprint_sha256": _semantic_hash(
                ledger_betting_input_events
            ),
            "new_rules_fingerprint_sha256": _semantic_hash(
                rules_betting_input_events
            ),
            "exact_ordered_match": (
                ledger_betting_input_events == rules_betting_input_events
            ),
            "ledger_events": ledger_betting_input_events,
        },
        "ledger_forced_input_parity": {
            "ledger_event_count": len(ledger_forced_semantics),
            "new_rules_event_count": len(rules_forced_semantics),
            "exact_ordered_semantic_match": (
                ledger_forced_semantics == rules_forced_semantics
            ),
        },
        "projection_table_cardinality_valid": projection_cardinality_valid,
        "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
        "rules_start_state": {
            "seat_to_player": deepcopy(canonical_start.get("seat_to_player") or {}),
            "starting_stacks_pre_forced": deepcopy(
                canonical_start.get("starting_stacks_pre_forced") or {}
            ),
            "monetary_calculation_stacks": deepcopy(monetary_stacks),
            "forced_bets": deepcopy(canonical_start.get("forced_bets") or []),
            "ante": deepcopy(canonical_start.get("ante") or {}),
            "small_blind": deepcopy(canonical_start.get("small_blind") or {}),
            "big_blind": deepcopy(canonical_start.get("big_blind") or {}),
            "active_players": list(canonical_start.get("active_players") or []),
            "button_seat": canonical_start.get("button_seat"),
            "positions": deepcopy(canonical_start.get("positions") or {}),
        },
        "authoritative_roster": active,
        "sitting_out_players": sorted(sitting_out),
        "seat_by_player": seat_by_player,
        "button_seat": button_seat,
        "small_blind_seat": sb_seat,
        "big_blind_seat": bb_seat,
        "preflop_order_authoritative": config.order_authoritative_by_street["preflop"],
        "postflop_order_authoritative": config.order_authoritative_by_street["flop"],
        "ordered_primary_event_count": len(primary),
        "settlement_projection_diagnostics": settlement_diagnostics,
        "primary_actions_skipped_by_projection": skipped_primary,
        "authoritative_return_ids_projected": sorted(projected_return_ids),
        "projected_return_count": len(projected_return_ids),
        "rejected_return_count": sum(
            1
            for row in settlement_diagnostics
            if str(row.get("settlement_status") or "").startswith("REJECTED_")
            and str(row.get("event_type") or "").lower() in RETURN_TYPES
        ),
        "forced_bet_projection_diagnostics": forced_diagnostics,
        "authoritative_forced_bet_ids_projected": [
            str(row.get("forced_event_id"))
            for row in forced_diagnostics
            if bool(row.get("projected_to_rules"))
        ],
        "projected_forced_bet_count": len(forced),
        "non_authoritative_forced_bet_count": sum(
            1
            for row in forced_diagnostics
            if not bool(row.get("projected_to_rules"))
        ),
        "forced_bets_already_reflected_in_starting_stacks": config.forced_bets_already_reflected,
    }
    return report


__all__ = [
    "ACTION_MAP",
    "project_authoritative_forced_bets",
    "stable_forced_event_id",
    "validate_authoritative_hand",
]

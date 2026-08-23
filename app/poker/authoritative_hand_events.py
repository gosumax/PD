"""Stage-1 shadow projection for one candidate authoritative hand stream.

This module is intentionally read-only with respect to the existing hand
representations.  It reuses the current PRIMARY-ledger admission boundary,
the current Rules forced-bet normalization, and the existing settlement
boundary.  Legacy voluntary actions are never used as a fallback.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from typing import Any, Mapping, MutableMapping

from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.rules.adapter import project_authoritative_forced_bets
from app.poker.settlement_boundary import PAYOUT_TYPES, RETURN_TYPES


AUTHORITATIVE_SHADOW_FIELD = "authoritative_hand_events_shadow"
SCHEMA_VERSION = "parser-pd-authoritative-hand-events-shadow.v1"
STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
FORCED_ACTIONS = {
    "posts_ante": "ANTE",
    "posts_small_blind": "SMALL_BLIND",
    "posts_big_blind": "BIG_BLIND",
}
PAYOUT_ACTIONS = {
    "wins_main_pot": "MAIN_POT_PAYOUT",
    "collected_main_pot": "MAIN_POT_PAYOUT",
    "collected_main_pot_with_hand": "MAIN_POT_PAYOUT",
    "wins_side_pot": "SIDE_POT_PAYOUT",
    "collected_side_pot": "SIDE_POT_PAYOUT",
}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _stable_sha(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def _epoch_id(hand: Mapping[str, Any]) -> str:
    return str(
        hand.get("authoritative_epoch_id")
        or hand.get("epoch_id")
        or hand.get("hand_epoch_id")
        or hand.get("hand_id")
        or "unknown"
    )


def _seat(hand: Mapping[str, Any], row: Mapping[str, Any]) -> int | None:
    direct = _safe_int(
        row.get("actor_seat")
        if row.get("actor_seat") is not None
        else row.get("seat")
    )
    if direct is not None:
        return direct
    actor = str(row.get("actor") or "").strip()
    if not actor:
        return None
    for seat, player in dict(hand.get("seat_map") or {}).items():
        if str(player or "").strip() == actor:
            return _safe_int(seat)
    return None


def _source(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("source")
    return value if isinstance(value, Mapping) else {}


def _source_reference(row: Mapping[str, Any]) -> dict[str, Any]:
    source = _source(row)
    nested = (
        row.get("source_action_evidence")
        if isinstance(row.get("source_action_evidence"), Mapping)
        else {}
    )
    occurrence = (
        row.get("occurrence_id")
        or source.get("action_occurrence_id")
        or source.get("chip_occurrence_id")
        or source.get("occurrence_id")
        or nested.get("action_occurrence_id")
        or nested.get("chip_occurrence_id")
        or nested.get("occurrence_id")
    )
    frame = _safe_int(row.get("source_frame_index"))
    if frame is None:
        frame = _safe_int(source.get("source_frame_index"))
    if frame is None:
        frame = _safe_int(nested.get("source_frame_index"))
    event_index = _safe_int(source.get("event_index"))
    if event_index is None:
        event_index = _safe_int(nested.get("event_index"))
    timestamp = source.get("timestamp") or nested.get("timestamp")
    return {
        "occurrence_id": str(occurrence) if occurrence else None,
        "source_frame_index": frame,
        "event_index": event_index,
        "timestamp": str(timestamp) if timestamp is not None else None,
    }


def _empty_source_reference() -> dict[str, Any]:
    """Return an explicit unknown source reference without inventing evidence."""

    return {
        "occurrence_id": None,
        "source_frame_index": None,
        "event_index": None,
        "timestamp": None,
    }


def _primary_provenance(row: Mapping[str, Any]) -> str:
    tokens = "|".join(
        str(row.get(key) or "").upper()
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
    # Ledger admission and evidence provenance are independent contracts.
    # APPLIED/SUPPORTED does not prove that the source was directly observed.
    return "PRIMARY_UNKNOWN"


def _event(
    *,
    event_id: str,
    category: str,
    event_type: str,
    street: str | None,
    actor: str | None,
    seat: int | None,
    action: str,
    amount: int | None,
    raise_to: int | None,
    total_street_contribution: int | None,
    provenance: str,
    status: str,
    source_stream: str,
    source_logical_event_id: str,
    reason_for_inclusion: str,
    source_reference: Mapping[str, Any],
    sort_key: tuple[Any, ...],
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "logical_event_id": event_id,
        "event_type": event_type,
        "category": category,
        "street": street,
        "actor": actor,
        "seat": seat,
        "action": action,
        "amount": amount,
        "raise_to": raise_to,
        "total_street_contribution": total_street_contribution,
        "provenance": provenance,
        "status": status,
        "inclusion_status": "INCLUDED",
        "source_reference": dict(source_reference),
        "source_frame_index": _safe_int(source_reference.get("source_frame_index")),
        "source_stream": source_stream,
        "source_logical_event_id": source_logical_event_id,
        "reason_for_inclusion": reason_for_inclusion,
        "_sort_key": sort_key,
    }


def _exclusion(
    hand: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    source_stream: str,
    source_logical_event_id: str | None,
    status: str | None,
    reason: str,
    detail: str | None = None,
) -> dict[str, Any]:
    semantic = str(
        row.get("semantic_action")
        or row.get("action")
        or row.get("event_type")
        or ""
    ).strip().upper()
    amount = _safe_int(row.get("resolved_amount"))
    if amount is None:
        amount = _safe_int(row.get("amount"))
    if amount is None:
        amount = _safe_int(row.get("incremental_amount"))
    return {
        "source_stream": source_stream,
        "source_logical_event_id": source_logical_event_id,
        "event_type": str(row.get("event_type") or "").strip().lower() or None,
        "street": str(row.get("street") or "").strip().lower() or None,
        "actor": str(row.get("actor") or "").strip() or None,
        "seat": _seat(hand, row),
        "action": semantic or None,
        "amount": amount,
        "status": status,
        "inclusion_status": "EXCLUDED",
        "reason_for_exclusion": reason,
        "exclusion_detail": detail,
        "source_reference": _source_reference(row),
    }


def _phase(category: str, street: str | None) -> int:
    rank = STREET_RANK.get(str(street or "preflop").lower(), 0)
    if category == "FORCED_BET":
        return 0
    if category == "BETTING_ACTION":
        return 10 + rank * 20
    if category == "STREET_TRANSITION":
        return 9 + rank * 20
    return 90


def project_authoritative_hand_events(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deterministic Stage-1 candidate stream without mutating hand."""

    epoch = _epoch_id(hand)
    events: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    forced_rows = [
        dict(row)
        for row in hand.get("forced_bets") or []
        if isinstance(row, Mapping)
    ]
    _, forced_diagnostics = project_authoritative_forced_bets(
        forced_rows,
        epoch=epoch,
        active=[
            str(actor).strip()
            for actor in list(hand.get("active_players_at_hand_start") or [])
            if str(actor or "").strip()
        ]
        or [
            str(actor).strip()
            for actor in dict(hand.get("seat_map") or {}).values()
            if str(actor or "").strip()
        ],
        seat_by_player={
            str(actor).strip(): int(seat)
            for seat, actor in dict(hand.get("seat_map") or {}).items()
            if _safe_int(seat) is not None and str(actor or "").strip()
        },
    )
    for diagnostic in forced_diagnostics:
        ordinal = _safe_int(diagnostic.get("source_ordinal"))
        if ordinal is None or ordinal < 0 or ordinal >= len(forced_rows):
            continue
        row = forced_rows[ordinal]
        event_type = str(row.get("event_type") or "").strip().lower()
        event_id = str(diagnostic.get("forced_event_id") or "").strip()
        if not bool(diagnostic.get("projected_to_rules")) or not event_id:
            exclusions.append(
                _exclusion(
                    hand,
                    row,
                    source_stream="forced_bets",
                    source_logical_event_id=None,
                    status=str(diagnostic.get("rules_adapter_classification") or ""),
                    reason=str(diagnostic.get("rules_adapter_classification") or "NON_AUTHORITATIVE_FORCED_BET"),
                    detail="current_forced_bet_normalization_excluded_source_row",
                )
            )
            continue
        source_ref = _source_reference(row)
        source_ref.update({
            "raw_actor": str(row.get("actor") or "").strip() or None,
            "raw_actor_seat": _safe_int(row.get("actor_seat")),
            "canonical_actor": (
                str(diagnostic.get("raw_roster_actor") or "").strip() or None
            ),
            "canonical_actor_seat": _safe_int(
                diagnostic.get("logical_actor_seat")
            ),
            "logical_identity": (
                str(diagnostic.get("logical_identity") or "").strip() or None
            ),
        })
        provenance = (
            "FORCED_BET_DERIVED" if bool(row.get("inferred")) else "FORCED_BET_OBSERVED"
        )
        events.append(
            _event(
                event_id=event_id,
                category="FORCED_BET",
                event_type=event_type,
                street="preflop",
                actor=(
                    str(diagnostic.get("raw_roster_actor") or "").strip() or None
                ),
                seat=_safe_int(diagnostic.get("logical_actor_seat")),
                action=FORCED_ACTIONS.get(event_type, event_type.upper()),
                amount=_safe_int(row.get("amount")),
                raise_to=None,
                total_street_contribution=None,
                provenance=provenance,
                status="SUPPORTED",
                source_stream="forced_bets",
                source_logical_event_id=event_id,
                reason_for_inclusion="CURRENT_AUTHORITATIVE_FORCED_BET_NORMALIZATION",
                source_reference=source_ref,
                sort_key=(
                    _phase("FORCED_BET", "preflop"),
                    ordinal,
                    event_id,
                ),
            )
        )

    ledger = project_primary_ledger_events(hand)
    primary_rows = [
        dict(row)
        for row in hand.get("primary_betting_events") or []
        if isinstance(row, Mapping)
    ]
    projection_table = [
        dict(row)
        for row in ledger.get("projection_table") or []
        if isinstance(row, Mapping)
    ]
    seen_primary: set[str] = set()
    contract_errors: list[dict[str, Any]] = []
    projection_cardinality_valid = len(projection_table) == len(primary_rows)
    if not projection_cardinality_valid:
        contract_errors.append({
            "code": "PRIMARY_PROJECTION_TABLE_CARDINALITY_MISMATCH",
            "primary_rows": len(primary_rows),
            "projection_table_rows": len(projection_table),
            "behavior": "FAIL_CLOSED_NO_ORDINAL_PAIRING",
        })
        for row in primary_rows:
            exclusions.append(
                _exclusion(
                    hand,
                    row,
                    source_stream="primary_betting_events",
                    source_logical_event_id=(
                        str(row.get("primary_event_id") or "").strip() or None
                    ),
                    status=str(row.get("status") or "UNRESOLVED"),
                    reason="PRIMARY_PROJECTION_TABLE_CARDINALITY_MISMATCH",
                    detail="fail_closed_no_ordinal_pairing",
                )
            )
    for ordinal, row in enumerate(primary_rows if projection_cardinality_valid else []):
        table_row = projection_table[ordinal]
        event_id = str(
            table_row.get("primary_event_id")
            or row.get("primary_event_id")
            or ""
        ).strip()
        projection_status = str(
            table_row.get("projection_status") or "REJECTED_UNRESOLVED"
        ).upper()
        if projection_status != "APPLIED" or not event_id or event_id in seen_primary:
            exclusions.append(
                _exclusion(
                    hand,
                    row,
                    source_stream="primary_betting_events",
                    source_logical_event_id=event_id or None,
                    status=str(row.get("status") or "UNRESOLVED"),
                    reason=(
                        "ALREADY_APPLIED"
                        if event_id in seen_primary or projection_status == "ALREADY_APPLIED"
                        else projection_status
                    ),
                    detail="current_primary_ledger_admission_boundary",
                )
            )
            continue
        seen_primary.add(event_id)
        street = str(row.get("street") or "preflop").strip().lower()
        action = str(row.get("semantic_action") or "").strip().upper()
        amount = (
            _safe_int(row.get("raise_to"))
            if action.startswith("RAISE_TO")
            else _safe_int(row.get("incremental_amount"))
        )
        source_ref = _source_reference(row)
        events.append(
            _event(
                event_id=event_id,
                category="BETTING_ACTION",
                event_type=str(row.get("event_type") or "").strip().lower(),
                street=street,
                actor=str(row.get("actor") or "").strip() or None,
                seat=_seat(hand, row),
                action=action,
                amount=amount,
                raise_to=_safe_int(row.get("raise_to")),
                total_street_contribution=_safe_int(
                    row.get("total_street_contribution")
                ),
                provenance=_primary_provenance(row),
                status=str(row.get("status") or "SUPPORTED").upper(),
                source_stream="primary_betting_events",
                source_logical_event_id=event_id,
                reason_for_inclusion="CURRENT_PRIMARY_LEDGER_STATUS_APPLIED",
                source_reference=source_ref,
                sort_key=(
                    _phase("BETTING_ACTION", street),
                    ordinal,
                    event_id,
                ),
            )
        )

    completion = (
        (hand.get("primary_betting_report") or {}).get(
            "betting_round_completion_audit"
        )
        if isinstance(hand.get("primary_betting_report"), Mapping)
        else {}
    )
    completion = completion if isinstance(completion, Mapping) else {}
    for from_street in ("preflop", "flop", "turn"):
        audit = completion.get(from_street)
        if not isinstance(audit, Mapping):
            continue
        transition = audit.get("canonical_street_transition")
        to_street = (
            str(transition).strip().lower()
            if isinstance(transition, str)
            else str((transition or {}).get("to") or "").strip().lower()
            if isinstance(transition, Mapping)
            else ""
        )
        if not to_street:
            continue
        transition_row = {
            "event_type": f"street_{to_street}",
            "street": to_street,
            "action": f"STREET_{to_street.upper()}",
        }
        if not bool(audit.get("canonical_transition_validated")) or to_street not in STREET_RANK:
            exclusions.append(
                _exclusion(
                    hand,
                    transition_row,
                    source_stream="primary_betting_report",
                    source_logical_event_id=None,
                    status=str(audit.get("validation_status") or "UNRESOLVED"),
                    reason="CANONICAL_STREET_TRANSITION_NOT_VALIDATED",
                )
            )
            continue
        event_id = f"street:{epoch}:{from_street}:{to_street}"
        # The current completion-audit contract does not carry a transition
        # occurrence/frame/timestamp.  In particular, the first PRIMARY action
        # on the destination street is not evidence for the transition itself.
        source_ref = _empty_source_reference()
        events.append(
            _event(
                event_id=event_id,
                category="STREET_TRANSITION",
                event_type=f"street_{to_street}",
                street=to_street,
                actor=None,
                seat=None,
                action=f"STREET_{to_street.upper()}",
                amount=None,
                raise_to=None,
                total_street_contribution=None,
                provenance="PRIMARY_CANONICAL_TRANSITION",
                status="VALIDATED",
                source_stream="primary_betting_report",
                source_logical_event_id=event_id,
                reason_for_inclusion="CANONICAL_STREET_TRANSITION_VALIDATED",
                source_reference=source_ref,
                sort_key=(
                    _phase("STREET_TRANSITION", to_street),
                    STREET_RANK[to_street],
                    event_id,
                ),
            )
        )

    seen_settlement: set[str] = set()
    for ordinal, row in enumerate(ledger.get("settlement_projection") or []):
        if not isinstance(row, Mapping):
            continue
        row = dict(row)
        event_id = str(row.get("settlement_event_id") or "").strip()
        status = str(row.get("settlement_status") or "UNRESOLVED").upper()
        event_type = str(row.get("event_type") or "").strip().lower()
        if status != "APPLIED" or not event_id or event_id in seen_settlement:
            exclusions.append(
                _exclusion(
                    hand,
                    row,
                    source_stream="settlement_projection",
                    source_logical_event_id=event_id or None,
                    status=status,
                    reason=(
                        "ALREADY_APPLIED"
                        if event_id in seen_settlement or status == "ALREADY_APPLIED"
                        else status
                    ),
                    detail=str(row.get("reason") or "current_settlement_admission_boundary"),
                )
            )
            continue
        if event_type not in RETURN_TYPES | PAYOUT_TYPES:
            exclusions.append(
                _exclusion(
                    hand,
                    row,
                    source_stream="settlement_projection",
                    source_logical_event_id=event_id,
                    status=status,
                    reason="UNSUPPORTED_SETTLEMENT_EVENT_TYPE",
                )
            )
            continue
        seen_settlement.add(event_id)
        is_return = event_type in RETURN_TYPES
        category = "UNCALLED_RETURN" if is_return else "SETTLEMENT"
        action = "UNCALLED_RETURN" if is_return else PAYOUT_ACTIONS[event_type]
        source_ref = {
            "occurrence_id": row.get("occurrence_id"),
            "source_frame_index": _safe_int(row.get("source_frame_index")),
            "event_index": None,
            "timestamp": row.get("timestamp"),
        }
        events.append(
            _event(
                event_id=event_id,
                category=category,
                event_type=event_type,
                street=str(row.get("street") or "preflop").strip().lower(),
                actor=str(row.get("actor") or "").strip() or None,
                seat=_seat(hand, row),
                action=action,
                amount=_safe_int(row.get("resolved_amount")),
                raise_to=None,
                total_street_contribution=None,
                provenance=(
                    "UNCALLED_RETURN_SUPPORTED"
                    if is_return
                    else "SETTLEMENT_SUPPORTED"
                ),
                status=status,
                source_stream="settlement_projection",
                source_logical_event_id=event_id,
                reason_for_inclusion=str(
                    row.get("reason") or "AUTHORITATIVE_SETTLEMENT_SUPPORTED"
                ).upper(),
                source_reference=source_ref,
                sort_key=(
                    _phase(category, row.get("street")),
                    _safe_int(row.get("source_frame_index")) or 10**9,
                    ordinal,
                    event_id,
                ),
            )
        )

    events.sort(key=lambda row: tuple(row["_sort_key"]))
    for row in events:
        row.pop("_sort_key", None)
    provenance_counts = Counter(str(row.get("provenance")) for row in events)
    category_counts = Counter(str(row.get("category")) for row in events)
    exclusion_counts = Counter(
        str(row.get("reason_for_exclusion")) for row in exclusions
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "SHADOW_COMPARE_ONLY",
        "authoritative_candidate": True,
        "hand_id": hand.get("hand_id"),
        "epoch_id": epoch,
        "events": events,
        "exclusions": exclusions,
        "contract_errors": contract_errors,
        "counts": {
            "events_included": len(events),
            "events_excluded": len(exclusions),
            "by_category": dict(sorted(category_counts.items())),
            "by_provenance": dict(sorted(provenance_counts.items())),
            "exclusions_by_reason": dict(sorted(exclusion_counts.items())),
        },
        "policy": {
            "primary_acceptance_boundary": "project_primary_ledger_events.projection_status_APPLIED",
            "forced_bet_boundary": "rules_adapter_authoritative_forced_bet_normalization",
            "settlement_boundary": "validate_settlement_events.settlement_status_APPLIED",
            "street_transition_boundary": "canonical_transition_validated_true",
            "legacy_betting_fallback": False,
            "unknown_values_preserved": True,
            "production_consumers_enabled": False,
        },
        "fingerprint_sha256": _stable_sha(events),
    }


def attach_authoritative_hand_events_shadow(
    hand: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Attach only the shadow field; existing streams remain byte-equivalent."""

    projection = project_authoritative_hand_events(hand)
    hand[AUTHORITATIVE_SHADOW_FIELD] = projection
    return projection


__all__ = [
    "AUTHORITATIVE_SHADOW_FIELD",
    "SCHEMA_VERSION",
    "attach_authoritative_hand_events_shadow",
    "project_authoritative_hand_events",
]

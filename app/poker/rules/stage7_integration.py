"""Stage-7 parallel OLD/NEW Rules validation over one assembled hand.

OLD Rules keeps its historical ``hh_like_canonical_order`` contract. NEW Rules
keeps the existing canonical-start/PRIMARY-ledger adapter contract. This module
does not weave, infer, repair, or mutate either input stream; it only exposes
the two physical inputs and their verdict divergence.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, MutableMapping, Protocol

from app.poker.nlhe_mtt_rules import MODEL_EVENT_ALIASES, _ordered_hand_events

from .adapter import validate_authoritative_hand


OLD_RULES_AUTHORITY_NEW_RULES_SHADOW = "OLD_RULES_AUTHORITY_NEW_RULES_SHADOW"
NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC = (
    "NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC"
)

# Promotion is a selection-only change: both validators always run and both
# results remain attached. Stage 10 may migrate legacy schema consumers later.
DEFAULT_RULES_AUTHORITY = OLD_RULES_AUTHORITY_NEW_RULES_SHADOW


class OldRulesValidator(Protocol):
    def analyze_hand(self, hand: dict[str, Any]) -> dict[str, Any]: ...


OLD_ACTIONS = {
    "posts_ante": "ANTE",
    "posts_small_blind": "SMALL_BLIND",
    "posts_big_blind": "BIG_BLIND",
    "folds": "FOLD",
    "checks": "CHECK",
    "calls": "CALL",
    "bets": "BET",
    "raises_to": "RAISE_TO",
    "all_in": "ALL_IN",
    "uncalled_bet_returned": "UNCALLED_RETURN",
    "wins_main_pot": "MAIN_POT_PAYOUT",
    "wins_side_pot": "SIDE_POT_PAYOUT",
    "street_flop": "STREET_FLOP",
    "street_turn": "STREET_TURN",
    "street_river": "STREET_RIVER",
    "showdown_marker": "SHOWDOWN",
    "hand_closed": "HAND_END",
}
STREET_MARKERS = {
    "street_flop": "flop",
    "street_turn": "turn",
    "street_river": "river",
}
FORCED_ACTIONS = {"ANTE", "SMALL_BLIND", "BIG_BLIND"}
BETTING_ACTIONS = {
    "FOLD",
    "CHECK",
    "CALL",
    "CALL_ALL_IN",
    "BET",
    "BET_ALL_IN",
    "RAISE_TO",
    "RAISE_TO_ALL_IN",
    "ALL_IN",
}
OVERLAP_CATEGORIES = {"FORCED_BET", "BETTING_ACTION", "UNCALLED_RETURN"}
TRACE_METADATA_FIELDS = (
    "event_id",
    "event_type",
    "provenance",
    "admission_status",
    "amount_interpretation",
)
ALIGNMENT_LOOKAHEAD = 8


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _semantic_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _epoch_id(hand: Mapping[str, Any]) -> str:
    return str(
        hand.get("authoritative_epoch_id")
        or hand.get("epoch_id")
        or hand.get("hand_epoch_id")
        or hand.get("hand_id")
        or "unknown"
    )


def _actor_seat(hand: Mapping[str, Any], event: Mapping[str, Any]) -> int | None:
    direct = _safe_int(
        event.get("actor_seat")
        if event.get("actor_seat") is not None
        else event.get("seat")
    )
    if direct is not None:
        return direct
    actor = str(event.get("actor") or event.get("actor_raw") or "").strip()
    for seat, player in dict(hand.get("seat_map") or {}).items():
        if actor and str(player or "").strip() == actor:
            return _safe_int(seat)
    return None


def _old_event_id(
    hand: Mapping[str, Any], event: Mapping[str, Any], ordinal: int
) -> str:
    source = event.get("source") if isinstance(event.get("source"), Mapping) else {}
    identity = (
        event.get("event_id")
        or event.get("primary_event_id")
        or event.get("settlement_event_id")
        or source.get("action_occurrence_id")
        or source.get("chip_occurrence_id")
        or source.get("occurrence_id")
        or source.get("line_hash")
        or event.get("line_hash")
    )
    if identity is not None and str(identity).strip():
        return f"legacy:{str(identity).strip()}"
    payload = {
        "epoch": _epoch_id(hand),
        "ordinal": ordinal,
        "event_type": event.get("event_type"),
        "actor": event.get("actor") or event.get("actor_raw"),
        "street": event.get("street"),
        "amount": event.get("amount"),
    }
    return f"legacy:synthetic:{_semantic_hash(payload)}"


def _old_category(action: str) -> str:
    if action in FORCED_ACTIONS:
        return "FORCED_BET"
    if action in BETTING_ACTIONS:
        return "BETTING_ACTION"
    if action == "UNCALLED_RETURN":
        return "UNCALLED_RETURN"
    if action.startswith("STREET_"):
        return "STREET_TRANSITION"
    return "SETTLEMENT"


def old_rules_input_contract(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Describe exactly the ordered legacy rows OLD Rules analyzes."""

    rows: list[dict[str, Any]] = []
    current_street = "preflop"
    for ordinal, event in enumerate(_ordered_hand_events(dict(hand))):
        raw_type = str(event.get("event_type") or "").strip().lower()
        model_type = MODEL_EVENT_ALIASES.get(raw_type)
        if not model_type:
            continue
        action = str(
            event.get("semantic_action") or OLD_ACTIONS.get(model_type) or model_type
        ).upper()
        marker_street = STREET_MARKERS.get(model_type)
        street = str(
            event.get("street") or marker_street or current_street
        ).strip().lower()
        actor = str(event.get("actor") or event.get("actor_raw") or "").strip() or None
        amount = _safe_int(event.get("amount"))
        if model_type in {"raises_to"}:
            incremental_amount = None
            raise_to = amount
            total = amount
            amount_interpretation = "legacy_amount_is_raise_to_total"
        elif model_type == "all_in":
            incremental_amount = None
            raise_to = None
            total = None
            amount_interpretation = "legacy_context_dependent_all_in_amount"
        elif action in FORCED_ACTIONS | {"CALL", "BET"}:
            incremental_amount = amount
            raise_to = None
            total = None
            amount_interpretation = "legacy_amount_is_incremental_or_actual_post"
        else:
            incremental_amount = 0 if action in {"FOLD", "CHECK"} else None
            raise_to = None
            total = None
            amount_interpretation = "non_contribution_or_settlement_amount"
        rows.append(
            {
                "event_id": _old_event_id(hand, event, ordinal),
                "category": _old_category(action),
                "event_type": raw_type,
                "street": street,
                "actor": actor,
                "actor_seat": _actor_seat(hand, event),
                "semantic_action": action,
                "incremental_amount": incremental_amount,
                "raise_to": raise_to,
                "total_street_contribution": total,
                "rules_amount": amount,
                "provenance": (
                    "LEGACY_INFERRED"
                    if bool(event.get("inferred"))
                    else "LEGACY_OBSERVED"
                ),
                "admission_status": "OLD_HH_CANONICAL_ORDER",
                "amount_interpretation": amount_interpretation,
            }
        )
        if marker_street:
            current_street = marker_street
        elif model_type == "hand_closed":
            current_street = "hand_end"
    return {
        "source_stream": (
            "hh_like_canonical_order"
            if list(hand.get("hh_like_canonical_order") or [])
            else "legacy_event_collections_fallback"
        ),
        "events": rows,
        "event_count": len(rows),
        "fingerprint_sha256": _semantic_hash(rows),
    }


def _old_verdict(report: Mapping[str, Any]) -> str:
    if report.get("error"):
        return "UNRESOLVED"
    summary = report.get("summary") if isinstance(report.get("summary"), Mapping) else {}
    analyzed = _safe_int(summary.get("events_analyzed")) or 0
    if analyzed == 0:
        return "NOT_APPLICABLE"
    if (_safe_int(summary.get("impossible_count")) or 0) > 0:
        return "INVALID"
    return "VALID"


def _new_verdict(report: Mapping[str, Any]) -> str:
    if report.get("error"):
        return "UNRESOLVED"
    total = sum(
        _safe_int(report.get(key)) or 0
        for key in (
            "count_legal_events",
            "count_illegal_events",
            "count_unresolved_events",
        )
    )
    if total == 0:
        return "NOT_APPLICABLE"
    return {
        "RULES_VALID": "VALID",
        "RULES_CONTRADICTED": "INVALID",
        "RULES_UNRESOLVED": "UNRESOLVED",
    }.get(str(report.get("hand_rules_status") or ""), "UNRESOLVED")


def _amount_value(
    row: Mapping[str, Any], *fields: str
) -> tuple[int | None, str | None]:
    for field in fields:
        value = _safe_int(row.get(field))
        if value is not None:
            return value, field
    return None, None


def _amount_semantics(row: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve only action-specific amounts already present in a Rules row."""

    action = str(row.get("semantic_action") or "").strip().upper()
    if action in {"FOLD", "CHECK"}:
        return {
            "status": "NOT_APPLICABLE",
            "kind": "NO_CONTRIBUTION",
            "value": 0,
            "source_field": None,
        }
    if action in FORCED_ACTIONS:
        value, field = _amount_value(row, "incremental_amount", "rules_amount")
        kind = "ACTUAL_FORCED_POST"
    elif action in {"CALL", "CALL_ALL_IN"}:
        value, field = _amount_value(row, "incremental_amount", "rules_amount")
        kind = "REQUIRED_INCREMENTAL_CONTRIBUTION"
    elif action in {"BET", "BET_ALL_IN"}:
        value, field = _amount_value(row, "incremental_amount", "rules_amount")
        kind = "INCREMENTAL_BET"
    elif action in {"RAISE_TO", "RAISE_TO_ALL_IN"}:
        value, field = _amount_value(row, "raise_to")
        kind = "RAISE_TO_TOTAL"
    elif action == "UNCALLED_RETURN":
        value, field = _amount_value(row, "rules_amount", "incremental_amount")
        kind = "RESOLVED_RETURNED_AMOUNT"
    elif action == "ALL_IN":
        return {
            "status": "UNRESOLVED",
            "kind": "CONTEXT_DEPENDENT_ALL_IN",
            "value": None,
            "source_field": None,
        }
    else:
        value, field = _amount_value(
            row,
            "raise_to",
            "incremental_amount",
            "total_street_contribution",
            "rules_amount",
        )
        kind = "UNCLASSIFIED_ACTION_AMOUNT"
    return {
        "status": "RESOLVED" if value is not None else "UNRESOLVED",
        "kind": kind,
        "value": value,
        "source_field": field,
    }


def semantic_event_signature(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a poker-semantic, action-aware event fingerprint.

    Raw amount columns are deliberately normalized.  For example, a legacy
    raise-to row and a NEW ledger row compare by the common raise target even
    when only NEW also exposes its incremental contribution.
    """

    action = str(row.get("semantic_action") or "").strip().upper() or None
    amount = _amount_semantics(row)
    value = amount["value"]
    incremental = None
    raise_to = None
    total = None
    if amount["kind"] in {
        "ACTUAL_FORCED_POST",
        "REQUIRED_INCREMENTAL_CONTRIBUTION",
        "INCREMENTAL_BET",
        "RESOLVED_RETURNED_AMOUNT",
    }:
        incremental = value
    elif amount["kind"] == "RAISE_TO_TOTAL":
        raise_to = value
        total = value
    elif amount["kind"] == "NO_CONTRIBUTION":
        incremental = 0
    return {
        "street": str(row.get("street") or "").strip().lower() or None,
        "actor": str(row.get("actor") or "").strip() or None,
        "actor_seat": _safe_int(row.get("actor_seat")),
        "semantic_action": action,
        "incremental_amount": incremental,
        "raise_to": raise_to,
        "total_street_contribution": total,
        "amount_semantics": {
            "status": amount["status"],
            "kind": amount["kind"],
            "value": value,
        },
    }


def _trace_event_signature(row: Mapping[str, Any]) -> dict[str, Any]:
    return {field: row.get(field) for field in TRACE_METADATA_FIELDS}


def _trace_metadata_difference(
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    old_trace = _trace_event_signature(old or {})
    new_trace = _trace_event_signature(new or {})
    different = [
        field for field in TRACE_METADATA_FIELDS
        if old_trace.get(field) != new_trace.get(field)
    ]
    if not different:
        return None
    return {
        "old_event_id": old_trace["event_id"],
        "new_event_id": new_trace["event_id"],
        "old_provenance": old_trace["provenance"],
        "new_provenance": new_trace["provenance"],
        "old_admission_status": old_trace["admission_status"],
        "new_admission_status": new_trace["admission_status"],
        "old_event_type": old_trace["event_type"],
        "new_event_type": new_trace["event_type"],
        "old_amount_interpretation": old_trace["amount_interpretation"],
        "new_amount_interpretation": new_trace["amount_interpretation"],
        "different_fields": different,
    }


def _semantic_event_difference(
    old: Mapping[str, Any], new: Mapping[str, Any]
) -> str:
    old_semantic = semantic_event_signature(old)
    new_semantic = semantic_event_signature(new)
    if old_semantic["street"] != new_semantic["street"]:
        return "STREET_DIFFERENCE"
    if (
        old_semantic["actor"] != new_semantic["actor"]
        or old_semantic["actor_seat"] != new_semantic["actor_seat"]
    ):
        return "ACTOR_DIFFERENCE"
    if old_semantic["semantic_action"] != new_semantic["semantic_action"]:
        return "ACTION_SEMANTIC_DIFFERENCE"
    old_amount = old_semantic["amount_semantics"]
    new_amount = new_semantic["amount_semantics"]
    if "UNRESOLVED" in {old_amount["status"], new_amount["status"]}:
        return "AMOUNT_SEMANTICS_UNRESOLVED"
    if (
        old_amount["kind"] != new_amount["kind"]
        or old_amount["value"] != new_amount["value"]
    ):
        return "AMOUNT_SEMANTIC_DIFFERENCE"
    return "NONE"


def _semantic_rows_equal(old: Mapping[str, Any], new: Mapping[str, Any]) -> bool:
    return _semantic_event_difference(old, new) == "NONE"


def _alignment_pairs(
    old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]
) -> list[tuple[int, int]]:
    """Small deterministic LCS used only to describe comparator alignment."""

    old_count = len(old_rows)
    new_count = len(new_rows)
    table = [[0] * (new_count + 1) for _ in range(old_count + 1)]
    for old_index in range(old_count - 1, -1, -1):
        for new_index in range(new_count - 1, -1, -1):
            if _semantic_rows_equal(old_rows[old_index], new_rows[new_index]):
                table[old_index][new_index] = 1 + table[old_index + 1][new_index + 1]
            else:
                table[old_index][new_index] = max(
                    table[old_index + 1][new_index],
                    table[old_index][new_index + 1],
                )
    pairs: list[tuple[int, int]] = []
    old_index = 0
    new_index = 0
    while old_index < old_count and new_index < new_count:
        if (
            _semantic_rows_equal(old_rows[old_index], new_rows[new_index])
            and table[old_index][new_index]
            == 1 + table[old_index + 1][new_index + 1]
        ):
            pairs.append((old_index, new_index))
            old_index += 1
            new_index += 1
        elif table[old_index + 1][new_index] >= table[old_index][new_index + 1]:
            old_index += 1
        else:
            new_index += 1
    return pairs


def _first_semantic_difference(
    old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]
) -> tuple[str, int | None, int | None]:
    old_index = 0
    new_index = 0
    while old_index < len(old_rows) and new_index < len(new_rows):
        difference = _semantic_event_difference(
            old_rows[old_index], new_rows[new_index]
        )
        if difference == "NONE":
            old_index += 1
            new_index += 1
            continue
        old_matches_later_new = next(
            (
                candidate
                for candidate in range(
                    new_index + 1,
                    min(len(new_rows), new_index + ALIGNMENT_LOOKAHEAD + 1),
                )
                if _semantic_rows_equal(old_rows[old_index], new_rows[candidate])
            ),
            None,
        )
        new_matches_later_old = next(
            (
                candidate
                for candidate in range(
                    old_index + 1,
                    min(len(old_rows), old_index + ALIGNMENT_LOOKAHEAD + 1),
                )
                if _semantic_rows_equal(old_rows[candidate], new_rows[new_index])
            ),
            None,
        )
        if old_matches_later_new is not None and new_matches_later_old is not None:
            return "ORDER_DIFFERENCE", old_index, new_index
        if old_matches_later_new is not None:
            return "EVENT_MISSING_IN_OLD", None, new_index
        if new_matches_later_old is not None:
            return "EVENT_MISSING_IN_NEW", old_index, None
        return difference, old_index, new_index
    if old_index < len(old_rows):
        return "EVENT_MISSING_IN_NEW", old_index, None
    if new_index < len(new_rows):
        return "EVENT_MISSING_IN_OLD", None, new_index
    return "NONE", None, None


def compare_semantic_event_streams(
    old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare poker semantics separately from source/trace metadata."""

    old_overlap = [
        dict(row) for row in old_rows if row.get("category") in OVERLAP_CATEGORIES
    ]
    new_overlap = [
        dict(row) for row in new_rows if row.get("category") in OVERLAP_CATEGORIES
    ]
    pairs = _alignment_pairs(old_overlap, new_overlap)
    root_cause, old_index, new_index = _first_semantic_difference(
        old_overlap, new_overlap
    )
    semantic_equal = bool(
        root_cause == "NONE"
        and len(pairs) == len(old_overlap) == len(new_overlap)
    )
    trace_differences: list[dict[str, Any]] = []
    difference_by_field: dict[str, int] = {}
    for aligned_old, aligned_new in pairs:
        difference = _trace_metadata_difference(
            old_overlap[aligned_old], new_overlap[aligned_new]
        )
        if difference is None:
            continue
        difference["old_event_index"] = aligned_old
        difference["new_event_index"] = aligned_new
        trace_differences.append(difference)
        for field in difference["different_fields"]:
            difference_by_field[field] = difference_by_field.get(field, 0) + 1
    trace_equal = bool(
        len(old_overlap) == len(new_overlap)
        and all(
            _trace_event_signature(old) == _trace_event_signature(new)
            for old, new in zip(old_overlap, new_overlap)
        )
    )
    old_row = old_overlap[old_index] if old_index is not None else None
    new_row = new_overlap[new_index] if new_index is not None else None
    return {
        "semantic_equal": semantic_equal,
        "semantic_comparison_resolved": root_cause != "AMOUNT_SEMANTICS_UNRESOLVED",
        "root_cause_class": root_cause,
        "old_event_index": old_index,
        "new_event_index": new_index,
        "old_row": deepcopy(old_row),
        "new_row": deepcopy(new_row),
        "semantic_old": (
            semantic_event_signature(old_row) if old_row is not None else None
        ),
        "semantic_new": (
            semantic_event_signature(new_row) if new_row is not None else None
        ),
        "alignment": {
            "algorithm": "DETERMINISTIC_LCS_WITH_BOUNDED_FIRST_GAP_LOOKAHEAD",
            "lookahead": ALIGNMENT_LOOKAHEAD,
            "old_comparable_event_count": len(old_overlap),
            "new_comparable_event_count": len(new_overlap),
            "matched_semantic_event_count": len(pairs),
            "events_ignored_outside_overlap_old": len(old_rows) - len(old_overlap),
            "events_ignored_outside_overlap_new": len(new_rows) - len(new_overlap),
        },
        "trace_metadata": {
            "trace_equal": trace_equal,
            "metadata_only_difference_count": len(trace_differences),
            "difference_by_field": dict(sorted(difference_by_field.items())),
            "first_difference": (
                deepcopy(trace_differences[0]) if trace_differences else None
            ),
            "unmatched_old_event_count": len(old_overlap) - len(pairs),
            "unmatched_new_event_count": len(new_overlap) - len(pairs),
        },
    }


def _overlap_semantics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        semantic_event_signature(row)
        for row in rows
        if row.get("category") in OVERLAP_CATEGORIES
    ]


def _old_reason(report: Mapping[str, Any]) -> str:
    transitions = (
        report.get("transitions")
        if isinstance(report.get("transitions"), Mapping)
        else {}
    )
    impossible = [
        row
        for row in transitions.get("impossible_observed") or []
        if isinstance(row, Mapping)
    ]
    if impossible:
        return str(impossible[0].get("code") or "OLD_IMPOSSIBLE")
    return "NO_OLD_IMPOSSIBLE_TRANSITION"


def _new_reason(report: Mapping[str, Any]) -> str:
    violation = report.get("first_violation")
    if isinstance(violation, Mapping):
        return str(violation.get("reason_code") or violation.get("reason") or "NEW_VIOLATION")
    for row in report.get("events") or []:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("event_rules_status") or "") != "RULES_LEGAL":
            return str(row.get("reason_code") or "NEW_NONLEGAL_EVENT")
    return "NO_NEW_RULES_VIOLATION"


def _first_divergence(
    *,
    comparison: Mapping[str, Any],
    root_cause: str,
    old_report: Mapping[str, Any],
    new_report: Mapping[str, Any],
) -> dict[str, Any] | None:
    if root_cause == "NONE":
        return None
    old = comparison.get("old_row")
    new = comparison.get("new_row")
    anchor = new or old or {}
    return {
        "event_index": (
            comparison.get("new_event_index")
            if comparison.get("new_event_index") is not None
            else comparison.get("old_event_index")
        ),
        "old_event_index": comparison.get("old_event_index"),
        "new_event_index": comparison.get("new_event_index"),
        "logical_event_id": anchor.get("event_id"),
        "street": anchor.get("street"),
        "actor": anchor.get("actor"),
        "seat": anchor.get("actor_seat"),
        "action": anchor.get("semantic_action"),
        "amount": (
            anchor.get("raise_to")
            if anchor.get("raise_to") is not None
            else anchor.get("incremental_amount")
        ),
        "old_interpretation": deepcopy(old),
        "new_interpretation": deepcopy(new),
        "semantic_old": deepcopy(comparison.get("semantic_old")),
        "semantic_new": deepcopy(comparison.get("semantic_new")),
        "trace_metadata_difference": _trace_metadata_difference(old, new),
        "old_reason": _old_reason(old_report),
        "new_reason": _new_reason(new_report),
        "root_cause_class": root_cause,
    }


def build_rules_divergence(
    hand: Mapping[str, Any],
    old_report: Mapping[str, Any],
    new_report: Mapping[str, Any],
    *,
    mutation_check: Mapping[str, Any],
) -> dict[str, Any]:
    old_input = old_rules_input_contract(hand)
    new_adapter = (
        new_report.get("adapter")
        if isinstance(new_report.get("adapter"), Mapping)
        else {}
    )
    new_rows = [
        dict(row)
        for row in new_adapter.get("authoritative_input_events") or []
        if isinstance(row, Mapping)
    ]
    old_rows = [dict(row) for row in old_input["events"]]
    old_verdict = _old_verdict(old_report)
    new_verdict = _new_verdict(new_report)
    comparison = compare_semantic_event_streams(old_rows, new_rows)
    semantic_root_cause = str(comparison["root_cause_class"])
    root_cause = (
        "RULE_IMPLEMENTATION_DIFFERENCE"
        if semantic_root_cause == "NONE" and old_verdict != new_verdict
        else semantic_root_cause
    )
    old_overlap = _overlap_semantics(old_rows)
    new_overlap = _overlap_semantics(new_rows)
    trace_metadata = deepcopy(comparison["trace_metadata"])
    trace_metadata.update(
        {
            "old_source_stream": old_input.get("source_stream"),
            "new_source_stream": new_adapter.get("authoritative_input_contract"),
            "source_stream_equal": (
                old_input.get("source_stream")
                == new_adapter.get("authoritative_input_contract")
            ),
        }
    )
    trace_metadata["trace_equal"] = bool(
        trace_metadata.get("trace_equal")
        and trace_metadata["source_stream_equal"]
    )
    return {
        "schema_version": "parser-pd-stage7-rules-divergence.v2",
        "hand_id": hand.get("hand_id"),
        "epoch_id": _epoch_id(hand),
        "old_input": old_input,
        "new_input": {
            "source_stream": new_adapter.get("authoritative_input_contract"),
            "events": new_rows,
            "event_count": len(new_rows),
            "fingerprint_sha256": new_adapter.get(
                "authoritative_input_fingerprint_sha256"
            )
            or _semantic_hash(new_rows),
            "duplicate_event_ids": list(
                new_adapter.get("authoritative_input_duplicate_event_ids") or []
            ),
        },
        "input_parity": {
            "exact_ordered_fingerprint_match": (
                old_input["fingerprint_sha256"]
                == (
                    new_adapter.get("authoritative_input_fingerprint_sha256")
                    or _semantic_hash(new_rows)
                )
            ),
            "overlap_semantic_fingerprint_match": (
                bool(comparison["semantic_equal"])
            ),
            "semantic_equal": bool(comparison["semantic_equal"]),
            "semantic_comparison_resolved": bool(
                comparison["semantic_comparison_resolved"]
            ),
            "trace_equal": bool(
                trace_metadata.get("trace_equal")
            ),
            "old_overlap_fingerprint_sha256": _semantic_hash(old_overlap),
            "new_overlap_fingerprint_sha256": _semantic_hash(new_overlap),
            "ledger_betting_input_parity": deepcopy(
                new_adapter.get("ledger_betting_input_parity") or {}
            ),
            "ledger_forced_input_parity": deepcopy(
                new_adapter.get("ledger_forced_input_parity") or {}
            ),
        },
        "semantic_comparison": {
            key: deepcopy(value)
            for key, value in comparison.items()
            if key not in {"old_row", "new_row"}
        },
        "trace_metadata": trace_metadata,
        "verdict_parity": {
            "old": old_verdict,
            "new": new_verdict,
            "pair": f"OLD_{old_verdict}_NEW_{new_verdict}",
            "exact_match": old_verdict == new_verdict,
        },
        "first_divergence": _first_divergence(
            comparison=comparison,
            root_cause=root_cause,
            old_report=old_report,
            new_report=new_report,
        ),
        "root_cause_class": root_cause,
        "scope_classification": (
            "TRACE_METADATA_ONLY_DIFFERENCE"
            if root_cause == "NONE"
            and not bool(trace_metadata.get("trace_equal"))
            else "NO_DIVERGENCE"
            if root_cause == "NONE"
            else "STAGE7_REVIEW_REQUIRED"
        ),
        "rules_mutation_check": deepcopy(dict(mutation_check)),
    }


def validate_parallel_rules(
    hand: Mapping[str, Any],
    old_validator: OldRulesValidator,
    *,
    authority: str = DEFAULT_RULES_AUTHORITY,
) -> dict[str, Any]:
    """Run both validators without attaching output to the caller-owned hand."""

    if authority not in {
        OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
        NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
    }:
        raise ValueError(f"Unsupported Rules authority mode: {authority}")
    before = _semantic_hash(hand)
    try:
        old_result = old_validator.analyze_hand(hand if isinstance(hand, dict) else dict(hand))
    except Exception as exc:  # production OLD behavior remains fail-soft
        old_result = {
            "layer": "nlhe_mtt_rules_state_validator",
            "version": "1.1.0",
            "error": f"rules_validation_failed:{exc.__class__.__name__}",
        }
    after_old = _semantic_hash(hand)
    try:
        new_result = validate_authoritative_hand(hand)
    except Exception as exc:  # NEW shadow may never suppress OLD authority
        new_result = {
            "schema_version": "shadow-nlhe-rules.v1",
            "hand_epoch": _epoch_id(hand),
            "hand_rules_status": "RULES_UNRESOLVED",
            "error": f"new_rules_validation_failed:{exc.__class__.__name__}",
            "events": [],
            "adapter": {
                "authoritative_input_events": [],
                "authoritative_input_duplicate_event_ids": [],
            },
        }
    after_new = _semantic_hash(hand)
    mutation_check = {
        "input_fingerprint_before": before,
        "input_fingerprint_after_old": after_old,
        "input_fingerprint_after_new": after_new,
        "old_rules_input_unchanged": before == after_old,
        "new_rules_input_unchanged": after_old == after_new,
        "both_rules_input_unchanged": before == after_new,
    }
    divergence = build_rules_divergence(
        hand,
        old_result,
        new_result,
        mutation_check=mutation_check,
    )
    authoritative_result = (
        new_result
        if authority == NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
        else old_result
    )
    return {
        "old_rules_result": old_result,
        "new_rules_result": new_result,
        "rules_divergence": divergence,
        "authoritative_rules_result": authoritative_result,
        "rules_authority": {
            "mode": authority,
            "authoritative_rules_engine": (
                "NEW_RULES"
                if authority == NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
                else "OLD_RULES"
            ),
            "old_rules_role": (
                "DIAGNOSTIC_SHADOW"
                if authority == NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
                else "AUTHORITATIVE"
            ),
            "new_rules_role": (
                "AUTHORITATIVE"
                if authority == NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
                else "DIAGNOSTIC_SHADOW"
            ),
            "legacy_rules_validation_field": "OLD_RULES_COMPATIBILITY_UNTIL_STAGE_10",
        },
    }


def attach_parallel_rules_validation(
    hand: MutableMapping[str, Any],
    old_validator: OldRulesValidator,
    *,
    authority: str = DEFAULT_RULES_AUTHORITY,
) -> dict[str, Any]:
    """Attach Stage-7 validator outputs; never rewrite the betting stream."""

    result = validate_parallel_rules(hand, old_validator, authority=authority)
    hand["old_rules_result"] = result["old_rules_result"]
    hand["new_rules_result"] = result["new_rules_result"]
    hand["rules_divergence"] = result["rules_divergence"]
    hand["rules_authority"] = result["rules_authority"]
    hand["authoritative_rules_result"] = result["authoritative_rules_result"]
    # Stage 10 owns the migration of legacy schema consumers. Preserve their
    # exact input field while Stage 7 publishes the explicit authority field.
    hand["rules_validation"] = result["old_rules_result"]
    return result


__all__ = [
    "DEFAULT_RULES_AUTHORITY",
    "NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC",
    "OLD_RULES_AUTHORITY_NEW_RULES_SHADOW",
    "attach_parallel_rules_validation",
    "build_rules_divergence",
    "compare_semantic_event_streams",
    "old_rules_input_contract",
    "semantic_event_signature",
    "validate_parallel_rules",
]

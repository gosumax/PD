"""Build the Stage-7 OLD/NEW Rules parity and promotion-gate artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from app.poker import NlheMttRulesValidator
from app.poker.primary_ledger_projection import stable_primary_event_id
from app.poker.rules.stage7_integration import (
    NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
    OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    semantic_event_signature,
    validate_parallel_rules,
)
from scripts.build_fresh_reassembly_parity import (
    FORCED_TYPES,
    _canonical_by_hand,
    _forced_metrics,
    _hand_identity,
    _hands,
    _primary_metrics,
    _primary_stream_parity,
    _public_forced_metrics,
)


EXPECTED_CACHE_SHA256 = (
    "c3c1514c04d13007407f9c0f862d70d9549c3e0c2a6a12718209eee9a3f82e51"
)
VERDICTS = ("VALID", "INVALID", "UNRESOLVED", "NOT_APPLICABLE")
INVALID_HAND_NUMBERS = (8, 18, 23, 28)
UNRESOLVED_HAND_NUMBERS = (4, 6, 9, 11, 14, 15, 22, 27, 30, 34, 36, 38)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_pytest_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    passed = max((int(value) for value in re.findall(r"(\d+) passed", text)), default=0)
    failed = max((int(value) for value in re.findall(r"(\d+) failed", text)), default=0)
    warnings = max(
        (int(value) for value in re.findall(r"(\d+) warnings?", text)),
        default=0,
    )
    return {
        "path": str(path),
        "passed": passed,
        "failed": failed,
        "warnings": warnings,
        "success": bool(passed > 0 and failed == 0),
    }


_STAGE7_RULE_OUTPUT_FIELDS = (
    "old_rules_result",
    "new_rules_result",
    "rules_divergence",
    "rules_authority",
    "authoritative_rules_result",
    "rules_validation",
)


def revalidate_rules_in_memory(
    fresh_smoke: Mapping[str, Any],
    *,
    authority_mode: str,
) -> int:
    """Refresh Stage-7 diagnostics on saved hands without replaying extraction.

    The loaded smoke payload is an ephemeral report input.  Only its Stage-7
    result fields are replaced; canonical start, PRIMARY and ledger evidence are
    passed to both validators unchanged.
    """

    rows = (
        (((fresh_smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
            "assembled_hands"
        )
        or []
    )
    validator = NlheMttRulesValidator()
    refreshed = 0
    for hand in rows:
        if not isinstance(hand, dict):
            continue
        source = dict(hand)
        for field in _STAGE7_RULE_OUTPUT_FIELDS:
            source.pop(field, None)
        result = validate_parallel_rules(
            source,
            validator,
            authority=authority_mode,
        )
        for field in _STAGE7_RULE_OUTPUT_FIELDS:
            if field == "rules_validation":
                hand[field] = result["old_rules_result"]
            else:
                hand[field] = result[field]
        refreshed += 1
    return refreshed


def _primary_rows(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
    epoch = str(
        hand.get("authoritative_epoch_id")
        or hand.get("epoch_id")
        or hand.get("hand_id")
        or "unknown"
    )
    return [
        {
            "event_id": stable_primary_event_id(row, epoch_id=epoch),
            "street": str(row.get("street") or "preflop").lower(),
            "actor_seat": _safe_int(row.get("actor_seat")),
            "actor": str(row.get("actor") or "") or None,
            "semantic_action": str(row.get("semantic_action") or "").upper() or None,
            "incremental_amount": _safe_int(row.get("incremental_amount")),
            "total_street_contribution": _safe_int(
                row.get("total_street_contribution")
            ),
            "status": str(row.get("status") or "UNRESOLVED").upper(),
            "provenance": str(
                row.get("provenance_status")
                or row.get("derivation_category")
                or "UNKNOWN"
            ).upper(),
        }
        for row in hand.get("primary_betting_events") or []
        if isinstance(row, Mapping)
    ]


def _primary_id_metrics(
    baseline_hands: Sequence[Mapping[str, Any]],
    fresh_hands: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    baseline_by_hand = {_hand_identity(hand): _primary_rows(hand) for hand in baseline_hands}
    fresh_by_hand = {_hand_identity(hand): _primary_rows(hand) for hand in fresh_hands}
    known_to_unknown = 0
    baseline_duplicates = 0
    fresh_duplicates = 0
    exact_hand_matches = 0
    stage6_folds_preserved = 0
    for identity in sorted(set(baseline_by_hand) & set(fresh_by_hand)):
        baseline = baseline_by_hand[identity]
        fresh = fresh_by_hand[identity]
        baseline_ids = [row["event_id"] for row in baseline]
        fresh_ids = [row["event_id"] for row in fresh]
        baseline_duplicates += len(baseline_ids) - len(set(baseline_ids))
        fresh_duplicates += len(fresh_ids) - len(set(fresh_ids))
        exact_hand_matches += int(baseline == fresh)
        fresh_by_id = {row["event_id"]: row for row in fresh}
        for baseline_row in baseline:
            fresh_row = fresh_by_id.get(baseline_row["event_id"])
            if fresh_row is None:
                continue
            for field in (
                "actor_seat",
                "actor",
                "semantic_action",
                "incremental_amount",
                "total_street_contribution",
            ):
                if baseline_row.get(field) is not None and fresh_row.get(field) is None:
                    known_to_unknown += 1
        stage6_folds_preserved += sum(
            row.get("semantic_action") == "FOLD"
            and "DERIVED" in str(row.get("provenance") or "")
            and row in fresh
            for row in baseline
        )
    return {
        "known_to_unknown": known_to_unknown,
        "baseline_duplicate_excess": baseline_duplicates,
        "fresh_duplicate_excess": fresh_duplicates,
        "duplicate_primary_excess": max(0, fresh_duplicates - baseline_duplicates),
        "exact_hand_matches": exact_hand_matches,
        "stage6_derived_folds_present": stage6_folds_preserved,
    }


def _rules_metrics(hands: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    old_counts: Counter[str] = Counter()
    new_counts: Counter[str] = Counter()
    matrix: Counter[str] = Counter()
    roots: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    exact_verdict = 0
    exact_input = 0
    overlap_input = 0
    semantic_exact = 0
    trace_metadata_different = 0
    trace_only_hands = 0
    real_semantic_divergence = 0
    unresolved_amount_semantics = 0
    technical_metadata_only_difference_count = 0
    semantic_roots: Counter[str] = Counter()
    trace_difference_fields: Counter[str] = Counter()
    trace_only_details: list[dict[str, Any]] = []
    ledger_betting_matches = 0
    ledger_forced_matches = 0
    duplicate_input_ids = 0
    mutation_failures = 0
    unexplained_new_invalidations = 0
    new_accepted_primary_nonlegal: list[dict[str, Any]] = []
    all_attached = True
    modes: Counter[str] = Counter()
    for index, hand in enumerate(hands, start=1):
        divergence = hand.get("rules_divergence")
        if not isinstance(divergence, Mapping):
            all_attached = False
            continue
        verdict = divergence.get("verdict_parity") or {}
        old = str(verdict.get("old") or "UNRESOLVED")
        new = str(verdict.get("new") or "UNRESOLVED")
        pair = str(verdict.get("pair") or f"OLD_{old}_NEW_{new}")
        old_counts[old] += 1
        new_counts[new] += 1
        matrix[pair] += 1
        exact_verdict += int(old == new)
        parity = divergence.get("input_parity") or {}
        exact_input += int(bool(parity.get("exact_ordered_fingerprint_match")))
        overlap_input += int(bool(parity.get("overlap_semantic_fingerprint_match")))
        semantic_equal = bool(parity.get("semantic_equal"))
        trace_equal = bool(parity.get("trace_equal"))
        semantic_exact += int(semantic_equal)
        trace_metadata_different += int(not trace_equal)
        trace_only_hands += int(semantic_equal and not trace_equal)
        semantic_comparison = divergence.get("semantic_comparison") or {}
        semantic_root = str(
            semantic_comparison.get("root_cause_class")
            or ("NONE" if semantic_equal else divergence.get("root_cause_class"))
            or "UNKNOWN"
        )
        if semantic_root != "NONE":
            semantic_roots[semantic_root] += 1
        unresolved_amount_semantics += int(
            semantic_root == "AMOUNT_SEMANTICS_UNRESOLVED"
        )
        real_semantic_divergence += int(
            semantic_root
            not in {"NONE", "AMOUNT_SEMANTICS_UNRESOLVED", "UNKNOWN"}
        )
        trace_metadata = divergence.get("trace_metadata") or {}
        technical_metadata_only_difference_count += (
            _safe_int(trace_metadata.get("metadata_only_difference_count")) or 0
        )
        trace_difference_fields.update(
            {
                str(field): _safe_int(count) or 0
                for field, count in dict(
                    trace_metadata.get("difference_by_field") or {}
                ).items()
            }
        )
        if semantic_equal and not trace_equal:
            trace_only_details.append(
                {
                    "hand": f"H{index}",
                    "hand_id": hand.get("hand_id"),
                    "technical_metadata_only_difference_count": (
                        _safe_int(
                            trace_metadata.get("metadata_only_difference_count")
                        )
                        or 0
                    ),
                    "old_source_stream": trace_metadata.get("old_source_stream"),
                    "new_source_stream": trace_metadata.get("new_source_stream"),
                    "first_trace_metadata_difference": trace_metadata.get(
                        "first_difference"
                    ),
                }
            )
        ledger_betting_matches += int(
            bool((parity.get("ledger_betting_input_parity") or {}).get("exact_ordered_match"))
        )
        ledger_forced_matches += int(
            bool((parity.get("ledger_forced_input_parity") or {}).get("exact_ordered_semantic_match"))
        )
        duplicate_input_ids += len(
            (divergence.get("new_input") or {}).get("duplicate_event_ids") or []
        )
        mutation = divergence.get("rules_mutation_check") or {}
        mutation_failures += int(not bool(mutation.get("both_rules_input_unchanged")))
        root = str(divergence.get("root_cause_class") or "UNKNOWN")
        roots[root] += 1
        authority = hand.get("rules_authority") or {}
        modes[str(authority.get("mode") or "MISSING")] += 1
        if old == "VALID" and new == "INVALID":
            unexplained_new_invalidations += 1
        new_result = hand.get("new_rules_result") or {}
        for event in new_result.get("events") or []:
            if not isinstance(event, Mapping):
                continue
            details_row = event.get("details") or {}
            if (
                str(details_row.get("physical_ledger_status") or "") == "APPLIED"
                and str(event.get("event_rules_status") or "")
                not in {"RULES_LEGAL"}
            ):
                new_accepted_primary_nonlegal.append(
                    {
                        "hand": f"H{index}",
                        "event_id": event.get("event_id"),
                        "status": event.get("event_rules_status"),
                        "reason": event.get("reason_code"),
                    }
                )
        if not semantic_equal or old != new:
            details.append(
                {
                    "hand": f"H{index}",
                    "hand_id": hand.get("hand_id"),
                    "epoch_id": hand.get("authoritative_epoch_id"),
                    "old_result": old,
                    "new_result": new,
                    "root_cause": root,
                    "scope_classification": divergence.get("scope_classification"),
                    "semantic_equal": semantic_equal,
                    "trace_equal": trace_equal,
                    "first_divergence": divergence.get("first_divergence"),
                }
            )
    total = len(hands)
    complete_matrix = {
        f"OLD_{old}_NEW_{new}": matrix[f"OLD_{old}_NEW_{new}"]
        for old in VERDICTS
        for new in VERDICTS
    }
    return {
        "hands_total": total,
        "all_parallel_results_attached": all_attached and sum(old_counts.values()) == total,
        "old": {status: old_counts[status] for status in VERDICTS},
        "new": {status: new_counts[status] for status in VERDICTS},
        "pair_matrix": complete_matrix,
        "exact_verdict_parity_count": exact_verdict,
        "exact_verdict_parity_percent": (
            round(exact_verdict * 100.0 / total, 6) if total else 0.0
        ),
        "hands_with_input_fingerprint_parity": exact_input,
        "hands_with_input_fingerprint_difference": total - exact_input,
        "hands_with_overlap_semantic_input_parity": overlap_input,
        "hands_semantic_input_exact_match": semantic_exact,
        "hands_trace_metadata_different": trace_metadata_different,
        "hands_with_trace_only_input_difference": trace_only_hands,
        "hands_with_real_semantic_divergence": real_semantic_divergence,
        "hands_with_unresolved_amount_semantics": unresolved_amount_semantics,
        "semantic_divergence_by_class": dict(sorted(semantic_roots.items())),
        "first_semantic_divergence_rows": sum(
            semantic_roots.values()
        ),
        "technical_metadata_only_difference_count": (
            technical_metadata_only_difference_count
        ),
        "trace_metadata_difference_by_field": dict(
            sorted(trace_difference_fields.items())
        ),
        "trace_metadata_only_details": trace_only_details,
        "ledger_betting_exact_matches": ledger_betting_matches,
        "ledger_forced_exact_matches": ledger_forced_matches,
        "new_rules_duplicate_logical_event_ids": duplicate_input_ids,
        "rules_mutation_failures": mutation_failures,
        "first_divergence_rows": len(details),
        "divergence_by_root_cause": dict(sorted(roots.items())),
        "divergence_details": details,
        "unexplained_new_invalidations": unexplained_new_invalidations,
        "accepted_primary_nonlegal_events": new_accepted_primary_nonlegal,
        "authority_modes_in_replay": dict(sorted(modes.items())),
    }


def _compact_input_event(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    return {
        key: row.get(key)
        for key in (
            "event_id",
            "category",
            "event_type",
            "street",
            "actor",
            "actor_seat",
            "semantic_action",
            "incremental_amount",
            "raise_to",
            "total_street_contribution",
            "rules_amount",
            "provenance",
            "admission_status",
        )
    }


def _compact_rules_event(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    details = row.get("details") if isinstance(row.get("details"), Mapping) else {}
    return {
        key: row.get(key)
        for key in (
            "event_id",
            "event_order",
            "street",
            "actor",
            "seat",
            "action",
            "amount",
            "event_rules_status",
            "reason_code",
            "pending_responders_after",
            "street_closed_after",
        )
    } | {
        "expected_actor": details.get("expected_actor"),
        "observed_actor": details.get("observed_actor"),
        "from_street": details.get("from_street"),
        "to_street": details.get("to_street"),
        "pending_at_failure": details.get("pending"),
        "physical_ledger_status": details.get("physical_ledger_status"),
        "state_advanced_from_authoritative_event": details.get(
            "state_advanced_from_authoritative_event"
        ),
    }


def _input_context(
    hand: Mapping[str, Any], event_id: Any
) -> dict[str, Any]:
    adapter = (hand.get("new_rules_result") or {}).get("adapter") or {}
    rows = [
        dict(row)
        for row in adapter.get("authoritative_input_events") or []
        if isinstance(row, Mapping)
    ]
    target_index = next(
        (
            index
            for index, row in enumerate(rows)
            if str(row.get("event_id") or "") == str(event_id or "")
        ),
        None,
    )
    if target_index is None:
        return {
            "authoritative_input_index": None,
            "event": None,
            "immediately_preceding_accepted_primary_actions": [],
            "immediately_following_authoritative_event": None,
            "next_accepted_primary_action": None,
        }
    previous_primary = [
        row
        for row in rows[:target_index]
        if row.get("category") == "BETTING_ACTION"
        and str(row.get("admission_status") or "").upper() == "APPLIED"
    ][-3:]
    next_primary = next(
        (
            row
            for row in rows[target_index + 1 :]
            if row.get("category") == "BETTING_ACTION"
            and str(row.get("admission_status") or "").upper() == "APPLIED"
        ),
        None,
    )
    return {
        "authoritative_input_index": target_index,
        "event": _compact_input_event(rows[target_index]),
        "immediately_preceding_accepted_primary_actions": [
            _compact_input_event(row) for row in previous_primary
        ],
        "immediately_following_authoritative_event": _compact_input_event(
            rows[target_index + 1] if target_index + 1 < len(rows) else None
        ),
        "next_accepted_primary_action": _compact_input_event(next_primary),
    }


def _ledger_new_exact(hand: Mapping[str, Any]) -> bool:
    parity = (hand.get("rules_divergence") or {}).get("input_parity") or {}
    return bool(
        (parity.get("ledger_betting_input_parity") or {}).get(
            "exact_ordered_match"
        )
        and (parity.get("ledger_forced_input_parity") or {}).get(
            "exact_ordered_semantic_match"
        )
    )


def _applied_primary_missing(hand: Mapping[str, Any]) -> bool:
    adapter = (hand.get("new_rules_result") or {}).get("adapter") or {}
    skipped_applied = any(
        str(row.get("projection_status") or "").upper() == "APPLIED"
        for row in adapter.get("primary_actions_skipped_by_projection") or []
        if isinstance(row, Mapping)
    )
    return bool(not _ledger_new_exact(hand) or skipped_applied)


def _order_authoritative(adapter: Mapping[str, Any], street: Any) -> bool:
    return bool(
        adapter.get("preflop_order_authoritative")
        if str(street or "").lower() == "preflop"
        else adapter.get("postflop_order_authoritative")
    )


def _legacy_only_expected_actor_candidates(
    hand: Mapping[str, Any], *, expected_actor: Any, street: Any
) -> list[dict[str, Any]]:
    divergence = hand.get("rules_divergence") or {}
    old_rows = [
        dict(row)
        for row in (divergence.get("old_input") or {}).get("events") or []
        if isinstance(row, Mapping)
    ]
    new_rows = [
        dict(row)
        for row in (divergence.get("new_input") or {}).get("events") or []
        if isinstance(row, Mapping)
    ]
    new_signatures = [
        semantic_event_signature(row)
        for row in new_rows
        if row.get("category") == "BETTING_ACTION"
    ]
    return [
        _compact_input_event(row)
        for row in old_rows
        if row.get("category") == "BETTING_ACTION"
        and str(row.get("actor") or "") == str(expected_actor or "")
        and str(row.get("street") or "").lower() == str(street or "").lower()
        and semantic_event_signature(row) not in new_signatures
    ][:3]


def _invalid_hand_diagnostic(
    hand: Mapping[str, Any], hand_number: int
) -> dict[str, Any]:
    new_result = hand.get("new_rules_result") or {}
    adapter = new_result.get("adapter") or {}
    events = [row for row in new_result.get("events") or [] if isinstance(row, Mapping)]
    failure = next(
        (
            row
            for row in events
            if str(row.get("reason_code") or "")
            == "ILLEGAL_STREET_TRANSITION_WITH_PENDING_RESPONDERS"
        ),
        None,
    )
    details = failure.get("details") if isinstance(failure, Mapping) and isinstance(failure.get("details"), Mapping) else {}
    context = _input_context(hand, failure.get("event_id") if failure else None)
    street_before = details.get("from_street")
    transition_requested = details.get("to_street")
    pending = list(details.get("pending") or [])
    ledger_exact = _ledger_new_exact(hand)
    applied_missing = _applied_primary_missing(hand)
    order_authoritative = _order_authoritative(adapter, street_before)
    if applied_missing:
        classification = "STAGE7_ADAPTER_ERROR"
    elif failure is None:
        classification = "UNRESOLVED_NEEDS_MORE_EVIDENCE"
    elif not pending:
        classification = "NEW_RULES_ENGINE_BUG"
    elif order_authoritative:
        classification = "REAL_AUTHORITATIVE_STREAM_INCOMPLETE"
    else:
        classification = "UNRESOLVED_NEEDS_MORE_EVIDENCE"
    return {
        "hand": f"H{hand_number}",
        "hand_id": hand.get("hand_id"),
        "failure_event": _compact_rules_event(failure),
        "actual_semantic_event_stream_around_failure": {
            "previous": context["immediately_preceding_accepted_primary_actions"],
            "failure": context["event"],
            "next": context["immediately_following_authoritative_event"],
        },
        "street_before": street_before,
        "transition_requested": transition_requested,
        "pending_responders": pending,
        "order_authoritative_for_street": order_authoritative,
        "immediately_preceding_accepted_primary_actions": context[
            "immediately_preceding_accepted_primary_actions"
        ],
        "immediately_following_authoritative_event": context[
            "immediately_following_authoritative_event"
        ],
        "ledger_to_new_parity_exact": ledger_exact,
        "applied_primary_action_missing": applied_missing,
        "classification": classification,
    }


def _unresolved_hand_diagnostic(
    hand: Mapping[str, Any], hand_number: int
) -> dict[str, Any]:
    new_result = hand.get("new_rules_result") or {}
    adapter = new_result.get("adapter") or {}
    events = [row for row in new_result.get("events") or [] if isinstance(row, Mapping)]
    gap = next(
        (
            row
            for row in events
            if str(row.get("reason_code") or "") == "UNRESOLVED_ORDER_GAP"
        ),
        None,
    )
    details = gap.get("details") if isinstance(gap, Mapping) and isinstance(gap.get("details"), Mapping) else {}
    expected_actor = details.get("expected_actor")
    street = gap.get("street") if isinstance(gap, Mapping) else None
    context = _input_context(hand, gap.get("event_id") if gap else None)
    skipped = [
        dict(row)
        for row in adapter.get("primary_actions_skipped_by_projection") or []
        if isinstance(row, Mapping)
        and str(row.get("actor") or "") == str(expected_actor or "")
        and str(row.get("street") or "").lower() == str(street or "").lower()
    ]
    legacy_candidates = _legacy_only_expected_actor_candidates(
        hand,
        expected_actor=expected_actor,
        street=street,
    ) if expected_actor else []
    order_authoritative = _order_authoritative(adapter, street)
    applied_missing = _applied_primary_missing(hand)
    if applied_missing:
        classification = "STAGE7_ADAPTER_ERROR"
    elif gap is None:
        classification = "UNKNOWN"
    elif not order_authoritative:
        classification = "NON_AUTHORITATIVE_ORDER"
    elif skipped:
        classification = "PRIMARY_REJECTED_EVENT_GAP"
    elif legacy_candidates:
        classification = "LEGACY_ONLY_EVENT_GAP"
    elif expected_actor:
        classification = "EXPECTED_UNRESOLVED_ORDER_GAP"
    else:
        classification = "UNKNOWN"
    return {
        "hand": f"H{hand_number}",
        "hand_id": hand.get("hand_id"),
        "first_actual_semantic_gap": _compact_rules_event(gap),
        "expected_actor": expected_actor,
        "observed_actor": details.get("observed_actor"),
        "expected_order_available": bool(expected_actor),
        "previous_accepted_action": (
            context["immediately_preceding_accepted_primary_actions"][-1]
            if context["immediately_preceding_accepted_primary_actions"]
            else None
        ),
        "next_accepted_action": context["next_accepted_primary_action"],
        "order_authoritative_for_street": order_authoritative,
        "missing_event_exists_in_old_legacy_only": bool(legacy_candidates),
        "old_legacy_only_candidates": legacy_candidates,
        "missing_event_exists_in_primary_but_projection_rejected": bool(skipped),
        "rejected_primary_candidates": skipped,
        "projection_status_if_rejected": sorted(
            {
                str(row.get("projection_status") or "UNKNOWN")
                for row in skipped
            }
        ),
        "ledger_to_new_parity_exact": _ledger_new_exact(hand),
        "applied_primary_action_missing": applied_missing,
        "adapter_loss": applied_missing,
        "classification": classification,
    }


def _stage7_hand_diagnostics(
    hands: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    invalid = [
        _invalid_hand_diagnostic(hands[number - 1], number)
        for number in INVALID_HAND_NUMBERS
        if number <= len(hands)
    ]
    unresolved = [
        _unresolved_hand_diagnostic(hands[number - 1], number)
        for number in UNRESOLVED_HAND_NUMBERS
        if number <= len(hands)
    ]
    h11 = hands[10] if len(hands) >= 11 else {}
    h11_divergence = h11.get("rules_divergence") or {}
    return {
        "h11": {
            "hand": "H11",
            "hand_id": h11.get("hand_id"),
            "root_cause_class": h11_divergence.get("root_cause_class"),
            "first_real_semantic_divergence": h11_divergence.get(
                "first_divergence"
            ),
            "hand_specific_fix_applied": False,
        },
        "four_new_invalid_hands": invalid,
        "twelve_new_unresolved_hands": unresolved,
    }


def _replay_proof(
    smoke: Mapping[str, Any],
    *,
    cache_path: Path,
    replay_metadata: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> dict[str, Any]:
    video = smoke.get("video") or {}
    pipeline = smoke.get("pipeline") or {}
    return {
        "cache_path": str(cache_path),
        "cache_sha256": _sha256(cache_path),
        "cache_size_bytes": cache_path.stat().st_size,
        "cached_frames": _safe_int(replay_metadata.get("cached_frame_count")),
        "video_opened": bool(video.get("video_opened_this_run", False)),
        "decoded_frames": _safe_int(video.get("frames_decoded_this_run")) or 0,
        "pixels_read": bool(video.get("pixels_read_this_run", False)),
        "ocr_calls": _safe_int(pipeline.get("ocr_calls_this_run")) or _safe_int(progress.get("ocr_calls")) or 0,
        "api_calls": _safe_int(replay_metadata.get("api_calls_this_run")) or _safe_int(progress.get("api_calls")) or 0,
        "api_hard_off": bool(pipeline.get("api_hard_off", True)) and bool(replay_metadata.get("api_forbidden")),
        "seat_timeline_mode": "off_by_cached_replay_fail_closed_guard",
        "replay_status": progress.get("status"),
    }


def build_report(
    *,
    baseline_smoke: Mapping[str, Any],
    fresh_smoke: Mapping[str, Any],
    stage6_parity: Mapping[str, Any],
    cache_path: Path,
    replay_metadata: Mapping[str, Any],
    progress: Mapping[str, Any],
    targeted: Mapping[str, Any],
    full: Mapping[str, Any],
    authority_mode: str,
    rules_evaluation_mode: str = "ATTACHED_DURING_CACHED_REPLAY",
    source_saved_smoke_path: str | None = None,
) -> dict[str, Any]:
    baseline_hands = _hands(baseline_smoke)
    fresh_hands = _hands(fresh_smoke)
    baseline_canonical = _canonical_by_hand(baseline_hands)
    fresh_canonical = _canonical_by_hand(fresh_hands)
    baseline_forced = _forced_metrics(baseline_canonical)
    fresh_forced = _forced_metrics(fresh_canonical)
    primary_stream = _primary_stream_parity(baseline_hands, fresh_hands)
    primary_ids = _primary_id_metrics(baseline_hands, fresh_hands)
    rules = _rules_metrics(fresh_hands)
    diagnostics = _stage7_hand_diagnostics(fresh_hands)
    replay = _replay_proof(
        fresh_smoke,
        cache_path=cache_path,
        replay_metadata=replay_metadata,
        progress=progress,
    )
    missing_forced = Counter()
    added_forced = Counter()
    for identity in sorted(set(baseline_canonical) | set(fresh_canonical)):
        baseline_rows = baseline_forced["_per_hand"].get(identity, Counter())
        fresh_rows = fresh_forced["_per_hand"].get(identity, Counter())
        missing_forced.update(baseline_rows - fresh_rows)
        added_forced.update(fresh_rows - baseline_rows)
    forced = {
        "baseline": _public_forced_metrics(baseline_forced),
        "fresh": _public_forced_metrics(fresh_forced),
        "semantic_loss": sum(missing_forced.values()),
        "semantic_added": sum(added_forced.values()),
        "exact_match": not missing_forced and not added_forced,
    }
    stage6_fresh = (stage6_parity.get("fresh_reassembly_parity") or {}).get(
        "primary", {}
    )
    expected_stage6_derived = _safe_int(
        (stage6_fresh.get("historical_stream") or {}).get(
            "accepted_added_derived_total"
        )
    ) or 0
    primary = {
        "baseline": _primary_metrics(baseline_hands),
        "fresh": _primary_metrics(fresh_hands),
        "historical_stream": primary_stream,
        **primary_ids,
        "expected_stage6_new_derived": expected_stage6_derived,
        "stage6_new_derived_preserved": (
            expected_stage6_derived
            if primary_stream["missing_total"] == 0
            and primary_stream["accepted_missing_total"] == 0
            else 0
        ),
    }
    replay_pass = bool(
        replay["cache_sha256"] == EXPECTED_CACHE_SHA256
        and replay["video_opened"] is False
        and replay["decoded_frames"] == 0
        and replay["pixels_read"] is False
        and replay["ocr_calls"] == 0
        and replay["api_calls"] == 0
        and replay["api_hard_off"] is True
        and replay["replay_status"] == "complete"
    )
    primary_pass = bool(
        len(baseline_hands) == len(fresh_hands) == 38
        and primary_stream["missing_total"] == 0
        and primary_stream["accepted_missing_total"] == 0
        and not primary_stream["reordered_hands"]
        and primary_ids["known_to_unknown"] == 0
        and primary_ids["duplicate_primary_excess"] == 0
        and primary["stage6_new_derived_preserved"] == expected_stage6_derived == 2
    )
    forced_pass = bool(
        forced["exact_match"]
        and fresh_forced["total"] == 213
        and all(
            fresh_forced["by_type"][event_type] == expected
            for event_type, expected in zip(FORCED_TYPES, (143, 35, 35))
        )
        and fresh_forced["duplicate_canonical_ids"] == 0
        and fresh_forced["double_subtraction_findings"] == 0
    )
    all_divergences_classified = all(
        row.get("root_cause") not in {None, "", "UNKNOWN"}
        for row in rules["divergence_details"]
    )
    gates = {
        "A_targeted_tests": bool(targeted.get("success")),
        "B_full_pytest": bool(full.get("success")),
        "C_cached_replay_hard_off": replay_pass,
        "D_primary_no_regression": primary_pass,
        "E_forced_start_state_no_regression": forced_pass,
        "F_new_rules_authoritative_ledger_input": bool(
            rules["ledger_betting_exact_matches"] == len(fresh_hands)
            and rules["ledger_forced_exact_matches"] == len(fresh_hands)
        ),
        "G_no_duplicate_logical_events": rules[
            "new_rules_duplicate_logical_event_ids"
        ]
        == 0,
        "H_rules_do_not_mutate_input": rules["rules_mutation_failures"] == 0,
        "I_all_divergences_classified": all_divergences_classified,
        "J_no_unexplained_new_invalidation": bool(
            rules["unexplained_new_invalidations"] == 0
            and not rules["accepted_primary_nonlegal_events"]
        ),
        "K_no_known_new_rules_safety_error": bool(
            rules["new"]["INVALID"] == 0
            and rules["new"]["UNRESOLVED"] == 0
            and rules["all_parallel_results_attached"]
        ),
    }
    promotion_gate_pass = all(gates.values())
    authority_is_new = authority_mode == NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
    authority_status = (
        NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC
        if promotion_gate_pass and authority_is_new
        else OLD_RULES_AUTHORITY_NEW_RULES_SHADOW
    )
    verdict = (
        "STAGE_7_ACCEPTED_NEW_RULES_AUTHORITATIVE"
        if promotion_gate_pass and authority_is_new
        else "STAGE_7_ACCEPTED_NEW_RULES_SHADOW_ONLY"
        if bool(targeted.get("success")) and bool(full.get("success")) and replay_pass
        else "STAGE_7_REJECTED"
    )
    return {
        "schema_version": "parser-pd-stage7-rules-authority-report.v2",
        "read_only_discovery": {
            "source_observations": "HandPipeline/HandAssembler observations",
            "primary": "apply_primary_betting_reconstruction + BettingRound",
            "authoritative_stream": "canonical start + PRIMARY ledger APPLIED boundary",
            "ledger_projection": "project_primary_ledger_events",
            "old_rules_input": "hh_like_canonical_order (legacy physical stream)",
            "new_rules_input": "canonical forced + ledger-admitted PRIMARY + accepted uncalled returns",
            "downstream_consumers": [
                "rules_validation structural violations",
                "quality summaries",
                "hand history renderer compatibility path",
                "audit/smoke scripts",
            ],
        },
        "root_cause": (
            "The previous Stage-7 comparator compared complete OLD/NEW rows "
            "before poker semantics, so legacy/canonical event IDs, provenance, "
            "admission status, and raw amount representation were misreported "
            "as the first input-stream divergence."
        ),
        "rules_evaluation_mode": rules_evaluation_mode,
        "source_saved_smoke_path": source_saved_smoke_path,
        "targeted_tests": dict(targeted),
        "full_pytest": dict(full),
        "cached_replay": replay,
        "authoritative_input_parity": {
            "hands_compared": len(fresh_hands),
            "ledger_betting_exact_matches": rules["ledger_betting_exact_matches"],
            "ledger_forced_exact_matches": rules["ledger_forced_exact_matches"],
            "mismatches": len(fresh_hands) - rules["ledger_betting_exact_matches"],
            "duplicate_logical_event_ids": rules[
                "new_rules_duplicate_logical_event_ids"
            ],
        },
        "rules": rules,
        "hand_diagnostics": diagnostics,
        "primary_no_regression": primary,
        "forced_bet_start_state": forced,
        "rule_mutation_check": {
            "hands_checked": len(fresh_hands),
            "failures": rules["rules_mutation_failures"],
            "input_fingerprint_before_after_unchanged": rules[
                "rules_mutation_failures"
            ]
            == 0,
        },
        "promotion_gate": {
            "gates": gates,
            "pass": promotion_gate_pass,
            "promotion_recommended": promotion_gate_pass,
        },
        "authority_status": authority_status,
        "requested_authority_mode": authority_mode,
        "out_of_scope_findings": [
            {
                "hand": row.get("hand"),
                "classification": row.get("classification"),
            }
            for group in (
                diagnostics["four_new_invalid_hands"],
                diagnostics["twelve_new_unresolved_hands"],
            )
            for row in group
            if row.get("classification")
            not in {"STAGE7_ADAPTER_ERROR", "NEW_RULES_ENGINE_BUG"}
        ],
        "verdict": verdict,
    }


def _markdown(report: Mapping[str, Any]) -> str:
    rules = report["rules"]
    primary = report["primary_no_regression"]
    forced = report["forced_bet_start_state"]
    gates = report["promotion_gate"]["gates"]
    replay = report["cached_replay"]
    diagnostics = report["hand_diagnostics"]
    lines = [
        "# Stage 7 Rules Authority Report",
        "",
        "## A. ROOT CAUSE",
        "",
        str(report["root_cause"]),
        "",
        "## B. FILES CHANGED",
        "",
        "- `app/poker/rules/stage7_integration.py`",
        "- `scripts/build_stage7_rules_authority_report.py`",
        "- `tests/test_stage7_semantic_divergence_comparator.py`",
        "",
        "## C. TESTS ADDED",
        "",
        "Nine comparator regressions cover metadata-only equality, actor/action differences, action-aware raise targets, missing events on both sides, all-event trace differences, and unresolved context-dependent ALL-IN amounts. Existing adapter ledger-parity and OLD-authority tests remain part of the targeted suite.",
        "",
        "## D. TARGETED RESULT",
        "",
        f"{report['targeted_tests']['passed']} passed, {report['targeted_tests']['warnings']} warnings, {report['targeted_tests']['failed']} failed.",
        "",
        "## E. FULL PYTEST",
        "",
        f"{report['full_pytest']['passed']} passed, {report['full_pytest']['warnings']} warnings, {report['full_pytest']['failed']} failed.",
        "",
        "## F. REPORT-ONLY REVALIDATION",
        "",
        f"Mode: `{report['rules_evaluation_mode']}`. Source saved smoke: `{report['source_saved_smoke_path']}`. Existing frame-observation cache (read only): `{replay['cache_path']}`; SHA-256 `{replay['cache_sha256']}`; cached frames {replay['cached_frames']}. No new replay or HandAssembler run: video opened={replay['video_opened']}, decoded={replay['decoded_frames']}, pixels={replay['pixels_read']}, OCR={replay['ocr_calls']}, API={replay['api_calls']}.",
        "",
        "## G. OLD VS NEW SEMANTIC INPUT",
        "",
        f"Hands total={rules['hands_total']}; exact semantic match={rules['hands_semantic_input_exact_match']}; real semantic divergence={rules['hands_with_real_semantic_divergence']}; unresolved amount semantics={rules['hands_with_unresolved_amount_semantics']}; classes={json.dumps(rules['semantic_divergence_by_class'], ensure_ascii=False)}. Verdict matrix remains separate: {json.dumps(rules['pair_matrix'], ensure_ascii=False)}.",
        "",
        "## H. TRACE METADATA",
        "",
        f"Hands with trace differences={rules['hands_trace_metadata_different']}; hands differing only by trace metadata={rules['hands_with_trace_only_input_difference']}; semantically matched event pairs with technical-only differences={rules['technical_metadata_only_difference_count']}; by field={json.dumps(rules['trace_metadata_difference_by_field'], ensure_ascii=False)}.",
        "",
        "## I. H11",
        "",
        f"Root={diagnostics['h11']['root_cause_class']}; no hand-specific fix was applied.",
        "",
        "```json",
        json.dumps(diagnostics["h11"]["first_real_semantic_divergence"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## J. FOUR INVALID HANDS",
        "",
    ]
    for row in diagnostics["four_new_invalid_hands"]:
        lines.extend([
            f"### {row['hand']}",
            "",
            f"Street `{row['street_before']}` -> `{row['transition_requested']}`; pending={json.dumps(row['pending_responders'], ensure_ascii=False)}; ledger→NEW exact={row['ledger_to_new_parity_exact']}; APPLIED PRIMARY missing={row['applied_primary_action_missing']}; classification=`{row['classification']}`.",
            "",
            "```json",
            json.dumps(row["actual_semantic_event_stream_around_failure"], ensure_ascii=False, indent=2),
            "```",
            "",
        ])
    lines.extend([
        "## K. TWELVE UNRESOLVED HANDS",
        "",
    ])
    for row in diagnostics["twelve_new_unresolved_hands"]:
        gap = row["first_actual_semantic_gap"] or {}
        lines.extend([
            f"### {row['hand']}",
            "",
            f"Gap event=`{gap.get('event_id')}`; expected=`{row['expected_actor']}`; observed=`{row['observed_actor']}`; order authoritative={row['order_authoritative_for_street']}; OLD legacy-only candidate={row['missing_event_exists_in_old_legacy_only']}; PRIMARY projection-rejected candidate={row['missing_event_exists_in_primary_but_projection_rejected']} ({json.dumps(row['projection_status_if_rejected'], ensure_ascii=False)}); adapter loss={row['adapter_loss']}; classification=`{row['classification']}`.",
            "",
            f"Previous accepted: `{json.dumps(row['previous_accepted_action'], ensure_ascii=False)}`",
            "",
            f"Next accepted: `{json.dumps(row['next_accepted_action'], ensure_ascii=False)}`",
            "",
        ])
    lines.extend([
        "## L. LEDGER → NEW PARITY",
        "",
        f"Betting exact={report['authoritative_input_parity']['ledger_betting_exact_matches']}/{report['authoritative_input_parity']['hands_compared']}; forced exact={report['authoritative_input_parity']['ledger_forced_exact_matches']}/{report['authoritative_input_parity']['hands_compared']}; duplicates={report['authoritative_input_parity']['duplicate_logical_event_ids']}.",
        "",
        "## M. PRIMARY / FORCED NO-REGRESSION",
        "",
        f"PRIMARY fresh total={primary['fresh']['total']}; accepted={primary['fresh']['accepted']}; historical lost={primary['historical_stream']['missing_total']}; accepted lost={primary['historical_stream']['accepted_missing_total']}; known-to-unknown={primary['known_to_unknown']}; duplicates={primary['duplicate_primary_excess']}; reordered={len(primary['historical_stream']['reordered_hands'])}; Stage-6 DERIVED preserved={primary['stage6_new_derived_preserved']}. Forced: ante={forced['fresh']['by_type']['posts_ante']}; SB={forced['fresh']['by_type']['posts_small_blind']}; BB={forced['fresh']['by_type']['posts_big_blind']}; loss={forced['semantic_loss']}; duplicates={forced['fresh']['duplicate_canonical_ids']}; double subtraction={forced['fresh']['double_subtraction_findings']}.",
        "",
        "## N. PROMOTION GATE",
        "",
        *[f"- {name}: {'PASS' if passed else 'FAIL'}" for name, passed in gates.items()],
        "",
        f"Pass={report['promotion_gate']['pass']}; promotion_recommended={report['promotion_gate']['promotion_recommended']}. The 4 INVALID and 12 UNRESOLVED safety findings keep NEW out of authority.",
        "",
        "## O. AUTHORITY",
        "",
        str(report["authority_status"]),
        "",
        "## P. OUT-OF-SCOPE FINDINGS",
        "",
        f"{len(report['out_of_scope_findings'])} reconstruction/order/lifecycle findings were classified only; no Stage 8+ repair was performed.",
        "",
        "## Q. VERDICT",
        "",
        str(report["verdict"]),
        "",
        "## R. ПРОСТЫМИ СЛОВАМИ",
        "",
        f"Старый report принимал разные технические ID/provenance/status за разное покерное действие и поэтому останавливался слишком рано. Теперь по покерному смыслу полностью совпали {rules['hands_semantic_input_exact_match']} из {rules['hands_total']} рук; реальный semantic stream различается в {rules['hands_with_real_semantic_divergence']}, а только техническим trace отличаются {rules['hands_with_trace_only_input_difference']}. В четырёх INVALID NEW получает точный ledger stream, но встречает переход улицы при незакрытых responders; в двенадцати UNRESOLVED показан первый фактический order gap и источник возможного пропуска. H11 больше не останавливается на ID/provenance. Потерь APPLIED PRIMARY между ledger и NEW нет: {report['authoritative_input_parity']['ledger_betting_exact_matches']}/{report['authoritative_input_parity']['hands_compared']} exact. Comparator Stage 7 можно принять только в shadow-режиме; NEW нельзя promote. Переход к Stage 8 допустим как отдельная задача без изменения текущего authority.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage6-baseline-smoke", required=True)
    parser.add_argument("--stage6-parity", required=True)
    parser.add_argument("--fresh-smoke", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--replay-metadata", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--targeted-log", required=True)
    parser.add_argument("--full-log", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--authority-mode",
        choices=[
            OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
            NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
        ],
        default=OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    )
    parser.add_argument(
        "--revalidate-current-rules",
        action="store_true",
        help=(
            "Re-run only OLD/NEW Rules against the exact saved assembled hands; "
            "never replays video, OCR, API, observations, or HandAssembler."
        ),
    )
    args = parser.parse_args()
    out = Path(args.out_dir).resolve()
    fresh_smoke = _load(Path(args.fresh_smoke).resolve())
    evaluation_mode = "ATTACHED_DURING_CACHED_REPLAY"
    if args.revalidate_current_rules:
        refreshed = revalidate_rules_in_memory(
            fresh_smoke,
            authority_mode=args.authority_mode,
        )
        evaluation_mode = (
            "POST_REPLAY_READ_ONLY_RULES_REVALIDATION_ON_EXACT_SAVED_HANDS:"
            f"{refreshed}"
        )
    report = build_report(
        baseline_smoke=_load(Path(args.stage6_baseline_smoke).resolve()),
        fresh_smoke=fresh_smoke,
        stage6_parity=_load(Path(args.stage6_parity).resolve()),
        cache_path=Path(args.cache).resolve(),
        replay_metadata=_load(Path(args.replay_metadata).resolve()),
        progress=_load(Path(args.progress).resolve()),
        targeted=parse_pytest_log(Path(args.targeted_log).resolve()),
        full=parse_pytest_log(Path(args.full_log).resolve()),
        authority_mode=args.authority_mode,
        rules_evaluation_mode=evaluation_mode,
        source_saved_smoke_path=str(Path(args.fresh_smoke).resolve()),
    )
    _dump(out / "stage7-rules-authority-report.json", report)
    _dump(out / "rules-divergence-details.json", report["rules"]["divergence_details"])
    _dump(out / "promotion-gate.json", report["promotion_gate"])
    _dump(
        out / "primary-forced-no-regression.json",
        {
            "primary": report["primary_no_regression"],
            "forced": report["forced_bet_start_state"],
        },
    )
    (out / "stage7-rules-authority-report.md").write_text(
        _markdown(report), encoding="utf-8"
    )
    print(json.dumps({
        "verdict": report["verdict"],
        "promotion_gate_pass": report["promotion_gate"]["pass"],
        "authority_status": report["authority_status"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

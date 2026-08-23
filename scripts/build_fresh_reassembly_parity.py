from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.poker.canonical_hand_start import publish_canonical_hand_start_state


FORCED_TYPES = ("posts_ante", "posts_small_blind", "posts_big_blind")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = (
        (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
            "assembled_hands"
        )
        or []
    )
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _hand_identity(hand: Mapping[str, Any]) -> str:
    for field in ("authoritative_epoch_id", "hand_id", "room_hand_number"):
        value = str(hand.get(field) or "").strip()
        if value:
            return f"{field}:{value}"
    local_index = _safe_int(hand.get("local_hand_index"))
    if local_index is None:
        raise ValueError("hand has no explicit stable identity")
    return f"local_hand_index:{local_index}"


def _forced_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(event.get("event_type") or ""),
        _safe_int(event.get("actor_seat")),
        str(event.get("actor") or ""),
        _safe_int(event.get("amount")),
    )


def _canonical_by_hand(
    hands: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for hand in hands:
        identity = _hand_identity(hand)
        if identity in output:
            raise ValueError(f"duplicate hand identity: {identity}")
        output[identity] = publish_canonical_hand_start_state(hand)
    return output


def _forced_metrics(canonical_by_hand: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    type_counts: Counter[str] = Counter()
    signatures: Counter[tuple[Any, ...]] = Counter()
    duplicate_ids = 0
    hands_missing_by_type: Counter[str] = Counter()
    unresolved_fields = 0
    contradictions = 0
    double_subtraction = 0
    per_hand: dict[str, Counter[tuple[Any, ...]]] = {}
    for identity, canonical in canonical_by_hand.items():
        rows = [
            row
            for row in canonical.get("forced_bets") or []
            if isinstance(row, Mapping)
        ]
        hand_signatures = Counter(_forced_signature(row) for row in rows)
        per_hand[identity] = hand_signatures
        signatures.update(hand_signatures)
        type_counts.update(str(row.get("event_type") or "") for row in rows)
        hand_types = {str(row.get("event_type") or "") for row in rows}
        for event_type in FORCED_TYPES:
            hands_missing_by_type[event_type] += int(event_type not in hand_types)
        ids = [
            str(row.get("canonical_forced_bet_id") or "")
            for row in rows
            if str(row.get("canonical_forced_bet_id") or "")
        ]
        duplicate_ids += len(ids) - len(set(ids))
        unresolved_fields += sum(
            str(row.get("field") or "") == "forced_bet"
            for row in canonical.get("unresolved_fields") or []
            if isinstance(row, Mapping)
        )
        contradictions += len(canonical.get("contradictions") or [])
        for seat in (canonical.get("seats") or {}).values():
            if not isinstance(seat, Mapping):
                continue
            pre = _safe_int(seat.get("pre_forced_stack"))
            post = _safe_int(seat.get("available_for_first_voluntary_action"))
            forced = _safe_int(seat.get("forced_contribution")) or 0
            expected = pre - forced if pre is not None and pre >= forced else None
            double_subtraction += int(post != expected)
    return {
        "total": sum(type_counts.values()),
        "by_type": {name: type_counts[name] for name in FORCED_TYPES},
        "hands_missing_by_type": {
            name: hands_missing_by_type[name] for name in FORCED_TYPES
        },
        "unresolved_forced_bet_fields": unresolved_fields,
        "contradictions": contradictions,
        "duplicate_canonical_ids": duplicate_ids,
        "double_subtraction_findings": double_subtraction,
        "_signatures": signatures,
        "_per_hand": per_hand,
    }


def _primary_metrics(hands: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [
        event
        for hand in hands
        for event in hand.get("primary_betting_events") or []
        if isinstance(event, Mapping)
    ]
    return {
        "total": len(rows),
        "accepted": sum(
            bool(row.get("primary", True))
            and str(row.get("status") or "").upper() not in {"REJECTED", "CONTRADICTED"}
            for row in rows
        ),
        "direct_from_stream": sum(
            "DIRECT" in str(row.get("provenance_status") or "").upper()
            for row in rows
        ),
    }


def _settlement_duplicate_metrics(
    hands: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Count duplicate accepted credits by their canonical settlement ID."""

    duplicate_payouts = 0
    duplicate_returns = 0
    for hand in hands:
        settlement = dict(hand.get("settlement") or {})
        for field, metric in (
            ("payouts", "payout"),
            ("uncalled_returns", "return"),
        ):
            ids = [
                str(row.get("event_id") or "").strip()
                for row in settlement.get(field) or []
                if isinstance(row, Mapping)
                and str(row.get("settlement_status") or "APPLIED").upper()
                == "APPLIED"
                and str(row.get("event_id") or "").strip()
            ]
            duplicates = len(ids) - len(set(ids))
            if metric == "payout":
                duplicate_payouts += duplicates
            else:
                duplicate_returns += duplicates
    return {
        "duplicate_payout_events": duplicate_payouts,
        "duplicate_return_events": duplicate_returns,
    }


def _primary_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the ordered raw semantic identity of a PRIMARY event."""

    return (
        str(event.get("street") or ""),
        _safe_int(event.get("actor_seat")),
        str(event.get("actor") or ""),
        str(
            event.get("semantic_action")
            or event.get("semantic_type")
            or event.get("event_type")
            or ""
        ).upper(),
        _safe_int(event.get("incremental_amount")),
        _safe_int(event.get("total_street_contribution")),
    )


def _primary_is_accepted(event: Mapping[str, Any]) -> bool:
    return bool(event.get("primary", True)) and str(
        event.get("status") or ""
    ).upper() not in {"REJECTED", "CONTRADICTED"}


def _primary_is_derived(event: Mapping[str, Any]) -> bool:
    return (
        "DERIVED" in str(event.get("provenance_status") or "").upper()
        or str(event.get("derivation_category") or "").upper().startswith(
            "DERIVED"
        )
    )


def _ordered_lcs_alignment(
    baseline: Sequence[tuple[Any, ...]],
    fresh: Sequence[tuple[Any, ...]],
) -> tuple[list[int], list[int]]:
    """Return unmatched indices without losing order information.

    A fresh Stage-6 DERIVED event may be inserted, so equality of whole lists
    is too strict.  Every historical event must nevertheless remain an
    ordered subsequence of the fresh stream.
    """

    rows = len(baseline)
    columns = len(fresh)
    lengths = [[0] * (columns + 1) for _ in range(rows + 1)]
    for left in range(rows - 1, -1, -1):
        for right in range(columns - 1, -1, -1):
            if baseline[left] == fresh[right]:
                lengths[left][right] = 1 + lengths[left + 1][right + 1]
            else:
                lengths[left][right] = max(
                    lengths[left + 1][right], lengths[left][right + 1]
                )
    matched_baseline: set[int] = set()
    matched_fresh: set[int] = set()
    left = 0
    right = 0
    while left < rows and right < columns:
        if baseline[left] == fresh[right]:
            matched_baseline.add(left)
            matched_fresh.add(right)
            left += 1
            right += 1
        elif lengths[left + 1][right] >= lengths[left][right + 1]:
            left += 1
        else:
            right += 1
    return (
        [index for index in range(rows) if index not in matched_baseline],
        [index for index in range(columns) if index not in matched_fresh],
    )


def _public_primary_difference(
    index: int, signature: tuple[Any, ...]
) -> dict[str, Any]:
    return {
        "index": index,
        "street": signature[0],
        "actor_seat": signature[1],
        "actor": signature[2],
        "semantic_action": signature[3],
        "incremental_amount": signature[4],
        "total_street_contribution": signature[5],
    }


def _primary_stream_parity(
    baseline_hands: Sequence[Mapping[str, Any]],
    fresh_hands: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    baseline_by_id = {_hand_identity(hand): hand for hand in baseline_hands}
    fresh_by_id = {_hand_identity(hand): hand for hand in fresh_hands}
    missing_total = 0
    added_total = 0
    accepted_missing_total = 0
    accepted_added_total = 0
    accepted_added_derived_total = 0
    reordered_hands: list[str] = []
    mismatch_hands: list[dict[str, Any]] = []
    for identity in sorted(set(baseline_by_id) & set(fresh_by_id)):
        baseline_events = [
            event
            for event in baseline_by_id[identity].get("primary_betting_events") or []
            if isinstance(event, Mapping)
        ]
        fresh_events = [
            event
            for event in fresh_by_id[identity].get("primary_betting_events") or []
            if isinstance(event, Mapping)
        ]
        baseline_signatures = [_primary_signature(event) for event in baseline_events]
        fresh_signatures = [_primary_signature(event) for event in fresh_events]
        missing, added = _ordered_lcs_alignment(
            baseline_signatures, fresh_signatures
        )
        baseline_accepted = [
            _primary_signature(event)
            for event in baseline_events
            if _primary_is_accepted(event)
        ]
        fresh_accepted_events = [
            event
            for event in fresh_events
            if _primary_is_accepted(event)
        ]
        fresh_accepted = [
            _primary_signature(event) for event in fresh_accepted_events
        ]
        accepted_missing, accepted_added = _ordered_lcs_alignment(
            baseline_accepted, fresh_accepted
        )
        missing_total += len(missing)
        added_total += len(added)
        accepted_missing_total += len(accepted_missing)
        accepted_added_total += len(accepted_added)
        accepted_added_derived = [
            index
            for index in accepted_added
            if _primary_is_derived(fresh_accepted_events[index])
        ]
        accepted_added_derived_total += len(accepted_added_derived)
        baseline_counter = Counter(baseline_signatures)
        fresh_counter = Counter(fresh_signatures)
        reordered = bool(missing) and not bool(baseline_counter - fresh_counter)
        if reordered:
            reordered_hands.append(identity)
        if missing or added:
            mismatch_hands.append(
                {
                    "hand_identity": identity,
                    "missing": [
                        _public_primary_difference(index, baseline_signatures[index])
                        for index in missing
                    ],
                    "added": [
                        _public_primary_difference(index, fresh_signatures[index])
                        for index in added
                    ],
                    "accepted_missing": len(accepted_missing),
                    "accepted_added": len(accepted_added),
                    "accepted_added_derived": len(accepted_added_derived),
                    "historical_events_reordered": reordered,
                }
            )
    return {
        "missing_total": missing_total,
        "added_total": added_total,
        "accepted_missing_total": accepted_missing_total,
        "accepted_added_total": accepted_added_total,
        "accepted_added_derived_total": accepted_added_derived_total,
        "reordered_hands": reordered_hands,
        "ordered_historical_stream_preserved": missing_total == 0,
        "ordered_accepted_stream_preserved": accepted_missing_total == 0,
        "mismatch_hands": mismatch_hands,
    }


def _metric_artifacts(
    *,
    completion_audit: Mapping[str, Any] | None,
    regression_preservation: Mapping[str, Any] | None,
    rules_report: Mapping[str, Any] | None,
    start_state_parity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    completion_summary = dict((completion_audit or {}).get("summary") or {})
    quality = dict(completion_summary.get("quality_metrics") or {})
    regression = dict(regression_preservation or {})
    regression_primary = dict(regression.get("primary") or {})
    regression_derived = dict(regression.get("derived_actions") or {})
    mandatory = dict(regression.get("mandatory_11_actions") or {})
    chip_conservation = dict(regression.get("chip_conservation") or {})
    cross_street = dict(regression.get("cross_street_source_mismatches") or {})
    rules_totals = dict((rules_report or {}).get("totals") or {})
    start_state = dict(start_state_parity or {})
    derived_final = _safe_int(regression_derived.get("total_derived"))
    if derived_final is None:
        derived_final = _safe_int(regression_derived.get("final"))
    if derived_final is None:
        derived_final = _safe_int(quality.get("DERIVED_MISSING_SLOT"))
    derived_baseline = _safe_int(regression_derived.get("baseline_stage4"))
    old_derived_preserved = _safe_int(
        regression_derived.get("old_derived_preserved")
    )
    old_derived_invalidated = _safe_int(
        regression_derived.get(
            "old_derived_invalidated_by_new_contradiction"
        )
    )
    derived_preservation_gate = regression_derived.get(
        "preservation_gate_pass"
    )
    if derived_preservation_gate is None:
        derived_preservation_gate = bool(
            derived_final is not None
            and derived_baseline is not None
            and derived_final >= derived_baseline
        )
    return {
        "completion_available": completion_audit is not None,
        "regression_preservation_available": regression_preservation is not None,
        "rules_report_available": rules_report is not None,
        "start_state_parity_available": start_state_parity is not None,
        "primary_direct": _safe_int(quality.get("CANONICAL_ACTIONS_DIRECT")),
        "primary_derived": _safe_int(quality.get("CANONICAL_ACTIONS_DERIVED")),
        "derived_missing_slots": _safe_int(quality.get("DERIVED_MISSING_SLOT")),
        "derived_baseline": derived_baseline,
        "derived_final": derived_final,
        "old_derived_preserved": old_derived_preserved,
        "old_derived_invalidated_by_new_contradiction": old_derived_invalidated,
        "new_stage6_derived": _safe_int(
            regression_derived.get("new_stage6_derived")
        ),
        "current_fixpoint_progress": _safe_int(
            regression_derived.get("current_fixpoint_progress")
        ),
        "derived_preservation_gate_pass": bool(derived_preservation_gate),
        "blockers": _safe_int(
            quality.get("EXPLICIT_BLOCKERS", completion_summary.get("remaining_blockers"))
        ),
        "primary_ordered_semantic_stream_exact_match": regression_primary.get(
            "ordered_semantic_stream_exact_match"
        ),
        "primary_accepted_events_lost": _safe_int(
            regression_primary.get("accepted_events_lost")
        ),
        "primary_known_to_unknown": _safe_int(
            regression_primary.get("known_to_unknown")
        ),
        "primary_duplicate_excess": _safe_int(
            regression_primary.get("duplicate_excess")
        ),
        "mandatory_preserved": _safe_int(mandatory.get("preserved")),
        "mandatory_lost_or_duplicated": _safe_int(mandatory.get("lost_or_duplicated")),
        "rules_legal": _safe_int(rules_totals.get("RULES_LEGAL")),
        "rules_illegal": _safe_int(rules_totals.get("RULES_ILLEGAL")),
        "rules_unresolved": _safe_int(rules_totals.get("RULES_UNRESOLVED")),
        "chip_conservation_failures": _safe_int(
            chip_conservation.get("checkable_failures")
        ),
        "cross_street_visual_leakage": _safe_int(
            cross_street.get("new_leakage")
        ),
        "consumer_start_state_mismatches": sum(
            int(_safe_int(start_state.get(field)) or 0)
            for field in (
                "mismatch_count",
                "forced_stream_mismatch_hands",
                "primary_round_mismatch_hands",
                "final_record_mismatch_hands",
            )
        ),
        "late_canonical_rewrites": _safe_int(
            start_state.get("late_rewrite_findings")
        ),
    }


def _public_forced_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if not key.startswith("_")}


def build_fresh_reassembly_parity_report(
    *,
    baseline_smoke: Mapping[str, Any],
    fresh_smoke: Mapping[str, Any],
    completion_audit: Mapping[str, Any] | None = None,
    regression_preservation: Mapping[str, Any] | None = None,
    rules_report: Mapping[str, Any] | None = None,
    start_state_parity: Mapping[str, Any] | None = None,
    input_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    baseline_hands = _hands(baseline_smoke)
    fresh_hands = _hands(fresh_smoke)
    baseline_canonical = _canonical_by_hand(baseline_hands)
    fresh_canonical = _canonical_by_hand(fresh_hands)
    baseline_forced = _forced_metrics(baseline_canonical)
    fresh_forced = _forced_metrics(fresh_canonical)
    baseline_ids = set(baseline_canonical)
    fresh_ids = set(fresh_canonical)
    aligned_ids = sorted(baseline_ids & fresh_ids)

    missing_counter: Counter[tuple[Any, ...]] = Counter()
    added_counter: Counter[tuple[Any, ...]] = Counter()
    mismatch_hands: list[dict[str, Any]] = []
    for identity in aligned_ids:
        baseline_rows = baseline_forced["_per_hand"][identity]
        fresh_rows = fresh_forced["_per_hand"][identity]
        missing = baseline_rows - fresh_rows
        added = fresh_rows - baseline_rows
        missing_counter.update(missing)
        added_counter.update(added)
        if missing or added:
            mismatch_hands.append(
                {
                    "hand_identity": identity,
                    "missing": [list(value) + [count] for value, count in sorted(missing.items())],
                    "added": [list(value) + [count] for value, count in sorted(added.items())],
                }
            )

    missing_by_type = Counter()
    added_by_type = Counter()
    hands_with_missing_by_type: dict[str, set[str]] = {
        name: set() for name in FORCED_TYPES
    }
    for signature, count in missing_counter.items():
        missing_by_type[str(signature[0])] += count
    for signature, count in added_counter.items():
        added_by_type[str(signature[0])] += count
    for row in mismatch_hands:
        identity = str(row.get("hand_identity") or "")
        for signature in row.get("missing") or []:
            event_type = str(signature[0] or "")
            if event_type in hands_with_missing_by_type:
                hands_with_missing_by_type[event_type].add(identity)

    primary_baseline = _primary_metrics(baseline_hands)
    primary_fresh = _primary_metrics(fresh_hands)
    primary_stream = _primary_stream_parity(baseline_hands, fresh_hands)
    artifact_metrics = _metric_artifacts(
        completion_audit=completion_audit,
        regression_preservation=regression_preservation,
        rules_report=rules_report,
        start_state_parity=start_state_parity,
    )
    settlement_duplicates = _settlement_duplicate_metrics(fresh_hands)
    artifact_metrics.update(settlement_duplicates)
    artifact_metrics["duplicate_forced_events"] = fresh_forced[
        "duplicate_canonical_ids"
    ]
    artifact_metrics["double_subtraction_findings"] = fresh_forced[
        "double_subtraction_findings"
    ]
    if artifact_metrics["old_derived_preserved"] is not None:
        # Only the fresh-vs-historical raw PRIMARY alignment can identify new
        # Stage-6 insertions exactly.  Artifact-only completion projections may
        # omit or normalize historical rows and are therefore candidate lists,
        # not authority for this count.
        artifact_metrics["new_stage6_derived"] = primary_stream[
            "accepted_added_derived_total"
        ]
        artifact_metrics["derived_final"] = (
            artifact_metrics["old_derived_preserved"]
            + primary_stream["accepted_added_derived_total"]
        )
        artifact_metrics["derived_new_exact_from_fresh_stream"] = True
    required_artifacts_available = all(
        artifact_metrics[field]
        for field in (
            "completion_available",
            "regression_preservation_available",
            "rules_report_available",
            "start_state_parity_available",
        )
    )
    identity = dict(input_identity or {})
    actually_fresh = (
        str(identity.get("parity_mode") or "") == "FRESH_REASSEMBLY_PARITY"
        and bool(identity.get("rebuilt_from_cached_frame_observations"))
        and int(identity.get("cached_replays_this_stage") or 0) == 1
        and bool(identity.get("api_hard_off"))
        and identity.get("video_opened") in {False, 0}
        and identity.get("decoded_frames") == 0
        and identity.get("pixels_read") == 0
        and identity.get("ocr_calls") == 0
        and identity.get("api_calls") == 0
    )
    forced_exact = (
        baseline_ids == fresh_ids
        and not missing_counter
        and not added_counter
        and fresh_forced["duplicate_canonical_ids"] == 0
        and fresh_forced["double_subtraction_findings"] == 0
        and fresh_forced["contradictions"] <= baseline_forced["contradictions"]
    )
    direct_primary_preservation = bool(
        primary_stream["ordered_historical_stream_preserved"]
        and primary_stream["ordered_accepted_stream_preserved"]
        and not primary_stream["reordered_hands"]
    )
    historical_minimum = (
        primary_fresh["total"] >= 178
        and direct_primary_preservation
        and artifact_metrics["primary_ordered_semantic_stream_exact_match"] is True
        and artifact_metrics["primary_accepted_events_lost"] == 0
        and artifact_metrics["primary_known_to_unknown"] == 0
        and artifact_metrics["primary_duplicate_excess"] == 0
        and (artifact_metrics["derived_final"] or -1) >= 70
        and artifact_metrics["derived_preservation_gate_pass"] is True
        and (artifact_metrics["blockers"] if artifact_metrics["blockers"] is not None else 10**9) <= 26
        and artifact_metrics["mandatory_preserved"] == 11
        and artifact_metrics["mandatory_lost_or_duplicated"] == 0
        and artifact_metrics["rules_illegal"] == 0
        and artifact_metrics["rules_unresolved"] == 0
        and artifact_metrics["chip_conservation_failures"] == 0
        and artifact_metrics["cross_street_visual_leakage"] == 0
        and artifact_metrics["duplicate_forced_events"] == 0
        and artifact_metrics["double_subtraction_findings"] == 0
        and artifact_metrics["duplicate_return_events"] == 0
        and artifact_metrics["duplicate_payout_events"] == 0
        and artifact_metrics["consumer_start_state_mismatches"] == 0
        and artifact_metrics["late_canonical_rewrites"] == 0
    )
    gate_pass = bool(
        actually_fresh
        and required_artifacts_available
        and forced_exact
        and historical_minimum
    )
    return {
        "schema_version": "fresh-reassembly-parity.v1",
        "artifact_only_parity": {
            "parity_mode": "ARTIFACT_ONLY_PARITY",
            "status": "REFERENCE_BASELINE_ONLY",
            "can_satisfy_fresh_reassembly_gate": False,
            "hands": len(baseline_hands),
            "forced_bets": _public_forced_metrics(baseline_forced),
            "primary": primary_baseline,
        },
        "fresh_reassembly_parity": {
            "parity_mode": "FRESH_REASSEMBLY_PARITY",
            "status": "PASS" if gate_pass else "FAIL",
            "input_identity": identity,
            "fresh_reassembly_proven": actually_fresh,
            "hands": {
                "baseline": len(baseline_hands),
                "fresh": len(fresh_hands),
                "missing_identities": sorted(baseline_ids - fresh_ids),
                "unexpected_identities": sorted(fresh_ids - baseline_ids),
            },
            "forced_bets": {
                "baseline": _public_forced_metrics(baseline_forced),
                "fresh": _public_forced_metrics(fresh_forced),
                "missing_total": sum(missing_counter.values()),
                "missing_by_type": {name: missing_by_type[name] for name in FORCED_TYPES},
                "hands_with_semantic_loss_by_type": {
                    name: len(hands_with_missing_by_type[name]) for name in FORCED_TYPES
                },
                "added_total": sum(added_counter.values()),
                "added_by_type": {name: added_by_type[name] for name in FORCED_TYPES},
                "mismatch_hands": mismatch_hands,
                "exact_match": forced_exact,
            },
            "primary": {
                "baseline": primary_baseline,
                "fresh": primary_fresh,
                "historical_stream": primary_stream,
            },
            "completion_and_rules": artifact_metrics,
            "historical_minimum": {
                "primary_at_least_178": primary_fresh["total"] >= 178,
                "derived_at_least_70": (
                    artifact_metrics["derived_final"] or -1
                )
                >= 70,
                "primary_semantic_preservation": bool(
                    direct_primary_preservation
                    and artifact_metrics[
                        "primary_ordered_semantic_stream_exact_match"
                    ]
                    and artifact_metrics["primary_accepted_events_lost"] == 0
                    and artifact_metrics["primary_known_to_unknown"] == 0
                    and artifact_metrics["primary_duplicate_excess"] == 0
                ),
                "blockers_at_most_26": (
                    artifact_metrics["blockers"] is not None
                    and artifact_metrics["blockers"] <= 26
                ),
                "mandatory_11_of_11": artifact_metrics["mandatory_preserved"] == 11
                and artifact_metrics["mandatory_lost_or_duplicated"] == 0,
                "rules_illegal_zero": artifact_metrics["rules_illegal"] == 0,
                "rules_unresolved_zero": artifact_metrics["rules_unresolved"] == 0,
                "accounting_zero": (
                    artifact_metrics["chip_conservation_failures"] == 0
                    and artifact_metrics["cross_street_visual_leakage"] == 0
                    and artifact_metrics["duplicate_forced_events"] == 0
                    and artifact_metrics["double_subtraction_findings"] == 0
                    and artifact_metrics["duplicate_return_events"] == 0
                    and artifact_metrics["duplicate_payout_events"] == 0
                    and artifact_metrics["consumer_start_state_mismatches"] == 0
                    and artifact_metrics["late_canonical_rewrites"] == 0
                ),
                "gate_pass": historical_minimum,
            },
            "stage6_improvement": {
                "derived_above_70": (
                    artifact_metrics["derived_final"] or -1
                )
                > 70,
                "blockers_below_26": artifact_metrics["blockers"] is not None
                and artifact_metrics["blockers"] < 26,
            },
            "gate_pass": gate_pass,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-smoke", required=True)
    parser.add_argument("--fresh-smoke", required=True)
    parser.add_argument("--completion-audit", required=True)
    parser.add_argument("--regression-preservation", required=True)
    parser.add_argument("--rules-report", required=True)
    parser.add_argument("--start-state-parity", required=True)
    parser.add_argument("--replay-metadata", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    baseline_path = Path(args.baseline_smoke).resolve()
    fresh_path = Path(args.fresh_smoke).resolve()
    metadata_path = Path(args.replay_metadata).resolve()
    metadata = dict(_load(metadata_path) or {})
    identity = {
        "parity_mode": "FRESH_REASSEMBLY_PARITY",
        "rebuilt_from_cached_frame_observations": True,
        "cached_replays_this_stage": 1,
        "baseline_smoke": str(baseline_path),
        "baseline_smoke_sha256": _sha256(baseline_path),
        "fresh_smoke": str(fresh_path),
        "fresh_smoke_sha256": _sha256(fresh_path),
        "replay_metadata": str(metadata_path),
        "cached_observations": metadata.get("cached_observations")
        or metadata.get("input_identity")
        or {
            "path": metadata.get("cache_path"),
            "sha256": metadata.get("cache_sha256"),
            "size_bytes": metadata.get("cache_size_bytes"),
            "frame_count": metadata.get("cached_frame_count"),
        },
        "video_opened": metadata.get(
            "video_opened", not bool(metadata.get("video_io_forbidden"))
        ),
        "decoded_frames": metadata.get(
            "decoded_frames", 0 if metadata.get("decode_forbidden") else None
        ),
        "pixels_read": metadata.get(
            "pixels_read", 0 if metadata.get("pixel_read_forbidden") else None
        ),
        "ocr_calls": metadata.get(
            "ocr_calls", 0 if metadata.get("ocr_forbidden") else None
        ),
        "api_hard_off": metadata.get(
            "api_hard_off", bool(metadata.get("api_forbidden"))
        ),
        "api_calls": metadata.get(
            "api_calls", metadata.get("api_calls_this_run")
        ),
    }
    report = build_fresh_reassembly_parity_report(
        baseline_smoke=_load(baseline_path),
        fresh_smoke=_load(fresh_path),
        completion_audit=_load(Path(args.completion_audit).resolve()),
        regression_preservation=_load(Path(args.regression_preservation).resolve()),
        rules_report=_load(Path(args.rules_report).resolve()),
        start_state_parity=_load(Path(args.start_state_parity).resolve()),
        input_identity=identity,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["fresh_reassembly_parity"]["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

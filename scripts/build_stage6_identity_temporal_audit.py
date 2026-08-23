"""Build Stage 6 seat-first identity and temporal/backward-proof audits."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gc
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


EVENT_SECTIONS = (
    "forced_bets",
    "preflop_events",
    "flop_events",
    "turn_events",
    "river_events",
    "showdown_events",
    "winner_events",
    "uncalled_bet_returned_events",
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hand_payload(smoke: Mapping[str, Any]) -> Mapping[str, Any]:
    return (
        (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {})
        if isinstance(smoke, Mapping)
        else {}
    )


def _hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in _hand_payload(smoke).get("assembled_hands") or []
        if isinstance(row, Mapping)
    ]


def _hand_identity(hand: Mapping[str, Any], index: int) -> str:
    return str(
        hand.get("authoritative_epoch_id")
        or hand.get("hand_id")
        or f"local:{index}"
    )


def _physical_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    source = event.get("source") if isinstance(event.get("source"), Mapping) else {}
    occurrence = (
        source.get("chip_occurrence_id")
        or source.get("action_occurrence_id")
        or source.get("occurrence_id")
        or source.get("line_hash")
    )
    return (
        str(event.get("event_type") or ""),
        str(event.get("street") or ""),
        _safe_int(event.get("actor_seat")),
        _safe_int(event.get("amount")),
        str(occurrence or "") or None,
    )


def _forced_rows(hands: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        _hand_identity(hand, index): [
            dict(row)
            for row in hand.get("forced_bets") or []
            if isinstance(row, Mapping)
        ]
        for index, hand in enumerate(hands)
    }


def _forced_substitutions(
    baseline: Mapping[str, Sequence[Mapping[str, Any]]],
    fresh: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for hand_id in sorted(set(baseline) & set(fresh)):
        baseline_counter = Counter(
            (
                str(row.get("event_type") or ""),
                _safe_int(row.get("actor_seat")),
                str(row.get("actor") or "") or None,
                _safe_int(row.get("amount")),
            )
            for row in baseline[hand_id]
        )
        fresh_counter = Counter(
            (
                str(row.get("event_type") or ""),
                _safe_int(row.get("actor_seat")),
                str(row.get("actor") or "") or None,
                _safe_int(row.get("amount")),
            )
            for row in fresh[hand_id]
        )
        missing = list((baseline_counter - fresh_counter).elements())
        added = list((fresh_counter - baseline_counter).elements())
        consumed: set[int] = set()
        for old in missing:
            compatible = [
                (index, new)
                for index, new in enumerate(added)
                if index not in consumed
                and new[0] == old[0]
                and new[3] == old[3]
            ]
            if not compatible:
                continue
            index, new = sorted(
                compatible,
                key=lambda item: (
                    item[1][1] != old[1],
                    item[1][2] != old[2],
                    item[0],
                ),
            )[0]
            consumed.add(index)
            if old[1] == new[1] and old[2] == new[2]:
                continue
            rows.append(
                {
                    "hand": hand_id,
                    "event_type": old[0],
                    "amount": old[3],
                    "baseline_seat": old[1],
                    "fresh_seat": new[1],
                    "baseline_actor": old[2],
                    "fresh_actor": new[2],
                    "seat_substitution": old[1] != new[1],
                    "actor_substitution": old[2] != new[2],
                }
            )
    return {
        "actor_substitutions": sum(bool(row["actor_substitution"]) for row in rows),
        "seat_substitutions": sum(bool(row["seat_substitution"]) for row in rows),
        "rows": rows,
    }


def _rejection_counts(hands: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    chip_math: Counter[str] = Counter()
    rules: Counter[str] = Counter()
    temporal: Counter[str] = Counter()
    for hand in hands:
        primary_report = (
            hand.get("primary_betting_report")
            if isinstance(hand.get("primary_betting_report"), Mapping)
            else {}
        )
        summary = (
            primary_report.get("chip_math_constraint_summary")
            if isinstance(primary_report.get("chip_math_constraint_summary"), Mapping)
            else {}
        )
        for reason, count in dict(summary.get("reason_counts") or {}).items():
            name = str(reason or "UNKNOWN")
            if name != "MATH_UNIQUE_SURVIVOR":
                chip_math[name] += int(_safe_int(count) or 0)
        slots = primary_report.get("mandatory_missing_action_slots") or []
        for slot in slots:
            if not isinstance(slot, Mapping):
                continue
            for rejected in slot.get("rejected_candidates") or []:
                if isinstance(rejected, Mapping):
                    reason = str(
                        rejected.get("reason")
                        or rejected.get("reason_code")
                        or rejected.get("status")
                        or "UNKNOWN"
                    ).upper()
                else:
                    reason = str(rejected or "UNKNOWN").upper()
                if any(token in reason for token in ("RULE", "ILLEGAL", "LEGALITY")):
                    rules[reason] += 1
                elif any(token in reason for token in ("TEMPORAL", "FUTURE", "IDENTITY", "CONTINUITY")):
                    temporal[reason] += 1
                else:
                    chip_math[reason] += 1
    return {
        "candidates_rejected_by_chip_math": sum(chip_math.values()),
        "chip_math_reason_counts": dict(sorted(chip_math.items())),
        "candidates_rejected_by_rules": sum(rules.values()),
        "rules_reason_counts": dict(sorted(rules.items())),
        "candidates_rejected_by_temporal_continuity": sum(temporal.values()),
        "temporal_reason_counts": dict(sorted(temporal.items())),
    }


def build_stage6_identity_temporal_audit(
    *,
    fresh_smoke: Mapping[str, Any],
    baseline_forced_by_hand: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    hand_payload = _hand_payload(fresh_smoke)
    hands = _hands(fresh_smoke)
    assembly_report = (
        hand_payload.get("hand_assembly_report")
        if isinstance(hand_payload.get("hand_assembly_report"), Mapping)
        else {}
    )
    identity_report = (
        assembly_report.get("identity_continuity")
        if isinstance(assembly_report.get("identity_continuity"), Mapping)
        else {}
    )
    future_report = (
        assembly_report.get("stage6_future_hand_reconciliation")
        if isinstance(assembly_report.get("stage6_future_hand_reconciliation"), Mapping)
        else {}
    )

    unresolved_events: list[dict[str, Any]] = []
    upgraded_events: list[dict[str, Any]] = []
    unresolved_slots: list[dict[str, Any]] = []
    prior_carry_resolutions = 0
    for hand_index, hand in enumerate(hands):
        hand_id = _hand_identity(hand, hand_index)
        for section in EVENT_SECTIONS:
            for event in hand.get(section) or []:
                if not isinstance(event, Mapping):
                    continue
                actor = str(event.get("actor") or "").strip()
                seat = _safe_int(event.get("actor_seat"))
                if seat is not None and not actor:
                    unresolved_events.append(
                        {
                            "hand": hand_id,
                            "section": section,
                            "physical_signature": list(_physical_signature(event)),
                            "identity_provenance": str(
                                event.get("identity_provenance") or "UNRESOLVED_IDENTITY"
                            ),
                        }
                    )
                if str(event.get("identity_provenance") or "") == "DERIVED_MULTI_HAND_CONTINUITY":
                    upgraded_events.append(
                        {
                            "hand": hand_id,
                            "section": section,
                            "actor": actor or None,
                            "physical_signature": list(_physical_signature(event)),
                            "source_epochs": list(event.get("identity_source_epochs") or []),
                            "physical_fields_preserved_by_identity_layer": True,
                        }
                    )
        primary_report = (
            hand.get("primary_betting_report")
            if isinstance(hand.get("primary_betting_report"), Mapping)
            else {}
        )
        for slot in primary_report.get("mandatory_missing_action_slots") or []:
            if isinstance(slot, Mapping) and bool(slot.get("blocker")):
                unresolved_slots.append({"hand": hand_id, **deepcopy(dict(slot))})
        carry = (
            hand.get("cross_hand_stack_carry")
            if isinstance(hand.get("cross_hand_stack_carry"), Mapping)
            else {}
        )
        prior_carry_resolutions += sum(
            str(row.get("decision") or "") == "MATHEMATICALLY_PROVEN_PLAYER_CARRY"
            for row in carry.get("decisions") or []
            if isinstance(row, Mapping)
        )

    future_rows = [
        dict(row)
        for row in future_report.get("rows") or []
        if isinstance(row, Mapping)
    ]
    future_decisions = [
        dict(decision)
        for row in future_rows
        for decision in dict(row.get("constraint_report") or {}).get("decisions") or []
        if isinstance(decision, Mapping)
    ]
    decision_counts = Counter(
        str(row.get("decision") or "UNKNOWN") for row in future_decisions
    )
    accepted_future = [row for row in future_rows if bool(row.get("accepted"))]
    derived_rows = list(identity_report.get("derived_rows") or [])
    rejection = _rejection_counts(hands)
    rejection["candidates_rejected_by_temporal_continuity"] += sum(
        count
        for decision, count in decision_counts.items()
        if decision in {
            "MATH_IDENTITY_CONTINUITY_UNPROVEN",
            "MATH_UNKNOWN_INTERVENING_EVENT",
        }
    )
    substitutions = _forced_substitutions(
        baseline_forced_by_hand or {}, _forced_rows(hands)
    )

    identity = {
        "schema_version": "stage6-identity-continuity-audit.v2",
        "status": str(identity_report.get("status") or "UNKNOWN"),
        "application_mode": str(
            identity_report.get("application_mode") or "UNKNOWN"
        ),
        "direct_identities": int(_safe_int(identity_report.get("direct_identities")) or 0),
        "unresolved_identities": int(_safe_int(identity_report.get("unresolved_identities")) or 0),
        "same_hand_stable_identities": int(
            _safe_int(identity_report.get("same_hand_stable_identities")) or 0
        ),
        "multi_hand_continuity_derived_identities": int(
            _safe_int(identity_report.get("multi_hand_continuity_derived_identities")) or 0
        ),
        "derived_identity_candidates_total": int(
            _safe_int(identity_report.get("derived_identity_candidates_total")) or 0
        ),
        "derived_identity_candidates_applied": int(
            _safe_int(identity_report.get("derived_identity_candidates_applied")) or 0
        ),
        "derived_identity_candidates_shadow_only": int(
            _safe_int(identity_report.get("derived_identity_candidates_shadow_only"))
            or 0
        ),
        "derived_identity_candidates_blocked_no_chain_anchor": int(
            _safe_int(
                identity_report.get(
                    "derived_identity_candidates_blocked_no_chain_anchor"
                )
            )
            or 0
        ),
        "derived_identity_candidates_blocked_transition": int(
            _safe_int(
                identity_report.get("derived_identity_candidates_blocked_transition")
            )
            or 0
        ),
        "derived_identity_candidates_blocked_conflict": int(
            _safe_int(
                identity_report.get("derived_identity_candidates_blocked_conflict")
            )
            or 0
        ),
        "derived_identity_candidates_blocked_source_change": int(
            _safe_int(
                identity_report.get(
                    "derived_identity_candidates_blocked_source_change"
                )
            )
            or 0
        ),
        "unresolved_seat_bound_events_retained": len(unresolved_events),
        "identities_upgraded_backward_from_future_hand": int(
            _safe_int(identity_report.get("identities_upgraded_backward_from_future_hand")) or 0
        ),
        "continuity_blocked_by_player_left": int(
            _safe_int(identity_report.get("continuity_blocked_by_player_left")) or 0
        ),
        "continuity_blocked_by_player_joined": int(
            _safe_int(identity_report.get("continuity_blocked_by_player_joined")) or 0
        ),
        "continuity_blocked_by_occupant_changed": int(
            _safe_int(identity_report.get("continuity_blocked_by_occupant_changed"))
            or 0
        ),
        "continuity_blocked_by_empty_seat": int(
            _safe_int(identity_report.get("continuity_blocked_by_empty_seat")) or 0
        ),
        "continuity_blocked_by_conflicting_nickname": int(
            _safe_int(identity_report.get("continuity_blocked_by_conflicting_nickname")) or 0
        ),
        "attempted_unsafe_bindings_rejected": int(
            _safe_int(identity_report.get("attempted_unsafe_bindings_rejected")) or 0
        ),
        "shadow_identity_candidates_not_applied": int(
            _safe_int(identity_report.get("shadow_identity_candidates_not_applied"))
            or 0
        ),
        "actor_seat_substitutions_against_baseline": substitutions,
        "same_physical_event_before_after_identity_upgrade": upgraded_events,
        "derived_identities": derived_rows,
        "applied_identity_rows": list(
            identity_report.get("applied_identity_rows") or []
        ),
        "shadow_identity_rows": list(
            identity_report.get("shadow_identity_rows") or []
        ),
        "same_hand_identity_candidates": list(
            identity_report.get("same_hand_candidate_rows") or []
        ),
        "unresolved_seat_bound_events": unresolved_events,
        "blocked_rows": list(identity_report.get("blocked_rows") or []),
    }
    temporal = {
        "schema_version": "stage6-temporal-backward-proof-audit.v1",
        "facts_resolved_using_later_hand": len(accepted_future) + len(derived_rows),
        "facts_resolved_using_earlier_hand": prior_carry_resolutions + len(derived_rows),
        "previous_hand_actions_resolved_by_next_hand_stack": len(accepted_future),
        "identity_gaps_resolved_by_surrounding_hands": len(derived_rows),
        **rejection,
        "future_constraint_decision_counts": dict(sorted(decision_counts.items())),
        "future_hand_rows": future_rows,
        "unresolved_after_exhausting_safe_constraints": {
            "identity_count": identity["unresolved_identities"],
            "seat_bound_event_count": len(unresolved_events),
            "mandatory_action_slot_count": len(unresolved_slots),
            "mandatory_action_slots": unresolved_slots,
        },
        "late_canonical_rewrites": sum(
            bool(row.get("canonical_start_rewritten")) for row in future_rows
        ),
    }
    return {"identity_audit": identity, "temporal_audit": temporal}


def _markdown(title: str, data: Mapping[str, Any]) -> str:
    lines = [f"# {title}", ""]
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            lines.append(f"- {key}: {value}")
    lines.extend(["", "## Detailed evidence", "", "```json"])
    lines.append(json.dumps(data, ensure_ascii=False, indent=2))
    lines.extend(["```", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--baseline-smoke")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    baseline_forced: dict[str, list[dict[str, Any]]] = {}
    if args.baseline_smoke:
        baseline_smoke = _load(Path(args.baseline_smoke).resolve())
        baseline_forced = _forced_rows(_hands(baseline_smoke))
        del baseline_smoke
        gc.collect()
    fresh_smoke = _load(Path(args.smoke).resolve())
    report = build_stage6_identity_temporal_audit(
        fresh_smoke=fresh_smoke,
        baseline_forced_by_hand=baseline_forced,
    )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = report["identity_audit"]
    temporal = report["temporal_audit"]
    (out_dir / "identity-continuity-audit.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "identity-continuity-audit.md").write_text(
        _markdown("Stage 6 Identity Continuity Audit", identity), encoding="utf-8"
    )
    (out_dir / "temporal-backward-proof-audit.json").write_text(
        json.dumps(temporal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "temporal-backward-proof-audit.md").write_text(
        _markdown("Stage 6 Temporal and Backward Proof Audit", temporal),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

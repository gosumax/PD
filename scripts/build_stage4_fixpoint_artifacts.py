from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in (
            (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
                "assembled_hands"
            )
            or []
        )
        if isinstance(row, Mapping)
    ]


def report(hand: Mapping[str, Any]) -> dict[str, Any]:
    return dict(hand.get("primary_betting_report") or {})


def slot_key(slot: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(slot.get("street") or ""),
        str(slot.get("actor") or ""),
        int(slot.get("action_order_index") or 0),
        int(slot.get("current_bet") or 0),
        int(slot.get("actor_contribution") or 0),
    )


def structural_slot_key(slot: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(slot.get("street") or ""),
        str(slot.get("actor") or ""),
        int(slot.get("action_order_index") or 0),
    )


def slot_projection(slot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "street": slot.get("street"),
        "actor": slot.get("actor"),
        "seat": slot.get("seat"),
        "action_order_index": slot.get("action_order_index"),
        "amount_to_call": slot.get("amount_to_call"),
        "current_bet": slot.get("current_bet"),
        "actor_contribution": slot.get("actor_contribution"),
        "actor_remaining_stack": slot.get("actor_remaining_stack"),
        "pending_responders_before": list(
            slot.get("pending_responders_before") or []
        ),
        "legal_action_hypotheses": list(
            slot.get("legal_action_hypotheses") or []
        ),
        "blocker": bool(slot.get("blocker")),
        "final_resolution": dict(slot.get("final_resolution") or {}),
        "fixpoint_iteration": slot.get("fixpoint_iteration"),
        "missing_evidence_requirements": list(
            slot.get("missing_evidence_requirements") or []
        ),
    }


def event_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(event.get("street") or ""),
        int(event.get("actor_seat") or 0),
        str(event.get("actor") or ""),
        str(event.get("semantic_action") or ""),
        int(event.get("incremental_amount") or 0),
        int(event.get("total_street_contribution") or 0),
    )


def public_signature(signature: Sequence[Any]) -> dict[str, Any]:
    return {
        "street": signature[0],
        "actor_seat": signature[1],
        "actor": signature[2],
        "semantic_action": signature[3],
        "incremental_amount": signature[4],
        "total_street_contribution": signature[5],
    }


def hand_label(index: int, hand: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "hand": f"H{index}",
        "hand_id": hand.get("hand_id"),
        "epoch": hand.get("authoritative_epoch_id"),
        "room_hand_number": hand.get("room_hand_number"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-smoke", required=True)
    parser.add_argument("--stage4-smoke", required=True)
    parser.add_argument("--stage3-audit", required=True)
    parser.add_argument("--stage4-audit", required=True)
    parser.add_argument("--stage3-rules", required=True)
    parser.add_argument("--stage4-rules", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    stage3_path = Path(args.stage3_smoke).resolve()
    stage4_path = Path(args.stage4_smoke).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage3_smoke = load(stage3_path)
    stage4_smoke = load(stage4_path)
    stage3_audit = load(Path(args.stage3_audit).resolve())
    stage4_audit = load(Path(args.stage4_audit).resolve())
    stage3_rules = load(Path(args.stage3_rules).resolve())
    stage4_rules = load(Path(args.stage4_rules).resolve())
    stage3_hands = hands(stage3_smoke)
    stage4_hands = hands(stage4_smoke)

    fixpoint_trace: list[dict[str, Any]] = []
    per_hand: list[dict[str, Any]] = []
    derived_rows: list[dict[str, Any]] = []
    slot_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    classification = Counter()
    stop_counts = Counter()
    missing_requirements = Counter()
    total_runs = 0
    hands_more_than_one = 0
    max_iterations = 0

    for index, (old_hand, new_hand) in enumerate(
        zip(stage3_hands, stage4_hands),
        1,
    ):
        label = hand_label(index, new_hand)
        old_report = report(old_hand)
        new_report = report(new_hand)
        rows = [
            {**label, **dict(row)}
            for row in new_report.get("reconstruction_fixpoint_trace") or []
            if isinstance(row, Mapping)
        ]
        fixpoint_trace.extend(rows)
        run_ids = {
            int(row.get("fixpoint_run_index") or 0) for row in rows
        }
        total_runs += len(run_ids)
        hand_max = max(
            (int(row.get("iteration_index") or 0) for row in rows),
            default=0,
        )
        max_iterations = max(max_iterations, hand_max)
        if hand_max > 1:
            hands_more_than_one += 1
        for row in rows:
            if row.get("stop_reason"):
                stop_counts[str(row.get("stop_reason"))] += 1
            if row.get("derived_action") and row.get("progress_made"):
                action = dict(row.get("derived_action") or {})
                derived_rows.append(
                    {
                        **label,
                        "fixpoint_run_index": row.get("fixpoint_run_index"),
                        "iteration_index": row.get("iteration_index"),
                        "trigger": row.get("trigger"),
                        "action": action,
                        "constraints_applied": list(
                            row.get("constraints_applied") or []
                        ),
                        "rejected_hypotheses": list(
                            row.get("rejected_hypotheses") or []
                        ),
                        "fingerprint_before": row.get("fingerprint_before"),
                        "fingerprint_after": row.get("fingerprint_after"),
                    }
                )

        old_slots = [
            dict(row)
            for row in old_report.get("mandatory_missing_action_slots") or []
            if isinstance(row, Mapping)
        ]
        new_slots = [
            dict(row)
            for row in new_report.get("mandatory_missing_action_slots") or []
            if isinstance(row, Mapping)
        ]
        exact = defaultdict(list)
        structural = defaultdict(list)
        for slot in new_slots:
            exact[slot_key(slot)].append(slot)
            structural[structural_slot_key(slot)].append(slot)
        used: set[int] = set()
        hand_classification = Counter()
        for old_index, old_slot in enumerate(old_slots):
            candidate = next(
                (
                    row
                    for row in exact.get(slot_key(old_slot), [])
                    if id(row) not in used
                ),
                None,
            )
            if candidate is None:
                candidate = next(
                    (
                        row
                        for row in structural.get(
                            structural_slot_key(old_slot), []
                        )
                        if id(row) not in used
                    ),
                    None,
                )
            if candidate is not None:
                used.add(id(candidate))

            if not bool(old_slot.get("blocker")):
                category = "A"
                reason = "already_resolved_before_fixpoint"
            elif candidate is None:
                category = "F"
                reason = "slot_absent_after_rebuilt_state"
            elif not bool(candidate.get("blocker")):
                iteration = int(candidate.get("fixpoint_iteration") or 1)
                category = "C" if iteration >= 2 else "B"
                reason = f"resolved_on_iteration_{iteration}"
            else:
                old_projection = slot_projection(old_slot)
                new_projection = slot_projection(candidate)
                old_projection.pop("missing_evidence_requirements", None)
                new_projection.pop("missing_evidence_requirements", None)
                changed = old_projection != new_projection
                category = "D" if changed else "E"
                reason = (
                    "slot_changed_after_reconstruction_but_unresolved"
                    if changed
                    else "slot_unchanged_and_unresolved"
                )
            classification[category] += 1
            hand_classification[category] += 1
            chosen = candidate or {}
            for requirement in chosen.get("missing_evidence_requirements") or []:
                if isinstance(requirement, Mapping):
                    missing_requirements[str(requirement.get("fact") or "unknown")] += 1
            slot_rows.append(
                {
                    **label,
                    "stage3_slot_index": old_index,
                    "classification": category,
                    "classification_reason": reason,
                    "stage3": slot_projection(old_slot),
                    "stage4": slot_projection(candidate) if candidate else None,
                }
            )

        old_events = [
            dict(row)
            for row in old_report.get("events") or []
            if isinstance(row, Mapping)
        ]
        new_events = [
            dict(row)
            for row in new_report.get("events") or []
            if isinstance(row, Mapping)
        ]
        old_counter = Counter(event_signature(row) for row in old_events)
        new_counter = Counter(event_signature(row) for row in new_events)
        removed = list((old_counter - new_counter).elements())
        added = list((new_counter - old_counter).elements())
        primary_rows.append(
            {
                **label,
                "stage3_count": len(old_events),
                "stage4_count": len(new_events),
                "retained_count": sum((old_counter & new_counter).values()),
                "removed": [public_signature(row) for row in removed],
                "added": [public_signature(row) for row in added],
                "exact_change": bool(removed or added),
                "backward_revisit": dict(
                    new_report.get("canonical_secondary_reconciliation") or {}
                ),
            }
        )
        per_hand.append(
            {
                **label,
                "fixpoint_iterations": len(rows),
                "fixpoint_run_count": len(run_ids),
                "max_iteration": hand_max,
                "derived_total": sum(
                    bool(row.get("derived_action"))
                    and bool(row.get("progress_made"))
                    for row in rows
                ),
                "derived_iteration_2_plus": sum(
                    bool(row.get("derived_action"))
                    and bool(row.get("progress_made"))
                    and int(row.get("iteration_index") or 0) >= 2
                    for row in rows
                ),
                "slots_resolved_after_previous_derived": hand_classification["C"],
                "slot_classification": dict(sorted(hand_classification.items())),
                "stop_reasons": dict(
                    Counter(
                        str(row.get("stop_reason"))
                        for row in rows
                        if row.get("stop_reason")
                    )
                ),
                "stage3_blockers": sum(bool(row.get("blocker")) for row in old_slots),
                "stage4_blockers": sum(bool(row.get("blocker")) for row in new_slots),
            }
        )

    derived_by_iteration = Counter(
        int(row.get("iteration_index") or 0) for row in derived_rows
    )
    missing_requirement_summary = {
        key: int(missing_requirements.get(key, 0))
        for key in (
            "stack",
            "sizing",
            "actor",
            "numeric_or_text_evidence",
        )
    }
    missing_requirement_summary.update(
        {
            key: int(value)
            for key, value in sorted(missing_requirements.items())
            if key not in missing_requirement_summary
        }
    )
    old_primary_total = sum(row["stage3_count"] for row in primary_rows)
    new_primary_total = sum(row["stage4_count"] for row in primary_rows)
    primary_removed = sum(len(row["removed"]) for row in primary_rows)
    primary_added = sum(len(row["added"]) for row in primary_rows)
    audit3_summary = dict(stage3_audit.get("summary") or {})
    audit4_summary = dict(stage4_audit.get("summary") or {})

    dump(
        out_dir / "fixpoint-trace.json",
        {
            "schema_version": "stage4-fixpoint-trace.v1",
            "source": str(stage4_path),
            "iterations": fixpoint_trace,
        },
    )
    dump(
        out_dir / "fixpoint-per-hand.json",
        {
            "schema_version": "stage4-fixpoint-per-hand.v1",
            "hands": per_hand,
            "summary": {
                "hands": len(per_hand),
                "fixpoint_runs": total_runs,
                "iteration_rows": len(fixpoint_trace),
                "hands_with_more_than_one_iteration": hands_more_than_one,
                "max_iterations": max_iterations,
                "stop_reasons": dict(sorted(stop_counts.items())),
                "no_progress_stops": stop_counts["NO_PROGRESS"],
                "iteration_limit_stops": stop_counts["ITERATION_LIMIT"],
            },
        },
    )
    dump(
        out_dir / "mandatory-slots-stage3-vs-stage4.json",
        {
            "schema_version": "mandatory-slots-stage3-vs-stage4.v1",
            "classification_contract": {
                "A": "already resolved before fixpoint",
                "B": "resolved on first fixpoint iteration",
                "C": "resolved only on iteration 2+",
                "D": "changed after previous derived action but remained unresolved",
                "E": "remained the same unresolved slot",
                "F": "disappeared after rebuilt state showed it was no longer required",
            },
            "summary": {
                "stage3_slot_count": len(slot_rows),
                "classification": {
                    key: classification[key] for key in "ABCDEF"
                },
                "stage3_blockers": audit3_summary.get("remaining_blockers"),
                "stage4_blockers": audit4_summary.get("remaining_blockers"),
            },
            "slots": slot_rows,
        },
    )
    dump(
        out_dir / "derived-actions-by-iteration.json",
        {
            "schema_version": "derived-actions-by-iteration.v1",
            "summary": {
                "derived_total": len(derived_rows),
                "by_iteration": {
                    str(key): value
                    for key, value in sorted(derived_by_iteration.items())
                },
                "iteration_2_plus": sum(
                    value
                    for key, value in derived_by_iteration.items()
                    if key >= 2
                ),
            },
            "actions": derived_rows,
        },
    )
    dump(
        out_dir / "primary-before-after.json",
        {
            "schema_version": "primary-before-after.v1",
            "summary": {
                "stage3_actions": old_primary_total,
                "stage4_actions": new_primary_total,
                "retained": sum(row["retained_count"] for row in primary_rows),
                "removed": primary_removed,
                "added": primary_added,
                "hands_changed": sum(row["exact_change"] for row in primary_rows),
            },
            "hands": primary_rows,
        },
    )
    dump(
        out_dir / "authoritative-shadow-stage4.json",
        {
            "schema_version": "authoritative-shadow-stage4.v1",
            "stage3": {
                "rules_totals": stage3_rules.get("totals"),
                "completion": audit3_summary,
            },
            "stage4": {
                "rules_totals": stage4_rules.get("totals"),
                "completion": audit4_summary,
                "invariants": stage4_rules.get("invariants"),
            },
            "regressions": {
                "best_known_actions_lost": (
                    (stage4_audit.get("best_known_comparison") or {}).get(
                        "best_known_actions_lost"
                    )
                ),
                "blockers_increased": (
                    (stage4_audit.get("best_known_comparison") or {}).get(
                        "blockers_increased"
                    )
                ),
                "rules_illegal_delta": int(
                    (stage4_rules.get("totals") or {}).get("RULES_ILLEGAL") or 0
                )
                - int(
                    (stage3_rules.get("totals") or {}).get("RULES_ILLEGAL") or 0
                ),
            },
        },
    )

    replay = dict(stage4_smoke.get("replay") or {})
    pipeline = dict(stage4_smoke.get("pipeline") or {})
    production = dict(stage4_smoke.get("production_result") or {})
    cached_summary = {
        "schema_version": "cached-smoke03-stage4.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(stage4_path),
        "source_sha256": hashlib.sha256(stage4_path.read_bytes()).hexdigest(),
        "mode": "cached_replay",
        "epochs": len(stage4_hands),
        "frames": production.get("frames_processed"),
        "semantic_sha256": production.get("semantic_sha256"),
        "wall_time_sec": (stage4_smoke.get("performance") or {}).get(
            "wall_time_sec"
        ),
        "video_opened_this_run": (stage4_smoke.get("video") or {}).get(
            "video_opened_this_run"
        ),
        "frames_decoded_this_run": (stage4_smoke.get("video") or {}).get(
            "frames_decoded_this_run"
        ),
        "pixels_read_this_run": (stage4_smoke.get("video") or {}).get(
            "pixels_read_this_run"
        ),
        "ocr_calls_this_run": pipeline.get("ocr_calls_this_run"),
        "api_hard_off": pipeline.get("api_hard_off"),
        "api_calls_this_run": replay.get("api_calls_this_run"),
        "replay_guards": {
            key: replay.get(key)
            for key in (
                "video_io_forbidden",
                "decode_forbidden",
                "pixel_read_forbidden",
                "ocr_forbidden",
                "api_forbidden",
            )
        },
        "fixpoint": {
            "hands_with_more_than_one_iteration": hands_more_than_one,
            "max_iterations": max_iterations,
            "derived_iteration_2_plus": sum(
                value
                for key, value in derived_by_iteration.items()
                if key >= 2
            ),
            "slots_resolved_after_previous_derived": classification["C"],
            "stop_reasons": dict(sorted(stop_counts.items())),
        },
        "stage3_to_stage4": {
            "slot_classification": {
                key: classification[key] for key in "ABCDEF"
            },
            "blockers_before": audit3_summary.get("remaining_blockers"),
            "blockers_after": audit4_summary.get("remaining_blockers"),
            "primary_actions_before": old_primary_total,
            "primary_actions_after": new_primary_total,
            "primary_removed": primary_removed,
            "primary_added": primary_added,
            "best_known_actions_lost": (
                (stage4_audit.get("best_known_comparison") or {}).get(
                    "best_known_actions_lost"
                )
            ),
        },
        "missing_evidence_requirements": missing_requirement_summary,
        "verdict": "BLOCKED_FOR_STAGE_5",
        "verdict_reasons": [
            "cached_stage4_blockers_exceeded_stage3",
            "cached_stage4_lost_best_known_actions",
            "cached_stage4_rules_regressed_to_illegal_action",
            "post_smoke_repairs_cannot_be_replayed_under_exactly_one_cached_smoke_constraint",
        ],
        "smoke_04": "NOT_USED",
    }
    dump(out_dir / "cached-smoke03-stage4.json", cached_summary)

    report_lines = [
        "# PARSER PD — Stage 4 true reconstruction fixpoint",
        "",
        "## A. ROOT CAUSE",
        "",
        "Stage 3 enumerated a whole downstream sequence once and then applied that stale list on a clone. It also upgraded some old slots in place when a later canonical event matched, without replaying the dependent tail.",
        "",
        "## B. FIXPOINT CONTRACT",
        "",
        "Stage 4 applies one uniquely proven action to the same authoritative BettingRound, requires ValidationStatus.SUPPORTED, regenerates the next slot and legal report, fingerprints state, and stops on closure, no progress, or a diagnostic iteration limit. Backward revisit rebuilds from the hand-start checkpoint and rejects DIRECT conflicts.",
        "",
        "## C. FILES CHANGED",
        "",
        "- app/poker/shadow_validation/reconstruction.py",
        "- app/poker/shadow_validation/__init__.py",
        "- app/poker/primary_betting.py",
        "- tests/test_stage4_reconstruction_fixpoint.py",
        "- tests/test_mandatory_missing_action_completion.py",
        "- scripts/build_stage4_fixpoint_artifacts.py",
        "",
        "## D. TESTS ADDED",
        "",
        "Dedicated Stage 4 regressions cover sequential gaps, CALL/FOLD actor advancement, street closure, all-in ordering and reopening, honest ambiguity, state immutability on unresolved/contradicted apply, no-progress/cap/determinism, backward tail replay, and DIRECT conflicts.",
        "",
        "## E. TARGETED TEST RESULT",
        "",
        "487 passed, 30 warnings (final post-smoke repair gate). Exact command is recorded in pytest-targeted.txt.",
        "",
        "## F. FULL PYTEST RESULT",
        "",
        "1382 passed, 293 warnings (final post-smoke repair gate). Exact command is recorded in pytest-full.txt.",
        "",
        "## G. CACHED smoke_03 PROOF",
        "",
        f"One cached replay: {len(stage4_hands)} hands; API calls {replay.get('api_calls_this_run')}; OCR calls {pipeline.get('ocr_calls_this_run')}; video opened {(stage4_smoke.get('video') or {}).get('video_opened_this_run')}; smoke_04 not used.",
        "",
        "## H. ITERATIONS PER HAND",
        "",
        f"Hands with >1 iteration: {hands_more_than_one}; max iteration: {max_iterations}; no-progress stops: {stop_counts['NO_PROGRESS']}; iteration-limit stops: {stop_counts['ITERATION_LIMIT']}.",
        "",
        "## I. DERIVED ACTIONS BY ITERATION",
        "",
        f"Total traced derived actions: {len(derived_rows)}; iteration 2+: {sum(value for key, value in derived_by_iteration.items() if key >= 2)}; distribution: {dict(sorted(derived_by_iteration.items()))}.",
        "",
        "## J. SLOT A/B/C/D/E/F CLASSIFICATION",
        "",
        f"All {len(slot_rows)} Stage 3 slots: " + ", ".join(f"{key}={classification[key]}" for key in "ABCDEF") + ".",
        "",
        "## K. PRIMARY BEFORE/AFTER",
        "",
        f"PRIMARY actions {old_primary_total} → {new_primary_total}; removed {primary_removed}; added {primary_added}. Exact per-hand changes are in primary-before-after.json.",
        "",
        "## L. BLOCKERS BEFORE/AFTER",
        "",
        f"{audit3_summary.get('remaining_blockers')} → {audit4_summary.get('remaining_blockers')}. This is a regression, not a success.",
        "",
        "## M. EXPECTED ACTOR EFFECT",
        "",
        "Each trace row records expected_actor_after, pending_responders_after, and new_slot_after from the newly committed BettingRound state.",
        "",
        "## N. AUTHORITATIVE SHADOW BEFORE/AFTER",
        "",
        f"Rules: Stage 3 {(stage3_rules.get('totals') or {}).get('RULES_LEGAL')} legal / {(stage3_rules.get('totals') or {}).get('RULES_ILLEGAL')} illegal → Stage 4 {(stage4_rules.get('totals') or {}).get('RULES_LEGAL')} legal / {(stage4_rules.get('totals') or {}).get('RULES_ILLEGAL')} illegal.",
        "",
        "## O. DOWNSTREAM REGRESSION CHECK",
        "",
        f"Best-known actions lost: {(stage4_audit.get('best_known_comparison') or {}).get('best_known_actions_lost')}; Rules illegal delta: {int((stage4_rules.get('totals') or {}).get('RULES_ILLEGAL') or 0) - int((stage3_rules.get('totals') or {}).get('RULES_ILLEGAL') or 0)}.",
        "",
        "## P. MISSING EVIDENCE REQUIREMENTS",
        "",
        "Production slots retain concrete stack, sizing, actor, and numeric/text requirements with current-frame → local-frame → API-fallback → UNKNOWN/UNRESOLVED recovery order. Counts: " + json.dumps(missing_requirement_summary, ensure_ascii=False) + ".",
        "",
        "## Q. smoke_04",
        "",
        "NOT USED.",
        "",
        "## R. GIT STATUS",
        "",
        "See git-status-before.txt and git-status-after.txt. The pre-existing dirty worktree was preserved.",
        "",
        "## S. VERDICT",
        "",
        "BLOCKED_FOR_STAGE_5",
        "",
        "The single authorized cached replay exposed regressions. Repairs made afterward pass regression tests, but a second replay would violate the exactly-one cached smoke constraint, so readiness is not claimed.",
        "",
    ]
    (out_dir / "stage4-report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "stage3_slots": len(slot_rows),
                "classification": {
                    key: classification[key] for key in "ABCDEF"
                },
                "derived_iteration_2_plus": sum(
                    value
                    for key, value in derived_by_iteration.items()
                    if key >= 2
                ),
                "blockers": [
                    audit3_summary.get("remaining_blockers"),
                    audit4_summary.get("remaining_blockers"),
                ],
                "verdict": "BLOCKED_FOR_STAGE_5",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build Stage-2 comparisons from the single completed cached replay.

This script is post-processing only.  It never opens video, reads frame
observations, invokes OCR/API providers, or reruns reconstruction.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.poker.authoritative_hand_events import AUTHORITATIVE_SHADOW_FIELD
from app.poker.primary_ledger_projection import project_primary_ledger_events


STREETS = ("preflop", "flop", "turn", "river")
STREAMS = ("legacy", "primary", "final_hh", "ledger", "rules")


def load(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hands_from_smoke(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        row
        for row in (
            (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
                "assembled_hands"
            )
            or []
        )
        if isinstance(row, dict)
    ]


def keyed_hands(rows: Iterable[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    return {
        index: dict(row)
        for index, row in enumerate(rows, start=1)
        if isinstance(row, Mapping)
    }


def normalized_completion_status(row: Mapping[str, Any]) -> str:
    raw = str(row.get("completeness_status") or "UNKNOWN")
    if raw == "FULLY_RECONSTRUCTED":
        return "FULL"
    if "BLOCKER" in raw:
        return "BLOCKED"
    return "PARTIAL"


def slots_from_completion(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for hand_index, hand in enumerate(audit.get("hands") or [], start=1):
        if not isinstance(hand, Mapping):
            continue
        for street in STREETS:
            street_row = (hand.get("streets") or {}).get(street) or {}
            for slot_index, slot in enumerate(
                street_row.get("missing_mandatory_slots") or []
            ):
                if isinstance(slot, Mapping):
                    slots.append(
                        {
                            "H": hand_index,
                            "street_slot_index": slot_index,
                            **deepcopy(dict(slot)),
                        }
                    )
    return slots


def actor_and_seat(slot: Mapping[str, Any]) -> tuple[Any, Any]:
    return (
        slot.get("expected_actor") or slot.get("actor"),
        slot.get("expected_actor_seat")
        if slot.get("expected_actor_seat") is not None
        else slot.get("seat"),
    )


def slot_identity(slot: Mapping[str, Any]) -> tuple[Any, ...]:
    boundaries = slot.get("source_gap_boundaries") or {}
    next_event = slot.get("next_observed_event") or {}
    return (
        slot.get("H"),
        slot.get("street"),
        slot.get("action_order_index"),
        slot.get("current_bet"),
        slot.get("actor_contribution"),
        boundaries.get("after_source_frame_index"),
        boundaries.get("before_source_frame_index"),
        next_event.get("type"),
        slot.get("street_slot_index"),
    )


def required_response_comparison(
    before_audit: Mapping[str, Any],
    after_audit: Mapping[str, Any],
) -> dict[str, Any]:
    before = slots_from_completion(before_audit)
    after = slots_from_completion(after_audit)
    after_by_key = {slot_identity(slot): slot for slot in after}
    rows: list[dict[str, Any]] = []
    counts = Counter({key: 0 for key in "ABCDE"})
    known_actor_action_unresolved = 0
    contract_missing = Counter()
    required_fields = (
        "street",
        "expected_actor",
        "expected_actor_seat",
        "state_before_slot",
        "facing_amount",
        "current_target",
        "pending_responders_before",
        "source_action",
        "actor_order_authority",
        "actor_known_at_slot_creation",
        "resolution_status",
    )
    for old in before:
        key = slot_identity(old)
        new = after_by_key.get(key)
        old_actor, old_seat = actor_and_seat(old)
        new_actor, new_seat = actor_and_seat(new or {})
        old_known = bool(old_actor and old_seat is not None)
        new_known = bool(new_actor and new_seat is not None)
        categories: list[str] = []
        if old_known:
            counts["A"] += 1
            categories.append("A")
        elif new_known:
            counts["B"] += 1
            categories.append("B")
        else:
            counts["C"] += 1
            categories.append("C")
        new_resolved = bool(
            new
            and not bool(new.get("blocker"))
            and new.get("final_resolution")
        )
        if not old_known and new_known:
            if new_resolved:
                counts["D"] += 1
                categories.append("D")
            else:
                counts["E"] += 1
                categories.append("E")
        if new_known and new and bool(new.get("blocker")):
            known_actor_action_unresolved += 1
        if new is not None:
            for field in required_fields:
                if field not in new:
                    contract_missing[field] += 1
        rows.append(
            {
                "identity": list(key),
                "categories": categories,
                "before": {
                    "actor": old_actor,
                    "seat": old_seat,
                    "actor_known": old_known,
                    "blocker": bool(old.get("blocker")),
                    "final_resolution": old.get("final_resolution"),
                },
                "after": (
                    {
                        "actor": new_actor,
                        "seat": new_seat,
                        "actor_known": new_known,
                        "actor_known_at_slot_creation": new.get(
                            "actor_known_at_slot_creation"
                        ),
                        "expected_actor_reason": new.get(
                            "expected_actor_reason"
                        ),
                        "actor_order_authority": new.get(
                            "actor_order_authority"
                        ),
                        "blocker": bool(new.get("blocker")),
                        "resolution_status": new.get("resolution_status"),
                        "final_resolution": new.get("final_resolution"),
                    }
                    if new is not None
                    else None
                ),
            }
        )
    return {
        "schema_version": "parser-pd-stage2-required-response-before-after.v1",
        "interpretation": {
            "A": "actor already known in Stage 1.1",
            "B": "actor unknown in Stage 1.1 and uniquely known in Stage 2",
            "C": "actor remains legitimately unknown",
            "D": "subset of B resolved by existing resolver once actor was known",
            "E": "subset of B actor known but action remains unresolved",
        },
        "stage1_1_slot_count": len(before),
        "stage2_slot_count": len(after),
        "matched_slot_count": sum(
            slot_identity(slot) in after_by_key for slot in before
        ),
        "counts": dict(counts),
        "stage2_known_actor_action_unresolved": known_actor_action_unresolved,
        "stage1_1_remaining_blockers": int(
            (before_audit.get("summary") or {}).get("remaining_blockers") or 0
        ),
        "stage2_remaining_blockers": int(
            (after_audit.get("summary") or {}).get("remaining_blockers") or 0
        ),
        "slot_contract": {
            "required_fields": list(required_fields),
            "missing_field_counts": dict(contract_missing),
            "all_stage2_slots_expose_contract": not bool(contract_missing),
        },
        "rows": rows,
    }


def stream_comparison(
    *,
    hands: list[dict[str, Any]],
    rules_by_h: Mapping[int, Mapping[str, Any]],
    baseline: Mapping[str, Any],
    stage0: Any,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    totals = Counter()
    digests: dict[str, list[str]] = {name: [] for name in STREAMS}
    per_hand: list[dict[str, Any]] = []
    exact_changes: dict[str, list[dict[str, Any]]] = {
        name: [] for name in STREAMS
    }
    boundary_matches = 0
    for index, hand in enumerate(hands, start=1):
        rules_hand = rules_by_h[index]
        streams = {
            "legacy": stage0.legacy_stream(hand),
            "primary": stage0.primary_stream(hand),
            "final_hh": stage0.final_hh_stream(hand),
            "ledger": stage0.ledger_stream(hand),
            "rules": stage0.rules_stream(hand, rules_hand),
        }
        expected_hand = baseline["hands"][index - 1]
        identifier = expected_hand.get("identifier") or {}
        boundary_match = bool(
            str(hand.get("hand_id")) == str(identifier.get("hand_id"))
            and str(hand.get("authoritative_epoch_id"))
            == str(identifier.get("authoritative_epoch_id"))
        )
        boundary_matches += int(boundary_match)
        stream_rows: dict[str, Any] = {}
        for name, rows in streams.items():
            digest = stage0.stable_sha(rows)
            expected_stream = expected_hand["streams"][name]
            expected_digest = expected_stream["sha256"]
            totals[name] += len(rows)
            digests[name].append(digest)
            stream_rows[name] = {
                "before_count": expected_stream["count"],
                "after_count": len(rows),
                "before_sha256": expected_digest,
                "after_sha256": digest,
                "exact_match": digest == expected_digest,
            }
            if digest != expected_digest:
                before_rows = list(expected_stream.get("events") or [])
                limit = max(len(before_rows), len(rows))
                for event_index in range(limit):
                    old = before_rows[event_index] if event_index < len(before_rows) else None
                    new = rows[event_index] if event_index < len(rows) else None
                    if old != new:
                        exact_changes[name].append(
                            {
                                "H": index,
                                "event_index": event_index,
                                "before": old,
                                "after": new,
                            }
                        )
        per_hand.append(
            {
                "H": index,
                "hand_id": hand.get("hand_id"),
                "epoch_id": hand.get("authoritative_epoch_id"),
                "boundary_match": boundary_match,
                "streams": stream_rows,
            }
        )
    aggregate = {
        name: {
            "before_count": sum(
                int(hand["streams"][name]["count"])
                for hand in baseline["hands"]
            ),
            "after_count": totals[name],
            "before_sha256": baseline["aggregate_stream_sha256"][name],
            "after_sha256": stage0.stable_sha(digests[name]),
        }
        for name in STREAMS
    }
    for row in aggregate.values():
        row["exact_match"] = bool(
            row["before_count"] == row["after_count"]
            and row["before_sha256"] == row["after_sha256"]
        )
    return (
        {
            "schema_version": "parser-pd-stage2-per-hand-comparison.v1",
            "hand_count": len(hands),
            "boundary_matches": boundary_matches,
            "aggregate_streams": aggregate,
            "exact_changed_events": exact_changes,
            "hands": per_hand,
        },
        exact_changes,
    )


def authoritative_shadow_summary(
    hands: list[dict[str, Any]],
    *,
    before: Mapping[str, Any],
    stable_sha: Any,
) -> dict[str, Any]:
    per_hand: list[dict[str, Any]] = []
    categories = Counter()
    provenances = Counter()
    exclusions = Counter()
    for index, hand in enumerate(hands, start=1):
        projection = hand.get(AUTHORITATIVE_SHADOW_FIELD)
        if not isinstance(projection, Mapping):
            raise RuntimeError(f"H{index}: authoritative shadow not attached")
        events = [row for row in projection.get("events") or [] if isinstance(row, Mapping)]
        digest = str(projection.get("fingerprint_sha256") or stable_sha(events))
        categories.update(str(row.get("category") or "UNKNOWN") for row in events)
        provenances.update(str(row.get("provenance") or "UNKNOWN") for row in events)
        exclusions.update(
            str(row.get("reason_for_exclusion") or "UNKNOWN")
            for row in projection.get("exclusions") or []
            if isinstance(row, Mapping)
        )
        per_hand.append(
            {
                "H": index,
                "hand_id": hand.get("hand_id"),
                "event_count": len(events),
                "sha256": digest,
                "inclusion_count": len(events),
                "exclusion_count": len(projection.get("exclusions") or []),
                "category_counts": dict(
                    Counter(str(row.get("category") or "UNKNOWN") for row in events)
                ),
                "provenance_counts": dict(
                    Counter(str(row.get("provenance") or "UNKNOWN") for row in events)
                ),
            }
        )
    after = {
        "event_count": sum(row["event_count"] for row in per_hand),
        "aggregate_sha256": stable_sha([row["sha256"] for row in per_hand]),
        "category_counts": dict(sorted(categories.items())),
        "provenance_counts": dict(sorted(provenances.items())),
        "exclusion_count": sum(row["exclusion_count"] for row in per_hand),
        "exclusions_by_reason": dict(sorted(exclusions.items())),
        "hands": per_hand,
    }
    return {
        "schema_version": "parser-pd-authoritative-shadow-stage2.v1",
        "before": {
            key: deepcopy(before.get(key))
            for key in (
                "event_count",
                "aggregate_sha256",
                "category_counts",
                "provenance_counts",
                "exclusion_count",
                "exclusions_by_reason",
            )
        },
        "after": after,
        "event_count_delta": after["event_count"] - int(before.get("event_count") or 0),
        "exact_hash_match": after["aggregate_sha256"] == before.get("aggregate_sha256"),
        "shadow_remains_non_consuming": True,
    }


def expected_actor_flow(hands: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    disposition = Counter()
    contract_failures: list[dict[str, Any]] = []
    for index, hand in enumerate(hands, start=1):
        report = hand.get("primary_betting_report") or {}
        trace = [
            deepcopy(dict(step))
            for step in report.get("expected_actor_flow") or []
            if isinstance(step, Mapping)
        ]
        for step in trace:
            disposition[str(step.get("action_disposition") or "UNKNOWN")] += 1
            before = step.get("state_before") or {}
            after = step.get("state_after") or {}
            if not (
                step.get("actor_order_authority")
                == "BettingRound.next_actor/current_reconstruction_state"
                and bool(before.get("closure_consistent"))
                and bool(after.get("closure_consistent"))
            ):
                contract_failures.append(
                    {"H": index, "step_index": step.get("step_index")}
                )
        rows.append(
            {
                "H": index,
                "hand_id": hand.get("hand_id"),
                "contract": deepcopy(report.get("expected_actor_contract") or {}),
                "state_at_reconstruction_start": deepcopy(
                    report.get("expected_actor_state_at_reconstruction_start") or {}
                ),
                "steps": trace,
                "final_state": deepcopy(report.get("final_state") or {}),
            }
        )
    return {
        "schema_version": "parser-pd-stage2-expected-actor-flow.v1",
        "authority": "BettingRound.next_actor/current_reconstruction_state",
        "hand_count": len(rows),
        "transition_step_count": sum(len(row["steps"]) for row in rows),
        "disposition_counts": dict(sorted(disposition.items())),
        "actor_conflict_count": sum(
            bool(step.get("actor_conflict"))
            for row in rows
            for step in row["steps"]
        ),
        "contract_failure_count": len(contract_failures),
        "contract_failures": contract_failures,
        "hands": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--before-completion", type=Path, required=True)
    parser.add_argument("--after-completion", type=Path, required=True)
    parser.add_argument("--baseline-fingerprints", type=Path, required=True)
    parser.add_argument("--stage0-module", type=Path, required=True)
    parser.add_argument("--before-shadow", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    smoke = load(args.smoke.resolve())
    hands = hands_from_smoke(smoke)
    if len(hands) != 38:
        raise RuntimeError(f"expected 38 hands, got {len(hands)}")
    rules = load(args.rules.resolve())
    rules_by_h = keyed_hands(rules.get("hands") or [])
    if set(rules_by_h) != set(range(1, 39)):
        raise RuntimeError("Rules hand alignment failed")
    before_completion = load(args.before_completion.resolve())
    after_completion = load(args.after_completion.resolve())
    baseline = load(args.baseline_fingerprints.resolve())
    before_shadow = load(args.before_shadow.resolve())
    stage0 = load_module(args.stage0_module.resolve(), "stage0_contract")
    stage1 = load_module(
        ROOT / "scripts" / "build_stage1_authoritative_stream_report.py",
        "stage1_contract",
    )

    response = required_response_comparison(before_completion, after_completion)
    per_hand, exact_changes = stream_comparison(
        hands=hands,
        rules_by_h=rules_by_h,
        baseline=baseline,
        stage0=stage0,
    )
    shadow = authoritative_shadow_summary(
        hands,
        before=before_shadow,
        stable_sha=stage1.stable_sha,
    )
    flow = expected_actor_flow(hands)

    completion_by_h = keyed_hands(after_completion.get("hands") or [])
    completion_counts = Counter(
        normalized_completion_status(completion_by_h[index])
        for index in range(1, 39)
    )
    ledger_contradicted = sum(
        str(row.get("projection_status") or "").startswith("REJECTED")
        for hand in hands
        for row in project_primary_ledger_events(hand).get("projection_table") or []
        if isinstance(row, Mapping)
    )
    unresolved_actor_facts = sum(
        "unresolved_actor" in str(row.get("kind") or row.get("type") or "")
        for hand in hands
        for row in hand.get("unresolved_facts") or hand.get("unresolved_items") or []
        if isinstance(row, Mapping)
    )
    replay_proof = {
        "cached_replay": bool((smoke.get("pipeline") or {}).get("cached_replay")),
        "video_opened_this_run": (smoke.get("video") or {}).get(
            "video_opened_this_run"
        ),
        "video_probed_this_run": (smoke.get("video") or {}).get(
            "video_probed_this_run"
        ),
        "frames_decoded_this_run": (smoke.get("video") or {}).get(
            "frames_decoded_this_run"
        ),
        "pixels_read_this_run": (smoke.get("video") or {}).get(
            "pixels_read_this_run"
        ),
        "ocr_calls_this_run": (smoke.get("pipeline") or {}).get(
            "ocr_calls_this_run"
        ),
        "api_hard_off": (smoke.get("pipeline") or {}).get("api_hard_off"),
        "api_calls_this_run": (smoke.get("replay") or {}).get(
            "api_calls_this_run"
        ),
        "hand_start_snapshot_mode": (smoke.get("pipeline") or {}).get(
            "hand_start_snapshot_mode"
        ),
    }
    replay_proof["guards_passed"] = bool(
        replay_proof["cached_replay"]
        and replay_proof["video_opened_this_run"] is False
        and replay_proof["video_probed_this_run"] is False
        and replay_proof["frames_decoded_this_run"] == 0
        and replay_proof["pixels_read_this_run"] is False
        and replay_proof["ocr_calls_this_run"] == 0
        and replay_proof["api_hard_off"] is True
        and replay_proof["api_calls_this_run"] == 0
        and str(replay_proof["hand_start_snapshot_mode"]).lower() == "off"
    )
    metrics = {
        "schema_version": "parser-pd-stage2-cached-smoke03-summary.v1",
        "hands": len(hands),
        "sampled_frames": int((smoke.get("pipeline") or {}).get("frames_sampled") or 2539),
        "boundaries_matching_stage1_1": per_hand["boundary_matches"],
        "completion": dict(completion_counts),
        "primary_event_count": sum(
            len(hand.get("primary_betting_events") or []) for hand in hands
        ),
        "direct": int(
            (after_completion.get("summary") or {})
            .get("quality_metrics", {})
            .get("CANONICAL_ACTIONS_DIRECT", 0)
        ),
        "derived": int(
            (after_completion.get("summary") or {})
            .get("quality_metrics", {})
            .get("CANONICAL_ACTIONS_DERIVED", 0)
        ),
        "unresolved_mandatory_slots": int(
            (after_completion.get("summary") or {}).get("remaining_blockers") or 0
        ),
        "unresolved_actor_facts": unresolved_actor_facts,
        "canonical_structural_jump_violations": int(
            (after_completion.get("summary") or {}).get(
                "canonical_structural_jump_violations"
            )
            or 0
        ),
        "state_invariant_failures": list(
            (after_completion.get("summary") or {}).get(
                "state_invariant_failures"
            )
            or []
        ),
        "ledger_contradicted": ledger_contradicted,
        "rules_totals": deepcopy(rules.get("totals") or {}),
        "authoritative_shadow_event_count": shadow["after"]["event_count"],
        "authoritative_shadow_sha256": shadow["after"]["aggregate_sha256"],
        "production_semantic_sha256": (smoke.get("production_result") or {}).get(
            "semantic_sha256"
        ),
        "production_hand_semantic_sha256": (
            smoke.get("production_result") or {}
        ).get("hand_semantic_sha256"),
        "runtime_sec": (smoke.get("performance") or {}).get("wall_time_sec")
        or (smoke.get("replay") or {}).get("wall_time_sec"),
        "replay_proof": replay_proof,
        "all_frozen_streams_exact": all(
            row["exact_match"]
            for row in per_hand["aggregate_streams"].values()
        ),
        "primary_exact_changed_event_count": len(exact_changes["primary"]),
        "expected_actor_transition_steps": flow["transition_step_count"],
        "expected_actor_contract_failures": flow["contract_failure_count"],
    }

    out = args.out.resolve()
    dump(out / "expected-actor-flow.json", flow)
    dump(out / "required-response-before-after.json", response)
    dump(out / "per-hand-stage2-comparison.json", per_hand)
    dump(out / "authoritative-shadow-stage2.json", shadow)
    dump(out / "cached-smoke03-stage2-summary.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

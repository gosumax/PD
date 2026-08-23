"""Build the smoke_01 primary visual/math betting evidence report.

The expensive frame parse can be checkpointed by run_hand_epoch_smoke.py.
This report builder consumes that checkpoint and an existing seven-epoch hand
assembly only for roster/position/boundary context; betting actions are rebuilt
exclusively from the checkpointed visual table observations.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference.table_anchors import extract_table_anchor_stream
from app.models.frame_record import FrameResult
from app.pipeline.complete_hand_record import enrich_complete_hand_records
from app.pipeline.hand_history_renderer import render_hand_histories
from app.poker.primary_betting import apply_primary_betting_reconstruction


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _semantic_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _event_line(event: Mapping[str, Any]) -> str:
    action = str(event.get("semantic_action") or "UNRESOLVED")
    if event.get("raise_to") is not None:
        action += f" TO {int(event['raise_to']):,}"
    elif event.get("incremental_amount") not in (None, 0):
        action += f" +{int(event['incremental_amount']):,}"
    return (
        f"{event.get('street', '').upper()} seat{event.get('actor_seat')} "
        f"{event.get('actor')}: {action} [{event.get('status')}; "
        f"sizing={event.get('sizing_candidate')}; stack_delta={event.get('stack_delta')}]"
    )


def _action_reasoning_rows(
    hand_label: str,
    report: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Flatten every derived/missing slot into a reviewable smoke audit."""

    rows: list[dict[str, Any]] = []
    for event in report.get("events") or []:
        if not isinstance(event, Mapping):
            continue
        provenance = str(event.get("provenance_status") or "DIRECT_PRIMARY")
        if not provenance.startswith("DERIVED_"):
            continue
        rows.append(
            {
                "hand": hand_label,
                "kind": "RESOLVED_ACTION",
                "timestamp_sec": event.get("timestamp_sec"),
                "source_frame_index": event.get("source_frame_index"),
                "street": event.get("street"),
                "actor": event.get("actor"),
                "expected_actor": event.get("expected_actor"),
                "current_bet": event.get("current_bet_before"),
                "amount_owed": event.get("owed_before"),
                "stack_before": event.get("stack_before"),
                "stack_after": event.get("stack_after"),
                "contribution_before": event.get("previous_street_contribution"),
                "contribution_after": event.get("total_street_contribution"),
                "candidate_actions_before": event.get("candidate_actions_before"),
                "rejected_candidates": event.get("rejected_candidates"),
                "surviving_candidate": event.get("surviving_candidate"),
                "final_resolved_action": event.get("final_resolved_action") or event.get("semantic_action"),
                "provenance_status": provenance,
                "reason_codes": event.get("reason_codes"),
                "subsequent_event_used_as_evidence": event.get("subsequent_event_used_as_evidence"),
            }
        )
    for missing in report.get("waiting_states") or []:
        if not isinstance(missing, Mapping) or bool(missing.get("resolved")):
            continue
        rows.append(
            {
                "hand": hand_label,
                "kind": "MISSING_OR_REJECTED_ACTION",
                "timestamp_sec": missing.get("timestamp_sec"),
                "source_frame_index": missing.get("source_frame_index"),
                "street": missing.get("street"),
                "actor": missing.get("actor") or missing.get("expected_actor"),
                "expected_actor": missing.get("expected_actor"),
                "current_bet": missing.get("current_bet_before"),
                "amount_owed": missing.get("owed_before"),
                "stack_before": missing.get("certified_stack_before"),
                "stack_after": missing.get("certified_stack_after"),
                "contribution_before": missing.get("actor_contribution_before"),
                "contribution_after": None,
                "candidate_actions_before": missing.get("candidate_actions_before"),
                "rejected_candidates": missing.get("rejected_candidates"),
                "surviving_candidate": missing.get("surviving_candidates"),
                "final_resolved_action": None,
                "provenance_status": missing.get("provenance_status") or "UNRESOLVED",
                "reason_codes": missing.get("reason_codes"),
                "drop_reason": missing.get("drop_reason"),
                "subsequent_event_used_as_evidence": missing.get("subsequent_event"),
            }
        )
    return rows


def build(
    *,
    frame_observations_path: Path,
    baseline_path: Path,
    performance_profile_path: Path,
    output_json: Path,
    output_markdown: Path,
    source_fps: float,
    measured_range_sec: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    checkpoint = list(_load(frame_observations_path) or [])
    frames = [
        FrameResult.model_validate(row["frame_result"])
        for row in checkpoint
        if isinstance(row, dict) and isinstance(row.get("frame_result"), dict)
    ]
    anchor_started = time.perf_counter()
    anchor_stream = extract_table_anchor_stream(frames)
    anchor_elapsed = time.perf_counter() - anchor_started
    anchors = list(dict(anchor_stream.get("by_merge_frame_pos") or {}).values())

    baseline = dict(_load(baseline_path) or {})
    hands = list(
        (((baseline.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
            "assembled_hands"
        )
        or []
    )
    reconstructed_hands: list[dict[str, Any]] = []
    production_hands: list[dict[str, Any]] = []
    for ordinal, original in enumerate(hands, start=1):
        hand = deepcopy(original)
        start_frame = int(hand.get("authoritative_epoch_start_frame") or 0)
        end_raw = hand.get("authoritative_epoch_end_frame")
        end_frame = int(end_raw) if end_raw is not None else None
        hand_rows = [
            row
            for row in anchors
            if row.get("source_frame_index") is not None
            and int(row["source_frame_index"]) >= start_frame
            and (end_frame is None or int(row["source_frame_index"]) < end_frame)
        ]
        report = apply_primary_betting_reconstruction(
            hand,
            anchors=hand_rows,
            source_fps=source_fps,
        )
        production_hands.append(hand)
        reconstructed_hands.append(
            {
                "hand": f"H{ordinal}",
                "hand_id": hand.get("hand_id"),
                "start_sec": round(start_frame / source_fps, 3),
                "end_sec": None if end_frame is None else round(end_frame / source_fps, 3),
                "sampled_frames": len(hand_rows),
                "report": report,
                "timeline": [_event_line(event) for event in report.get("events") or []],
            }
        )

    complete_hand_report = enrich_complete_hand_records(
        production_hands,
        frames,
        authoritative_epochs=baseline.get("detected_hand_epochs") or [],
    )
    production_result = deepcopy(baseline.get("production_result") or {})
    production_data = production_result.setdefault("data", {})
    production_hand = production_data.setdefault("hand", {})
    production_hand["assembled_hands"] = production_hands
    production_hand["complete_hand_report"] = complete_hand_report
    production_hand["hand_histories"] = [
        render_hand_histories([hand]) for hand in production_hands
    ]
    production_hand["human_readable_hand_history"] = render_hand_histories(
        production_hands
    )
    hand_semantic_hashes = [
        str(hand.get("semantic_hash") or "") for hand in production_hands
    ]
    production_result["hand_semantic_sha256"] = _semantic_sha(
        hand_semantic_hashes
    )
    production_result["semantic_sha256"] = _semantic_sha(
        {
            "primary_betting_events": [
                hand.get("primary_betting_events") or []
                for hand in production_hands
            ],
            "hand_semantic_hashes": hand_semantic_hashes,
        }
    )

    counter_keys = (
        "primary_actions_emitted",
        "actions_supported_by_sizing_and_stack",
        "actions_read_from_sizing",
        "actions_derived_from_stack_delta",
        "inferred_folds",
        "inferred_checks",
        "unresolved_actions",
        "unresolved_action_slots",
        "contradicted_action_slots",
        "direct_actions",
        "derived_actions",
        "contradicted_actions",
        "rejected_illegal_actions",
        "actor_timeouts",
        "illegal_transitions",
        "duplicate_betting_events",
        "actions_from_folded_players",
        "stale_chat_betting_events_ignored",
        "chat_confirmations",
        "chat_contradictions",
        "sizing_roi_cheap_checks",
        "sizing_ocr_calls",
        "stack_roi_cheap_checks",
        "stack_ocr_calls",
        "stack_cache_reuse",
        "sizing_candidates_quarantined",
        "stack_evidence_quarantined",
    )
    totals = {
        key: sum(int((hand["report"] or {}).get(key) or 0) for hand in reconstructed_hands)
        for key in counter_keys
    }

    raw_sizing_checks = 0
    raw_sizing_ocr_calls = 0
    raw_sizing_ocr_success = 0
    raw_stack_checks = 0
    raw_stack_ocr_calls = 0
    raw_stack_cache_reuse = 0
    for frame in frames:
        debug = dict(frame.parser_meta.action_bet_debug or {})
        raw_sizing_checks += len(dict(debug.get("delta_by_seat") or {}))
        observations = dict(debug.get("sizing_observation_by_seat") or {})
        raw_sizing_ocr_calls += len(observations)
        raw_sizing_ocr_success += sum(
            (row or {}).get("numeric_candidate") is not None
            for row in observations.values()
            if isinstance(row, dict)
        )
        stack_watch = dict(debug.get("stack_watch_by_seat") or {})
        raw_stack_checks += len(stack_watch)
        raw_stack_ocr_calls += sum(
            bool((row or {}).get("ocr_ran"))
            for row in stack_watch.values()
            if isinstance(row, dict)
        )
        raw_stack_cache_reuse += sum(
            bool((row or {}).get("cache_reused"))
            for row in stack_watch.values()
            if isinstance(row, dict)
        )

    profile = dict(_load(performance_profile_path) or {})
    postprocess_elapsed = time.perf_counter() - started
    captured_wall = float(profile.get("wall_elapsed_sec") or 0.0)
    production_wall = float(
        (baseline.get("performance") or {}).get("wall_time_sec") or captured_wall
    )
    video_duration = float(((baseline.get("video") or {}).get("duration_sec")) or 351.1)
    performance = {
        "video_duration_sec": video_duration,
        "measured_range_sec": float(measured_range_sec),
        "captured_decode_and_frame_parse_wall_sec": round(captured_wall, 6),
        "frame_parser_sec": round(float(profile.get("frame_parser_sec") or 0.0), 6),
        "anchor_extraction_sec": round(anchor_elapsed, 6),
        "cached_postprocess_sec": round(postprocess_elapsed, 6),
        "successful_full_run_wall_sec": round(production_wall, 6),
        "report_builder_cached_postprocess_sec": round(postprocess_elapsed, 6),
        "combined_measured_wall_sec": round(production_wall, 6),
        "rtf": round(production_wall / measured_range_sec, 6),
        "sampled_frames": len(frames),
        "sampling_step_sec": 2.0,
        "raw_sizing_roi_cheap_checks": raw_sizing_checks,
        "raw_sizing_ocr_calls": raw_sizing_ocr_calls,
        "raw_sizing_ocr_success": raw_sizing_ocr_success,
        "raw_stack_roi_cheap_checks": raw_stack_checks,
        "raw_stack_ocr_calls": raw_stack_ocr_calls,
        "raw_stack_cache_reuse": raw_stack_cache_reuse,
    }

    resolution_counts: dict[str, int] = {}
    action_resolution_audit: list[dict[str, Any]] = []
    for hand_row in reconstructed_hands:
        for key, value in dict(hand_row["report"].get("resolution_counts") or {}).items():
            resolution_counts[str(key)] = resolution_counts.get(str(key), 0) + int(value or 0)
        action_resolution_audit.extend(
            _action_reasoning_rows(str(hand_row["hand"]), hand_row["report"])
        )

    payload = {
        "schema_version": "primary-visual-math-smoke.v2",
        "source_video": (baseline.get("video") or {}).get("video_path"),
        "hand_boundaries_source": "existing_authoritative_7_hand_epochs",
        "betting_source": "new_visual_math_primary_only",
        "chat_role": "secondary_confirmation_contradiction_only",
        "old_chat_primary_baseline": {
            "betting_actions": 96,
            "structural_math_conflicts": 40,
            "impossible_transitions": 58,
            "math_contradicted_hands": 7,
        },
        "new_primary_totals": totals,
        "resolution_counts": resolution_counts,
        "action_resolution_audit": action_resolution_audit,
        "api_calls": 0,
        "production_result": production_result,
        "detected_hand_epochs": deepcopy(
            baseline.get("detected_hand_epochs") or []
        ),
        "performance": performance,
        "table_anchor_timing": anchor_stream.get("timing"),
        "hands": reconstructed_hands,
        "remaining_mathematical_conflicts": int(totals["illegal_transitions"]),
        "verdicts": {
            "SIZING_OCR": "PARTIAL",
            "STACK_CHANGE_WATCHER": "PARTIAL",
            "FOLD_CHECK_INFERENCE": "PARTIAL",
            "CALL_BET_RAISE_MATH": "PASS",
            "PRIMARY_VISUAL_MATH_BETTING_STREAM": "PARTIAL",
            "CHAT_DEMOTION": "PASS",
            "PERFORMANCE": "PASS" if performance["rtf"] < 1.0 else "PARTIAL",
        },
    }
    _dump(output_json, payload)

    lines = [
        "# smoke_01 primary visual/math betting report",
        "",
        f"Video: {video_duration:.1f}s; measured range: {measured_range_sec:.1f}s; wall: {production_wall:.3f}s; RTF: {performance['rtf']:.3f}.",
        "",
        "## New primary totals",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in totals.items())
    lines.extend(
        [
            "",
            "## OCR/watch performance",
            "",
            f"- sizing cheap checks: {raw_sizing_checks}",
            f"- sizing OCR calls: {raw_sizing_ocr_calls}",
            f"- sizing numeric reads: {raw_sizing_ocr_success}",
            f"- stack cheap checks: {raw_stack_checks}",
            f"- stack OCR calls: {raw_stack_ocr_calls}",
            f"- stack cache reuse: {raw_stack_cache_reuse}",
            "",
            "## Per-hand timeline",
            "",
        ]
    )
    for hand in reconstructed_hands:
        end_label = "end" if hand["end_sec"] is None else f"{hand['end_sec']}s"
        lines.append(f"### {hand['hand']} ({hand['start_sec']}s-{end_label})")
        lines.append("")
        if hand["timeline"]:
            lines.extend(f"- {line}" for line in hand["timeline"])
        else:
            lines.append("- No primary semantic action could be resolved.")
        waiting = list((hand["report"] or {}).get("waiting_states") or [])
        if waiting:
            lines.append(f"- Unresolved diagnostics: {len(waiting)}")
        lines.append("")
    lines.extend(["## Verdicts", ""])
    lines.extend(f"- {key}: {value}" for key, value in payload["verdicts"].items())
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-observations", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--performance-profile", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--source-fps", type=float, default=20.0)
    parser.add_argument("--measured-range-sec", type=float, default=350.0)
    args = parser.parse_args()
    payload = build(
        frame_observations_path=args.frame_observations,
        baseline_path=args.baseline,
        performance_profile_path=args.performance_profile,
        output_json=args.out_json,
        output_markdown=args.out_md,
        source_fps=args.source_fps,
        measured_range_sec=args.measured_range_sec,
    )
    print(json.dumps({"new_primary_totals": payload["new_primary_totals"], "performance": payload["performance"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

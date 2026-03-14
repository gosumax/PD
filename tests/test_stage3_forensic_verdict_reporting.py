from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from app.pipeline.stage3_forensic_verdict import (
    SYSTEM_VERDICT_MEANINGFULLY_WORKS,
    SYSTEM_VERDICT_NOT_READY,
    build_stage3_forensic_verdict_payload,
)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _chunk_rows(*, chunks: int = 4) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for idx in range(1, chunks + 1):
        rows.append(
            {
                "chunk_id": f"chunk_{idx:02d}",
                "exit_code": 0,
                "elapsed_sec_wall_clock": 10.0 + idx,
                "elapsed_sec_chunk_reported": 9.5 + idx,
                "termination_mode": "",
                "cancel_reason": "",
                "frames_processed": 20,
                "canonical_events_count": 12,
                "assembled_hands_count": 2,
            }
        )
    return rows


def _build_run_dir(tmp_path: Path, *, name: str, per_hand_report: List[Dict[str, Any]], summary_metrics: Dict[str, Any]) -> Path:
    run_dir = tmp_path / name
    _write_json(
        run_dir / "timing_summary.json",
        {
            "chunks": 4,
            "wall_clock_elapsed_sec": 50.0,
            "spawn_elapsed_sec": 0.5,
            "merge_elapsed_sec": 1.1,
            "stage_timing": {
                "total_sec_by_stage": {
                    "parse_keyframes_ocr_chat_sec": 30.0,
                    "frame_extraction_sec": 10.0,
                    "table_anchor_extraction_sec": 4.0,
                    "hand_assembly_sec": 1.0,
                }
            },
        },
    )
    _write_json(
        run_dir / "chunk_manifest.json",
        {
            "status": "ok",
            "chunks": [{"chunk_id": f"chunk_{idx:02d}"} for idx in range(1, 5)],
            "chunk_timing": _chunk_rows(chunks=4),
        },
    )
    _write_json(
        run_dir / "merged_live_eval_report.json",
        {
            "assembled_hands_count": len(per_hand_report),
            "primary_hands_count": sum(1 for row in per_hand_report if not bool(row.get("excluded_from_primary_count"))),
            "per_hand_report": per_hand_report,
            "summary_metrics": dict(summary_metrics),
            "merge_metadata": {
                "chunk_inference_bridge_rows_total": 6,
                "merged_hands_with_bridge": 3,
                "merged_hands_with_bridge_conflicts": 1,
                "forced_anchors_injected": 4,
            },
        },
    )
    _write_json(
        run_dir / "merged_canonical.json",
        {
            "canonical_events": [],
        },
    )
    _write_json(
        run_dir / "merged_forensic_summary.json",
        {
            "hands_with_forensic_flags": 1,
            "forensic_flags_total": 2,
            "forensic_flags_by_code": {"actor_drift": 2},
            "forensic_flags_by_severity": {"suspicious": 2},
            "hands_with_forensic_flags_primary": 0,
            "forensic_flags_total_primary": 0,
            "forensic_flags_by_code_primary": {},
        },
    )
    return run_dir


def test_stage3_forensic_verdict_meaningfully_works_when_primary_hands_are_strong(tmp_path: Path) -> None:
    per_hand_report = [
        {
            "hand_id": "h1",
            "excluded_from_primary_count": False,
            "range_edge_trailing_partial": False,
            "close_reason": "next_hand_start",
            "unresolved_actor_count": 0,
            "structural_violations_count": 0,
            "inferred_events_count": 1,
            "inference_derived_events_count": 2,
            "inference_table_anchor_used": True,
            "postflop_actor_recovery_helped": True,
            "postflop_actor_recovery_supported_unresolved_after_count": 0,
            "hand_quality_class": "primary_complete_or_near_complete",
            "hand_quality_tier": "high",
            "hand_quality_human_verdict": "looks good",
            "hand_quality_reasons": ["forced_block:coherent"],
        },
        {
            "hand_id": "h2",
            "excluded_from_primary_count": False,
            "range_edge_trailing_partial": False,
            "close_reason": "next_hand_start",
            "unresolved_actor_count": 0,
            "structural_violations_count": 0,
            "inferred_events_count": 1,
            "inference_derived_events_count": 1,
            "inference_table_anchor_used": True,
            "postflop_actor_recovery_helped": False,
            "postflop_actor_recovery_supported_unresolved_after_count": 0,
            "hand_quality_class": "primary_partial_but_structurally_coherent",
            "hand_quality_tier": "medium",
            "hand_quality_human_verdict": "partially trustworthy",
            "hand_quality_reasons": ["inference_derived_events:1"],
        },
        {
            "hand_id": "h3",
            "excluded_from_primary_count": True,
            "range_edge_trailing_partial": True,
            "close_reason": "end_of_stream",
            "unresolved_actor_count": 2,
            "structural_violations_count": 2,
            "structural_violation_codes": ["invalid_hand_structure"],
            "inferred_events_count": 1,
            "inference_derived_events_count": 0,
            "inference_table_anchor_used": True,
            "postflop_actor_recovery_helped": False,
            "postflop_actor_recovery_supported_unresolved_after_count": 1,
            "preflop_inference_disabled_reasons": ["bb_seat_unknown"],
            "hand_quality_class": "ambiguous_conflicted_fragment",
            "hand_quality_tier": "reject",
            "hand_quality_human_verdict": "likely wrong",
            "hand_quality_reasons": ["class_rule:ambiguous_conflicted_fragment"],
        },
    ]
    summary_metrics = {
        "inference_table_anchor_used_hands_count": 3,
        "inference_table_anchor_conflict_events_total": 1,
        "hands_with_unresolved_actor_count": 1,
        "hands_with_unresolved_amount_count": 0,
        "unknown_unresolved_ambiguous_total": 1,
        "unknown_unresolved_no_candidate_total": 0,
        "unknown_unresolved_excludable_total": 0,
        "leading_partial_fragments_excluded_count": 0,
        "trailing_partial_fragments_excluded_count": 1,
        "postflop_actor_recovery_attempted_total": 2,
        "postflop_actor_recovery_recovered_total": 2,
        "postflop_actor_recovery_ambiguous_total": 0,
        "postflop_actor_recovery_unresolved_before_total": 2,
        "postflop_actor_recovery_unresolved_after_total": 0,
        "hands_with_postflop_actor_recovery_help_count": 1,
    }
    run_dir = _build_run_dir(
        tmp_path,
        name="good_candidate",
        per_hand_report=per_hand_report,
        summary_metrics=summary_metrics,
    )

    payload = build_stage3_forensic_verdict_payload(run_dir=run_dir)

    assert payload["system_verdict"] == SYSTEM_VERDICT_MEANINGFULLY_WORKS
    runtime = dict(payload.get("runtime_perf") or {})
    assert runtime.get("uses_expected_chunks_4") is True
    quality = dict(payload.get("quality_forensic_metrics") or {})
    assert int(quality.get("total_hands") or 0) == 3
    assert int(quality.get("primary_hands") or 0) == 2
    assert int(quality.get("excluded_or_trailing_hands") or 0) == 1


def test_stage3_forensic_verdict_not_ready_when_primary_quality_collapses(tmp_path: Path) -> None:
    per_hand_report = [
        {
            "hand_id": "b1",
            "excluded_from_primary_count": False,
            "range_edge_trailing_partial": False,
            "close_reason": "next_hand_start",
            "unresolved_actor_count": 2,
            "structural_violations_count": 3,
            "inferred_events_count": 0,
            "inference_derived_events_count": 0,
            "inference_table_anchor_used": False,
            "postflop_actor_recovery_helped": False,
            "postflop_actor_recovery_supported_unresolved_after_count": 1,
            "hand_quality_class": "ambiguous_conflicted_fragment",
            "hand_quality_tier": "reject",
            "hand_quality_human_verdict": "likely wrong",
            "hand_quality_reasons": ["class_rule:ambiguous_conflicted_fragment"],
        },
        {
            "hand_id": "b2",
            "excluded_from_primary_count": False,
            "range_edge_trailing_partial": False,
            "close_reason": "next_hand_start",
            "unresolved_actor_count": 1,
            "structural_violations_count": 2,
            "inferred_events_count": 0,
            "inference_derived_events_count": 0,
            "inference_table_anchor_used": False,
            "postflop_actor_recovery_helped": False,
            "postflop_actor_recovery_supported_unresolved_after_count": 1,
            "hand_quality_class": "ambiguous_conflicted_fragment",
            "hand_quality_tier": "reject",
            "hand_quality_human_verdict": "likely wrong",
            "hand_quality_reasons": ["class_rule:ambiguous_conflicted_fragment"],
        },
    ]
    summary_metrics = {
        "inference_table_anchor_used_hands_count": 0,
        "inference_table_anchor_conflict_events_total": 0,
        "hands_with_unresolved_actor_count": 2,
        "hands_with_unresolved_amount_count": 0,
        "unknown_unresolved_ambiguous_total": 2,
        "unknown_unresolved_no_candidate_total": 1,
        "unknown_unresolved_excludable_total": 0,
        "leading_partial_fragments_excluded_count": 0,
        "trailing_partial_fragments_excluded_count": 0,
        "postflop_actor_recovery_attempted_total": 2,
        "postflop_actor_recovery_recovered_total": 0,
        "postflop_actor_recovery_ambiguous_total": 2,
        "postflop_actor_recovery_unresolved_before_total": 2,
        "postflop_actor_recovery_unresolved_after_total": 2,
        "hands_with_postflop_actor_recovery_help_count": 0,
    }
    run_dir = _build_run_dir(
        tmp_path,
        name="bad_candidate",
        per_hand_report=per_hand_report,
        summary_metrics=summary_metrics,
    )

    payload = build_stage3_forensic_verdict_payload(run_dir=run_dir)

    assert payload["system_verdict"] == SYSTEM_VERDICT_NOT_READY
    reason_codes = set(payload.get("system_verdict_reason_codes") or [])
    assert "primary_likely_wrong_ratio_high" in reason_codes

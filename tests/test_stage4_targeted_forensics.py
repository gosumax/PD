from __future__ import annotations

import json
from pathlib import Path

from scripts import run_stage4_targeted_forensics as stage4


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_run_dir(tmp_path: Path, name: str, *, recovered_total: int, unresolved_after_total: int) -> Path:
    run_dir = tmp_path / name
    chunk_dir = run_dir / "chunks" / "chunk_01"
    canonical_path = chunk_dir / "canonical.json"
    live_path = run_dir / "merged_live_eval_report.json"
    merged_canonical_path = run_dir / "merged_canonical.json"
    chunk_manifest_path = run_dir / "chunk_manifest.json"

    bridge_row = {
        "chunk_index": 1,
        "chunk_id": "chunk_01",
        "hand_id": "h1",
        "source_window": {
            "open_source_sec": 0.0,
            "end_source_sec": 5.0,
            "min_source_sec": 0.0,
            "max_source_sec": 5.0,
            "open_source_frame_index": 0,
            "end_source_frame_index": 100,
            "source_frame_indices": [0, 100],
        },
        "table_anchor_used": True,
        "table_anchor_issues": [],
        "bb_seat": 2,
        "sb_seat": 1,
        "bb_amount": 100,
        "sb_amount": 50,
        "seat_to_player": {1: "A", 2: "B", 3: "C"},
        "active_seats": [1, 2, 3],
        "active_seat_signals": {1: True, 2: True, 3: True},
        "bet_amount_by_seat": {1: 50, 2: 100},
        "derived_forced_anchors": [],
        "preflop_unlock": {"next_actor_seat": 3, "preflop_first_actor_seat": 3},
        "anchor_by_source_frame_index": {},
    }
    _write_json(
        canonical_path,
        {
            "canonical_events": [
                {"_source_frame_index": 0, "_source_video_sec": 0.0},
                {"_source_frame_index": 100, "_source_video_sec": 5.0},
            ],
            "chunk_inference_bridge": {"rows_count": 1, "rows": [bridge_row]},
        },
    )
    _write_json(
        merged_canonical_path,
        {
            "canonical_events": [
                {"_source_frame_index": 0, "_source_video_sec": 0.0},
                {"_source_frame_index": 100, "_source_video_sec": 5.0},
            ]
        },
    )
    _write_json(
        chunk_manifest_path,
        {
            "chunk_manifests": [
                {
                    "chunk": {"chunk_index": 1, "chunk_id": "chunk_01"},
                    "artifacts": {"canonical_json": str(canonical_path)},
                }
            ]
        },
    )
    _write_json(
        live_path,
        {
            "per_hand_report": [
                {
                    "hand_id": "h1",
                    "close_reason": "end_of_stream",
                    "hand_start_event": {"event_index": 0},
                    "hand_end_event": {"event_index": 1},
                    "hand_quality_reasons": ["class_rule:ambiguous_conflicted_fragment"],
                    "preflop_inference_disabled_reasons": ["insufficient_active_seats"],
                    "postflop_actor_recovery_reason_code_counts": {
                        "postflop_order_pointer_missing": 1,
                    },
                    "postflop_actor_recovery_failure_reason_counts": {
                        "postflop_failure_no_viable_order_basis": 1,
                    },
                    "postflop_actor_recovery_supported_unresolved_before_count": 1,
                    "postflop_actor_recovery_supported_unresolved_after_count": unresolved_after_total,
                    "postflop_actor_recovery_recovered_count": recovered_total,
                    "inference_table_anchor_conflict_events_count": 1,
                    "structural_violations_count": 1,
                    "unresolved_actor_count": 1,
                    "hand_quality_tier": "reject",
                    "hand_quality_class": "ambiguous_conflicted_fragment",
                }
            ],
            "summary_metrics": {
                "raw_hands_count": 1,
                "primary_hands_count": 1,
                "hands_quality_reject_count": 1,
                "hands_with_structural_violations_count": 1,
                "hands_with_unresolved_actor_count": 1,
                "inference_table_anchor_conflict_events_total": 1,
                "preflop_disabled_insufficient_active_seats_count": 1,
                "preflop_disabled_preflop_actor_seat_missing_count": 0,
                "postflop_actor_recovery_unresolved_before_total": 1,
                "postflop_actor_recovery_recovered_total": recovered_total,
                "postflop_actor_recovery_unresolved_after_total": unresolved_after_total,
                "hands_with_postflop_actor_recovery_help_count": 1 if recovered_total > 0 else 0,
            },
            "merge_metadata": {
                "chunk_inference_bridge_rows_total": 1,
                "merged_hands_with_bridge": 1,
                "merged_hands_with_bridge_conflicts": 0,
                "forced_anchors_injected": 0,
                "postflop_recovered_actors_total": recovered_total,
                "postflop_ambiguous_unresolved_total": unresolved_after_total,
            },
        },
    )
    return run_dir


def test_stage4_forensic_script_emits_required_reports(tmp_path: Path, monkeypatch) -> None:
    full_run = _build_run_dir(tmp_path, "full", recovered_total=0, unresolved_after_total=1)
    targeted_run = _build_run_dir(tmp_path, "targeted", recovered_total=1, unresolved_after_total=0)
    out_dir = tmp_path / "out"

    monkeypatch.setattr(
        "sys.argv",
        [
            "run_stage4_targeted_forensics.py",
            "--full-run-dir",
            str(full_run),
            "--targeted-run-dir",
            str(targeted_run),
            "--out-dir",
            str(out_dir),
        ],
    )
    assert stage4.main() == 0

    required = [
        "forensic_diff_targeted_vs_full.json",
        "forensic_diff_targeted_vs_full.md",
        "bridge_conflict_diagnostics.json",
        "bridge_conflict_diagnostics.md",
        "preflop_state_breakdown.json",
        "preflop_state_breakdown.md",
        "postflop_recovery_failure_breakdown.json",
        "postflop_recovery_failure_breakdown.md",
        "postflop_order_basis_diagnostics.json",
        "postflop_order_basis_diagnostics.md",
        "general_failure_taxonomy.json",
        "general_failure_taxonomy.md",
        "general_invariant_breakdown.json",
        "general_invariant_breakdown.md",
        "bridge_invariant_violations.json",
        "bridge_invariant_violations.md",
        "preflop_invariant_violations.json",
        "preflop_invariant_violations.md",
        "postflop_invariant_violations.json",
        "postflop_invariant_violations.md",
        "structural_invariant_violations.json",
        "structural_invariant_violations.md",
        "ambiguous_unknown_actor_failure_breakdown.json",
        "ambiguous_unknown_actor_failure_breakdown.md",
        "order_state_failure_breakdown.json",
        "order_state_failure_breakdown.md",
        "bridge_to_order_state_contamination.json",
        "bridge_to_order_state_contamination.md",
        "merge_conflict_root_breakdown.json",
        "merge_conflict_root_breakdown.md",
        "postflop_fullrun_failure_breakdown.json",
        "postflop_fullrun_failure_breakdown.md",
    ]
    for name in required:
        assert (out_dir / name).exists()

    diff = json.loads((out_dir / "forensic_diff_targeted_vs_full.json").read_text(encoding="utf-8"))
    assert "summary_metric_deltas" in diff
    assert "degradation_locus_assessment" in diff

    taxonomy = json.loads((out_dir / "general_failure_taxonomy.json").read_text(encoding="utf-8"))
    assert str(taxonomy.get("version") or "").startswith("general_failure_taxonomy_v")
    class_names = {str(row.get("failure_class") or "") for row in list(taxonomy.get("failure_classes") or [])}
    assert "bridge_anchor_conflict_contamination" in class_names
    assert "ocr_actor_identity_weakness" in class_names

    general_breakdown = json.loads((out_dir / "general_invariant_breakdown.json").read_text(encoding="utf-8"))
    assert "invariant_groups" in general_breakdown
    assert "slice_evidence" in general_breakdown

    unknown_breakdown = json.loads((out_dir / "ambiguous_unknown_actor_failure_breakdown.json").read_text(encoding="utf-8"))
    assert str(unknown_breakdown.get("version") or "").startswith("ambiguous_unknown_actor_failure_breakdown_v")
    assert "root_causes" in unknown_breakdown

    order_state_breakdown = json.loads((out_dir / "order_state_failure_breakdown.json").read_text(encoding="utf-8"))
    assert str(order_state_breakdown.get("version") or "").startswith("order_state_failure_breakdown_v")
    assert "summary" in order_state_breakdown

    contamination = json.loads((out_dir / "bridge_to_order_state_contamination.json").read_text(encoding="utf-8"))
    assert str(contamination.get("version") or "").startswith("bridge_to_order_state_contamination_v")
    assert "summary" in contamination

    merge_root = json.loads((out_dir / "merge_conflict_root_breakdown.json").read_text(encoding="utf-8"))
    assert str(merge_root.get("version") or "").startswith("merge_conflict_root_breakdown_v")
    assert "summary" in merge_root

    postflop_fullrun = json.loads((out_dir / "postflop_fullrun_failure_breakdown.json").read_text(encoding="utf-8"))
    assert str(postflop_fullrun.get("version") or "").startswith("postflop_fullrun_failure_breakdown_v")
    assert "where_it_breaks" in postflop_fullrun

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.hand_quality import (
    AMBIGUOUS_FRAGMENT,
    BOUNDARY_FRAGMENT,
    HIGH_TIER,
    LOW_TIER,
    MEDIUM_TIER,
    PRIMARY_COMPLETE,
    PRIMARY_PARTIAL,
    REJECT_TIER,
    TRAILING_FRAGMENT,
    classify_hand_quality,
)
from app.pipeline.readiness_gate import NOT_READY, READY_WITH_KNOWN_RISKS, evaluate_readiness
from app.pipeline.report_scaffolding import (
    build_report_scaffold_payload,
    render_hand_by_hand_markdown,
    render_summary_markdown,
)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_run_fixture(
    *,
    root: Path,
    name: str,
    wall_clock_elapsed_sec: float,
    parse_sec: float | None,
    extract_sec: float | None,
    derived_events_count: int,
    derived_forced_events_count: int,
    bb_unknown_count: int,
    preflop_actor_missing_count: int,
    bridge_rows_total: int | None,
    hands_with_bridge: int | None,
    bridge_conflicts: int | None,
    forced_anchors_injected: int | None,
    per_hand_report: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    run_dir = root / name
    chunk_live = run_dir / "chunks" / "chunk_01" / "live_eval_report.json"
    _write_json(chunk_live, {"assembled_hands_count": 1, "canonical_events_count": 8})

    timing_payload: Dict[str, Any] = {}
    total_sec = None
    if parse_sec is not None or extract_sec is not None:
        total_sec = float(parse_sec or 0.0) + float(extract_sec or 0.0)
    if parse_sec is not None:
        timing_payload["parse_sec"] = float(parse_sec)
    if extract_sec is not None:
        timing_payload["extract_sec"] = float(extract_sec)
    if total_sec is not None:
        timing_payload["total_sec"] = float(total_sec)

    _write_json(
        run_dir / "chunk_manifest.json",
        {
            "status": "ok",
            "range_sec": [0.0, 30.0],
            "chunk_manifests": [
                {
                    "frames_processed": 100,
                    "timing": timing_payload,
                    "artifacts": {"live_eval_report_json": str(chunk_live)},
                }
            ],
        },
    )

    _write_json(
        run_dir / "timing_summary.json",
        {
            "wall_clock_elapsed_sec": float(wall_clock_elapsed_sec),
            "range_sec": [0.0, 30.0],
        },
    )

    _write_json(
        run_dir / "merged_live_eval_report.json",
        {
            "assembled_hands_count": 2,
            "primary_hands_count": 2,
            "summary_metrics": {
                "inference_derived_events_count": int(derived_events_count),
                "inference_derived_forced_events_count": int(derived_forced_events_count),
                "inference_table_anchor_used_hands_count": int(hands_with_bridge or 0),
                "preflop_disabled_bb_seat_unknown_count": int(bb_unknown_count),
                "preflop_disabled_preflop_actor_seat_missing_count": int(preflop_actor_missing_count),
                "hands_with_unresolved_actor_count": 0,
                "hands_with_structural_violations_count": 0,
            },
            "legacy_report_sections": {
                "action_assembly": {
                    "inferred_events_count": int(derived_events_count),
                    "inferred_forced_bets_count": int(derived_forced_events_count),
                },
                "preflop_inference_validation": {
                    "disabled_reason_counts": {
                        "bb_seat_unknown": int(bb_unknown_count),
                        "preflop_actor_seat_missing": int(preflop_actor_missing_count),
                    }
                },
            },
            "merge_metadata": {
                "chunk_inference_bridge_rows_total": bridge_rows_total,
                "merged_hands_with_bridge": hands_with_bridge,
                "merged_hands_with_bridge_conflicts": bridge_conflicts,
                "forced_anchors_injected": forced_anchors_injected,
            },
            "per_hand_report": list(per_hand_report or []),
        },
    )
    _write_json(run_dir / "merged_canonical.json", {"canonical_events": []})
    return run_dir


def test_readiness_verdict_not_ready_when_known_good_signals_collapse(tmp_path: Path) -> None:
    baseline = _build_run_fixture(
        root=tmp_path,
        name="baseline",
        wall_clock_elapsed_sec=45.0,
        parse_sec=20.0,
        extract_sec=8.0,
        derived_events_count=16,
        derived_forced_events_count=12,
        bb_unknown_count=0,
        preflop_actor_missing_count=0,
        bridge_rows_total=6,
        hands_with_bridge=2,
        bridge_conflicts=0,
        forced_anchors_injected=9,
    )
    candidate = _build_run_fixture(
        root=tmp_path,
        name="candidate",
        wall_clock_elapsed_sec=95.0,
        parse_sec=52.0,
        extract_sec=3.0,
        derived_events_count=0,
        derived_forced_events_count=0,
        bb_unknown_count=3,
        preflop_actor_missing_count=2,
        bridge_rows_total=0,
        hands_with_bridge=0,
        bridge_conflicts=0,
        forced_anchors_injected=0,
    )

    payload = evaluate_readiness(run_dir=candidate, baseline_run_dirs=[baseline])

    assert payload["verdict"] == NOT_READY
    assert "derived_events_usefulness_collapse" in set(payload.get("reason_codes") or [])
    assert "merged_bridge_state_transfer_degradation" in set(payload.get("reason_codes") or [])


def test_readiness_verdict_ready_with_known_risks_when_metrics_are_partial(tmp_path: Path) -> None:
    baseline = _build_run_fixture(
        root=tmp_path,
        name="baseline_partial",
        wall_clock_elapsed_sec=60.0,
        parse_sec=24.0,
        extract_sec=8.0,
        derived_events_count=0,
        derived_forced_events_count=0,
        bb_unknown_count=1,
        preflop_actor_missing_count=1,
        bridge_rows_total=None,
        hands_with_bridge=None,
        bridge_conflicts=None,
        forced_anchors_injected=None,
    )
    candidate = _build_run_fixture(
        root=tmp_path,
        name="candidate_partial",
        wall_clock_elapsed_sec=64.0,
        parse_sec=None,
        extract_sec=None,
        derived_events_count=0,
        derived_forced_events_count=0,
        bb_unknown_count=1,
        preflop_actor_missing_count=1,
        bridge_rows_total=None,
        hands_with_bridge=None,
        bridge_conflicts=None,
        forced_anchors_injected=None,
    )

    payload = evaluate_readiness(run_dir=candidate, baseline_run_dirs=[baseline])
    assert payload["verdict"] == READY_WITH_KNOWN_RISKS


def test_readiness_primary_weighted_relief_one_good_primary_one_bad_trailing(tmp_path: Path) -> None:
    baseline = _build_run_fixture(
        root=tmp_path,
        name="baseline_primary_weighted",
        wall_clock_elapsed_sec=45.0,
        parse_sec=20.0,
        extract_sec=8.0,
        derived_events_count=16,
        derived_forced_events_count=12,
        bb_unknown_count=0,
        preflop_actor_missing_count=0,
        bridge_rows_total=6,
        hands_with_bridge=2,
        bridge_conflicts=0,
        forced_anchors_injected=9,
    )
    candidate = _build_run_fixture(
        root=tmp_path,
        name="candidate_primary_weighted",
        wall_clock_elapsed_sec=58.0,
        parse_sec=22.0,
        extract_sec=8.0,
        derived_events_count=0,
        derived_forced_events_count=0,
        bb_unknown_count=2,
        preflop_actor_missing_count=2,
        bridge_rows_total=0,
        hands_with_bridge=0,
        bridge_conflicts=0,
        forced_anchors_injected=0,
        per_hand_report=[
            {
                "hand_id": "implicit_0",
                "close_reason": "closed_by_next_ante_cycle",
                "range_edge_trailing_partial": False,
                "excluded_from_primary_count": False,
                "forced_bets_count": 2,
                "preflop_events_count": 5,
                "preflop_inference_disabled_reasons": [],
                "unresolved_actor_count": 1,
                "unresolved_actor_no_candidate_count": 1,
                "structural_violations_count": 0,
                "inference_derived_events_count": 0,
            },
            {
                "hand_id": "implicit_14",
                "close_reason": "end_of_stream",
                "range_edge_trailing_partial": True,
                "excluded_from_primary_count": True,
                "winner_events_count": 0,
                "showdown_events_count": 0,
                "forced_bets_count": 1,
                "preflop_events_count": 0,
                "preflop_inference_disabled_reasons": ["preflop_actor_seat_missing"],
                "unresolved_actor_count": 2,
                "unresolved_actor_ambiguous_count": 2,
                "structural_violations_count": 5,
            },
        ],
    )

    payload = evaluate_readiness(run_dir=candidate, baseline_run_dirs=[baseline])

    assert payload["verdict"] == READY_WITH_KNOWN_RISKS
    raw_checks = list(payload.get("raw_checks_before_primary_weighting") or [])
    assert any(str(row.get("status") or "") == "fail" for row in raw_checks)
    assert all(str(row.get("status") or "") != "fail" for row in list(payload.get("checks") or []))
    assert payload.get("verdict_adjustments")


def test_readiness_preserves_not_ready_for_truly_bad_all_conflicted_run(tmp_path: Path) -> None:
    baseline = _build_run_fixture(
        root=tmp_path,
        name="baseline_all_conflicted",
        wall_clock_elapsed_sec=45.0,
        parse_sec=20.0,
        extract_sec=8.0,
        derived_events_count=16,
        derived_forced_events_count=12,
        bb_unknown_count=0,
        preflop_actor_missing_count=0,
        bridge_rows_total=6,
        hands_with_bridge=2,
        bridge_conflicts=0,
        forced_anchors_injected=9,
    )
    candidate = _build_run_fixture(
        root=tmp_path,
        name="candidate_all_conflicted",
        wall_clock_elapsed_sec=88.0,
        parse_sec=54.0,
        extract_sec=6.0,
        derived_events_count=0,
        derived_forced_events_count=0,
        bb_unknown_count=3,
        preflop_actor_missing_count=3,
        bridge_rows_total=0,
        hands_with_bridge=0,
        bridge_conflicts=0,
        forced_anchors_injected=0,
        per_hand_report=[
            {
                "hand_id": "implicit_0",
                "close_reason": "next_hand_start",
                "range_edge_trailing_partial": False,
                "excluded_from_primary_count": False,
                "forced_bets_count": 1,
                "preflop_events_count": 2,
                "preflop_inference_disabled_reasons": ["preflop_actor_seat_missing", "bb_seat_unknown"],
                "unresolved_actor_count": 2,
                "unresolved_actor_ambiguous_count": 2,
                "unresolved_actor_no_candidate_count": 1,
                "structural_violations_count": 4,
                "structural_violation_codes": ["unknown_actor_unresolved_ambiguous"],
                "inference_derived_events_count": 0,
            },
            {
                "hand_id": "implicit_14",
                "close_reason": "end_of_stream",
                "range_edge_trailing_partial": True,
                "excluded_from_primary_count": True,
                "winner_events_count": 0,
                "showdown_events_count": 0,
                "forced_bets_count": 1,
                "preflop_events_count": 0,
                "preflop_inference_disabled_reasons": ["preflop_actor_seat_missing"],
                "unresolved_actor_count": 2,
                "unresolved_actor_ambiguous_count": 2,
                "structural_violations_count": 5,
                "structural_violation_codes": ["unknown_actor_unresolved_ambiguous"],
            },
        ],
    )

    payload = evaluate_readiness(run_dir=candidate, baseline_run_dirs=[baseline])

    assert payload["verdict"] == NOT_READY
    assert any(str(row.get("status") or "") == "fail" for row in list(payload.get("checks") or []))


def test_hand_quality_classification_happy_path_primary_complete() -> None:
    row = {
        "close_reason": "next_hand_start",
        "forced_bets_count": 3,
        "preflop_events_count": 5,
        "preflop_inference_disabled_reasons": [],
        "unresolved_actor_count": 0,
        "unresolved_amount_count": 0,
        "structural_violations_count": 0,
        "range_edge_leading_partial": False,
        "range_edge_trailing_partial": False,
        "excluded_from_primary_count": False,
    }
    quality = classify_hand_quality(row)
    assert quality["hand_quality_class"] == PRIMARY_COMPLETE
    assert quality["hand_quality_tier"] == HIGH_TIER


def test_boundary_and_trailing_fragment_classification() -> None:
    boundary_row = {
        "close_reason": "next_hand_start",
        "range_edge_leading_partial": True,
        "range_edge_trailing_partial": False,
        "forced_bets_count": 1,
        "preflop_events_count": 0,
        "preflop_inference_disabled_reasons": [],
    }
    trailing_row = {
        "close_reason": "end_of_stream",
        "winner_events_count": 0,
        "showdown_events_count": 0,
        "range_edge_leading_partial": False,
        "range_edge_trailing_partial": True,
        "forced_bets_count": 1,
        "preflop_events_count": 0,
        "preflop_inference_disabled_reasons": [],
    }
    assert classify_hand_quality(boundary_row)["hand_quality_class"] == BOUNDARY_FRAGMENT
    assert classify_hand_quality(trailing_row)["hand_quality_class"] == TRAILING_FRAGMENT


def test_boundary_fragment_soft_signal_does_not_collapse_strong_primary_quality() -> None:
    row = {
        "close_reason": "next_hand_start",
        "range_edge_leading_partial": True,
        "range_edge_trailing_partial": False,
        "excluded_from_primary_count": False,
        "forced_bets_count": 3,
        "preflop_events_count": 4,
        "preflop_inference_disabled_reasons": [],
        "unresolved_actor_count": 0,
        "unresolved_amount_count": 0,
        "structural_violations_count": 0,
        "winner_events_count": 1,
        "showdown_events_count": 0,
    }
    quality = classify_hand_quality(row)
    assert quality["hand_quality_class"] == PRIMARY_COMPLETE
    assert "class_guard:boundary_fragment_misclassification_prevented" in set(
        str(v) for v in list(quality.get("hand_quality_reasons") or [])
    )


def test_quality_end_of_stream_penalty_is_bounded_for_excluded_trailing_fragment() -> None:
    base_row = {
        "close_reason": "next_hand_start",
        "range_edge_leading_partial": False,
        "range_edge_trailing_partial": True,
        "excluded_from_primary_count": True,
        "forced_bets_count": 1,
        "preflop_events_count": 0,
        "preflop_inference_disabled_reasons": [],
        "winner_events_count": 0,
        "showdown_events_count": 0,
    }
    eos_row = dict(base_row)
    eos_row["close_reason"] = "end_of_stream"

    base_quality = classify_hand_quality(base_row)
    eos_quality = classify_hand_quality(eos_row)

    assert base_quality["hand_quality_class"] == TRAILING_FRAGMENT
    assert eos_quality["hand_quality_class"] == TRAILING_FRAGMENT
    assert (base_quality["hand_quality_score"] - eos_quality["hand_quality_score"]) <= 3


def test_ambiguous_conflicted_fragment_classification() -> None:
    row = {
        "close_reason": "next_hand_start",
        "preflop_events_count": 3,
        "preflop_inference_disabled_reasons": ["bb_seat_unknown"],
        "unresolved_actor_ambiguous_count": 2,
        "inference_table_anchor_conflict_events_count": 1,
        "structural_violations_count": 2,
    }
    quality = classify_hand_quality(row)
    assert quality["hand_quality_class"] == AMBIGUOUS_FRAGMENT
    assert quality["hand_quality_tier"] == REJECT_TIER


def test_unknown_actor_severity_alignment_between_structural_and_quality_layers() -> None:
    low_row = {
        "close_reason": "next_hand_start",
        "forced_bets_count": 2,
        "preflop_events_count": 3,
        "preflop_inference_disabled_reasons": [],
        "unresolved_actor_count": 1,
        "unresolved_actor_ambiguous_count": 1,
        "unknown_actor_severity": "low",
        "unknown_actor_signals_total": 1,
        "unknown_actor_reason_code_counts": {"unknown_unresolved_multiple_candidates": 1},
        "structural_violations_count": 0,
    }
    high_row = {
        "close_reason": "next_hand_start",
        "forced_bets_count": 2,
        "preflop_events_count": 3,
        "preflop_inference_disabled_reasons": ["bb_seat_unknown"],
        "unresolved_actor_count": 2,
        "unresolved_actor_ambiguous_count": 2,
        "unknown_actor_severity": "high",
        "unknown_actor_signals_total": 2,
        "unknown_actor_structural_escalated_count": 2,
        "unknown_actor_reason_code_counts": {"unknown_unresolved_contaminated_basis": 2},
        "structural_violations_count": 2,
        "structural_violation_codes": ["unknown_actor_unresolved_ambiguous", "invalid_hand_structure"],
    }

    low_quality = classify_hand_quality(low_row)
    high_quality = classify_hand_quality(high_row)

    assert low_quality["hand_quality_class"] == PRIMARY_PARTIAL
    assert low_quality["hand_quality_tier"] != REJECT_TIER
    assert high_quality["hand_quality_class"] == AMBIGUOUS_FRAGMENT
    assert high_quality["hand_quality_tier"] == REJECT_TIER


def test_reporting_unknown_reason_codes_align_with_structural_outcome(tmp_path: Path) -> None:
    run_dir = tmp_path / "report_unknown_alignment"
    _write_json(run_dir / "merged_canonical.json", {"canonical_events": []})
    _write_json(
        run_dir / "merged_live_eval_report.json",
        {
            "assembled_hands_count": 2,
            "primary_hands_count": 2,
            "per_hand_report": [
                {
                    "hand_id": "h_low_unknown",
                    "range_edge_class": "full_hand_inside_range",
                    "close_reason": "next_hand_start",
                    "forced_bets_count": 2,
                    "preflop_events_count": 2,
                    "preflop_inference_disabled_reasons": [],
                    "unresolved_actor_count": 1,
                    "unresolved_actor_ambiguous_count": 1,
                    "unknown_actor_severity": "low",
                    "unknown_actor_signals_total": 1,
                    "unknown_actor_reason_code_counts": {"unknown_unresolved_multiple_candidates": 1},
                    "structural_violations_count": 0,
                },
                {
                    "hand_id": "h_high_unknown",
                    "range_edge_class": "full_hand_inside_range",
                    "close_reason": "next_hand_start",
                    "forced_bets_count": 2,
                    "preflop_events_count": 2,
                    "preflop_inference_disabled_reasons": ["bb_seat_unknown"],
                    "unresolved_actor_count": 2,
                    "unresolved_actor_ambiguous_count": 2,
                    "unknown_actor_severity": "high",
                    "unknown_actor_signals_total": 2,
                    "unknown_actor_structural_escalated_count": 2,
                    "unknown_actor_reason_code_counts": {"unknown_unresolved_contaminated_basis": 2},
                    "structural_violations_count": 2,
                    "structural_violation_codes": ["unknown_actor_unresolved_ambiguous", "invalid_hand_structure"],
                },
            ],
        },
    )

    payload = build_report_scaffold_payload(run_dir)
    rows = {str(row.get("hand_id") or ""): dict(row) for row in list(payload.get("hand_by_hand_report") or [])}
    low_unresolved = str((rows.get("h_low_unknown") or {}).get("what_remains_unresolved") or "")
    high_unresolved = str((rows.get("h_high_unknown") or {}).get("what_remains_unresolved") or "")

    assert "unknown_actor_severity=low" in low_unresolved
    assert "unknown_actor_reasons=unknown_unresolved_multiple_candidates" in low_unresolved
    assert "unknown_actor_severity=high" in high_unresolved
    assert "unknown_actor_reasons=unknown_unresolved_contaminated_basis" in high_unresolved
    assert "structural=invalid_hand_structure, unknown_actor_unresolved_ambiguous" in high_unresolved


def test_quality_tier_derivation_for_medium_and_low() -> None:
    medium_row = {
        "close_reason": "next_hand_start",
        "forced_bets_count": 0,
        "preflop_events_count": 0,
        "preflop_inference_disabled_reasons": [],
        "unresolved_actor_count": 1,
        "inferred_events_count": 1,
    }
    low_row = {
        "close_reason": "end_of_stream",
        "winner_events_count": 1,
        "forced_bets_count": 0,
        "preflop_events_count": 0,
        "preflop_inference_disabled_reasons": [],
        "unresolved_actor_count": 1,
        "unresolved_amount_count": 1,
        "structural_violations_count": 1,
        "stack_state_uncertainty_count": 2,
        "inferred_events_count": 1,
    }
    assert classify_hand_quality(medium_row)["hand_quality_tier"] == MEDIUM_TIER
    assert classify_hand_quality(low_row)["hand_quality_tier"] == LOW_TIER


def test_report_generation_smoke(tmp_path: Path) -> None:
    run_dir = tmp_path / "report_run"
    _write_json(
        run_dir / "merged_canonical.json",
        {
            "canonical_events": [
                {"hand_id": "h1", "event_type": "posts_small_blind", "nick_resolved": "A"},
                {"hand_id": "h1", "event_type": "posts_big_blind", "nick_resolved": "B"},
                {"hand_id": "h1", "event_type": "folds", "nick_resolved": "A"},
                {"hand_id": "h2", "event_type": "posts_small_blind", "nick_resolved": "C"},
                {"hand_id": "h2", "event_type": "posts_big_blind", "nick_resolved": "D"},
                {"hand_id": "h2", "event_type": "calls", "nick_resolved": "C"},
            ]
        },
    )
    _write_json(
        run_dir / "merged_live_eval_report.json",
        {
            "assembled_hands_count": 2,
            "primary_hands_count": 2,
            "per_hand_report": [
                {
                    "hand_id": "h1",
                    "range_edge_class": "full_hand_inside_range",
                    "close_reason": "next_hand_start",
                    "forced_bets_count": 2,
                    "preflop_events_count": 1,
                    "preflop_inference_disabled_reasons": [],
                    "unresolved_actor_count": 0,
                    "structural_violations_count": 0,
                },
                {
                    "hand_id": "h2",
                    "range_edge_class": "full_hand_inside_range",
                    "close_reason": "end_of_stream",
                    "winner_events_count": 0,
                    "showdown_events_count": 0,
                    "forced_bets_count": 2,
                    "preflop_events_count": 1,
                    "preflop_inference_disabled_reasons": ["preflop_actor_seat_missing"],
                    "unresolved_actor_count": 1,
                    "structural_violations_count": 1,
                    "structural_violation_codes": ["invalid_action_order"],
                    "range_edge_trailing_partial": True,
                },
            ],
        },
    )

    payload = build_report_scaffold_payload(run_dir)

    assert "summary_report" in payload
    assert "hand_by_hand_report" in payload
    assert len(payload["hand_by_hand_report"]) == 2
    assert payload["summary_report"]["total_hands"] == 2

    summary_md = render_summary_markdown(payload)
    hand_md = render_hand_by_hand_markdown(payload)
    assert "Summary Report" in summary_md
    assert "Hand-by-Hand Report" in hand_md


def test_excluded_fragment_does_not_dominate_primary_quality_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "primary_vs_excluded"
    _write_json(run_dir / "merged_canonical.json", {"canonical_events": []})
    _write_json(
        run_dir / "merged_live_eval_report.json",
        {
            "assembled_hands_count": 2,
            "primary_hands_count": 1,
            "per_hand_report": [
                {
                    "hand_id": "implicit_0",
                    "close_reason": "closed_by_next_ante_cycle",
                    "range_edge_class": "full_hand_inside_range",
                    "excluded_from_primary_count": False,
                    "forced_bets_count": 2,
                    "preflop_events_count": 5,
                    "preflop_inference_disabled_reasons": [],
                    "unresolved_actor_count": 1,
                    "unresolved_actor_no_candidate_count": 1,
                    "structural_violations_count": 0,
                },
                {
                    "hand_id": "implicit_14",
                    "close_reason": "end_of_stream",
                    "range_edge_class": "trailing_partial_fragment",
                    "range_edge_trailing_partial": True,
                    "excluded_from_primary_count": True,
                    "winner_events_count": 0,
                    "showdown_events_count": 0,
                    "forced_bets_count": 1,
                    "preflop_events_count": 0,
                    "preflop_inference_disabled_reasons": ["preflop_actor_seat_missing"],
                    "unresolved_actor_count": 2,
                    "unresolved_actor_ambiguous_count": 2,
                    "structural_violations_count": 5,
                    "structural_violation_codes": ["unknown_actor_unresolved_ambiguous"],
                },
            ],
        },
    )

    payload = build_report_scaffold_payload(run_dir)
    quality_summary = dict(payload.get("quality_summary") or {})
    primary_tiers = dict(quality_summary.get("primary_hands_by_quality_tier") or {})
    excluded_tiers = dict(quality_summary.get("excluded_hands_by_quality_tier") or {})

    assert int(primary_tiers.get("reject", 0)) == 0
    assert int(excluded_tiers.get("reject", 0)) == 1

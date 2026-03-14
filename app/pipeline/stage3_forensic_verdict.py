from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from app.pipeline.hand_quality import (
    HIGH_TIER,
    MEDIUM_TIER,
    REJECT_TIER,
    annotate_hand_quality,
    build_hand_quality_summary,
)
from app.pipeline.readiness_gate import (
    NOT_READY,
    evaluate_readiness,
    extract_readiness_metrics,
    load_run_artifacts,
)
from app.pipeline.report_scaffolding import build_report_scaffold_payload


SYSTEM_VERDICT_MEANINGFULLY_WORKS = "system_meaningfully_works_on_full_run"
SYSTEM_VERDICT_PARTIAL = "system_partially_works_but_needs_targeted_fixups"
SYSTEM_VERDICT_NOT_READY = "system_not_ready_for_claimed_full_reconstruction"

HUMAN_VERDICTS: Tuple[str, ...] = (
    "looks good",
    "partially trustworthy",
    "needs review",
    "likely wrong",
)


def _safe_int(value: Any) -> int:
    try:
        if value is None:
            return 0
        return int(value)
    except Exception:
        return 0


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _round_or_none(value: Optional[float], *, ndigits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), ndigits)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def _mean(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values]
    if not clean:
        return None
    return float(sum(clean)) / float(len(clean))


def _median(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values]
    if not clean:
        return None
    return float(median(clean))


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _counter_payload(counter: Mapping[str, int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key in sorted(counter.keys()):
        out[str(key)] = int(counter.get(key) or 0)
    return out


def _top_counter(
    counter: Counter[str],
    *,
    source_map: Optional[Mapping[str, Sequence[str]]] = None,
    top_n: int = 12,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for code, count in counter.most_common(max(1, int(top_n))):
        row: Dict[str, Any] = {
            "code": str(code),
            "count": int(count),
        }
        if source_map is not None:
            row["sources"] = sorted({str(v) for v in list(source_map.get(code) or []) if str(v).strip()})
        rows.append(row)
    return rows


def _merged_live_eval(run_dir: Path) -> Dict[str, Any]:
    live = _load_json(run_dir / "merged_live_eval_report.json")
    if live:
        return live
    return _load_json(run_dir / "live_eval_report.json")


def _forensic_summary(run_dir: Path) -> Dict[str, Any]:
    forensic = _load_json(run_dir / "merged_forensic_summary.json")
    if forensic:
        return forensic
    return _load_json(run_dir / "forensic_summary.json")


def _ensure_quality_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out = [dict(row or {}) for row in list(rows or []) if isinstance(row, Mapping)]
    if not out:
        return []
    has_quality = all(
        ("hand_quality_class" in row and "hand_quality_tier" in row and "hand_quality_human_verdict" in row)
        for row in out
    )
    if has_quality:
        return out
    return annotate_hand_quality(out)


def _is_excluded_or_trailing(row: Mapping[str, Any]) -> bool:
    return bool(row.get("excluded_from_primary_count")) or bool(row.get("range_edge_trailing_partial"))


def _has_inferred_events(row: Mapping[str, Any]) -> bool:
    return bool(_safe_int(row.get("inferred_events_count")) > 0 or _safe_int(row.get("inference_derived_events_count")) > 0)


def _has_postflop_recovery_help(row: Mapping[str, Any]) -> bool:
    return bool(row.get("postflop_actor_recovery_helped"))


def _has_postflop_unresolved_after(row: Mapping[str, Any]) -> bool:
    return bool(_safe_int(row.get("postflop_actor_recovery_supported_unresolved_after_count")) > 0)


def _subset_breakdown(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    tier_counter: Counter[str] = Counter()
    class_counter: Counter[str] = Counter()
    verdict_counter: Counter[str] = Counter()
    close_reason_counter: Counter[str] = Counter()
    quality_reason_counter: Counter[str] = Counter()

    hands_with_structural_violations = 0
    hands_with_unresolved_actors = 0
    hands_with_inferred_events = 0
    hands_with_table_anchors = 0
    hands_with_postflop_help = 0
    hands_with_postflop_unresolved_after = 0

    for row in list(rows or []):
        quality_tier = str(row.get("hand_quality_tier") or "").strip()
        if quality_tier:
            tier_counter[quality_tier] += 1

        quality_class = str(row.get("hand_quality_class") or "").strip()
        if quality_class:
            class_counter[quality_class] += 1

        verdict = str(row.get("hand_quality_human_verdict") or "").strip()
        if verdict:
            verdict_counter[verdict] += 1

        close_reason = str(row.get("close_reason") or "unknown").strip() or "unknown"
        close_reason_counter[close_reason] += 1

        for reason in list(row.get("hand_quality_reasons") or []):
            reason_text = str(reason or "").strip()
            if reason_text:
                quality_reason_counter[reason_text] += 1

        if _safe_int(row.get("structural_violations_count")) > 0:
            hands_with_structural_violations += 1
        if _safe_int(row.get("unresolved_actor_count")) > 0:
            hands_with_unresolved_actors += 1
        if _has_inferred_events(row):
            hands_with_inferred_events += 1
        if bool(row.get("inference_table_anchor_used")):
            hands_with_table_anchors += 1
        if _has_postflop_recovery_help(row):
            hands_with_postflop_help += 1
        if _has_postflop_unresolved_after(row):
            hands_with_postflop_unresolved_after += 1

    total = int(len(list(rows or [])))
    medium_or_better_count = int(tier_counter.get(HIGH_TIER, 0) + tier_counter.get(MEDIUM_TIER, 0))
    likely_wrong_count = int(verdict_counter.get("likely wrong", 0))
    needs_review_count = int(verdict_counter.get("needs review", 0))

    return {
        "hands_total": int(total),
        "hands_with_structural_violations": int(hands_with_structural_violations),
        "hands_with_unresolved_actor": int(hands_with_unresolved_actors),
        "hands_with_inferred_events": int(hands_with_inferred_events),
        "hands_with_table_anchors": int(hands_with_table_anchors),
        "hands_with_postflop_actor_recovery_help": int(hands_with_postflop_help),
        "hands_with_postflop_unresolved_after_recovery": int(hands_with_postflop_unresolved_after),
        "hands_by_quality_tier": _counter_payload(tier_counter),
        "hands_by_quality_class": _counter_payload(class_counter),
        "hands_by_human_verdict": _counter_payload(verdict_counter),
        "close_reason_distribution": _counter_payload(close_reason_counter),
        "top_quality_reason_codes": _top_counter(quality_reason_counter, top_n=10),
        "ratios": {
            "likely_wrong_ratio": _round_or_none(_ratio(likely_wrong_count, total)),
            "needs_review_ratio": _round_or_none(_ratio(needs_review_count, total)),
            "structural_violation_ratio": _round_or_none(_ratio(hands_with_structural_violations, total)),
            "unresolved_actor_ratio": _round_or_none(_ratio(hands_with_unresolved_actors, total)),
            "medium_or_better_ratio": _round_or_none(_ratio(medium_or_better_count, total)),
            "postflop_unresolved_after_ratio": _round_or_none(_ratio(hands_with_postflop_unresolved_after, total)),
        },
    }


def _combined_blockers(
    hand_rows: Sequence[Mapping[str, Any]],
    forensic_summary: Mapping[str, Any],
    *,
    top_n: int = 12,
) -> List[Dict[str, Any]]:
    counter: Counter[str] = Counter()
    source_map: Dict[str, List[str]] = defaultdict(list)

    for row in list(hand_rows or []):
        for reason in list(row.get("hand_quality_reasons") or []):
            code = str(reason or "").strip()
            if not code:
                continue
            counter[code] += 1
            source_map[code].append("hand_quality")
        for reason in list(row.get("preflop_inference_disabled_reasons") or []):
            reason_text = str(reason or "").strip()
            if not reason_text:
                continue
            code = f"preflop_disabled_reason:{reason_text}"
            counter[code] += 1
            source_map[code].append("preflop_disabled")
        for code in list(row.get("structural_violation_codes") or []):
            code_text = str(code or "").strip()
            if not code_text:
                continue
            counter[code_text] += 1
            source_map[code_text].append("structural_violation")

    for code, count in dict(forensic_summary.get("forensic_flags_by_code") or {}).items():
        code_text = str(code or "").strip()
        if not code_text:
            continue
        counter[code_text] += _safe_int(count)
        source_map[code_text].append("forensic_flag")

    return _top_counter(counter, source_map=source_map, top_n=top_n)


def _heavy_path_pressure_tag(*, parse_share: Optional[float], parse_to_extract_ratio: Optional[float]) -> str:
    share = float(parse_share or 0.0)
    ratio = float(parse_to_extract_ratio or 0.0)
    if share >= 0.90 or ratio >= 20.0:
        return "very_high"
    if share >= 0.80 or ratio >= 10.0:
        return "high"
    if share >= 0.60 or ratio >= 5.0:
        return "moderate"
    return "low"


def _build_runtime_perf_metrics(
    *,
    timing_summary: Mapping[str, Any],
    chunk_manifest: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    chunk_rows = [dict(row or {}) for row in list(chunk_manifest.get("chunk_timing") or []) if isinstance(row, Mapping)]

    chunk_runtime_rows: List[Dict[str, Any]] = []
    chunk_runtime_values: List[float] = []
    exit_nonzero_count = 0
    forced_termination_count = 0
    termination_modes: Counter[str] = Counter()
    cancel_reasons: Counter[str] = Counter()

    for row in chunk_rows:
        chunk_id = str(row.get("chunk_id") or "")
        exit_code = _safe_int(row.get("exit_code"))
        elapsed_wall = _safe_float(row.get("elapsed_sec_wall_clock"))
        elapsed_reported = _safe_float(row.get("elapsed_sec_chunk_reported"))
        elapsed = elapsed_reported if elapsed_reported is not None else elapsed_wall
        termination_mode = str(row.get("termination_mode") or "").strip()
        cancel_reason = str(row.get("cancel_reason") or "").strip()

        if elapsed is not None:
            chunk_runtime_values.append(float(elapsed))

        if exit_code != 0:
            exit_nonzero_count += 1
        if termination_mode:
            termination_modes[termination_mode] += 1
            if termination_mode not in {"already_exited"}:
                forced_termination_count += 1
        if cancel_reason:
            cancel_reasons[cancel_reason] += 1

        chunk_runtime_rows.append(
            {
                "chunk_id": chunk_id,
                "exit_code": int(exit_code),
                "elapsed_sec_wall_clock": _round_or_none(elapsed_wall, ndigits=3),
                "elapsed_sec_chunk_reported": _round_or_none(elapsed_reported, ndigits=3),
                "termination_mode": termination_mode,
                "cancel_reason": cancel_reason,
                "frames_processed": _safe_int(row.get("frames_processed")),
                "canonical_events_count": _safe_int(row.get("canonical_events_count")),
                "assembled_hands_count": _safe_int(row.get("assembled_hands_count")),
            }
        )

    chunks_requested = _safe_int(timing_summary.get("chunks"))
    if chunks_requested <= 0:
        chunks_requested = _safe_int(len(list(chunk_manifest.get("chunks") or [])))
    if chunks_requested <= 0:
        chunks_requested = len(chunk_rows)

    workers_total = len(chunk_rows)
    clean_shutdown = bool(
        workers_total > 0
        and exit_nonzero_count == 0
        and forced_termination_count == 0
        and len(cancel_reasons) == 0
    )

    stage_totals = dict((dict(timing_summary.get("stage_timing") or {}).get("total_sec_by_stage") or {}))
    parse_sec = _safe_float(stage_totals.get("parse_keyframes_ocr_chat_sec"))
    frame_extract_sec = _safe_float(stage_totals.get("frame_extraction_sec"))
    table_anchor_extract_sec = _safe_float(stage_totals.get("table_anchor_extraction_sec"))
    hand_assembly_sec = _safe_float(stage_totals.get("hand_assembly_sec"))

    parse_share = _safe_float(candidate_metrics.get("parse_share"))
    parse_to_extract_ratio = _safe_float(candidate_metrics.get("parse_to_extract_ratio"))

    return {
        "chunks_requested": int(chunks_requested),
        "worker_chunks_observed": int(workers_total),
        "uses_expected_chunks_4": bool(int(chunks_requested) == 4 and int(workers_total) == 4),
        "wall_clock_runtime_sec": _round_or_none(_safe_float(timing_summary.get("wall_clock_elapsed_sec")), ndigits=3),
        "spawn_sec": _round_or_none(_safe_float(timing_summary.get("spawn_elapsed_sec")), ndigits=3),
        "merge_sec": _round_or_none(_safe_float(timing_summary.get("merge_elapsed_sec")), ndigits=3),
        "chunk_runtime_sec_stats": {
            "min": _round_or_none(min(chunk_runtime_values), ndigits=3) if chunk_runtime_values else None,
            "max": _round_or_none(max(chunk_runtime_values), ndigits=3) if chunk_runtime_values else None,
            "mean": _round_or_none(_mean(chunk_runtime_values), ndigits=3),
            "median": _round_or_none(_median(chunk_runtime_values), ndigits=3),
        },
        "chunk_runtime_rows": chunk_runtime_rows,
        "cleanup_process_termination": {
            "workers_total": int(workers_total),
            "workers_exit_nonzero_count": int(exit_nonzero_count),
            "workers_with_forced_termination_count": int(forced_termination_count),
            "termination_mode_counts": _counter_payload(termination_modes),
            "cancel_reason_counts": _counter_payload(cancel_reasons),
            "is_clean_shutdown": bool(clean_shutdown),
            "has_cleanup_pathology": bool(not clean_shutdown),
        },
        "heavy_path_activation_counters": {
            "parse_keyframes_ocr_chat_sec": _round_or_none(parse_sec, ndigits=6),
            "frame_extraction_sec": _round_or_none(frame_extract_sec, ndigits=6),
            "table_anchor_extraction_sec": _round_or_none(table_anchor_extract_sec, ndigits=6),
            "hand_assembly_sec": _round_or_none(hand_assembly_sec, ndigits=6),
            "parse_share": _round_or_none(parse_share, ndigits=6),
            "parse_to_extract_ratio": _round_or_none(parse_to_extract_ratio, ndigits=6),
            "pressure_tag": _heavy_path_pressure_tag(
                parse_share=parse_share,
                parse_to_extract_ratio=parse_to_extract_ratio,
            ),
        },
    }


def _extract_known_run_metrics(run_dir: Path) -> Dict[str, Any]:
    merged_live = _merged_live_eval(run_dir)
    rows = _ensure_quality_rows(
        [dict(row or {}) for row in list(merged_live.get("per_hand_report") or []) if isinstance(row, Mapping)]
    )
    summary_metrics = dict(merged_live.get("summary_metrics") or {})
    total_hands = _safe_int(len(rows) or merged_live.get("assembled_hands_count"))
    primary_hands = _safe_int(sum(1 for row in rows if not bool(row.get("excluded_from_primary_count"))))
    unresolved_hands = _safe_int(sum(1 for row in rows if _safe_int(row.get("unresolved_actor_count")) > 0))

    before_total = _safe_int(summary_metrics.get("postflop_actor_recovery_unresolved_before_total"))
    after_total = _safe_int(summary_metrics.get("postflop_actor_recovery_unresolved_after_total"))
    recovered_total = _safe_int(summary_metrics.get("postflop_actor_recovery_recovered_total"))

    return {
        "run_dir": str(run_dir),
        "hands_total": int(total_hands),
        "primary_hands_total": int(primary_hands),
        "hands_with_unresolved_actor_count": int(unresolved_hands),
        "hands_with_unresolved_actor_ratio": _round_or_none(_ratio(unresolved_hands, total_hands)),
        "postflop_actor_recovery_unresolved_before_total": int(before_total),
        "postflop_actor_recovery_unresolved_after_total": int(after_total),
        "postflop_actor_recovery_recovered_total": int(recovered_total),
        "postflop_unresolved_after_rate": _round_or_none(_ratio(after_total, before_total)),
        "postflop_recovery_rate": _round_or_none(_ratio(recovered_total, before_total)),
    }


def _build_known_range_comparison(
    *,
    known_range_run_dirs: Sequence[Path],
    postflop_metrics: Mapping[str, Any],
    unresolved_metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    known_rows = [_extract_known_run_metrics(Path(path)) for path in list(known_range_run_dirs or [])]
    if not known_rows:
        return {"known_runs": [], "comparison_to_first_known_run": None}

    first = dict(known_rows[0])
    full_before = _safe_int(postflop_metrics.get("unresolved_before_total"))
    full_after = _safe_int(postflop_metrics.get("unresolved_after_total"))
    full_recovered = _safe_int(postflop_metrics.get("recovered_total"))

    full_after_rate = _ratio(full_after, full_before)
    full_recovery_rate = _ratio(full_recovered, full_before)

    known_before = _safe_int(first.get("postflop_actor_recovery_unresolved_before_total"))
    known_after = _safe_int(first.get("postflop_actor_recovery_unresolved_after_total"))
    known_recovered = _safe_int(first.get("postflop_actor_recovery_recovered_total"))
    known_after_rate = _ratio(known_after, known_before)
    known_recovery_rate = _ratio(known_recovered, known_before)

    return {
        "known_runs": known_rows,
        "comparison_to_first_known_run": {
            "run_dir": first.get("run_dir"),
            "full_postflop_unresolved_before_total": int(full_before),
            "full_postflop_unresolved_after_total": int(full_after),
            "full_postflop_recovered_total": int(full_recovered),
            "known_postflop_unresolved_before_total": int(known_before),
            "known_postflop_unresolved_after_total": int(known_after),
            "known_postflop_recovered_total": int(known_recovered),
            "full_postflop_unresolved_after_rate": _round_or_none(full_after_rate),
            "known_postflop_unresolved_after_rate": _round_or_none(known_after_rate),
            "full_postflop_recovery_rate": _round_or_none(full_recovery_rate),
            "known_postflop_recovery_rate": _round_or_none(known_recovery_rate),
            "delta_postflop_unresolved_after_total_full_minus_known": int(full_after - known_after),
            "delta_postflop_recovered_total_full_minus_known": int(full_recovered - known_recovered),
            "full_hands_with_unresolved_actor_count": _safe_int(unresolved_metrics.get("hands_with_unresolved_actor_count")),
            "known_hands_with_unresolved_actor_count": _safe_int(first.get("hands_with_unresolved_actor_count")),
        },
    }


def _derive_system_verdict(
    *,
    primary_breakdown: Mapping[str, Any],
    runtime_metrics: Mapping[str, Any],
    postflop_metrics: Mapping[str, Any],
    bridge_metrics: Mapping[str, Any],
    readiness_payload: Mapping[str, Any],
) -> Dict[str, Any]:
    reason_codes: List[str] = []
    reason_details: List[Dict[str, Any]] = []

    primary_total = _safe_int(primary_breakdown.get("hands_total"))
    primary_verdict = dict(primary_breakdown.get("hands_by_human_verdict") or {})
    likely_wrong = _safe_int(primary_verdict.get("likely wrong"))
    needs_review = _safe_int(primary_verdict.get("needs review"))
    structural = _safe_int(primary_breakdown.get("hands_with_structural_violations"))
    unresolved_actor = _safe_int(primary_breakdown.get("hands_with_unresolved_actor"))
    tier_counts = dict(primary_breakdown.get("hands_by_quality_tier") or {})
    medium_or_better = _safe_int(tier_counts.get(HIGH_TIER)) + _safe_int(tier_counts.get(MEDIUM_TIER))

    likely_wrong_ratio = _ratio(likely_wrong, primary_total) or 0.0
    needs_review_ratio = _ratio(needs_review, primary_total) or 0.0
    structural_ratio = _ratio(structural, primary_total) or 0.0
    unresolved_actor_ratio = _ratio(unresolved_actor, primary_total) or 0.0
    medium_or_better_ratio = _ratio(medium_or_better, primary_total) or 0.0

    cleanup_block = dict(runtime_metrics.get("cleanup_process_termination") or {})
    clean_shutdown = bool(cleanup_block.get("is_clean_shutdown"))
    if not clean_shutdown:
        reason_codes.append("runtime_cleanup_pathology")
        reason_details.append({"code": "runtime_cleanup_pathology", "severity": "blocker"})

    if primary_total <= 0:
        reason_codes.append("no_primary_hands")
        reason_details.append({"code": "no_primary_hands", "severity": "blocker"})

    if likely_wrong_ratio >= 0.60:
        reason_codes.append("primary_likely_wrong_ratio_high")
        reason_details.append(
            {
                "code": "primary_likely_wrong_ratio_high",
                "severity": "blocker",
                "value": _round_or_none(likely_wrong_ratio),
                "threshold": 0.60,
            }
        )

    if structural_ratio >= 0.50:
        reason_codes.append("primary_structural_violation_ratio_high")
        reason_details.append(
            {
                "code": "primary_structural_violation_ratio_high",
                "severity": "blocker",
                "value": _round_or_none(structural_ratio),
                "threshold": 0.50,
            }
        )

    if unresolved_actor_ratio >= 0.50:
        reason_codes.append("primary_unresolved_actor_ratio_high")
        reason_details.append(
            {
                "code": "primary_unresolved_actor_ratio_high",
                "severity": "blocker",
                "value": _round_or_none(unresolved_actor_ratio),
                "threshold": 0.50,
            }
        )

    unresolved_after_total = _safe_int(postflop_metrics.get("unresolved_after_total"))
    recovered_total = _safe_int(postflop_metrics.get("recovered_total"))
    attempted_total = _safe_int(postflop_metrics.get("attempted_total"))
    if unresolved_after_total > 0 and attempted_total > 0 and recovered_total <= 0:
        reason_codes.append("postflop_recovery_not_effective")
        reason_details.append(
            {
                "code": "postflop_recovery_not_effective",
                "severity": "blocker",
                "attempted_total": int(attempted_total),
                "recovered_total": int(recovered_total),
                "unresolved_after_total": int(unresolved_after_total),
            }
        )

    readiness_verdict = str(readiness_payload.get("verdict") or "")
    readiness_fail_codes = [
        str(row.get("code") or "")
        for row in list(readiness_payload.get("checks") or [])
        if str(row.get("status") or "") == "fail"
    ]
    if readiness_verdict == NOT_READY and readiness_fail_codes:
        reason_codes.append("readiness_gate_not_ready")
        reason_details.append(
            {
                "code": "readiness_gate_not_ready",
                "severity": "risk",
                "failed_checks": readiness_fail_codes,
            }
        )

    bridge_conflict_ratio = _safe_float(bridge_metrics.get("bridge_conflict_hand_ratio")) or 0.0
    if bridge_conflict_ratio >= 0.50:
        reason_codes.append("bridge_conflict_ratio_high")
        reason_details.append(
            {
                "code": "bridge_conflict_ratio_high",
                "severity": "risk",
                "value": _round_or_none(bridge_conflict_ratio),
                "threshold": 0.50,
            }
        )

    hard_blockers = {
        "runtime_cleanup_pathology",
        "no_primary_hands",
        "primary_likely_wrong_ratio_high",
        "primary_structural_violation_ratio_high",
        "primary_unresolved_actor_ratio_high",
        "postflop_recovery_not_effective",
    }
    has_hard_blocker = any(code in hard_blockers for code in reason_codes)
    if has_hard_blocker:
        verdict = SYSTEM_VERDICT_NOT_READY
    else:
        meaningfully_works = bool(
            clean_shutdown
            and primary_total > 0
            and likely_wrong_ratio <= 0.20
            and needs_review_ratio <= 0.35
            and structural_ratio <= 0.20
            and unresolved_actor_ratio <= 0.20
            and (unresolved_after_total == 0 or attempted_total == 0)
            and medium_or_better_ratio >= 0.50
            and bridge_conflict_ratio <= 0.40
            and readiness_verdict != NOT_READY
        )
        verdict = SYSTEM_VERDICT_MEANINGFULLY_WORKS if meaningfully_works else SYSTEM_VERDICT_PARTIAL

    return {
        "system_verdict": verdict,
        "reason_codes": sorted(set(reason_codes)),
        "reason_details": reason_details,
        "signal_snapshot": {
            "primary_hands_total": int(primary_total),
            "primary_likely_wrong_ratio": _round_or_none(likely_wrong_ratio),
            "primary_needs_review_ratio": _round_or_none(needs_review_ratio),
            "primary_structural_violation_ratio": _round_or_none(structural_ratio),
            "primary_unresolved_actor_ratio": _round_or_none(unresolved_actor_ratio),
            "primary_medium_or_better_ratio": _round_or_none(medium_or_better_ratio),
            "postflop_unresolved_after_total": int(unresolved_after_total),
            "postflop_recovered_total": int(recovered_total),
            "bridge_conflict_hand_ratio": _round_or_none(bridge_conflict_ratio),
            "clean_shutdown": bool(clean_shutdown),
            "readiness_verdict": readiness_verdict,
            "readiness_failed_checks": readiness_fail_codes,
        },
    }


def _human_quality_takeaways(
    *,
    quality_metrics: Mapping[str, Any],
    primary_breakdown: Mapping[str, Any],
    excluded_breakdown: Mapping[str, Any],
    postflop_metrics: Mapping[str, Any],
    known_range_comparison: Mapping[str, Any],
    verdict_payload: Mapping[str, Any],
) -> Dict[str, str]:
    comparison = dict(known_range_comparison.get("comparison_to_first_known_run") or {})
    before_total = _safe_int(postflop_metrics.get("unresolved_before_total"))
    after_total = _safe_int(postflop_metrics.get("unresolved_after_total"))
    recovered_total = _safe_int(postflop_metrics.get("recovered_total"))

    improvement_line = (
        "Full-range postflop recovery remains stable: unresolved_after stays at zero on supported cases."
        if before_total > 0 and after_total == 0
        else "On the full range, postflop recovery still contributes, but unresolved_after is not fully eliminated."
    )
    if comparison:
        known_after = _safe_int(comparison.get("known_postflop_unresolved_after_total"))
        improvement_line = (
            f"{improvement_line} Comparison with known-range: unresolved_after full={after_total} vs known={known_after}."
        )

    inference_help_line = (
        f"Inference impact: hands_with_inferred_events={_safe_int(quality_metrics.get('hands_with_inferred_events'))}, "
        f"table_anchor_hands={_safe_int(quality_metrics.get('hands_with_table_anchors'))}, "
        f"postflop_recovery_help_hands={_safe_int(quality_metrics.get('hands_with_postflop_actor_recovery_help'))}, "
        f"recovered_events={recovered_total}."
    )

    primary_verdicts = dict(primary_breakdown.get("hands_by_human_verdict") or {})
    excluded_verdicts = dict(excluded_breakdown.get("hands_by_human_verdict") or {})
    weakness_line = (
        "Breakages are concentrated in unresolved-actor and structural-violation classes, then in trailing/excluded fragments. "
        f"Primary likely_wrong={_safe_int(primary_verdicts.get('likely wrong'))}, "
        f"excluded likely_wrong={_safe_int(excluded_verdicts.get('likely wrong'))}."
    )

    top_blockers = list(quality_metrics.get("top_recurring_blocker_reason_codes") or [])
    blocker_code = str((top_blockers[0] or {}).get("code") or "unknown")
    blocker_count = _safe_int((top_blockers[0] or {}).get("count"))
    verdict_code = str(verdict_payload.get("system_verdict") or "")
    blocker_line = (
        f"Main blocker after full run: `{blocker_code}` ({blocker_count} occurrences). "
        f"Final system status: `{verdict_code}`."
    )

    return {
        "improvements_vs_known_ranges": improvement_line,
        "where_inference_helps": inference_help_line,
        "still_breaking_hand_types": weakness_line,
        "main_blocker_after_full_run": blocker_line,
    }


def build_stage3_forensic_verdict_payload(
    *,
    run_dir: Path,
    baseline_run_dirs: Sequence[Path] | None = None,
    known_range_run_dirs: Sequence[Path] | None = None,
) -> Dict[str, Any]:
    run_dir_path = Path(run_dir)
    baseline_dirs = [Path(path) for path in list(baseline_run_dirs or [])]
    known_dirs = [Path(path) for path in list(known_range_run_dirs or [])]
    if not known_dirs and baseline_dirs:
        known_dirs = list(baseline_dirs)

    merged_live = _merged_live_eval(run_dir_path)
    timing_summary = _load_json(run_dir_path / "timing_summary.json")
    chunk_manifest = _load_json(run_dir_path / "chunk_manifest.json")
    forensic_summary = _forensic_summary(run_dir_path)

    quality_payload = build_report_scaffold_payload(run_dir_path)
    quality_rows = _ensure_quality_rows(
        [dict(row or {}) for row in list(quality_payload.get("annotated_per_hand_report") or []) if isinstance(row, Mapping)]
        or [dict(row or {}) for row in list(merged_live.get("per_hand_report") or []) if isinstance(row, Mapping)]
    )
    quality_summary = build_hand_quality_summary(quality_rows)

    readiness_payload = evaluate_readiness(
        run_dir=run_dir_path,
        baseline_run_dirs=baseline_dirs,
    )
    candidate_metrics = extract_readiness_metrics(load_run_artifacts(run_dir_path))

    primary_rows = [row for row in quality_rows if not bool(row.get("excluded_from_primary_count"))]
    excluded_rows = [row for row in quality_rows if bool(row.get("excluded_from_primary_count"))]

    all_breakdown = _subset_breakdown(quality_rows)
    primary_breakdown = _subset_breakdown(primary_rows)
    excluded_breakdown = _subset_breakdown(excluded_rows)

    top_blockers = _combined_blockers(
        hand_rows=quality_rows,
        forensic_summary=forensic_summary,
        top_n=12,
    )

    total_hands = int(len(quality_rows))
    primary_hands = int(len(primary_rows))
    excluded_or_trailing_hands = int(sum(1 for row in quality_rows if _is_excluded_or_trailing(row)))

    summary_metrics = dict(merged_live.get("summary_metrics") or {})
    merge_metadata = dict(merged_live.get("merge_metadata") or {})

    runtime_perf = _build_runtime_perf_metrics(
        timing_summary=timing_summary,
        chunk_manifest=chunk_manifest,
        candidate_metrics=candidate_metrics,
    )

    bridge_usage = {
        "chunk_inference_bridge_rows_total": _safe_int(merge_metadata.get("chunk_inference_bridge_rows_total")),
        "merged_hands_with_bridge": _safe_int(merge_metadata.get("merged_hands_with_bridge")),
        "merged_hands_with_bridge_conflicts": _safe_int(merge_metadata.get("merged_hands_with_bridge_conflicts")),
        "forced_anchors_injected": _safe_int(merge_metadata.get("forced_anchors_injected")),
        "inference_table_anchor_used_hands_count": _safe_int(summary_metrics.get("inference_table_anchor_used_hands_count")),
        "inference_table_anchor_conflict_events_total": _safe_int(
            summary_metrics.get("inference_table_anchor_conflict_events_total")
        ),
        "bridge_conflict_hand_ratio": _round_or_none(
            _ratio(
                _safe_int(merge_metadata.get("merged_hands_with_bridge_conflicts")),
                _safe_int(merge_metadata.get("merged_hands_with_bridge")),
            )
        ),
    }

    postflop_metrics = {
        "attempted_total": _safe_int(summary_metrics.get("postflop_actor_recovery_attempted_total")),
        "recovered_total": _safe_int(summary_metrics.get("postflop_actor_recovery_recovered_total")),
        "ambiguous_total": _safe_int(summary_metrics.get("postflop_actor_recovery_ambiguous_total")),
        "unresolved_before_total": _safe_int(summary_metrics.get("postflop_actor_recovery_unresolved_before_total")),
        "unresolved_after_total": _safe_int(summary_metrics.get("postflop_actor_recovery_unresolved_after_total")),
        "hands_with_recovery_help_count": _safe_int(summary_metrics.get("hands_with_postflop_actor_recovery_help_count")),
    }
    postflop_metrics["recovery_rate"] = _round_or_none(
        _ratio(_safe_int(postflop_metrics["recovered_total"]), _safe_int(postflop_metrics["unresolved_before_total"]))
    )
    postflop_metrics["unresolved_after_rate"] = _round_or_none(
        _ratio(_safe_int(postflop_metrics["unresolved_after_total"]), _safe_int(postflop_metrics["unresolved_before_total"]))
    )

    unresolved_actor_metrics = {
        "hands_with_unresolved_actor_count": _safe_int(summary_metrics.get("hands_with_unresolved_actor_count")),
        "hands_with_unresolved_amount_count": _safe_int(summary_metrics.get("hands_with_unresolved_amount_count")),
        "unknown_unresolved_ambiguous_total": _safe_int(summary_metrics.get("unknown_unresolved_ambiguous_total")),
        "unknown_unresolved_no_candidate_total": _safe_int(summary_metrics.get("unknown_unresolved_no_candidate_total")),
        "unknown_unresolved_excludable_total": _safe_int(summary_metrics.get("unknown_unresolved_excludable_total")),
        "postflop_actor_recovery_unresolved_after_total": _safe_int(
            summary_metrics.get("postflop_actor_recovery_unresolved_after_total")
        ),
    }

    fragment_boundary_metrics = {
        "leading_partial_fragments_excluded_count": _safe_int(summary_metrics.get("leading_partial_fragments_excluded_count")),
        "trailing_partial_fragments_excluded_count": _safe_int(summary_metrics.get("trailing_partial_fragments_excluded_count")),
        "excluded_hands_count": int(max(0, total_hands - primary_hands)),
        "excluded_or_trailing_hands_count": int(excluded_or_trailing_hands),
        "fragment_noise_ratio": _round_or_none(_ratio(excluded_or_trailing_hands, total_hands)),
    }

    quality_forensic_metrics = {
        "total_hands": int(total_hands),
        "primary_hands": int(primary_hands),
        "excluded_or_trailing_hands": int(excluded_or_trailing_hands),
        "hands_with_inferred_events": _safe_int(all_breakdown.get("hands_with_inferred_events")),
        "hands_with_table_anchors": _safe_int(all_breakdown.get("hands_with_table_anchors")),
        "hands_with_postflop_actor_recovery_help": _safe_int(all_breakdown.get("hands_with_postflop_actor_recovery_help")),
        "hands_with_unresolved_actors_after_recovery": _safe_int(
            all_breakdown.get("hands_with_postflop_unresolved_after_recovery")
        ),
        "hands_with_unresolved_actors": _safe_int(all_breakdown.get("hands_with_unresolved_actor")),
        "hands_by_quality_tier": dict(quality_summary.get("hands_by_quality_tier") or {}),
        "hands_by_quality_class": dict(quality_summary.get("hands_by_quality_class") or {}),
        "hands_with_structural_violations": _safe_int(all_breakdown.get("hands_with_structural_violations")),
        "close_reason_distribution": dict(all_breakdown.get("close_reason_distribution") or {}),
        "top_recurring_blocker_reason_codes": top_blockers,
        "hands_by_human_verdict": {
            verdict: _safe_int((quality_summary.get("human_verdict_counts") or {}).get(verdict))
            for verdict in HUMAN_VERDICTS
        },
    }

    known_range_comparison = _build_known_range_comparison(
        known_range_run_dirs=known_dirs,
        postflop_metrics=postflop_metrics,
        unresolved_metrics=unresolved_actor_metrics,
    )

    verdict_payload = _derive_system_verdict(
        primary_breakdown=primary_breakdown,
        runtime_metrics=runtime_perf,
        postflop_metrics=postflop_metrics,
        bridge_metrics=bridge_usage,
        readiness_payload=readiness_payload,
    )

    human_takeaways = _human_quality_takeaways(
        quality_metrics=quality_forensic_metrics,
        primary_breakdown=primary_breakdown,
        excluded_breakdown=excluded_breakdown,
        postflop_metrics=postflop_metrics,
        known_range_comparison=known_range_comparison,
        verdict_payload=verdict_payload,
    )

    return {
        "version": "stage3_forensic_verdict_v1",
        "run_dir": str(run_dir_path),
        "runtime_perf": runtime_perf,
        "bridge_payload_usage": bridge_usage,
        "postflop_actor_recovery": postflop_metrics,
        "unresolved_actor_counters": unresolved_actor_metrics,
        "fragment_boundary_counters": fragment_boundary_metrics,
        "quality_forensic_metrics": quality_forensic_metrics,
        "primary_vs_excluded": {
            "primary": primary_breakdown,
            "excluded": excluded_breakdown,
        },
        "forensic_flags": {
            "hands_with_forensic_flags": _safe_int(forensic_summary.get("hands_with_forensic_flags")),
            "forensic_flags_total": _safe_int(forensic_summary.get("forensic_flags_total")),
            "forensic_flags_by_code": dict(forensic_summary.get("forensic_flags_by_code") or {}),
            "forensic_flags_by_severity": dict(forensic_summary.get("forensic_flags_by_severity") or {}),
            "hands_with_forensic_flags_primary": _safe_int(forensic_summary.get("hands_with_forensic_flags_primary")),
            "forensic_flags_total_primary": _safe_int(forensic_summary.get("forensic_flags_total_primary")),
            "forensic_flags_by_code_primary": dict(forensic_summary.get("forensic_flags_by_code_primary") or {}),
        },
        "readiness_gate": {
            "verdict": readiness_payload.get("verdict"),
            "reason_codes": list(readiness_payload.get("reason_codes") or []),
            "checks": list(readiness_payload.get("checks") or []),
        },
        "known_range_comparison": known_range_comparison,
        "system_verdict": verdict_payload.get("system_verdict"),
        "system_verdict_reason_codes": list(verdict_payload.get("reason_codes") or []),
        "system_verdict_reason_details": list(verdict_payload.get("reason_details") or []),
        "system_verdict_signal_snapshot": dict(verdict_payload.get("signal_snapshot") or {}),
        "human_quality_takeaways": human_takeaways,
        "artifacts": {
            "merged_live_eval_report_json": str(run_dir_path / "merged_live_eval_report.json"),
            "merged_forensic_summary_json": str(run_dir_path / "merged_forensic_summary.json"),
            "timing_summary_json": str(run_dir_path / "timing_summary.json"),
            "chunk_manifest_json": str(run_dir_path / "chunk_manifest.json"),
            "readiness_gate_json": str(run_dir_path / "readiness_gate.json"),
            "quality_report_scaffold_json": str(run_dir_path / "quality_report_scaffold.json"),
        },
    }


def render_stage3_forensic_markdown(payload: Mapping[str, Any]) -> str:
    runtime = dict(payload.get("runtime_perf") or {})
    cleanup = dict(runtime.get("cleanup_process_termination") or {})
    heavy = dict(runtime.get("heavy_path_activation_counters") or {})
    quality = dict(payload.get("quality_forensic_metrics") or {})
    verdict = str(payload.get("system_verdict") or "")
    readiness = dict(payload.get("readiness_gate") or {})
    takeaways = dict(payload.get("human_quality_takeaways") or {})
    bridge = dict(payload.get("bridge_payload_usage") or {})
    postflop = dict(payload.get("postflop_actor_recovery") or {})

    lines: List[str] = []
    lines.append("# Stage3 Forensic Verdict Report")
    lines.append("")
    lines.append(f"- System verdict: `{verdict}`")
    lines.append(f"- Run dir: `{payload.get('run_dir')}`")
    lines.append(f"- Readiness gate verdict: `{readiness.get('verdict')}`")
    lines.append(f"- Readiness reason codes: {', '.join(list(readiness.get('reason_codes') or [])) or 'none'}")
    lines.append("")
    lines.append("## Runtime / Perf")
    lines.append(f"- wall_clock_runtime_sec: {runtime.get('wall_clock_runtime_sec')}")
    lines.append(f"- chunks_requested: {runtime.get('chunks_requested')}")
    lines.append(f"- worker_chunks_observed: {runtime.get('worker_chunks_observed')}")
    lines.append(f"- uses_expected_chunks_4: {runtime.get('uses_expected_chunks_4')}")
    lines.append(f"- clean_shutdown: {cleanup.get('is_clean_shutdown')}")
    lines.append(f"- workers_exit_nonzero_count: {cleanup.get('workers_exit_nonzero_count')}")
    lines.append(f"- workers_with_forced_termination_count: {cleanup.get('workers_with_forced_termination_count')}")
    lines.append(f"- parse_keyframes_ocr_chat_sec: {heavy.get('parse_keyframes_ocr_chat_sec')}")
    lines.append(f"- parse_share: {heavy.get('parse_share')}")
    lines.append(f"- parse_to_extract_ratio: {heavy.get('parse_to_extract_ratio')}")
    lines.append(f"- heavy_path_pressure_tag: `{heavy.get('pressure_tag')}`")
    lines.append("")
    lines.append("## Quality / Forensic")
    lines.append(f"- total_hands: {quality.get('total_hands')}")
    lines.append(f"- primary_hands: {quality.get('primary_hands')}")
    lines.append(f"- excluded_or_trailing_hands: {quality.get('excluded_or_trailing_hands')}")
    lines.append(f"- hands_with_inferred_events: {quality.get('hands_with_inferred_events')}")
    lines.append(f"- hands_with_table_anchors: {quality.get('hands_with_table_anchors')}")
    lines.append(f"- hands_with_postflop_actor_recovery_help: {quality.get('hands_with_postflop_actor_recovery_help')}")
    lines.append(f"- hands_with_unresolved_actors_after_recovery: {quality.get('hands_with_unresolved_actors_after_recovery')}")
    lines.append(f"- hands_with_structural_violations: {quality.get('hands_with_structural_violations')}")
    lines.append(f"- hands_by_quality_tier: {json.dumps(quality.get('hands_by_quality_tier') or {}, ensure_ascii=False)}")
    lines.append(f"- hands_by_quality_class: {json.dumps(quality.get('hands_by_quality_class') or {}, ensure_ascii=False)}")
    lines.append(f"- hands_by_human_verdict: {json.dumps(quality.get('hands_by_human_verdict') or {}, ensure_ascii=False)}")
    lines.append(f"- close_reason_distribution: {json.dumps(quality.get('close_reason_distribution') or {}, ensure_ascii=False)}")
    lines.append("")
    lines.append("## Bridge / Recovery")
    lines.append(f"- chunk_inference_bridge_rows_total: {bridge.get('chunk_inference_bridge_rows_total')}")
    lines.append(f"- merged_hands_with_bridge: {bridge.get('merged_hands_with_bridge')}")
    lines.append(f"- merged_hands_with_bridge_conflicts: {bridge.get('merged_hands_with_bridge_conflicts')}")
    lines.append(f"- forced_anchors_injected: {bridge.get('forced_anchors_injected')}")
    lines.append(f"- inference_table_anchor_conflict_events_total: {bridge.get('inference_table_anchor_conflict_events_total')}")
    lines.append(f"- postflop_recovery_attempted_total: {postflop.get('attempted_total')}")
    lines.append(f"- postflop_recovery_recovered_total: {postflop.get('recovered_total')}")
    lines.append(f"- postflop_unresolved_after_total: {postflop.get('unresolved_after_total')}")
    lines.append("")
    lines.append("## Human Readout")
    lines.append(f"- Improvements vs known ranges: {takeaways.get('improvements_vs_known_ranges')}")
    lines.append(f"- Where inference helps: {takeaways.get('where_inference_helps')}")
    lines.append(f"- Still breaking hand types: {takeaways.get('still_breaking_hand_types')}")
    lines.append(f"- Main blocker: {takeaways.get('main_blocker_after_full_run')}")
    lines.append("")
    lines.append("## Top Blockers")
    for row in list(quality.get("top_recurring_blocker_reason_codes") or []):
        lines.append(f"- `{row.get('code')}`: {row.get('count')} ({', '.join(list(row.get('sources') or []))})")
    return "\n".join(lines).strip() + "\n"

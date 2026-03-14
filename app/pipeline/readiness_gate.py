from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.pipeline.hand_quality import HIGH_TIER, MEDIUM_TIER, REJECT_TIER, annotate_hand_quality


READY_FOR_FULL_RUN = "ready_for_full_run"
READY_WITH_KNOWN_RISKS = "ready_with_known_risks"
NOT_READY = "not_ready"


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _resolve_path(text: str, *, run_dir: Path) -> Optional[Path]:
    raw = str(text or "").strip()
    if not raw:
        return None
    direct = Path(raw)
    if direct.exists():
        return direct
    local = run_dir / raw
    if local.exists():
        return local
    cwd_resolved = Path.cwd() / raw
    if cwd_resolved.exists():
        return cwd_resolved
    return None


def _extract_range_duration_sec(chunk_manifest: Mapping[str, Any]) -> Optional[float]:
    range_sec = list(chunk_manifest.get("range_sec") or [])
    if len(range_sec) == 2:
        start = _safe_float(range_sec[0])
        end = _safe_float(range_sec[1])
        if start is not None and end is not None and end > start:
            return float(end - start)
    start = _safe_float(chunk_manifest.get("start_sec"))
    end = _safe_float(chunk_manifest.get("end_sec"))
    if start is not None and end is not None and end > start:
        return float(end - start)
    return None


def load_run_artifacts(run_dir: Path) -> Dict[str, Any]:
    merged_live = _load_json(run_dir / "merged_live_eval_report.json") or _load_json(run_dir / "live_eval_report.json") or {}
    merged_canonical = _load_json(run_dir / "merged_canonical.json") or _load_json(run_dir / "canonical.json") or {}
    chunk_manifest = _load_json(run_dir / "chunk_manifest.json") or {}
    timing_summary = _load_json(run_dir / "timing_summary.json") or {}

    chunk_live_reports: List[Dict[str, Any]] = []
    for chunk in list(chunk_manifest.get("chunk_manifests") or []):
        if not isinstance(chunk, dict):
            continue
        artifacts = dict(chunk.get("artifacts") or {})
        path = _resolve_path(str(artifacts.get("live_eval_report_json") or ""), run_dir=run_dir)
        if path is None:
            continue
        payload = _load_json(path)
        if isinstance(payload, dict):
            chunk_live_reports.append(payload)

    return {
        "run_dir": str(run_dir),
        "merged_live_eval": dict(merged_live),
        "merged_canonical": dict(merged_canonical),
        "chunk_manifest": dict(chunk_manifest),
        "timing_summary": dict(timing_summary),
        "chunk_live_reports": chunk_live_reports,
    }


def _extract_preflop_disabled_count(
    *,
    summary_metrics: Mapping[str, Any],
    preflop_validation: Mapping[str, Any],
    summary_key: str,
    reason_key: str,
) -> Optional[int]:
    summary_value = _safe_int(summary_metrics.get(summary_key))
    if summary_value is not None:
        return int(summary_value)
    disabled_reason_counts = dict(preflop_validation.get("disabled_reason_counts") or {})
    reason_value = _safe_int(disabled_reason_counts.get(reason_key))
    if reason_value is not None:
        return int(reason_value)
    return None


def _normalized_reason_set(payload: Any) -> Set[str]:
    out: Set[str] = set()
    for value in list(payload or []):
        reason = str(value or "").strip()
        if reason:
            out.add(reason)
    return out


def _ensure_quality_rows(per_hand_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = [dict(row or {}) for row in list(per_hand_rows or []) if isinstance(row, Mapping)]
    if not rows:
        return []
    has_quality = all(("hand_quality_class" in row and "hand_quality_tier" in row) for row in rows)
    if has_quality:
        return rows
    return annotate_hand_quality(rows)


def _mean_or_none(values: Iterable[float]) -> Optional[float]:
    clean = [float(v) for v in values]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _sum_chunk_timing(
    chunk_manifest: Mapping[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[int]]:
    chunk_rows = [row for row in list(chunk_manifest.get("chunk_manifests") or []) if isinstance(row, dict)]
    if not chunk_rows:
        return None, None, None, None

    parse_sec_total = 0.0
    extract_sec_total = 0.0
    total_sec_total = 0.0
    frames_total = 0
    found_parse = False
    found_extract = False
    found_total = False
    found_frames = False

    for row in chunk_rows:
        timing = dict(row.get("timing") or {})
        parse_sec = _safe_float(timing.get("parse_sec"))
        extract_sec = _safe_float(timing.get("extract_sec"))
        total_sec = _safe_float(timing.get("total_sec"))
        frames = _safe_int(row.get("frames_processed"))

        if parse_sec is not None:
            parse_sec_total += float(parse_sec)
            found_parse = True
        if extract_sec is not None:
            extract_sec_total += float(extract_sec)
            found_extract = True
        if total_sec is not None:
            total_sec_total += float(total_sec)
            found_total = True
        if frames is not None:
            frames_total += int(frames)
            found_frames = True

    return (
        float(parse_sec_total) if found_parse else None,
        float(extract_sec_total) if found_extract else None,
        float(total_sec_total) if found_total else None,
        int(frames_total) if found_frames else None,
    )


def extract_readiness_metrics(artifacts: Mapping[str, Any]) -> Dict[str, Any]:
    merged_live = dict(artifacts.get("merged_live_eval") or {})
    chunk_manifest = dict(artifacts.get("chunk_manifest") or {})
    timing_summary = dict(artifacts.get("timing_summary") or {})

    summary_metrics = dict(merged_live.get("summary_metrics") or {})
    legacy_sections = dict(merged_live.get("legacy_report_sections") or {})
    preflop_validation = dict(legacy_sections.get("preflop_inference_validation") or {})
    action_assembly = dict(legacy_sections.get("action_assembly") or {})
    merge_metadata = dict(merged_live.get("merge_metadata") or {})

    range_duration_sec = _extract_range_duration_sec(chunk_manifest)
    wall_clock_elapsed_sec = _safe_float(timing_summary.get("wall_clock_elapsed_sec"))
    if wall_clock_elapsed_sec is None:
        wall_clock_elapsed_sec = _safe_float(chunk_manifest.get("wall_clock_elapsed_sec"))
    wall_sec_per_video_sec = None
    if wall_clock_elapsed_sec is not None and range_duration_sec is not None and range_duration_sec > 0:
        wall_sec_per_video_sec = float(wall_clock_elapsed_sec) / float(range_duration_sec)

    parse_sec_total, extract_sec_total, chunk_total_sec, frames_total = _sum_chunk_timing(chunk_manifest)
    parse_sec_per_frame = None
    extract_sec_per_frame = None
    if frames_total and frames_total > 0:
        if parse_sec_total is not None:
            parse_sec_per_frame = float(parse_sec_total) / float(frames_total)
        if extract_sec_total is not None:
            extract_sec_per_frame = float(extract_sec_total) / float(frames_total)
    parse_share = None
    if parse_sec_total is not None and chunk_total_sec is not None and chunk_total_sec > 0:
        parse_share = float(parse_sec_total) / float(chunk_total_sec)
    parse_to_extract_ratio = None
    if parse_sec_per_frame is not None and extract_sec_per_frame is not None and extract_sec_per_frame > 0:
        parse_to_extract_ratio = float(parse_sec_per_frame) / float(extract_sec_per_frame)

    derived_events_count = _safe_int(summary_metrics.get("inference_derived_events_count"))
    if derived_events_count is None:
        derived_events_count = _safe_int(action_assembly.get("inferred_events_count"))
    derived_forced_events_count = _safe_int(summary_metrics.get("inference_derived_forced_events_count"))
    if derived_forced_events_count is None:
        derived_forced_events_count = _safe_int(action_assembly.get("inferred_forced_bets_count"))

    primary_hands_count = _safe_int(merged_live.get("primary_hands_count"))
    assembled_hands_count = _safe_int(merged_live.get("assembled_hands_count"))
    primary_ratio = None
    if assembled_hands_count is not None and assembled_hands_count > 0 and primary_hands_count is not None:
        primary_ratio = float(primary_hands_count) / float(assembled_hands_count)

    unresolved_actor_hands = _safe_int(summary_metrics.get("hands_with_unresolved_actor_count"))
    unresolved_actor_ratio = None
    if assembled_hands_count is not None and assembled_hands_count > 0 and unresolved_actor_hands is not None:
        unresolved_actor_ratio = float(unresolved_actor_hands) / float(assembled_hands_count)

    bb_unknown_count = _extract_preflop_disabled_count(
        summary_metrics=summary_metrics,
        preflop_validation=preflop_validation,
        summary_key="preflop_disabled_bb_seat_unknown_count",
        reason_key="bb_seat_unknown",
    )
    sb_unknown_count = _extract_preflop_disabled_count(
        summary_metrics=summary_metrics,
        preflop_validation=preflop_validation,
        summary_key="preflop_disabled_sb_seat_unknown_count",
        reason_key="sb_seat_unknown",
    )
    preflop_actor_missing_count = _extract_preflop_disabled_count(
        summary_metrics=summary_metrics,
        preflop_validation=preflop_validation,
        summary_key="preflop_disabled_preflop_actor_seat_missing_count",
        reason_key="preflop_actor_seat_missing",
    )

    per_hand_rows = _ensure_quality_rows(
        [dict(row) for row in list(merged_live.get("per_hand_report") or []) if isinstance(row, Mapping)]
    )
    primary_rows = [row for row in per_hand_rows if not bool(row.get("excluded_from_primary_count"))]
    excluded_rows = [row for row in per_hand_rows if bool(row.get("excluded_from_primary_count"))]

    def _count_reason_hands(rows: Sequence[Mapping[str, Any]], reason_code: str) -> Tuple[Optional[int], Optional[float]]:
        if not rows:
            return 0, None
        payload_rows = 0
        flagged = 0
        for row in rows:
            payload = row.get("preflop_inference_disabled_reasons")
            if not isinstance(payload, list):
                continue
            payload_rows += 1
            if reason_code in _normalized_reason_set(payload):
                flagged += 1
        if payload_rows <= 0:
            return None, 0.0
        return int(flagged), float(payload_rows) / float(len(rows))

    def _row_derived_events(row: Mapping[str, Any]) -> int:
        value = _safe_int(row.get("inference_derived_events_count"))
        if value is None:
            value = _safe_int(row.get("inferred_events_count"))
        return int(value or 0)

    def _row_derived_forced_events(row: Mapping[str, Any]) -> int:
        value = _safe_int(row.get("inference_derived_forced_events_count"))
        if value is None:
            value = _safe_int(row.get("forced_bets_count"))
        return int(value or 0)

    primary_derived_events_count = int(sum(_row_derived_events(row) for row in primary_rows))
    excluded_derived_events_count = int(sum(_row_derived_events(row) for row in excluded_rows))
    primary_derived_forced_events_count = int(sum(_row_derived_forced_events(row) for row in primary_rows))
    excluded_derived_forced_events_count = int(sum(_row_derived_forced_events(row) for row in excluded_rows))

    primary_hands_with_inference_evidence_count = int(
        sum(
            1
            for row in primary_rows
            if _row_derived_events(row) > 0
            or _row_derived_forced_events(row) > 0
            or bool(row.get("inference_table_anchor_used"))
        )
    )
    excluded_hands_with_inference_evidence_count = int(
        sum(
            1
            for row in excluded_rows
            if _row_derived_events(row) > 0
            or _row_derived_forced_events(row) > 0
            or bool(row.get("inference_table_anchor_used"))
        )
    )

    primary_reject_count = int(sum(1 for row in primary_rows if str(row.get("hand_quality_tier") or "") == REJECT_TIER))
    excluded_reject_count = int(sum(1 for row in excluded_rows if str(row.get("hand_quality_tier") or "") == REJECT_TIER))
    primary_medium_or_better_count = int(
        sum(1 for row in primary_rows if str(row.get("hand_quality_tier") or "") in {HIGH_TIER, MEDIUM_TIER})
    )
    primary_non_reject_count = int(sum(1 for row in primary_rows if str(row.get("hand_quality_tier") or "") != REJECT_TIER))
    primary_structural_violations_count = int(
        sum(1 for row in primary_rows if (_safe_int(row.get("structural_violations_count")) or 0) > 0)
    )
    excluded_structural_violations_count = int(
        sum(1 for row in excluded_rows if (_safe_int(row.get("structural_violations_count")) or 0) > 0)
    )
    primary_quality_score_mean = _mean_or_none(
        [float(_safe_int(row.get("hand_quality_score")) or 0) for row in primary_rows]
    )

    primary_non_reject_ratio = None
    if primary_rows:
        primary_non_reject_ratio = float(primary_non_reject_count) / float(len(primary_rows))
    primary_medium_or_better_ratio = None
    if primary_rows:
        primary_medium_or_better_ratio = float(primary_medium_or_better_count) / float(len(primary_rows))

    primary_bb_reason_count, primary_preflop_reason_coverage_ratio = _count_reason_hands(primary_rows, "bb_seat_unknown")
    primary_sb_reason_count, _ = _count_reason_hands(primary_rows, "sb_seat_unknown")
    primary_preflop_missing_reason_count, _ = _count_reason_hands(primary_rows, "preflop_actor_seat_missing")

    primary_inference_derived_field_coverage_ratio = None
    if primary_rows:
        with_derived_field = int(sum(1 for row in primary_rows if _safe_int(row.get("inference_derived_events_count")) is not None))
        primary_inference_derived_field_coverage_ratio = float(with_derived_field) / float(len(primary_rows))

    excluded_hands_count = int(len(excluded_rows))
    fragment_hands_count = int(
        sum(
            1
            for row in per_hand_rows
            if bool(row.get("excluded_from_primary_count"))
            or bool(row.get("range_edge_trailing_partial"))
            or bool(row.get("range_edge_leading_partial"))
        )
    )

    return {
        "range_duration_sec": range_duration_sec,
        "wall_clock_elapsed_sec": wall_clock_elapsed_sec,
        "wall_sec_per_video_sec": wall_sec_per_video_sec,
        "chunk_parse_sec_total": parse_sec_total,
        "chunk_extract_sec_total": extract_sec_total,
        "chunk_total_sec_sum": chunk_total_sec,
        "frames_processed_total": frames_total,
        "parse_sec_per_frame": parse_sec_per_frame,
        "extract_sec_per_frame": extract_sec_per_frame,
        "parse_share": parse_share,
        "parse_to_extract_ratio": parse_to_extract_ratio,
        "assembled_hands_count": assembled_hands_count,
        "primary_hands_count": primary_hands_count,
        "primary_hands_ratio": primary_ratio,
        "hands_with_unresolved_actor_count": unresolved_actor_hands,
        "hands_with_unresolved_actor_ratio": unresolved_actor_ratio,
        "hands_with_structural_violations_count": _safe_int(summary_metrics.get("hands_with_structural_violations_count")),
        "bb_seat_unknown_count": bb_unknown_count,
        "sb_seat_unknown_count": sb_unknown_count,
        "preflop_actor_seat_missing_count": preflop_actor_missing_count,
        "derived_events_count": derived_events_count,
        "derived_forced_events_count": derived_forced_events_count,
        "inference_table_anchor_used_hands_count": _safe_int(summary_metrics.get("inference_table_anchor_used_hands_count")),
        "inference_table_anchor_conflict_events_total": _safe_int(summary_metrics.get("inference_table_anchor_conflict_events_total")),
        "chunk_inference_bridge_rows_total": _safe_int(merge_metadata.get("chunk_inference_bridge_rows_total")),
        "merged_hands_with_bridge": _safe_int(merge_metadata.get("merged_hands_with_bridge")),
        "merged_hands_with_bridge_conflicts": _safe_int(merge_metadata.get("merged_hands_with_bridge_conflicts")),
        "forced_anchors_injected": _safe_int(merge_metadata.get("forced_anchors_injected")),
        "per_hand_rows_count": int(len(per_hand_rows)),
        "excluded_hands_count": excluded_hands_count,
        "fragment_hands_count": fragment_hands_count,
        "primary_reject_hands_count": primary_reject_count,
        "primary_non_reject_hands_count": primary_non_reject_count,
        "primary_medium_or_better_hands_count": primary_medium_or_better_count,
        "excluded_reject_hands_count": excluded_reject_count,
        "primary_non_reject_ratio": primary_non_reject_ratio,
        "primary_medium_or_better_ratio": primary_medium_or_better_ratio,
        "primary_quality_score_mean": primary_quality_score_mean,
        "primary_hands_with_structural_violations_count": primary_structural_violations_count,
        "excluded_hands_with_structural_violations_count": excluded_structural_violations_count,
        "primary_derived_events_count": primary_derived_events_count,
        "excluded_derived_events_count": excluded_derived_events_count,
        "primary_derived_forced_events_count": primary_derived_forced_events_count,
        "excluded_derived_forced_events_count": excluded_derived_forced_events_count,
        "primary_hands_with_inference_evidence_count": primary_hands_with_inference_evidence_count,
        "excluded_hands_with_inference_evidence_count": excluded_hands_with_inference_evidence_count,
        "primary_bb_seat_unknown_count": primary_bb_reason_count,
        "primary_sb_seat_unknown_count": primary_sb_reason_count,
        "primary_preflop_actor_seat_missing_count": primary_preflop_missing_reason_count,
        "primary_preflop_reason_coverage_ratio": primary_preflop_reason_coverage_ratio,
        "primary_inference_derived_field_coverage_ratio": primary_inference_derived_field_coverage_ratio,
    }


def _aggregate_numeric(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"min": None, "max": None, "median": None, "mean": None}
    return {
        "min": float(min(clean)),
        "max": float(max(clean)),
        "median": float(median(clean)),
        "mean": float(sum(clean) / len(clean)),
    }


def aggregate_baseline_metrics(metric_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    keys = sorted({key for row in metric_rows for key in row.keys()})
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for key in keys:
        values: List[Optional[float]] = []
        for row in metric_rows:
            value = row.get(key)
            parsed = _safe_float(value)
            values.append(parsed)
        out[key] = _aggregate_numeric(values)
    return out


def _make_check(
    *,
    code: str,
    status: str,
    severity: str,
    message: str,
    current: Optional[float] = None,
    baseline: Optional[float] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "code": code,
        "status": status,
        "severity": severity,
        "message": message,
        "current": current,
        "baseline": baseline,
        "details": dict(details or {}),
    }


def _runtime_slowdown_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    warn_ratio_threshold = 1.30
    fail_ratio_threshold = 1.65
    candidate_speed = _safe_float(candidate.get("wall_sec_per_video_sec"))
    candidate_parse = _safe_float(candidate.get("parse_sec_per_frame"))
    baseline_speed = _safe_float((baseline_stats.get("wall_sec_per_video_sec") or {}).get("median"))
    baseline_parse = _safe_float((baseline_stats.get("parse_sec_per_frame") or {}).get("median"))

    if candidate_speed is None or baseline_speed is None:
        return _make_check(
            code="runtime_pathological_slowdown",
            status="unknown",
            severity="risk",
            message="Cannot verify runtime slowdown because baseline or candidate throughput metric is missing.",
            details={
                "candidate_wall_sec_per_video_sec": candidate_speed,
                "baseline_wall_sec_per_video_sec": baseline_speed,
                "warn_ratio_threshold": warn_ratio_threshold,
                "fail_ratio_threshold": fail_ratio_threshold,
            },
        )

    speed_ratio = float(candidate_speed) / max(1e-9, float(baseline_speed))
    parse_ratio = None
    if candidate_parse is not None and baseline_parse is not None and baseline_parse > 0:
        parse_ratio = float(candidate_parse) / float(baseline_parse)

    ratio_max = speed_ratio if parse_ratio is None else max(speed_ratio, parse_ratio)
    if ratio_max >= fail_ratio_threshold:
        return _make_check(
            code="runtime_pathological_slowdown",
            status="fail",
            severity="blocker",
            message="Runtime regressed into pathological slowdown relative to known-good runs.",
            current=float(candidate_speed),
            baseline=float(baseline_speed),
            details={
                "speed_ratio": speed_ratio,
                "parse_ratio": parse_ratio,
                "warn_ratio_threshold": warn_ratio_threshold,
                "fail_ratio_threshold": fail_ratio_threshold,
            },
        )
    if ratio_max >= warn_ratio_threshold:
        return _make_check(
            code="runtime_pathological_slowdown",
            status="warn",
            severity="risk",
            message="Runtime is slower than known-good runs and may indicate regression risk.",
            current=float(candidate_speed),
            baseline=float(baseline_speed),
            details={
                "speed_ratio": speed_ratio,
                "parse_ratio": parse_ratio,
                "warn_ratio_threshold": warn_ratio_threshold,
                "fail_ratio_threshold": fail_ratio_threshold,
            },
        )
    return _make_check(
        code="runtime_pathological_slowdown",
        status="pass",
        severity="ok",
        message="Runtime throughput is within expected range.",
        current=float(candidate_speed),
        baseline=float(baseline_speed),
        details={
            "speed_ratio": speed_ratio,
            "parse_ratio": parse_ratio,
            "warn_ratio_threshold": warn_ratio_threshold,
            "fail_ratio_threshold": fail_ratio_threshold,
        },
    )


def _heavy_path_proxy_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    warn_share_delta_threshold = 0.06
    warn_ratio_multiplier_threshold = 1.25
    fail_share_delta_threshold = 0.12
    fail_ratio_multiplier_threshold = 1.50

    candidate_share = _safe_float(candidate.get("parse_share"))
    candidate_ratio = _safe_float(candidate.get("parse_to_extract_ratio"))
    baseline_share = _safe_float((baseline_stats.get("parse_share") or {}).get("median"))
    baseline_ratio = _safe_float((baseline_stats.get("parse_to_extract_ratio") or {}).get("median"))

    if candidate_share is None or baseline_share is None or candidate_ratio is None or baseline_ratio is None:
        return _make_check(
            code="heavy_path_activation_bad_pattern_proxy",
            status="unknown",
            severity="risk",
            message="Cannot fully verify heavy-path activation pattern; using proxy metrics is inconclusive.",
            details={
                "candidate_parse_share": candidate_share,
                "baseline_parse_share": baseline_share,
                "candidate_parse_to_extract_ratio": candidate_ratio,
                "baseline_parse_to_extract_ratio": baseline_ratio,
                "warn_share_delta_threshold": warn_share_delta_threshold,
                "warn_ratio_multiplier_threshold": warn_ratio_multiplier_threshold,
                "fail_share_delta_threshold": fail_share_delta_threshold,
                "fail_ratio_multiplier_threshold": fail_ratio_multiplier_threshold,
            },
        )

    share_delta = float(candidate_share) - float(baseline_share)
    ratio_multiplier = float(candidate_ratio) / max(1e-9, float(baseline_ratio))
    if share_delta >= fail_share_delta_threshold and ratio_multiplier >= fail_ratio_multiplier_threshold:
        return _make_check(
            code="heavy_path_activation_bad_pattern_proxy",
            status="fail",
            severity="blocker",
            message="Heavy-path proxy indicates return to bad activation pattern.",
            current=float(candidate_ratio),
            baseline=float(baseline_ratio),
            details={
                "share_delta": share_delta,
                "ratio_multiplier": ratio_multiplier,
                "warn_share_delta_threshold": warn_share_delta_threshold,
                "warn_ratio_multiplier_threshold": warn_ratio_multiplier_threshold,
                "fail_share_delta_threshold": fail_share_delta_threshold,
                "fail_ratio_multiplier_threshold": fail_ratio_multiplier_threshold,
            },
        )
    if share_delta >= warn_share_delta_threshold or ratio_multiplier >= warn_ratio_multiplier_threshold:
        return _make_check(
            code="heavy_path_activation_bad_pattern_proxy",
            status="warn",
            severity="risk",
            message="Heavy-path proxy moved toward a worse pattern compared to baseline.",
            current=float(candidate_ratio),
            baseline=float(baseline_ratio),
            details={
                "share_delta": share_delta,
                "ratio_multiplier": ratio_multiplier,
                "warn_share_delta_threshold": warn_share_delta_threshold,
                "warn_ratio_multiplier_threshold": warn_ratio_multiplier_threshold,
                "fail_share_delta_threshold": fail_share_delta_threshold,
                "fail_ratio_multiplier_threshold": fail_ratio_multiplier_threshold,
            },
        )
    return _make_check(
        code="heavy_path_activation_bad_pattern_proxy",
        status="pass",
        severity="ok",
        message="Heavy-path proxy remains within baseline envelope.",
        current=float(candidate_ratio),
        baseline=float(baseline_ratio),
        details={
            "share_delta": share_delta,
            "ratio_multiplier": ratio_multiplier,
            "warn_share_delta_threshold": warn_share_delta_threshold,
            "warn_ratio_multiplier_threshold": warn_ratio_multiplier_threshold,
            "fail_share_delta_threshold": fail_share_delta_threshold,
            "fail_ratio_multiplier_threshold": fail_ratio_multiplier_threshold,
        },
    )


def _bridge_state_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    strong_drop_ratio_threshold = 0.35
    conflict_spike_delta_threshold = 2.0
    signals = [
        ("chunk_inference_bridge_rows_total", "bridge_rows"),
        ("merged_hands_with_bridge", "hands_with_bridge"),
        ("inference_table_anchor_used_hands_count", "anchor_used_hands"),
        ("forced_anchors_injected", "forced_anchors_injected"),
    ]

    failing: List[str] = []
    warnings: List[str] = []
    unknowns: List[str] = []

    for key, label in signals:
        baseline_max = _safe_float((baseline_stats.get(key) or {}).get("max"))
        candidate_value = _safe_float(candidate.get(key))
        if baseline_max is None:
            continue
        if baseline_max > 0 and candidate_value is None:
            unknowns.append(f"{label}:missing")
            continue
        if baseline_max > 0 and candidate_value is not None and candidate_value <= 0:
            failing.append(f"{label}:collapsed_to_zero")
            continue
        baseline_median = _safe_float((baseline_stats.get(key) or {}).get("median"))
        if baseline_median is not None and baseline_median > 0 and candidate_value is not None:
            ratio = float(candidate_value) / float(baseline_median)
            if ratio < strong_drop_ratio_threshold:
                warnings.append(f"{label}:strong_drop")

    conflict_candidate = _safe_float(candidate.get("merged_hands_with_bridge_conflicts")) or 0.0
    conflict_baseline_max = _safe_float((baseline_stats.get("merged_hands_with_bridge_conflicts") or {}).get("max")) or 0.0
    if conflict_candidate > (conflict_baseline_max + conflict_spike_delta_threshold):
        warnings.append("bridge_conflicts:spike")

    if failing:
        return _make_check(
            code="merged_bridge_state_transfer_degradation",
            status="fail",
            severity="blocker",
            message="Merged bridge/state transfer regressed against known-good baselines.",
            details={
                "failing_signals": failing,
                "warnings": warnings,
                "unknowns": unknowns,
                "strong_drop_ratio_threshold": strong_drop_ratio_threshold,
                "conflict_spike_delta_threshold": conflict_spike_delta_threshold,
            },
        )
    if warnings:
        return _make_check(
            code="merged_bridge_state_transfer_degradation",
            status="warn",
            severity="risk",
            message="Merged bridge/state transfer shows degradation signals.",
            details={
                "warnings": warnings,
                "unknowns": unknowns,
                "strong_drop_ratio_threshold": strong_drop_ratio_threshold,
                "conflict_spike_delta_threshold": conflict_spike_delta_threshold,
            },
        )
    if unknowns:
        return _make_check(
            code="merged_bridge_state_transfer_degradation",
            status="unknown",
            severity="risk",
            message="Merged bridge/state transfer cannot be fully verified due to missing metrics.",
            details={
                "unknowns": unknowns,
                "strong_drop_ratio_threshold": strong_drop_ratio_threshold,
                "conflict_spike_delta_threshold": conflict_spike_delta_threshold,
            },
        )
    return _make_check(
        code="merged_bridge_state_transfer_degradation",
        status="pass",
        severity="ok",
        message="Merged bridge/state transfer is consistent with known-good baselines.",
    )


def _preflop_actor_missing_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    coverage = _safe_float(candidate.get("primary_preflop_reason_coverage_ratio"))
    primary_candidate_value = _safe_float(candidate.get("primary_preflop_actor_seat_missing_count"))
    primary_baseline_min = _safe_float((baseline_stats.get("primary_preflop_actor_seat_missing_count") or {}).get("min"))
    primary_baseline_max = _safe_float((baseline_stats.get("primary_preflop_actor_seat_missing_count") or {}).get("max"))
    primary_baseline_median = _safe_float((baseline_stats.get("primary_preflop_actor_seat_missing_count") or {}).get("median"))

    metric_scope = "aggregate"
    candidate_value = _safe_float(candidate.get("preflop_actor_seat_missing_count"))
    baseline_min = _safe_float((baseline_stats.get("preflop_actor_seat_missing_count") or {}).get("min"))
    baseline_max = _safe_float((baseline_stats.get("preflop_actor_seat_missing_count") or {}).get("max"))
    baseline_median = _safe_float((baseline_stats.get("preflop_actor_seat_missing_count") or {}).get("median"))

    if coverage is not None and coverage >= 0.75 and primary_candidate_value is not None and primary_baseline_max is not None:
        metric_scope = "primary_hand_scoped"
        candidate_value = primary_candidate_value
        baseline_min = primary_baseline_min
        baseline_max = primary_baseline_max
        baseline_median = primary_baseline_median

    if candidate_value is None or baseline_max is None:
        return _make_check(
            code="preflop_actor_seat_missing_regression",
            status="unknown",
            severity="risk",
            message="Cannot verify preflop_actor_seat_missing regression due to missing metrics.",
            details={
                "candidate": candidate_value,
                "baseline_max": baseline_max,
                "metric_scope": metric_scope,
                "primary_reason_coverage_ratio": coverage,
            },
        )

    if baseline_min == 0 and candidate_value > 0:
        if metric_scope == "aggregate" and (_safe_int(candidate.get("fragment_hands_count")) or 0) > 0:
            return _make_check(
                code="preflop_actor_seat_missing_regression",
                status="warn",
                severity="risk",
                message="preflop_actor_seat_missing regression detected in aggregate counters, but signal may be fragment-driven.",
                current=float(candidate_value),
                baseline=float(baseline_min),
                details={
                    "metric_scope": metric_scope,
                    "primary_reason_coverage_ratio": coverage,
                    "fragment_hands_count": _safe_int(candidate.get("fragment_hands_count")) or 0,
                    "reappeared_from_zero": True,
                },
            )
        return _make_check(
            code="preflop_actor_seat_missing_regression",
            status="fail",
            severity="blocker",
            message="preflop_actor_seat_missing reappeared where baseline had zero.",
            current=float(candidate_value),
            baseline=float(baseline_min),
            details={
                "metric_scope": metric_scope,
                "primary_reason_coverage_ratio": coverage,
                "reappeared_from_zero": True,
            },
        )

    threshold_warn = max(float(baseline_max) + 1.0, (float(baseline_median or baseline_max) * 1.5) + 1.0)
    threshold_fail = float(threshold_warn + 2.0)
    if candidate_value > threshold_warn:
        severity = "blocker" if candidate_value >= threshold_fail else "risk"
        status = "fail" if severity == "blocker" else "warn"
        return _make_check(
            code="preflop_actor_seat_missing_regression",
            status=status,
            severity=severity,
            message="preflop_actor_seat_missing increased materially versus baseline.",
            current=float(candidate_value),
            baseline=float(baseline_max),
            details={
                "threshold_warn": threshold_warn,
                "threshold_fail": threshold_fail,
                "metric_scope": metric_scope,
                "primary_reason_coverage_ratio": coverage,
            },
        )

    return _make_check(
        code="preflop_actor_seat_missing_regression",
        status="pass",
        severity="ok",
        message="preflop_actor_seat_missing has not regressed against baseline.",
        current=float(candidate_value),
        baseline=float(baseline_max),
        details={
            "threshold_warn": threshold_warn,
            "threshold_fail": threshold_fail,
            "metric_scope": metric_scope,
            "primary_reason_coverage_ratio": coverage,
        },
    )


def _derived_events_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    warn_ratio_threshold = 0.40
    metric_scope = "aggregate"
    candidate_value = _safe_float(candidate.get("derived_events_count"))
    baseline_max = _safe_float((baseline_stats.get("derived_events_count") or {}).get("max"))
    baseline_median = _safe_float((baseline_stats.get("derived_events_count") or {}).get("median"))

    primary_candidate_value = _safe_float(candidate.get("primary_derived_events_count"))
    primary_baseline_max = _safe_float((baseline_stats.get("primary_derived_events_count") or {}).get("max"))
    primary_baseline_median = _safe_float((baseline_stats.get("primary_derived_events_count") or {}).get("median"))
    per_hand_rows_count = _safe_int(candidate.get("per_hand_rows_count")) or 0
    if per_hand_rows_count > 0 and primary_candidate_value is not None and primary_baseline_max is not None:
        metric_scope = "primary_hand_scoped"
        candidate_value = primary_candidate_value
        baseline_max = primary_baseline_max
        baseline_median = primary_baseline_median

    if baseline_max is None:
        return _make_check(
            code="derived_events_usefulness_collapse",
            status="unknown",
            severity="risk",
            message="No baseline proof available for derived-events usefulness.",
            details={
                "candidate_derived_events_count": candidate_value,
                "warn_ratio_threshold": warn_ratio_threshold,
                "metric_scope": metric_scope,
            },
        )
    if candidate_value is None:
        return _make_check(
            code="derived_events_usefulness_collapse",
            status="unknown",
            severity="risk",
            message="Cannot verify derived-events usefulness because candidate metric is missing.",
            details={
                "baseline_max": baseline_max,
                "warn_ratio_threshold": warn_ratio_threshold,
                "metric_scope": metric_scope,
            },
        )

    if baseline_max > 0 and candidate_value <= 0:
        coverage = _safe_float(candidate.get("primary_inference_derived_field_coverage_ratio"))
        primary_non_reject_ratio = _safe_float(candidate.get("primary_non_reject_ratio")) or 0.0
        if (coverage is not None and coverage <= 0.0) or (
            metric_scope == "aggregate"
            and (_safe_int(candidate.get("fragment_hands_count")) or 0) > 0
            and primary_non_reject_ratio >= 0.5
        ):
            return _make_check(
                code="derived_events_usefulness_collapse",
                status="warn",
                severity="risk",
                message="derived-events signal collapsed in aggregate counters, but candidate inference telemetry is partial and may be fragment-biased.",
                current=float(candidate_value),
                baseline=float(baseline_max),
                details={
                    "warn_ratio_threshold": warn_ratio_threshold,
                    "metric_scope": metric_scope,
                    "primary_inference_coverage_ratio": coverage,
                    "primary_non_reject_ratio": primary_non_reject_ratio,
                },
            )
        return _make_check(
            code="derived_events_usefulness_collapse",
            status="fail",
            severity="blocker",
            message="derived_events_count collapsed to zero while baseline proved usefulness.",
            current=float(candidate_value),
            baseline=float(baseline_max),
            details={
                "warn_ratio_threshold": warn_ratio_threshold,
                "metric_scope": metric_scope,
            },
        )

    if baseline_median is not None and baseline_median > 0:
        ratio = float(candidate_value) / float(baseline_median)
        if ratio < warn_ratio_threshold:
            return _make_check(
                code="derived_events_usefulness_collapse",
                status="warn",
                severity="risk",
                message="derived_events_count dropped substantially versus baseline.",
                current=float(candidate_value),
                baseline=float(baseline_median),
                details={
                    "ratio": ratio,
                    "warn_ratio_threshold": warn_ratio_threshold,
                    "metric_scope": metric_scope,
                },
            )

    return _make_check(
        code="derived_events_usefulness_collapse",
        status="pass",
        severity="ok",
        message="derived_events_count is consistent with baseline usefulness expectations.",
        current=float(candidate_value),
        baseline=float(baseline_max),
        details={
            "warn_ratio_threshold": warn_ratio_threshold,
            "metric_scope": metric_scope,
        },
    )


def _forced_blocker_mass_degradation_check(
    *,
    candidate: Mapping[str, Any],
    baseline_stats: Mapping[str, Mapping[str, Optional[float]]],
) -> Dict[str, Any]:
    unknown_spike_delta_threshold = 2.0
    primary_ratio_drop_threshold = 0.35
    unresolved_ratio_increase_threshold = 0.30
    fails: List[str] = []
    warns: List[str] = []
    unknowns: List[str] = []
    primary_reason_coverage = _safe_float(candidate.get("primary_preflop_reason_coverage_ratio"))
    fragment_hands_count = _safe_int(candidate.get("fragment_hands_count")) or 0

    def compare_unknown_signal(metric_key: str, label: str) -> None:
        baseline_min = _safe_float((baseline_stats.get(metric_key) or {}).get("min"))
        baseline_max = _safe_float((baseline_stats.get(metric_key) or {}).get("max"))
        candidate_value = _safe_float(candidate.get(metric_key))

        if baseline_max is None and candidate_value is None:
            return
        if baseline_max is None:
            unknowns.append(f"{label}:baseline_missing")
            return
        if candidate_value is None:
            unknowns.append(f"{label}:candidate_missing")
            return
        if baseline_min == 0 and candidate_value > 0:
            if fragment_hands_count > 0 and (primary_reason_coverage is None or primary_reason_coverage < 0.75):
                warns.append(f"{label}:reappeared_from_zero_low_confidence")
            else:
                fails.append(f"{label}:reappeared_from_zero")
            return
        if candidate_value > (baseline_max + unknown_spike_delta_threshold):
            warns.append(f"{label}:spike")

    compare_unknown_signal("bb_seat_unknown_count", "bb_seat_unknown")
    compare_unknown_signal("sb_seat_unknown_count", "sb_seat_unknown")

    baseline_forced_max = _safe_float((baseline_stats.get("forced_anchors_injected") or {}).get("max"))
    candidate_forced = _safe_float(candidate.get("forced_anchors_injected"))
    baseline_derived_forced_max = _safe_float((baseline_stats.get("derived_forced_events_count") or {}).get("max"))
    candidate_derived_forced = _safe_float(candidate.get("derived_forced_events_count"))

    baseline_forced_proven = bool((baseline_forced_max or 0.0) > 0 or (baseline_derived_forced_max or 0.0) > 0)
    candidate_forced_any = bool((candidate_forced or 0.0) > 0 or (candidate_derived_forced or 0.0) > 0)
    if baseline_forced_proven and candidate_forced is None and candidate_derived_forced is None:
        unknowns.append("forced_anchors:missing")
    elif baseline_forced_proven and not candidate_forced_any:
        derived_field_coverage = _safe_float(candidate.get("primary_inference_derived_field_coverage_ratio"))
        primary_non_reject_ratio = _safe_float(candidate.get("primary_non_reject_ratio")) or 0.0
        if (
            fragment_hands_count > 0
            and primary_non_reject_ratio >= 0.5
            and (derived_field_coverage is not None and derived_field_coverage <= 0.0)
        ):
            warns.append("forced_anchors:lost_low_confidence")
        else:
            fails.append("forced_anchors:lost")

    baseline_primary_ratio = _safe_float((baseline_stats.get("primary_hands_ratio") or {}).get("median"))
    candidate_primary_ratio = _safe_float(candidate.get("primary_hands_ratio"))
    if baseline_primary_ratio is None or candidate_primary_ratio is None:
        unknowns.append("primary_hands_ratio:missing")
    elif candidate_primary_ratio < (baseline_primary_ratio - primary_ratio_drop_threshold):
        warns.append("primary_hands_ratio:drop")

    baseline_unresolved_ratio = _safe_float((baseline_stats.get("hands_with_unresolved_actor_ratio") or {}).get("median"))
    candidate_unresolved_ratio = _safe_float(candidate.get("hands_with_unresolved_actor_ratio"))
    if baseline_unresolved_ratio is None or candidate_unresolved_ratio is None:
        unknowns.append("unresolved_actor_ratio:missing")
    elif candidate_unresolved_ratio > (baseline_unresolved_ratio + unresolved_ratio_increase_threshold):
        warns.append("unresolved_actor_ratio:increase")

    if fails:
        return _make_check(
            code="forced_blocker_signals_mass_degradation",
            status="fail",
            severity="blocker",
            message="Forced/blocker signals show mass degradation against baseline.",
            details={
                "fails": fails,
                "warns": warns,
                "unknowns": unknowns,
                "unknown_spike_delta_threshold": unknown_spike_delta_threshold,
                "primary_ratio_drop_threshold": primary_ratio_drop_threshold,
                "unresolved_ratio_increase_threshold": unresolved_ratio_increase_threshold,
                "primary_preflop_reason_coverage_ratio": primary_reason_coverage,
                "fragment_hands_count": fragment_hands_count,
            },
        )
    if warns:
        return _make_check(
            code="forced_blocker_signals_mass_degradation",
            status="warn",
            severity="risk",
            message="Forced/blocker signals degraded relative to baseline.",
            details={
                "warns": warns,
                "unknowns": unknowns,
                "unknown_spike_delta_threshold": unknown_spike_delta_threshold,
                "primary_ratio_drop_threshold": primary_ratio_drop_threshold,
                "unresolved_ratio_increase_threshold": unresolved_ratio_increase_threshold,
                "primary_preflop_reason_coverage_ratio": primary_reason_coverage,
                "fragment_hands_count": fragment_hands_count,
            },
        )
    if unknowns:
        return _make_check(
            code="forced_blocker_signals_mass_degradation",
            status="unknown",
            severity="risk",
            message="Forced/blocker degradation check is partially inconclusive due to missing metrics.",
            details={
                "unknowns": unknowns,
                "unknown_spike_delta_threshold": unknown_spike_delta_threshold,
                "primary_ratio_drop_threshold": primary_ratio_drop_threshold,
                "unresolved_ratio_increase_threshold": unresolved_ratio_increase_threshold,
                "primary_preflop_reason_coverage_ratio": primary_reason_coverage,
                "fragment_hands_count": fragment_hands_count,
            },
        )
    return _make_check(
        code="forced_blocker_signals_mass_degradation",
        status="pass",
        severity="ok",
        message="No forced/blocker mass degradation detected.",
        details={
            "unknown_spike_delta_threshold": unknown_spike_delta_threshold,
            "primary_ratio_drop_threshold": primary_ratio_drop_threshold,
            "unresolved_ratio_increase_threshold": unresolved_ratio_increase_threshold,
            "primary_preflop_reason_coverage_ratio": primary_reason_coverage,
            "fragment_hands_count": fragment_hands_count,
        },
    )


_PRIMARY_WEIGHTED_RELIEF_CODES: Set[str] = {
    "merged_bridge_state_transfer_degradation",
    "preflop_actor_seat_missing_regression",
    "derived_events_usefulness_collapse",
    "forced_blocker_signals_mass_degradation",
}


def _apply_primary_weighted_relief(
    *,
    checks: Sequence[Mapping[str, Any]],
    candidate_metrics: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    primary_hands_count = _safe_int(candidate_metrics.get("primary_hands_count")) or 0
    primary_non_reject_hands_count = _safe_int(candidate_metrics.get("primary_non_reject_hands_count")) or 0
    primary_medium_or_better_hands_count = _safe_int(candidate_metrics.get("primary_medium_or_better_hands_count")) or 0
    primary_hands_with_structural_violations_count = _safe_int(
        candidate_metrics.get("primary_hands_with_structural_violations_count")
    ) or 0
    primary_hands_with_inference_evidence_count = _safe_int(
        candidate_metrics.get("primary_hands_with_inference_evidence_count")
    ) or 0
    excluded_hands_count = _safe_int(candidate_metrics.get("excluded_hands_count")) or 0
    excluded_reject_hands_count = _safe_int(candidate_metrics.get("excluded_reject_hands_count")) or 0

    if primary_hands_count <= 0 or excluded_hands_count <= 0 or excluded_reject_hands_count <= 0:
        return [dict(row) for row in checks], []

    primary_non_reject_ratio = float(primary_non_reject_hands_count) / float(max(1, primary_hands_count))
    primary_medium_or_better_ratio = float(primary_medium_or_better_hands_count) / float(max(1, primary_hands_count))

    strong_primary_quality = bool(
        primary_non_reject_ratio >= 0.5
        and (primary_medium_or_better_ratio >= 0.5 or primary_hands_with_structural_violations_count == 0)
    )
    primary_usefulness_or_stability = bool(
        primary_hands_with_inference_evidence_count > 0 or primary_hands_with_structural_violations_count == 0
    )
    runtime_blocker_present = any(
        str(row.get("code") or "") == "runtime_pathological_slowdown" and str(row.get("status") or "") == "fail"
        for row in checks
    )

    if not strong_primary_quality or not primary_usefulness_or_stability or runtime_blocker_present:
        return [dict(row) for row in checks], []

    adjusted_checks: List[Dict[str, Any]] = []
    adjustments: List[Dict[str, Any]] = []
    for row in checks:
        row_copy = dict(row or {})
        code = str(row_copy.get("code") or "")
        status = str(row_copy.get("status") or "")
        if status == "fail" and code in _PRIMARY_WEIGHTED_RELIEF_CODES:
            details = dict(row_copy.get("details") or {})
            details.update(
                {
                    "relief_rule": "primary_weighted_fragment_relief",
                    "primary_hands_count": primary_hands_count,
                    "primary_non_reject_ratio": primary_non_reject_ratio,
                    "primary_medium_or_better_ratio": primary_medium_or_better_ratio,
                    "primary_hands_with_structural_violations_count": primary_hands_with_structural_violations_count,
                    "primary_hands_with_inference_evidence_count": primary_hands_with_inference_evidence_count,
                    "excluded_hands_count": excluded_hands_count,
                    "excluded_reject_hands_count": excluded_reject_hands_count,
                }
            )
            row_copy["status"] = "warn"
            row_copy["severity"] = "risk"
            row_copy["message"] = (
                f"{str(row_copy.get('message') or '')} "
                "Downgraded to risk by primary-weighted relief because degradation is concentrated in excluded/fragment hands."
            ).strip()
            row_copy["details"] = details
            adjustments.append(
                {
                    "code": code,
                    "from_status": "fail",
                    "to_status": "warn",
                    "rule": "primary_weighted_fragment_relief",
                }
            )
        adjusted_checks.append(row_copy)

    return adjusted_checks, adjustments


def _derive_verdict(checks: Sequence[Mapping[str, Any]]) -> str:
    has_fail = any(str(row.get("status") or "") == "fail" for row in checks)
    has_risk = any(str(row.get("status") or "") in {"warn", "unknown"} for row in checks)
    if has_fail:
        return NOT_READY
    if has_risk:
        return READY_WITH_KNOWN_RISKS
    return READY_FOR_FULL_RUN


def evaluate_readiness(
    *,
    run_dir: Path,
    baseline_run_dirs: Sequence[Path] | None = None,
) -> Dict[str, Any]:
    baseline_dirs = [Path(path) for path in list(baseline_run_dirs or [])]
    candidate_artifacts = load_run_artifacts(Path(run_dir))
    candidate_metrics = extract_readiness_metrics(candidate_artifacts)

    baseline_artifacts: List[Dict[str, Any]] = [load_run_artifacts(path) for path in baseline_dirs]
    baseline_metrics_rows = [extract_readiness_metrics(payload) for payload in baseline_artifacts]
    baseline_stats = aggregate_baseline_metrics(baseline_metrics_rows)

    checks: List[Dict[str, Any]] = []
    checks.append(_runtime_slowdown_check(candidate=candidate_metrics, baseline_stats=baseline_stats))
    checks.append(_heavy_path_proxy_check(candidate=candidate_metrics, baseline_stats=baseline_stats))
    checks.append(_bridge_state_check(candidate=candidate_metrics, baseline_stats=baseline_stats))
    checks.append(_preflop_actor_missing_check(candidate=candidate_metrics, baseline_stats=baseline_stats))
    checks.append(_derived_events_check(candidate=candidate_metrics, baseline_stats=baseline_stats))
    checks.append(_forced_blocker_mass_degradation_check(candidate=candidate_metrics, baseline_stats=baseline_stats))

    raw_checks = [dict(row) for row in checks]
    checks, verdict_adjustments = _apply_primary_weighted_relief(checks=checks, candidate_metrics=candidate_metrics)

    verdict = _derive_verdict(checks)
    reasons = [row for row in checks if str(row.get("status") or "") in {"fail", "warn", "unknown"}]
    reason_codes = [str(row.get("code") or "") for row in reasons if str(row.get("code") or "")]

    return {
        "run_dir": str(Path(run_dir)),
        "baseline_run_dirs": [str(path) for path in baseline_dirs],
        "verdict": verdict,
        "reason_codes": reason_codes,
        "reasons": reasons,
        "raw_checks_before_primary_weighting": raw_checks,
        "verdict_adjustments": verdict_adjustments,
        "checks": checks,
        "candidate_metrics": candidate_metrics,
        "baseline_metrics_summary": baseline_stats,
        "aggregation_context": {
            "primary_hands_count": _safe_int(candidate_metrics.get("primary_hands_count")) or 0,
            "excluded_hands_count": _safe_int(candidate_metrics.get("excluded_hands_count")) or 0,
            "primary_non_reject_hands_count": _safe_int(candidate_metrics.get("primary_non_reject_hands_count")) or 0,
            "primary_medium_or_better_hands_count": _safe_int(candidate_metrics.get("primary_medium_or_better_hands_count")) or 0,
            "excluded_reject_hands_count": _safe_int(candidate_metrics.get("excluded_reject_hands_count")) or 0,
            "primary_hands_with_inference_evidence_count": _safe_int(
                candidate_metrics.get("primary_hands_with_inference_evidence_count")
            )
            or 0,
        },
        "artifacts": {
            "merged_live_eval_report_json": str(Path(run_dir) / "merged_live_eval_report.json"),
            "merged_canonical_json": str(Path(run_dir) / "merged_canonical.json"),
            "chunk_manifest_json": str(Path(run_dir) / "chunk_manifest.json"),
            "timing_summary_json": str(Path(run_dir) / "timing_summary.json"),
        },
    }


def render_readiness_markdown(payload: Mapping[str, Any]) -> str:
    verdict = str(payload.get("verdict") or "")
    lines: List[str] = []
    lines.append("# Readiness Gate Report")
    lines.append("")
    lines.append(f"- Verdict: `{verdict}`")
    lines.append(f"- Run dir: `{payload.get('run_dir')}`")
    baseline_dirs = list(payload.get("baseline_run_dirs") or [])
    lines.append(f"- Baselines: `{len(baseline_dirs)}`")
    if baseline_dirs:
        for row in baseline_dirs:
            lines.append(f"  - `{row}`")
    lines.append("")
    lines.append("## Checks")
    for check in list(payload.get("checks") or []):
        code = str(check.get("code") or "")
        status = str(check.get("status") or "")
        severity = str(check.get("severity") or "")
        message = str(check.get("message") or "")
        lines.append(f"- `{code}`: **{status}** ({severity}) - {message}")
        details = dict(check.get("details") or {})
        if details:
            detail_chunks = [f"{k}={v}" for k, v in sorted(details.items())]
            lines.append(f"  - details: {', '.join(detail_chunks)}")
    adjustments = list(payload.get("verdict_adjustments") or [])
    if adjustments:
        lines.append("")
        lines.append("## Verdict Adjustments")
        for row in adjustments:
            lines.append(
                f"- `{row.get('code')}`: {row.get('from_status')} -> {row.get('to_status')} "
                f"({row.get('rule')})"
            )
    lines.append("")
    lines.append("## Candidate Metrics")
    candidate_metrics = dict(payload.get("candidate_metrics") or {})
    for key in sorted(candidate_metrics.keys()):
        lines.append(f"- `{key}`: {candidate_metrics.get(key)}")
    return "\n".join(lines).strip() + "\n"

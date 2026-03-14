from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from app.pipeline.hand_quality import annotate_hand_quality, build_hand_quality_summary


def _safe_int(value: Any) -> int:
    try:
        if value is None:
            return 0
        return int(value)
    except Exception:
        return 0


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _event_actor(event: Mapping[str, Any]) -> str:
    return (
        str(event.get("nick_resolved") or "").strip()
        or str(event.get("nick_raw") or "").strip()
        or str(event.get("actor") or "").strip()
    )


def _events_by_hand_id(canonical_events: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, event in enumerate(list(canonical_events or [])):
        if not isinstance(event, dict):
            continue
        hand_id = str(event.get("hand_id") or "").strip()
        row = dict(event)
        row["_event_index"] = int(idx)
        if hand_id:
            out[hand_id].append(row)
    return out


def _events_for_hand_row(
    *,
    hand_row: Mapping[str, Any],
    canonical_events: Sequence[Mapping[str, Any]],
    events_by_hand_id: Mapping[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    hand_id = str(hand_row.get("hand_id") or "").strip()
    if hand_id and hand_id in events_by_hand_id:
        return list(events_by_hand_id.get(hand_id) or [])

    start_idx = _safe_int(((hand_row.get("hand_start_event") or {}) if isinstance(hand_row.get("hand_start_event"), dict) else {}).get("event_index"))
    end_idx = _safe_int(((hand_row.get("hand_end_event") or {}) if isinstance(hand_row.get("hand_end_event"), dict) else {}).get("event_index"))
    if end_idx <= 0:
        end_idx = start_idx
    if end_idx < start_idx:
        start_idx, end_idx = end_idx, start_idx
    out: List[Dict[str, Any]] = []
    for idx in range(max(0, start_idx), min(len(canonical_events), end_idx + 1)):
        event = canonical_events[idx]
        if isinstance(event, dict):
            row = dict(event)
            row["_event_index"] = int(idx)
            out.append(row)
    return out


def _ensure_quality_rows(per_hand_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = [dict(row or {}) for row in list(per_hand_rows or [])]
    has_quality = bool(rows) and all("hand_quality_class" in row for row in rows)
    if has_quality:
        return rows
    return annotate_hand_quality(rows)


def _short_players_summary(events: Sequence[Mapping[str, Any]]) -> str:
    ordered_players: List[str] = []
    seen = set()
    for event in list(events or []):
        player = _event_actor(event)
        if not player or player in seen:
            continue
        seen.add(player)
        ordered_players.append(player)
    if not ordered_players:
        return "players: unknown"
    preview = ", ".join(ordered_players[:5])
    if len(ordered_players) > 5:
        preview += ", ..."
    return f"players: {len(ordered_players)} [{preview}]"


def _short_forced_summary(hand_row: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> str:
    forced_types = {"posts_ante", "posts_small_blind", "posts_big_blind"}
    forced_event_count = sum(1 for event in list(events or []) if str(event.get("event_type") or "").strip().lower() in forced_types)
    forced_count = _safe_int(hand_row.get("forced_bets_count"))
    derived_forced_count = _safe_int(hand_row.get("inference_derived_forced_events_count"))
    return f"forced: confirmed={forced_count} stream={forced_event_count} derived={derived_forced_count}"


def _short_preflop_summary(hand_row: Mapping[str, Any]) -> str:
    preflop_count = _safe_int(hand_row.get("preflop_events_count"))
    disabled_reasons = [str(v) for v in list(hand_row.get("preflop_inference_disabled_reasons") or []) if str(v)]
    if disabled_reasons:
        return f"preflop: events={preflop_count}, disabled={', '.join(sorted(set(disabled_reasons)))}"
    return f"preflop: events={preflop_count}, disabled=none"


def _short_postflop_summary(hand_row: Mapping[str, Any]) -> str:
    flop_count = _safe_int(hand_row.get("flop_events_count"))
    turn_count = _safe_int(hand_row.get("turn_events_count"))
    river_count = _safe_int(hand_row.get("river_events_count"))
    unresolved_actor_count = _safe_int(hand_row.get("unresolved_actor_count"))
    unresolved_postflop = bool((flop_count + turn_count + river_count) > 0 and unresolved_actor_count > 0)
    return (
        f"postflop: flop={flop_count}, turn={turn_count}, river={river_count}, "
        f"unresolved_postflop_actor={'yes' if unresolved_postflop else 'no'}"
    )


def _where_inference_helped(hand_row: Mapping[str, Any]) -> str:
    parts: List[str] = []
    if _safe_int(hand_row.get("inferred_events_count")) > 0:
        parts.append(f"inferred_events={_safe_int(hand_row.get('inferred_events_count'))}")
    if _safe_int(hand_row.get("inference_derived_events_count")) > 0:
        parts.append(f"derived_events={_safe_int(hand_row.get('inference_derived_events_count'))}")
    if _safe_int(hand_row.get("unknown_resolved_by_exclusion_count")) > 0:
        parts.append(f"resolved_by_exclusion={_safe_int(hand_row.get('unknown_resolved_by_exclusion_count'))}")
    if bool(hand_row.get("inference_table_anchor_used")):
        parts.append("table_anchor_used=true")
    if not parts:
        return "none"
    return ", ".join(parts)


def _what_remains_unresolved(hand_row: Mapping[str, Any]) -> str:
    parts: List[str] = []
    if _safe_int(hand_row.get("unresolved_actor_count")) > 0:
        parts.append(f"unresolved_actor={_safe_int(hand_row.get('unresolved_actor_count'))}")
        unknown_severity = str(hand_row.get("unknown_actor_severity") or "").strip().lower()
        if unknown_severity and unknown_severity != "none":
            parts.append(f"unknown_actor_severity={unknown_severity}")
        reason_codes = [str(code) for code in dict(hand_row.get("unknown_actor_reason_code_counts") or {}).keys() if str(code).strip()]
        if reason_codes:
            parts.append(f"unknown_actor_reasons={', '.join(sorted(set(reason_codes)))}")
    if _safe_int(hand_row.get("unresolved_amount_count")) > 0:
        parts.append(f"unresolved_amount={_safe_int(hand_row.get('unresolved_amount_count'))}")
    if _safe_int(hand_row.get("structural_violations_count")) > 0:
        codes = [str(v) for v in list(hand_row.get("structural_violation_codes") or []) if str(v)]
        if codes:
            parts.append(f"structural={', '.join(sorted(set(codes)))}")
        else:
            parts.append(f"structural_count={_safe_int(hand_row.get('structural_violations_count'))}")
    if not parts:
        return "none"
    return ", ".join(parts)


def _top_reason_codes(hand_rows: Iterable[Mapping[str, Any]], *, top_n: int = 10) -> List[Dict[str, Any]]:
    counter: Counter[str] = Counter()
    for row in list(hand_rows or []):
        for code in list(row.get("hand_quality_reasons") or []):
            text = str(code or "").strip()
            if text:
                counter[text] += 1
    return [{"code": code, "count": int(count)} for code, count in counter.most_common(max(1, int(top_n)))]


def build_report_scaffold_payload(run_dir: Path) -> Dict[str, Any]:
    merged_live = _load_json(Path(run_dir) / "merged_live_eval_report.json") or _load_json(Path(run_dir) / "live_eval_report.json")
    merged_canonical = _load_json(Path(run_dir) / "merged_canonical.json") or _load_json(Path(run_dir) / "canonical.json")

    canonical_events = [dict(row) for row in list(merged_canonical.get("canonical_events") or []) if isinstance(row, dict)]
    raw_rows = [dict(row) for row in list(merged_live.get("per_hand_report") or []) if isinstance(row, dict)]
    hand_rows = _ensure_quality_rows(raw_rows)
    quality_summary = build_hand_quality_summary(hand_rows)

    events_by_hand = _events_by_hand_id(canonical_events)
    close_reason_dist: Counter[str] = Counter()

    hand_entries: List[Dict[str, Any]] = []
    for row in hand_rows:
        close_reason = str(row.get("close_reason") or "unknown")
        close_reason_dist[close_reason] += 1
        events = _events_for_hand_row(
            hand_row=row,
            canonical_events=canonical_events,
            events_by_hand_id=events_by_hand,
        )
        hand_entries.append(
            {
                "hand_id": row.get("hand_id"),
                "original_class": str(row.get("range_edge_class") or "unknown"),
                "hand_quality_class": row.get("hand_quality_class"),
                "hand_quality_score": _safe_int(row.get("hand_quality_score")),
                "hand_quality_tier": row.get("hand_quality_tier"),
                "hand_quality_reasons": list(row.get("hand_quality_reasons") or []),
                "close_reason": close_reason,
                "seats_players_summary": _short_players_summary(events),
                "forced_block_summary": _short_forced_summary(row, events),
                "preflop_summary": _short_preflop_summary(row),
                "postflop_summary": _short_postflop_summary(row),
                "where_inference_helped": _where_inference_helped(row),
                "what_remains_unresolved": _what_remains_unresolved(row),
                "final_human_verdict": str(row.get("hand_quality_human_verdict") or "needs review"),
            }
        )

    total_hands = int(len(hand_rows))
    primary_hands = int(sum(1 for row in hand_rows if not bool(row.get("excluded_from_primary_count"))))
    trailing_or_excluded = int(
        sum(
            1
            for row in hand_rows
            if bool(row.get("excluded_from_primary_count")) or bool(row.get("range_edge_trailing_partial"))
        )
    )
    hands_with_inferred_events = int(
        sum(
            1
            for row in hand_rows
            if _safe_int(row.get("inferred_events_count")) > 0 or _safe_int(row.get("inference_derived_events_count")) > 0
        )
    )
    hands_using_table_anchors = int(sum(1 for row in hand_rows if bool(row.get("inference_table_anchor_used"))))
    hands_with_unresolved_actors = int(sum(1 for row in hand_rows if _safe_int(row.get("unresolved_actor_count")) > 0))
    hands_with_structural_violations = int(sum(1 for row in hand_rows if _safe_int(row.get("structural_violations_count")) > 0))

    summary_report = {
        "total_hands": total_hands,
        "primary_hands": primary_hands,
        "excluded_or_trailing_hands": trailing_or_excluded,
        "hands_with_inferred_events": hands_with_inferred_events,
        "hands_using_table_anchors": hands_using_table_anchors,
        "hands_with_unresolved_actors": hands_with_unresolved_actors,
        "hands_by_quality_tier": dict(quality_summary.get("hands_by_quality_tier") or {}),
        "hands_by_quality_class": dict(quality_summary.get("hands_by_quality_class") or {}),
        "primary_hands_by_quality_tier": dict(quality_summary.get("primary_hands_by_quality_tier") or {}),
        "excluded_hands_by_quality_tier": dict(quality_summary.get("excluded_hands_by_quality_tier") or {}),
        "quality_score_mean": quality_summary.get("quality_score_mean"),
        "primary_quality_score_mean": quality_summary.get("primary_quality_score_mean"),
        "excluded_quality_score_mean": quality_summary.get("excluded_quality_score_mean"),
        "hands_with_structural_violations": hands_with_structural_violations,
        "top_recurring_reason_codes": _top_reason_codes(hand_rows),
        "close_reason_distribution": {k: int(v) for k, v in sorted(close_reason_dist.items())},
    }

    return {
        "run_dir": str(Path(run_dir)),
        "merged_live_eval_report_json": str(Path(run_dir) / "merged_live_eval_report.json"),
        "merged_canonical_json": str(Path(run_dir) / "merged_canonical.json"),
        "summary_report": summary_report,
        "hand_by_hand_report": hand_entries,
        "quality_summary": quality_summary,
        "annotated_per_hand_report": hand_rows,
    }


def render_summary_markdown(payload: Mapping[str, Any]) -> str:
    summary = dict(payload.get("summary_report") or {})
    lines: List[str] = []
    lines.append("# Summary Report")
    lines.append("")
    lines.append(f"- Run dir: `{payload.get('run_dir')}`")
    lines.append(f"- Total hands: {summary.get('total_hands')}")
    lines.append(f"- Primary hands: {summary.get('primary_hands')}")
    lines.append(f"- Excluded/trailing hands: {summary.get('excluded_or_trailing_hands')}")
    lines.append(f"- Hands with inferred events: {summary.get('hands_with_inferred_events')}")
    lines.append(f"- Hands using table anchors: {summary.get('hands_using_table_anchors')}")
    lines.append(f"- Hands with unresolved actors: {summary.get('hands_with_unresolved_actors')}")
    lines.append(f"- Hands with structural violations: {summary.get('hands_with_structural_violations')}")
    lines.append(f"- Mean quality score (all): {summary.get('quality_score_mean')}")
    lines.append(f"- Mean quality score (primary): {summary.get('primary_quality_score_mean')}")
    lines.append(f"- Mean quality score (excluded): {summary.get('excluded_quality_score_mean')}")
    lines.append("")
    lines.append("## Hands by Quality Tier")
    for key, value in sorted(dict(summary.get("hands_by_quality_tier") or {}).items()):
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Primary Hands by Quality Tier")
    for key, value in sorted(dict(summary.get("primary_hands_by_quality_tier") or {}).items()):
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Excluded Hands by Quality Tier")
    for key, value in sorted(dict(summary.get("excluded_hands_by_quality_tier") or {}).items()):
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Hands by Quality Class")
    for key, value in sorted(dict(summary.get("hands_by_quality_class") or {}).items()):
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## Top Reason Codes")
    for row in list(summary.get("top_recurring_reason_codes") or []):
        lines.append(f"- `{row.get('code')}`: {row.get('count')}")
    lines.append("")
    lines.append("## Close Reason Distribution")
    for key, value in sorted(dict(summary.get("close_reason_distribution") or {}).items()):
        lines.append(f"- `{key}`: {value}")
    return "\n".join(lines).strip() + "\n"


def render_hand_by_hand_markdown(payload: Mapping[str, Any]) -> str:
    hand_rows = list(payload.get("hand_by_hand_report") or [])
    lines: List[str] = []
    lines.append("# Hand-by-Hand Report")
    lines.append("")
    lines.append(f"- Run dir: `{payload.get('run_dir')}`")
    lines.append(f"- Hands: {len(hand_rows)}")
    lines.append("")
    for idx, row in enumerate(hand_rows, start=1):
        lines.append(f"## Hand {idx}")
        lines.append(f"- hand id: `{row.get('hand_id')}`")
        lines.append(f"- original class: `{row.get('original_class')}`")
        lines.append(f"- new quality class: `{row.get('hand_quality_class')}`")
        lines.append(f"- quality tier: `{row.get('hand_quality_tier')}`")
        lines.append(f"- quality score: {row.get('hand_quality_score')}")
        lines.append(f"- close reason: `{row.get('close_reason')}`")
        lines.append(f"- seats/players: {row.get('seats_players_summary')}")
        lines.append(f"- forced block: {row.get('forced_block_summary')}")
        lines.append(f"- preflop: {row.get('preflop_summary')}")
        lines.append(f"- postflop: {row.get('postflop_summary')}")
        lines.append(f"- where inference helped: {row.get('where_inference_helped')}")
        lines.append(f"- remains unresolved: {row.get('what_remains_unresolved')}")
        lines.append(f"- final human verdict: `{row.get('final_human_verdict')}`")
        quality_reasons = [str(v) for v in list(row.get("hand_quality_reasons") or []) if str(v)]
        if quality_reasons:
            lines.append(f"- quality reasons: {', '.join(quality_reasons)}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_annotated_live_eval_payload(
    *,
    live_eval_payload: Mapping[str, Any],
    annotated_per_hand_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    out = dict(live_eval_payload or {})
    out["per_hand_report"] = [dict(row or {}) for row in list(annotated_per_hand_rows or [])]
    quality_summary = build_hand_quality_summary(out["per_hand_report"])
    out["quality_summary"] = quality_summary
    summary_metrics = dict(out.get("summary_metrics") or {})
    summary_metrics.update(dict(quality_summary.get("summary_metrics") or {}))
    out["summary_metrics"] = summary_metrics
    return out

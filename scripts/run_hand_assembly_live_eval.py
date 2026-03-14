#!/usr/bin/env python
"""Run multi-hand live hand-assembly validation on canonical event streams."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.models.frame_record import FrameResult
from app.parsers.frame_parser import FrameParser
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler


HAND_START_EVENT_TYPES = {"hand_start", "new_hand"}
FORCED_BET_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
BOUNDARY_EXCLUSIVE_CLOSE_REASONS = {"next_hand_start", "closed_by_next_ante_cycle"}
NEXT_HAND_TAIL_CANDIDATE_TYPES = HAND_START_EVENT_TYPES | FORCED_BET_EVENT_TYPES | {"ante_set", "blinds_set", "blind_level_up"}
HAND_COLLECTION_KEYS = (
    "forced_bets",
    "preflop_events",
    "flop_events",
    "turn_events",
    "river_events",
    "showdown_events",
    "winner_events",
    "uncalled_bet_returned_events",
    "seat_state_changes",
)
HAND_SINGLE_EVENT_KEYS = ("flop_marker", "turn_marker", "river_marker")
DEFAULT_MANUAL_NICK_ROI_PATH = "config/manual_roi_8max_1920x1080.json"
DEFAULT_MANUAL_SEAT_ROI_PATH = "config/manual_roi_8max_1920x1080.json"
LOWER_IS_BETTER_METRICS = {
    "nick_missing",
    "nick_too_short",
    "nick_all_caps_noise",
    "garbage_total",
    "stack_missing_total",
    "chat_pattern_unmatched_count",
    "avg_elapsed_sec_per_frame",
}
HIGHER_IS_BETTER_METRICS = {
    "stack_present_count",
    "chat_pattern_matched_count",
}


def _is_unified_manual_roi(path: str) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(payload, dict) and isinstance(payload.get("seats"), dict)


def resolve_manual_paths(manual_roi_path: str, manual_seat_roi_path: str) -> Tuple[str, str]:
    nick_path = str(manual_roi_path or DEFAULT_MANUAL_NICK_ROI_PATH)
    seat_path = str(manual_seat_roi_path or DEFAULT_MANUAL_SEAT_ROI_PATH)
    if seat_path == DEFAULT_MANUAL_SEAT_ROI_PATH and nick_path != DEFAULT_MANUAL_NICK_ROI_PATH and _is_unified_manual_roi(nick_path):
        seat_path = nick_path
    return nick_path, seat_path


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


def force_runtime(manual_roi_path: str, manual_seat_roi_path: str, *, transition_patch: bool) -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"
    os.environ["ENABLE_MANUAL_NICK_ROI_OVERRIDE"] = "1"
    os.environ["MANUAL_NICK_ROI_PATH"] = manual_roi_path
    os.environ["ENABLE_MANUAL_SEAT_ROI_OVERRIDE"] = "1"
    os.environ["MANUAL_SEAT_ROI_PATH"] = manual_seat_roi_path
    os.environ["REQUIRE_UNIFIED_MANUAL_ROI_1920"] = "1"
    os.environ["ENABLE_CHAT_READ_ON_CHANGE"] = "1"
    os.environ["CHAT_CHANGE_DELTA_CLASSIC"] = "0.014"
    os.environ["CHAT_FORCE_INTERVAL_CLASSIC"] = "3"
    os.environ["CHAT_COLD_START_FRAMES"] = "2"
    os.environ["CHAT_TRANSITION_WINDOW"] = "2"
    os.environ["CHAT_TARGETED_RETRY_COOLDOWN"] = "2"
    os.environ["ENABLE_CHAT_BLOCK_RECONSTRUCTION"] = "1"
    os.environ["CHAT_BLOCKS_CONFIG_PATH"] = "config/chat_blocks_8max_1920x1080.json"
    os.environ["CHAT_BLOCK_STABLE_MATCH_THRESHOLD"] = "0.94"
    os.environ["ENABLE_NICK_TRANSITION_PATCH"] = "1" if transition_patch else "0"
    os.environ["ENABLE_NICK_TRANSITION_COARSE_SCAN"] = "1"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"


def list_keyframes(path: Path) -> List[Path]:
    return sorted(path.glob("key_*.png"))


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def maybe_load_json(path: str) -> Optional[Any]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        return load_json(str(p))
    except Exception:
        return None


def load_frame_results_from_parser_debug(parser_debug_dir: Path) -> List[FrameResult]:
    rows: List[Tuple[int, str, FrameResult]] = []
    for fp in sorted(parser_debug_dir.glob("*_result.json")):
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
            frame = FrameResult(**payload)
        except Exception:
            continue
        frame_idx = int(getattr(frame.parser_meta, "frame_index", 0) or 0)
        rows.append((frame_idx, fp.name, frame))
    rows.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in rows]


def parse_keyframes(
    keyframes: List[Path],
    *,
    manual_roi_path: str,
    manual_seat_roi_path: str,
    debug_mode: bool,
    debug_dir: str,
) -> List[FrameResult]:
    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False

    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=debug_mode,
        debug_output_dir=debug_dir,
        use_ocr_stub=False,
        vision_settings=settings,
        manual_nick_roi_path=manual_roi_path,
        enable_manual_nick_roi_override=True,
        manual_seat_roi_path=manual_seat_roi_path,
        enable_manual_seat_roi_override=True,
    )

    frame_results: List[FrameResult] = []
    for idx, keyframe in enumerate(keyframes, start=1):
        frame_results.append(parser.parse(str(keyframe), frame_index=idx))
    return frame_results


def aggregate_frame_results(frame_results: List[FrameResult]) -> Dict[str, Any]:
    aggregator = HandAggregator()
    record = aggregator.aggregate_frames(frame_results)
    return {
        "canonical_events": list(record.canonical_events or []),
        "assembled_hands": list(record.assembled_hands or []),
        "assembly_report": dict(record.hand_assembly_report or {}),
        "frame_results_count": int(len(frame_results)),
    }


def load_canonical_events(path: str) -> List[Dict[str, Any]]:
    payload = load_json(path)
    candidates: List[Any] = []
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        for key in ("canonical_events", "events", "chat_events"):
            value = payload.get(key)
            if isinstance(value, list):
                candidates = value
                break
        if not candidates:
            summary = payload.get("summary")
            if isinstance(summary, dict):
                for key in ("canonical_events", "events", "chat_events"):
                    value = summary.get(key)
                    if isinstance(value, list):
                        candidates = value
                        break
    out = [dict(ev) for ev in candidates if isinstance(ev, dict)]
    if not out:
        raise RuntimeError(f"no canonical events found in {path}")
    return out


def _event_summary(events: List[Dict[str, Any]], event_index: Optional[int]) -> Optional[Dict[str, Any]]:
    if event_index is None:
        return None
    if event_index < 0 or event_index >= len(events):
        return None
    ev = dict(events[event_index] or {})
    actor = (
        str(ev.get("nick_resolved") or "").strip()
        or str(ev.get("actor") or "").strip()
        or str(ev.get("nick_raw") or "").strip()
        or None
    )
    return {
        "event_index": int(event_index),
        "event_type": str(ev.get("event_type") or ""),
        "actor": actor,
        "amount": _safe_int(ev.get("amount")),
        "street": str(ev.get("street") or ""),
        "hand_id": str(ev.get("hand_id") or "") or None,
        "line_index": _safe_int(ev.get("line_index")),
        "raw_line": str(ev.get("raw_line") or ev.get("raw_text") or "") or None,
    }


def _short_text(value: Any, *, limit: int = 240) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    if len(text) <= limit:
        return text
    return f"{text[:limit - 3]}..."


def _event_type(event: Dict[str, Any]) -> str:
    return str((event or {}).get("event_type") or "").strip().lower()


def _event_type_counts(events: List[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for ev in events:
        et = _event_type(ev)
        if not et:
            continue
        counter[et] += 1
    return {key: int(counter[key]) for key in sorted(counter.keys())}


def _build_stream_counter_summary(
    event_type_counts: Dict[str, int],
    *,
    hands_started_count: int,
    hands_closed_count: int,
) -> Dict[str, Any]:
    wins_main_pot_count = int(event_type_counts.get("collected_main_pot", 0)) + int(event_type_counts.get("collected_main_pot_with_hand", 0))
    return {
        "canonical_by_type": {key: int(value) for key, value in sorted(event_type_counts.items())},
        "posts_ante_count": int(event_type_counts.get("posts_ante", 0)),
        "posts_small_blind_count": int(event_type_counts.get("posts_small_blind", 0)),
        "posts_big_blind_count": int(event_type_counts.get("posts_big_blind", 0)),
        "raises_count": int(event_type_counts.get("raises_to", 0)),
        "folds_count": int(event_type_counts.get("folds", 0)),
        "uncalled_bet_returned_count": int(event_type_counts.get("uncalled_bet_returned", 0)),
        "wins_main_pot_count": int(wins_main_pot_count),
        "hands_started_count": int(hands_started_count),
        "hands_closed_count": int(hands_closed_count),
    }


def _event_index_from_hand_payload(event: Dict[str, Any]) -> Optional[int]:
    source = event.get("source")
    if isinstance(source, dict):
        src_idx = _safe_int(source.get("event_index"))
        if src_idx is not None:
            return int(src_idx)
    return _safe_int(event.get("event_index"))


def _extract_hand_attached_event_indices(hand: Dict[str, Any]) -> List[int]:
    indices: List[int] = []
    lifecycle = dict(hand.get("lifecycle") or {})
    open_idx = _safe_int(lifecycle.get("open_event_index"))
    if open_idx is not None:
        indices.append(int(open_idx))

    for key in HAND_COLLECTION_KEYS:
        for ev in hand.get(key) or []:
            if not isinstance(ev, dict):
                continue
            idx = _event_index_from_hand_payload(ev)
            if idx is not None:
                indices.append(int(idx))

    for key in HAND_SINGLE_EVENT_KEYS:
        marker = hand.get(key)
        if isinstance(marker, dict):
            idx = _event_index_from_hand_payload(marker)
            if idx is not None:
                indices.append(int(idx))

    for transition in lifecycle.get("street_transitions") or []:
        if not isinstance(transition, dict):
            continue
        idx = _safe_int(transition.get("event_index"))
        if idx is not None:
            indices.append(int(idx))

    return sorted(set(indices))


def _extract_event_indices_from_collections(hand: Dict[str, Any], keys: Tuple[str, ...]) -> List[int]:
    indices: List[int] = []
    for key in keys:
        for ev in hand.get(key) or []:
            if not isinstance(ev, dict):
                continue
            idx = _event_index_from_hand_payload(ev)
            if idx is not None:
                indices.append(int(idx))
    return sorted(set(indices))


def _derive_hand_boundary(hand: Dict[str, Any], total_events: int) -> Dict[str, Any]:
    lifecycle = dict(hand.get("lifecycle") or {})
    close_reason = str(lifecycle.get("closed_by") or "").strip().lower()
    open_idx = _safe_int(lifecycle.get("open_event_index"))
    close_idx_raw = _safe_int(lifecycle.get("close_event_index"))
    attached_indices = _extract_hand_attached_event_indices(hand)
    last_attached_idx = attached_indices[-1] if attached_indices else None

    end_idx: Optional[int] = None
    end_boundary_mode = "unknown"
    if close_idx_raw is not None:
        if close_reason in BOUNDARY_EXCLUSIVE_CLOSE_REASONS:
            end_idx = int(close_idx_raw) - 1
            end_boundary_mode = "exclusive_of_close_event"
        else:
            end_idx = int(close_idx_raw)
            end_boundary_mode = "inclusive_of_close_event"
    elif last_attached_idx is not None:
        end_idx = int(last_attached_idx)
        end_boundary_mode = "last_attached_event"

    if total_events > 0:
        if open_idx is not None:
            open_idx = max(0, min(int(open_idx), total_events - 1))
        if end_idx is not None:
            end_idx = max(0, min(int(end_idx), total_events - 1))

    if open_idx is not None and end_idx is not None and end_idx < open_idx:
        end_idx = int(open_idx)

    return {
        "open_event_index": open_idx,
        "close_event_index_raw": close_idx_raw,
        "close_reason": close_reason,
        "end_event_index_inclusive": end_idx,
        "end_boundary_mode": end_boundary_mode,
        "last_attached_event_index": last_attached_idx,
        "attached_event_indices_count": int(len(attached_indices)),
    }


def _is_complete_hand_candidate(hand: Dict[str, Any], boundary: Dict[str, Any]) -> bool:
    close_reason = str(boundary.get("close_reason") or "").strip().lower()
    if close_reason in BOUNDARY_EXCLUSIVE_CLOSE_REASONS:
        return True
    if close_reason and close_reason != "end_of_stream":
        return True
    if close_reason == "end_of_stream":
        return bool((hand.get("showdown_events") or hand.get("winner_events") or hand.get("uncalled_bet_returned_events")))
    return False


def _summarize_stream_event(
    events: List[Dict[str, Any]],
    event_index: int,
    *,
    drop_reason: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    summary = _event_summary(events, int(event_index))
    if summary is None:
        return None
    row = dict(summary)
    source_event = dict(events[event_index] or {}) if 0 <= event_index < len(events) else {}
    row["merge_frame_pos"] = _safe_int(source_event.get("_merge_frame_pos"))
    row["merge_event_pos"] = _safe_int(source_event.get("_merge_event_pos"))
    row["raw_line"] = _short_text(row.get("raw_line"), limit=240)
    if drop_reason:
        row["drop_reason"] = str(drop_reason)
    return row


def _build_hand_scoped_payload(
    canonical_events: List[Dict[str, Any]],
    assembled_hands: List[Dict[str, Any]],
    assembly_report: Dict[str, Any],
) -> Dict[str, Any]:
    hand_assembly = dict(assembly_report.get("hand_assembly") or {})
    full_hands_started = int(hand_assembly.get("hands_started_count") or len(assembled_hands))
    full_hands_closed = int(hand_assembly.get("hands_closed_count") or len(assembled_hands))
    full_type_counts = _event_type_counts(canonical_events)
    full_summary = _build_stream_counter_summary(
        full_type_counts,
        hands_started_count=full_hands_started,
        hands_closed_count=full_hands_closed,
    )

    candidates: List[Dict[str, Any]] = []
    selected_index: Optional[int] = None
    for idx, hand in enumerate(assembled_hands):
        boundary = _derive_hand_boundary(hand, len(canonical_events))
        complete_candidate = _is_complete_hand_candidate(hand, boundary)
        candidate = {
            "hand_index": int(idx),
            "hand_id": str(hand.get("hand_id") or "") or None,
            "is_complete_candidate": bool(complete_candidate),
            **boundary,
        }
        candidates.append(candidate)
        if selected_index is None and complete_candidate and boundary.get("open_event_index") is not None:
            selected_index = int(idx)

    if selected_index is None and assembled_hands:
        selected_index = 0

    selected_hand: Optional[Dict[str, Any]] = None
    selected_boundary: Optional[Dict[str, Any]] = None
    selected_hand_report: Optional[Dict[str, Any]] = None
    selected_slice_events: List[Dict[str, Any]] = []
    selected_slice_rows: List[Dict[str, Any]] = []
    excluded_before_rows: List[Dict[str, Any]] = []
    excluded_after_rows: List[Dict[str, Any]] = []
    selected_summary = _build_stream_counter_summary({}, hands_started_count=0, hands_closed_count=0)

    if selected_index is not None and 0 <= selected_index < len(assembled_hands):
        selected_hand = dict(assembled_hands[selected_index] or {})
        selected_boundary = _derive_hand_boundary(selected_hand, len(canonical_events))
        start_idx = _safe_int(selected_boundary.get("open_event_index"))
        end_idx = _safe_int(selected_boundary.get("end_event_index_inclusive"))
        if start_idx is None:
            start_idx = 0
        if end_idx is None:
            end_idx = len(canonical_events) - 1 if canonical_events else None
        if end_idx is not None and start_idx is not None and end_idx < start_idx:
            end_idx = start_idx

        close_reason = str((selected_boundary or {}).get("close_reason") or "").strip().lower()
        if close_reason == "end_of_stream" and canonical_events and end_idx is not None:
            result_indices = _extract_event_indices_from_collections(
                selected_hand,
                ("showdown_events", "winner_events", "uncalled_bet_returned_events"),
            )
            if result_indices:
                last_result_idx = int(max(result_indices))
                next_tail_start_idx: Optional[int] = None
                for idx in range(last_result_idx + 1, len(canonical_events)):
                    if _event_type(canonical_events[idx]) in NEXT_HAND_TAIL_CANDIDATE_TYPES:
                        next_tail_start_idx = int(idx)
                        break
                if next_tail_start_idx is not None and next_tail_start_idx <= int(end_idx):
                    end_idx = int(next_tail_start_idx) - 1
                    selected_boundary["end_event_index_inclusive"] = int(end_idx)
                    selected_boundary["end_boundary_mode"] = "post_result_next_hand_tail_cut"
                    selected_boundary["next_hand_tail_start_event_index"] = int(next_tail_start_idx)

        if canonical_events and end_idx is not None:
            start_idx = max(0, min(int(start_idx), len(canonical_events) - 1))
            end_idx = max(0, min(int(end_idx), len(canonical_events) - 1))
            selected_slice_events = list(canonical_events[start_idx : end_idx + 1])
            selected_slice_rows = [
                row
                for row in (_summarize_stream_event(canonical_events, idx) for idx in range(start_idx, end_idx + 1))
                if row is not None
            ]
            excluded_before_rows = [
                row
                for row in (
                    _summarize_stream_event(canonical_events, idx, drop_reason="before_selected_hand_start")
                    for idx in range(0, start_idx)
                )
                if row is not None
            ]
            excluded_after_rows = []
            for idx in range(end_idx + 1, len(canonical_events)):
                et = _event_type(canonical_events[idx])
                drop_reason = "next_hand_tail_candidate" if et in NEXT_HAND_TAIL_CANDIDATE_TYPES else "after_selected_hand_end"
                row = _summarize_stream_event(canonical_events, idx, drop_reason=drop_reason)
                if row is not None:
                    excluded_after_rows.append(row)

            selected_type_counts = _event_type_counts(selected_slice_events)
            selected_summary = _build_stream_counter_summary(
                selected_type_counts,
                hands_started_count=1,
                hands_closed_count=1,
            )

            selected_hand_report = _build_hand_row(selected_hand, canonical_events)
            selected_hand_report["hand_scope_event_span"] = {
                "start_event_index": int(start_idx),
                "end_event_index_inclusive": int(end_idx),
                "selected_events_count": int(len(selected_slice_events)),
            }
            selected_hand_report["end_boundary_mode"] = str(selected_boundary.get("end_boundary_mode") or "")

    full_stream_rows = [
        row
        for row in (_summarize_stream_event(canonical_events, idx) for idx in range(len(canonical_events)))
        if row is not None
    ]

    excluded_after_type_counts = _event_type_counts(
        [canonical_events[row["event_index"]] for row in excluded_after_rows if isinstance(row.get("event_index"), int)]
    )

    return {
        "enabled": True,
        "selection_policy": "first_complete_hand_or_first_available",
        "candidates": candidates,
        "selected_hand_index": selected_index,
        "selected_hand_id": str((selected_hand or {}).get("hand_id") or "") or None,
        "selected_boundary": selected_boundary,
        "selected_hand_report": selected_hand_report,
        "full_stream_summary_metrics": full_summary,
        "selected_hand_summary_metrics": selected_summary,
        "selected_events_count": int(len(selected_slice_events)),
        "excluded_before_count": int(len(excluded_before_rows)),
        "excluded_after_count": int(len(excluded_after_rows)),
        "excluded_after_by_type": {key: int(value) for key, value in sorted(excluded_after_type_counts.items())},
        "full_stream_events": full_stream_rows,
        "selected_hand_slice_events": selected_slice_rows,
        "excluded_events_before_selected_hand": excluded_before_rows,
        "excluded_events_after_selected_hand": excluded_after_rows,
    }


def _count_inferred_events(hand: Dict[str, Any]) -> int:
    total = 0
    for key in (
        "forced_bets",
        "preflop_events",
        "flop_events",
        "turn_events",
        "river_events",
        "showdown_events",
        "winner_events",
        "uncalled_bet_returned_events",
    ):
        for ev in hand.get(key) or []:
            if bool((ev or {}).get("inferred")):
                total += 1
    return int(total)


def _derive_open_reason(canonical_events: List[Dict[str, Any]], open_idx: Optional[int]) -> str:
    if open_idx is None:
        return "unknown"
    ev = _event_summary(canonical_events, open_idx)
    et = str((ev or {}).get("event_type") or "").strip().lower()
    if et in HAND_START_EVENT_TYPES:
        return "explicit_hand_start_event"
    if et:
        return f"implicit_start_from_{et}"
    return "unknown"


def _build_hand_row(hand: Dict[str, Any], canonical_events: List[Dict[str, Any]]) -> Dict[str, Any]:
    lifecycle = dict(hand.get("lifecycle") or {})
    edge_filter = dict(hand.get("range_edge_filter") or {})
    open_idx = _safe_int(lifecycle.get("open_event_index"))
    close_idx = _safe_int(lifecycle.get("close_event_index"))
    unresolved_items = list(hand.get("unresolved_items") or [])
    unresolved_actor_count = sum(1 for item in unresolved_items if str(item.get("kind") or "").startswith("unresolved_actor"))
    unresolved_amount_count = sum(1 for item in unresolved_items if str(item.get("kind") or "") == "unresolved_amount")
    unresolved_actor_ambiguous_count = sum(
        1 for item in unresolved_items if str(item.get("kind") or "") == "unresolved_actor_ambiguous"
    )
    unresolved_actor_no_candidate_count = sum(
        1 for item in unresolved_items if str(item.get("kind") or "") == "unresolved_actor_no_candidate"
    )
    unresolved_actor_excludable_count = sum(
        1
        for item in unresolved_items
        if str(item.get("kind") or "") == "unresolved_actor" and len(list(item.get("exclusion_candidates") or [])) == 1
    )
    structural_violations = [row for row in list(hand.get("structural_violations") or []) if isinstance(row, dict)]
    structural_violation_codes = sorted({str(row.get("code") or "") for row in structural_violations if str(row.get("code") or "")})
    deduced_by_exclusion = [row for row in list(hand.get("deduced_by_exclusion_events") or []) if isinstance(row, dict)]

    inferred_events_count = _count_inferred_events(hand)
    stack_state = dict(hand.get("stack_state") or {})
    updates_count = int(stack_state.get("updates_count") or 0)
    uncertainty_count = int(stack_state.get("uncertainty_count") or 0)
    showdown_events_count = len(hand.get("showdown_events") or [])
    winner_events_count = len(hand.get("winner_events") or [])
    preflop_inference = dict(hand.get("preflop_inference") or {})
    preflop_disabled_reasons = [str(v) for v in list(preflop_inference.get("disabled_reasons") or []) if str(v)]
    preflop_order_basis_status = dict(preflop_inference.get("order_basis_status") or {})

    inference_layer = dict(hand.get("inference_layer") or {})
    inference_reports = dict(inference_layer.get("reports") or {})
    inference_consistency = dict(inference_layer.get("consistency") or {})
    inference_bridge = dict(inference_reports.get("table_anchor_bridge") or {})
    inference_derived_events = list(inference_layer.get("derived_events") or [])
    inference_ambiguous_events = list(inference_layer.get("ambiguous_events") or [])
    inference_confirmed_events = list(inference_layer.get("confirmed_events") or [])
    postflop_recovery = dict(hand.get("postflop_actor_recovery") or {})
    unknown_actor_diag = dict(hand.get("unknown_actor_diagnostics") or {})
    bridge_conflict_reason_codes = [
        str(v)
        for v in list(hand.get("inference_bridge_conflict_reason_codes") or [])
        if str(v).strip()
    ]
    bridge_conflict_count = _safe_int(hand.get("inference_bridge_conflict_count"))
    if bridge_conflict_count is None:
        bridge_conflict_count = int(len(bridge_conflict_reason_codes))
    inference_derived_forced_events_count = int(
        sum(
            1
            for ev in inference_derived_events
            if str((ev or {}).get("event_type") or "") in {"posts_ante", "posts_small_blind", "posts_big_blind"}
        )
    )
    inference_table_anchor_missing_config = int(
        sum(1 for issue in list(inference_bridge.get("issues") or []) if str(issue).startswith("missing_anchor_config:"))
    )
    inference_table_anchor_conflict_events_count = int(
        sum(
            1
            for ev in inference_ambiguous_events
            if "conflicting_table_anchors" in set(str(code or "") for code in list((ev or {}).get("reason_codes") or []))
        )
    )

    close_reason = str(lifecycle.get("closed_by") or "")
    hand_end_event = _event_summary(canonical_events, close_idx)
    if close_reason == "end_of_stream" and hand_end_event is None:
        hand_end_event = {"event_type": "end_of_stream", "event_index": None}
    range_edge_leading_partial = bool(
        edge_filter.get("range_edge_leading_partial") or lifecycle.get("range_edge_leading_partial") or hand.get("range_edge_leading_partial")
    )
    range_edge_trailing_partial = bool(
        edge_filter.get("range_edge_trailing_partial") or lifecycle.get("range_edge_trailing_partial") or hand.get("range_edge_trailing_partial")
    )
    excluded_from_primary_count = bool(
        edge_filter.get("excluded_from_primary_count") or lifecycle.get("excluded_from_primary_count") or hand.get("excluded_from_primary_count")
    )
    range_edge_class = str(
        edge_filter.get("range_edge_class")
        or lifecycle.get("range_edge_class")
        or ("leading_partial_fragment" if range_edge_leading_partial else "trailing_partial_fragment" if range_edge_trailing_partial else "full_hand_inside_range")
    )

    row = {
        "hand_id": hand.get("hand_id"),
        "open_reason": _derive_open_reason(canonical_events, open_idx),
        "close_reason": close_reason,
        "hand_start_event": _event_summary(canonical_events, open_idx),
        "hand_end_event": hand_end_event,
        "street_transitions": list(lifecycle.get("street_transitions") or []),
        "forced_bets_count": len(hand.get("forced_bets") or []),
        "preflop_events_count": len(hand.get("preflop_events") or []),
        "flop_events_count": len(hand.get("flop_events") or []),
        "turn_events_count": len(hand.get("turn_events") or []),
        "river_events_count": len(hand.get("river_events") or []),
        "showdown_events_count": showdown_events_count,
        "winner_events_count": winner_events_count,
        "uncalled_bet_returned_events_count": len(hand.get("uncalled_bet_returned_events") or []),
        "unresolved_items_count": len(unresolved_items),
        "unresolved_actor_count": int(unresolved_actor_count),
        "unresolved_actor_ambiguous_count": int(unresolved_actor_ambiguous_count),
        "unresolved_actor_no_candidate_count": int(unresolved_actor_no_candidate_count),
        "unresolved_actor_excludable_count": int(unresolved_actor_excludable_count),
        "unknown_actor_severity": str(unknown_actor_diag.get("severity") or "none"),
        "unknown_actor_signals_total": int(_safe_int(unknown_actor_diag.get("signals_total")) or 0),
        "unknown_actor_structural_escalated": bool(unknown_actor_diag.get("structural_escalated")),
        "unknown_actor_structural_escalated_count": int(
            _safe_int(unknown_actor_diag.get("structural_escalated_count")) or 0
        ),
        "unknown_actor_reason_code_counts": {
            str(k): int(_safe_int(v) or 0)
            for k, v in sorted(dict(unknown_actor_diag.get("reason_code_counts") or {}).items())
            if str(k).strip()
        },
        "unknown_actor_resolution_class_counts": {
            str(k): int(_safe_int(v) or 0)
            for k, v in sorted(dict(unknown_actor_diag.get("resolution_class_counts") or {}).items())
            if str(k).strip()
        },
        "unknown_actor_signal_codes": [
            str(v) for v in list(unknown_actor_diag.get("signal_codes") or []) if str(v).strip()
        ],
        "unresolved_amount_count": int(unresolved_amount_count),
        "unknown_resolved_by_exclusion_count": int(len(deduced_by_exclusion)),
        "structural_violations_count": int(len(structural_violations)),
        "structural_violation_codes": structural_violation_codes,
        "inferred_events_count": int(inferred_events_count),
        "stack_state_updates_count": updates_count,
        "stack_state_uncertainty_count": uncertainty_count,
        "preflop_inference_disabled_reasons": preflop_disabled_reasons,
        "preflop_order_basis_usable": (
            bool(preflop_order_basis_status.get("usable"))
            if "usable" in preflop_order_basis_status
            else None
        ),
        "preflop_order_basis_tier": str(preflop_order_basis_status.get("basis_tier") or ""),
        "preflop_order_basis_downstream_usage_mode": str(preflop_order_basis_status.get("downstream_usage_mode") or ""),
        "preflop_order_state_missing": bool(preflop_order_basis_status.get("missing_order_state", False)),
        "preflop_order_state_weak": bool(preflop_order_basis_status.get("weak_order_state", False)),
        "preflop_next_actor_pointer_usable": (
            bool(preflop_order_basis_status.get("next_actor_pointer_usable"))
            if "next_actor_pointer_usable" in preflop_order_basis_status
            else None
        ),
        "preflop_next_actor_pointer_tier": str(preflop_order_basis_status.get("next_actor_pointer_tier") or ""),
        "preflop_order_basis_failure_reasons": [
            str(v)
            for v in list(preflop_order_basis_status.get("failure_reasons") or [])
            if str(v).strip()
        ],
        "preflop_derived_actor_seat_from_order_count": int(
            _safe_int(preflop_inference.get("derived_actor_seat_from_preflop_order_count")) or 0
        ),
        "preflop_ambiguous_actor_seat_derivation_count": int(
            _safe_int(preflop_inference.get("ambiguous_actor_seat_derivation_count")) or 0
        ),
        "inference_layer_enabled": bool(inference_layer.get("enabled")),
        "inference_confirmed_events_count": int(len(inference_confirmed_events)),
        "inference_derived_events_count": int(len(inference_derived_events)),
        "inference_derived_forced_events_count": int(inference_derived_forced_events_count),
        "inference_ambiguous_events_count": int(len(inference_ambiguous_events)),
        "inference_table_anchor_used": bool(inference_bridge.get("used")),
        "inference_table_anchor_issue_count": int(len(list(inference_bridge.get("issues") or []))),
        "inference_table_anchor_missing_config_count": int(inference_table_anchor_missing_config),
        "inference_table_anchor_conflict_events_count": int(inference_table_anchor_conflict_events_count),
        "inference_bridge_conflict_count": int(bridge_conflict_count),
        "inference_bridge_conflict_reason_codes": list(bridge_conflict_reason_codes),
        "inference_bridge_conflict_downgrade_actions": [
            str(v) for v in list(hand.get("inference_bridge_conflict_downgrade_actions") or []) if str(v).strip()
        ],
        "inference_direct_weak_inferred_strong_count": int(inference_consistency.get("direct_weak_inferred_strong") or 0),
        "postflop_actor_recovery_attempted_count": int(postflop_recovery.get("attempted_events_count") or 0),
        "postflop_actor_recovery_recovered_count": int(postflop_recovery.get("recovered_events_count") or 0),
        "postflop_actor_recovery_ambiguous_count": int(postflop_recovery.get("ambiguous_unresolved_events_count") or 0),
        "postflop_actor_recovery_supported_unresolved_before_count": int(
            postflop_recovery.get("supported_unresolved_before_count") or 0
        ),
        "postflop_actor_recovery_supported_unresolved_after_count": int(
            postflop_recovery.get("supported_unresolved_after_count") or 0
        ),
        "postflop_actor_recovery_helped": bool(postflop_recovery.get("recovery_helped")),
        "postflop_actor_recovery_reason_code_counts": dict(postflop_recovery.get("reason_code_counts") or {}),
        "postflop_actor_recovery_failure_reason_counts": dict(postflop_recovery.get("failure_reason_counts") or {}),
        "postflop_actor_recovery_order_basis_failure_reason_counts": dict(
            postflop_recovery.get("order_basis_failure_reason_counts") or {}
        ),
        "postflop_actor_recovery_provenance_counts": dict(postflop_recovery.get("provenance_counts") or {}),
        "postflop_actor_recovery_order_basis_diagnostics": dict(postflop_recovery.get("order_basis_diagnostics") or {}),
        "postflop_actor_recovery_global_basis_tier": str(
            (dict(postflop_recovery.get("order_basis_diagnostics") or {}).get("global_basis") or {}).get("basis_tier") or ""
        ),
        "winner_without_showdown": bool(winner_events_count > 0 and showdown_events_count == 0),
        "showdown_without_winner": bool(showdown_events_count > 0 and winner_events_count == 0),
        "confidence_flags": dict(hand.get("confidence_flags") or {}),
        "range_edge_class": range_edge_class,
        "range_edge_leading_partial": bool(range_edge_leading_partial),
        "range_edge_trailing_partial": bool(range_edge_trailing_partial),
        "excluded_from_primary_count": bool(excluded_from_primary_count),
    }
    return row


def _problem_reasons(hand_row: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    if int(hand_row.get("unresolved_actor_count") or 0) > 0:
        reasons.append(f"unresolved_actor_events:{int(hand_row['unresolved_actor_count'])}")
    unknown_severity = str(hand_row.get("unknown_actor_severity") or "").strip().lower()
    if int(hand_row.get("unknown_actor_signals_total") or 0) > 0 and unknown_severity:
        reasons.append(f"unknown_actor_severity:{unknown_severity}")
    if int(hand_row.get("unresolved_actor_ambiguous_count") or 0) > 0:
        reasons.append(f"unresolved_actor_ambiguous:{int(hand_row['unresolved_actor_ambiguous_count'])}")
    if int(hand_row.get("unresolved_amount_count") or 0) > 0:
        reasons.append(f"unresolved_amount_events:{int(hand_row['unresolved_amount_count'])}")
    if int(hand_row.get("structural_violations_count") or 0) > 0:
        reasons.append(f"structural_violations:{int(hand_row['structural_violations_count'])}")
    if int(hand_row.get("stack_state_uncertainty_count") or 0) > 0:
        reasons.append(f"stack_uncertainty:{int(hand_row['stack_state_uncertainty_count'])}")
    if bool((hand_row.get("confidence_flags") or {}).get("unresolved_hand_transition")):
        reasons.append("unresolved_hand_transition_flag")
    if str(hand_row.get("close_reason") or "") == "end_of_stream" and int(hand_row.get("winner_events_count") or 0) == 0 and int(hand_row.get("showdown_events_count") or 0) == 0:
        reasons.append("closed_by_end_of_stream_without_showdown_or_winner")
    if bool(hand_row.get("winner_without_showdown")):
        reasons.append("winner_without_showdown")
    if bool(hand_row.get("showdown_without_winner")):
        reasons.append("showdown_without_winner")
    if int(hand_row.get("inferred_events_count") or 0) > 0:
        reasons.append(f"inferred_events_present:{int(hand_row['inferred_events_count'])}")
    return reasons


def _stable_score(hand_row: Dict[str, Any]) -> int:
    return int(
        int(hand_row.get("forced_bets_count") or 0)
        + int(hand_row.get("preflop_events_count") or 0)
        + int(hand_row.get("flop_events_count") or 0)
        + int(hand_row.get("turn_events_count") or 0)
        + int(hand_row.get("river_events_count") or 0)
        + (int(hand_row.get("showdown_events_count") or 0) * 2)
        + (int(hand_row.get("winner_events_count") or 0) * 2)
        - (int(hand_row.get("unresolved_items_count") or 0) * 5)
        - (int(hand_row.get("stack_state_uncertainty_count") or 0) * 4)
        - (int(hand_row.get("inferred_events_count") or 0) * 2)
    )


def _problem_severity_score(hand_row: Dict[str, Any], reasons: List[str]) -> int:
    return int(
        len(reasons) * 7
        + int(hand_row.get("unresolved_items_count") or 0) * 5
        + int(hand_row.get("structural_violations_count") or 0) * 8
        + int(hand_row.get("stack_state_uncertainty_count") or 0) * 4
        + int(hand_row.get("inferred_events_count") or 0) * 2
        + (6 if bool(hand_row.get("winner_without_showdown")) else 0)
        + (6 if bool(hand_row.get("showdown_without_winner")) else 0)
    )


def _pad_examples(rows: List[Dict[str, Any]], target: int, *, placeholder_reason: str) -> List[Dict[str, Any]]:
    out = list(rows)
    while len(out) < target:
        out.append({"hand_id": None, "exact_reason": placeholder_reason})
    return out[:target]


def build_examples(hand_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    annotated: List[Dict[str, Any]] = []
    for row in hand_rows:
        reasons = _problem_reasons(row)
        copy_row = dict(row)
        copy_row["problem_reasons"] = reasons
        copy_row["exact_reason"] = "; ".join(reasons) if reasons else "stable_hand"
        annotated.append(copy_row)

    stable = sorted(
        [row for row in annotated if not row.get("problem_reasons")],
        key=_stable_score,
        reverse=True,
    )
    problematic = sorted(
        [row for row in annotated if row.get("problem_reasons")],
        key=lambda row: _problem_severity_score(row, list(row.get("problem_reasons") or [])),
        reverse=True,
    )

    stable_examples = [
        {
            "hand_id": row.get("hand_id"),
            "close_reason": row.get("close_reason"),
            "forced_bets_count": row.get("forced_bets_count"),
            "preflop_events_count": row.get("preflop_events_count"),
            "flop_events_count": row.get("flop_events_count"),
            "turn_events_count": row.get("turn_events_count"),
            "river_events_count": row.get("river_events_count"),
            "showdown_events_count": row.get("showdown_events_count"),
            "winner_events_count": row.get("winner_events_count"),
            "stack_state_updates_count": row.get("stack_state_updates_count"),
            "stability_reason": "no_unresolved_flags_and_no_result_mismatch",
        }
        for row in stable[:3]
    ]

    problematic_examples = [
        {
            "hand_id": row.get("hand_id"),
            "close_reason": row.get("close_reason"),
            "unresolved_items_count": row.get("unresolved_items_count"),
            "inferred_events_count": row.get("inferred_events_count"),
            "stack_state_uncertainty_count": row.get("stack_state_uncertainty_count"),
            "winner_without_showdown": row.get("winner_without_showdown"),
            "showdown_without_winner": row.get("showdown_without_winner"),
            "exact_reason": row.get("exact_reason"),
        }
        for row in problematic[:3]
    ]

    return {
        "stable_hands": _pad_examples(stable_examples, 3, placeholder_reason="not_enough_stable_hands_in_stream"),
        "problematic_hands": _pad_examples(problematic_examples, 3, placeholder_reason="not_enough_problematic_hands_in_stream"),
    }


def build_summary_metrics(hand_rows: List[Dict[str, Any]], assembly_report: Dict[str, Any]) -> Dict[str, int]:
    hand_assembly = dict(assembly_report.get("hand_assembly") or {})
    chat_coverage = dict(assembly_report.get("chat_to_hand_coverage") or {})
    raw_hands_count = int(len(hand_rows))
    primary_hands_count = int(sum(1 for row in hand_rows if not bool(row.get("excluded_from_primary_count"))))
    leading_partial_fragments_excluded_count = int(sum(1 for row in hand_rows if bool(row.get("range_edge_leading_partial"))))
    trailing_partial_fragments_excluded_count = int(sum(1 for row in hand_rows if bool(row.get("range_edge_trailing_partial"))))
    postflop_failure_reason_counts: Counter[str] = Counter()
    postflop_order_basis_failure_reason_counts: Counter[str] = Counter()
    unknown_reason_code_counts: Counter[str] = Counter()
    preflop_order_basis_tier_counts: Counter[str] = Counter()
    for row in hand_rows:
        for code, count in dict(row.get("postflop_actor_recovery_failure_reason_counts") or {}).items():
            code_text = str(code or "").strip()
            if not code_text:
                continue
            try:
                postflop_failure_reason_counts[code_text] += int(count or 0)
            except Exception:
                continue
        for code, count in dict(row.get("postflop_actor_recovery_order_basis_failure_reason_counts") or {}).items():
            code_text = str(code or "").strip()
            if not code_text:
                continue
            try:
                postflop_order_basis_failure_reason_counts[code_text] += int(count or 0)
            except Exception:
                continue
        for code, count in dict(row.get("unknown_actor_reason_code_counts") or {}).items():
            code_text = str(code or "").strip()
            if not code_text:
                continue
            try:
                unknown_reason_code_counts[code_text] += int(count or 0)
            except Exception:
                continue
        tier = str(row.get("preflop_order_basis_tier") or "").strip()
        if tier:
            preflop_order_basis_tier_counts[tier] += 1

    return {
        "raw_hands_count": int(raw_hands_count),
        "primary_hands_count": int(primary_hands_count),
        "full_hands_inside_range_count": int(primary_hands_count),
        "leading_partial_fragments_excluded_count": int(leading_partial_fragments_excluded_count),
        "trailing_partial_fragments_excluded_count": int(trailing_partial_fragments_excluded_count),
        "hands_started_count": int(hand_assembly.get("hands_started_count") or len(hand_rows)),
        "hands_closed_count": int(hand_assembly.get("hands_closed_count") or len(hand_rows)),
        "hands_closed_by_next_hand_start_count": int(sum(1 for row in hand_rows if str(row.get("close_reason") or "") == "next_hand_start")),
        "hands_closed_by_end_of_stream_count": int(sum(1 for row in hand_rows if str(row.get("close_reason") or "") == "end_of_stream")),
        "hands_with_unresolved_actor_count": int(sum(1 for row in hand_rows if int(row.get("unresolved_actor_count") or 0) > 0)),
        "hands_with_unresolved_amount_count": int(sum(1 for row in hand_rows if int(row.get("unresolved_amount_count") or 0) > 0)),
        "hands_with_structural_violations_count": int(
            sum(1 for row in hand_rows if int(row.get("structural_violations_count") or 0) > 0)
        ),
        "structural_violations_total": int(sum(int(row.get("structural_violations_count") or 0) for row in hand_rows)),
        "hands_with_inferred_events_count": int(sum(1 for row in hand_rows if int(row.get("inferred_events_count") or 0) > 0)),
        "unknown_resolved_by_exclusion_total": int(
            sum(int(row.get("unknown_resolved_by_exclusion_count") or 0) for row in hand_rows)
        ),
        "unknown_unresolved_ambiguous_total": int(
            sum(int(row.get("unresolved_actor_ambiguous_count") or 0) for row in hand_rows)
        ),
        "unknown_unresolved_no_candidate_total": int(
            sum(int(row.get("unresolved_actor_no_candidate_count") or 0) for row in hand_rows)
        ),
        "unknown_unresolved_excludable_total": int(
            sum(int(row.get("unresolved_actor_excludable_count") or 0) for row in hand_rows)
        ),
        "unknown_actor_structural_escalated_total": int(
            sum(int(row.get("unknown_actor_structural_escalated_count") or 0) for row in hand_rows)
        ),
        "unknown_actor_severity_low_count": int(
            sum(1 for row in hand_rows if str(row.get("unknown_actor_severity") or "").strip().lower() == "low")
        ),
        "unknown_actor_severity_medium_count": int(
            sum(1 for row in hand_rows if str(row.get("unknown_actor_severity") or "").strip().lower() == "medium")
        ),
        "unknown_actor_severity_high_count": int(
            sum(1 for row in hand_rows if str(row.get("unknown_actor_severity") or "").strip().lower() == "high")
        ),
        "unknown_actor_reason_code_counts": {k: int(v) for k, v in sorted(unknown_reason_code_counts.items())},
        "hands_with_stack_updates_count": int(sum(1 for row in hand_rows if int(row.get("stack_state_updates_count") or 0) > 0)),
        "hands_with_stack_uncertainty_count": int(sum(1 for row in hand_rows if int(row.get("stack_state_uncertainty_count") or 0) > 0)),
        "winner_without_showdown_count": int(sum(1 for row in hand_rows if bool(row.get("winner_without_showdown")))),
        "showdown_without_winner_count": int(sum(1 for row in hand_rows if bool(row.get("showdown_without_winner")))),
        "orphan_events_not_attached_to_hand": int(chat_coverage.get("orphan_events_not_attached_to_hand") or 0),
        "dropped_chat_events": int(chat_coverage.get("dropped_chat_events") or 0),
        "inference_layer_enabled_hands_count": int(sum(1 for row in hand_rows if bool(row.get("inference_layer_enabled")))),
        "inference_derived_events_count": int(sum(int(row.get("inference_derived_events_count") or 0) for row in hand_rows)),
        "inference_derived_forced_events_count": int(
            sum(int(row.get("inference_derived_forced_events_count") or 0) for row in hand_rows)
        ),
        "inference_ambiguous_events_count": int(sum(int(row.get("inference_ambiguous_events_count") or 0) for row in hand_rows)),
        "inference_direct_weak_inferred_strong_total": int(
            sum(int(row.get("inference_direct_weak_inferred_strong_count") or 0) for row in hand_rows)
        ),
        "inference_table_anchor_used_hands_count": int(sum(1 for row in hand_rows if bool(row.get("inference_table_anchor_used")))),
        "inference_table_anchor_missing_config_hands_count": int(
            sum(1 for row in hand_rows if int(row.get("inference_table_anchor_missing_config_count") or 0) > 0)
        ),
        "inference_table_anchor_conflict_events_total": int(
            sum(int(row.get("inference_table_anchor_conflict_events_count") or 0) for row in hand_rows)
        ),
        "inference_bridge_conflict_hands_count": int(
            sum(1 for row in hand_rows if int(row.get("inference_bridge_conflict_count") or 0) > 0)
        ),
        "inference_bridge_conflict_events_total": int(
            sum(int(row.get("inference_bridge_conflict_count") or 0) for row in hand_rows)
        ),
        "postflop_actor_recovery_attempted_total": int(
            sum(int(row.get("postflop_actor_recovery_attempted_count") or 0) for row in hand_rows)
        ),
        "postflop_actor_recovery_recovered_total": int(
            sum(int(row.get("postflop_actor_recovery_recovered_count") or 0) for row in hand_rows)
        ),
        "postflop_actor_recovery_ambiguous_total": int(
            sum(int(row.get("postflop_actor_recovery_ambiguous_count") or 0) for row in hand_rows)
        ),
        "postflop_actor_recovery_unresolved_before_total": int(
            sum(int(row.get("postflop_actor_recovery_supported_unresolved_before_count") or 0) for row in hand_rows)
        ),
        "postflop_actor_recovery_unresolved_after_total": int(
            sum(int(row.get("postflop_actor_recovery_supported_unresolved_after_count") or 0) for row in hand_rows)
        ),
        "hands_with_postflop_actor_recovery_help_count": int(
            sum(1 for row in hand_rows if bool(row.get("postflop_actor_recovery_helped")))
        ),
        "postflop_actor_recovery_failure_reason_counts": {
            k: int(v) for k, v in sorted(postflop_failure_reason_counts.items())
        },
        "postflop_actor_recovery_order_basis_failure_reason_counts": {
            k: int(v) for k, v in sorted(postflop_order_basis_failure_reason_counts.items())
        },
        "preflop_disabled_insufficient_active_seats_count": int(
            sum(
                1
                for row in hand_rows
                if "insufficient_active_seats" in set(str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []))
            )
        ),
        "preflop_disabled_bb_seat_unknown_count": int(
            sum(1 for row in hand_rows if "bb_seat_unknown" in set(str(v) for v in list(row.get("preflop_inference_disabled_reasons") or [])))
        ),
        "preflop_disabled_preflop_actor_seat_missing_count": int(
            sum(
                1
                for row in hand_rows
                if "preflop_actor_seat_missing" in set(str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []))
            )
        ),
        "preflop_order_state_missing_count": int(sum(1 for row in hand_rows if bool(row.get("preflop_order_state_missing")))),
        "preflop_order_state_weak_count": int(sum(1 for row in hand_rows if bool(row.get("preflop_order_state_weak")))),
        "preflop_order_basis_tier_counts": {k: int(v) for k, v in sorted(preflop_order_basis_tier_counts.items())},
    }


def extract_regression_metrics(report_payload: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in (
        "nick_missing",
        "nick_too_short",
        "nick_all_caps_noise",
        "garbage_total",
        "stack_missing_total",
        "stack_present_count",
        "avg_elapsed_sec_per_frame",
    ):
        value = report_payload.get(key)
        if value is None:
            continue
        if key == "avg_elapsed_sec_per_frame":
            parsed = _safe_float(value)
            if parsed is not None:
                out[key] = float(parsed)
        else:
            parsed = _safe_int(value)
            if parsed is not None:
                out[key] = float(parsed)

    chat_metrics = report_payload.get("chat_metrics")
    if isinstance(chat_metrics, dict):
        matched = _safe_int(chat_metrics.get("chat_pattern_matched_count"))
        unmatched = _safe_int(chat_metrics.get("chat_pattern_unmatched_count"))
        if matched is not None:
            out["chat_pattern_matched_count"] = float(matched)
        if unmatched is not None:
            out["chat_pattern_unmatched_count"] = float(unmatched)

    profile_metrics = report_payload.get("profile_metrics")
    if isinstance(profile_metrics, dict):
        matched = _safe_int(profile_metrics.get("chat_pattern_matched_count"))
        unmatched = _safe_int(profile_metrics.get("chat_pattern_unmatched_count"))
        if matched is not None and "chat_pattern_matched_count" not in out:
            out["chat_pattern_matched_count"] = float(matched)
        if unmatched is not None and "chat_pattern_unmatched_count" not in out:
            out["chat_pattern_unmatched_count"] = float(unmatched)

    return out


def derive_metrics_from_frames(frame_results: List[FrameResult]) -> Dict[str, float]:
    nick_missing = 0
    nick_too_short = 0
    nick_all_caps_noise = 0
    stack_present_count = 0
    stack_missing_total = 0
    chat_pattern_matched_count = 0
    chat_pattern_unmatched_count = 0
    parse_sec_total = 0.0

    for frame in frame_results:
        parse_ms = _safe_float(getattr(frame.parser_meta, "parse_duration_ms", None))
        if parse_ms is not None:
            parse_sec_total += float(parse_ms) / 1000.0

        for seat in frame.seats:
            if not bool(seat.seat_active):
                continue
            nick = str(seat.nick or "").strip()
            if not nick:
                nick_missing += 1
            elif len(nick) <= 3:
                nick_too_short += 1
            elif bool(re.fullmatch(r"[A-Z]{4,}", nick)):
                nick_all_caps_noise += 1

            if seat.stack_chips is not None or seat.stack_bb is not None:
                stack_present_count += 1
            else:
                stack_missing_total += 1

        for ev in frame.table_context.chat_events or []:
            if isinstance(ev, dict):
                et = str(ev.get("event_type") or "").strip().lower()
            else:
                et = str(getattr(ev, "event_type", "")).strip().lower()
            if et in {"", "ignore", "unmatched"}:
                chat_pattern_unmatched_count += 1
            else:
                chat_pattern_matched_count += 1

    garbage_total = nick_missing + nick_too_short + nick_all_caps_noise
    avg_elapsed_sec_per_frame = parse_sec_total / max(1, len(frame_results))
    return {
        "nick_missing": float(nick_missing),
        "nick_too_short": float(nick_too_short),
        "nick_all_caps_noise": float(nick_all_caps_noise),
        "garbage_total": float(garbage_total),
        "stack_present_count": float(stack_present_count),
        "stack_missing_total": float(stack_missing_total),
        "chat_pattern_matched_count": float(chat_pattern_matched_count),
        "chat_pattern_unmatched_count": float(chat_pattern_unmatched_count),
        "avg_elapsed_sec_per_frame": float(round(avg_elapsed_sec_per_frame, 4)),
    }


def build_regression_guard(
    *,
    baseline_path: str,
    baseline_metrics: Dict[str, float],
    current_metrics: Dict[str, float],
    current_metrics_source: str,
) -> Dict[str, Any]:
    if not baseline_metrics:
        return {
            "status": "baseline_not_available",
            "baseline_report": baseline_path or None,
            "current_metrics_source": current_metrics_source,
            "current_metrics": current_metrics,
            "baseline_metrics": baseline_metrics,
            "delta_vs_baseline": {},
            "checks": {},
            "failed_checks": [],
        }

    if not current_metrics:
        return {
            "status": "current_metrics_not_available",
            "baseline_report": baseline_path or None,
            "current_metrics_source": current_metrics_source,
            "current_metrics": current_metrics,
            "baseline_metrics": baseline_metrics,
            "delta_vs_baseline": {},
            "checks": {},
            "failed_checks": [],
        }

    common = sorted(set(current_metrics.keys()) & set(baseline_metrics.keys()))
    if not common:
        return {
            "status": "not_enough_shared_metrics",
            "baseline_report": baseline_path or None,
            "current_metrics_source": current_metrics_source,
            "current_metrics": current_metrics,
            "baseline_metrics": baseline_metrics,
            "delta_vs_baseline": {},
            "checks": {},
            "failed_checks": [],
        }

    checks: Dict[str, bool] = {}
    deltas: Dict[str, float] = {}
    failed_checks: List[Dict[str, Any]] = []

    for key in common:
        current = float(current_metrics[key])
        baseline = float(baseline_metrics[key])
        delta = round(current - baseline, 4)
        deltas[key] = float(delta)

        if key in LOWER_IS_BETTER_METRICS:
            ok = current <= baseline
        elif key in HIGHER_IS_BETTER_METRICS:
            ok = current >= baseline
        else:
            ok = True

        checks[key] = bool(ok)
        if not ok:
            failed_checks.append(
                {
                    "metric": key,
                    "current": current,
                    "baseline": baseline,
                    "delta": delta,
                }
            )

    return {
        "status": "pass" if not failed_checks else "fail",
        "baseline_report": baseline_path or None,
        "current_metrics_source": current_metrics_source,
        "current_metrics": current_metrics,
        "baseline_metrics": baseline_metrics,
        "delta_vs_baseline": deltas,
        "checks": checks,
        "failed_checks": failed_checks,
    }


def _parse_int_key_dict(path: str) -> Dict[int, str]:
    payload = load_json(path)
    if not isinstance(payload, dict):
        return {}
    out: Dict[int, str] = {}
    for key, value in payload.items():
        ik = _safe_int(key)
        if ik is None:
            continue
        text = str(value or "").strip()
        if not text:
            continue
        out[int(ik)] = text
    return out


def _parse_stack_dict(path: str) -> Dict[str, int]:
    payload = load_json(path)
    if not isinstance(payload, dict):
        return {}
    out: Dict[str, int] = {}
    for key, value in payload.items():
        player = str(key or "").strip()
        amount = _safe_int(value)
        if not player or amount is None:
            continue
        out[player] = int(amount)
    return out


def run_with_canonical_events(args: argparse.Namespace) -> Dict[str, Any]:
    canonical_events = load_canonical_events(args.canonical_events_json)
    seat_map = _parse_int_key_dict(args.seat_map_json) if args.seat_map_json else {}
    starting_stacks = _parse_stack_dict(args.starting_stacks_json) if args.starting_stacks_json else {}

    assembler = HandAssembler()
    bundle = assembler.assemble(canonical_events, seat_map=seat_map, starting_stacks=starting_stacks, room="PokerDom")
    return {
        "mode": "canonical_events_stream",
        "canonical_events": canonical_events,
        "assembled_hands": list(bundle.get("hands") or []),
        "assembly_report": dict(bundle.get("report") or {}),
        "frame_results": [],
    }


def run_with_parser_debug(args: argparse.Namespace) -> Dict[str, Any]:
    parser_debug_dir = Path(args.parser_debug_dir)
    if not parser_debug_dir.exists():
        raise RuntimeError(f"parser debug dir does not exist: {parser_debug_dir}")
    frame_results = load_frame_results_from_parser_debug(parser_debug_dir)
    if not frame_results:
        raise RuntimeError(f"no frame results found in parser debug dir: {parser_debug_dir}")

    aggregated = aggregate_frame_results(frame_results)
    return {
        "mode": "parser_debug_stream",
        "canonical_events": aggregated["canonical_events"],
        "assembled_hands": aggregated["assembled_hands"],
        "assembly_report": aggregated["assembly_report"],
        "frame_results": frame_results,
    }


def run_with_keyframes(args: argparse.Namespace) -> Dict[str, Any]:
    keyframes = list_keyframes(Path(args.keyframes_dir))
    if not keyframes:
        raise RuntimeError(f"no keyframes found: {args.keyframes_dir}")

    transition_patch_enabled = args.transition_patch == "on"
    manual_roi_path, manual_seat_roi_path = resolve_manual_paths(args.manual_roi_path, args.manual_seat_roi_path)
    force_runtime(manual_roi_path, manual_seat_roi_path, transition_patch=transition_patch_enabled)

    frame_results = parse_keyframes(
        keyframes,
        manual_roi_path=manual_roi_path,
        manual_seat_roi_path=manual_seat_roi_path,
        debug_mode=bool(args.debug_mode),
        debug_dir=args.debug_dir,
    )
    aggregated = aggregate_frame_results(frame_results)
    return {
        "mode": "video_keyframes_stream",
        "canonical_events": aggregated["canonical_events"],
        "assembled_hands": aggregated["assembled_hands"],
        "assembly_report": aggregated["assembly_report"],
        "frame_results": frame_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run multi-hand live hand-assembly validation.")
    ap.add_argument("--canonical-events-json", default="")
    ap.add_argument("--parser-debug-dir", default="")
    ap.add_argument("--keyframes-dir", default="debug/manual_roi_perf_tuning/after/probe_full/2026-03-09 00-09-34/keyframes")
    ap.add_argument("--manual-roi-path", default=DEFAULT_MANUAL_NICK_ROI_PATH)
    ap.add_argument("--manual-seat-roi-path", default=DEFAULT_MANUAL_SEAT_ROI_PATH)
    ap.add_argument("--seat-map-json", default="")
    ap.add_argument("--starting-stacks-json", default="")
    ap.add_argument("--transition-patch", choices=["on", "off"], default="on")
    ap.add_argument("--baseline-report", default="debug/manual_roi_stage5_full_eval/report.json")
    ap.add_argument("--current-stage-report", default="debug/manual_roi_stage_eval_post_hand/report.json")
    ap.add_argument("--out", default="debug/hand_assembly_live_eval/report.json")
    ap.add_argument("--debug-dir", default="debug/hand_assembly_live_eval/parser_debug")
    ap.add_argument("--debug-mode", action="store_true")
    args = ap.parse_args()

    if args.canonical_events_json:
        run = run_with_canonical_events(args)
    elif args.parser_debug_dir:
        run = run_with_parser_debug(args)
    else:
        run = run_with_keyframes(args)

    canonical_events = list(run["canonical_events"] or [])
    assembled_hands = list(run["assembled_hands"] or [])
    assembly_report = dict(run["assembly_report"] or {})
    frame_results = list(run["frame_results"] or [])

    per_hand_report = [_build_hand_row(hand, canonical_events) for hand in assembled_hands]
    summary_metrics = build_summary_metrics(per_hand_report, assembly_report)
    examples = build_examples(per_hand_report)
    hand_scoped = _build_hand_scoped_payload(canonical_events, assembled_hands, assembly_report)
    hand_scoped_per_hand_report = [dict(hand_scoped["selected_hand_report"])] if isinstance(hand_scoped.get("selected_hand_report"), dict) else []
    hand_scoped_examples = build_examples(hand_scoped_per_hand_report)

    baseline_report_data = maybe_load_json(args.baseline_report) if args.baseline_report else None
    current_stage_report_data = maybe_load_json(args.current_stage_report) if args.current_stage_report else None

    baseline_metrics = extract_regression_metrics(dict(baseline_report_data or {}))
    if current_stage_report_data is not None:
        current_metrics = extract_regression_metrics(dict(current_stage_report_data or {}))
        current_metrics_source = "current_stage_report"
    else:
        current_metrics = derive_metrics_from_frames(frame_results) if frame_results else {}
        current_metrics_source = "derived_from_current_frames" if frame_results else "not_available"

    regression_guard = build_regression_guard(
        baseline_path=args.baseline_report if baseline_report_data is not None else "",
        baseline_metrics=baseline_metrics,
        current_metrics=current_metrics,
        current_metrics_source=current_metrics_source,
    )

    output = {
        "input_mode": run["mode"],
        "pt_export_performed": False,
        "canonical_events_count": len(canonical_events),
        "assembled_hands_count": len(assembled_hands),
        "per_hand_report": per_hand_report,
        "summary_metrics": summary_metrics,
        "examples": examples,
        "hand_scoped_per_hand_report": hand_scoped_per_hand_report,
        "hand_scoped_summary_metrics": dict(hand_scoped.get("selected_hand_summary_metrics") or {}),
        "hand_scoped_examples": hand_scoped_examples,
        "hand_scoped_debug": hand_scoped,
        "regression_guard": regression_guard,
        "legacy_report_sections": {
            "hand_assembly": dict(assembly_report.get("hand_assembly") or {}),
            "action_assembly": dict(assembly_report.get("action_assembly") or {}),
            "stack_inside_hand": dict(assembly_report.get("stack_inside_hand") or {}),
            "chat_to_hand_coverage": dict(assembly_report.get("chat_to_hand_coverage") or {}),
            "preflop_inference_validation": dict(assembly_report.get("preflop_inference_validation") or {}),
            "chat_line_classification": dict(assembly_report.get("chat_line_classification") or {}),
        },
        "baseline_report_used": args.baseline_report if baseline_report_data is not None else None,
        "current_stage_report_used": args.current_stage_report if current_stage_report_data is not None else None,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(out_path),
                "summary_metrics": summary_metrics,
                "hand_scoped_summary_metrics": dict(hand_scoped.get("selected_hand_summary_metrics") or {}),
                "regression_status": regression_guard.get("status"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

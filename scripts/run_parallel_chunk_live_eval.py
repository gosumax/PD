#!/usr/bin/env python
"""Parallel 4-chunk runner with overlap-safe merge for short videos."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.frame_record import FrameResult
from app.inference import run_hand_inference_layer
from app.pipeline.hand_quality import annotate_hand_quality, build_hand_quality_summary
from app.pipeline.hand_aggregator import HandAggregator
from scripts import run_hand_assembly_live_eval as live_eval


DEFAULT_CHUNKS = 4
DEFAULT_OVERLAP_SEC = 4.0
DEFAULT_STEP_SEC = 0.5
DEFAULT_OUT_DIR = "debug/parallel_chunk_runs"
DEFAULT_MANUAL_NICK_ROI_PATH = live_eval.DEFAULT_MANUAL_NICK_ROI_PATH
DEFAULT_MANUAL_SEAT_ROI_PATH = live_eval.DEFAULT_MANUAL_SEAT_ROI_PATH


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


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _close_handle_safely(handle: Any) -> None:
    try:
        if handle is not None and not bool(handle.closed):
            handle.close()
    except Exception:
        pass


def _spawn_process_kwargs() -> Dict[str, Any]:
    if os.name == "nt":
        flag = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if int(flag) != 0:
            return {"creationflags": int(flag)}
        return {}
    return {"start_new_session": True}


def _terminate_process_tree(
    proc: subprocess.Popen[Any],
    *,
    terminate_timeout_sec: float = 3.0,
) -> Tuple[bool, str]:
    if proc.poll() is not None:
        return False, "already_exited"

    try:
        if os.name == "nt":
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=max(0.1, float(terminate_timeout_sec)))
                return True, "terminated"
            except subprocess.TimeoutExpired:
                pass
            subprocess.run(
                ["taskkill", "/PID", str(int(proc.pid)), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            return True, "killed_tree"

        try:
            pgid = os.getpgid(int(proc.pid))
        except Exception:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(int(pgid), signal.SIGTERM)
            except Exception:
                pass
        else:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=max(0.1, float(terminate_timeout_sec)))
            return True, "terminated"
        except subprocess.TimeoutExpired:
            pass

        if pgid is not None:
            try:
                os.killpg(int(pgid), signal.SIGKILL)
            except Exception:
                pass
        else:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        return True, "killed_tree"
    except Exception:
        return False, "terminate_failed"


def _normalize_stage_secs(payload: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not isinstance(payload, dict):
        return out
    for key, value in payload.items():
        fv = _safe_float(value)
        if fv is None:
            continue
        out[str(key)] = float(fv)
    return out


def _aggregate_stage_timings_from_chunks(chunk_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    totals: Dict[str, float] = defaultdict(float)
    maxima: Dict[str, float] = defaultdict(float)
    per_chunk: Dict[str, Dict[str, float]] = {}
    for row in list(chunk_rows or []):
        chunk_id = str(row.get("chunk_id") or "")
        stage_map = _normalize_stage_secs(row.get("stage_elapsed_sec"))
        if not stage_map:
            continue
        if chunk_id:
            per_chunk[chunk_id] = {k: float(round(v, 6)) for k, v in sorted(stage_map.items())}
        for stage, sec in stage_map.items():
            totals[str(stage)] = float(totals.get(str(stage), 0.0) + float(sec))
            maxima[str(stage)] = max(float(maxima.get(str(stage), 0.0)), float(sec))

    return {
        "total_sec_by_stage": {k: float(round(v, 6)) for k, v in sorted(totals.items())},
        "max_sec_by_stage": {k: float(round(v, 6)) for k, v in sorted(maxima.items())},
        "per_chunk_sec_by_stage": per_chunk,
    }


def _event_type(event: Dict[str, Any]) -> str:
    return str((event or {}).get("event_type") or "").strip().lower()


ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
WINNER_EVENT_TYPES = {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}
FORCED_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
POSTFLOP_STREETS = ("flop", "turn", "river")
POSTFLOP_RECOVERY_EVENT_TYPES = {"bets", "raises_to", "calls", "checks", "folds"}
POSTFLOP_PROVENANCE_CONFIRMED = "confirmed_direct"
POSTFLOP_PROVENANCE_FILLED_SEAT_MAP = "filled_from_seat_map"
POSTFLOP_PROVENANCE_DERIVED_ORDER = "derived_from_postflop_order"
POSTFLOP_PROVENANCE_DERIVED_SINGLE = "derived_from_single_remaining_candidate"
POSTFLOP_PROVENANCE_AMBIGUOUS = "ambiguous_unresolved"
ORDER_BASIS_LEVEL_CONFIRMED = "confirmed_order_basis"
ORDER_BASIS_LEVEL_USABLE_DERIVED = "usable_derived_order_basis"
ORDER_BASIS_LEVEL_WEAK = "weak_order_basis"
ORDER_BASIS_LEVEL_UNUSABLE = "unusable_order_basis"
ORDER_BASIS_LEVELS = (
    ORDER_BASIS_LEVEL_CONFIRMED,
    ORDER_BASIS_LEVEL_USABLE_DERIVED,
    ORDER_BASIS_LEVEL_WEAK,
    ORDER_BASIS_LEVEL_UNUSABLE,
)
ORDER_BASIS_USABLE_LEVELS = {
    ORDER_BASIS_LEVEL_CONFIRMED,
    ORDER_BASIS_LEVEL_USABLE_DERIVED,
    ORDER_BASIS_LEVEL_WEAK,
}
ORDER_BASIS_SAFE_DOWNSTREAM_LEVELS = {
    ORDER_BASIS_LEVEL_CONFIRMED,
    ORDER_BASIS_LEVEL_USABLE_DERIVED,
}
POSTFLOP_ORDER_BASIS_FAILURE_REASONS = (
    "missing_next_actor_pointer",
    "insufficient_street_local_active_seats",
    "bridge_conflict_denied_global_basis",
    "cycle_state_not_initialized",
    "street_transition_state_lost",
    "order_state_missing_from_source",
    "order_state_lost_during_merge",
    "order_state_denied_by_conflict_control",
    "order_state_poisoned_by_conflicting_anchors",
    "order_state_present_but_marked_unusable_too_aggressively",
)
POSTFLOP_MINIMAL_SAFE_MAX_RELAXED_CANDIDATES = 3
POSTFLOP_MINIMAL_SAFE_HEURISTIC_REASON = "postflop_minimal_safe_basis_relaxed_candidate_pool_guard"
BRIDGE_FORCED_ANCHOR_USAGE_BLOCKED_REASON = "disable_forced_anchor_usage_from_conflicted_bridge"


def _to_int_keyed_bool_map(payload: Any) -> Dict[int, bool]:
    out: Dict[int, bool] = {}
    if not isinstance(payload, dict):
        return out
    for key, value in payload.items():
        idx = _safe_int(key)
        if idx is None:
            continue
        out[int(idx)] = bool(value)
    return out


def _to_int_keyed_int_map(payload: Any) -> Dict[int, int]:
    out: Dict[int, int] = {}
    if not isinstance(payload, dict):
        return out
    for key, value in payload.items():
        idx = _safe_int(key)
        chips = _safe_int(value)
        if idx is None or chips is None:
            continue
        out[int(idx)] = int(chips)
    return out


def _to_int_keyed_str_map(payload: Any) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not isinstance(payload, dict):
        return out
    for key, value in payload.items():
        idx = _safe_int(key)
        player = str(value or "").strip()
        if idx is None or not player:
            continue
        out[int(idx)] = str(player)
    return out


def _normalize_order_basis_level(value: Any) -> str:
    text = str(value or "").strip()
    if text in ORDER_BASIS_LEVELS:
        return text
    return ORDER_BASIS_LEVEL_UNUSABLE


def _order_basis_level_is_usable(level: Any) -> bool:
    return _normalize_order_basis_level(level) in ORDER_BASIS_USABLE_LEVELS


def _order_basis_level_allows_safe_downstream(level: Any) -> bool:
    return _normalize_order_basis_level(level) in ORDER_BASIS_SAFE_DOWNSTREAM_LEVELS


def _order_basis_downstream_usage_mode(level: Any) -> str:
    normalized = _normalize_order_basis_level(level)
    if normalized == ORDER_BASIS_LEVEL_CONFIRMED:
        return "full"
    if normalized in {ORDER_BASIS_LEVEL_USABLE_DERIVED, ORDER_BASIS_LEVEL_WEAK}:
        return "bounded"
    return "blocked"


def _source_span_for_event_range(
    *,
    canonical_events: Sequence[Mapping[str, Any]],
    open_idx: Optional[int],
    end_idx: Optional[int],
) -> Dict[str, Any]:
    if open_idx is None or end_idx is None:
        return {
            "open_source_sec": None,
            "end_source_sec": None,
            "open_source_frame_index": None,
            "end_source_frame_index": None,
            "min_source_sec": None,
            "max_source_sec": None,
            "source_frame_indices": [],
        }

    left = max(0, int(open_idx))
    right = min(int(end_idx), max(0, len(canonical_events) - 1))
    if left > right:
        left, right = right, left
    span = list(canonical_events[left : right + 1])

    secs = [float(v) for v in (_safe_float(row.get("_source_video_sec")) for row in span) if v is not None]
    frames = [int(v) for v in (_safe_int(row.get("_source_frame_index")) for row in span) if v is not None]

    open_ev = dict(canonical_events[left]) if 0 <= left < len(canonical_events) else {}
    end_ev = dict(canonical_events[right]) if 0 <= right < len(canonical_events) else {}
    return {
        "open_source_sec": _safe_float(open_ev.get("_source_video_sec")),
        "end_source_sec": _safe_float(end_ev.get("_source_video_sec")),
        "open_source_frame_index": _safe_int(open_ev.get("_source_frame_index")),
        "end_source_frame_index": _safe_int(end_ev.get("_source_frame_index")),
        "min_source_sec": (float(min(secs)) if secs else None),
        "max_source_sec": (float(max(secs)) if secs else None),
        "source_frame_indices": sorted(set(frames)),
    }


def _trim_anchor_snapshot(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    row = dict(snapshot or {})
    trimmed: Dict[str, Any] = {}

    for key in (
        "bb_seat",
        "bb_confidence",
        "sb_seat",
        "sb_confidence",
        "street",
        "street_confidence",
        "current_pot",
        "pot_confidence",
        "action_highlight_seat",
        "action_highlight_confidence",
    ):
        if key in row:
            trimmed[key] = row.get(key)

    bet_map = _to_int_keyed_int_map(row.get("bet_amount_by_seat"))
    if bet_map:
        trimmed["bet_amount_by_seat"] = bet_map
    active_map = _to_int_keyed_bool_map(row.get("active_seat_signals"))
    if active_map:
        trimmed["active_seat_signals"] = active_map
    cards_map = _to_int_keyed_bool_map(row.get("cards_present_by_seat"))
    if cards_map:
        trimmed["cards_present_by_seat"] = cards_map
    issues = [str(v) for v in list(row.get("issues") or []) if str(v).strip()]
    if issues:
        trimmed["issues"] = sorted(set(issues))
    return trimmed


def _collect_derived_forced_anchors(hand: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int, int]] = set()

    for row in list(hand.get("forced_bets") or []):
        if not isinstance(row, dict):
            continue
        if not bool(row.get("inferred")):
            continue
        event_type = str(row.get("event_type") or "").strip().lower()
        seat_no = _safe_int(row.get("actor_seat"))
        amount = _safe_int(row.get("amount"))
        if event_type not in FORCED_EVENT_TYPES or seat_no is None or amount is None or int(amount) <= 0:
            continue
        sig = (event_type, int(seat_no), int(amount))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(
            {
                "event_type": event_type,
                "seat_no": int(seat_no),
                "amount": int(amount),
                "actor": str(row.get("actor") or "").strip() or None,
                "source": "hand_forced_bets_inferred",
            }
        )

    inference_layer = dict(hand.get("inference_layer") or {})
    for row in list(inference_layer.get("derived_events") or []):
        if not isinstance(row, dict):
            continue
        event_type = str(row.get("event_type") or "").strip().lower()
        seat_no = _safe_int(row.get("seat_no"))
        amount = _safe_int(row.get("amount"))
        if event_type not in FORCED_EVENT_TYPES or seat_no is None or amount is None or int(amount) <= 0:
            continue
        sig = (event_type, int(seat_no), int(amount))
        if sig in seen:
            continue
        seen.add(sig)
        out.append(
            {
                "event_type": event_type,
                "seat_no": int(seat_no),
                "amount": int(amount),
                "actor": str(row.get("actor") or "").strip() or None,
                "source": "inference_layer_derived",
            }
        )

    out.sort(key=lambda row: (str(row.get("event_type") or ""), int(row.get("seat_no") or 99)))
    return out


@dataclass(frozen=True)
class ChunkRange:
    chunk_index: int
    chunk_id: str
    base_start_sec: float
    base_end_sec: float
    start_sec: float
    end_sec: float
    overlap_left_sec: float
    overlap_right_sec: float


@dataclass(frozen=True)
class OverlapWindow:
    boundary_index: int
    split_sec: float
    start_sec: float
    end_sec: float


def probe_video(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0.0:
        fps = 25.0
    duration_sec = float(total_frames) / float(fps) if total_frames > 0 else 0.0
    return {
        "video_path": str(video_path),
        "fps": float(fps),
        "total_frames": int(total_frames),
        "duration_sec": float(duration_sec),
        "width": int(width),
        "height": int(height),
    }


def split_range_with_overlap(
    *,
    start_sec: float,
    end_sec: float,
    chunks: int = DEFAULT_CHUNKS,
    overlap_sec: float = DEFAULT_OVERLAP_SEC,
) -> List[ChunkRange]:
    if chunks <= 0:
        raise ValueError("chunks must be > 0")
    if end_sec <= start_sec:
        raise ValueError("end_sec must be > start_sec")
    if overlap_sec < 0:
        raise ValueError("overlap_sec must be >= 0")

    total = float(end_sec - start_sec)
    base_len = total / float(chunks)
    out: List[ChunkRange] = []
    for idx in range(chunks):
        base_start = float(start_sec + base_len * float(idx))
        base_end = float(start_sec + base_len * float(idx + 1))
        eff_start = base_start if idx == 0 else max(float(start_sec), base_start - float(overlap_sec))
        eff_end = base_end if idx == chunks - 1 else min(float(end_sec), base_end + float(overlap_sec))
        if eff_end <= eff_start:
            eff_end = min(float(end_sec), eff_start + 0.001)
        out.append(
            ChunkRange(
                chunk_index=idx + 1,
                chunk_id=f"chunk_{idx + 1:02d}",
                base_start_sec=float(round(base_start, 6)),
                base_end_sec=float(round(base_end, 6)),
                start_sec=float(round(eff_start, 6)),
                end_sec=float(round(eff_end, 6)),
                overlap_left_sec=float(round(base_start - eff_start, 6)),
                overlap_right_sec=float(round(eff_end - base_end, 6)),
            )
        )
    return out


def build_overlap_windows(
    *,
    chunks: List[ChunkRange],
    start_sec: float,
    end_sec: float,
    overlap_sec: float,
) -> List[OverlapWindow]:
    if len(chunks) <= 1:
        return []
    out: List[OverlapWindow] = []
    for idx in range(1, len(chunks)):
        split_sec = float(chunks[idx - 1].base_end_sec)
        left = max(float(start_sec), split_sec - float(overlap_sec))
        right = min(float(end_sec), split_sec + float(overlap_sec))
        if right <= left:
            continue
        out.append(
            OverlapWindow(
                boundary_index=idx,
                split_sec=float(round(split_sec, 6)),
                start_sec=float(round(left, 6)),
                end_sec=float(round(right, 6)),
            )
        )
    return out


def extract_keyframes_for_chunk(
    *,
    video_path: Path,
    out_dir: Path,
    fps: float,
    total_frames: int,
    start_sec: float,
    end_sec: float,
    step_sec: float,
    anchor_start_sec: float,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    if step_sec <= 0:
        raise ValueError("step_sec must be > 0")
    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = min(total_frames, int(round(end_sec * fps)))
    anchor_frame = max(0, int(round(anchor_start_sec * fps)))
    step_frames = max(1, int(round(step_sec * fps)))
    if end_frame <= start_frame:
        raise RuntimeError(f"Invalid frame range [{start_frame}, {end_frame})")

    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

    frame_idx = int(start_frame)
    key_idx = 0
    keyframes: List[Dict[str, Any]] = []

    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (int(frame_idx) - int(anchor_frame)) % int(step_frames) == 0:
            path = out_dir / f"key_{key_idx:04d}.png"
            cv2.imwrite(str(path), frame)
            keyframes.append(
                {
                    "local_index": int(key_idx + 1),
                    "source_frame_index": int(frame_idx),
                    "source_sec": float(round(float(frame_idx) / float(fps), 6)),
                    "path": str(path),
                }
            )
            key_idx += 1
            if progress_callback is not None:
                try:
                    progress_callback({
                        "stage": "decode",
                        "sample_ordinal": int(key_idx),
                        "source_frame_index": int(frame_idx),
                        "source_timestamp_sec": float(frame_idx) / float(fps),
                    })
                except Exception:
                    pass
        frame_idx += 1

    cap.release()
    return {
        "video_path": str(video_path),
        "start_sec": float(start_sec),
        "end_sec": float(end_sec),
        "start_frame": int(start_frame),
        "end_frame_exclusive": int(end_frame),
        "anchor_start_sec": float(anchor_start_sec),
        "anchor_frame": int(anchor_frame),
        "fps": float(fps),
        "step_sec": float(step_sec),
        "step_frames": int(step_frames),
        "saved_keyframes": int(len(keyframes)),
        "keyframes": keyframes,
    }


def _build_chat_block_trace_payload(
    *,
    parser_debug_dir: Path,
    keyframes: List[Dict[str, Any]],
    chunk: Dict[str, Any],
) -> Dict[str, Any]:
    keyframe_map: Dict[int, Dict[str, Any]] = {}
    for row in keyframes:
        if not isinstance(row, dict):
            continue
        local_idx = _safe_int(row.get("local_index"))
        if local_idx is None:
            continue
        keyframe_map[int(local_idx)] = dict(row)

    frames: List[Dict[str, Any]] = []
    for fp in sorted(parser_debug_dir.glob("*_result.json")):
        try:
            payload = _json_load(fp)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        parser_meta = payload.get("parser_meta")
        table_context = payload.get("table_context")
        if not isinstance(parser_meta, dict):
            continue
        if not isinstance(table_context, dict):
            table_context = {}
        frame_index = _safe_int(parser_meta.get("frame_index"))
        if frame_index is None:
            continue
        frame_index = int(frame_index)
        source_anchor = dict(keyframe_map.get(frame_index) or {})
        chat_debug = parser_meta.get("chat_reconstruction_debug")
        if not isinstance(chat_debug, dict):
            chat_debug = {}

        scanned_blocks = list(chat_debug.get("scanned_blocks") or [])
        changed_blocks = list(chat_debug.get("changed_blocks") or [])
        new_messages = list(chat_debug.get("new_messages") or [])
        dropped_as_seen = list(chat_debug.get("dropped_as_seen_messages") or [])
        continuation_stitches = list(chat_debug.get("continuation_stitches") or [])
        dedup_dropped = list(chat_debug.get("dedup_dropped_messages") or [])
        reconstructed_messages = list(chat_debug.get("reconstructed_messages") or [])

        frames.append(
            {
                "frame_index": frame_index,
                "result_file": fp.name,
                "source_frame_index": _safe_int(source_anchor.get("source_frame_index")),
                "source_sec": _safe_float(source_anchor.get("source_sec")),
                "scan_mode": str(chat_debug.get("scan_mode") or ""),
                "scanned_blocks": scanned_blocks,
                "changed_blocks": changed_blocks,
                "scan_stopped_on_block": str(chat_debug.get("scan_stopped_on_block") or "") or None,
                "minimum_bottom_blocks_scanned": _safe_int(chat_debug.get("minimum_bottom_blocks_scanned")) or 0,
                "overlap_count": _safe_int(chat_debug.get("overlap_count")) or 0,
                "scanned_block_line_counts": dict(chat_debug.get("scanned_block_line_counts") or {}),
                "scanned_block_raw_text": dict(chat_debug.get("scanned_block_raw_text") or {}),
                "scanned_block_raw_lines": dict(chat_debug.get("scanned_block_raw_lines") or {}),
                "scan_trace": list(chat_debug.get("scan_trace") or []),
                "ordered_block_lines": list(chat_debug.get("ordered_block_lines") or []),
                "ordered_visual_lines": list(chat_debug.get("ordered_visual_lines") or []),
                "reconstructed_messages": reconstructed_messages,
                "new_messages": new_messages,
                "dropped_as_seen_messages": dropped_as_seen,
                "continuation_stitches": continuation_stitches,
                "dedup_dropped_messages": dedup_dropped,
                "table_chat_reconstruction_lines": list(table_context.get("chat_reconstruction_lines") or []),
                "table_chat_reconstruction_new_lines": list(table_context.get("chat_reconstruction_new_lines") or []),
                "table_chat_events_count": int(len(list(table_context.get("chat_events") or []))),
            }
        )

    frames.sort(key=lambda row: (int(row.get("frame_index") or 0), str(row.get("result_file") or "")))
    return {
        "chunk_id": str(chunk.get("chunk_id") or ""),
        "chunk_index": _safe_int(chunk.get("chunk_index")),
        "range_sec": [_safe_float(chunk.get("start_sec")), _safe_float(chunk.get("end_sec"))],
        "base_range_sec": [_safe_float(chunk.get("base_start_sec")), _safe_float(chunk.get("base_end_sec"))],
        "frames_total": int(len(frames)),
        "frames_with_changed_blocks": int(sum(1 for row in frames if list(row.get("changed_blocks") or []))),
        "frames_with_new_messages": int(sum(1 for row in frames if list(row.get("new_messages") or []))),
        "frames_with_seen_drops": int(sum(1 for row in frames if list(row.get("dropped_as_seen_messages") or []))),
        "frames_with_continuation_stitch": int(sum(1 for row in frames if list(row.get("continuation_stitches") or []))),
        "frames": frames,
    }


def _build_chat_block_trace_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Chat Block Trace")
    lines.append("")
    lines.append(f"- chunk_id: {payload.get('chunk_id')}")
    lines.append(f"- chunk_index: {payload.get('chunk_index')}")
    lines.append(f"- range_sec: {payload.get('range_sec')}")
    lines.append(f"- base_range_sec: {payload.get('base_range_sec')}")
    lines.append(f"- frames_total: {payload.get('frames_total')}")
    lines.append(f"- frames_with_changed_blocks: {payload.get('frames_with_changed_blocks')}")
    lines.append(f"- frames_with_new_messages: {payload.get('frames_with_new_messages')}")
    lines.append(f"- frames_with_seen_drops: {payload.get('frames_with_seen_drops')}")
    lines.append(f"- frames_with_continuation_stitch: {payload.get('frames_with_continuation_stitch')}")
    lines.append("")

    for row in list(payload.get("frames") or []):
        frame_index = int(row.get("frame_index") or 0)
        source_sec = _safe_float(row.get("source_sec"))
        lines.append(f"## frame {frame_index:04d} @ {source_sec if source_sec is not None else 'n/a'} sec")
        lines.append(f"- result_file: {row.get('result_file')}")
        lines.append(f"- source_frame_index: {row.get('source_frame_index')}")
        lines.append(f"- scan_mode: {row.get('scan_mode')}")
        lines.append(f"- scanned_blocks: {row.get('scanned_blocks')}")
        lines.append(f"- changed_blocks: {row.get('changed_blocks')}")
        lines.append(f"- scan_stopped_on_block: {row.get('scan_stopped_on_block')}")
        lines.append(f"- minimum_bottom_blocks_scanned: {row.get('minimum_bottom_blocks_scanned')}")
        lines.append(f"- overlap_count: {row.get('overlap_count')}")
        lines.append(f"- new_messages_count: {len(list(row.get('new_messages') or []))}")
        lines.append(f"- dropped_as_seen_count: {len(list(row.get('dropped_as_seen_messages') or []))}")
        lines.append(f"- continuation_stitches_count: {len(list(row.get('continuation_stitches') or []))}")
        lines.append(f"- dedup_dropped_messages_count: {len(list(row.get('dedup_dropped_messages') or []))}")
        lines.append("- new_messages:")
        for msg in list(row.get("new_messages") or []):
            lines.append(f"  - {msg}")
        lines.append("- dropped_as_seen_messages:")
        for msg in list(row.get("dropped_as_seen_messages") or []):
            lines.append(f"  - {msg}")
        lines.append("- continuation_stitches:")
        for stitch in list(row.get("continuation_stitches") or []):
            if isinstance(stitch, dict):
                before = str(stitch.get("attached_to_message_before") or "")
                chunk = str(stitch.get("chunk_text") or "")
                after = str(stitch.get("attached_to_message_after") or "")
                lines.append(f"  - before={before} | chunk={chunk} | after={after}")
            else:
                lines.append(f"  - {stitch}")
        lines.append("- scan_trace:")
        for tr in list(row.get("scan_trace") or []):
            if not isinstance(tr, dict):
                lines.append(f"  - {tr}")
                continue
            lines.append(
                "  - "
                f"block={tr.get('block_id')} "
                f"order={tr.get('order_index')} "
                f"changed={tr.get('changed')} "
                f"stop_eligible_after_block={tr.get('stop_eligible_after_block')} "
                f"lines={tr.get('lines')}"
            )
        lines.append("- reconstructed_messages:")
        for msg in list(row.get("reconstructed_messages") or []):
            lines.append(f"  - {msg}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _extract_forensic_flags_from_hand(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for key in ("forensic_flags",):
        for row in list(hand.get(key) or []):
            if not isinstance(row, dict):
                continue
            code = str(row.get("code") or "").strip()
            context = row.get("context")
            stamp = json.dumps([code, context], ensure_ascii=False, sort_keys=True)
            if stamp in seen:
                continue
            seen.add(stamp)
            rows.append(dict(row))

    for key in ("rules_validation", "transition_validation"):
        block = hand.get(key)
        if not isinstance(block, dict):
            continue
        for row in list(block.get("forensic_flags") or []):
            if not isinstance(row, dict):
                continue
            code = str(row.get("code") or "").strip()
            context = row.get("context")
            stamp = json.dumps([code, context], ensure_ascii=False, sort_keys=True)
            if stamp in seen:
                continue
            seen.add(stamp)
            rows.append(dict(row))
    return rows


def _is_excluded_from_primary_count(hand: Dict[str, Any]) -> bool:
    if bool(hand.get("excluded_from_primary_count")):
        return True
    lifecycle = hand.get("lifecycle")
    if isinstance(lifecycle, dict) and bool(lifecycle.get("excluded_from_primary_count")):
        return True
    return False


def build_forensic_summary(
    *,
    assembled_hands: List[Dict[str, Any]],
    uncertain_overlap_cases: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    uncertain_cases = list(uncertain_overlap_cases or [])
    code_counter: Counter[str] = Counter()
    severity_counter: Counter[str] = Counter()
    code_counter_primary: Counter[str] = Counter()
    severity_counter_primary: Counter[str] = Counter()
    hands_with_forensic = 0
    hands_with_forensic_primary = 0
    primary_hands_total = 0
    excluded_edge_partial_hands_count = 0
    leading_partial_fragments_excluded_count = 0
    trailing_partial_fragments_excluded_count = 0
    flagged_hand_rows: List[Dict[str, Any]] = []
    flagged_primary_hand_rows: List[Dict[str, Any]] = []

    for idx, hand in enumerate(assembled_hands):
        hand_id = str(hand.get("hand_id") or "") or None
        flags = _extract_forensic_flags_from_hand(hand)
        excluded = _is_excluded_from_primary_count(hand)
        leading_partial = bool(hand.get("range_edge_leading_partial") or bool((hand.get("lifecycle") or {}).get("range_edge_leading_partial")))
        trailing_partial = bool(hand.get("range_edge_trailing_partial") or bool((hand.get("lifecycle") or {}).get("range_edge_trailing_partial")))
        if excluded:
            excluded_edge_partial_hands_count += 1
        else:
            primary_hands_total += 1
        if leading_partial:
            leading_partial_fragments_excluded_count += 1
        if trailing_partial:
            trailing_partial_fragments_excluded_count += 1
        if flags:
            hands_with_forensic += 1
            flagged_hand_rows.append(
                {
                    "hand_index": int(idx),
                    "hand_id": hand_id,
                    "forensic_flags_count": int(len(flags)),
                    "forensic_codes": sorted({str(row.get("code") or "") for row in flags if str(row.get("code") or "")}),
                }
            )
            if not excluded:
                hands_with_forensic_primary += 1
                flagged_primary_hand_rows.append(
                    {
                        "hand_index": int(idx),
                        "hand_id": hand_id,
                        "forensic_flags_count": int(len(flags)),
                        "forensic_codes": sorted({str(row.get("code") or "") for row in flags if str(row.get("code") or "")}),
                    }
                )
        for row in flags:
            code = str(row.get("code") or "").strip()
            severity = str(row.get("severity") or "unknown").strip().lower() or "unknown"
            if code:
                code_counter[code] += 1
            severity_counter[severity] += 1
            if not excluded:
                if code:
                    code_counter_primary[code] += 1
                severity_counter_primary[severity] += 1

    return {
        "hands_total": int(len(assembled_hands)),
        "hands_primary_total": int(primary_hands_total),
        "excluded_edge_partial_hands_count": int(excluded_edge_partial_hands_count),
        "leading_partial_fragments_excluded_count": int(leading_partial_fragments_excluded_count),
        "trailing_partial_fragments_excluded_count": int(trailing_partial_fragments_excluded_count),
        "hands_with_forensic_flags": int(hands_with_forensic),
        "forensic_flags_total": int(sum(code_counter.values())),
        "forensic_flags_by_code": {k: int(v) for k, v in sorted(code_counter.items())},
        "forensic_flags_by_severity": {k: int(v) for k, v in sorted(severity_counter.items())},
        "hands_with_forensic_flags_primary": int(hands_with_forensic_primary),
        "forensic_flags_total_primary": int(sum(code_counter_primary.values())),
        "forensic_flags_by_code_primary": {k: int(v) for k, v in sorted(code_counter_primary.items())},
        "forensic_flags_by_severity_primary": {k: int(v) for k, v in sorted(severity_counter_primary.items())},
        "flagged_hands": flagged_hand_rows,
        "flagged_primary_hands": flagged_primary_hand_rows,
        "uncertain_overlap_cases_count": int(len(uncertain_cases)),
        "uncertain_overlap_cases": uncertain_cases,
        "metadata": dict(metadata or {}),
    }


def _build_live_eval_report(
    *,
    input_mode: str,
    canonical_events: List[Dict[str, Any]],
    assembled_hands: List[Dict[str, Any]],
    assembly_report: Dict[str, Any],
    merge_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    per_hand_report = annotate_hand_quality([live_eval._build_hand_row(hand, canonical_events) for hand in assembled_hands])
    quality_summary = build_hand_quality_summary(per_hand_report)
    summary_metrics = live_eval.build_summary_metrics(per_hand_report, assembly_report)
    summary_metrics.update(dict(quality_summary.get("summary_metrics") or {}))
    examples = live_eval.build_examples(per_hand_report)
    hand_scoped = live_eval._build_hand_scoped_payload(canonical_events, assembled_hands, assembly_report)
    hand_scoped_per_hand_report = (
        annotate_hand_quality([dict(hand_scoped["selected_hand_report"])])
        if isinstance(hand_scoped.get("selected_hand_report"), dict)
        else []
    )
    hand_scoped_quality_summary = build_hand_quality_summary(hand_scoped_per_hand_report)
    hand_scoped_summary_metrics = dict(hand_scoped.get("selected_hand_summary_metrics") or {})
    hand_scoped_summary_metrics.update(dict(hand_scoped_quality_summary.get("summary_metrics") or {}))
    hand_scoped_examples = live_eval.build_examples(hand_scoped_per_hand_report)
    hand_assembly = dict(assembly_report.get("hand_assembly") or {})
    primary_hands_count = int(
        hand_assembly.get("primary_hands_count")
        or sum(1 for hand in assembled_hands if not _is_excluded_from_primary_count(hand))
    )
    leading_partial_fragments_excluded_count = int(
        hand_assembly.get("leading_partial_fragments_excluded_count")
        or sum(1 for hand in assembled_hands if bool(hand.get("range_edge_leading_partial")))
    )
    trailing_partial_fragments_excluded_count = int(
        hand_assembly.get("trailing_partial_fragments_excluded_count")
        or sum(1 for hand in assembled_hands if bool(hand.get("range_edge_trailing_partial")))
    )
    return {
        "input_mode": input_mode,
        "pt_export_performed": False,
        "canonical_events_count": int(len(canonical_events)),
        "assembled_hands_count": int(len(assembled_hands)),
        "primary_hands_count": int(primary_hands_count),
        "range_edge_filtering": {
            "raw_hands_count": int(len(assembled_hands)),
            "primary_hands_count": int(primary_hands_count),
            "excluded_edge_partial_hands_count": int(
                max(0, int(len(assembled_hands)) - int(primary_hands_count))
            ),
            "leading_partial_fragments_excluded_count": int(leading_partial_fragments_excluded_count),
            "trailing_partial_fragments_excluded_count": int(trailing_partial_fragments_excluded_count),
        },
        "per_hand_report": per_hand_report,
        "summary_metrics": summary_metrics,
        "quality_summary": quality_summary,
        "examples": examples,
        "hand_scoped_per_hand_report": hand_scoped_per_hand_report,
        "hand_scoped_summary_metrics": hand_scoped_summary_metrics,
        "hand_scoped_quality_summary": hand_scoped_quality_summary,
        "hand_scoped_examples": hand_scoped_examples,
        "hand_scoped_debug": hand_scoped,
        "legacy_report_sections": {
            "hand_assembly": dict(assembly_report.get("hand_assembly") or {}),
            "action_assembly": dict(assembly_report.get("action_assembly") or {}),
            "stack_inside_hand": dict(assembly_report.get("stack_inside_hand") or {}),
            "chat_to_hand_coverage": dict(assembly_report.get("chat_to_hand_coverage") or {}),
            "preflop_inference_validation": dict(assembly_report.get("preflop_inference_validation") or {}),
            "postflop_actor_recovery": dict(assembly_report.get("postflop_actor_recovery") or {}),
            "structural_validation": dict(assembly_report.get("structural_validation") or {}),
            "unknown_actor_resolution": dict(assembly_report.get("unknown_actor_resolution") or {}),
            "chat_line_classification": dict(assembly_report.get("chat_line_classification") or {}),
        },
        "merge_metadata": dict(merge_metadata or {}),
    }


def _event_actor(event: Dict[str, Any]) -> str:
    return (
        str(event.get("nick_resolved") or "").strip()
        or str(event.get("nick_raw") or "").strip()
        or str(event.get("actor") or "").strip()
    )


def _event_signature(event: Dict[str, Any]) -> Tuple[Any, ...]:
    line_hash = str(event.get("line_hash") or "").strip()
    if not line_hash:
        raw_line = str(event.get("raw_line") or event.get("raw_text") or "").strip().lower()
        line_hash = raw_line
    return (
        str(event.get("hand_id") or ""),
        str(event.get("event_type") or "").strip().lower(),
        str(event.get("street") or "").strip().lower(),
        str(_event_actor(event)).strip().lower(),
        _safe_int(event.get("amount")),
        _safe_int(event.get("line_index")),
        line_hash,
    )


def _anchor_event_for_chunk(
    *,
    event: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    chunk_index: int,
    chunk_id: str,
    base_start_sec: float,
    base_end_sec: float,
) -> Dict[str, Any]:
    row = dict(event)
    merge_frame_pos = _safe_int(row.get("_merge_frame_pos"))
    source_anchor: Dict[str, Any] = {}
    if merge_frame_pos is not None and 0 <= merge_frame_pos < len(keyframes):
        source_anchor = dict(keyframes[int(merge_frame_pos)])
    source_sec = _safe_float(source_anchor.get("source_sec"))
    source_frame_idx = _safe_int(source_anchor.get("source_frame_index"))
    is_overlap = False
    if source_sec is not None:
        is_overlap = not (float(base_start_sec) <= float(source_sec) < float(base_end_sec))
    row["_source_chunk_index"] = int(chunk_index)
    row["_source_chunk_id"] = str(chunk_id)
    row["_source_frame_index"] = source_frame_idx
    row["_source_video_sec"] = source_sec
    row["_source_event_pos"] = _safe_int(row.get("_merge_event_pos"))
    row["_source_is_overlap"] = bool(is_overlap)
    row["_source_anchor"] = {
        "source_frame_index": source_frame_idx,
        "source_video_sec": source_sec,
        "chunk_index": int(chunk_index),
        "chunk_id": str(chunk_id),
        "is_overlap": bool(is_overlap),
    }
    return row


def _build_chunk_inference_bridge_payload(
    *,
    assembled_hands: Sequence[Mapping[str, Any]],
    canonical_events: Sequence[Mapping[str, Any]],
    chunk: Mapping[str, Any],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    skipped_empty_rows = 0

    for hand_index, hand in enumerate(list(assembled_hands or [])):
        if not isinstance(hand, dict):
            continue
        boundary = live_eval._derive_hand_boundary(hand, len(canonical_events))
        open_idx = _safe_int(boundary.get("open_event_index"))
        end_idx = _safe_int(boundary.get("end_event_index_inclusive"))
        source_span = _source_span_for_event_range(
            canonical_events=canonical_events,
            open_idx=open_idx,
            end_idx=end_idx,
        )

        table_anchor = dict(hand.get("table_anchor_signals") or {})
        inference_layer = dict(hand.get("inference_layer") or {})
        inference_reports = dict(inference_layer.get("reports") or {})
        table_bridge = dict(inference_reports.get("table_anchor_bridge") or {})
        inference_state = dict(inference_layer.get("state") or {})
        positions_report = dict(inference_reports.get("positions_and_order") or {})

        seat_to_player = _to_int_keyed_str_map(inference_state.get("seat_to_player") or hand.get("seat_map") or {})
        active_seats = sorted({int(v) for v in list(inference_state.get("active_seats") or []) if _safe_int(v) is not None})
        if not active_seats and seat_to_player:
            active_names = {
                str(v).strip()
                for v in list(hand.get("active_players_at_hand_start") or [])
                if str(v).strip()
            }
            if active_names:
                active_seats = sorted({int(seat) for seat, name in seat_to_player.items() if str(name).strip() in active_names})

        bb_seat = _safe_int(inference_state.get("bb_seat"))
        if bb_seat is None:
            bb_seat = _safe_int(table_anchor.get("bb_seat"))
        sb_seat = _safe_int(inference_state.get("sb_seat"))
        if sb_seat is None:
            sb_seat = _safe_int(table_anchor.get("sb_seat"))

        bb_amount = _safe_int(inference_state.get("bb_amount"))
        sb_amount = _safe_int(inference_state.get("sb_amount"))
        if bb_amount is None:
            bb_amount = _safe_int((hand.get("blinds") or {}).get("big_blind"))
        if sb_amount is None:
            sb_amount = _safe_int((hand.get("blinds") or {}).get("small_blind"))
        bet_amount_by_seat = _to_int_keyed_int_map(table_anchor.get("bet_amount_by_seat"))
        if bb_amount is None and bb_seat is not None:
            bb_amount = _safe_int(bet_amount_by_seat.get(int(bb_seat)))
        if sb_amount is None and sb_seat is not None:
            sb_amount = _safe_int(bet_amount_by_seat.get(int(sb_seat)))

        active_seat_signals = _to_int_keyed_bool_map(table_anchor.get("active_seat_signals"))
        derived_forced_anchors = _collect_derived_forced_anchors(hand)

        anchor_by_source_frame_index: Dict[int, Dict[str, Any]] = {}
        by_merge = dict(table_anchor.get("by_merge_frame_pos") or {})
        for key, snapshot in by_merge.items():
            merge_pos = _safe_int(key)
            if merge_pos is None or not isinstance(snapshot, dict):
                continue
            if merge_pos < 0 or merge_pos >= len(canonical_events):
                continue
            source_frame_idx = _safe_int(canonical_events[int(merge_pos)].get("_source_frame_index"))
            if source_frame_idx is None:
                continue
            trimmed = _trim_anchor_snapshot(snapshot)
            if not trimmed:
                continue
            if int(source_frame_idx) not in anchor_by_source_frame_index:
                anchor_by_source_frame_index[int(source_frame_idx)] = trimmed

        row_issues = sorted(
            {
                str(v).strip()
                for v in (
                    list(table_anchor.get("issues") or [])
                    + list(table_bridge.get("issues") or [])
                )
                if str(v).strip()
            }
        )
        row_usable = bool(
            bool(table_bridge.get("used"))
            or bb_seat is not None
            or sb_seat is not None
            or len(active_seats) >= 2
            or bool(active_seat_signals)
            or bool(bet_amount_by_seat)
            or bool(derived_forced_anchors)
            or bool(anchor_by_source_frame_index)
        )
        if not row_usable:
            skipped_empty_rows += 1
            continue

        rows.append(
            {
                "chunk_index": _safe_int(chunk.get("chunk_index")),
                "chunk_id": str(chunk.get("chunk_id") or ""),
                "hand_index": int(hand_index),
                "hand_id": str(hand.get("hand_id") or "") or None,
                "boundary": {
                    "open_event_index": open_idx,
                    "end_event_index_inclusive": end_idx,
                    "close_reason": str(boundary.get("close_reason") or ""),
                },
                "source_window": {
                    "open_source_sec": source_span.get("open_source_sec"),
                    "end_source_sec": source_span.get("end_source_sec"),
                    "min_source_sec": source_span.get("min_source_sec"),
                    "max_source_sec": source_span.get("max_source_sec"),
                    "open_source_frame_index": source_span.get("open_source_frame_index"),
                    "end_source_frame_index": source_span.get("end_source_frame_index"),
                    "source_frame_indices": list(source_span.get("source_frame_indices") or []),
                },
                "table_anchor_used": bool(table_bridge.get("used")),
                "table_anchor_issues": row_issues,
                "bb_seat": bb_seat,
                "sb_seat": sb_seat,
                "bb_amount": bb_amount,
                "sb_amount": sb_amount,
                "seat_to_player": seat_to_player,
                "active_seats": active_seats,
                "active_seat_signals": active_seat_signals,
                "bet_amount_by_seat": bet_amount_by_seat,
                "derived_forced_anchors": derived_forced_anchors,
                "preflop_unlock": {
                    "next_actor_seat": _safe_int(inference_state.get("next_actor_seat")),
                    "preflop_first_actor_seat": _safe_int(positions_report.get("preflop_first_actor_seat")),
                },
                "anchor_by_source_frame_index": anchor_by_source_frame_index,
            }
        )

    return {
        "version": "chunk_inference_bridge_v1",
        "rows_count": int(len(rows)),
        "skipped_empty_rows_count": int(skipped_empty_rows),
        "rows": rows,
    }


def run_worker(chunk_json_path: Path) -> int:
    cfg = _json_load(chunk_json_path)
    chunk = dict(cfg.get("chunk") or {})
    out_dir = Path(str(cfg["chunk_dir"]))
    keyframes_dir = out_dir / "keyframes"
    parser_debug_dir = out_dir / "live_eval_parser_debug"
    canonical_path = out_dir / "canonical.json"
    live_eval_path = out_dir / "live_eval_report.json"
    forensic_path = out_dir / "forensic_summary.json"
    manifest_path = out_dir / "chunk_manifest.json"

    started = time.perf_counter()
    extract_started = time.perf_counter()

    video_path = Path(str(cfg["video_path"]))
    fps = float(cfg["video_probe"]["fps"])
    total_frames = int(cfg["video_probe"]["total_frames"])

    ingest = extract_keyframes_for_chunk(
        video_path=video_path,
        out_dir=keyframes_dir,
        fps=fps,
        total_frames=total_frames,
        start_sec=float(chunk["start_sec"]),
        end_sec=float(chunk["end_sec"]),
        step_sec=float(cfg["step_sec"]),
        anchor_start_sec=float(cfg["overall_start_sec"]),
    )
    extract_elapsed = time.perf_counter() - extract_started

    transition_patch_enabled = str(cfg.get("transition_patch", "on")).strip().lower() == "on"
    manual_roi_path, manual_seat_roi_path = live_eval.resolve_manual_paths(
        str(cfg.get("manual_roi_path") or DEFAULT_MANUAL_NICK_ROI_PATH),
        str(cfg.get("manual_seat_roi_path") or DEFAULT_MANUAL_SEAT_ROI_PATH),
    )
    live_eval.force_runtime(manual_roi_path, manual_seat_roi_path, transition_patch=transition_patch_enabled)

    parse_started = time.perf_counter()
    keyframes = [Path(str(row["path"])) for row in list(ingest.get("keyframes") or [])]
    frame_results = live_eval.parse_keyframes(
        keyframes,
        manual_roi_path=manual_roi_path,
        manual_seat_roi_path=manual_seat_roi_path,
        debug_mode=bool(cfg.get("debug_mode", False)),
        debug_dir=str(parser_debug_dir),
    )
    parse_elapsed = time.perf_counter() - parse_started
    chat_trace_artifacts: Dict[str, str] = {}
    if bool(cfg.get("dump_chat_block_trace", False)) and parser_debug_dir.exists():
        trace_payload = _build_chat_block_trace_payload(
            parser_debug_dir=parser_debug_dir,
            keyframes=list(ingest.get("keyframes") or []),
            chunk=chunk,
        )
        trace_json_path = out_dir / "chat_block_debug.json"
        trace_md_path = out_dir / "chat_block_debug.md"
        _json_dump(trace_json_path, trace_payload)
        trace_md_path.write_text(_build_chat_block_trace_markdown(trace_payload), encoding="utf-8")
        chat_trace_artifacts = {
            "chat_block_debug_json": str(trace_json_path),
            "chat_block_debug_md": str(trace_md_path),
        }

    aggregate_started = time.perf_counter()
    aggregated = live_eval.aggregate_frame_results(frame_results)
    aggregate_elapsed = time.perf_counter() - aggregate_started
    canonical_events_raw = list(aggregated.get("canonical_events") or [])
    assembled_hands = list(aggregated.get("assembled_hands") or [])
    assembly_report = dict(aggregated.get("assembly_report") or {})
    runtime_timing = dict(assembly_report.get("runtime_timing") or {})
    hand_assembler_stage_sec = _normalize_stage_secs(runtime_timing.get("stages_sec"))
    table_anchor_runtime_block = dict(runtime_timing.get("table_anchor") or {})
    table_anchor_timing = dict(table_anchor_runtime_block.get("timing") or table_anchor_runtime_block)
    table_anchor_stage_sec = _normalize_stage_secs(table_anchor_timing.get("stages_sec"))

    stage_timing: Dict[str, float] = {
        "frame_extraction_sec": float(round(extract_elapsed, 6)),
        "parse_keyframes_ocr_chat_sec": float(round(parse_elapsed, 6)),
        "worker_aggregate_total_sec": float(round(aggregate_elapsed, 6)),
        "merge_dedup_worker_sec": float(round(_safe_float(runtime_timing.get("merge_dedup_worker_sec")) or 0.0, 6)),
        "table_anchor_extraction_sec": float(round(_safe_float(runtime_timing.get("table_anchor_extraction_sec")) or 0.0, 6)),
        "table_anchor_roi_image_loading_sec": float(round(table_anchor_stage_sec.get("roi_image_loading_sec", 0.0), 6)),
        "table_anchor_roi_cropping_sec": float(round(table_anchor_stage_sec.get("roi_cropping_sec", 0.0), 6)),
        "table_anchor_numeric_ocr_sec": float(round(table_anchor_stage_sec.get("numeric_ocr_sec", 0.0), 6)),
        "table_anchor_marker_detection_sec": float(round(table_anchor_stage_sec.get("marker_detection_sec", 0.0), 6)),
        "table_anchor_marker_text_ocr_sec": float(round(table_anchor_stage_sec.get("marker_text_ocr_sec", 0.0), 6)),
        "hand_assembly_sec": float(round(_safe_float(runtime_timing.get("hand_assembly_total_sec")) or 0.0, 6)),
        "run_hand_inference_layer_sec": float(round(hand_assembler_stage_sec.get("run_hand_inference_layer_sec", 0.0), 6)),
    }
    anchored_events = [
        _anchor_event_for_chunk(
            event=event,
            keyframes=list(ingest.get("keyframes") or []),
            chunk_index=int(chunk["chunk_index"]),
            chunk_id=str(chunk["chunk_id"]),
            base_start_sec=float(chunk["base_start_sec"]),
            base_end_sec=float(chunk["base_end_sec"]),
        )
        for event in canonical_events_raw
        if isinstance(event, dict)
    ]
    chunk_inference_bridge = _build_chunk_inference_bridge_payload(
        assembled_hands=assembled_hands,
        canonical_events=anchored_events,
        chunk=chunk,
    )

    live_output = _build_live_eval_report(
        input_mode="parallel_chunk_worker",
        canonical_events=anchored_events,
        assembled_hands=assembled_hands,
        assembly_report=assembly_report,
        merge_metadata={
            "chunk_index": int(chunk["chunk_index"]),
            "chunk_id": str(chunk["chunk_id"]),
            "chunk_base_range_sec": [float(chunk["base_start_sec"]), float(chunk["base_end_sec"])],
            "chunk_effective_range_sec": [float(chunk["start_sec"]), float(chunk["end_sec"])],
            "step_sec": float(cfg["step_sec"]),
            "overlap_sec": float(cfg["overlap_sec"]),
        },
    )

    forensic_summary = build_forensic_summary(
        assembled_hands=assembled_hands,
        metadata={
            "chunk_index": int(chunk["chunk_index"]),
            "chunk_id": str(chunk["chunk_id"]),
            "range_sec": [float(chunk["start_sec"]), float(chunk["end_sec"])],
        },
    )

    report_write_started = time.perf_counter()
    canonical_payload = {
        "chunk": chunk,
        "video_path": str(video_path),
        "step_sec": float(cfg["step_sec"]),
        "canonical_events_count": int(len(anchored_events)),
        "canonical_events": anchored_events,
        "chunk_inference_bridge": chunk_inference_bridge,
    }

    _json_dump(canonical_path, canonical_payload)
    _json_dump(live_eval_path, live_output)
    _json_dump(forensic_path, forensic_summary)
    report_write_elapsed = time.perf_counter() - report_write_started
    stage_timing["json_report_writing_sec"] = float(round(report_write_elapsed, 6))

    total_elapsed = time.perf_counter() - started
    chunk_manifest = {
        "chunk": chunk,
        "video_path": str(video_path),
        "step_sec": float(cfg["step_sec"]),
        "overlap_sec": float(cfg["overlap_sec"]),
        "manual_roi_path": str(manual_roi_path),
        "manual_seat_roi_path": str(manual_seat_roi_path),
        "transition_patch": str(cfg.get("transition_patch", "on")),
        "ingest": ingest,
        "timing": {
            "extract_sec": float(round(extract_elapsed, 3)),
            "parse_sec": float(round(parse_elapsed, 3)),
            "total_sec": float(round(total_elapsed, 3)),
            "aggregate_sec": float(round(aggregate_elapsed, 3)),
            "write_reports_sec": float(round(report_write_elapsed, 3)),
            "stages_sec": stage_timing,
            "table_anchor_timing": table_anchor_timing,
            "table_anchor_runtime": table_anchor_runtime_block,
            "hand_assembler_timing": {
                "total_sec": float(round(_safe_float(runtime_timing.get("total_sec")) or 0.0, 6)),
                "stages_sec": hand_assembler_stage_sec,
                "hands_finalized": int(runtime_timing.get("hands_finalized") or 0),
                "per_hand_finalize_summary": list(runtime_timing.get("per_hand_finalize_summary") or []),
            },
        },
        "frames_processed": int(len(keyframes)),
        "canonical_events_count": int(len(anchored_events)),
        "assembled_hands_count": int(len(assembled_hands)),
        "chunk_inference_bridge_rows_count": int(chunk_inference_bridge.get("rows_count") or 0),
        "artifacts": {
            "canonical_json": str(canonical_path),
            "live_eval_report_json": str(live_eval_path),
            "forensic_summary_json": str(forensic_path),
            "chunk_manifest_json": str(manifest_path),
            "stdout_log": str(out_dir / "stdout.log"),
            "stderr_log": str(out_dir / "stderr.log"),
            **chat_trace_artifacts,
        },
    }
    _json_dump(manifest_path, chunk_manifest)
    print(
        json.dumps(
            {
                "status": "ok",
                "chunk_id": chunk["chunk_id"],
                "frames_processed": len(keyframes),
                "canonical_events_count": len(anchored_events),
                "assembled_hands_count": len(assembled_hands),
                "elapsed_sec": round(total_elapsed, 3),
                "stage_timing": {k: round(v, 3) for k, v in stage_timing.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0


def _build_pseudo_frame_results_for_merge(all_events: List[Dict[str, Any]]) -> Tuple[List[FrameResult], Dict[int, Dict[str, Any]], int]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    fallback_index = 1_000_000_000
    for row in all_events:
        source_frame = _safe_int(row.get("_source_frame_index"))
        if source_frame is None:
            source_frame = fallback_index
            fallback_index += 1
        grouped[int(source_frame)].append(dict(row))

    frame_results: List[FrameResult] = []
    frame_anchor_map: Dict[int, Dict[str, Any]] = {}
    source_frame_sorted = sorted(grouped.keys())
    for merge_frame_pos, source_frame_idx in enumerate(source_frame_sorted):
        rows = sorted(
            grouped[source_frame_idx],
            key=lambda ev: (
                _safe_int(ev.get("_source_chunk_index")) or 999,
                _safe_int(ev.get("_source_event_pos")) or 999999,
                _event_type(ev),
                _event_signature(ev),
            ),
        )
        source_secs = [float(v) for v in (_safe_float(ev.get("_source_video_sec")) for ev in rows) if v is not None]
        chunk_indices = sorted(
            {
                int(v)
                for v in (_safe_int(ev.get("_source_chunk_index")) for ev in rows)
                if v is not None
            }
        )
        overlap_flags = [bool(ev.get("_source_is_overlap")) for ev in rows]
        source_sec = float(min(source_secs)) if source_secs else None
        frame_anchor_map[int(merge_frame_pos)] = {
            "source_frame_index": int(source_frame_idx),
            "source_video_sec": source_sec,
            "source_chunk_indices": chunk_indices,
            "source_is_overlap": bool(any(overlap_flags)),
        }
        frame_results.append(
            FrameResult(
                parser_meta={
                    "frame_index": int(merge_frame_pos + 1),
                    "image_path": f"synthetic://frame/{source_frame_idx}",
                },
                table_context={
                    "chat_events": rows,
                },
            )
        )
    return frame_results, frame_anchor_map, int(len(source_frame_sorted))


def _anchor_merged_events(
    events: List[Dict[str, Any]],
    frame_anchor_map: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in events:
        event = dict(row)
        merge_frame_pos = _safe_int(event.get("_merge_frame_pos"))
        anchor = dict(frame_anchor_map.get(int(merge_frame_pos)) or {}) if merge_frame_pos is not None else {}
        if anchor:
            event["_source_frame_index"] = int(anchor.get("source_frame_index"))
            event["_source_video_sec"] = anchor.get("source_video_sec")
            event["_source_chunk_indices"] = list(anchor.get("source_chunk_indices") or [])
            event["_source_is_overlap"] = bool(anchor.get("source_is_overlap"))
        out.append(event)
    return out


def _hand_boundary_sec_from_event(
    canonical_events: List[Dict[str, Any]],
    event_index: Optional[int],
) -> Optional[float]:
    idx = _safe_int(event_index)
    if idx is None or idx < 0 or idx >= len(canonical_events):
        return None
    return _safe_float(canonical_events[idx].get("_source_video_sec"))


def detect_uncertain_overlap_cases(
    *,
    assembled_hands: List[Dict[str, Any]],
    canonical_events: List[Dict[str, Any]],
    overlap_windows: List[OverlapWindow],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for hand_index, hand in enumerate(assembled_hands):
        boundary = live_eval._derive_hand_boundary(hand, len(canonical_events))
        open_idx = _safe_int(boundary.get("open_event_index"))
        end_idx = _safe_int(boundary.get("end_event_index_inclusive"))
        open_sec = _hand_boundary_sec_from_event(canonical_events, open_idx)
        end_sec = _hand_boundary_sec_from_event(canonical_events, end_idx)
        touched: List[Dict[str, Any]] = []
        for window in overlap_windows:
            w_start = float(window.start_sec)
            w_end = float(window.end_sec)
            open_hit = open_sec is not None and w_start <= open_sec <= w_end
            end_hit = end_sec is not None and w_start <= end_sec <= w_end
            interval_hit = (
                open_sec is not None
                and end_sec is not None
                and max(open_sec, w_start) <= min(end_sec, w_end)
            )
            if open_hit or end_hit or interval_hit:
                touched.append(
                    {
                        "boundary_index": int(window.boundary_index),
                        "split_sec": float(window.split_sec),
                        "window_start_sec": float(window.start_sec),
                        "window_end_sec": float(window.end_sec),
                        "open_hit": bool(open_hit),
                        "end_hit": bool(end_hit),
                        "interval_hit": bool(interval_hit),
                    }
                )
        if not touched:
            continue
        flags = _extract_forensic_flags_from_hand(hand)
        out.append(
            {
                "hand_index": int(hand_index),
                "hand_id": str(hand.get("hand_id") or "") or None,
                "open_event_index": open_idx,
                "end_event_index_inclusive": end_idx,
                "open_sec": open_sec,
                "end_sec": end_sec,
                "close_reason": str(boundary.get("close_reason") or ""),
                "overlap_windows": touched,
                "forensic_flags_count": int(len(flags)),
                "forensic_codes": sorted({str(row.get("code") or "") for row in flags if str(row.get("code") or "")}),
                "reason": "hand_boundary_intersects_overlap_window",
            }
        )
    return out


def _intervals_overlap(
    left_min: Optional[float],
    left_max: Optional[float],
    right_min: Optional[float],
    right_max: Optional[float],
) -> bool:
    if left_min is None or left_max is None or right_min is None or right_max is None:
        return False
    return bool(max(float(left_min), float(right_min)) <= min(float(left_max), float(right_max)))


def _is_ephemeral_hand_id(value: Any) -> bool:
    hand_id = str(value or "").strip().lower()
    if not hand_id:
        return True
    if re.fullmatch(r"\d{1,10}", hand_id):
        return True
    if re.fullmatch(r"[a-z]{1,16}[_-]\d{1,8}", hand_id):
        return True
    if re.fullmatch(r"(?:h|hand)[_-]?\d{1,8}", hand_id):
        return True
    return bool(len(hand_id) < 6)


def _bridge_row_temporally_near_hand(
    *,
    hand_open_frame: Optional[int],
    hand_min_sec: Optional[float],
    hand_max_sec: Optional[float],
    row_source_window: Mapping[str, Any],
) -> bool:
    row_open_frame = _safe_int(row_source_window.get("open_source_frame_index"))
    if hand_open_frame is not None and row_open_frame is not None:
        if abs(int(row_open_frame) - int(hand_open_frame)) <= 140:
            return True

    row_open_sec = _safe_float(row_source_window.get("open_source_sec"))
    if hand_min_sec is not None and hand_max_sec is not None and row_open_sec is not None:
        if (float(hand_min_sec) - 6.0) <= float(row_open_sec) <= (float(hand_max_sec) + 6.0):
            return True

    return _intervals_overlap(
        hand_min_sec,
        hand_max_sec,
        _safe_float(row_source_window.get("min_source_sec")),
        _safe_float(row_source_window.get("max_source_sec")),
    )


def _bridge_row_merge_reliability_score(row: Mapping[str, Any]) -> float:
    score = 0.42
    if bool(row.get("table_anchor_used")):
        score += 0.12
    if _safe_int(row.get("bb_seat")) is not None and _safe_int(row.get("sb_seat")) is not None:
        score += 0.12
    active_count = int(
        len(
            [
                int(v)
                for v in list(row.get("active_seats") or [])
                if _safe_int(v) is not None
            ]
        )
    )
    if active_count >= 2:
        score += 0.09
    else:
        score -= 0.08
    seat_map_count = int(len(_to_int_keyed_str_map(row.get("seat_to_player"))))
    if seat_map_count >= 2:
        score += 0.07
    forced_count = int(len([v for v in list(row.get("derived_forced_anchors") or []) if isinstance(v, dict)]))
    if forced_count > 0:
        score += 0.04
    issue_count = int(len([str(v) for v in list(row.get("table_anchor_issues") or []) if str(v).strip()]))
    score -= min(0.32, float(issue_count) * 0.06)
    return float(round(max(0.08, min(1.15, score)), 4))


def _bridge_row_selection_rank(
    *,
    row: Mapping[str, Any],
    hand_frames: Set[int],
    hand_open_frame: Optional[int],
    hand_open_sec: Optional[float],
) -> Tuple[int, float, int, float, int]:
    source_window = dict(row.get("source_window") or {})
    row_frames = {
        int(v)
        for v in list(source_window.get("source_frame_indices") or [])
        if _safe_int(v) is not None
    }
    overlap_count = int(len(hand_frames.intersection(row_frames))) if hand_frames else 0
    overlap_ratio = 0.0
    if row_frames:
        overlap_ratio = float(overlap_count) / float(len(row_frames))

    row_open_frame = _safe_int(source_window.get("open_source_frame_index"))
    frame_distance = abs(int(row_open_frame) - int(hand_open_frame)) if row_open_frame is not None and hand_open_frame is not None else 10**9

    row_open_sec = _safe_float(source_window.get("open_source_sec"))
    sec_distance = abs(float(row_open_sec) - float(hand_open_sec)) if row_open_sec is not None and hand_open_sec is not None else 10**9

    row_span = 10**9
    row_end_frame = _safe_int(source_window.get("end_source_frame_index"))
    if row_open_frame is not None and row_end_frame is not None:
        row_span = abs(int(row_end_frame) - int(row_open_frame))

    return (
        int(overlap_count),
        float(overlap_ratio),
        int(-frame_distance),
        float(-sec_distance),
        int(-row_span),
    )


def _normalize_chunk_bridge_rows(payload: Mapping[str, Any], *, fallback_chunk: Mapping[str, Any]) -> List[Dict[str, Any]]:
    bridge_payload = dict(payload.get("chunk_inference_bridge") or {})
    rows_raw = list(bridge_payload.get("rows") or [])
    out: List[Dict[str, Any]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        if not str(item.get("chunk_id") or "").strip():
            item["chunk_id"] = str(fallback_chunk.get("chunk_id") or "")
        if _safe_int(item.get("chunk_index")) is None:
            item["chunk_index"] = _safe_int(fallback_chunk.get("chunk_index"))
        out.append(item)
    return out


def _select_bridge_rows_for_hand(
    *,
    hand: Mapping[str, Any],
    canonical_events: Sequence[Mapping[str, Any]],
    bridge_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    boundary = live_eval._derive_hand_boundary(dict(hand), len(canonical_events))
    open_idx = _safe_int(boundary.get("open_event_index"))
    end_idx = _safe_int(boundary.get("end_event_index_inclusive"))
    hand_span = _source_span_for_event_range(
        canonical_events=canonical_events,
        open_idx=open_idx,
        end_idx=end_idx,
    )
    hand_frames = {
        int(v)
        for v in list(hand_span.get("source_frame_indices") or [])
        if _safe_int(v) is not None
    }
    hand_open_frame = _safe_int(hand_span.get("open_source_frame_index"))
    hand_end_frame = _safe_int(hand_span.get("end_source_frame_index"))
    hand_min_sec = _safe_float(hand_span.get("min_source_sec"))
    hand_max_sec = _safe_float(hand_span.get("max_source_sec"))
    hand_open_sec = _safe_float(hand_span.get("open_source_sec"))
    hand_id = str(hand.get("hand_id") or "").strip()

    matched: List[Dict[str, Any]] = []
    for row in list(bridge_rows or []):
        if not isinstance(row, dict):
            continue
        source_window = dict(row.get("source_window") or {})
        row_frames = {
            int(v)
            for v in list(source_window.get("source_frame_indices") or [])
            if _safe_int(v) is not None
        }
        if hand_frames and row_frames and hand_frames.intersection(row_frames):
            matched.append(dict(row))
            continue

        row_min_sec = _safe_float(source_window.get("min_source_sec"))
        row_max_sec = _safe_float(source_window.get("max_source_sec"))
        if _intervals_overlap(hand_min_sec, hand_max_sec, row_min_sec, row_max_sec):
            matched.append(dict(row))
            continue

        row_hand_id = str(row.get("hand_id") or "").strip()
        if hand_id and row_hand_id and hand_id == row_hand_id:
            # Chunk-local implicit hand ids can collide across chunks; only
            # keep hand-id fallback when the row is also temporally near.
            if (not _is_ephemeral_hand_id(hand_id)) or _bridge_row_temporally_near_hand(
                hand_open_frame=hand_open_frame,
                hand_min_sec=hand_min_sec,
                hand_max_sec=hand_max_sec,
                row_source_window=source_window,
            ):
                matched.append(dict(row))

    if len(matched) <= 2:
        return matched

    ranked = sorted(
        [dict(row) for row in matched],
        key=lambda row: _bridge_row_selection_rank(
            row=row,
            hand_frames=hand_frames,
            hand_open_frame=hand_open_frame,
            hand_open_sec=hand_open_sec,
        ),
        reverse=True,
    )
    if not ranked:
        return []

    best_window = dict((ranked[0] or {}).get("source_window") or {})
    best_open_frame = _safe_int(best_window.get("open_source_frame_index"))
    best_open_sec = _safe_float(best_window.get("open_source_sec"))

    hand_frame_span = 0
    if hand_open_frame is not None and hand_end_frame is not None:
        hand_frame_span = abs(int(hand_end_frame) - int(hand_open_frame))
    frame_threshold = max(120, int(hand_frame_span * 0.25)) if hand_frame_span > 0 else 220

    sec_threshold = 6.5
    if hand_min_sec is not None and hand_max_sec is not None:
        sec_threshold = max(4.0, min(10.0, (float(hand_max_sec) - float(hand_min_sec)) * 0.22))

    filtered: List[Dict[str, Any]] = []
    for row in ranked:
        source_window = dict(row.get("source_window") or {})
        row_open_frame = _safe_int(source_window.get("open_source_frame_index"))
        row_open_sec = _safe_float(source_window.get("open_source_sec"))

        near_frame_anchor = bool(
            best_open_frame is not None
            and row_open_frame is not None
            and abs(int(row_open_frame) - int(best_open_frame)) <= int(frame_threshold)
        )
        near_sec_anchor = bool(
            best_open_sec is not None
            and row_open_sec is not None
            and abs(float(row_open_sec) - float(best_open_sec)) <= float(sec_threshold)
        )
        direct_frame_overlap = bool(
            hand_frames
            and bool(
                hand_frames.intersection(
                    {
                        int(v)
                        for v in list(source_window.get("source_frame_indices") or [])
                        if _safe_int(v) is not None
                    }
                )
            )
        )

        if direct_frame_overlap or near_frame_anchor or near_sec_anchor:
            filtered.append(dict(row))
        if len(filtered) >= 4:
            break

    if len(filtered) >= 2:
        return filtered
    return ranked[: min(3, len(ranked))]


def _merge_bridge_rows_for_hand(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    issues: Set[str] = set()
    source_rows = [dict(row) for row in list(rows or []) if isinstance(row, Mapping)]
    out: Dict[str, Any] = {
        "version": "merged_inference_bridge_v1",
        "source_rows_count": int(len(source_rows)),
        "selected_rows_count": 0,
        "source_chunk_ids": sorted(
            {
                str(row.get("chunk_id") or "").strip()
                for row in list(source_rows or [])
                if str(row.get("chunk_id") or "").strip()
            }
        ),
        "selected_chunk_ids": [],
        "bridge_row_reliability": [],
        "rows_dropped_low_reliability_count": 0,
        "table_anchor_used": bool(any(bool(row.get("table_anchor_used")) for row in list(source_rows or []))),
        "bb_seat": None,
        "sb_seat": None,
        "bb_amount": None,
        "sb_amount": None,
        "seat_to_player": {},
        "active_seats": [],
        "active_seat_signals": {},
        "bet_amount_by_seat": {},
        "derived_forced_anchors": [],
        "anchor_by_source_frame_index": {},
        "preflop_unlock": {},
        "active_seat_vote_counts": {},
        "seat_to_player_vote_counts": {},
        "conflict_reason_codes": [],
        "bridge_conflict_control": {},
        "issues": [],
        "usable": False,
    }
    if not source_rows:
        return out

    scored_rows: List[Dict[str, Any]] = []
    for row in source_rows:
        score = _bridge_row_merge_reliability_score(row)
        scored_rows.append({"row": dict(row), "score": float(score)})

    max_score = max(float(item.get("score") or 0.0) for item in scored_rows)
    reliability_floor = max(0.52, float(max_score) - 0.24)
    selected_rows = [
        dict(item.get("row") or {})
        for item in scored_rows
        if float(item.get("score") or 0.0) >= float(reliability_floor)
    ]
    if not selected_rows:
        selected_rows = [dict(scored_rows[0].get("row") or {})]

    out["selected_rows_count"] = int(len(selected_rows))
    out["rows_dropped_low_reliability_count"] = int(max(0, len(source_rows) - len(selected_rows)))
    out["selected_chunk_ids"] = sorted(
        {
            str(row.get("chunk_id") or "").strip()
            for row in list(selected_rows or [])
            if str(row.get("chunk_id") or "").strip()
        }
    )
    out["bridge_row_reliability"] = [
        {
            "chunk_id": str((dict(item.get("row") or {})).get("chunk_id") or ""),
            "chunk_index": _safe_int((dict(item.get("row") or {})).get("chunk_index")),
            "hand_id": str((dict(item.get("row") or {})).get("hand_id") or ""),
            "score": float(round(float(item.get("score") or 0.0), 4)),
            "selected_for_merge": bool(float(item.get("score") or 0.0) >= float(reliability_floor)),
        }
        for item in scored_rows
    ]
    if len(selected_rows) < len(source_rows):
        issues.add("conflicting_bridge_rows_filtered_by_reliability")

    rows = list(selected_rows)

    seat_to_player: Dict[int, str] = {}
    seat_votes: Dict[int, Counter[str]] = defaultdict(Counter)
    for row in rows:
        for seat_no, player in _to_int_keyed_str_map(row.get("seat_to_player")).items():
            seat_votes[int(seat_no)][str(player)] += 1

    seat_vote_payload: Dict[int, Dict[str, int]] = {}
    for seat_no, vote_counter in sorted(seat_votes.items()):
        seat_vote_payload[int(seat_no)] = {
            str(player): int(count)
            for player, count in sorted(vote_counter.items(), key=lambda item: (-int(item[1]), str(item[0])))
        }
        if len(vote_counter) == 1:
            seat_to_player[int(seat_no)] = str(next(iter(vote_counter.keys())))
            continue
        issue_code = f"conflicting_seat_to_player_anchor:seat{int(seat_no)}"
        issues.add(issue_code)
        ranked = vote_counter.most_common(2)
        top_player, top_count = ranked[0]
        second_count = int(ranked[1][1]) if len(ranked) > 1 else 0
        if int(top_count) >= 2 and int(top_count) > int(second_count):
            seat_to_player[int(seat_no)] = str(top_player)
            issues.add(f"{issue_code}:majority_selected")

    out["seat_to_player_vote_counts"] = seat_vote_payload
    out["seat_to_player"] = seat_to_player

    def _merge_majority_int(field_name: str, conflict_issue: str) -> Optional[int]:
        values = Counter(
            int(v)
            for v in (_safe_int(row.get(field_name)) for row in rows)
            if v is not None
        )
        if not values:
            return None
        if len(values) == 1:
            return int(next(iter(values.keys())))
        issues.add(conflict_issue)
        ranked = values.most_common(2)
        top_value, top_count = ranked[0]
        second_count = int(ranked[1][1]) if len(ranked) > 1 else 0
        if int(top_count) >= 2 and int(top_count) > int(second_count):
            issues.add(f"{conflict_issue}:majority_selected")
            return int(top_value)
        return None

    out["bb_seat"] = _merge_majority_int("bb_seat", "conflicting_bb_seat_anchors")
    out["sb_seat"] = _merge_majority_int("sb_seat", "conflicting_sb_seat_anchors")
    out["bb_amount"] = _merge_majority_int("bb_amount", "conflicting_bb_amount_anchors")
    out["sb_amount"] = _merge_majority_int("sb_amount", "conflicting_sb_amount_anchors")

    active_sets: List[Set[int]] = []
    active_support_votes: Counter[int] = Counter()
    for row in rows:
        active = {
            int(v)
            for v in list(row.get("active_seats") or [])
            if _safe_int(v) is not None
        }
        if active:
            active_sets.append(active)
            for seat_no in active:
                active_support_votes[int(seat_no)] += 1
    if active_sets:
        if all(active == active_sets[0] for active in active_sets[1:]):
            out["active_seats"] = sorted(active_sets[0])
        else:
            shared = set.intersection(*active_sets)
            if len(shared) >= 2:
                out["active_seats"] = sorted(shared)
                issues.add("conflicting_active_seat_anchor_sets_reduced_to_intersection")
            else:
                issues.add("conflicting_active_seat_anchor_sets")

    active_signal_votes: Dict[int, Counter[bool]] = defaultdict(Counter)
    for row in rows:
        for seat_no, flag in _to_int_keyed_bool_map(row.get("active_seat_signals")).items():
            active_signal_votes[int(seat_no)][bool(flag)] += 1
    active_signals: Dict[int, bool] = {}
    for seat_no, vote_counter in sorted(active_signal_votes.items()):
        true_count = int(vote_counter.get(True, 0))
        false_count = int(vote_counter.get(False, 0))
        if true_count > 0:
            active_support_votes[int(seat_no)] += int(true_count)
        if true_count > 0 and false_count == 0:
            active_signals[int(seat_no)] = True
        elif false_count > 0 and true_count == 0:
            active_signals[int(seat_no)] = False
        elif true_count > false_count:
            active_signals[int(seat_no)] = True
            issues.add(f"conflicting_active_seat_signal:seat{int(seat_no)}:majority_selected")
        elif false_count > true_count:
            active_signals[int(seat_no)] = False
            issues.add(f"conflicting_active_seat_signal:seat{int(seat_no)}:majority_selected")
        else:
            issues.add(f"conflicting_active_seat_signal:seat{int(seat_no)}")

    if len(list(out.get("active_seats") or [])) < 2 and active_support_votes:
        threshold = max(2, int((len(rows) + 1) // 2))
        voted = [int(seat_no) for seat_no, count in active_support_votes.items() if int(count) >= int(threshold)]
        if len(voted) < 2:
            voted = [int(seat_no) for seat_no, _ in active_support_votes.most_common(2)]
        if len(voted) >= 2:
            out["active_seats"] = sorted({int(v) for v in voted})
            issues.add("conflicting_active_seat_anchor_sets_fallback_vote")

    for seat_no in list(out.get("active_seats") or []):
        active_signals[int(seat_no)] = True
    out["active_seat_signals"] = active_signals
    out["active_seat_vote_counts"] = {int(k): int(v) for k, v in sorted(active_support_votes.items())}

    bet_votes: Dict[int, Set[int]] = defaultdict(set)
    for row in rows:
        for seat_no, chips in _to_int_keyed_int_map(row.get("bet_amount_by_seat")).items():
            if int(chips) > 0:
                bet_votes[int(seat_no)].add(int(chips))
    bet_amount_by_seat: Dict[int, int] = {}
    for seat_no, amounts in sorted(bet_votes.items()):
        if len(amounts) == 1:
            bet_amount_by_seat[int(seat_no)] = int(next(iter(amounts)))
        elif len(amounts) > 1:
            issues.add(f"conflicting_bet_amount_anchor:seat{int(seat_no)}")
    out["bet_amount_by_seat"] = bet_amount_by_seat

    forced_votes: Dict[Tuple[str, int], Dict[str, Counter[Any]]] = defaultdict(lambda: {"amount": Counter(), "actor": Counter()})
    for row in rows:
        for anchor in list(row.get("derived_forced_anchors") or []):
            if not isinstance(anchor, dict):
                continue
            event_type = str(anchor.get("event_type") or "").strip().lower()
            seat_no = _safe_int(anchor.get("seat_no"))
            amount = _safe_int(anchor.get("amount"))
            actor = str(anchor.get("actor") or "").strip()
            if event_type not in FORCED_EVENT_TYPES or seat_no is None or amount is None or int(amount) <= 0:
                continue
            slot = forced_votes[(event_type, int(seat_no))]
            slot["amount"][int(amount)] += 1
            if actor:
                slot["actor"][str(actor)] += 1

    derived_forced: List[Dict[str, Any]] = []
    for (event_type, seat_no), slot in sorted(forced_votes.items(), key=lambda row: (row[0][0], row[0][1])):
        amount_votes = Counter(slot.get("amount") or {})
        if not amount_votes:
            continue
        if len(amount_votes) == 1:
            amount_value = int(next(iter(amount_votes.keys())))
        else:
            issue_code = f"conflicting_derived_forced_anchor:{event_type}:seat{int(seat_no)}"
            issues.add(issue_code)
            ranked_amounts = amount_votes.most_common(2)
            top_amount, top_count = ranked_amounts[0]
            second_count = int(ranked_amounts[1][1]) if len(ranked_amounts) > 1 else 0
            if int(top_count) >= 2 and int(top_count) > int(second_count):
                amount_value = int(top_amount)
                issues.add(f"{issue_code}:majority_selected")
            else:
                continue

        actor_votes = Counter(slot.get("actor") or {})
        actor_value: Optional[str] = None
        if actor_votes:
            if len(actor_votes) == 1:
                actor_value = str(next(iter(actor_votes.keys())))
            else:
                ranked_actors = actor_votes.most_common(2)
                top_actor, top_count = ranked_actors[0]
                second_count = int(ranked_actors[1][1]) if len(ranked_actors) > 1 else 0
                if int(top_count) > int(second_count):
                    actor_value = str(top_actor)

        derived_forced.append(
            {
                "event_type": str(event_type),
                "seat_no": int(seat_no),
                "amount": int(amount_value),
                "actor": actor_value,
            }
        )
    raw_derived_forced = [dict(row) for row in derived_forced]

    anchor_by_source_frame: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        raw_map = dict(row.get("anchor_by_source_frame_index") or {})
        for key, snapshot in raw_map.items():
            frame_idx = _safe_int(key)
            if frame_idx is None or not isinstance(snapshot, dict):
                continue
            trimmed = _trim_anchor_snapshot(snapshot)
            if not trimmed:
                continue
            if int(frame_idx) not in anchor_by_source_frame:
                anchor_by_source_frame[int(frame_idx)] = trimmed
            elif anchor_by_source_frame[int(frame_idx)] != trimmed:
                issues.add(f"conflicting_anchor_snapshot:frame{int(frame_idx)}")
    out["anchor_by_source_frame_index"] = anchor_by_source_frame

    next_actor_votes = Counter(
        int(v)
        for row in rows
        for v in [_safe_int((dict(row.get("preflop_unlock") or {})).get("next_actor_seat"))]
        if v is not None
    )
    preflop_first_votes = Counter(
        int(v)
        for row in rows
        for v in [_safe_int((dict(row.get("preflop_unlock") or {})).get("preflop_first_actor_seat"))]
        if v is not None
    )

    def _pick_majority_vote(votes: Counter[int], conflict_issue: str) -> Optional[int]:
        if not votes:
            return None
        if len(votes) == 1:
            return int(next(iter(votes.keys())))
        issues.add(conflict_issue)
        ranked = votes.most_common(2)
        top_value, top_count = ranked[0]
        second_count = int(ranked[1][1]) if len(ranked) > 1 else 0
        if int(top_count) >= 2 and int(top_count) > int(second_count):
            issues.add(f"{conflict_issue}:majority_selected")
            return int(top_value)
        return None

    preflop_unlock: Dict[str, Any] = {}
    next_actor_seat = _pick_majority_vote(next_actor_votes, "conflicting_preflop_next_actor_anchor")
    preflop_first_actor_seat = _pick_majority_vote(preflop_first_votes, "conflicting_preflop_first_actor_anchor")
    if next_actor_seat is not None:
        preflop_unlock["next_actor_seat"] = int(next_actor_seat)
    if preflop_first_actor_seat is not None:
        preflop_unlock["preflop_first_actor_seat"] = int(preflop_first_actor_seat)
    out["preflop_unlock"] = preflop_unlock

    for row in rows:
        for issue in list(row.get("table_anchor_issues") or []):
            issue_text = str(issue or "").strip()
            if issue_text:
                issues.add(issue_text)

    reliable_active_seats = sorted(
        {
            int(v)
            for v in list(out.get("active_seats") or [])
            if _safe_int(v) is not None
        }
    )
    if len(reliable_active_seats) < 2:
        reliable_active_seats = sorted(
            {
                int(seat_no)
                for seat_no, flag in _to_int_keyed_bool_map(out.get("active_seat_signals")).items()
                if bool(flag)
            }
        )
    if len(reliable_active_seats) < 2:
        reliable_active_seats = [int(seat_no) for seat_no, _ in active_support_votes.most_common(2)]

    forced_anchor_candidates_count = int(len(raw_derived_forced))
    filtered_derived_forced: List[Dict[str, Any]] = []
    reliable_active_set = {int(v) for v in reliable_active_seats}
    for anchor in raw_derived_forced:
        seat_no = _safe_int(anchor.get("seat_no"))
        if seat_no is None:
            continue
        actor_name = str(anchor.get("actor") or "").strip()
        seat_player = str(seat_to_player.get(int(seat_no)) or "").strip()
        seat_is_reliable = bool(not reliable_active_set or int(seat_no) in reliable_active_set)
        seat_player_consistent = bool(not actor_name or (seat_player and actor_name == seat_player))
        if not seat_is_reliable:
            issues.add(f"conflicting_derived_forced_anchor_unreliable_seat:seat{int(seat_no)}")
            continue
        if not seat_player_consistent:
            mismatch_code = (
                f"conflicting_derived_forced_anchor_actor_mismatch:seat{int(seat_no)}"
                if seat_player
                else f"conflicting_derived_forced_anchor_actor_unmapped_seat:seat{int(seat_no)}"
            )
            issues.add(mismatch_code)
            continue
        filtered_derived_forced.append(dict(anchor))
    forced_anchor_usable_count = int(len(filtered_derived_forced))
    if forced_anchor_usable_count < forced_anchor_candidates_count:
        issues.add("conflicting_derived_forced_anchor_downgraded_by_seat_player_basis")

    conflict_reason_codes = sorted(
        {
            str(issue)
            for issue in issues
            if str(issue).startswith("conflicting_") or str(issue).startswith("bridge_conflict_")
        }
    )
    seat_to_player_conflicts_count = int(sum(1 for issue in conflict_reason_codes if "seat_to_player" in issue))
    forced_anchor_conflicts_count = int(sum(1 for issue in conflict_reason_codes if "derived_forced_anchor" in issue or "bet_amount" in issue))
    active_seat_conflicts_count = int(sum(1 for issue in conflict_reason_codes if "active_seat" in issue))
    anchor_snapshot_conflicts_count = int(sum(1 for issue in conflict_reason_codes if "anchor_snapshot" in issue))
    preflop_order_conflicts_count = int(
        sum(1 for issue in conflict_reason_codes if "preflop_next_actor" in issue or "preflop_first_actor" in issue)
    )

    confidence_score = 1.0
    confidence_score -= min(0.6, float(len(conflict_reason_codes)) * 0.08)
    if len(reliable_active_seats) < 2:
        confidence_score -= 0.15
    if seat_to_player_conflicts_count > 0:
        confidence_score -= 0.08
    confidence_score = max(0.05, min(1.0, confidence_score))
    confidence_tier = "high" if confidence_score >= 0.75 else ("medium" if confidence_score >= 0.45 else "low")

    has_active_fallback_vote = bool("conflicting_active_seat_anchor_sets_fallback_vote" in issues)
    has_active_intersection_downgrade = bool(
        "conflicting_active_seat_anchor_sets_reduced_to_intersection" in issues
    )
    has_preflop_anchor = bool(
        _safe_int(out.get("bb_seat")) is not None
        or _safe_int(out.get("sb_seat")) is not None
        or _safe_int(preflop_unlock.get("preflop_first_actor_seat")) is not None
        or _safe_int(preflop_unlock.get("next_actor_seat")) is not None
    )

    active_seat_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if len(reliable_active_seats) >= 2:
        if active_seat_conflicts_count == 0 and not has_active_fallback_vote and not has_active_intersection_downgrade:
            active_seat_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
        elif has_active_fallback_vote:
            active_seat_basis_level = ORDER_BASIS_LEVEL_WEAK
        else:
            active_seat_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED

    seat_to_player_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if len(seat_to_player) >= 2:
        seat_to_player_basis_level = (
            ORDER_BASIS_LEVEL_CONFIRMED if seat_to_player_conflicts_count == 0 else ORDER_BASIS_LEVEL_USABLE_DERIVED
        )
    elif seat_to_player:
        seat_to_player_basis_level = ORDER_BASIS_LEVEL_WEAK

    preflop_order_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if has_preflop_anchor and _order_basis_level_is_usable(active_seat_basis_level):
        if (
            preflop_order_conflicts_count == 0
            and _normalize_order_basis_level(active_seat_basis_level) == ORDER_BASIS_LEVEL_CONFIRMED
            and (_safe_int(out.get("bb_seat")) is not None and _safe_int(out.get("sb_seat")) is not None)
        ):
            preflop_order_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
        elif preflop_order_conflicts_count == 0:
            preflop_order_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
        else:
            preflop_order_basis_level = ORDER_BASIS_LEVEL_WEAK
    elif has_preflop_anchor and len(reliable_active_seats) >= 2:
        preflop_order_basis_level = ORDER_BASIS_LEVEL_WEAK

    next_actor_pointer_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if _safe_int(preflop_unlock.get("next_actor_seat")) is not None:
        if (
            preflop_order_conflicts_count == 0
            and _order_basis_level_allows_safe_downstream(preflop_order_basis_level)
        ):
            next_actor_pointer_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
        elif _order_basis_level_is_usable(preflop_order_basis_level):
            next_actor_pointer_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
        else:
            next_actor_pointer_basis_level = ORDER_BASIS_LEVEL_WEAK
    elif _order_basis_level_is_usable(preflop_order_basis_level):
        next_actor_pointer_basis_level = ORDER_BASIS_LEVEL_WEAK

    forced_anchor_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if forced_anchor_candidates_count == 0:
        forced_anchor_basis_level = ORDER_BASIS_LEVEL_WEAK
    elif forced_anchor_usable_count == forced_anchor_candidates_count and seat_to_player_conflicts_count == 0 and forced_anchor_conflicts_count == 0:
        forced_anchor_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
    elif forced_anchor_usable_count > 0:
        forced_anchor_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED

    postflop_global_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if (
        _order_basis_level_allows_safe_downstream(active_seat_basis_level)
        and _order_basis_level_allows_safe_downstream(seat_to_player_basis_level)
    ):
        if (
            _normalize_order_basis_level(active_seat_basis_level) == ORDER_BASIS_LEVEL_CONFIRMED
            and _normalize_order_basis_level(seat_to_player_basis_level) == ORDER_BASIS_LEVEL_CONFIRMED
        ):
            postflop_global_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
        else:
            postflop_global_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
    elif _order_basis_level_is_usable(active_seat_basis_level) and bool(seat_to_player):
        postflop_global_basis_level = ORDER_BASIS_LEVEL_WEAK

    allow_active_seat_usage = bool(_order_basis_level_is_usable(active_seat_basis_level))
    allow_preflop_order_usage = bool(_order_basis_level_is_usable(preflop_order_basis_level))
    allow_preflop_next_actor_pointer_usage = bool(
        _order_basis_level_allows_safe_downstream(next_actor_pointer_basis_level)
    )
    allow_postflop_recovery_usage = bool(_order_basis_level_allows_safe_downstream(postflop_global_basis_level))
    allow_forced_anchor_usage = bool(_order_basis_level_allows_safe_downstream(forced_anchor_basis_level))

    # Keep partial clean anchors when they survive filtering instead of dropping all forced basis.
    out["derived_forced_anchors"] = list(filtered_derived_forced if allow_forced_anchor_usage else [])

    downgrade_actions: List[str] = []
    if not allow_active_seat_usage:
        downgrade_actions.append("disable_active_seat_basis_from_conflicted_bridge")
    if not allow_preflop_next_actor_pointer_usage:
        downgrade_actions.append("disable_preflop_next_actor_pointer_from_conflicted_bridge")
    if not allow_postflop_recovery_usage:
        downgrade_actions.append("disable_postflop_actor_recovery_from_conflicted_bridge")
    if not allow_forced_anchor_usage and forced_anchor_candidates_count > 0:
        downgrade_actions.append(BRIDGE_FORCED_ANCHOR_USAGE_BLOCKED_REASON)

    out["conflict_reason_codes"] = list(conflict_reason_codes)
    out["bridge_conflict_control"] = {
        "version": "bridge_conflict_control_v3",
        "has_conflicts": bool(conflict_reason_codes),
        "confidence_tier": str(confidence_tier),
        "confidence_score": float(round(confidence_score, 3)),
        "source_rows_count": int(len(source_rows)),
        "selected_rows_count": int(len(rows)),
        "rows_dropped_low_reliability_count": int(max(0, len(source_rows) - len(rows))),
        "reliable_active_seats": [int(v) for v in reliable_active_seats],
        "conflict_reason_codes": list(conflict_reason_codes),
        "seat_to_player_conflicts_count": int(seat_to_player_conflicts_count),
        "forced_anchor_conflicts_count": int(forced_anchor_conflicts_count),
        "forced_anchor_candidates_count": int(forced_anchor_candidates_count),
        "forced_anchor_usable_count": int(forced_anchor_usable_count),
        "active_seat_conflicts_count": int(active_seat_conflicts_count),
        "anchor_snapshot_conflicts_count": int(anchor_snapshot_conflicts_count),
        "preflop_order_conflicts_count": int(preflop_order_conflicts_count),
        "order_basis_levels": {
            "active_seat_basis": str(active_seat_basis_level),
            "seat_to_player_basis": str(seat_to_player_basis_level),
            "preflop_order_basis": str(preflop_order_basis_level),
            "next_actor_pointer_basis": str(next_actor_pointer_basis_level),
            "postflop_global_basis": str(postflop_global_basis_level),
            "forced_anchor_basis": str(forced_anchor_basis_level),
        },
        "allow_active_seat_usage": bool(allow_active_seat_usage),
        "allow_preflop_order_usage": bool(allow_preflop_order_usage),
        "allow_preflop_next_actor_pointer_usage": bool(allow_preflop_next_actor_pointer_usage),
        "allow_postflop_recovery_usage": bool(allow_postflop_recovery_usage),
        "allow_forced_anchor_usage": bool(allow_forced_anchor_usage),
        "forced_anchor_usage_mode": (
            "blocked"
            if not allow_forced_anchor_usage
            else ("downgraded" if forced_anchor_usable_count < forced_anchor_candidates_count else "full")
        ),
        "contribution_controls": {
            "active_seat_basis_usable": bool(allow_active_seat_usage),
            "preflop_order_basis_usable": bool(allow_preflop_order_usage),
            "next_actor_pointer_usable": bool(allow_preflop_next_actor_pointer_usage),
            "postflop_global_basis_usable": bool(allow_postflop_recovery_usage),
            "forced_anchor_basis_usable": bool(allow_forced_anchor_usage),
            "active_seat_basis_level": str(active_seat_basis_level),
            "seat_to_player_basis_level": str(seat_to_player_basis_level),
            "preflop_order_basis_level": str(preflop_order_basis_level),
            "next_actor_pointer_basis_level": str(next_actor_pointer_basis_level),
            "postflop_global_basis_level": str(postflop_global_basis_level),
            "forced_anchor_basis_level": str(forced_anchor_basis_level),
            "bridge_confidence_tier": str(confidence_tier),
            "bridge_confidence_score": float(round(confidence_score, 3)),
        },
        "downgrade_actions": downgrade_actions,
    }
    out["order_state_basis_level"] = str(preflop_order_basis_level)
    out["order_state_component_levels"] = {
        "active_seat_basis": str(active_seat_basis_level),
        "seat_to_player_basis": str(seat_to_player_basis_level),
        "preflop_order_basis": str(preflop_order_basis_level),
        "next_actor_pointer_basis": str(next_actor_pointer_basis_level),
        "postflop_global_basis": str(postflop_global_basis_level),
        "forced_anchor_basis": str(forced_anchor_basis_level),
    }

    out["issues"] = sorted(issues)
    out["usable"] = bool(
        out.get("table_anchor_used")
        or out.get("bb_seat") is not None
        or out.get("sb_seat") is not None
        or len(list(out.get("active_seats") or [])) >= 2
        or bool(out.get("bet_amount_by_seat"))
        or bool(out.get("derived_forced_anchors"))
        or bool(out.get("anchor_by_source_frame_index"))
        or bool(out.get("seat_to_player"))
    )
    return out


def _build_source_frame_to_merge_positions(canonical_events: Sequence[Mapping[str, Any]]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = defaultdict(list)
    for row in canonical_events:
        frame_idx = _safe_int(row.get("_source_frame_index"))
        merge_pos = _safe_int(row.get("_merge_frame_pos"))
        if frame_idx is None or merge_pos is None:
            continue
        if int(merge_pos) not in out[int(frame_idx)]:
            out[int(frame_idx)].append(int(merge_pos))
    for frame_idx in list(out.keys()):
        out[int(frame_idx)] = sorted(out[int(frame_idx)])
    return dict(out)


def _merge_table_anchor_signals_with_bridge(
    *,
    existing: Mapping[str, Any],
    bridge_state: Mapping[str, Any],
    source_frame_to_merge_positions: Mapping[int, Sequence[int]],
) -> Dict[str, Any]:
    out = dict(existing or {})
    out["enabled"] = True
    conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    allow_active_seat_usage = bool(conflict_control.get("allow_active_seat_usage", True))
    allow_preflop_order_usage = bool(conflict_control.get("allow_preflop_order_usage", True))
    allow_preflop_next_actor_pointer_usage = bool(conflict_control.get("allow_preflop_next_actor_pointer_usage", True))
    allow_postflop_recovery_usage = bool(conflict_control.get("allow_postflop_recovery_usage", True))
    allow_forced_anchor_usage = bool(conflict_control.get("allow_forced_anchor_usage", True))
    reliable_active_seats = [
        int(v)
        for v in list(conflict_control.get("reliable_active_seats") or [])
        if _safe_int(v) is not None
    ]
    confidence_score = _safe_float(conflict_control.get("confidence_score"))
    confidence_tier = str(conflict_control.get("confidence_tier") or "").strip()

    issues: Set[str] = {
        str(v).strip()
        for v in list(out.get("issues") or [])
        if str(v).strip()
    }

    def _merge_scalar(field_name: str, value: Any) -> None:
        if value is None:
            return
        if out.get(field_name) is None:
            out[field_name] = value
            return
        if out.get(field_name) != value:
            issues.add(f"bridge_conflict_existing_{field_name}")

    if allow_preflop_order_usage:
        _merge_scalar("bb_seat", _safe_int(bridge_state.get("bb_seat")))
        _merge_scalar("sb_seat", _safe_int(bridge_state.get("sb_seat")))
    else:
        issues.add("bridge_conflict_control_preflop_order_usage_blocked")
    if out.get("bb_seat") is not None and out.get("bb_seat_confidence") is None:
        base_conf = 0.68
        if confidence_score is not None:
            base_conf = max(0.3, min(0.95, float(confidence_score)))
        out["bb_seat_confidence"] = float(round(base_conf, 3))
    if out.get("sb_seat") is not None and out.get("sb_seat_confidence") is None:
        base_conf = 0.68
        if confidence_score is not None:
            base_conf = max(0.3, min(0.95, float(confidence_score)))
        out["sb_seat_confidence"] = float(round(base_conf, 3))

    existing_active = _to_int_keyed_bool_map(out.get("active_seat_signals"))
    if allow_active_seat_usage:
        for seat_no, flag in _to_int_keyed_bool_map(bridge_state.get("active_seat_signals")).items():
            if int(seat_no) not in existing_active:
                existing_active[int(seat_no)] = bool(flag)
            elif bool(existing_active[int(seat_no)]) != bool(flag):
                issues.add(f"bridge_conflict_existing_active_seat_signal:seat{int(seat_no)}")
    else:
        issues.add("bridge_conflict_control_active_seat_usage_blocked")
        if len(existing_active) < 2 and len(reliable_active_seats) >= 2:
            for seat_no in reliable_active_seats:
                existing_active[int(seat_no)] = True
            issues.add("bridge_conflict_control_active_seat_usage_constrained")
    out["active_seat_signals"] = existing_active

    existing_bets = _to_int_keyed_int_map(out.get("bet_amount_by_seat"))
    for seat_no, chips in _to_int_keyed_int_map(bridge_state.get("bet_amount_by_seat")).items():
        if int(seat_no) not in existing_bets:
            existing_bets[int(seat_no)] = int(chips)
        elif int(existing_bets[int(seat_no)]) != int(chips):
            issues.add(f"bridge_conflict_existing_bet_amount_anchor:seat{int(seat_no)}")
    out["bet_amount_by_seat"] = existing_bets

    by_merge = {}
    for key, value in dict(out.get("by_merge_frame_pos") or {}).items():
        merge_pos = _safe_int(key)
        if merge_pos is None or not isinstance(value, dict):
            continue
        by_merge[int(merge_pos)] = dict(value)

    for frame_key, snapshot in dict(bridge_state.get("anchor_by_source_frame_index") or {}).items():
        source_frame_idx = _safe_int(frame_key)
        if source_frame_idx is None or not isinstance(snapshot, dict):
            continue
        merge_positions = list(source_frame_to_merge_positions.get(int(source_frame_idx)) or [])
        for merge_pos in merge_positions:
            if not allow_postflop_recovery_usage and int(merge_pos) in by_merge:
                issues.add("bridge_conflict_control_anchor_snapshot_merge_blocked")
                continue
            if int(merge_pos) not in by_merge:
                by_merge[int(merge_pos)] = _trim_anchor_snapshot(snapshot)
                continue
            existing_snapshot = _trim_anchor_snapshot(by_merge[int(merge_pos)])
            incoming_snapshot = _trim_anchor_snapshot(snapshot)
            if existing_snapshot != incoming_snapshot:
                issues.add(f"bridge_conflicting_anchor_snapshot_merge_pos:{int(merge_pos)}")
    out["by_merge_frame_pos"] = by_merge

    for issue in list(bridge_state.get("issues") or []):
        issue_text = str(issue or "").strip()
        if issue_text:
            issues.add(issue_text)

    bridge_conflict_codes = [str(v) for v in list(conflict_control.get("conflict_reason_codes") or []) if str(v).strip()]
    if bridge_conflict_codes:
        out["bridge_conflict_reason_codes"] = sorted(set(bridge_conflict_codes))
    if confidence_tier:
        out["bridge_confidence_tier"] = str(confidence_tier)
    if confidence_score is not None:
        out["bridge_confidence_score"] = float(round(float(confidence_score), 3))
    if conflict_control:
        out["bridge_conflict_control"] = {
            "allow_active_seat_usage": bool(allow_active_seat_usage),
            "allow_preflop_order_usage": bool(allow_preflop_order_usage),
            "allow_preflop_next_actor_pointer_usage": bool(allow_preflop_next_actor_pointer_usage),
            "allow_postflop_recovery_usage": bool(allow_postflop_recovery_usage),
            "allow_forced_anchor_usage": bool(allow_forced_anchor_usage),
            "reliable_active_seats": [int(v) for v in reliable_active_seats],
            "confidence_tier": str(confidence_tier or ""),
            "confidence_score": float(round(float(confidence_score), 3)) if confidence_score is not None else None,
            "conflict_reason_codes": sorted(set(bridge_conflict_codes)),
        }

    out["issues"] = sorted(issues)
    return out


def _inject_bridged_forced_events(
    *,
    hand: Dict[str, Any],
    bridge_state: Mapping[str, Any],
) -> int:
    conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    if not bool(conflict_control.get("allow_forced_anchor_usage", True)):
        return 0

    forced = [dict(row) for row in list(hand.get("forced_bets") or []) if isinstance(row, dict)]
    seat_map = _to_int_keyed_str_map(hand.get("seat_map") or {})
    existing_sig = {
        (
            str(row.get("event_type") or "").strip().lower(),
            _safe_int(row.get("actor_seat")),
            _safe_int(row.get("amount")),
        )
        for row in forced
    }

    added = 0
    for anchor in list(bridge_state.get("derived_forced_anchors") or []):
        if not isinstance(anchor, dict):
            continue
        event_type = str(anchor.get("event_type") or "").strip().lower()
        seat_no = _safe_int(anchor.get("seat_no"))
        amount = _safe_int(anchor.get("amount"))
        if event_type not in FORCED_EVENT_TYPES or seat_no is None or amount is None or int(amount) <= 0:
            continue
        sig = (event_type, int(seat_no), int(amount))
        if sig in existing_sig:
            continue
        actor = str(anchor.get("actor") or "").strip() or seat_map.get(int(seat_no))
        forced.append(
            {
                "event_type": str(event_type),
                "street": "preflop",
                "actor": (str(actor).strip() if str(actor or "").strip() else None),
                "actor_raw": (str(actor).strip() if str(actor or "").strip() else None),
                "actor_seat": int(seat_no),
                "actor_resolved": bool(str(actor or "").strip()),
                "unresolved_actor": None if str(actor or "").strip() else "[bridge_forced_anchor_missing_actor]",
                "amount": int(amount),
                "cards": [],
                "hand_name": None,
                "pot_type": None,
                "status_flag": None,
                "inferred": True,
                "inferred_reason": "bridged_chunk_inference_forced_anchor",
                "canonical_action": None,
                "parse_confidence": 0.5,
                "stack_before_action": None,
                "stack_after_action": None,
                "stack_update_uncertain": True,
                "source": {
                    "event_index": -1,
                    "line_index": None,
                    "line_hash": None,
                    "raw_line": "",
                    "normalized_line": "",
                    "line_class": None,
                    "timestamp": None,
                    "merge_frame_pos": None,
                    "merge_event_pos": None,
                    "source_frame_index": None,
                },
            }
        )
        existing_sig.add(sig)
        added += 1

    forced_order = {"posts_ante": 0, "posts_small_blind": 1, "posts_big_blind": 2}
    forced.sort(
        key=lambda row: (
            int(forced_order.get(str(row.get("event_type") or "").strip().lower(), 9)),
            int(_safe_int((dict(row.get("source") or {})).get("event_index")) or 10**9),
            int(_safe_int(row.get("actor_seat")) or 99),
        )
    )
    hand["forced_bets"] = forced
    return int(added)


def _next_seat_in_cycle(current_seat: int, cycle: Sequence[int]) -> Optional[int]:
    ordered = sorted({int(v) for v in list(cycle or []) if _safe_int(v) is not None})
    if not ordered:
        return None
    seat = int(current_seat)
    if seat not in ordered:
        return None
    idx = ordered.index(seat)
    return int(ordered[(idx + 1) % len(ordered)])


def _first_live_seat_in_cycle(
    *,
    start_seat: Optional[int],
    cycle: Sequence[int],
    folded: Set[int],
    blocked: Optional[Set[int]] = None,
) -> Optional[int]:
    if start_seat is None:
        return None
    ordered = sorted({int(v) for v in list(cycle or []) if _safe_int(v) is not None})
    if not ordered:
        return None
    seat = int(start_seat)
    if seat not in ordered:
        return None
    blocked_set = {int(v) for v in list(blocked or set()) if _safe_int(v) is not None}
    loops = 0
    cursor = int(seat)
    while loops < len(ordered):
        if int(cursor) not in folded and int(cursor) not in blocked_set:
            return int(cursor)
        nxt = _next_seat_in_cycle(int(cursor), ordered)
        if nxt is None:
            break
        cursor = int(nxt)
        loops += 1
    return None


def _count_live_candidates(*, cycle: Sequence[int], folded: Set[int], blocked: Optional[Set[int]] = None) -> int:
    blocked_set = {int(v) for v in list(blocked or set()) if _safe_int(v) is not None}
    return int(
        sum(
            1
            for seat_no in sorted({int(v) for v in list(cycle or []) if _safe_int(v) is not None})
            if int(seat_no) not in folded and int(seat_no) not in blocked_set
        )
    )


def _derive_postflop_order_basis_failure_reasons(
    *,
    active_cycle: Sequence[int],
    live_candidate_count: int,
    pointer: Optional[int],
    pointer_candidate: Optional[int],
    postflop_first_actor: Optional[int],
    street_known_actor_seats: Set[int],
    last_aggressor: Optional[int],
    allow_postflop_recovery_usage: bool,
    bridge_conflict_codes: Set[str],
    global_basis_level: str,
) -> List[str]:
    reasons: List[str] = []
    normalized_global_level = _normalize_order_basis_level(global_basis_level)
    has_bridge_conflict_contamination = bool(
        bridge_conflict_codes
        and any(
            token in code
            for token in ("seat_to_player", "preflop_next_actor", "preflop_first_actor", "active_seat", "anchor_snapshot")
            for code in bridge_conflict_codes
        )
    )

    if not list(active_cycle or []):
        reasons.append("cycle_state_not_initialized")
        reasons.append("order_state_missing_from_source")
    street_transition_initialized = bool(
        postflop_first_actor is not None
        or bool(street_known_actor_seats)
        or last_aggressor is not None
    )
    if not street_transition_initialized:
        reasons.append("street_transition_state_lost")
        reasons.append("order_state_lost_during_merge")
    if pointer is None and pointer_candidate is None:
        reasons.append("missing_next_actor_pointer")
    if int(live_candidate_count) < 2:
        reasons.append("insufficient_street_local_active_seats")
    if bridge_conflict_codes and not bool(allow_postflop_recovery_usage):
        reasons.append("bridge_conflict_denied_global_basis")
    if normalized_global_level in ORDER_BASIS_USABLE_LEVELS and not bool(allow_postflop_recovery_usage):
        reasons.append("order_state_denied_by_conflict_control")
        reasons.append("order_state_present_but_marked_unusable_too_aggressively")
    if has_bridge_conflict_contamination:
        reasons.append("order_state_poisoned_by_conflicting_anchors")
    if normalized_global_level == ORDER_BASIS_LEVEL_UNUSABLE and has_bridge_conflict_contamination:
        reasons.append("order_state_lost_during_merge")

    out = [reason for reason in POSTFLOP_ORDER_BASIS_FAILURE_REASONS if reason in set(reasons)]
    if not out:
        out = ["missing_next_actor_pointer"]
    return out


def _postflop_actor_is_unresolved(event: Mapping[str, Any]) -> bool:
    actor = str((event or {}).get("actor") or "").strip()
    actor_resolved = bool((event or {}).get("actor_resolved"))
    unresolved_actor = bool((event or {}).get("unresolved_actor"))
    if unresolved_actor:
        return True
    if not actor:
        return True
    if not actor_resolved:
        return True
    return False


def _apply_postflop_provenance(
    *,
    event: Dict[str, Any],
    provenance: str,
    reason_codes: Sequence[str],
    confidence_tier: str,
    confidence_score: float,
    candidate_seats: Optional[Sequence[int]] = None,
    status: str,
    recovered: bool,
    expected_next_actor_seat: Optional[int],
    last_aggressor_seat: Optional[int],
) -> None:
    event["postflop_actor_provenance"] = str(provenance or POSTFLOP_PROVENANCE_AMBIGUOUS)
    event["postflop_actor_reason_codes"] = [str(code) for code in list(reason_codes or []) if str(code).strip()]
    event["postflop_actor_confidence_tier"] = str(confidence_tier or "low")
    event["postflop_actor_confidence_score"] = float(round(float(max(0.0, min(1.0, confidence_score))), 3))
    event["postflop_actor_resolution_status"] = str(status or "ambiguous")
    event["postflop_actor_recovered"] = bool(recovered)
    if candidate_seats is not None:
        event["postflop_actor_candidate_seats"] = [
            int(v)
            for v in sorted({int(seat_no) for seat_no in list(candidate_seats) if _safe_int(seat_no) is not None})
        ]
    event["postflop_expected_next_actor_seat"] = _safe_int(expected_next_actor_seat)
    event["postflop_last_aggressor_seat"] = _safe_int(last_aggressor_seat)


def _collect_postflop_active_cycle(
    *,
    hand: Mapping[str, Any],
    bridge_state: Mapping[str, Any],
    inference_state: Mapping[str, Any],
    seat_map: Mapping[int, str],
    player_to_seat: Mapping[str, int],
) -> List[int]:
    conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    reliable_active = [
        int(v)
        for v in list(conflict_control.get("reliable_active_seats") or [])
        if _safe_int(v) is not None
    ]
    cycle: Set[int] = set()
    if reliable_active:
        for seat_no in reliable_active:
            cycle.add(int(seat_no))
    for seat_no in list(inference_state.get("active_seats") or []):
        seat_idx = _safe_int(seat_no)
        if seat_idx is not None:
            cycle.add(int(seat_idx))
    for seat_no in list(bridge_state.get("active_seats") or []):
        seat_idx = _safe_int(seat_no)
        if seat_idx is not None:
            cycle.add(int(seat_idx))
    for seat_no, flag in _to_int_keyed_bool_map(bridge_state.get("active_seat_signals")).items():
        if bool(flag):
            cycle.add(int(seat_no))
    for player in list(hand.get("active_players_at_hand_start") or []):
        seat_idx = _safe_int(player_to_seat.get(str(player)))
        if seat_idx is not None:
            cycle.add(int(seat_idx))
    for key in ("preflop_events", "flop_events", "turn_events", "river_events"):
        for row in list(hand.get(key) or []):
            if not isinstance(row, dict):
                continue
            seat_idx = _safe_int(row.get("actor_seat"))
            if seat_idx is None:
                actor = str(row.get("actor") or "").strip()
                seat_idx = _safe_int(player_to_seat.get(actor)) if actor else None
            if seat_idx is not None:
                cycle.add(int(seat_idx))
    if len(cycle) < 2 and seat_map:
        for seat_no in seat_map.keys():
            seat_idx = _safe_int(seat_no)
            if seat_idx is not None:
                cycle.add(int(seat_idx))
    if reliable_active and bool(conflict_control.get("has_conflicts")):
        constrained = sorted({int(v) for v in cycle if int(v) in set(reliable_active)})
        if len(constrained) >= 2:
            return constrained
    return sorted(int(v) for v in cycle)


def _derive_postflop_first_actor_seat(
    *,
    order_report: Mapping[str, Any],
    inference_state: Mapping[str, Any],
    bridge_state: Mapping[str, Any],
    cycle: Sequence[int],
) -> Optional[int]:
    postflop_first = _safe_int(order_report.get("postflop_first_actor_seat"))
    if postflop_first is not None and int(postflop_first) in set(cycle):
        return int(postflop_first)

    button_seat = _safe_int(inference_state.get("button_seat"))
    if button_seat is None:
        button_seat = _safe_int(bridge_state.get("button_seat"))
    if button_seat is not None and int(button_seat) in set(cycle):
        nxt = _next_seat_in_cycle(int(button_seat), cycle)
        if nxt is not None:
            return int(nxt)

    sb_seat = _safe_int(inference_state.get("sb_seat"))
    if sb_seat is None:
        sb_seat = _safe_int(bridge_state.get("sb_seat"))
    if sb_seat is not None and int(sb_seat) in set(cycle):
        return int(sb_seat)

    bb_seat = _safe_int(inference_state.get("bb_seat"))
    if bb_seat is None:
        bb_seat = _safe_int(bridge_state.get("bb_seat"))
    if bb_seat is not None and int(bb_seat) in set(cycle):
        nxt = _next_seat_in_cycle(int(bb_seat), cycle)
        if nxt is not None:
            return int(nxt)

    if len(cycle) == 1:
        return int(cycle[0])
    return None


def _recover_postflop_actor_identities_with_bridge(hand: Dict[str, Any]) -> Dict[str, Any]:
    bridge_state = dict(hand.get("inference_bridge_state") or {})
    bridge_conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    bridge_conflict_codes = {
        str(v).strip()
        for v in list(bridge_conflict_control.get("conflict_reason_codes") or [])
        if str(v).strip()
    }
    inference_layer = dict(hand.get("inference_layer") or {})
    inference_state = dict(inference_layer.get("state") or {})
    order_report = dict((dict(inference_layer.get("reports") or {})).get("positions_and_order") or {})
    seat_map = _to_int_keyed_str_map(hand.get("seat_map") or {})
    player_to_seat = {str(player): int(seat_no) for seat_no, player in seat_map.items()}
    preflop_disabled_reasons = {
        str(v).strip()
        for v in list((dict(hand.get("preflop_inference") or {}).get("disabled_reasons") or []))
        if str(v).strip()
    }
    preflop_order_status = dict((dict(hand.get("preflop_inference") or {}).get("order_basis_status") or {}))
    preflop_basis_level = _normalize_order_basis_level(
        preflop_order_status.get("basis_tier") or preflop_order_status.get("order_basis_level")
    )
    bridge_basis_levels = dict(bridge_conflict_control.get("order_basis_levels") or {})
    if preflop_basis_level == ORDER_BASIS_LEVEL_UNUSABLE:
        preflop_basis_level = _normalize_order_basis_level(bridge_basis_levels.get("preflop_order_basis"))

    active_cycle = _collect_postflop_active_cycle(
        hand=hand,
        bridge_state=bridge_state,
        inference_state=inference_state,
        seat_map=seat_map,
        player_to_seat=player_to_seat,
    )
    postflop_first_actor = _derive_postflop_first_actor_seat(
        order_report=order_report,
        inference_state=inference_state,
        bridge_state=bridge_state,
        cycle=active_cycle,
    )
    allow_postflop_recovery_usage = bool(bridge_conflict_control.get("allow_postflop_recovery_usage", True))
    global_basis_level = _normalize_order_basis_level(bridge_basis_levels.get("postflop_global_basis"))
    if global_basis_level == ORDER_BASIS_LEVEL_UNUSABLE:
        if len(active_cycle) >= 2 and postflop_first_actor is not None and allow_postflop_recovery_usage:
            global_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
        elif len(active_cycle) >= 2 and postflop_first_actor is not None:
            global_basis_level = ORDER_BASIS_LEVEL_WEAK
    global_basis_diagnostics = {
        "basis_tier": str(global_basis_level),
        "preflop_basis_tier": str(preflop_basis_level),
        "allow_postflop_recovery_usage": bool(allow_postflop_recovery_usage),
        "bridge_conflict_codes_count": int(len(bridge_conflict_codes)),
        "active_cycle_size": int(len(active_cycle)),
        "postflop_first_actor_seat": _safe_int(postflop_first_actor),
        "usable": bool(
            _order_basis_level_is_usable(global_basis_level)
            and len(active_cycle) >= 2
            and postflop_first_actor is not None
        ),
        "safe_downstream_usage": bool(_order_basis_level_allows_safe_downstream(global_basis_level)),
        "downstream_usage_mode": _order_basis_downstream_usage_mode(global_basis_level),
        "missing_order_state": bool(global_basis_level == ORDER_BASIS_LEVEL_UNUSABLE and not active_cycle),
        "weak_order_state": bool(global_basis_level == ORDER_BASIS_LEVEL_WEAK),
    }

    reason_code_counts: Counter[str] = Counter()
    failure_reason_counts: Counter[str] = Counter()
    provenance_counts: Counter[str] = Counter()
    order_basis_failure_reason_counts: Counter[str] = Counter()
    street_stats: Dict[str, Dict[str, int]] = {
        street: {
            "attempted": 0,
            "supported_events": 0,
            "resolved": 0,
            "ambiguous": 0,
            "unresolved_before": 0,
            "unresolved_after": 0,
        }
        for street in POSTFLOP_STREETS
    }
    street_local_basis_diagnostics: Dict[str, Dict[str, int]] = {
        street: {
            "supported_events": 0,
            "events_with_pointer_candidate": 0,
            "events_with_single_candidate": 0,
            "events_with_minimal_safe_basis": 0,
            "events_with_relaxed_live_candidates": 0,
            "events_with_no_viable_basis": 0,
            "events_recovered_while_global_basis_denied": 0,
            "max_live_candidates": 0,
            "max_not_acted_candidates": 0,
        }
        for street in POSTFLOP_STREETS
    }
    event_rows: List[Dict[str, Any]] = []

    total_attempted = 0
    total_recovered = 0
    total_ambiguous = 0
    unresolved_before = 0
    unresolved_after = 0
    max_relaxed_candidate_guardrail_used = int(POSTFLOP_MINIMAL_SAFE_MAX_RELAXED_CANDIDATES)

    reliable_active_seats: List[int] = [
        int(v)
        for v in list(bridge_conflict_control.get("reliable_active_seats") or [])
        if _safe_int(v) is not None and int(v) in set(active_cycle)
    ]
    if len(reliable_active_seats) < 2:
        reliable_active_seats = [int(v) for v in list(active_cycle or [])]

    folded: Set[int] = {
        int(v)
        for v in list(inference_state.get("folded_seats") or [])
        if _safe_int(v) is not None and int(v) in set(active_cycle)
    }
    for event in list(hand.get("preflop_events") or []):
        if not isinstance(event, dict):
            continue
        if _event_type(event) != "folds":
            continue
        seat_idx = _safe_int(event.get("actor_seat"))
        if seat_idx is None:
            actor_name = str(event.get("actor") or "").strip()
            seat_idx = _safe_int(player_to_seat.get(actor_name)) if actor_name else None
        if seat_idx is not None and int(seat_idx) in set(active_cycle):
            folded.add(int(seat_idx))

    for street in POSTFLOP_STREETS:
        events = [row for row in list(hand.get(f"{street}_events") or []) if isinstance(row, dict)]
        if not events:
            continue

        pointer = _first_live_seat_in_cycle(
            start_seat=postflop_first_actor,
            cycle=active_cycle,
            folded=folded,
            blocked=None,
        )
        acted_in_cycle: Set[int] = set()
        street_bet_open = False
        last_aggressor: Optional[int] = None
        street_known_actor_seats: Set[int] = set()

        for event in events:
            event_type = _event_type(event)
            if event_type not in ACTION_EVENT_TYPES:
                continue
            if event_type not in POSTFLOP_RECOVERY_EVENT_TYPES:
                seat_idx = _safe_int(event.get("actor_seat"))
                if seat_idx is None:
                    actor = str(event.get("actor") or "").strip()
                    seat_idx = _safe_int(player_to_seat.get(actor)) if actor else None
                if seat_idx is not None and int(seat_idx) in set(active_cycle):
                    acted_in_cycle.add(int(seat_idx))
                    pointer = _first_live_seat_in_cycle(
                        start_seat=_next_seat_in_cycle(int(seat_idx), active_cycle),
                        cycle=active_cycle,
                        folded=folded,
                        blocked=acted_in_cycle,
                    )
                continue

            street_stats[street]["supported_events"] = int(street_stats[street]["supported_events"]) + 1
            street_local_basis = street_local_basis_diagnostics[street]
            street_local_basis["supported_events"] = int(street_local_basis["supported_events"]) + 1
            actor_name = str(event.get("actor") or "").strip()
            actor_seat = _safe_int(event.get("actor_seat"))
            mapped_seat = _safe_int(player_to_seat.get(actor_name)) if actor_name else None

            if actor_seat is None and mapped_seat is not None and int(mapped_seat) in set(active_cycle):
                actor_seat = int(mapped_seat)
                event["actor_seat"] = int(mapped_seat)

            unresolved_actor = _postflop_actor_is_unresolved(event)
            if unresolved_actor:
                unresolved_before += 1
                street_stats[street]["unresolved_before"] = int(street_stats[street]["unresolved_before"]) + 1
                total_attempted += 1
                street_stats[street]["attempted"] = int(street_stats[street]["attempted"]) + 1
            reason_codes: List[str] = []
            provenance = POSTFLOP_PROVENANCE_CONFIRMED
            confidence_tier = "high"
            confidence_score = 0.99
            resolution_status = "confirmed"
            recovered = False
            candidate_seats: List[int] = []
            candidate_pool_live: List[int] = []
            candidate_pool_not_acted: List[int] = []
            candidate_pool: List[int] = []
            pointer_candidate: Optional[int] = None
            order_basis_level_used = "global_basis"
            order_basis_failure_reasons: List[str] = []
            minimal_safe_basis_for_recovery = False

            if unresolved_actor:
                if actor_seat is not None and int(actor_seat) in set(active_cycle):
                    inferred_actor = str(seat_map.get(int(actor_seat)) or "").strip()
                    if inferred_actor:
                        event["actor"] = inferred_actor
                        event["actor_raw"] = event.get("actor_raw") or inferred_actor
                        event["actor_resolved"] = True
                        event["unresolved_actor"] = False
                        event["actor_resolution_mode"] = POSTFLOP_PROVENANCE_FILLED_SEAT_MAP
                        event["actor_seat_derivation_reason_code"] = POSTFLOP_PROVENANCE_FILLED_SEAT_MAP
                        event["actor_seat_derivation_from_bridge_state"] = True
                        provenance = POSTFLOP_PROVENANCE_FILLED_SEAT_MAP
                        reason_codes = ["postflop_actor_filled_from_known_seat_map"]
                        confidence_tier = "high"
                        confidence_score = 0.96
                        resolution_status = "derived"
                        recovered = True
                        order_basis_level_used = "street_local_basis"
                    else:
                        reason_codes = ["postflop_actor_seat_without_mapped_player"]
                else:
                    candidate_pool_live = [int(seat_no) for seat_no in active_cycle if int(seat_no) not in folded]
                    candidate_pool_not_acted = [int(seat_no) for seat_no in candidate_pool_live if int(seat_no) not in acted_in_cycle]
                    candidate_pool = list(candidate_pool_live)
                    if candidate_pool_not_acted:
                        candidate_pool = list(candidate_pool_not_acted)
                        reason_codes.append("postflop_candidates_narrowed_by_cycle_progress")
                    pointer_candidate = _first_live_seat_in_cycle(
                        start_seat=pointer,
                        cycle=active_cycle,
                        folded=folded,
                        blocked=acted_in_cycle,
                    )
                    if pointer_candidate is not None and int(pointer_candidate) not in candidate_pool:
                        pointer_candidate = None

                    if not candidate_pool_live and len(reliable_active_seats) >= 2:
                        relaxed_live = [int(seat_no) for seat_no in reliable_active_seats if int(seat_no) in set(active_cycle)]
                        if len(relaxed_live) >= 2:
                            candidate_pool_live = list(relaxed_live)
                            candidate_pool_not_acted = [
                                int(seat_no) for seat_no in candidate_pool_live if int(seat_no) not in acted_in_cycle
                            ]
                            candidate_pool = (
                                list(candidate_pool_not_acted)
                                if candidate_pool_not_acted
                                else list(candidate_pool_live)
                            )
                            if not any(
                                str(code or "").strip() == "postflop_candidates_narrowed_by_cycle_progress"
                                for code in reason_codes
                            ):
                                reason_codes.append("postflop_candidates_narrowed_by_cycle_progress")
                            reason_codes.append("postflop_relaxed_live_candidates_from_reliable_active_seats")
                            street_local_basis["events_with_relaxed_live_candidates"] = int(
                                street_local_basis.get("events_with_relaxed_live_candidates") or 0
                            ) + 1
                            relaxed_pointer = _first_live_seat_in_cycle(
                                start_seat=pointer if pointer is not None else postflop_first_actor,
                                cycle=candidate_pool_live,
                                folded=set(),
                                blocked=acted_in_cycle,
                            )
                            if relaxed_pointer is None:
                                relaxed_pointer = _first_live_seat_in_cycle(
                                    start_seat=postflop_first_actor,
                                    cycle=candidate_pool_live,
                                    folded=set(),
                                    blocked=acted_in_cycle,
                                )
                            if relaxed_pointer is not None and int(relaxed_pointer) in set(candidate_pool):
                                pointer_candidate = int(relaxed_pointer)

                    guard_block_reason = ""
                    if event_type == "raises_to" and not street_bet_open:
                        guard_block_reason = "postflop_raise_without_open_bet_guard"
                    elif event_type == "calls" and not street_bet_open:
                        guard_block_reason = "postflop_call_without_open_bet_guard"
                    elif event_type == "checks" and street_bet_open:
                        guard_block_reason = "postflop_check_with_open_bet_guard"
                    elif event_type == "bets" and street_bet_open:
                        guard_block_reason = "postflop_second_bet_without_raise_guard"

                    if guard_block_reason:
                        reason_codes.append(guard_block_reason)
                        reason_codes.append("postflop_failure_open_bet_state_conflict")
                        provenance = POSTFLOP_PROVENANCE_AMBIGUOUS
                        confidence_tier = "low"
                        confidence_score = 0.15
                        resolution_status = "ambiguous"
                    else:
                        if pointer_candidate is not None:
                            candidate_seats = [int(pointer_candidate)]
                            reason_codes.append("postflop_expected_next_actor_by_order")
                            provenance = POSTFLOP_PROVENANCE_DERIVED_ORDER
                            confidence_tier = "high"
                            confidence_score = 0.93
                            resolution_status = "derived"
                            recovered = True
                            order_basis_level_used = (
                                "global_basis"
                                if bool(global_basis_diagnostics.get("safe_downstream_usage"))
                                else "street_local_basis"
                            )
                        elif len(candidate_pool) == 1:
                            candidate_seats = [int(candidate_pool[0])]
                            reason_codes.append("postflop_single_remaining_candidate")
                            provenance = POSTFLOP_PROVENANCE_DERIVED_SINGLE
                            confidence_tier = "medium"
                            confidence_score = 0.84
                            resolution_status = "derived"
                            recovered = True
                            order_basis_level_used = "street_local_basis"
                        else:
                            relaxed_candidate_pool = [int(seat_no) for seat_no in active_cycle if int(seat_no) not in acted_in_cycle]
                            if not relaxed_candidate_pool:
                                relaxed_candidate_pool = [int(seat_no) for seat_no in active_cycle]
                            relaxed_guardrail = int(POSTFLOP_MINIMAL_SAFE_MAX_RELAXED_CANDIDATES)
                            if (
                                not bool(allow_postflop_recovery_usage)
                                and len(reliable_active_seats) >= 2
                                and len(reliable_active_seats) <= 5
                            ):
                                relaxed_guardrail = max(relaxed_guardrail, int(len(reliable_active_seats)))
                            max_relaxed_candidate_guardrail_used = max(
                                int(max_relaxed_candidate_guardrail_used),
                                int(relaxed_guardrail),
                            )
                            relaxed_pointer_candidate: Optional[int] = None
                            if (
                                not candidate_pool
                                and bool(active_cycle)
                                and bool(postflop_first_actor is not None or street_known_actor_seats or last_aggressor is not None)
                            ):
                                pointer_seed = pointer
                                if pointer_seed is None or int(pointer_seed) not in set(active_cycle):
                                    pointer_seed = postflop_first_actor
                                relaxed_pointer_candidate = _first_live_seat_in_cycle(
                                    start_seat=pointer_seed,
                                    cycle=active_cycle,
                                    folded=set(),
                                    blocked=acted_in_cycle,
                                )
                                if relaxed_pointer_candidate is None:
                                    relaxed_pointer_candidate = _first_live_seat_in_cycle(
                                        start_seat=pointer_seed,
                                        cycle=active_cycle,
                                        folded=set(),
                                        blocked=None,
                                    )
                                if (
                                    relaxed_pointer_candidate is not None
                                    and int(relaxed_pointer_candidate) in set(relaxed_candidate_pool)
                                    and len(relaxed_candidate_pool) <= int(relaxed_guardrail)
                                ):
                                    candidate_seats = [int(relaxed_pointer_candidate)]
                                    reason_codes.append("postflop_expected_next_actor_by_local_order_basis")
                                    reason_codes.append(POSTFLOP_MINIMAL_SAFE_HEURISTIC_REASON)
                                    if int(relaxed_guardrail) > int(POSTFLOP_MINIMAL_SAFE_MAX_RELAXED_CANDIDATES):
                                        reason_codes.append("postflop_conflict_bounded_relaxed_guardrail")
                                    if not bool(allow_postflop_recovery_usage):
                                        reason_codes.append("postflop_local_basis_used_despite_global_basis_downgrade")
                                    provenance = POSTFLOP_PROVENANCE_DERIVED_ORDER
                                    confidence_tier = "medium"
                                    confidence_score = 0.78
                                    resolution_status = "derived"
                                    recovered = True
                                    minimal_safe_basis_for_recovery = True
                                    order_basis_level_used = "minimal_safe_basis_for_recovery"
                                elif (
                                    relaxed_pointer_candidate is not None
                                    and int(relaxed_pointer_candidate) in set(relaxed_candidate_pool)
                                ):
                                    reason_codes.append("postflop_relaxed_candidate_pool_exceeds_guardrail")

                            if not recovered:
                                candidate_seats = [int(v) for v in list(candidate_pool)]
                                if not candidate_pool:
                                    reason_codes.append("postflop_no_remaining_candidates")
                                else:
                                    reason_codes.append("postflop_multiple_remaining_candidates")
                                    reason_codes.append("postflop_failure_multiple_candidates")
                                if pointer is None:
                                    reason_codes.append("postflop_order_pointer_missing")
                                order_basis_failure_reasons = _derive_postflop_order_basis_failure_reasons(
                                    active_cycle=active_cycle,
                                    live_candidate_count=len(candidate_pool_live),
                                    pointer=pointer,
                                    pointer_candidate=pointer_candidate,
                                    postflop_first_actor=postflop_first_actor,
                                    street_known_actor_seats=street_known_actor_seats,
                                    last_aggressor=last_aggressor,
                                    allow_postflop_recovery_usage=allow_postflop_recovery_usage,
                                    bridge_conflict_codes=bridge_conflict_codes,
                                    global_basis_level=str(global_basis_diagnostics.get("basis_tier") or ORDER_BASIS_LEVEL_UNUSABLE),
                                )
                                reason_codes.append("postflop_failure_no_viable_order_basis")
                                provenance = POSTFLOP_PROVENANCE_AMBIGUOUS
                                confidence_tier = "low"
                                confidence_score = 0.1
                                resolution_status = "ambiguous"

                    if recovered and candidate_seats:
                        resolved_seat = int(candidate_seats[0])
                        inferred_actor = str(seat_map.get(int(resolved_seat)) or "").strip()
                        if inferred_actor:
                            event["actor_seat"] = int(resolved_seat)
                            event["actor"] = inferred_actor
                            event["actor_raw"] = event.get("actor_raw") or inferred_actor
                            event["actor_resolved"] = True
                            event["unresolved_actor"] = False
                            event["actor_seat_derived"] = True
                            event["actor_seat_derivation_from_bridge_state"] = True
                            event["actor_seat_derivation_reason_code"] = str(provenance)
                            event["actor_resolution_mode"] = str(provenance)
                        else:
                            recovered = False
                            provenance = POSTFLOP_PROVENANCE_AMBIGUOUS
                            confidence_tier = "low"
                            confidence_score = 0.1
                            resolution_status = "ambiguous"
                            reason_codes.append("postflop_candidate_without_known_actor_name")

                    street_local_basis["max_live_candidates"] = max(
                        int(street_local_basis.get("max_live_candidates") or 0),
                        int(len(candidate_pool_live)),
                    )
                    street_local_basis["max_not_acted_candidates"] = max(
                        int(street_local_basis.get("max_not_acted_candidates") or 0),
                        int(len(candidate_pool_not_acted)),
                    )
                    if pointer_candidate is not None:
                        street_local_basis["events_with_pointer_candidate"] = int(
                            street_local_basis.get("events_with_pointer_candidate") or 0
                        ) + 1
                    if len(candidate_pool) == 1:
                        street_local_basis["events_with_single_candidate"] = int(
                            street_local_basis.get("events_with_single_candidate") or 0
                        ) + 1

                if not recovered:
                    if not order_basis_failure_reasons and "postflop_failure_no_viable_order_basis" in set(reason_codes):
                        order_basis_failure_reasons = _derive_postflop_order_basis_failure_reasons(
                            active_cycle=active_cycle,
                            live_candidate_count=len(candidate_pool_live),
                            pointer=pointer,
                            pointer_candidate=pointer_candidate,
                            postflop_first_actor=postflop_first_actor,
                            street_known_actor_seats=street_known_actor_seats,
                            last_aggressor=last_aggressor,
                            allow_postflop_recovery_usage=allow_postflop_recovery_usage,
                            bridge_conflict_codes=bridge_conflict_codes,
                            global_basis_level=str(global_basis_diagnostics.get("basis_tier") or ORDER_BASIS_LEVEL_UNUSABLE),
                        )
                    for reason in list(order_basis_failure_reasons):
                        reason_text = str(reason or "").strip()
                        if reason_text:
                            order_basis_failure_reason_counts[reason_text] += 1
                    if pointer is None and "postflop_failure_no_viable_order_basis" not in reason_codes:
                        reason_codes.append("postflop_failure_no_viable_order_basis")
                    if len(candidate_seats) > 1 and "postflop_failure_multiple_candidates" not in reason_codes:
                        reason_codes.append("postflop_failure_multiple_candidates")
                    if (
                        "insufficient_active_seats" in preflop_disabled_reasons
                        and "postflop_failure_insufficient_active_seats_inherited_from_preflop" not in reason_codes
                    ):
                        reason_codes.append("postflop_failure_insufficient_active_seats_inherited_from_preflop")
                    if (
                        bridge_conflict_codes
                        and not bool(bridge_conflict_control.get("allow_postflop_recovery_usage", True))
                        and "postflop_failure_bridge_conflict_contamination" not in reason_codes
                    ):
                        reason_codes.append("postflop_failure_bridge_conflict_contamination")

                    total_ambiguous += 1
                    unresolved_after += 1
                    street_stats[street]["ambiguous"] = int(street_stats[street]["ambiguous"]) + 1
                    street_stats[street]["unresolved_after"] = int(street_stats[street]["unresolved_after"]) + 1
                    if "postflop_failure_no_viable_order_basis" in set(reason_codes):
                        street_local_basis["events_with_no_viable_basis"] = int(
                            street_local_basis.get("events_with_no_viable_basis") or 0
                        ) + 1
                    if not bool(event.get("unresolved_actor")):
                        event["unresolved_actor"] = "[postflop_actor_ambiguous]"
                    event["actor_resolved"] = False
                    event["actor"] = event.get("actor") if str(event.get("actor") or "").strip() else None
                else:
                    total_recovered += 1
                    street_stats[street]["resolved"] = int(street_stats[street]["resolved"]) + 1
                    if bool(minimal_safe_basis_for_recovery):
                        street_local_basis["events_with_minimal_safe_basis"] = int(
                            street_local_basis.get("events_with_minimal_safe_basis") or 0
                        ) + 1
                    if not bool(allow_postflop_recovery_usage):
                        street_local_basis["events_recovered_while_global_basis_denied"] = int(
                            street_local_basis.get("events_recovered_while_global_basis_denied") or 0
                        ) + 1

                _apply_postflop_provenance(
                    event=event,
                    provenance=provenance,
                    reason_codes=reason_codes,
                    confidence_tier=confidence_tier,
                    confidence_score=confidence_score,
                    candidate_seats=candidate_seats if candidate_seats else None,
                    status=resolution_status,
                    recovered=recovered,
                    expected_next_actor_seat=pointer,
                    last_aggressor_seat=last_aggressor,
                )
            else:
                _apply_postflop_provenance(
                    event=event,
                    provenance=POSTFLOP_PROVENANCE_CONFIRMED,
                    reason_codes=["postflop_actor_confirmed_direct"],
                    confidence_tier="high",
                    confidence_score=0.99,
                    candidate_seats=[int(actor_seat)] if actor_seat is not None else None,
                    status="confirmed",
                    recovered=False,
                    expected_next_actor_seat=pointer,
                    last_aggressor_seat=last_aggressor,
                )

            event_seat = _safe_int(event.get("actor_seat"))
            if event_seat is None:
                actor_name = str(event.get("actor") or "").strip()
                event_seat = _safe_int(player_to_seat.get(actor_name)) if actor_name else None

            if event_seat is not None and int(event_seat) in set(active_cycle):
                street_known_actor_seats.add(int(event_seat))
                if event_type == "folds":
                    folded.add(int(event_seat))
                if event_type in {"bets", "raises_to"}:
                    street_bet_open = True
                    last_aggressor = int(event_seat)
                    acted_in_cycle = {int(event_seat)}
                else:
                    acted_in_cycle.add(int(event_seat))

                pointer = _first_live_seat_in_cycle(
                    start_seat=_next_seat_in_cycle(int(event_seat), active_cycle),
                    cycle=active_cycle,
                    folded=folded,
                    blocked=acted_in_cycle,
                )
                if pointer is None and _count_live_candidates(cycle=active_cycle, folded=folded, blocked=None) > 0:
                    pointer = _first_live_seat_in_cycle(
                        start_seat=_next_seat_in_cycle(int(event_seat), active_cycle),
                        cycle=active_cycle,
                        folded=folded,
                        blocked=None,
                    )

            reason_codes_now = [str(code) for code in list(event.get("postflop_actor_reason_codes") or []) if str(code).strip()]
            for code in reason_codes_now:
                reason_code_counts[str(code)] += 1
                if str(code).startswith("postflop_failure_"):
                    failure_reason_counts[str(code)] += 1
            provenance_now = str(event.get("postflop_actor_provenance") or "").strip()
            if provenance_now:
                provenance_counts[provenance_now] += 1

            if reason_codes_now or provenance_now:
                source = dict(event.get("source") or {})
                event_rows.append(
                    {
                        "street": str(street),
                        "event_type": str(event_type),
                        "event_index": _safe_int(source.get("event_index")),
                        "actor": str(event.get("actor") or "").strip() or None,
                        "actor_seat": _safe_int(event.get("actor_seat")),
                        "provenance": provenance_now or None,
                        "reason_codes": reason_codes_now,
                        "recovered": bool(event.get("postflop_actor_recovered")),
                        "order_basis_level_used": str(order_basis_level_used),
                        "order_basis_failure_reasons": [str(v) for v in list(order_basis_failure_reasons) if str(v).strip()],
                        "street_local_live_candidates_count": int(len(candidate_pool_live)),
                        "street_local_not_acted_candidates_count": int(len(candidate_pool_not_acted)),
                        "minimal_safe_basis_for_recovery": bool(minimal_safe_basis_for_recovery),
                    }
                )

    result = {
        "version": "postflop_actor_recovery_v2",
        "supported_event_types": sorted(POSTFLOP_RECOVERY_EVENT_TYPES),
        "active_cycle": [int(v) for v in list(active_cycle or [])],
        "postflop_first_actor_seat": _safe_int(postflop_first_actor),
        "attempted_events_count": int(total_attempted),
        "recovered_events_count": int(total_recovered),
        "ambiguous_unresolved_events_count": int(total_ambiguous),
        "supported_unresolved_before_count": int(unresolved_before),
        "supported_unresolved_after_count": int(unresolved_after),
        "recovery_helped": bool(total_recovered > 0),
        "provenance_counts": {k: int(v) for k, v in sorted(provenance_counts.items())},
        "reason_code_counts": {k: int(v) for k, v in sorted(reason_code_counts.items())},
        "failure_reason_counts": {k: int(v) for k, v in sorted(failure_reason_counts.items())},
        "streets": street_stats,
        "events": event_rows,
        "order_basis_failure_reason_counts": {
            k: int(v)
            for k, v in sorted(order_basis_failure_reason_counts.items())
            if str(k).strip()
        },
        "order_basis_diagnostics": {
            "global_basis": global_basis_diagnostics,
            "street_local_basis": street_local_basis_diagnostics,
            "minimal_safe_basis_for_recovery": {
                "enabled": True,
                "max_relaxed_candidate_pool_size": int(max_relaxed_candidate_guardrail_used),
                "heuristic_reason_code": str(POSTFLOP_MINIMAL_SAFE_HEURISTIC_REASON),
                "heuristic_is_temporary": True,
                "used_events_count": int(
                    sum(
                        int(stats.get("events_with_minimal_safe_basis") or 0)
                        for stats in street_local_basis_diagnostics.values()
                    )
                ),
            },
            "failure_reason_counts": {
                k: int(v)
                for k, v in sorted(order_basis_failure_reason_counts.items())
                if str(k).strip()
            },
            "failure_bucket_counts": {
                "order_state_missing_from_source": int(
                    _safe_int(order_basis_failure_reason_counts.get("order_state_missing_from_source")) or 0
                ),
                "order_state_lost_during_merge": int(
                    _safe_int(order_basis_failure_reason_counts.get("order_state_lost_during_merge")) or 0
                ),
                "order_state_denied_by_conflict_control": int(
                    _safe_int(order_basis_failure_reason_counts.get("order_state_denied_by_conflict_control")) or 0
                ),
                "order_state_poisoned_by_conflicting_anchors": int(
                    _safe_int(order_basis_failure_reason_counts.get("order_state_poisoned_by_conflicting_anchors")) or 0
                ),
                "order_state_present_but_marked_unusable_too_aggressively": int(
                    _safe_int(
                        order_basis_failure_reason_counts.get(
                            "order_state_present_but_marked_unusable_too_aggressively"
                        )
                    )
                    or 0
                ),
            },
        },
    }
    hand["postflop_actor_recovery"] = dict(result)

    if isinstance(hand.get("inference_layer"), dict):
        inference = dict(hand.get("inference_layer") or {})
        reports = dict(inference.get("reports") or {})
        reports["postflop_actor_recovery"] = dict(result)
        inference["reports"] = reports
        hand["inference_layer"] = inference

    return result


def _derive_preflop_actor_seats_from_order_state(
    *,
    hand: Dict[str, Any],
    bridge_state: Mapping[str, Any],
    inference_state: Mapping[str, Any],
    seat_map: Mapping[int, str],
    player_to_seat: Mapping[str, int],
) -> Dict[str, Any]:
    preflop_events = [dict(row) for row in list(hand.get("preflop_events") or []) if isinstance(row, dict)]
    if not preflop_events:
        return {
            "derived_count": 0,
            "ambiguous_count": 0,
            "active_cycle": [],
            "pointer_start": None,
            "pointer_source": None,
            "order_basis_usable": False,
            "order_basis_level": ORDER_BASIS_LEVEL_UNUSABLE,
            "next_actor_pointer_usable": False,
            "next_actor_pointer_level": ORDER_BASIS_LEVEL_UNUSABLE,
            "downstream_usage_mode": "blocked",
            "missing_order_state": True,
            "weak_order_state": False,
            "order_basis_failure_reasons": ["no_preflop_events"],
        }

    bridge_unlock = dict(bridge_state.get("preflop_unlock") or {})
    bridge_conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    order_report = dict((((hand.get("inference_layer") or {}).get("reports") or {}).get("positions_and_order") or {}))
    bridge_issues = {str(v).strip() for v in list(bridge_state.get("issues") or []) if str(v).strip()}
    allow_active_seat_usage = bool(bridge_conflict_control.get("allow_active_seat_usage", True))
    allow_preflop_order_usage = bool(bridge_conflict_control.get("allow_preflop_order_usage", True))
    allow_next_actor_pointer_usage = bool(bridge_conflict_control.get("allow_preflop_next_actor_pointer_usage", True))

    bb_seat = _safe_int(inference_state.get("bb_seat"))
    if bb_seat is None:
        bb_seat = _safe_int(bridge_state.get("bb_seat"))
    sb_seat = _safe_int(inference_state.get("sb_seat"))
    if sb_seat is None:
        sb_seat = _safe_int(bridge_state.get("sb_seat"))
    preflop_first = _safe_int(bridge_unlock.get("preflop_first_actor_seat"))
    if preflop_first is None:
        preflop_first = _safe_int(order_report.get("preflop_first_actor_seat"))
    unlock_next_actor = _safe_int(bridge_unlock.get("next_actor_seat"))

    active_cycle: set[int] = set()
    if allow_active_seat_usage:
        for seat_no in list(bridge_conflict_control.get("reliable_active_seats") or []):
            seat_idx = _safe_int(seat_no)
            if seat_idx is not None:
                active_cycle.add(int(seat_idx))
        for seat_no in list(bridge_state.get("active_seats") or []):
            seat_idx = _safe_int(seat_no)
            if seat_idx is not None:
                active_cycle.add(int(seat_idx))
        for seat_no, flag in _to_int_keyed_bool_map(bridge_state.get("active_seat_signals")).items():
            if bool(flag):
                active_cycle.add(int(seat_no))
        for anchor in list(bridge_state.get("derived_forced_anchors") or []):
            if not isinstance(anchor, dict):
                continue
            seat_idx = _safe_int(anchor.get("seat_no"))
            if seat_idx is not None:
                active_cycle.add(int(seat_idx))
    for event in list(hand.get("forced_bets") or []):
        if not isinstance(event, dict):
            continue
        seat_idx = _safe_int(event.get("actor_seat"))
        if seat_idx is not None:
            active_cycle.add(int(seat_idx))
    for player in list(hand.get("active_players_at_hand_start") or []):
        seat_idx = _safe_int(player_to_seat.get(str(player)))
        if seat_idx is not None:
            active_cycle.add(int(seat_idx))
    for event in preflop_events:
        actor_name = str(event.get("actor") or "").strip()
        mapped = _safe_int(player_to_seat.get(actor_name)) if actor_name else None
        seat_idx = _safe_int(event.get("actor_seat"))
        if seat_idx is not None:
            active_cycle.add(int(seat_idx))
        elif mapped is not None:
            active_cycle.add(int(mapped))
    for seat_idx in (bb_seat, sb_seat, preflop_first, unlock_next_actor):
        if seat_idx is not None:
            active_cycle.add(int(seat_idx))
    if len(active_cycle) < 2:
        for seat_no in list(inference_state.get("active_seats") or []):
            seat_idx = _safe_int(seat_no)
            if seat_idx is not None:
                active_cycle.add(int(seat_idx))

    cycle = sorted(int(v) for v in active_cycle)
    if not cycle:
        return {
            "derived_count": 0,
            "ambiguous_count": 0,
            "active_cycle": [],
            "pointer_start": None,
            "pointer_source": None,
            "order_basis_usable": False,
            "order_basis_level": ORDER_BASIS_LEVEL_UNUSABLE,
            "next_actor_pointer_usable": False,
            "next_actor_pointer_level": ORDER_BASIS_LEVEL_UNUSABLE,
            "downstream_usage_mode": "blocked",
            "missing_order_state": True,
            "weak_order_state": False,
            "order_basis_failure_reasons": ["active_cycle_unavailable", "preflop_order_state_missing_from_source"],
        }

    pointer: Optional[int] = None
    pointer_source: Optional[str] = None
    order_basis_failure_reasons: List[str] = []
    has_order_anchor = bool(
        (preflop_first is not None and int(preflop_first) in cycle)
        or (bb_seat is not None and int(bb_seat) in cycle)
        or (unlock_next_actor is not None and int(unlock_next_actor) in cycle)
    )
    preflop_conflicted = bool(
        "conflicting_preflop_next_actor_anchor" in bridge_issues
        or "conflicting_preflop_first_actor_anchor" in bridge_issues
    )
    if not allow_preflop_order_usage:
        order_basis_failure_reasons.append("bridge_conflict_denied_preflop_order_basis")
        if has_order_anchor and len(cycle) >= 2:
            order_basis_failure_reasons.append("preflop_order_state_denied_by_conflict_control")
    if len(cycle) < 2:
        order_basis_failure_reasons.append("insufficient_preflop_active_cycle")
        order_basis_failure_reasons.append("preflop_order_state_missing_from_source")
    if preflop_first is None and bb_seat is None and unlock_next_actor is None:
        order_basis_failure_reasons.append("preflop_order_anchor_missing")
        order_basis_failure_reasons.append("preflop_order_state_missing_from_source")
    if preflop_conflicted:
        order_basis_failure_reasons.append("preflop_order_state_poisoned_by_conflicting_anchors")

    order_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    if len(cycle) >= 2 and has_order_anchor:
        if allow_preflop_order_usage and not preflop_conflicted:
            if unlock_next_actor is not None and preflop_first is not None:
                order_basis_level = ORDER_BASIS_LEVEL_CONFIRMED
            else:
                order_basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
        elif allow_preflop_order_usage:
            order_basis_level = ORDER_BASIS_LEVEL_WEAK
        else:
            order_basis_level = ORDER_BASIS_LEVEL_WEAK
    elif len(cycle) >= 2 and not has_order_anchor:
        order_basis_level = ORDER_BASIS_LEVEL_UNUSABLE
    order_basis_usable = bool(_order_basis_level_is_usable(order_basis_level))

    next_actor_pointer_level = ORDER_BASIS_LEVEL_UNUSABLE
    if unlock_next_actor is not None and int(unlock_next_actor) in cycle:
        if allow_next_actor_pointer_usage and not preflop_conflicted and _order_basis_level_allows_safe_downstream(order_basis_level):
            next_actor_pointer_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
        elif _order_basis_level_is_usable(order_basis_level):
            next_actor_pointer_level = ORDER_BASIS_LEVEL_WEAK
        else:
            next_actor_pointer_level = ORDER_BASIS_LEVEL_UNUSABLE
    elif _order_basis_level_is_usable(order_basis_level):
        next_actor_pointer_level = ORDER_BASIS_LEVEL_WEAK

    next_actor_pointer_usable = bool(
        _order_basis_level_allows_safe_downstream(next_actor_pointer_level)
    )
    if not next_actor_pointer_usable and unlock_next_actor is not None:
        order_basis_failure_reasons.append("preflop_next_actor_pointer_not_usable")

    if next_actor_pointer_usable:
        pointer = int(unlock_next_actor)
        pointer_source = "derived_from_next_actor_pointer"
    elif order_basis_usable and preflop_first is not None and int(preflop_first) in cycle:
        pointer = int(preflop_first)
        pointer_source = "derived_from_preflop_order"
    elif order_basis_usable and bb_seat is not None and int(bb_seat) in cycle:
        pointer = _next_seat_in_cycle(int(bb_seat), cycle)
        pointer_source = "derived_from_preflop_order"

    has_postflop_actions = any(
        _event_type(ev) in ACTION_EVENT_TYPES
        for key in ("flop_events", "turn_events", "river_events")
        for ev in list(hand.get(key) or [])
        if isinstance(ev, dict)
    )
    folded: set[int] = set()
    if not has_postflop_actions:
        for seat_no in list(inference_state.get("folded_seats") or []):
            seat_idx = _safe_int(seat_no)
            if seat_idx is not None and int(seat_idx) in cycle:
                folded.add(int(seat_idx))

    derived_count = 0
    ambiguous_count = 0

    for event in list(hand.get("preflop_events") or []):
        if not isinstance(event, dict):
            continue
        event_type = _event_type(event)
        if event_type not in ACTION_EVENT_TYPES:
            continue

        actor_name = str(event.get("actor") or "").strip()
        mapped_seat = _safe_int(player_to_seat.get(actor_name)) if actor_name else None
        actor_seat = _safe_int(event.get("actor_seat"))

        if actor_seat is None and mapped_seat is not None:
            event["actor_seat"] = int(mapped_seat)
            event["actor_resolved"] = True
            event["unresolved_actor"] = False
            event["actor_resolution_mode"] = "filled_by_bridged_seat_map"
            event["actor_seat_derivation_reason_code"] = "filled_by_bridged_seat_map"
            actor_seat = int(mapped_seat)

        if actor_seat is None:
            if not order_basis_usable:
                ambiguous_count += 1
                event["actor_seat_derivation_ambiguous"] = True
                event["actor_seat_derivation_reason_code"] = "preflop_order_basis_not_usable"
                event["actor_seat_derivation_from_bridge_state"] = True
            else:
                remaining_active = [seat_no for seat_no in cycle if int(seat_no) not in folded]
                pointer_candidate: Optional[int] = None
                if pointer is not None and int(pointer) in cycle:
                    pointer_candidate = int(pointer)
                    loops = 0
                    while pointer_candidate in folded and loops < len(cycle):
                        nxt = _next_seat_in_cycle(int(pointer_candidate), cycle)
                        if nxt is None:
                            break
                        pointer_candidate = int(nxt)
                        loops += 1
                    if pointer_candidate in folded:
                        pointer_candidate = None

                candidates: set[int] = set()
                candidate_reason: Dict[int, str] = {}
                if pointer_candidate is not None:
                    candidates.add(int(pointer_candidate))
                    candidate_reason[int(pointer_candidate)] = (
                        str(pointer_source) if str(pointer_source or "").strip() else "derived_from_preflop_order"
                    )
                if len(remaining_active) == 1:
                    only = int(remaining_active[0])
                    candidates.add(only)
                    candidate_reason.setdefault(only, "derived_from_remaining_active")
                if mapped_seat is not None and int(mapped_seat) in cycle:
                    candidates.add(int(mapped_seat))
                    candidate_reason.setdefault(int(mapped_seat), "filled_by_bridged_seat_map")

                if (
                    pointer_candidate is not None
                    and mapped_seat is not None
                    and int(mapped_seat) in cycle
                    and int(mapped_seat) != int(pointer_candidate)
                ):
                    candidates = {int(pointer_candidate), int(mapped_seat)}

                if len(candidates) == 1:
                    resolved_seat = int(next(iter(candidates)))
                    reason_code = str(candidate_reason.get(int(resolved_seat)) or "derived_from_preflop_order")
                    event["actor_seat"] = int(resolved_seat)
                    if not actor_name:
                        guessed_actor = str(seat_map.get(int(resolved_seat)) or "").strip()
                        if guessed_actor:
                            event["actor"] = guessed_actor
                    event["actor_resolved"] = bool(str(event.get("actor") or "").strip())
                    if bool(event.get("actor_resolved")):
                        event["unresolved_actor"] = False
                    event["actor_seat_derived"] = True
                    event["actor_seat_derivation_reason_code"] = reason_code
                    event["actor_seat_derivation_from_bridge_state"] = True
                    event["actor_resolution_mode"] = reason_code
                    actor_seat = int(resolved_seat)
                    derived_count += 1
                else:
                    ambiguous_count += 1
                    if pointer is None and len(remaining_active) > 1:
                        ambiguous_reason = "preflop_order_pointer_missing"
                    elif not remaining_active:
                        ambiguous_reason = "preflop_order_conflict_no_remaining_active"
                    elif len(candidates) > 1:
                        ambiguous_reason = "preflop_order_ambiguous_candidates"
                    else:
                        ambiguous_reason = "actor_truly_unknown"
                    event["actor_seat_derivation_ambiguous"] = True
                    event["actor_seat_derivation_reason_code"] = ambiguous_reason
                    event["actor_seat_derivation_from_bridge_state"] = True

        resolved_seat = _safe_int(event.get("actor_seat"))
        if resolved_seat is None or int(resolved_seat) not in cycle:
            continue
        if event_type in {"folds", "is_all_in"}:
            folded.add(int(resolved_seat))

        nxt = _next_seat_in_cycle(int(resolved_seat), cycle)
        if nxt is None:
            pointer = None
            continue
        pointer = int(nxt)
        loops = 0
        while pointer is not None and int(pointer) in folded and loops < len(cycle):
            nxt = _next_seat_in_cycle(int(pointer), cycle)
            if nxt is None:
                break
            pointer = int(nxt)
            loops += 1

    return {
        "derived_count": int(derived_count),
        "ambiguous_count": int(ambiguous_count),
        "active_cycle": [int(v) for v in cycle],
        "pointer_start": _safe_int(unlock_next_actor if pointer_source == "derived_from_next_actor_pointer" else preflop_first),
        "pointer_source": pointer_source,
        "order_basis_usable": bool(order_basis_usable),
        "order_basis_level": str(order_basis_level),
        "next_actor_pointer_usable": bool(next_actor_pointer_usable),
        "next_actor_pointer_level": str(next_actor_pointer_level),
        "downstream_usage_mode": _order_basis_downstream_usage_mode(order_basis_level),
        "missing_order_state": bool(_normalize_order_basis_level(order_basis_level) == ORDER_BASIS_LEVEL_UNUSABLE),
        "weak_order_state": bool(_normalize_order_basis_level(order_basis_level) == ORDER_BASIS_LEVEL_WEAK),
        "order_basis_failure_reasons": [str(v) for v in list(dict.fromkeys(order_basis_failure_reasons)) if str(v).strip()],
    }


def _refresh_preflop_inference_with_bridge(hand: Dict[str, Any]) -> None:
    info = dict(hand.get("preflop_inference") or {})
    if not info:
        return
    bridge_state = dict(hand.get("inference_bridge_state") or {})
    conflict_control = dict(bridge_state.get("bridge_conflict_control") or {})
    inference_layer = dict(hand.get("inference_layer") or {})
    inference_state = dict(inference_layer.get("state") or {})
    seat_map = _to_int_keyed_str_map(hand.get("seat_map") or {})
    player_to_seat = {str(player): int(seat_no) for seat_no, player in seat_map.items()}

    for event in list(hand.get("preflop_events") or []):
        if not isinstance(event, dict):
            continue
        if _safe_int(event.get("actor_seat")) is not None:
            continue
        actor = str(event.get("actor") or "").strip()
        if actor and actor in player_to_seat:
            event["actor_seat"] = int(player_to_seat[actor])
            event["actor_resolved"] = True
            event["unresolved_actor"] = False
            event["actor_resolution_mode"] = "filled_by_bridged_seat_map"

    derivation = _derive_preflop_actor_seats_from_order_state(
        hand=hand,
        bridge_state=bridge_state,
        inference_state=inference_state,
        seat_map=seat_map,
        player_to_seat=player_to_seat,
    )
    if int(derivation.get("derived_count") or 0) > 0:
        info["derived_actor_seat_from_preflop_order_count"] = int(derivation.get("derived_count") or 0)
    if int(derivation.get("ambiguous_count") or 0) > 0:
        info["ambiguous_actor_seat_derivation_count"] = int(derivation.get("ambiguous_count") or 0)
    if list(derivation.get("active_cycle") or []):
        info["derived_preflop_order_active_cycle"] = [int(v) for v in list(derivation.get("active_cycle") or [])]
    if str(derivation.get("pointer_source") or "").strip():
        info["derived_preflop_order_pointer_source"] = str(derivation.get("pointer_source") or "")
    info["order_basis_status"] = {
        "usable": bool(derivation.get("order_basis_usable", False)),
        "basis_tier": str(derivation.get("order_basis_level") or ORDER_BASIS_LEVEL_UNUSABLE),
        "downstream_usage_mode": str(derivation.get("downstream_usage_mode") or "blocked"),
        "missing_order_state": bool(derivation.get("missing_order_state", False)),
        "weak_order_state": bool(derivation.get("weak_order_state", False)),
        "next_actor_pointer_usable": bool(derivation.get("next_actor_pointer_usable", False)),
        "next_actor_pointer_tier": str(derivation.get("next_actor_pointer_level") or ORDER_BASIS_LEVEL_UNUSABLE),
        "failure_reasons": [str(v) for v in list(derivation.get("order_basis_failure_reasons") or []) if str(v).strip()],
    }

    active_seats_from_state = {
        int(v)
        for v in list(inference_state.get("active_seats") or [])
        if _safe_int(v) is not None
    }
    allow_active_seat_usage = bool(conflict_control.get("allow_active_seat_usage", True))
    active_seats_from_bridge: set[int] = set()
    if allow_active_seat_usage:
        active_seats_from_bridge = {
            int(v)
            for v in list(bridge_state.get("active_seats") or [])
            if _safe_int(v) is not None
        }
        if len(active_seats_from_bridge) < 2:
            active_seats_from_bridge = {
                int(v)
                for v in list(conflict_control.get("reliable_active_seats") or [])
                if _safe_int(v) is not None
            }
        if len(active_seats_from_bridge) < 2:
            active_seats_from_bridge = {
                int(seat_no)
                for seat_no, flag in _to_int_keyed_bool_map(bridge_state.get("active_seat_signals")).items()
                if bool(flag)
            }
        if len(active_seats_from_bridge) < 2:
            active_seats_from_bridge = {
                int(_safe_int(anchor.get("seat_no")))
                for anchor in list(bridge_state.get("derived_forced_anchors") or [])
                if isinstance(anchor, dict) and _safe_int(anchor.get("seat_no")) is not None
            }
    active_seats = active_seats_from_state if len(active_seats_from_state) >= 2 else active_seats_from_bridge
    bb_seat = _safe_int(inference_state.get("bb_seat"))
    if bb_seat is None:
        bb_seat = _safe_int(bridge_state.get("bb_seat"))
    has_actor_seat_missing = any(
        _event_type(ev) in ACTION_EVENT_TYPES and _safe_int(ev.get("actor_seat")) is None
        for ev in list(hand.get("preflop_events") or [])
        if isinstance(ev, dict)
    )

    reasons_before = [str(v) for v in list(info.get("disabled_reasons") or []) if str(v)]
    reasons_after: List[str] = []
    for reason in reasons_before:
        if reason == "insufficient_active_seats" and len(active_seats) >= 2:
            continue
        if reason == "bb_seat_unknown" and bb_seat is not None:
            continue
        if reason == "preflop_actor_seat_missing" and not has_actor_seat_missing:
            continue
        reasons_after.append(str(reason))

    if conflict_control:
        info["bridge_conflict_control"] = {
            "has_conflicts": bool(conflict_control.get("has_conflicts")),
            "confidence_tier": str(conflict_control.get("confidence_tier") or ""),
            "confidence_score": _safe_float(conflict_control.get("confidence_score")),
            "allow_active_seat_usage": bool(conflict_control.get("allow_active_seat_usage", True)),
            "allow_preflop_order_usage": bool(conflict_control.get("allow_preflop_order_usage", True)),
            "allow_preflop_next_actor_pointer_usage": bool(conflict_control.get("allow_preflop_next_actor_pointer_usage", True)),
            "allow_forced_anchor_usage": bool(conflict_control.get("allow_forced_anchor_usage", True)),
            "reliable_active_seats": [
                int(v)
                for v in list(conflict_control.get("reliable_active_seats") or [])
                if _safe_int(v) is not None
            ],
            "conflict_reason_codes": [
                str(v)
                for v in list(conflict_control.get("conflict_reason_codes") or [])
                if str(v).strip()
            ],
            "contribution_controls": dict(conflict_control.get("contribution_controls") or {}),
        }

    info["disabled_reasons"] = reasons_after
    can_enable_from_bridge = bool(conflict_control.get("allow_preflop_order_usage", True))
    if has_actor_seat_missing and not bool(derivation.get("order_basis_usable", False)):
        can_enable_from_bridge = False
    if not reasons_after and not bool(info.get("enabled")) and can_enable_from_bridge:
        info["enabled"] = True
        info["bridge_rehydrated"] = True
    elif not reasons_after and not bool(info.get("enabled")) and not can_enable_from_bridge:
        info["bridge_rehydrated_blocked_by_conflict_control"] = True
        if has_actor_seat_missing and not bool(derivation.get("order_basis_usable", False)):
            info["bridge_rehydrated_blocked_by_order_basis_not_usable"] = True

    hand["preflop_inference"] = info


def _rebuild_unknown_actor_diagnostics_after_bridge(hand: Dict[str, Any]) -> None:
    unresolved_items = [row for row in list(hand.get("unresolved_items") or []) if isinstance(row, dict)]
    if not unresolved_items:
        return

    preflop_info = dict(hand.get("preflop_inference") or {})
    order_status = dict(preflop_info.get("order_basis_status") or {})
    basis_level = _normalize_order_basis_level(
        order_status.get("basis_tier") or order_status.get("order_basis_level")
    )
    if basis_level == ORDER_BASIS_LEVEL_UNUSABLE and bool(order_status.get("usable")):
        basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
    if basis_level == ORDER_BASIS_LEVEL_UNUSABLE and bool(order_status.get("weak_order_state")):
        basis_level = ORDER_BASIS_LEVEL_WEAK
    bridge_conflicted = bool(
        (_safe_int(hand.get("inference_bridge_conflict_count")) or 0) > 0
        or bool(list(hand.get("inference_bridge_conflict_reason_codes") or []))
    )
    true_unusable_context = bool(_normalize_order_basis_level(basis_level) == ORDER_BASIS_LEVEL_UNUSABLE)
    structural_codes = {
        str(v).strip()
        for v in list(hand.get("structural_violation_codes") or [])
        if str(v).strip()
    }
    invalid_action_order_context = bool(
        "invalid_action_order" in structural_codes
        or "invalid_preflop_open_sequence" in structural_codes
        or "invalid_street_transition_sequence" in structural_codes
    )
    hard_structural_context = bool(
        "invalid_hand_structure" in structural_codes
        or "invalid_showdown_or_winner_sequence" in structural_codes
    )

    unknown_rows = [row for row in unresolved_items if str(row.get("kind") or "").startswith("unresolved_actor")]
    if not unknown_rows:
        return

    reason_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    ambiguous_count = 0
    no_candidate_count = 0
    signal_codes: Set[str] = set()

    for row in unknown_rows:
        kind = str(row.get("kind") or "").strip().lower()
        resolution_class = str(row.get("unknown_actor_resolution_class") or "").strip().lower()
        if not resolution_class:
            if kind == "unresolved_actor_no_candidate":
                resolution_class = "no_candidate"
            elif kind == "unresolved_actor_ambiguous":
                resolution_class = "multiple_candidates"
            else:
                candidates = [str(v) for v in list(row.get("exclusion_candidates") or []) if str(v).strip()]
                resolution_class = "single_candidate_unresolved" if len(candidates) == 1 else "unclassified"
        weak_ocr_identity = bool(row.get("unknown_actor_weak_ocr_identity"))
        reason_code = "unknown_unresolved_generic"
        if bridge_conflicted and true_unusable_context:
            reason_code = "unknown_unresolved_contaminated_basis"
        elif true_unusable_context:
            reason_code = "unknown_unresolved_missing_order_state"
        elif _normalize_order_basis_level(basis_level) == ORDER_BASIS_LEVEL_WEAK:
            reason_code = "unknown_unresolved_weak_order_basis"
        elif weak_ocr_identity:
            reason_code = "unknown_unresolved_ocr_weak_identity_only"
        elif resolution_class == "no_candidate":
            reason_code = "unknown_unresolved_no_candidate"
        elif resolution_class == "multiple_candidates":
            reason_code = "unknown_unresolved_multiple_candidates"
        elif resolution_class == "single_candidate_unresolved":
            reason_code = "unknown_unresolved_single_candidate_excludable"

        row["unknown_actor_resolution_class"] = str(resolution_class)
        row["unknown_actor_reason_code"] = str(reason_code)
        row["unknown_actor_basis_order_level"] = str(basis_level)
        row["unknown_actor_basis_order_usable"] = bool(_order_basis_level_is_usable(basis_level))
        row["unknown_actor_bridge_conflicted"] = bool(bridge_conflicted)

        reason_counts[str(reason_code)] += 1
        class_counts[str(resolution_class)] += 1
        if kind == "unresolved_actor_ambiguous":
            ambiguous_count += 1
            signal_codes.add("unknown_actor_unresolved_ambiguous")
        elif kind == "unresolved_actor_no_candidate":
            no_candidate_count += 1
            signal_codes.add("unknown_actor_unresolved_no_candidate")
        else:
            signal_codes.add("unknown_actor_unresolved_generic")

    unknown_total = int(len(unknown_rows))
    repeated_unknown = bool(unknown_total >= 2)
    high_guard = bool(
        true_unusable_context
        and (
            (repeated_unknown and (invalid_action_order_context or bridge_conflicted or no_candidate_count > 0))
            or (no_candidate_count > 0 and invalid_action_order_context)
            or (repeated_unknown and hard_structural_context)
        )
    )
    medium_guard = bool(
        not high_guard
        and (
            repeated_unknown
            or no_candidate_count > 0
            or bridge_conflicted
            or _normalize_order_basis_level(basis_level) == ORDER_BASIS_LEVEL_WEAK
            or true_unusable_context
        )
    )
    severity = "high" if high_guard else ("medium" if medium_guard else "low")
    structural_escalated = bool(severity == "high")

    hand["unresolved_items"] = unresolved_items
    hand["unknown_actor_diagnostics"] = {
        "version": "unknown_actor_diagnostics_v2",
        "severity": str(severity),
        "signals_total": int(unknown_total),
        "attached_ambiguous_count": int(ambiguous_count),
        "attached_no_candidate_count": int(no_candidate_count),
        "reason_code_counts": {str(k): int(v) for k, v in sorted(reason_counts.items())},
        "resolution_class_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "order_basis_level": str(basis_level),
        "order_basis_usable": bool(_order_basis_level_is_usable(basis_level)),
        "order_basis_true_unusable_context": bool(true_unusable_context),
        "bridge_conflicted": bool(bridge_conflicted),
        "invalid_action_order_context": bool(invalid_action_order_context),
        "hard_structural_context": bool(hard_structural_context),
        "structural_escalated": bool(structural_escalated),
        "structural_escalated_count": int(unknown_total if structural_escalated else 0),
        "signal_codes": sorted(signal_codes),
    }


def _reconcile_unknown_actor_structural_violations_after_bridge(hand: Dict[str, Any]) -> None:
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
    if bool(unknown_diag.get("structural_escalated")):
        return

    rows = [dict(row) for row in list(hand.get("structural_violations") or []) if isinstance(row, dict)]
    if not rows:
        return

    unknown_structural_codes = {
        "unknown_actor_unresolved_ambiguous",
        "unknown_actor_unresolved_no_candidate",
        "unknown_actor_with_excludable_roster",
    }
    invalid_hand_structure_code = "invalid_hand_structure"

    filtered_rows: List[Dict[str, Any]] = []
    removed_unknown_structural = False
    for row in rows:
        code = str(row.get("code") or "").strip()
        if code in unknown_structural_codes:
            removed_unknown_structural = True
            continue
        filtered_rows.append(dict(row))

    if not removed_unknown_structural:
        return

    has_invalid_hand_structure = any(
        str(row.get("code") or "").strip() == invalid_hand_structure_code
        for row in filtered_rows
    )
    has_other_collapse = any(
        str(row.get("code") or "").strip() != invalid_hand_structure_code
        and bool(row.get("collapse_hand", True))
        for row in filtered_rows
    )
    if has_invalid_hand_structure and not has_other_collapse:
        filtered_rows = [
            dict(row)
            for row in filtered_rows
            if str(row.get("code") or "").strip() != invalid_hand_structure_code
        ]

    hand["structural_violations"] = filtered_rows
    hand["structural_violation_codes"] = sorted(
        {
            str(row.get("code") or "").strip()
            for row in filtered_rows
            if str(row.get("code") or "").strip()
        }
    )

    forensic_flags = [dict(row) for row in list(hand.get("forensic_flags") or []) if isinstance(row, dict)]
    if forensic_flags:
        invalid_structure_present = bool(
            any(str(row.get("code") or "").strip() == invalid_hand_structure_code for row in filtered_rows)
        )
        kept_flags: List[Dict[str, Any]] = []
        for row in forensic_flags:
            code = str(row.get("code") or "").strip()
            source = str(row.get("source") or "").strip()
            if source == "structural_layer" and code in unknown_structural_codes:
                continue
            if source == "structural_layer" and code == invalid_hand_structure_code and not invalid_structure_present:
                continue
            kept_flags.append(dict(row))
        hand["forensic_flags"] = kept_flags


def _refresh_merged_assembly_report(
    *,
    assembly_report: Mapping[str, Any],
    merged_hands: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    report = dict(assembly_report or {})

    inferred_events_count = 0
    confirmed_events_count = 0
    inferred_forced_bets_count = 0
    postflop_recovery_attempted_total = 0
    postflop_recovery_recovered_total = 0
    postflop_recovery_ambiguous_total = 0
    postflop_recovery_unresolved_before_total = 0
    postflop_recovery_unresolved_after_total = 0
    postflop_recovery_hands_helped = 0
    postflop_recovery_failure_reason_counts: Counter[str] = Counter()
    for hand in merged_hands:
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
            for event in list(hand.get(key) or []):
                if not isinstance(event, dict):
                    continue
                if bool(event.get("inferred")):
                    inferred_events_count += 1
                else:
                    confirmed_events_count += 1
        for event in list(hand.get("forced_bets") or []):
            if isinstance(event, dict) and bool(event.get("inferred")):
                inferred_forced_bets_count += 1
        postflop_recovery = dict(hand.get("postflop_actor_recovery") or {})
        postflop_recovery_attempted_total += int(postflop_recovery.get("attempted_events_count") or 0)
        postflop_recovery_recovered_total += int(postflop_recovery.get("recovered_events_count") or 0)
        postflop_recovery_ambiguous_total += int(postflop_recovery.get("ambiguous_unresolved_events_count") or 0)
        postflop_recovery_unresolved_before_total += int(postflop_recovery.get("supported_unresolved_before_count") or 0)
        postflop_recovery_unresolved_after_total += int(postflop_recovery.get("supported_unresolved_after_count") or 0)
        if bool(postflop_recovery.get("recovery_helped")):
            postflop_recovery_hands_helped += 1
        for code, count in dict(postflop_recovery.get("failure_reason_counts") or {}).items():
            code_text = str(code or "").strip()
            if not code_text:
                continue
            postflop_recovery_failure_reason_counts[code_text] += int(_safe_int(count) or 0)

    action_assembly = dict(report.get("action_assembly") or {})
    action_assembly["inferred_forced_bets_count"] = int(inferred_forced_bets_count)
    action_assembly["inferred_events_count"] = int(inferred_events_count)
    action_assembly["confirmed_events_count"] = int(confirmed_events_count)
    ratio = float(confirmed_events_count / max(1, inferred_events_count))
    action_assembly["confirmed_vs_inferred_ratio"] = float(round(ratio, 3))
    report["action_assembly"] = action_assembly

    safe_enabled = 0
    disabled = 0
    disabled_reason_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    for hand in merged_hands:
        preflop = dict(hand.get("preflop_inference") or {})
        if bool(preflop.get("enabled")):
            safe_enabled += 1
        else:
            disabled += 1
            for reason in list(preflop.get("disabled_reasons") or []):
                disabled_reason_counts[str(reason)] += 1
        for key, value in dict(preflop.get("scenario_flags") or {}).items():
            if bool(value):
                scenario_counts[str(key)] += 1
    report["preflop_inference_validation"] = {
        "safe_enabled_hands": int(safe_enabled),
        "disabled_hands": int(disabled),
        "disabled_reason_counts": {k: int(v) for k, v in sorted(disabled_reason_counts.items())},
        "scenario_counts": {k: int(v) for k, v in sorted(scenario_counts.items())},
    }
    report["postflop_actor_recovery"] = {
        "attempted_events_total": int(postflop_recovery_attempted_total),
        "recovered_events_total": int(postflop_recovery_recovered_total),
        "ambiguous_unresolved_events_total": int(postflop_recovery_ambiguous_total),
        "supported_unresolved_before_total": int(postflop_recovery_unresolved_before_total),
        "supported_unresolved_after_total": int(postflop_recovery_unresolved_after_total),
        "hands_with_recovery_help": int(postflop_recovery_hands_helped),
        "failure_reason_counts": {k: int(v) for k, v in sorted(postflop_recovery_failure_reason_counts.items())},
    }
    return report


def _apply_chunk_inference_bridge_to_merged_hands(
    *,
    merged_hands: List[Dict[str, Any]],
    canonical_events: List[Dict[str, Any]],
    chunk_bridge_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    source_frame_to_merge_positions = _build_source_frame_to_merge_positions(canonical_events)
    hands_with_bridge = 0
    hands_with_conflicts = 0
    forced_anchors_injected = 0
    postflop_recovered_actors_total = 0
    postflop_ambiguous_unresolved_total = 0
    postflop_hands_with_recovery_help = 0
    merged_bridge_conflict_reason_counts: Counter[str] = Counter()

    for hand in merged_hands:
        selected_rows = _select_bridge_rows_for_hand(
            hand=hand,
            canonical_events=canonical_events,
            bridge_rows=chunk_bridge_rows,
        )
        if not selected_rows:
            continue
        merged_bridge = _merge_bridge_rows_for_hand(selected_rows)
        if not bool(merged_bridge.get("usable")) and not bool(list(merged_bridge.get("issues") or [])):
            continue

        existing_seat_map = _to_int_keyed_str_map(hand.get("seat_map") or {})
        bridged_seat_map = _to_int_keyed_str_map(merged_bridge.get("seat_to_player"))
        seat_map_issues: List[str] = []
        for seat_no, player in bridged_seat_map.items():
            if int(seat_no) not in existing_seat_map:
                existing_seat_map[int(seat_no)] = str(player)
            elif str(existing_seat_map[int(seat_no)]) != str(player):
                seat_map_issues.append(f"bridge_conflict_existing_seat_map:seat{int(seat_no)}")
        if seat_map_issues:
            merged_bridge["issues"] = sorted(set(list(merged_bridge.get("issues") or []) + seat_map_issues))
        if existing_seat_map:
            hand["seat_map"] = existing_seat_map

        active_players: List[str] = []
        for seat_no in list(merged_bridge.get("active_seats") or []):
            player = existing_seat_map.get(int(seat_no))
            if str(player or "").strip():
                active_players.append(str(player))
        if len(active_players) >= 2:
            hand["active_players_at_hand_start"] = sorted(
                set(active_players),
                key=lambda name: int(
                    next((seat for seat, player in existing_seat_map.items() if str(player) == name), 99)
                ),
            )

        merged_table_anchor = _merge_table_anchor_signals_with_bridge(
            existing=dict(hand.get("table_anchor_signals") or {}),
            bridge_state=merged_bridge,
            source_frame_to_merge_positions=source_frame_to_merge_positions,
        )
        merged_bridge["anchor_by_merge_frame_pos"] = dict(merged_table_anchor.get("by_merge_frame_pos") or {})
        hand["table_anchor_signals"] = merged_table_anchor
        hand["inference_bridge_state"] = dict(merged_bridge)
        hand["inference_bridge_conflict_reason_codes"] = [
            str(v)
            for v in list(merged_bridge.get("conflict_reason_codes") or [])
            if str(v).strip()
        ]
        hand["inference_bridge_conflict_count"] = int(len(list(hand.get("inference_bridge_conflict_reason_codes") or [])))
        hand["inference_bridge_conflict_downgrade_actions"] = [
            str(v)
            for v in list((dict(merged_bridge.get("bridge_conflict_control") or {}).get("downgrade_actions") or []))
            if str(v).strip()
        ]

        forced_anchors_injected += _inject_bridged_forced_events(hand=hand, bridge_state=merged_bridge)
        try:
            hand["inference_layer"] = run_hand_inference_layer(hand)
        except Exception as exc:
            hand["inference_layer"] = {
                "enabled": False,
                "version": "1.0.0",
                "error": f"merged_bridge_inference_failed:{exc.__class__.__name__}",
            }
        _refresh_preflop_inference_with_bridge(hand)
        postflop_recovery = _recover_postflop_actor_identities_with_bridge(hand)
        _rebuild_unknown_actor_diagnostics_after_bridge(hand)
        _reconcile_unknown_actor_structural_violations_after_bridge(hand)
        postflop_recovered_actors_total += int(postflop_recovery.get("recovered_events_count") or 0)
        postflop_ambiguous_unresolved_total += int(postflop_recovery.get("ambiguous_unresolved_events_count") or 0)
        if bool(postflop_recovery.get("recovery_helped")):
            postflop_hands_with_recovery_help += 1

        hands_with_bridge += 1
        conflict_codes = [
            str(code)
            for code in list(merged_bridge.get("conflict_reason_codes") or [])
            if str(code).strip()
        ]
        for code in conflict_codes:
            merged_bridge_conflict_reason_counts[str(code)] += 1
        if conflict_codes or any(str(issue).startswith("conflicting_") for issue in list(merged_bridge.get("issues") or [])):
            hands_with_conflicts += 1

    return {
        "chunk_bridge_rows_total": int(len(chunk_bridge_rows)),
        "merged_hands_with_bridge": int(hands_with_bridge),
        "merged_hands_with_bridge_conflicts": int(hands_with_conflicts),
        "merged_bridge_conflict_reason_counts": {k: int(v) for k, v in sorted(merged_bridge_conflict_reason_counts.items())},
        "forced_anchors_injected": int(forced_anchors_injected),
        "postflop_recovered_actors_total": int(postflop_recovered_actors_total),
        "postflop_ambiguous_unresolved_total": int(postflop_ambiguous_unresolved_total),
        "postflop_hands_with_recovery_help": int(postflop_hands_with_recovery_help),
    }


def merge_chunk_outputs(
    *,
    run_dir: Path,
    chunk_manifests: List[Dict[str, Any]],
    overlap_windows: List[OverlapWindow],
) -> Dict[str, Any]:
    all_chunk_events: List[Dict[str, Any]] = []
    chunk_bridge_rows: List[Dict[str, Any]] = []
    chunk_ranges: List[Dict[str, Any]] = []
    per_chunk_counts: List[Dict[str, Any]] = []
    raw_event_sum = 0
    raw_hand_sum = 0
    raw_frame_sum = 0

    for manifest in chunk_manifests:
        chunk_info = dict(manifest.get("chunk") or {})
        chunk_ranges.append(
            {
                "chunk_index": int(chunk_info.get("chunk_index") or 0),
                "chunk_id": str(chunk_info.get("chunk_id") or ""),
                "base_start_sec": _safe_float(chunk_info.get("base_start_sec")),
                "base_end_sec": _safe_float(chunk_info.get("base_end_sec")),
            }
        )
        artifacts = dict(manifest.get("artifacts") or {})
        canonical_path = Path(str(artifacts.get("canonical_json") or ""))
        live_eval_path = Path(str(artifacts.get("live_eval_report_json") or ""))
        if not canonical_path.exists():
            raise RuntimeError(f"Missing canonical artifact: {canonical_path}")
        if not live_eval_path.exists():
            raise RuntimeError(f"Missing live_eval artifact: {live_eval_path}")
        canonical_payload = _json_load(canonical_path)
        chunk_events = [dict(row) for row in list(canonical_payload.get("canonical_events") or []) if isinstance(row, dict)]
        all_chunk_events.extend(chunk_events)
        chunk_bridge_rows.extend(
            _normalize_chunk_bridge_rows(
                canonical_payload,
                fallback_chunk=chunk_info,
            )
        )

        live_payload = _json_load(live_eval_path)
        chunk_event_count = int(len(chunk_events))
        chunk_hand_count = int(live_payload.get("assembled_hands_count") or 0)
        chunk_frame_count = int(manifest.get("frames_processed") or 0)
        raw_event_sum += chunk_event_count
        raw_hand_sum += chunk_hand_count
        raw_frame_sum += chunk_frame_count
        per_chunk_counts.append(
            {
                "chunk_id": str((manifest.get("chunk") or {}).get("chunk_id") or ""),
                "canonical_events_count": chunk_event_count,
                "assembled_hands_count": chunk_hand_count,
                "frames_processed": chunk_frame_count,
            }
        )

    chunk_ranges = sorted(chunk_ranges, key=lambda row: int(row.get("chunk_index") or 0))

    def _owner_chunk_for_sec(source_sec: Optional[float]) -> Optional[int]:
        if source_sec is None:
            return None
        for idx, row in enumerate(chunk_ranges):
            chunk_idx = int(row.get("chunk_index") or 0)
            left = _safe_float(row.get("base_start_sec"))
            right = _safe_float(row.get("base_end_sec"))
            if left is None or right is None:
                continue
            if idx == len(chunk_ranges) - 1:
                if float(left) <= float(source_sec) <= float(right):
                    return int(chunk_idx)
            else:
                if float(left) <= float(source_sec) < float(right):
                    return int(chunk_idx)
        return None

    events_by_source_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for event in all_chunk_events:
        source_frame = _safe_int(event.get("_source_frame_index"))
        if source_frame is None:
            # Keep unanchored events untouched; they are rare and usually indicate OCR drift.
            events_by_source_frame[10**9 + len(events_by_source_frame)].append(dict(event))
        else:
            events_by_source_frame[int(source_frame)].append(dict(event))

    owner_filtered_events: List[Dict[str, Any]] = []
    ownership_filtered_events = 0
    for source_frame in sorted(events_by_source_frame.keys()):
        rows = list(events_by_source_frame[source_frame])
        if len(rows) <= 1:
            owner_filtered_events.extend(rows)
            continue
        chunk_ids = sorted({_safe_int(row.get("_source_chunk_index")) for row in rows if _safe_int(row.get("_source_chunk_index")) is not None})
        if len(chunk_ids) <= 1:
            owner_filtered_events.extend(rows)
            continue
        source_sec = next((_safe_float(row.get("_source_video_sec")) for row in rows if _safe_float(row.get("_source_video_sec")) is not None), None)
        owner = _owner_chunk_for_sec(source_sec)
        if owner is None:
            owner = int(chunk_ids[0])
        keep = [row for row in rows if _safe_int(row.get("_source_chunk_index")) == int(owner)]
        if not keep:
            keep = rows
        ownership_filtered_events += max(0, len(rows) - len(keep))
        owner_filtered_events.extend(keep)

    frame_results, frame_anchor_map, unique_source_frames = _build_pseudo_frame_results_for_merge(owner_filtered_events)
    aggregator = HandAggregator()
    merged_record = aggregator.aggregate_frames(frame_results)
    merged_events = _anchor_merged_events(list(merged_record.canonical_events or []), frame_anchor_map)
    merged_hands = [dict(row) for row in list(merged_record.assembled_hands or [])]
    merged_assembly_report = dict(merged_record.hand_assembly_report or {})
    bridge_stats = _apply_chunk_inference_bridge_to_merged_hands(
        merged_hands=merged_hands,
        canonical_events=merged_events,
        chunk_bridge_rows=chunk_bridge_rows,
    )
    merged_assembly_report = _refresh_merged_assembly_report(
        assembly_report=merged_assembly_report,
        merged_hands=merged_hands,
    )

    uncertain_overlap_cases = detect_uncertain_overlap_cases(
        assembled_hands=merged_hands,
        canonical_events=merged_events,
        overlap_windows=overlap_windows,
    )

    dedup_removed_events = max(0, int(raw_event_sum - len(merged_events)))
    dedup_removed_frames = max(0, int(raw_frame_sum - unique_source_frames))
    dedup_removed_hands = max(0, int(raw_hand_sum - len(merged_hands)))

    merged_live_eval = _build_live_eval_report(
        input_mode="parallel_chunk_merged",
        canonical_events=merged_events,
        assembled_hands=merged_hands,
        assembly_report=merged_assembly_report,
        merge_metadata={
            "raw_chunks_events_total": int(raw_event_sum),
            "raw_chunks_hands_total": int(raw_hand_sum),
            "raw_chunks_frames_total": int(raw_frame_sum),
            "owner_filtered_events": int(ownership_filtered_events),
            "merged_events_total": int(len(merged_events)),
            "merged_hands_total": int(len(merged_hands)),
            "merged_unique_source_frames_total": int(unique_source_frames),
            "duplicates_removed_events": int(dedup_removed_events),
            "duplicates_removed_frames": int(dedup_removed_frames),
            "duplicates_removed_hands": int(dedup_removed_hands),
            "chunk_inference_bridge_rows_total": int(bridge_stats.get("chunk_bridge_rows_total") or 0),
            "merged_hands_with_bridge": int(bridge_stats.get("merged_hands_with_bridge") or 0),
            "merged_hands_with_bridge_conflicts": int(bridge_stats.get("merged_hands_with_bridge_conflicts") or 0),
            "merged_bridge_conflict_reason_counts": dict(bridge_stats.get("merged_bridge_conflict_reason_counts") or {}),
            "forced_anchors_injected": int(bridge_stats.get("forced_anchors_injected") or 0),
            "postflop_recovered_actors_total": int(bridge_stats.get("postflop_recovered_actors_total") or 0),
            "postflop_ambiguous_unresolved_total": int(bridge_stats.get("postflop_ambiguous_unresolved_total") or 0),
            "postflop_hands_with_recovery_help": int(bridge_stats.get("postflop_hands_with_recovery_help") or 0),
            "per_chunk_counts": per_chunk_counts,
        },
    )

    merged_forensic = build_forensic_summary(
        assembled_hands=merged_hands,
        uncertain_overlap_cases=uncertain_overlap_cases,
        metadata={
            "raw_chunks_events_total": int(raw_event_sum),
            "merged_events_total": int(len(merged_events)),
            "owner_filtered_events": int(ownership_filtered_events),
            "duplicates_removed_events": int(dedup_removed_events),
            "duplicates_removed_frames": int(dedup_removed_frames),
            "duplicates_removed_hands": int(dedup_removed_hands),
            "chunk_inference_bridge_rows_total": int(bridge_stats.get("chunk_bridge_rows_total") or 0),
            "merged_hands_with_bridge": int(bridge_stats.get("merged_hands_with_bridge") or 0),
            "merged_hands_with_bridge_conflicts": int(bridge_stats.get("merged_hands_with_bridge_conflicts") or 0),
            "merged_bridge_conflict_reason_counts": dict(bridge_stats.get("merged_bridge_conflict_reason_counts") or {}),
            "forced_anchors_injected": int(bridge_stats.get("forced_anchors_injected") or 0),
            "postflop_recovered_actors_total": int(bridge_stats.get("postflop_recovered_actors_total") or 0),
            "postflop_ambiguous_unresolved_total": int(bridge_stats.get("postflop_ambiguous_unresolved_total") or 0),
            "postflop_hands_with_recovery_help": int(bridge_stats.get("postflop_hands_with_recovery_help") or 0),
        },
    )

    merged_canonical_payload = {
        "mode": "parallel_chunk_merged",
        "canonical_events_count": int(len(merged_events)),
        "canonical_events": merged_events,
        "merge_metadata": {
            "raw_chunks_events_total": int(raw_event_sum),
            "owner_filtered_events": int(ownership_filtered_events),
            "merged_events_total": int(len(merged_events)),
            "duplicates_removed_events": int(dedup_removed_events),
            "duplicates_removed_frames": int(dedup_removed_frames),
            "duplicates_removed_hands": int(dedup_removed_hands),
            "chunk_inference_bridge_rows_total": int(bridge_stats.get("chunk_bridge_rows_total") or 0),
            "merged_hands_with_bridge": int(bridge_stats.get("merged_hands_with_bridge") or 0),
            "merged_hands_with_bridge_conflicts": int(bridge_stats.get("merged_hands_with_bridge_conflicts") or 0),
            "merged_bridge_conflict_reason_counts": dict(bridge_stats.get("merged_bridge_conflict_reason_counts") or {}),
            "forced_anchors_injected": int(bridge_stats.get("forced_anchors_injected") or 0),
            "postflop_recovered_actors_total": int(bridge_stats.get("postflop_recovered_actors_total") or 0),
            "postflop_ambiguous_unresolved_total": int(bridge_stats.get("postflop_ambiguous_unresolved_total") or 0),
            "postflop_hands_with_recovery_help": int(bridge_stats.get("postflop_hands_with_recovery_help") or 0),
        },
    }

    canonical_out = run_dir / "merged_canonical.json"
    live_out = run_dir / "merged_live_eval_report.json"
    forensic_out = run_dir / "merged_forensic_summary.json"
    canonical_alias_out = run_dir / "canonical.json"
    live_alias_out = run_dir / "live_eval_report.json"
    forensic_alias_out = run_dir / "forensic_summary.json"
    _json_dump(canonical_out, merged_canonical_payload)
    _json_dump(live_out, merged_live_eval)
    _json_dump(forensic_out, merged_forensic)
    # Keep legacy/simple names for downstream tooling that expects canonical/live_eval/forensic at run root.
    _json_dump(canonical_alias_out, merged_canonical_payload)
    _json_dump(live_alias_out, merged_live_eval)
    _json_dump(forensic_alias_out, merged_forensic)

    return {
        "canonical_path": str(canonical_out),
        "live_eval_path": str(live_out),
        "forensic_path": str(forensic_out),
        "merged_canonical": merged_canonical_payload,
        "merged_live_eval": merged_live_eval,
        "merged_forensic": merged_forensic,
        "dedup": {
            "raw_chunks_events_total": int(raw_event_sum),
            "owner_filtered_events": int(ownership_filtered_events),
            "raw_chunks_hands_total": int(raw_hand_sum),
            "raw_chunks_frames_total": int(raw_frame_sum),
            "merged_events_total": int(len(merged_events)),
            "merged_hands_total": int(len(merged_hands)),
            "merged_unique_source_frames_total": int(unique_source_frames),
            "duplicates_removed_events": int(dedup_removed_events),
            "duplicates_removed_frames": int(dedup_removed_frames),
            "duplicates_removed_hands": int(dedup_removed_hands),
            "chunk_inference_bridge_rows_total": int(bridge_stats.get("chunk_bridge_rows_total") or 0),
            "merged_hands_with_bridge": int(bridge_stats.get("merged_hands_with_bridge") or 0),
            "merged_hands_with_bridge_conflicts": int(bridge_stats.get("merged_hands_with_bridge_conflicts") or 0),
            "merged_bridge_conflict_reason_counts": dict(bridge_stats.get("merged_bridge_conflict_reason_counts") or {}),
            "forced_anchors_injected": int(bridge_stats.get("forced_anchors_injected") or 0),
            "postflop_recovered_actors_total": int(bridge_stats.get("postflop_recovered_actors_total") or 0),
            "postflop_ambiguous_unresolved_total": int(bridge_stats.get("postflop_ambiguous_unresolved_total") or 0),
            "postflop_hands_with_recovery_help": int(bridge_stats.get("postflop_hands_with_recovery_help") or 0),
        },
    }


def _maybe_load_json(path: str) -> Optional[Dict[str, Any]]:
    text = str(path or "").strip()
    if not text:
        return None
    p = Path(text)
    if not p.exists():
        return None
    payload = _json_load(p)
    return payload if isinstance(payload, dict) else None


def _build_quality_comparison(
    *,
    merged_live_eval: Dict[str, Any],
    baseline_live_eval_path: str,
    expected_hands: Optional[int],
    expected_events: Optional[int],
) -> Dict[str, Any]:
    baseline_payload = _maybe_load_json(baseline_live_eval_path)
    merged_hands = int(merged_live_eval.get("assembled_hands_count") or 0)
    merged_events = int(merged_live_eval.get("canonical_events_count") or 0)

    out: Dict[str, Any] = {
        "merged_hands_count": int(merged_hands),
        "merged_canonical_events_count": int(merged_events),
        "baseline_live_eval_path": baseline_live_eval_path if baseline_payload is not None else None,
        "baseline_hands_count": None,
        "baseline_canonical_events_count": None,
        "hands_delta_vs_baseline": None,
        "events_delta_vs_baseline": None,
        "matches_baseline_counts": None,
        "expected_hands": expected_hands,
        "expected_events": expected_events,
        "distance_to_expected_merged": None,
        "distance_to_expected_baseline": None,
        "better_than_baseline_vs_expected": None,
    }

    if baseline_payload is not None:
        baseline_hands = int(baseline_payload.get("assembled_hands_count") or 0)
        baseline_events = int(baseline_payload.get("canonical_events_count") or 0)
        out["baseline_hands_count"] = int(baseline_hands)
        out["baseline_canonical_events_count"] = int(baseline_events)
        out["hands_delta_vs_baseline"] = int(merged_hands - baseline_hands)
        out["events_delta_vs_baseline"] = int(merged_events - baseline_events)
        out["matches_baseline_counts"] = bool(merged_hands == baseline_hands and merged_events == baseline_events)

        if expected_hands is not None or expected_events is not None:
            merged_dist = 0
            baseline_dist = 0
            if expected_hands is not None:
                merged_dist += abs(int(merged_hands) - int(expected_hands))
                baseline_dist += abs(int(baseline_hands) - int(expected_hands))
            if expected_events is not None:
                merged_dist += abs(int(merged_events) - int(expected_events))
                baseline_dist += abs(int(baseline_events) - int(expected_events))
            out["distance_to_expected_merged"] = int(merged_dist)
            out["distance_to_expected_baseline"] = int(baseline_dist)
            out["better_than_baseline_vs_expected"] = bool(merged_dist < baseline_dist)
    return out


def run_parent(args: argparse.Namespace) -> int:
    if bool(getattr(args, "chat_debug_early_window", False)):
        args.chunks = 1
        args.overlap_sec = 0.0
        args.debug_mode = True
        args.chat_debug_trace = True
        args.dump_chat_block_trace = True
    if bool(getattr(args, "chat_debug_trace", False)):
        args.debug_mode = True
    if bool(getattr(args, "dump_chat_block_trace", False)):
        args.debug_mode = True

    video_path = Path(str(args.video))
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if args.step_sec <= 0:
        raise ValueError("--step-sec must be > 0")
    if args.chunks <= 0:
        raise ValueError("--chunks must be > 0")
    if args.overlap_sec < 0:
        raise ValueError("--overlap-sec must be >= 0")

    video_probe = probe_video(video_path)
    start_sec = float(args.start_sec)
    end_sec = float(args.end_sec) if args.end_sec is not None else float(video_probe["duration_sec"])
    if end_sec <= 0.0:
        end_sec = float(video_probe["duration_sec"])
    if end_sec <= start_sec:
        raise ValueError("Invalid range: end-sec must be > start-sec")
    end_sec = min(float(end_sec), float(video_probe["duration_sec"]))

    chunk_ranges = split_range_with_overlap(
        start_sec=start_sec,
        end_sec=end_sec,
        chunks=int(args.chunks),
        overlap_sec=float(args.overlap_sec),
    )
    overlap_windows = build_overlap_windows(
        chunks=chunk_ranges,
        start_sec=start_sec,
        end_sec=end_sec,
        overlap_sec=float(args.overlap_sec),
    )

    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(str(args.out_dir)) / f"{video_path.stem}_{start_sec:.3f}-{end_sec:.3f}_{ts}"
    chunks_dir = run_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    parent_started = time.perf_counter()
    spawn_started = time.perf_counter()
    processes: List[Dict[str, Any]] = []
    for chunk in chunk_ranges:
        chunk_dir = chunks_dir / chunk.chunk_id
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_json_path = chunk_dir / "chunk_job.json"
        chunk_payload = {
            "video_path": str(video_path),
            "video_probe": video_probe,
            "overall_start_sec": float(start_sec),
            "overall_end_sec": float(end_sec),
            "step_sec": float(args.step_sec),
            "overlap_sec": float(args.overlap_sec),
            "manual_roi_path": str(args.manual_roi_path),
            "manual_seat_roi_path": str(args.manual_seat_roi_path),
            "transition_patch": str(args.transition_patch),
            "debug_mode": bool(args.debug_mode),
            "dump_chat_block_trace": bool(args.dump_chat_block_trace),
            "chunk_dir": str(chunk_dir),
            "chunk": asdict(chunk),
        }
        _json_dump(chunk_json_path, chunk_payload)

        stdout_path = chunk_dir / "stdout.log"
        stderr_path = chunk_dir / "stderr.log"
        stdout_handle = stdout_path.open("w", encoding="utf-8")
        stderr_handle = stderr_path.open("w", encoding="utf-8")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--chunk-json",
            str(chunk_json_path),
        ]
        started = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parents[1]),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            **_spawn_process_kwargs(),
        )
        processes.append(
            {
                "chunk": chunk,
                "chunk_dir": chunk_dir,
                "stdout_path": stdout_path,
                "stderr_path": stderr_path,
                "stdout_handle": stdout_handle,
                "stderr_handle": stderr_handle,
                "started": started,
                "process": proc,
                "finished": None,
                "exit_code": None,
                "termination_mode": None,
                "cancel_reason": None,
                "finalized": False,
            }
        )

    spawn_elapsed = time.perf_counter() - spawn_started
    failed: List[Dict[str, Any]] = []
    chunk_manifests: List[Dict[str, Any]] = []
    chunk_timing_rows: List[Dict[str, Any]] = []
    def _finalize_worker_row(
        row: Dict[str, Any],
        *,
        exit_code: int,
        finished_at: float,
        termination_mode: Optional[str] = None,
        cancel_reason: Optional[str] = None,
    ) -> None:
        if bool(row.get("finalized")):
            return
        row["finalized"] = True
        row["finished"] = float(finished_at)
        row["exit_code"] = int(exit_code)
        row["termination_mode"] = str(termination_mode or row.get("termination_mode") or "")
        row["cancel_reason"] = str(cancel_reason or row.get("cancel_reason") or "")
        _close_handle_safely(row.get("stdout_handle"))
        _close_handle_safely(row.get("stderr_handle"))

        chunk = row["chunk"]
        chunk_manifest_path = Path(str(row["chunk_dir"])) / "chunk_manifest.json"
        chunk_manifest = _maybe_load_json(str(chunk_manifest_path))
        if isinstance(chunk_manifest, dict):
            chunk_manifests.append(chunk_manifest)

        elapsed = float(max(0.0, float(finished_at) - float(row.get("started") or finished_at)))
        timing_block = dict((chunk_manifest or {}).get("timing") or {})
        stage_elapsed = _normalize_stage_secs(timing_block.get("stages_sec"))
        table_anchor_timing = dict(timing_block.get("table_anchor_timing") or {})
        hand_assembler_timing = dict(timing_block.get("hand_assembler_timing") or {})
        chunk_timing_rows.append(
            {
                "chunk_index": int(chunk.chunk_index),
                "chunk_id": str(chunk.chunk_id),
                "exit_code": int(exit_code),
                "elapsed_sec_wall_clock": float(round(elapsed, 3)),
                "elapsed_sec_chunk_reported": _safe_float((chunk_manifest or {}).get("timing", {}).get("total_sec")),
                "frames_processed": int((chunk_manifest or {}).get("frames_processed") or 0),
                "canonical_events_count": int((chunk_manifest or {}).get("canonical_events_count") or 0),
                "assembled_hands_count": int((chunk_manifest or {}).get("assembled_hands_count") or 0),
                "stage_elapsed_sec": stage_elapsed,
                "table_anchor_timing": table_anchor_timing,
                "hand_assembler_timing": hand_assembler_timing,
                "termination_mode": str(row.get("termination_mode") or ""),
                "cancel_reason": str(row.get("cancel_reason") or ""),
                "stdout_log": str(row["stdout_path"]),
                "stderr_log": str(row["stderr_path"]),
            }
        )
        if int(exit_code) != 0:
            failed.append(
                {
                    "chunk_id": str(chunk.chunk_id),
                    "exit_code": int(exit_code),
                    "termination_mode": str(row.get("termination_mode") or ""),
                    "cancel_reason": str(row.get("cancel_reason") or ""),
                    "stdout_log": str(row["stdout_path"]),
                    "stderr_log": str(row["stderr_path"]),
                }
            )

    pending_rows: List[Dict[str, Any]] = list(processes)
    cancel_requested = False
    cancel_reason = ""
    parent_wait_error: Optional[BaseException] = None

    try:
        while pending_rows:
            progressed = False
            for row in list(pending_rows):
                proc: subprocess.Popen[Any] = row["process"]
                exit_code = proc.poll()
                if exit_code is None:
                    continue
                progressed = True
                pending_rows.remove(row)
                _finalize_worker_row(
                    row,
                    exit_code=int(exit_code),
                    finished_at=time.perf_counter(),
                )
                if int(exit_code) != 0:
                    cancel_requested = True
                    cancel_reason = "worker_failure_detected"
                    break
            if cancel_requested:
                break
            if not progressed:
                time.sleep(0.05)
    except KeyboardInterrupt as exc:
        cancel_requested = True
        cancel_reason = "keyboard_interrupt"
        parent_wait_error = exc
    except BaseException as exc:
        cancel_requested = True
        cancel_reason = f"parent_wait_loop_error:{exc.__class__.__name__}"
        parent_wait_error = exc
    finally:
        if cancel_requested:
            for row in list(pending_rows):
                proc: subprocess.Popen[Any] = row["process"]
                terminated, mode = _terminate_process_tree(proc, terminate_timeout_sec=3.0)
                exit_code = proc.poll()
                if exit_code is None:
                    try:
                        exit_code = int(proc.wait(timeout=0.3))
                    except Exception:
                        exit_code = -9
                _finalize_worker_row(
                    row,
                    exit_code=int(exit_code),
                    finished_at=time.perf_counter(),
                    termination_mode=mode if terminated else "terminate_failed",
                    cancel_reason=cancel_reason,
                )
                pending_rows.remove(row)
        for row in processes:
            if bool(row.get("finalized")):
                continue
            proc: subprocess.Popen[Any] = row["process"]
            exit_code = proc.poll()
            if exit_code is None:
                exit_code = int(proc.wait())
            _finalize_worker_row(
                row,
                exit_code=int(exit_code),
                finished_at=time.perf_counter(),
            )

    if failed:
        _json_dump(
            run_dir / "chunk_manifest.json",
            {
                "status": "failed",
                "video_path": str(video_path),
                "start_sec": float(start_sec),
                "end_sec": float(end_sec),
                "step_sec": float(args.step_sec),
                "overlap_sec": float(args.overlap_sec),
                "chunks": [asdict(row) for row in chunk_ranges],
                "failures": failed,
                "chunk_timing": chunk_timing_rows,
                "spawn_elapsed_sec": float(round(spawn_elapsed, 3)),
                "cancel_reason": cancel_reason or None,
            },
        )
        if parent_wait_error is not None and isinstance(parent_wait_error, KeyboardInterrupt):
            raise parent_wait_error
        if parent_wait_error is not None and not isinstance(parent_wait_error, KeyboardInterrupt):
            raise RuntimeError(f"Parallel wait loop failed: {parent_wait_error.__class__.__name__}") from parent_wait_error
        raise RuntimeError(f"One or more chunk workers failed: {failed}")
    if parent_wait_error is not None:
        if isinstance(parent_wait_error, KeyboardInterrupt):
            raise parent_wait_error
        raise RuntimeError(f"Parallel wait loop failed: {parent_wait_error.__class__.__name__}") from parent_wait_error

    chunk_chat_trace_artifacts: List[Dict[str, Any]] = []
    for manifest in chunk_manifests:
        if not isinstance(manifest, dict):
            continue
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            continue
        trace_json = str(artifacts.get("chat_block_debug_json") or "").strip()
        trace_md = str(artifacts.get("chat_block_debug_md") or "").strip()
        if not trace_json and not trace_md:
            continue
        chunk_block = manifest.get("chunk")
        if not isinstance(chunk_block, dict):
            chunk_block = {}
        chunk_chat_trace_artifacts.append(
            {
                "chunk_id": str(chunk_block.get("chunk_id") or ""),
                "chunk_index": _safe_int(chunk_block.get("chunk_index")),
                "chat_block_debug_json": trace_json or None,
                "chat_block_debug_md": trace_md or None,
            }
        )

    merge_started = time.perf_counter()
    merged = merge_chunk_outputs(
        run_dir=run_dir,
        chunk_manifests=chunk_manifests,
        overlap_windows=overlap_windows,
    )
    merge_elapsed = time.perf_counter() - merge_started
    total_elapsed = time.perf_counter() - parent_started

    merged_live = dict(merged.get("merged_live_eval") or {})
    dedup = dict(merged.get("dedup") or {})
    quality_comparison = _build_quality_comparison(
        merged_live_eval=merged_live,
        baseline_live_eval_path=str(args.baseline_live_eval),
        expected_hands=args.expected_hands,
        expected_events=args.expected_events,
    )

    baseline_stage = _maybe_load_json(str(args.baseline_stage_report))
    baseline_elapsed_sec = _safe_float((baseline_stage or {}).get("elapsed_sec_total"))
    speedup_vs_baseline = None
    if baseline_elapsed_sec is not None and baseline_elapsed_sec > 0:
        speedup_vs_baseline = round(float(baseline_elapsed_sec) / float(total_elapsed), 3)
    stage_timing_aggregate = _aggregate_stage_timings_from_chunks(chunk_timing_rows)

    timing_summary = {
        "video_path": str(video_path),
        "range_sec": [float(start_sec), float(end_sec)],
        "step_sec": float(args.step_sec),
        "overlap_sec": float(args.overlap_sec),
        "chunks": int(args.chunks),
        "wall_clock_elapsed_sec": float(round(total_elapsed, 3)),
        "spawn_elapsed_sec": float(round(spawn_elapsed, 3)),
        "merge_elapsed_sec": float(round(merge_elapsed, 3)),
        "chunk_elapsed": chunk_timing_rows,
        "stage_timing": stage_timing_aggregate,
        "baseline_stage_report": str(args.baseline_stage_report) if baseline_stage is not None else None,
        "baseline_stage_elapsed_sec": baseline_elapsed_sec,
        "speedup_vs_baseline_stage": speedup_vs_baseline,
        "dedup": dedup,
        "chat_block_trace_artifacts": chunk_chat_trace_artifacts,
    }

    _json_dump(run_dir / "timing_summary.json", timing_summary)
    _json_dump(
        run_dir / "chunk_manifest.json",
        {
            "status": "ok",
            "video_path": str(video_path),
            "video_probe": video_probe,
            "range_sec": [float(start_sec), float(end_sec)],
            "step_sec": float(args.step_sec),
            "overlap_sec": float(args.overlap_sec),
            "chunks": [asdict(row) for row in chunk_ranges],
            "overlap_windows": [asdict(row) for row in overlap_windows],
            "chunk_manifests": chunk_manifests,
            "chunk_timing": chunk_timing_rows,
            "stage_timing": stage_timing_aggregate,
            "merged_artifacts": {
                "merged_canonical_json": str(merged.get("canonical_path")),
                "merged_live_eval_report_json": str(merged.get("live_eval_path")),
                "merged_forensic_summary_json": str(merged.get("forensic_path")),
                "canonical_json": str(run_dir / "canonical.json"),
                "live_eval_report_json": str(run_dir / "live_eval_report.json"),
                "forensic_summary_json": str(run_dir / "forensic_summary.json"),
                "timing_summary_json": str(run_dir / "timing_summary.json"),
            },
            "quality_comparison": quality_comparison,
            "chat_block_trace_artifacts": chunk_chat_trace_artifacts,
        },
    )

    summary = {
        "status": "ok",
        "run_dir": str(run_dir),
        "wall_clock_elapsed_sec": float(round(total_elapsed, 3)),
        "spawn_elapsed_sec": float(round(spawn_elapsed, 3)),
        "chunk_elapsed_sec": {
            row["chunk_id"]: row["elapsed_sec_chunk_reported"] or row["elapsed_sec_wall_clock"]
            for row in chunk_timing_rows
        },
        "stage_timing": stage_timing_aggregate,
        "merged_hands_count": int(merged_live.get("assembled_hands_count") or 0),
        "merged_primary_hands_count": int(merged_live.get("primary_hands_count") or merged_live.get("assembled_hands_count") or 0),
        "merged_canonical_events_count": int(merged_live.get("canonical_events_count") or 0),
        "duplicates_removed_on_overlaps_events": int(dedup.get("duplicates_removed_events") or 0),
        "duplicates_removed_on_overlaps_frames": int(dedup.get("duplicates_removed_frames") or 0),
        "quality_comparison": quality_comparison,
        "artifacts": {
            "chunk_manifest_json": str(run_dir / "chunk_manifest.json"),
            "timing_summary_json": str(run_dir / "timing_summary.json"),
            "merged_canonical_json": str(merged.get("canonical_path")),
            "merged_live_eval_report_json": str(merged.get("live_eval_path")),
            "merged_forensic_summary_json": str(merged.get("forensic_path")),
            "canonical_json": str(run_dir / "canonical.json"),
            "live_eval_report_json": str(run_dir / "live_eval_report.json"),
            "forensic_summary_json": str(run_dir / "forensic_summary.json"),
            "chat_block_trace_artifacts": chunk_chat_trace_artifacts,
        },
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Parallel overlap-safe short-video runner (4 chunks by default).")
    ap.add_argument("--worker", action="store_true", help="Run a single worker chunk from --chunk-json payload.")
    ap.add_argument("--chunk-json", default="", help="Worker-mode only: path to chunk config JSON.")

    ap.add_argument("--video", default="", help="Input video path.")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Overall range start sec.")
    ap.add_argument("--end-sec", type=float, default=None, help="Overall range end sec (default: video end).")
    ap.add_argument("--step-sec", type=float, default=DEFAULT_STEP_SEC, help="Keyframe step in seconds.")
    ap.add_argument("--chunks", type=int, default=DEFAULT_CHUNKS, help="Chunk count (default: 4).")
    ap.add_argument("--overlap-sec", type=float, default=DEFAULT_OVERLAP_SEC, help="Overlap around chunk boundaries.")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output root directory.")
    ap.add_argument("--manual-roi-path", default=DEFAULT_MANUAL_NICK_ROI_PATH, help="Manual nick/unified ROI path.")
    ap.add_argument("--manual-seat-roi-path", default=DEFAULT_MANUAL_SEAT_ROI_PATH, help="Manual seat/action/chat ROI path.")
    ap.add_argument("--transition-patch", choices=["on", "off"], default="on")
    ap.add_argument("--debug-mode", action="store_true")
    ap.add_argument(
        "--chat-debug-early-window",
        action="store_true",
        help="Convenience focused mode: force 1 chunk + no overlap + parser debug + chat block trace dump.",
    )
    ap.add_argument(
        "--chat-debug-trace",
        action="store_true",
        help="Enable parser debug mode suitable for per-frame chat reconstruction forensic traces.",
    )
    ap.add_argument(
        "--dump-chat-block-trace",
        action="store_true",
        help="Write chat_block_debug.json/.md per chunk from parser debug frame results.",
    )
    ap.add_argument("--baseline-live-eval", default="", help="Optional baseline live_eval_report.json for quality diff.")
    ap.add_argument("--baseline-stage-report", default="", help="Optional baseline stage report with elapsed_sec_total.")
    ap.add_argument("--expected-hands", type=int, default=None, help="Optional expected hand count.")
    ap.add_argument("--expected-events", type=int, default=None, help="Optional expected canonical events count.")
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.worker:
        if not args.chunk_json:
            raise ValueError("--chunk-json is required in --worker mode")
        return run_worker(Path(args.chunk_json))
    if not args.video:
        raise ValueError("--video is required")
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Manual-ROI classic nick evaluation on a comparable keyframe slice."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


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
    os.environ["ENABLE_NICK_LATENCY_PROFILE"] = "1"
    os.environ["SAVE_NICK_DEBUG_RAW_OCR"] = "1"
    os.environ["NICK_ROUTE_MODE"] = "fast"
    os.environ["ENABLE_NICK_FAST_PATH"] = "1"
    os.environ["ENABLE_NICK_TEMPORAL_CACHE"] = "1"
    os.environ["ENABLE_NICK_UNRESOLVED_ONLY_RETRY"] = "1"
    os.environ["ENABLE_NICK_OCCLUSION_GATE"] = "1"
    os.environ["ENABLE_NICK_STABLE_SKIP"] = "1"
    os.environ["ENABLE_NICK_STRICT_HEAVY_GATES"] = "1"
    os.environ["NICK_HEAVY_STRONG_CANDIDATE_SCORE"] = "0.66"
    os.environ["NICK_ORIGINAL_SOURCE_TRIGGER_SCORE"] = "0.37"
    os.environ["NICK_DEFAULT_MODE_CONF_TRIGGER"] = "0.62"
    os.environ["ENABLE_NICK_TEXT_STRICT_GATES"] = "1"
    os.environ["NICK_STABLE_CONFIRM_MAX_DELTA"] = "0.056"
    os.environ["NICK_DEFAULT_RETRY_COOLDOWN"] = "4"
    os.environ["NICK_DEFAULT_RETRY_SIGNAL_DELTA"] = "0.022"
    os.environ["NICK_TEXT_RETRY_COOLDOWN"] = "2"
    os.environ["NICK_TEXT_RETRY_SIGNAL_DELTA"] = "0.012"
    os.environ["ENABLE_NICK_TRANSITION_PATCH"] = "1" if transition_patch else "0"
    os.environ["NICK_TRANSITION_PRIORITY_SEATS"] = "1,4,6,7"
    os.environ["NICK_TRANSITION_RECENT_WINDOW"] = "3"
    os.environ["NICK_TRANSITION_CANDIDATE_MAX_AGE"] = "4"
    os.environ["NICK_TRANSITION_CANDIDATE_MIN_SCORE"] = "0.44"
    os.environ["NICK_TRANSITION_REUSE_SIGNAL_DELTA"] = "0.060"
    os.environ["NICK_TRANSITION_REUSE_RETRY_COOLDOWN"] = "2"
    os.environ["NICK_TRANSITION_PRIORITY_REPEATS"] = "1"
    os.environ["NICK_TRANSITION_OTHER_REPEATS"] = "2"
    os.environ["NICK_TRANSITION_EARLY_PROMOTE_SCORE"] = "0.50"
    os.environ["NICK_TRANSITION_EARLY_PROMOTE_CONF"] = "0.35"
    os.environ["ENABLE_NICK_TRANSITION_COARSE_SCAN"] = "1"
    os.environ["NICK_TRANSITION_EVENT_WINDOW"] = "2"
    os.environ["NICK_COARSE_NAME_DELTA"] = "0.018"
    os.environ["NICK_COARSE_STACK_DELTA"] = "0.020"
    os.environ["NICK_COARSE_ACTION_DELTA"] = "0.024"
    os.environ["NICK_COARSE_BOARD_DELTA"] = "0.018"
    os.environ["NICK_COARSE_STAGE_DELTA"] = "0.010"
    os.environ["NICK_COARSE_POT_DELTA"] = "0.016"
    os.environ["NICK_HISTORY_MAX_AGE"] = "180"
    os.environ["NICK_HISTORY_MIN_SCORE"] = "0.36"
    os.environ["NICK_HISTORY_REUSE_SIGNAL_DELTA"] = "0.090"
    os.environ["NICK_HISTORY_COLD_START_WINDOW"] = "2"
    os.environ["ENABLE_STACK_READ_ON_CHANGE"] = "1"
    os.environ["STACK_CHANGE_DELTA"] = "0.045"
    os.environ["STACK_FORCE_INTERVAL"] = "30"
    os.environ["STACK_ACTIVE_RECHECK_INTERVAL"] = "12"
    os.environ["ENABLE_STACK_TRANSITION_PATCH"] = "1"
    os.environ["STACK_TRANSITION_RECENT_WINDOW"] = "3"
    os.environ["STACK_TRANSITION_CANDIDATE_MAX_AGE"] = "4"
    os.environ["STACK_TRANSITION_CANDIDATE_MIN_SCORE"] = "0.38"
    os.environ["STACK_TRANSITION_REUSE_SIGNAL_DELTA"] = "0.085"
    os.environ["STACK_TRANSITION_MIN_REPEATS"] = "2"
    os.environ["STACK_TRANSITION_EARLY_PROMOTE_CONF"] = "0.40"
    os.environ["STACK_STABLE_MIN_HITS"] = "2"
    os.environ["STACK_STABLE_MIN_CONF"] = "0.45"
    os.environ["STACK_HISTORY_MAX_AGE"] = "120"
    os.environ["STACK_HISTORY_MIN_SCORE"] = "0.34"
    os.environ["STACK_HISTORY_REUSE_SIGNAL_DELTA"] = "0.120"
    os.environ["STACK_HISTORY_COLD_START_WINDOW"] = "3"
    os.environ["STACK_PLAUSIBILITY_MIN"] = "1"
    os.environ["STACK_PLAUSIBILITY_MAX"] = "20000000"
    os.environ["STACK_PLAUSIBILITY_MAX_RATIO"] = "3.50"
    os.environ["STACK_PLAUSIBILITY_MAX_ABS_JUMP"] = "80000"
    os.environ["STACK_OVERLAY_RETRY_COOLDOWN"] = "1"
    os.environ["STACK_OVERLAY_RELEASE_DELTA"] = "0.030"
    os.environ["STACK_OVERLAY_EXTRA_COOLDOWN_MAX"] = "2"
    os.environ["STACK_OVERLAY_STREAK_STEP"] = "2"
    os.environ["STACK_TEMPORAL_SMOOTHING_WINDOW"] = "3"
    os.environ["STACK_TEMPORAL_SMOOTHING_MIN_VOTES"] = "2"
    os.environ["ENABLE_ACTION_READ_ON_CHANGE"] = "1"
    os.environ["ACTION_CHANGE_DELTA"] = "0.032"
    os.environ["ACTION_FORCE_INTERVAL"] = "40"
    os.environ["ACTION_OVERLAY_REFRESH_COOLDOWN"] = "2"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"
    os.environ["ENABLE_CHAT_READ_ON_CHANGE"] = "1"
    os.environ["CHAT_CHANGE_DELTA_CLASSIC"] = "0.014"
    os.environ["CHAT_FORCE_INTERVAL_CLASSIC"] = "3"
    os.environ["CHAT_COLD_START_FRAMES"] = "2"
    os.environ["CHAT_TRANSITION_WINDOW"] = "2"
    os.environ["CHAT_TARGETED_RETRY_COOLDOWN"] = "2"
    os.environ.pop("NICK_SEAT_ALLOWLIST", None)


def load_json(path: str) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def list_keyframes(path: Path) -> List[Path]:
    return sorted(path.glob("key_*.png"))


def is_valid_nick(value: str) -> bool:
    nick = str(value or "").strip()
    if not nick:
        return False
    if len(nick) <= 3:
        return False
    if bool(re.fullmatch(r"[A-Z]{4,}", nick)):
        return False
    return True


def smooth_nick_matrix(
    frame_rows: List[Dict[str, Any]],
    *,
    window: int = 2,
) -> Dict[tuple[int, int], str]:
    """Temporal smoothing for report diagnostics: fill missing nick by neighbors."""
    if not frame_rows:
        return {}

    frame_rows_sorted = sorted(frame_rows, key=lambda r: int(r.get("frame_index", 0) or 0))
    max_seat = max(
        [int(seat_no) for row in frame_rows_sorted for seat_no in (row.get("seats") or {}).keys()] or [0]
    )
    out: Dict[tuple[int, int], str] = {}
    if max_seat <= 0:
        return out

    for seat_no in range(1, max_seat + 1):
        seat_track: List[str] = []
        frame_ids: List[int] = []
        for row in frame_rows_sorted:
            seats = row.get("seats") or {}
            seat_track.append(str(seats.get(str(seat_no), "") or ""))
            frame_ids.append(int(row.get("frame_index", 0) or 0))
        for idx, curr in enumerate(seat_track):
            if curr:
                continue
            votes: Dict[str, int] = {}
            for d in range(1, window + 1):
                for nei in (idx - d, idx + d):
                    if nei < 0 or nei >= len(seat_track):
                        continue
                    cand = seat_track[nei]
                    if not is_valid_nick(cand):
                        continue
                    weight = max(1, window + 1 - d)
                    votes[cand] = int(votes.get(cand, 0)) + int(weight)
            if not votes:
                continue
            best_nick = max(votes, key=votes.get)
            best_score = int(votes.get(best_nick, 0) or 0)
            if best_score < 2:
                continue
            out[(frame_ids[idx], seat_no)] = best_nick
    return out


def extend_unique_rows(dst: List[Dict[str, Any]], src: List[Dict[str, Any]], *, limit: int = 20) -> None:
    """Append unique dict rows until limit."""
    if limit <= 0:
        return
    seen = {json.dumps(r, ensure_ascii=False, sort_keys=True) for r in dst if isinstance(r, dict)}
    for row in src or []:
        if len(dst) >= limit:
            break
        if not isinstance(row, dict):
            continue
        key = json.dumps(row, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        dst.append(dict(row))


def normalize_unmatched_group_key(line: str) -> str:
    out = str(line or "").strip().lower()
    if not out:
        return ""
    out = re.sub(r"#\s*\d{3,}", "# {hand_id}", out)
    out = re.sub(r"\d[\d\s.,]*", "{amount}", out)
    out = re.sub(r"[^a-zа-я0-9{}#/\s]+", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+", " ", out).strip()
    tokens = [tok for tok in out.split(" ") if tok]
    if not tokens:
        return ""
    keep: List[str] = []
    for tok in tokens:
        if tok in {"{amount}", "{hand_id}"}:
            keep.append(tok)
            continue
        if len(tok) >= 3:
            keep.append(tok)
    if not keep:
        keep = tokens
    return " ".join(keep[:12])


def main() -> int:
    ap = argparse.ArgumentParser(description="Run manual-ROI stage eval on fixed comparable keyframes.")
    ap.add_argument("--keyframes-dir", default="debug/manual_roi_perf_tuning/after/probe_full/2026-03-09 00-09-34/keyframes")
    ap.add_argument("--manual-roi-path", default="config/manual_roi_8max_1920x1080.json")
    ap.add_argument("--manual-seat-roi-path", default="config/manual_roi_8max_1920x1080.json")
    ap.add_argument("--out", default="debug/manual_roi_stage9_full_eval/report.json")
    ap.add_argument("--debug-dir", default="debug/manual_roi_stage9_full_eval/parser_debug")
    ap.add_argument("--debug-mode", action="store_true", help="Enable parser debug artifact dumps.")
    ap.add_argument("--transition-patch", choices=["on", "off"], default="on", help="Enable transition optimization patch.")
    ap.add_argument("--baseline-report", default="debug/manual_roi_stage5_full_eval/report.json")
    ap.add_argument("--transition-baseline-report", default="")
    args = ap.parse_args()

    keyframes = list_keyframes(Path(args.keyframes_dir))
    if not keyframes:
        raise RuntimeError(f"no keyframes found: {args.keyframes_dir}")

    transition_patch_enabled = args.transition_patch == "on"
    force_runtime(args.manual_roi_path, args.manual_seat_roi_path, transition_patch=transition_patch_enabled)
    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False

    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=bool(args.debug_mode),
        debug_output_dir=args.debug_dir,
        use_ocr_stub=False,
        vision_settings=settings,
        manual_nick_roi_path=args.manual_roi_path,
        enable_manual_nick_roi_override=True,
        manual_seat_roi_path=args.manual_seat_roi_path,
        enable_manual_seat_roi_override=True,
    )

    started = time.perf_counter()
    elapsed_total = 0.0
    nick_missing = 0
    nick_present_noisy_or_unknown = 0
    nick_too_short = 0
    nick_all_caps_noise = 0
    nick_missing_by_seat_raw: Dict[str, int] = {}
    stack_present_count = 0
    action_present_count = 0

    prof_acc: Dict[str, Any] = {}
    tracked_prof = {
        "ocr_calls_text",
        "ocr_calls_default",
        "default_mode_used",
        "stable_promotion_attempts",
        "stable_promotion_success",
        "no_stable_retry_suppressed_count",
        "repeated_same_candidate_count",
        "repeated_same_candidate_promoted_count",
        "overlay_block_detected_count",
        "overlay_retry_deferred_count",
        "false_all_caps_filtered_count",
        "noisy_candidate_filtered_count",
        "normalization_changed_candidate_count",
        "early_stable_promoted_count",
        "transition_candidate_reuse_count",
        "historical_candidate_reuse_count",
        "transition_nick_missing_count",
        "coarse_scan_frames_count",
        "coarse_scan_transition_frames_count",
        "coarse_scan_change_detected_count",
        "coarse_scan_event_active_count",
        "coarse_scan_heavy_skipped_count",
        "stack_ocr_attempts",
        "stack_ocr_success",
        "stack_ocr_reused_cache",
        "stack_ocr_skipped_read_on_change",
        "stack_cache_reuse_count",
        "stack_history_reuse_count",
        "stack_smoothing_recovery_count",
        "stack_overlay_filtered_count",
        "stack_transition_missing_count",
        "stack_promoted_count",
        "stack_manual_recovery_attempts",
        "stack_manual_recovery_success",
        "stack_normalization_filtered_count",
        "stack_plausibility_filtered_count",
        "stack_jump_filtered_count",
        "stack_no_retry_missing_count",
        "stack_ocr_garbage_count",
        "stack_good_candidate_filtered_count",
        "action_ocr_attempts",
        "action_ocr_success",
        "action_ocr_reused_cache",
        "action_ocr_skipped_read_on_change",
        "chat_ocr_attempts",
        "chat_ocr_success",
        "chat_ocr_reused_cache",
        "chat_ocr_skipped_read_on_change",
        "chat_read_on_change_skipped_count",
        "chat_cache_reuse_count",
        "chat_ocr_ms",
        "chat_normalization_ms",
        "chat_line_diffing_ms",
        "chat_pattern_matching_ms",
        "chat_extraction_ms",
        "chat_processing_total_ms",
        "chat_new_lines_count",
        "chat_first_seen_lines_count",
        "chat_duplicate_lines_skipped_count",
        "chat_parse_cache_reuse_count",
        "chat_pattern_matched_count",
        "chat_pattern_unmatched_count",
        "chat_nick_matched_known_count",
        "chat_nick_unresolved_count",
        "chat_amount_extracted_count",
        "chat_street_extracted_count",
        "chat_roster_event_count",
        "chat_win_event_count",
        "chat_targeted_retry_attempts",
        "chat_targeted_retry_success",
    }
    tracked_prof_float = {
        "chat_ocr_ms",
        "chat_normalization_ms",
        "chat_line_diffing_ms",
        "chat_pattern_matching_ms",
        "chat_extraction_ms",
        "chat_processing_total_ms",
    }
    prof_acc_dict: Dict[str, Dict[str, int]] = {
        "early_stable_promoted_by_seat": {},
        "nick_missing_by_seat": {},
        "historical_candidate_reuse_by_seat": {},
        "stack_ocr_attempts_by_seat": {},
        "stack_ocr_success_by_seat": {},
        "stack_cache_reuse_by_seat": {},
        "stack_history_reuse_by_seat": {},
        "stack_overlay_filtered_by_seat": {},
        "stack_transition_missing_by_seat": {},
        "stack_missing_by_seat": {},
        "stack_missing_reason_counts": {},
        "stack_manual_recovery_success_by_seat": {},
        "stack_promoted_by_seat": {},
        "action_ocr_success_by_seat": {},
    }
    transition_rows: List[Dict[str, Any]] = []
    transition_rows_all: List[Dict[str, Any]] = []
    overlay_filtered_to_missing_rows: List[Dict[str, Any]] = []
    stack_transition_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []
    chat_pattern_name_acc: Dict[str, int] = {}
    chat_unmatched_reason_counts: Dict[str, int] = {}
    chat_unmatched_line_counter: Dict[str, int] = {}
    chat_unmatched_line_samples: Dict[str, Dict[str, Any]] = {}
    chat_examples_matched: List[Dict[str, Any]] = []
    chat_examples_unmatched: List[Dict[str, Any]] = []
    chat_examples_unmatched_detailed: List[Dict[str, Any]] = []
    chat_examples_normalized_vs_raw: List[Dict[str, Any]] = []
    chat_examples_unresolved_nick: List[Dict[str, Any]] = []
    chat_examples_nick_matched_known: List[Dict[str, Any]] = []
    chat_examples_bad_ocr: List[Dict[str, Any]] = []

    for i, fp in enumerate(keyframes, 1):
        t0 = time.perf_counter()
        fr = parser.parse(str(fp), frame_index=i)
        elapsed_total += (time.perf_counter() - t0)

        seat_row: Dict[str, str] = {}
        for seat in fr.seats:
            seat_no = int(getattr(seat, "seat_no", 0) or 0)
            nick = str(getattr(seat, "nick", "") or "")
            if not nick:
                nick_missing += 1
                nick_missing_by_seat_raw[str(seat_no)] = int(nick_missing_by_seat_raw.get(str(seat_no), 0)) + 1
            elif len(nick) <= 3:
                nick_too_short += 1
            elif bool(re.fullmatch(r"[A-Z]{4,}", nick)):
                nick_all_caps_noise += 1
            else:
                nick_present_noisy_or_unknown += 1
            seat_row[str(seat_no)] = nick

            stack_chips = getattr(seat, "stack_chips", None)
            stack_bb = getattr(seat, "stack_bb", None)
            if stack_chips is not None or stack_bb is not None:
                stack_present_count += 1
            parsed_action_type = str(getattr(seat, "parsed_action_type", "") or "")
            if parsed_action_type:
                action_present_count += 1

        frame_rows.append(
            {
                "frame_index": int(i),
                "frame_name": fp.stem,
                "seats": seat_row,
            }
        )

        prof = fr.parser_meta.nick_profile or {}
        for k in tracked_prof:
            if k in tracked_prof_float:
                prof_acc[k] = float(prof_acc.get(k, 0.0) or 0.0) + float(prof.get(k, 0.0) or 0.0)
            else:
                prof_acc[k] = int(prof_acc.get(k, 0) or 0) + int(prof.get(k, 0) or 0)
        for pname, cnt in (prof.get("matched_by_pattern_name") or {}).items():
            key = str(pname)
            chat_pattern_name_acc[key] = int(chat_pattern_name_acc.get(key, 0) or 0) + int(cnt or 0)
        for reason, cnt in (prof.get("chat_unmatched_reason_counts") or {}).items():
            key = str(reason)
            chat_unmatched_reason_counts[key] = int(chat_unmatched_reason_counts.get(key, 0) or 0) + int(cnt or 0)
        for norm_line, cnt in (prof.get("chat_unmatched_line_counter") or {}).items():
            key = str(norm_line)
            chat_unmatched_line_counter[key] = int(chat_unmatched_line_counter.get(key, 0) or 0) + int(cnt or 0)
        for norm_line, sample in (prof.get("chat_unmatched_line_samples") or {}).items():
            key = str(norm_line)
            if key not in chat_unmatched_line_samples and isinstance(sample, dict):
                chat_unmatched_line_samples[key] = dict(sample)
        extend_unique_rows(chat_examples_matched, list(prof.get("chat_examples_matched") or []), limit=20)
        extend_unique_rows(chat_examples_unmatched, list(prof.get("chat_examples_unmatched") or []), limit=20)
        extend_unique_rows(chat_examples_unmatched_detailed, list(prof.get("chat_examples_unmatched_detailed") or []), limit=40)
        extend_unique_rows(
            chat_examples_normalized_vs_raw,
            list(prof.get("chat_examples_normalized_vs_raw") or []),
            limit=20,
        )
        extend_unique_rows(
            chat_examples_unresolved_nick,
            list(prof.get("chat_examples_unresolved_nick") or []),
            limit=20,
        )
        extend_unique_rows(
            chat_examples_nick_matched_known,
            list(prof.get("chat_examples_nick_matched_known") or []),
            limit=20,
        )
        extend_unique_rows(
            chat_examples_bad_ocr,
            list(prof.get("chat_examples_bad_ocr") or []),
            limit=20,
        )
        for seat_key, seat_val in (prof.get("early_stable_promoted_by_seat") or {}).items():
            dst = prof_acc_dict["early_stable_promoted_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("nick_missing_by_seat") or {}).items():
            dst = prof_acc_dict["nick_missing_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("historical_candidate_reuse_by_seat") or {}).items():
            dst = prof_acc_dict["historical_candidate_reuse_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_ocr_attempts_by_seat") or {}).items():
            dst = prof_acc_dict["stack_ocr_attempts_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_ocr_success_by_seat") or {}).items():
            dst = prof_acc_dict["stack_ocr_success_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_cache_reuse_by_seat") or {}).items():
            dst = prof_acc_dict["stack_cache_reuse_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_history_reuse_by_seat") or {}).items():
            dst = prof_acc_dict["stack_history_reuse_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_overlay_filtered_by_seat") or {}).items():
            dst = prof_acc_dict["stack_overlay_filtered_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_transition_missing_by_seat") or {}).items():
            dst = prof_acc_dict["stack_transition_missing_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_missing_by_seat") or {}).items():
            dst = prof_acc_dict["stack_missing_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_missing_reason_counts") or {}).items():
            dst = prof_acc_dict["stack_missing_reason_counts"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_manual_recovery_success_by_seat") or {}).items():
            dst = prof_acc_dict["stack_manual_recovery_success_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("stack_promoted_by_seat") or {}).items():
            dst = prof_acc_dict["stack_promoted_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for seat_key, seat_val in (prof.get("action_ocr_success_by_seat") or {}).items():
            dst = prof_acc_dict["action_ocr_success_by_seat"]
            dst[str(seat_key)] = int(dst.get(str(seat_key), 0)) + int(seat_val or 0)
        for row in (prof.get("stack_transition_rows") or []):
            one = dict(row)
            one["frame_name"] = fp.stem
            stack_transition_rows.append(one)
        for row in (prof.get("transition_rows") or []):
            one = dict(row)
            one["frame_name"] = fp.stem
            transition_rows_all.append(one)
            reasons = set(str(x) for x in (one.get("filtered_reasons") or []))
            strict_transition = bool(
                bool(one.get("overlay_block_active"))
                or bool(one.get("occluded_now"))
                or str(one.get("nick_state") or "") in {"overlay_retry_deferred", "transition_candidate_reuse", "history_candidate_reuse"}
                or bool(one.get("historical_candidate_reused"))
                or bool(reasons.intersection({"overlay_all_caps", "overlay_noisy"}))
            )
            if not strict_transition:
                continue
            transition_rows.append(one)
            reasons = set(str(x) for x in (one.get("filtered_reasons") or []))
            if bool(one.get("nick_missing")) and bool(reasons.intersection({"overlay_all_caps", "overlay_noisy"})):
                overlay_filtered_to_missing_rows.append(
                    {
                        "seat_no": int(one.get("seat_no", 0) or 0),
                        "frame_index": int(one.get("frame_index", 0) or 0),
                        "frame_name": str(one.get("frame_name") or ""),
                        "text_mode_calls": int(one.get("text_mode_calls", 0) or 0),
                        "default_mode_calls": int(one.get("default_mode_calls", 0) or 0),
                        "filtered_reason": ",".join(sorted(reasons)),
                        "nick_state": str(one.get("nick_state") or ""),
                    }
                )

    smoothed_nick_by_frame_seat = smooth_nick_matrix(frame_rows, window=2)
    smoothing_recovered_total = len(smoothed_nick_by_frame_seat)
    nick_missing_smoothed = max(0, int(nick_missing) - int(smoothing_recovered_total))
    nick_missing_by_seat_smoothed: Dict[str, int] = dict(nick_missing_by_seat_raw)
    for (_, seat_no), _nick in smoothed_nick_by_frame_seat.items():
        seat_key = str(int(seat_no))
        nick_missing_by_seat_smoothed[seat_key] = max(0, int(nick_missing_by_seat_smoothed.get(seat_key, 0)) - 1)

    smoothing_recovered_rows: List[Dict[str, Any]] = []
    for (frame_index, seat_no), nick_val in sorted(smoothed_nick_by_frame_seat.items()):
        frame_name = f"key_{max(0, int(frame_index) - 1):04d}"
        smoothing_recovered_rows.append(
            {
                "frame_index": int(frame_index),
                "frame_name": frame_name,
                "seat_no": int(seat_no),
                "smoothed_nick": str(nick_val),
            }
        )
    smoothing_cold_start_rows = [
        r
        for r in smoothing_recovered_rows
        if str(r.get("frame_name", "")) in {"key_0000", "key_0027"}
    ]

    frames_parsed = len(keyframes)
    transition_by_seat: Dict[str, Dict[str, int]] = {}
    transition_nick_missing = 0
    transition_nick_missing_smoothed = 0
    transition_smoothing_recovered_rows: List[Dict[str, Any]] = []
    for row in transition_rows:
        seat_key = str(int(row.get("seat_no", 0) or 0))
        slot = transition_by_seat.setdefault(
            seat_key,
            {
                "rows": 0,
                "nick_missing": 0,
                "nick_missing_recovered_by_smoothing": 0,
                "overlay_filtered_to_missing": 0,
            },
        )
        slot["rows"] += 1
        if bool(row.get("nick_missing")):
            slot["nick_missing"] += 1
            transition_nick_missing += 1
            map_key = (int(row.get("frame_index", 0) or 0), int(row.get("seat_no", 0) or 0))
            if map_key in smoothed_nick_by_frame_seat:
                slot["nick_missing_recovered_by_smoothing"] += 1
                transition_smoothing_recovered_rows.append(
                    {
                        "frame_index": int(map_key[0]),
                        "frame_name": str(row.get("frame_name") or f"key_{max(0, map_key[0] - 1):04d}"),
                        "seat_no": int(map_key[1]),
                        "smoothed_nick": str(smoothed_nick_by_frame_seat.get(map_key) or ""),
                    }
                )
        reasons = set(str(x) for x in (row.get("filtered_reasons") or []))
        if bool(row.get("nick_missing")) and bool(reasons.intersection({"overlay_all_caps", "overlay_noisy"})):
            slot["overlay_filtered_to_missing"] += 1
    transition_nick_missing_smoothed = max(0, int(transition_nick_missing) - int(len(transition_smoothing_recovered_rows)))

    transition_baseline_data = load_json(args.transition_baseline_report) if args.transition_baseline_report else None
    transition_baseline_nick_missing = None
    transition_nick_missing_reduction = None
    if transition_baseline_data is not None:
        transition_baseline_nick_missing = int(
            ((transition_baseline_data.get("transition_summary") or {}).get("transition_nick_missing"))
            or ((transition_baseline_data.get("profile_metrics") or {}).get("transition_nick_missing_count"))
            or 0
        )
        transition_nick_missing_reduction = int(transition_baseline_nick_missing) - int(transition_nick_missing)

    baseline_report_data = load_json(args.baseline_report) if args.baseline_report else None
    comparison_vs_baseline: Dict[str, Any] = {}
    avg_elapsed_sec_per_frame = round(float(elapsed_total / max(1, frames_parsed)), 4)
    garbage_total = int(nick_missing + nick_too_short + nick_all_caps_noise)
    ocr_calls_count = int(prof_acc.get("ocr_calls_text", 0) or 0) + int(prof_acc.get("ocr_calls_default", 0) or 0)
    text_mode_calls_count = int(prof_acc.get("ocr_calls_text", 0) or 0)
    default_mode_calls_count = int(prof_acc.get("ocr_calls_default", 0) or 0)
    current_metrics = {
        "nick_missing": int(nick_missing),
        "nick_present_noisy_or_unknown": int(nick_present_noisy_or_unknown),
        "nick_too_short": int(nick_too_short),
        "nick_all_caps_noise": int(nick_all_caps_noise),
        "garbage_total": int(garbage_total),
        "ocr_calls_count": int(ocr_calls_count),
        "text_mode_calls_count": int(text_mode_calls_count),
        "default_mode_calls_count": int(default_mode_calls_count),
    }
    if baseline_report_data is not None:
        for key, current_val in current_metrics.items():
            comparison_vs_baseline[key] = int(current_val) - int(baseline_report_data.get(key, 0) or 0)
        comparison_vs_baseline["avg_elapsed_sec_per_frame"] = round(
            float(avg_elapsed_sec_per_frame) - float(baseline_report_data.get("avg_elapsed_sec_per_frame", 0.0) or 0.0),
            4,
        )

    stack_ocr_attempts = int(prof_acc.get("stack_ocr_attempts", 0) or 0)
    stack_ocr_success = int(prof_acc.get("stack_ocr_success", 0) or 0)
    stack_cache_reuse_count = int(prof_acc.get("stack_cache_reuse_count", 0) or 0)
    stack_history_reuse_count = int(prof_acc.get("stack_history_reuse_count", 0) or 0)
    stack_smoothing_recovery_count = int(prof_acc.get("stack_smoothing_recovery_count", 0) or 0)
    stack_overlay_filtered_count = int(prof_acc.get("stack_overlay_filtered_count", 0) or 0)
    stack_transition_missing_count = int(prof_acc.get("stack_transition_missing_count", 0) or 0)
    stack_manual_recovery_attempts = int(prof_acc.get("stack_manual_recovery_attempts", 0) or 0)
    stack_manual_recovery_success = int(prof_acc.get("stack_manual_recovery_success", 0) or 0)
    stack_normalization_filtered_count = int(prof_acc.get("stack_normalization_filtered_count", 0) or 0)
    stack_plausibility_filtered_count = int(prof_acc.get("stack_plausibility_filtered_count", 0) or 0)
    stack_jump_filtered_count = int(prof_acc.get("stack_jump_filtered_count", 0) or 0)
    stack_no_retry_missing_count = int(prof_acc.get("stack_no_retry_missing_count", 0) or 0)
    stack_ocr_garbage_count = int(prof_acc.get("stack_ocr_garbage_count", 0) or 0)
    stack_good_candidate_filtered_count = int(prof_acc.get("stack_good_candidate_filtered_count", 0) or 0)
    stack_attempts_by_seat = dict(prof_acc_dict.get("stack_ocr_attempts_by_seat", {}))
    stack_success_by_seat = dict(prof_acc_dict.get("stack_ocr_success_by_seat", {}))
    stack_cache_reuse_by_seat = dict(prof_acc_dict.get("stack_cache_reuse_by_seat", {}))
    stack_history_reuse_by_seat = dict(prof_acc_dict.get("stack_history_reuse_by_seat", {}))
    stack_overlay_filtered_by_seat = dict(prof_acc_dict.get("stack_overlay_filtered_by_seat", {}))
    stack_transition_missing_by_seat = dict(prof_acc_dict.get("stack_transition_missing_by_seat", {}))
    stack_promoted_count = int(prof_acc.get("stack_promoted_count", 0) or 0)
    stack_missing_by_seat = dict(prof_acc_dict.get("stack_missing_by_seat", {}))
    stack_missing_reason_counts = dict(prof_acc_dict.get("stack_missing_reason_counts", {}))
    stack_manual_recovery_success_by_seat = dict(prof_acc_dict.get("stack_manual_recovery_success_by_seat", {}))
    stack_promoted_by_seat = dict(prof_acc_dict.get("stack_promoted_by_seat", {}))
    stack_missing_total = int(sum(int(v or 0) for v in stack_missing_by_seat.values()))
    action_ocr_attempts = int(prof_acc.get("action_ocr_attempts", 0) or 0)
    action_ocr_success = int(prof_acc.get("action_ocr_success", 0) or 0)
    chat_ocr_attempts = int(prof_acc.get("chat_ocr_attempts", 0) or 0)
    chat_ocr_success = int(prof_acc.get("chat_ocr_success", 0) or 0)
    chat_read_on_change_skipped_count = int(prof_acc.get("chat_read_on_change_skipped_count", 0) or 0)
    chat_cache_reuse_count = int(prof_acc.get("chat_cache_reuse_count", 0) or 0)
    chat_new_lines_count = int(prof_acc.get("chat_new_lines_count", 0) or 0)
    chat_first_seen_lines_count = int(prof_acc.get("chat_first_seen_lines_count", 0) or 0)
    chat_duplicate_lines_skipped_count = int(prof_acc.get("chat_duplicate_lines_skipped_count", 0) or 0)
    chat_parse_cache_reuse_count = int(prof_acc.get("chat_parse_cache_reuse_count", 0) or 0)
    chat_pattern_matched_count = int(prof_acc.get("chat_pattern_matched_count", 0) or 0)
    chat_pattern_unmatched_count = int(prof_acc.get("chat_pattern_unmatched_count", 0) or 0)
    chat_nick_matched_known_count = int(prof_acc.get("chat_nick_matched_known_count", 0) or 0)
    chat_nick_unresolved_count = int(prof_acc.get("chat_nick_unresolved_count", 0) or 0)
    chat_amount_extracted_count = int(prof_acc.get("chat_amount_extracted_count", 0) or 0)
    chat_street_extracted_count = int(prof_acc.get("chat_street_extracted_count", 0) or 0)
    chat_roster_event_count = int(prof_acc.get("chat_roster_event_count", 0) or 0)
    chat_win_event_count = int(prof_acc.get("chat_win_event_count", 0) or 0)
    chat_targeted_retry_attempts = int(prof_acc.get("chat_targeted_retry_attempts", 0) or 0)
    chat_targeted_retry_success = int(prof_acc.get("chat_targeted_retry_success", 0) or 0)
    chat_ocr_ms = float(prof_acc.get("chat_ocr_ms", 0.0) or 0.0)
    chat_normalization_ms = float(prof_acc.get("chat_normalization_ms", 0.0) or 0.0)
    chat_line_diffing_ms = float(prof_acc.get("chat_line_diffing_ms", 0.0) or 0.0)
    chat_pattern_matching_ms = float(prof_acc.get("chat_pattern_matching_ms", 0.0) or 0.0)
    chat_extraction_ms = float(prof_acc.get("chat_extraction_ms", 0.0) or 0.0)
    chat_processing_total_ms = float(prof_acc.get("chat_processing_total_ms", 0.0) or 0.0)

    chat_unmatched_group_counter: Counter[str] = Counter()
    chat_unmatched_group_samples: Dict[str, Dict[str, Any]] = {}
    for norm_line, cnt in chat_unmatched_line_counter.items():
        sample = dict(chat_unmatched_line_samples.get(norm_line) or {})
        intent = str(sample.get("probable_intent") or "unknown").strip().lower()
        reason = str(sample.get("unmatched_reason") or "template_not_covered").strip().lower()
        signature = normalize_unmatched_group_key(norm_line)
        if not signature:
            continue
        if len(signature) > 140:
            signature = f"{signature[:140]}..."
        group_key = f"{intent}::{reason}::{signature}"
        hit = int(cnt or 0)
        chat_unmatched_group_counter[group_key] += hit
        prev = chat_unmatched_group_samples.get(group_key)
        if prev is None or int(prev.get("source_count", 0) or 0) < hit:
            chat_unmatched_group_samples[group_key] = {
                "source_count": hit,
                "probable_intent": intent,
                "unmatched_reason": reason,
                "signature": signature,
                "raw_line": str(sample.get("raw_line") or ""),
                "normalized_line": str(sample.get("normalized_line") or norm_line),
            }
    top_unmatched_pattern_groups: List[Dict[str, Any]] = []
    for group_key, cnt in chat_unmatched_group_counter.most_common(25):
        sample = dict(chat_unmatched_group_samples.get(group_key) or {})
        top_unmatched_pattern_groups.append(
            {
                "group_key": str(sample.get("signature") or group_key),
                "count": int(cnt or 0),
                "raw_line_sample": str(sample.get("raw_line") or ""),
                "normalized_line_sample": str(sample.get("normalized_line") or ""),
                "probable_intended_meaning": str(sample.get("probable_intent") or ""),
                "why_matcher_failed": str(sample.get("unmatched_reason") or ""),
            }
        )

    chat_latency_breakdown = {
        "chat_ocr_ms_total": round(float(chat_ocr_ms), 3),
        "chat_normalization_ms_total": round(float(chat_normalization_ms), 3),
        "chat_line_diffing_ms_total": round(float(chat_line_diffing_ms), 3),
        "chat_pattern_matching_ms_total": round(float(chat_pattern_matching_ms), 3),
        "chat_extraction_ms_total": round(float(chat_extraction_ms), 3),
        "chat_processing_total_ms": round(float(chat_processing_total_ms), 3),
        "chat_ocr_ms_per_frame": round(float(chat_ocr_ms / max(1, frames_parsed)), 3),
        "chat_normalization_ms_per_frame": round(float(chat_normalization_ms / max(1, frames_parsed)), 3),
        "chat_line_diffing_ms_per_frame": round(float(chat_line_diffing_ms / max(1, frames_parsed)), 3),
        "chat_pattern_matching_ms_per_frame": round(float(chat_pattern_matching_ms / max(1, frames_parsed)), 3),
        "chat_extraction_ms_per_frame": round(float(chat_extraction_ms / max(1, frames_parsed)), 3),
        "chat_processing_ms_per_frame": round(float(chat_processing_total_ms / max(1, frames_parsed)), 3),
    }
    stack_ocr_success_rate = round(float(stack_ocr_success / max(1, stack_ocr_attempts)), 4)
    action_ocr_success_rate = round(float(action_ocr_success / max(1, action_ocr_attempts)), 4)
    chat_ocr_success_rate = round(float(chat_ocr_success / max(1, chat_ocr_attempts)), 4)
    stack_filter_loss = {
        "normalization": int(stack_normalization_filtered_count),
        "plausibility": int(stack_plausibility_filtered_count),
        "jump_check": int(stack_jump_filtered_count),
        "overlay_filter": int(stack_overlay_filtered_count),
        "no_retry": int(stack_no_retry_missing_count),
        "ocr_garbage": int(stack_ocr_garbage_count),
    }
    seat_keys = {str(i) for i in range(1, 9)}
    seat_keys.update(str(k) for k in stack_missing_by_seat.keys())
    seat_keys.update(str(k) for k in stack_attempts_by_seat.keys())
    seat_keys.update(str(k) for k in stack_success_by_seat.keys())
    seat_keys.update(str(k) for k in stack_cache_reuse_by_seat.keys())
    seat_keys.update(str(k) for k in stack_history_reuse_by_seat.keys())
    seat_keys.update(str(k) for k in stack_promoted_by_seat.keys())
    seat_keys.update(str(k) for k in stack_transition_missing_by_seat.keys())
    stack_by_seat: Dict[str, Dict[str, int]] = {}
    for seat_key in sorted(seat_keys, key=lambda x: int(x)):
        stack_by_seat[seat_key] = {
            "attempts": int(stack_attempts_by_seat.get(seat_key, 0) or 0),
            "success": int(stack_success_by_seat.get(seat_key, 0) or 0),
            "missing": int(stack_missing_by_seat.get(seat_key, 0) or 0),
            "cache_reuse": int(stack_cache_reuse_by_seat.get(seat_key, 0) or 0),
            "history_reuse": int(stack_history_reuse_by_seat.get(seat_key, 0) or 0),
            "promoted": int(stack_promoted_by_seat.get(seat_key, 0) or 0),
            "transition_missing": int(stack_transition_missing_by_seat.get(seat_key, 0) or 0),
            "overlay_filtered": int(stack_overlay_filtered_by_seat.get(seat_key, 0) or 0),
            "manual_recovery_success": int(stack_manual_recovery_success_by_seat.get(seat_key, 0) or 0),
        }

    latency_budget_sec = 0.8 if transition_patch_enabled else 0.35
    coarse_scan_observed = int(prof_acc.get("coarse_scan_heavy_skipped_count", 0) or 0) > 0
    regression_guard = {
        "garbage_total_ok": True,
        "all_caps_noise_ok": True,
        "latency_ok": True,
        "coarse_scan_ok": bool(coarse_scan_observed or not transition_patch_enabled),
        "latency_budget_sec": float(latency_budget_sec),
    }
    if baseline_report_data is not None:
        garbage_delta = int(garbage_total) - int(baseline_report_data.get("garbage_total", 0) or 0)
        all_caps_delta = int(nick_all_caps_noise) - int(baseline_report_data.get("nick_all_caps_noise", 0) or 0)
        latency_delta = float(avg_elapsed_sec_per_frame) - float(baseline_report_data.get("avg_elapsed_sec_per_frame", 0.0) or 0.0)
        regression_guard = {
            "garbage_total_ok": bool(garbage_delta <= 2),
            "all_caps_noise_ok": bool(all_caps_delta <= 1),
            "latency_ok": bool(latency_delta <= latency_budget_sec),
            "coarse_scan_ok": bool(coarse_scan_observed or not transition_patch_enabled),
            "latency_budget_sec": float(latency_budget_sec),
        }

    report = {
        "frames_parsed": frames_parsed,
        "avg_elapsed_sec_per_frame": avg_elapsed_sec_per_frame,
        "nick_missing": int(nick_missing),
        "nick_missing_smoothed": int(nick_missing_smoothed),
        "nick_missing_recovered_by_smoothing": int(smoothing_recovered_total),
        "nick_present_noisy_or_unknown": int(nick_present_noisy_or_unknown),
        "nick_too_short": int(nick_too_short),
        "nick_all_caps_noise": int(nick_all_caps_noise),
        "nick_missing_by_seat_raw": nick_missing_by_seat_raw,
        "nick_missing_by_seat_smoothed": nick_missing_by_seat_smoothed,
        "garbage_total": int(garbage_total),
        "ocr_calls_count": int(ocr_calls_count),
        "text_mode_calls_count": int(text_mode_calls_count),
        "default_mode_calls_count": int(default_mode_calls_count),
        "stack_present_count": int(stack_present_count),
        "stack_missing_total": int(stack_missing_total),
        "action_present_count": int(action_present_count),
        "chat_metrics": {
            "chat_ocr_attempts": chat_ocr_attempts,
            "chat_ocr_success": chat_ocr_success,
            "chat_read_on_change_skipped_count": chat_read_on_change_skipped_count,
            "chat_cache_reuse_count": chat_cache_reuse_count,
            "chat_new_lines_count": chat_new_lines_count,
            "chat_first_seen_lines_count": chat_first_seen_lines_count,
            "chat_duplicate_lines_skipped_count": chat_duplicate_lines_skipped_count,
            "chat_parse_cache_reuse_count": chat_parse_cache_reuse_count,
            "chat_pattern_matched_count": chat_pattern_matched_count,
            "chat_pattern_unmatched_count": chat_pattern_unmatched_count,
            "matched_by_pattern_name": chat_pattern_name_acc,
            "chat_nick_matched_known_count": chat_nick_matched_known_count,
            "chat_nick_unresolved_count": chat_nick_unresolved_count,
            "chat_amount_extracted_count": chat_amount_extracted_count,
            "chat_street_extracted_count": chat_street_extracted_count,
            "chat_roster_event_count": chat_roster_event_count,
            "chat_win_event_count": chat_win_event_count,
            "chat_targeted_retry_attempts": chat_targeted_retry_attempts,
            "chat_targeted_retry_success": chat_targeted_retry_success,
            "chat_unmatched_reason_counts": chat_unmatched_reason_counts,
            "top_unmatched_pattern_groups": top_unmatched_pattern_groups,
            "chat_latency_breakdown_ms": chat_latency_breakdown,
        },
        "chat_examples": {
            "matched": chat_examples_matched,
            "unmatched": chat_examples_unmatched,
            "unmatched_detailed": chat_examples_unmatched_detailed,
            "normalized_vs_raw": chat_examples_normalized_vs_raw,
            "unresolved_nick": chat_examples_unresolved_nick,
            "nick_matched_known": chat_examples_nick_matched_known,
            "bad_ocr": chat_examples_bad_ocr,
        },
        "chat_root_cause_analysis": {
            "unmatched_reason_counts": chat_unmatched_reason_counts,
            "top_unmatched_pattern_groups": top_unmatched_pattern_groups,
        },
        "chat_latency_breakdown_ms": chat_latency_breakdown,
        "stack_by_seat": stack_by_seat,
        "stack_filter_loss": stack_filter_loss,
        "stack_missing_reason_counts": stack_missing_reason_counts,
        "stack_transition_rows_total": int(len(stack_transition_rows)),
        "stack_transition_rows": stack_transition_rows,
        "profile_metrics": {
            "ocr_calls_text": int(prof_acc.get("ocr_calls_text", 0) or 0),
            "ocr_calls_default": int(prof_acc.get("ocr_calls_default", 0) or 0),
            "default_mode_used": int(prof_acc.get("default_mode_used", 0) or 0),
            "stable_promotion_attempts": int(prof_acc.get("stable_promotion_attempts", 0) or 0),
            "stable_promotion_success": int(prof_acc.get("stable_promotion_success", 0) or 0),
            "no_stable_retry_suppressed_count": int(prof_acc.get("no_stable_retry_suppressed_count", 0) or 0),
            "repeated_same_candidate_count": int(prof_acc.get("repeated_same_candidate_count", 0) or 0),
            "repeated_same_candidate_promoted_count": int(prof_acc.get("repeated_same_candidate_promoted_count", 0) or 0),
            "text_mode_calls": int(prof_acc.get("ocr_calls_text", 0) or 0),
            "default_mode_calls": int(prof_acc.get("ocr_calls_default", 0) or 0),
            "overlay_block_detected_count": int(prof_acc.get("overlay_block_detected_count", 0) or 0),
            "overlay_retry_deferred_count": int(prof_acc.get("overlay_retry_deferred_count", 0) or 0),
            "false_all_caps_filtered_count": int(prof_acc.get("false_all_caps_filtered_count", 0) or 0),
            "noisy_candidate_filtered_count": int(prof_acc.get("noisy_candidate_filtered_count", 0) or 0),
            "normalization_changed_candidate_count": int(prof_acc.get("normalization_changed_candidate_count", 0) or 0),
            "early_stable_promoted_count": int(prof_acc.get("early_stable_promoted_count", 0) or 0),
            "early_stable_promoted_by_seat": prof_acc_dict.get("early_stable_promoted_by_seat", {}),
            "transition_candidate_reuse_count": int(prof_acc.get("transition_candidate_reuse_count", 0) or 0),
            "historical_candidate_reuse_count": int(prof_acc.get("historical_candidate_reuse_count", 0) or 0),
            "historical_candidate_reuse_by_seat": prof_acc_dict.get("historical_candidate_reuse_by_seat", {}),
            "transition_nick_missing_count": int(prof_acc.get("transition_nick_missing_count", 0) or 0),
            "transition_nick_missing_reduction": transition_nick_missing_reduction,
            "nick_missing_by_seat": prof_acc_dict.get("nick_missing_by_seat", {}),
            "coarse_scan_frames_count": int(prof_acc.get("coarse_scan_frames_count", 0) or 0),
            "coarse_scan_transition_frames_count": int(prof_acc.get("coarse_scan_transition_frames_count", 0) or 0),
            "coarse_scan_change_detected_count": int(prof_acc.get("coarse_scan_change_detected_count", 0) or 0),
            "coarse_scan_event_active_count": int(prof_acc.get("coarse_scan_event_active_count", 0) or 0),
            "coarse_scan_heavy_skipped_count": int(prof_acc.get("coarse_scan_heavy_skipped_count", 0) or 0),
            "stack_ocr_attempts": stack_ocr_attempts,
            "stack_ocr_attempts_by_seat": stack_attempts_by_seat,
            "stack_ocr_success": stack_ocr_success,
            "stack_ocr_success_rate": stack_ocr_success_rate,
            "stack_ocr_reused_cache": int(prof_acc.get("stack_ocr_reused_cache", 0) or 0),
            "stack_ocr_skipped_read_on_change": int(prof_acc.get("stack_ocr_skipped_read_on_change", 0) or 0),
            "stack_ocr_success_by_seat": stack_success_by_seat,
            "stack_cache_reuse_count": int(stack_cache_reuse_count),
            "stack_cache_reuse_by_seat": stack_cache_reuse_by_seat,
            "stack_history_reuse_count": int(stack_history_reuse_count),
            "stack_history_reuse_by_seat": stack_history_reuse_by_seat,
            "stack_smoothing_recovery_count": int(stack_smoothing_recovery_count),
            "stack_overlay_filtered_count": int(stack_overlay_filtered_count),
            "stack_overlay_filtered_by_seat": stack_overlay_filtered_by_seat,
            "stack_transition_missing_count": int(stack_transition_missing_count),
            "stack_transition_missing_by_seat": stack_transition_missing_by_seat,
            "stack_missing_by_seat": stack_missing_by_seat,
            "stack_missing_reason_counts": stack_missing_reason_counts,
            "stack_normalization_filtered_count": stack_normalization_filtered_count,
            "stack_plausibility_filtered_count": stack_plausibility_filtered_count,
            "stack_jump_filtered_count": stack_jump_filtered_count,
            "stack_no_retry_missing_count": stack_no_retry_missing_count,
            "stack_ocr_garbage_count": stack_ocr_garbage_count,
            "stack_good_candidate_filtered_count": stack_good_candidate_filtered_count,
            "stack_manual_recovery_attempts": stack_manual_recovery_attempts,
            "stack_manual_recovery_success": stack_manual_recovery_success,
            "stack_manual_recovery_success_by_seat": stack_manual_recovery_success_by_seat,
            "stack_promoted_count": int(stack_promoted_count),
            "stack_promoted_by_seat": stack_promoted_by_seat,
            "action_ocr_attempts": action_ocr_attempts,
            "action_ocr_success": action_ocr_success,
            "action_ocr_success_rate": action_ocr_success_rate,
            "action_ocr_reused_cache": int(prof_acc.get("action_ocr_reused_cache", 0) or 0),
            "action_ocr_skipped_read_on_change": int(prof_acc.get("action_ocr_skipped_read_on_change", 0) or 0),
            "action_ocr_success_by_seat": prof_acc_dict.get("action_ocr_success_by_seat", {}),
            "chat_ocr_attempts": chat_ocr_attempts,
            "chat_ocr_success": chat_ocr_success,
            "chat_ocr_success_rate": chat_ocr_success_rate,
            "chat_ocr_reused_cache": int(prof_acc.get("chat_ocr_reused_cache", 0) or 0),
            "chat_ocr_skipped_read_on_change": int(prof_acc.get("chat_ocr_skipped_read_on_change", 0) or 0),
            "chat_ocr_ms": round(float(chat_ocr_ms), 3),
            "chat_normalization_ms": round(float(chat_normalization_ms), 3),
            "chat_line_diffing_ms": round(float(chat_line_diffing_ms), 3),
            "chat_pattern_matching_ms": round(float(chat_pattern_matching_ms), 3),
            "chat_extraction_ms": round(float(chat_extraction_ms), 3),
            "chat_processing_total_ms": round(float(chat_processing_total_ms), 3),
            "chat_read_on_change_skipped_count": chat_read_on_change_skipped_count,
            "chat_cache_reuse_count": chat_cache_reuse_count,
            "chat_new_lines_count": chat_new_lines_count,
            "chat_first_seen_lines_count": chat_first_seen_lines_count,
            "chat_duplicate_lines_skipped_count": chat_duplicate_lines_skipped_count,
            "chat_parse_cache_reuse_count": chat_parse_cache_reuse_count,
            "chat_pattern_matched_count": chat_pattern_matched_count,
            "chat_pattern_unmatched_count": chat_pattern_unmatched_count,
            "matched_by_pattern_name": chat_pattern_name_acc,
            "chat_nick_matched_known_count": chat_nick_matched_known_count,
            "chat_nick_unresolved_count": chat_nick_unresolved_count,
            "chat_amount_extracted_count": chat_amount_extracted_count,
            "chat_street_extracted_count": chat_street_extracted_count,
            "chat_roster_event_count": chat_roster_event_count,
            "chat_win_event_count": chat_win_event_count,
            "chat_targeted_retry_attempts": chat_targeted_retry_attempts,
            "chat_targeted_retry_success": chat_targeted_retry_success,
            "chat_unmatched_reason_counts": chat_unmatched_reason_counts,
            "chat_unmatched_line_counter": chat_unmatched_line_counter,
            "chat_unmatched_line_samples": chat_unmatched_line_samples,
            "top_unmatched_pattern_groups": top_unmatched_pattern_groups,
            "chat_examples_matched": chat_examples_matched,
            "chat_examples_unmatched": chat_examples_unmatched,
            "chat_examples_unmatched_detailed": chat_examples_unmatched_detailed,
            "chat_examples_normalized_vs_raw": chat_examples_normalized_vs_raw,
            "chat_examples_unresolved_nick": chat_examples_unresolved_nick,
            "chat_examples_nick_matched_known": chat_examples_nick_matched_known,
            "chat_examples_bad_ocr": chat_examples_bad_ocr,
        },
        "transition_summary": {
            "transition_rows_total_all": int(len(transition_rows_all)),
            "transition_rows_total": int(len(transition_rows)),
            "transition_nick_missing": int(transition_nick_missing),
            "transition_nick_missing_smoothed": int(transition_nick_missing_smoothed),
            "overlay_action_filtered_to_missing_count": int(len(overlay_filtered_to_missing_rows)),
            "overlay_action_filtered_to_missing_rows": overlay_filtered_to_missing_rows,
            "smoothing_recovered_rows": transition_smoothing_recovered_rows,
            "by_seat": transition_by_seat,
            "transition_baseline_report": args.transition_baseline_report or None,
            "transition_baseline_nick_missing": transition_baseline_nick_missing,
            "transition_nick_missing_reduction": transition_nick_missing_reduction,
        },
        "temporal_smoothing": {
            "window": 2,
            "recovered_total": int(smoothing_recovered_total),
            "recovered_rows": smoothing_recovered_rows,
            "cold_start_focus_rows": smoothing_cold_start_rows,
        },
        "comparison_vs_baseline": comparison_vs_baseline,
        "regression_guard": regression_guard,
        "baseline_report": args.baseline_report if baseline_report_data is not None else None,
        "elapsed_sec_total": round(float(time.perf_counter() - started), 3),
        "keyframes_dir": args.keyframes_dir,
        "manual_roi_path": args.manual_roi_path,
        "manual_seat_roi_path": args.manual_seat_roi_path,
        "transition_patch_enabled": transition_patch_enabled,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "summary": report}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

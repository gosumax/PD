#!/usr/bin/env python
"""Narrow manual-ROI diagnostic for selected seats on stage4 classic nick route."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


def ensure_classic_only_runtime() -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"


def set_stage4_env(manual_roi_path: str, seat_no: int) -> None:
    os.environ["ENABLE_MANUAL_NICK_ROI_OVERRIDE"] = "1"
    os.environ["MANUAL_NICK_ROI_PATH"] = manual_roi_path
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
    os.environ["NICK_SEAT_ALLOWLIST"] = str(seat_no)


def parse_seat_list(raw: str) -> List[int]:
    out: List[int] = []
    for token in re.split(r"[,\s;]+", raw.strip()):
        if not token:
            continue
        seat_no = int(token)
        if seat_no <= 0:
            continue
        if seat_no not in out:
            out.append(seat_no)
    return out


def list_keyframes(keyframes_dir: Path, max_frames: int) -> List[Path]:
    frames = sorted(keyframes_dir.glob("key_*.png"))
    if max_frames > 0:
        return frames[:max_frames]
    return frames


def init_profile_acc() -> Dict[str, Any]:
    return {
        "frames_with_profile": 0,
        "ocr_calls_text": 0,
        "ocr_calls_default": 0,
        "default_mode_used": 0,
        "text_call_conditions": {},
        "default_call_conditions": {},
        "route_usefulness": {},
        "stable_promotion_attempts": 0,
        "stable_promotion_success": 0,
        "stable_promotion_block_reasons": {},
        "no_stable_retry_suppressed_count": 0,
        "repeated_same_candidate_count": 0,
        "repeated_same_candidate_promoted_count": 0,
        "overlay_block_detected_count": 0,
        "overlay_retry_deferred_count": 0,
        "false_all_caps_filtered_count": 0,
        "noisy_candidate_filtered_count": 0,
        "normalization_changed_candidate_count": 0,
    }


def merge_profile(acc: Dict[str, Any], prof: Dict[str, Any]) -> None:
    if not prof:
        return
    acc["frames_with_profile"] += 1
    acc["ocr_calls_text"] += int(prof.get("ocr_calls_text", 0) or 0)
    acc["ocr_calls_default"] += int(prof.get("ocr_calls_default", 0) or 0)
    acc["default_mode_used"] += int(prof.get("default_mode_used", 0) or 0)
    acc["stable_promotion_attempts"] += int(prof.get("stable_promotion_attempts", 0) or 0)
    acc["stable_promotion_success"] += int(prof.get("stable_promotion_success", 0) or 0)
    acc["no_stable_retry_suppressed_count"] += int(prof.get("no_stable_retry_suppressed_count", 0) or 0)
    acc["repeated_same_candidate_count"] += int(prof.get("repeated_same_candidate_count", 0) or 0)
    acc["repeated_same_candidate_promoted_count"] += int(prof.get("repeated_same_candidate_promoted_count", 0) or 0)
    acc["overlay_block_detected_count"] += int(prof.get("overlay_block_detected_count", 0) or 0)
    acc["overlay_retry_deferred_count"] += int(prof.get("overlay_retry_deferred_count", 0) or 0)
    acc["false_all_caps_filtered_count"] += int(prof.get("false_all_caps_filtered_count", 0) or 0)
    acc["noisy_candidate_filtered_count"] += int(prof.get("noisy_candidate_filtered_count", 0) or 0)
    acc["normalization_changed_candidate_count"] += int(prof.get("normalization_changed_candidate_count", 0) or 0)

    for bucket_name in ("text_call_conditions", "default_call_conditions"):
        src = prof.get(bucket_name) or {}
        dst = acc.get(bucket_name) or {}
        for k, v in src.items():
            dst[k] = int(dst.get(k, 0)) + int(v)
        acc[bucket_name] = dst
    src_block = prof.get("stable_promotion_block_reasons") or {}
    dst_block = acc.get("stable_promotion_block_reasons") or {}
    for k, v in src_block.items():
        dst_block[k] = int(dst_block.get(k, 0)) + int(v)
    acc["stable_promotion_block_reasons"] = dst_block

    src_ru = prof.get("route_usefulness") or {}
    dst_ru = acc.get("route_usefulness") or {}
    for route_name, slot in src_ru.items():
        dst = dst_ru.setdefault(
            route_name,
            {
                "calls": 0,
                "total_ms": 0.0,
                "winning_candidate_count": 0,
                "useless_call_count": 0,
                "repeated_confirmation_count": 0,
            },
        )
        dst["calls"] = int(dst.get("calls", 0)) + int(slot.get("calls", 0) or 0)
        dst["total_ms"] = float(dst.get("total_ms", 0.0)) + float(slot.get("total_ms", 0.0) or 0.0)
        dst["winning_candidate_count"] = int(dst.get("winning_candidate_count", 0)) + int(slot.get("winning_candidate_count", 0) or 0)
        dst["useless_call_count"] = int(dst.get("useless_call_count", 0)) + int(slot.get("useless_call_count", 0) or 0)
        dst["repeated_confirmation_count"] = int(dst.get("repeated_confirmation_count", 0)) + int(slot.get("repeated_confirmation_count", 0) or 0)
    acc["route_usefulness"] = dst_ru


def compute_geometry_metrics(crop: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    h, w = gray.shape[:2]
    border = max(1, min(2, h // 8, w // 8))
    bright = gray > 165
    edges = cv2.Canny(gray, 70, 150) > 0
    signal = bright | edges

    left = float(np.mean(signal[:, :border]))
    right = float(np.mean(signal[:, max(0, w - border):w]))
    top = float(np.mean(signal[:border, :]))
    bottom = float(np.mean(signal[max(0, h - border):h, :]))
    border_touch = max(left, right, top, bottom)

    ys, xs = np.where(signal)
    x_center = 0.5
    y_center = 0.5
    if len(xs) > 0:
        x_center = float(np.mean(xs) / max(1, (w - 1)))
        y_center = float(np.mean(ys) / max(1, (h - 1)))

    return {
        "std": float(np.std(gray)),
        "border_touch": border_touch,
        "x_center": x_center,
        "y_center": y_center,
    }


def draw_seat_overlay(
    parser: FrameParser,
    frame_path: Path,
    seat_no: int,
    out_path: Path,
) -> Optional[List[int]]:
    image = cv2.imread(str(frame_path))
    if image is None:
        return None
    zones = parser.roi_template.get_all_seat_zones(seat_no) if parser.roi_template else {}
    name_zone = zones.get("name")
    if name_zone is None:
        return None
    rect = parser._resolve_roi_rect(image, name_zone, anchor="content")  # type: ignore[attr-defined]
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(overlay, f"seat{seat_no}:name", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)
    return [int(x1), int(y1), int(x2), int(y2)]


def run_single_seat(
    seat_no: int,
    keyframes: List[Path],
    out_dir: Path,
    manual_roi_path: str,
) -> Dict[str, Any]:
    set_stage4_env(manual_roi_path=manual_roi_path, seat_no=seat_no)
    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False

    seat_dir = out_dir / f"seat{seat_no}"
    parser_debug_dir = seat_dir / "parser_debug"
    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=True,
        debug_output_dir=str(parser_debug_dir),
        use_ocr_stub=False,
        vision_settings=settings,
        manual_nick_roi_path=manual_roi_path,
        enable_manual_nick_roi_override=True,
    )

    profile_acc = init_profile_acc()
    per_frame_rows: List[Dict[str, Any]] = []
    geom_rows: List[Dict[str, Any]] = []
    elapsed_total = 0.0
    quality_counts = {
        "nick_missing": 0,
        "nick_present_noisy_or_unknown": 0,
        "nick_too_short": 0,
        "nick_all_caps_noise": 0,
    }

    crop_review_dir = seat_dir / "roi_review" / "crops"
    overlay_review_dir = seat_dir / "roi_review" / "overlays"
    crop_review_dir.mkdir(parents=True, exist_ok=True)
    overlay_review_dir.mkdir(parents=True, exist_ok=True)

    for idx, frame_path in enumerate(keyframes, 1):
        t0 = time.perf_counter()
        fr = parser.parse(str(frame_path), frame_index=idx)
        elapsed = time.perf_counter() - t0
        elapsed_total += elapsed
        prof = fr.parser_meta.nick_profile or {}
        merge_profile(profile_acc, prof)
        seat_info = next((s for s in fr.seats if int(getattr(s, "seat_no", 0) or 0) == seat_no), None)
        nick = str(getattr(seat_info, "nick", "") or "")
        if not nick:
            quality_counts["nick_missing"] += 1
        elif len(nick) <= 3:
            quality_counts["nick_too_short"] += 1
        elif bool(re.fullmatch(r"[A-Z]{4,}", nick)):
            quality_counts["nick_all_caps_noise"] += 1
        else:
            quality_counts["nick_present_noisy_or_unknown"] += 1

        frame_stem = frame_path.stem
        frame_hash = str(fr.parser_meta.image_hash or "")
        session_dir = parser_debug_dir / frame_hash
        crop_src = session_dir / "crops" / f"seat_{seat_no}_name.png"
        crop_dst = crop_review_dir / f"{frame_stem}_seat{seat_no}_name.png"
        if crop_src.exists():
            shutil.copy2(crop_src, crop_dst)
            crop_img = cv2.imread(str(crop_dst))
            if crop_img is not None and crop_img.size > 0:
                geom = compute_geometry_metrics(crop_img)
                geom_rows.append({"frame": frame_stem, **geom})

        overlay_path = overlay_review_dir / f"{frame_stem}_seat{seat_no}_overlay.png"
        rect = draw_seat_overlay(parser, frame_path, seat_no, overlay_path)

        per_frame_rows.append(
            {
                "frame": frame_stem,
                "frame_path": str(frame_path),
                "elapsed_sec": round(elapsed, 4),
                "image_hash": frame_hash,
                "profile": prof,
                "roi_rect": rect,
                "crop_path": str(crop_dst) if crop_dst.exists() else None,
                "overlay_path": str(overlay_path) if overlay_path.exists() else None,
            }
        )

    text_slot = (profile_acc.get("route_usefulness") or {}).get("text_mode", {})
    default_slot = (profile_acc.get("route_usefulness") or {}).get("default_mode", {})

    geom_total = len(geom_rows)
    border_touch_hits = sum(1 for g in geom_rows if float(g.get("border_touch", 0.0)) >= 0.18)
    low_contrast_hits = sum(1 for g in geom_rows if float(g.get("std", 0.0)) < 16.0)
    left_shift_hits = sum(1 for g in geom_rows if float(g.get("x_center", 0.5)) < 0.35)
    right_shift_hits = sum(1 for g in geom_rows if float(g.get("x_center", 0.5)) > 0.65)
    top_shift_hits = sum(1 for g in geom_rows if float(g.get("y_center", 0.5)) < 0.30)
    bottom_shift_hits = sum(1 for g in geom_rows if float(g.get("y_center", 0.5)) > 0.70)

    geometry_summary = {
        "frames_with_crop": geom_total,
        "border_touch_hits": border_touch_hits,
        "low_contrast_hits": low_contrast_hits,
        "left_shift_hits": left_shift_hits,
        "right_shift_hits": right_shift_hits,
        "top_shift_hits": top_shift_hits,
        "bottom_shift_hits": bottom_shift_hits,
        "avg_std": round(float(np.mean([g["std"] for g in geom_rows])) if geom_rows else 0.0, 3),
        "avg_border_touch": round(float(np.mean([g["border_touch"] for g in geom_rows])) if geom_rows else 0.0, 4),
    }
    geometry_issue_likely = bool(
        (geom_total > 0 and border_touch_hits / geom_total >= 0.25)
        or (geom_total > 0 and (left_shift_hits + right_shift_hits) / geom_total >= 0.30)
    )

    reason_counts: Dict[str, int] = {}
    for bucket_name in ("text_call_conditions", "default_call_conditions"):
        for k, v in (profile_acc.get(bucket_name) or {}).items():
            reason_counts[k] = int(reason_counts.get(k, 0)) + int(v)

    route_issue_likely = bool(
        not geometry_issue_likely
        and int(text_slot.get("calls", 0) or 0) > 0
        and int(reason_counts.get("no_stable", 0)) + int(reason_counts.get("was_unresolved", 0)) + int(reason_counts.get("stable_refresh", 0)) > 0
    )
    garbage_total = (
        int(quality_counts["nick_missing"])
        + int(quality_counts["nick_too_short"])
        + int(quality_counts["nick_all_caps_noise"])
    )

    return {
        "seat": f"seat{seat_no}",
        "seat_no": seat_no,
        "frames_parsed": len(keyframes),
        "wall_time_sec": round(elapsed_total, 3),
        "quality_summary": {
            **quality_counts,
            "garbage_total": int(garbage_total),
            "avg_elapsed_sec_per_frame": round(float(elapsed_total / len(keyframes)) if keyframes else 0.0, 4),
            "ocr_calls_count": int(profile_acc.get("ocr_calls_text", 0)) + int(profile_acc.get("ocr_calls_default", 0)),
            "text_mode_calls_count": int(text_slot.get("calls", 0) or 0),
            "overlay_block_detected_count": int(profile_acc.get("overlay_block_detected_count", 0) or 0),
            "overlay_retry_deferred_count": int(profile_acc.get("overlay_retry_deferred_count", 0) or 0),
            "false_all_caps_filtered_count": int(profile_acc.get("false_all_caps_filtered_count", 0) or 0),
            "noisy_candidate_filtered_count": int(profile_acc.get("noisy_candidate_filtered_count", 0) or 0),
            "normalization_changed_candidate_count": int(profile_acc.get("normalization_changed_candidate_count", 0) or 0),
        },
        "profile_summary": {
            "ocr_calls_text": int(profile_acc.get("ocr_calls_text", 0)),
            "ocr_calls_default": int(profile_acc.get("ocr_calls_default", 0)),
            "default_mode_used": int(profile_acc.get("default_mode_used", 0)),
            "stable_promotion_attempts": int(profile_acc.get("stable_promotion_attempts", 0)),
            "stable_promotion_success": int(profile_acc.get("stable_promotion_success", 0)),
            "stable_promotion_block_reasons": profile_acc.get("stable_promotion_block_reasons", {}),
            "no_stable_retry_suppressed_count": int(profile_acc.get("no_stable_retry_suppressed_count", 0)),
            "repeated_same_candidate_count": int(profile_acc.get("repeated_same_candidate_count", 0)),
            "repeated_same_candidate_promoted_count": int(profile_acc.get("repeated_same_candidate_promoted_count", 0)),
            "overlay_block_detected_count": int(profile_acc.get("overlay_block_detected_count", 0) or 0),
            "overlay_retry_deferred_count": int(profile_acc.get("overlay_retry_deferred_count", 0) or 0),
            "false_all_caps_filtered_count": int(profile_acc.get("false_all_caps_filtered_count", 0) or 0),
            "noisy_candidate_filtered_count": int(profile_acc.get("noisy_candidate_filtered_count", 0) or 0),
            "normalization_changed_candidate_count": int(profile_acc.get("normalization_changed_candidate_count", 0) or 0),
            "text_call_conditions": profile_acc.get("text_call_conditions", {}),
            "default_call_conditions": profile_acc.get("default_call_conditions", {}),
            "reason_counts_total": reason_counts,
            "route_usefulness": {
                "text_mode": {
                    "calls": int(text_slot.get("calls", 0) or 0),
                    "total_ms": round(float(text_slot.get("total_ms", 0.0) or 0.0), 3),
                    "winning_candidate_count": int(text_slot.get("winning_candidate_count", 0) or 0),
                    "useless_call_count": int(text_slot.get("useless_call_count", 0) or 0),
                    "repeated_confirmation_count": int(text_slot.get("repeated_confirmation_count", 0) or 0),
                },
                "default_mode": {
                    "calls": int(default_slot.get("calls", 0) or 0),
                    "total_ms": round(float(default_slot.get("total_ms", 0.0) or 0.0), 3),
                    "winning_candidate_count": int(default_slot.get("winning_candidate_count", 0) or 0),
                    "useless_call_count": int(default_slot.get("useless_call_count", 0) or 0),
                    "repeated_confirmation_count": int(default_slot.get("repeated_confirmation_count", 0) or 0),
                },
            },
        },
        "geometry_review": {
            **geometry_summary,
            "geometry_issue_likely": geometry_issue_likely,
            "review_dir": str(seat_dir / "roi_review"),
        },
        "root_cause_guess": "geometry_issue" if geometry_issue_likely else ("route_issue" if route_issue_likely else "mixed_or_unclear"),
        "frames": per_frame_rows,
    }


def load_stage4_baseline(path: Path, seats: List[int]) -> Dict[str, Any]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    fast = ((raw.get("modes") or {}).get("fast_optimized_stage4") or {}).get("nick_profile_summary") or {}
    text_calls = fast.get("text_calls_by_seat") or {}
    out: Dict[str, Any] = {}
    for seat in seats:
        out[f"seat{seat}"] = {"text_calls_by_seat": int(text_calls.get(str(seat), 0) or 0)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Narrow seat-only diagnostic on manual ROI stage4 route.")
    ap.add_argument(
        "--keyframes-dir",
        default="debug/manual_roi_perf_tuning/after/probe_full/2026-03-09 00-09-34/keyframes",
        help="Path to pre-extracted comparable keyframes.",
    )
    ap.add_argument("--out-dir", default="debug/manual_roi_narrow_diag", help="Output root.")
    ap.add_argument("--seats", default="1,4,7", help="Comma/space separated seat numbers.")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional keyframe cap.")
    ap.add_argument("--manual-roi-path", default="config/manual_nick_roi_8max_1920x1080.json")
    ap.add_argument("--baseline-stage4-report", default="debug/manual_roi_speed_stage4/comparison_report.json")
    args = ap.parse_args()

    ensure_classic_only_runtime()
    seats = parse_seat_list(args.seats)
    if not seats:
        raise ValueError("No seats specified")

    keyframes_dir = Path(args.keyframes_dir)
    if not keyframes_dir.exists():
        raise FileNotFoundError(f"Keyframes dir not found: {keyframes_dir}")
    keyframes = list_keyframes(keyframes_dir, max_frames=int(args.max_frames))
    if not keyframes:
        raise RuntimeError(f"No keyframes found in: {keyframes_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_ref = load_stage4_baseline(Path(args.baseline_stage4_report), seats=seats)

    started = time.time()
    seat_reports: Dict[str, Any] = {}
    for seat_no in seats:
        t0 = time.time()
        one = run_single_seat(
            seat_no=seat_no,
            keyframes=keyframes,
            out_dir=out_dir,
            manual_roi_path=args.manual_roi_path,
        )
        seat_reports[f"seat{seat_no}"] = one
        print(
            f"[narrow-diag] seat={seat_no} frames={one['frames_parsed']} "
            f"text_calls={one['profile_summary']['route_usefulness']['text_mode']['calls']} "
            f"default_calls={one['profile_summary']['route_usefulness']['default_mode']['calls']} "
            f"root={one['root_cause_guess']} wall={round(time.time() - t0, 2)}s"
        )

    compact_table: List[Dict[str, Any]] = []
    overall = {
        "frames_parsed_total": 0,
        "nick_missing": 0,
        "nick_present_noisy_or_unknown": 0,
        "nick_too_short": 0,
        "nick_all_caps_noise": 0,
        "garbage_total": 0,
        "ocr_calls_count": 0,
        "text_mode_calls_count": 0,
        "overlay_block_detected_count": 0,
        "overlay_retry_deferred_count": 0,
        "false_all_caps_filtered_count": 0,
        "noisy_candidate_filtered_count": 0,
        "normalization_changed_candidate_count": 0,
        "avg_elapsed_sec_per_frame": 0.0,
    }
    for seat_no in seats:
        key = f"seat{seat_no}"
        slot = seat_reports[key]
        text_slot = slot["profile_summary"]["route_usefulness"]["text_mode"]
        default_slot = slot["profile_summary"]["route_usefulness"]["default_mode"]
        qs = slot.get("quality_summary") or {}
        overall["frames_parsed_total"] += int(slot.get("frames_parsed", 0) or 0)
        for k in (
            "nick_missing",
            "nick_present_noisy_or_unknown",
            "nick_too_short",
            "nick_all_caps_noise",
            "garbage_total",
            "ocr_calls_count",
            "text_mode_calls_count",
            "overlay_block_detected_count",
            "overlay_retry_deferred_count",
            "false_all_caps_filtered_count",
            "noisy_candidate_filtered_count",
            "normalization_changed_candidate_count",
        ):
            overall[k] += int(qs.get(k, 0) or 0)
        overall["avg_elapsed_sec_per_frame"] += float(qs.get("avg_elapsed_sec_per_frame", 0.0) or 0.0)
        compact_table.append(
            {
                "seat": key,
                "text_calls": int(text_slot["calls"]),
                "default_calls": int(default_slot["calls"]),
                "total_time_ms": round(float(text_slot["total_ms"]) + float(default_slot["total_ms"]), 3),
                "root_cause_guess": slot["root_cause_guess"],
            }
        )
    if seats:
        overall["avg_elapsed_sec_per_frame"] = round(float(overall["avg_elapsed_sec_per_frame"]) / float(len(seats)), 4)

    report = {
        "run_type": "manual_roi_narrow_seat_diagnostic",
        "created_at_epoch": int(time.time()),
        "elapsed_sec": round(time.time() - started, 3),
        "manual_roi_path": args.manual_roi_path,
        "keyframes_dir": str(keyframes_dir),
        "keyframes_total": len(keyframes),
        "seats": seats,
        "baseline_stage4_reference": baseline_ref,
        "results_by_seat": seat_reports,
        "compact_table": compact_table,
        "overall_summary": overall,
    }

    out_path = out_dir / "narrow_diagnostic_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[narrow-diag] report={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Compare manual ROI classic nick modes: legacy vs fast-current vs fast-optimized."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


def force_classic_only_runtime() -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"


def extract_keyframes(video_path: Path, out_dir: Path, step_sec: float, max_frames: int = 0) -> List[str]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        fps = 25.0
    step_frames = max(1, int(round(step_sec * fps)))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    frame_idx = 0
    key_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step_frames == 0:
            fp = out_dir / f"key_{key_idx:04d}.png"
            cv2.imwrite(str(fp), frame)
            saved.append(str(fp))
            key_idx += 1
            if max_frames > 0 and len(saved) >= max_frames:
                break
        frame_idx += 1

    cap.release()
    return saved


def _set_mode_env(mode: str, save_raw_ocr: bool) -> None:
    os.environ["ENABLE_MANUAL_NICK_ROI_OVERRIDE"] = "1"
    os.environ["ENABLE_NICK_LATENCY_PROFILE"] = "1"
    os.environ["SAVE_NICK_DEBUG_RAW_OCR"] = "1" if save_raw_ocr else "0"

    if mode == "legacy":
        os.environ["NICK_ROUTE_MODE"] = "legacy"
        os.environ["ENABLE_NICK_FAST_PATH"] = "0"
        os.environ["ENABLE_NICK_TEMPORAL_CACHE"] = "0"
        os.environ["ENABLE_NICK_UNRESOLVED_ONLY_RETRY"] = "0"
        os.environ["ENABLE_NICK_OCCLUSION_GATE"] = "0"
        os.environ["ENABLE_NICK_STABLE_SKIP"] = "0"
        os.environ["ENABLE_NICK_STRICT_HEAVY_GATES"] = "0"
        return

    os.environ["NICK_ROUTE_MODE"] = "fast"
    os.environ["ENABLE_NICK_FAST_PATH"] = "1"
    if mode == "fast_current":
        os.environ["ENABLE_NICK_TEMPORAL_CACHE"] = "0"
        os.environ["ENABLE_NICK_UNRESOLVED_ONLY_RETRY"] = "0"
        os.environ["ENABLE_NICK_OCCLUSION_GATE"] = "0"
        os.environ["ENABLE_NICK_STABLE_SKIP"] = "0"
        os.environ["ENABLE_NICK_STRICT_HEAVY_GATES"] = "0"
        return

    # stage2+ modes
    os.environ["ENABLE_NICK_TEMPORAL_CACHE"] = "1"
    os.environ["ENABLE_NICK_UNRESOLVED_ONLY_RETRY"] = "1"
    os.environ["ENABLE_NICK_OCCLUSION_GATE"] = "1"
    os.environ["ENABLE_NICK_STABLE_SKIP"] = "1"
    if mode == "fast_optimized_next":
        os.environ["ENABLE_NICK_STRICT_HEAVY_GATES"] = "0"
        return

    # fast_optimized_stage3
    os.environ["ENABLE_NICK_STRICT_HEAVY_GATES"] = "1"
    os.environ["NICK_HEAVY_STRONG_CANDIDATE_SCORE"] = "0.66"
    os.environ["NICK_ORIGINAL_SOURCE_TRIGGER_SCORE"] = "0.37"
    os.environ["NICK_DEFAULT_MODE_CONF_TRIGGER"] = "0.62"
    os.environ["ENABLE_NICK_TEXT_STRICT_GATES"] = "0"
    if mode == "fast_optimized_stage4":
        os.environ["ENABLE_NICK_TEXT_STRICT_GATES"] = "1"
        os.environ["NICK_STABLE_CONFIRM_MAX_DELTA"] = "0.056"
        os.environ["NICK_DEFAULT_RETRY_COOLDOWN"] = "4"
        os.environ["NICK_DEFAULT_RETRY_SIGNAL_DELTA"] = "0.022"
        os.environ["NICK_TEXT_RETRY_COOLDOWN"] = "2"
        os.environ["NICK_TEXT_RETRY_SIGNAL_DELTA"] = "0.012"
        return


def _merge_profile(acc: Dict[str, Any], p: Dict[str, Any]) -> None:
    if not p:
        return
    acc["frames_with_profile"] += 1
    for k in (
        "seats_total",
        "seats_with_name_crop",
        "quality_gate_skips",
        "early_exit_accepts",
        "ocr_calls_text",
        "ocr_calls_default",
        "sources_tried",
        "default_mode_used",
        "accepted_count",
        "seats_reused_from_cache",
        "seats_skipped_stable_cache",
        "seats_skipped_unresolved_only",
        "seats_skipped_occlusion",
        "unresolved_seats_prev",
        "unresolved_seats_curr",
        "cache_resets",
    ):
        acc[k] += int(p.get(k, 0) or 0)
    for k in ("preprocess_ms", "ocr_ms", "postfilter_ms", "nick_total_ms"):
        acc[k] += float(p.get(k, 0.0) or 0.0)

    for n, v in (p.get("quality_counts") or {}).items():
        acc["quality_counts"][n] = int(acc["quality_counts"].get(n, 0)) + int(v)
    for n, v in (p.get("seat_cost_ms") or {}).items():
        key = str(n)
        acc["seat_cost_ms"][key] = float(acc["seat_cost_ms"].get(key, 0.0)) + float(v)
    for n, v in (p.get("heavy_branch_calls") or {}).items():
        acc["heavy_branch_calls"][n] = int(acc["heavy_branch_calls"].get(n, 0)) + int(v)
    for n, v in (p.get("heavy_branch_ms") or {}).items():
        acc["heavy_branch_ms"][n] = float(acc["heavy_branch_ms"].get(n, 0.0)) + float(v)
    for n, v in (p.get("ocr_calls_saved_estimate") or {}).items():
        acc["ocr_calls_saved_estimate"][n] = int(acc["ocr_calls_saved_estimate"].get(n, 0)) + int(v)
    for n, v in (p.get("seat_status_counts") or {}).items():
        acc["seat_status_counts"][n] = int(acc["seat_status_counts"].get(n, 0)) + int(v)
    for n, v in (p.get("text_call_conditions") or {}).items():
        acc["text_call_conditions"][n] = int(acc["text_call_conditions"].get(n, 0)) + int(v)
    for n, v in (p.get("default_call_conditions") or {}).items():
        acc["default_call_conditions"][n] = int(acc["default_call_conditions"].get(n, 0)) + int(v)
    for n, v in (p.get("text_calls_by_seat") or {}).items():
        acc["text_calls_by_seat"][str(n)] = int(acc["text_calls_by_seat"].get(str(n), 0)) + int(v)
    for n, v in (p.get("route_usefulness") or {}).items():
        slot = acc["route_usefulness"].setdefault(
            n,
            {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0, "useless_call_count": 0, "repeated_confirmation_count": 0},
        )
        slot["calls"] = int(slot.get("calls", 0)) + int(v.get("calls", 0) or 0)
        slot["total_ms"] = float(slot.get("total_ms", 0.0)) + float(v.get("total_ms", 0.0) or 0.0)
        slot["winning_candidate_count"] = int(slot.get("winning_candidate_count", 0)) + int(v.get("winning_candidate_count", 0) or 0)
        slot["useless_call_count"] = int(slot.get("useless_call_count", 0)) + int(v.get("useless_call_count", 0) or 0)
        slot["repeated_confirmation_count"] = int(slot.get("repeated_confirmation_count", 0)) + int(v.get("repeated_confirmation_count", 0) or 0)


def _count_raw_ocr_artifacts(root_dir: Path) -> int:
    if not root_dir.exists():
        return 0
    return sum(1 for _ in root_dir.rglob("*_raw.txt"))


def _run_mode(
    mode: str,
    keyframes: List[str],
    out_dir: Path,
    debug_artifacts: bool,
    save_raw_ocr: bool,
) -> Dict[str, Any]:
    _set_mode_env(mode, save_raw_ocr=save_raw_ocr)

    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False

    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=debug_artifacts,
        debug_output_dir=str(out_dir / "parser_debug"),
        use_ocr_stub=False,
        vision_settings=settings,
    )

    elapsed: List[float] = []
    nick_clusters = Counter()
    unresolved_per_frame: List[int] = []
    frames_rows: List[Dict[str, Any]] = []

    nick_profile_sum: Dict[str, Any] = {
        "frames_with_profile": 0,
        "seats_total": 0,
        "seats_with_name_crop": 0,
        "quality_gate_skips": 0,
        "early_exit_accepts": 0,
        "ocr_calls_text": 0,
        "ocr_calls_default": 0,
        "sources_tried": 0,
        "default_mode_used": 0,
        "accepted_count": 0,
        "seats_reused_from_cache": 0,
        "seats_skipped_stable_cache": 0,
        "seats_skipped_unresolved_only": 0,
        "seats_skipped_occlusion": 0,
        "unresolved_seats_prev": 0,
        "unresolved_seats_curr": 0,
        "cache_resets": 0,
        "preprocess_ms": 0.0,
        "ocr_ms": 0.0,
        "postfilter_ms": 0.0,
        "nick_total_ms": 0.0,
        "quality_counts": {},
        "seat_cost_ms": {},
        "heavy_branch_calls": {},
        "heavy_branch_ms": {},
        "ocr_calls_saved_estimate": {},
        "text_call_conditions": {},
        "default_call_conditions": {},
        "text_calls_by_seat": {},
        "seat_status_counts": {},
        "route_usefulness": {},
    }

    for i, fp in enumerate(keyframes, 1):
        t0 = time.time()
        fr = parser.parse(fp, frame_index=i)
        dt = time.time() - t0
        elapsed.append(dt)

        prof = fr.parser_meta.nick_profile or {}
        _merge_profile(nick_profile_sum, prof)
        unresolved_per_frame.append(int(prof.get("unresolved_seats_curr", 0) or 0))

        for seat in fr.seats:
            nick = seat.nick
            if nick is None:
                nick_clusters["nick_missing"] += 1
            elif len(nick) <= 3:
                nick_clusters["nick_too_short"] += 1
            elif bool(re.fullmatch(r"[A-Z]{4,}", nick or "")):
                nick_clusters["nick_all_caps_noise"] += 1
            else:
                nick_clusters["nick_present_noisy_or_unknown"] += 1

        frames_rows.append(
            {
                "frame_path": fp,
                "elapsed_sec": round(dt, 4),
                "seats_detected": len([s for s in fr.seats if s.seat_active]),
                "unresolved_seats": int(prof.get("unresolved_seats_curr", 0) or 0),
            }
        )

    ocr_calls_total = int(nick_profile_sum["ocr_calls_text"]) + int(nick_profile_sum["ocr_calls_default"])
    raw_artifacts = _count_raw_ocr_artifacts(out_dir / "parser_debug") if (debug_artifacts and save_raw_ocr) else 0
    garbage_total = (
        int(nick_clusters.get("nick_missing", 0))
        + int(nick_clusters.get("nick_too_short", 0))
        + int(nick_clusters.get("nick_all_caps_noise", 0))
    )

    summary = {
        "mode": mode,
        "frames_parsed": len(keyframes),
        "avg_elapsed_sec_per_frame": round(sum(elapsed) / len(elapsed), 4) if elapsed else 0.0,
        "nick_missing": int(nick_clusters.get("nick_missing", 0)),
        "nick_present_noisy_or_unknown": int(nick_clusters.get("nick_present_noisy_or_unknown", 0)),
        "nick_too_short": int(nick_clusters.get("nick_too_short", 0)),
        "nick_all_caps_noise": int(nick_clusters.get("nick_all_caps_noise", 0)),
        "garbage_total": int(garbage_total),
        "ocr_calls_count": int(ocr_calls_total),
        "raw_ocr_artifact_count": int(raw_artifacts),
        "unresolved_seats_total": int(sum(unresolved_per_frame)),
        "avg_unresolved_seats_per_frame": round(sum(unresolved_per_frame) / len(unresolved_per_frame), 4) if unresolved_per_frame else 0.0,
        "nick_profile_summary": {
            **{k: nick_profile_sum[k] for k in (
                "frames_with_profile",
                "seats_total",
                "seats_with_name_crop",
                "quality_gate_skips",
                "early_exit_accepts",
                "ocr_calls_text",
                "ocr_calls_default",
                "sources_tried",
                "default_mode_used",
                "accepted_count",
                "seats_reused_from_cache",
                "seats_skipped_stable_cache",
                "seats_skipped_unresolved_only",
                "seats_skipped_occlusion",
                "unresolved_seats_prev",
                "unresolved_seats_curr",
                "cache_resets",
            )},
            "preprocess_ms": round(float(nick_profile_sum["preprocess_ms"]), 3),
            "ocr_ms": round(float(nick_profile_sum["ocr_ms"]), 3),
            "postfilter_ms": round(float(nick_profile_sum["postfilter_ms"]), 3),
            "nick_total_ms": round(float(nick_profile_sum["nick_total_ms"]), 3),
            "quality_counts": nick_profile_sum["quality_counts"],
            "seat_cost_ms": {k: round(float(v), 3) for k, v in nick_profile_sum["seat_cost_ms"].items()},
            "heavy_branch_calls": nick_profile_sum["heavy_branch_calls"],
            "heavy_branch_ms": {k: round(float(v), 3) for k, v in nick_profile_sum["heavy_branch_ms"].items()},
            "ocr_calls_saved_estimate": nick_profile_sum["ocr_calls_saved_estimate"],
            "text_call_conditions": nick_profile_sum["text_call_conditions"],
            "default_call_conditions": nick_profile_sum["default_call_conditions"],
            "text_calls_by_seat": nick_profile_sum["text_calls_by_seat"],
            "seat_status_counts": nick_profile_sum["seat_status_counts"],
            "route_usefulness": {
                k: {
                    "calls": int(v.get("calls", 0)),
                    "total_ms": round(float(v.get("total_ms", 0.0)), 3),
                    "winning_candidate_count": int(v.get("winning_candidate_count", 0)),
                    "useless_call_count": int(v.get("useless_call_count", 0)),
                    "repeated_confirmation_count": int(v.get("repeated_confirmation_count", 0)),
                }
                for k, v in nick_profile_sum["route_usefulness"].items()
            },
        },
        "frames": frames_rows,
    }
    return summary


def _delta(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "avg_elapsed_sec_per_frame": round(float(b["avg_elapsed_sec_per_frame"]) - float(a["avg_elapsed_sec_per_frame"]), 4),
        "ocr_calls_count": int(b["ocr_calls_count"]) - int(a["ocr_calls_count"]),
        "nick_missing": int(b["nick_missing"]) - int(a["nick_missing"]),
        "nick_too_short": int(b["nick_too_short"]) - int(a["nick_too_short"]),
        "nick_all_caps_noise": int(b["nick_all_caps_noise"]) - int(a["nick_all_caps_noise"]),
        "garbage_total": int(b["garbage_total"]) - int(a["garbage_total"]),
        "unresolved_seats_total": int(b["unresolved_seats_total"]) - int(a["unresolved_seats_total"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-2 speed comparison on manual ROI classic nick path.")
    ap.add_argument("--video", default="samples/videos/2026-03-09 00-09-34.mkv")
    ap.add_argument("--out-dir", default="debug/manual_roi_speed_stage2")
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=0, help="0 means all extracted keyframes.")
    ap.add_argument("--debug-artifacts", action="store_true", help="Save parser debug artifacts for each mode.")
    ap.add_argument("--save-raw-ocr", action="store_true", help="Save raw OCR txt artifacts when debug mode is on.")
    args = ap.parse_args()

    force_classic_only_runtime()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    key_dir = out_root / "keyframes"
    keyframes = extract_keyframes(video_path, key_dir, args.step_sec, max_frames=args.max_frames)

    modes = ["legacy", "fast_current", "fast_optimized_next", "fast_optimized_stage3", "fast_optimized_stage4"]
    reports: Dict[str, Any] = {}
    for mode in modes:
        mode_dir = out_root / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        mode_report = _run_mode(
            mode=mode,
            keyframes=keyframes,
            out_dir=mode_dir,
            debug_artifacts=bool(args.debug_artifacts),
            save_raw_ocr=bool(args.save_raw_ocr),
        )
        mode_report["wall_time_sec"] = round(time.time() - t0, 3)
        reports[mode] = mode_report
        print(
            f"[stage2-compare] mode={mode} frames={mode_report['frames_parsed']} "
            f"avg_elapsed={mode_report['avg_elapsed_sec_per_frame']}s "
            f"ocr_calls={mode_report['ocr_calls_count']} garbage={mode_report['garbage_total']}"
        )

    fast_current = reports["fast_current"]
    fast_opt = reports["fast_optimized_next"]
    fast_stage3 = reports["fast_optimized_stage3"]
    fast_stage4 = reports["fast_optimized_stage4"]
    quality_loss_vs_fast_current = any(
        int(fast_opt[k]) > int(fast_current[k])
        for k in ("nick_missing", "nick_too_short", "nick_all_caps_noise", "garbage_total")
    )
    quality_loss_stage3_vs_fast_opt = any(
        int(fast_stage3[k]) > int(fast_opt[k])
        for k in ("nick_missing", "nick_too_short", "nick_all_caps_noise", "garbage_total")
    )
    quality_loss_stage4_vs_stage3 = any(
        int(fast_stage4[k]) > int(fast_stage3[k])
        for k in ("nick_missing", "nick_too_short", "nick_all_caps_noise", "garbage_total")
    )

    final_report = {
        "video_path": str(video_path),
        "manual_roi_override": True,
        "keyframes_total": len(keyframes),
        "step_sec": args.step_sec,
        "max_frames": int(args.max_frames),
        "debug_artifacts": bool(args.debug_artifacts),
        "save_raw_ocr": bool(args.save_raw_ocr),
        "modes": reports,
        "delta": {
            "legacy_to_fast_current": _delta(reports["legacy"], reports["fast_current"]),
            "fast_current_to_fast_optimized_next": _delta(reports["fast_current"], reports["fast_optimized_next"]),
            "fast_optimized_next_to_stage3": _delta(reports["fast_optimized_next"], reports["fast_optimized_stage3"]),
            "fast_optimized_stage3_to_stage4": _delta(reports["fast_optimized_stage3"], reports["fast_optimized_stage4"]),
        },
        "quality_guard": {
            "baseline_mode": "fast_optimized_stage3",
            "quality_loss_vs_fast_current": bool(quality_loss_vs_fast_current),
            "quality_loss_stage3_vs_fast_optimized_next": bool(quality_loss_stage3_vs_fast_opt),
            "quality_loss_stage4_vs_stage3": bool(quality_loss_stage4_vs_stage3),
        },
    }

    out_path = out_root / "comparison_report.json"
    out_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage2-compare] report={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

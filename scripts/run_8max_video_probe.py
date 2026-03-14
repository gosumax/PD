#!/usr/bin/env python
"""8-max only video probe: ingest -> keyframes -> frame parser -> debug/report."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


DEFAULT_MANUAL_NICK_ROI_PATH = "config/manual_roi_8max_1920x1080.json"
DEFAULT_MANUAL_SEAT_ROI_PATH = "config/manual_roi_8max_1920x1080.json"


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


def ensure_classic_only_runtime(manual_roi_path: str, manual_seat_roi_path: str, *, idle_light_mode: bool) -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"
    os.environ["ENABLE_MANUAL_NICK_ROI_OVERRIDE"] = "1"
    os.environ["MANUAL_NICK_ROI_PATH"] = str(manual_roi_path)
    os.environ["ENABLE_MANUAL_SEAT_ROI_OVERRIDE"] = "1"
    os.environ["MANUAL_SEAT_ROI_PATH"] = str(manual_seat_roi_path)
    os.environ["REQUIRE_UNIFIED_MANUAL_ROI_1920"] = "1"
    os.environ["ENABLE_CHAT_READ_ON_CHANGE"] = "1"
    os.environ["CHAT_CHANGE_DELTA_CLASSIC"] = "0.014"
    os.environ["CHAT_FORCE_INTERVAL_CLASSIC"] = "3"
    os.environ["CHAT_COLD_START_FRAMES"] = "2"
    os.environ["CHAT_TRANSITION_WINDOW"] = "2"
    os.environ["CHAT_TARGETED_RETRY_COOLDOWN"] = "2"
    os.environ["ENABLE_NICK_TRANSITION_PATCH"] = "1"
    os.environ["ENABLE_NICK_TRANSITION_COARSE_SCAN"] = "1" if idle_light_mode else "0"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"


def extract_keyframes(video_path: Path, out_dir: Path, step_sec: float, max_frames: int = 0) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0.0:
        fps = 25.0
    duration_sec = total_frames / fps if total_frames > 0 else 0.0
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
    return {
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 3),
        "step_sec": step_sec,
        "step_frames": step_frames,
        "max_frames": int(max_frames),
        "saved_keyframes": len(saved),
        "keyframe_paths": saved,
    }


def parse_keyframes(
    keyframes: List[str],
    debug_dir: Path,
    debug_artifacts: bool,
    profile_nick: bool,
    roi_evidence_dir: Path | None = None,
    *,
    manual_roi_path: str,
    manual_seat_roi_path: str,
) -> Dict[str, Any]:
    if profile_nick:
        os.environ["ENABLE_NICK_LATENCY_PROFILE"] = "1"
    else:
        os.environ["ENABLE_NICK_LATENCY_PROFILE"] = "0"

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
        debug_output_dir=str(debug_dir),
        use_ocr_stub=False,
        vision_settings=settings,
        manual_nick_roi_path=manual_roi_path,
        enable_manual_nick_roi_override=True,
        manual_seat_roi_path=manual_seat_roi_path,
        enable_manual_seat_roi_override=True,
    )

    rows: List[Dict[str, Any]] = []
    nick_sum: Dict[str, Any] = {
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
        "coarse_scan_frames_count": 0,
        "coarse_scan_change_detected_count": 0,
        "coarse_scan_event_active_count": 0,
        "coarse_scan_heavy_skipped_count": 0,
        "idle_light_mode_frames_count": 0,
        "idle_wake_by_chat_count": 0,
        "idle_wake_by_timer_count": 0,
        "idle_wake_by_roi_count": 0,
        "chat_pattern_matched_count": 0,
        "chat_pattern_unmatched_count": 0,
        "chat_new_lines_count": 0,
        "chat_first_seen_lines_count": 0,
        "manual_roi_warning_count": 0,
        "preprocess_ms": 0.0,
        "ocr_ms": 0.0,
        "postfilter_ms": 0.0,
        "nick_total_ms": 0.0,
        "quality_counts": {},
        "seat_cost_ms": {},
    }
    chat_roi_source_counts: Dict[str, int] = {}
    chat_roi_warning_counts: Dict[str, int] = {}
    chat_roi_effective_mapping: Dict[str, Any] = {}
    manual_roi_source_counts: Dict[str, int] = {}
    manual_roi_warning_counts: Dict[str, int] = {}
    manual_roi_effective_mapping: Dict[str, Any] = {}
    chat_overlay_crop_match_count = 0
    chat_overlay_crop_mismatch_count = 0
    roi_evidence_manifest: List[Dict[str, Any]] = []

    def merge_nick_profile(p: Dict[str, Any]) -> None:
        if not p:
            return
        nick_sum["frames_with_profile"] += 1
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
            "coarse_scan_frames_count",
            "coarse_scan_change_detected_count",
            "coarse_scan_event_active_count",
            "coarse_scan_heavy_skipped_count",
            "idle_light_mode_frames_count",
            "idle_wake_by_chat_count",
            "idle_wake_by_timer_count",
            "idle_wake_by_roi_count",
            "chat_pattern_matched_count",
            "chat_pattern_unmatched_count",
            "chat_new_lines_count",
            "chat_first_seen_lines_count",
            "manual_roi_warning_count",
        ):
            nick_sum[k] += int(p.get(k, 0) or 0)
        for k in ("preprocess_ms", "ocr_ms", "postfilter_ms", "nick_total_ms"):
            nick_sum[k] += float(p.get(k, 0.0) or 0.0)
        q = p.get("quality_counts") or {}
        for name, val in q.items():
            nick_sum["quality_counts"][name] = int(nick_sum["quality_counts"].get(name, 0)) + int(val)
        seat_cost = p.get("seat_cost_ms") or {}
        for seat_no, ms in seat_cost.items():
            key = str(seat_no)
            nick_sum["seat_cost_ms"][key] = float(nick_sum["seat_cost_ms"].get(key, 0.0)) + float(ms)

    for i, fp in enumerate(keyframes, 1):
        t0 = time.time()
        fr = parser.parse(fp, frame_index=i)
        elapsed = time.time() - t0
        nick_profile = fr.parser_meta.nick_profile or {}
        chat_roi_debug = dict(fr.parser_meta.chat_roi_debug or {})
        manual_roi_debug = dict(fr.parser_meta.manual_roi_debug or {})
        parser_warnings = list(fr.parser_meta.warnings or [])
        source_sig = "|".join(
            [
                str(chat_roi_debug.get("source_type") or "unknown"),
                str(chat_roi_debug.get("source_file") or ""),
                str(chat_roi_debug.get("source_key") or ""),
            ]
        )
        chat_roi_source_counts[source_sig] = int(chat_roi_source_counts.get(source_sig, 0)) + 1
        if source_sig not in chat_roi_effective_mapping:
            chat_roi_effective_mapping[source_sig] = {
                "source_type": str(chat_roi_debug.get("source_type") or ""),
                "source_scope": str(chat_roi_debug.get("source_scope") or ""),
                "source_file": str(chat_roi_debug.get("source_file") or ""),
                "source_key": str(chat_roi_debug.get("source_key") or ""),
                "zone_name": str(chat_roi_debug.get("zone_name") or ""),
                "coordinates": dict(chat_roi_debug.get("coordinates") or {}),
                "crop_size": dict(chat_roi_debug.get("crop_size") or {}),
                "warnings": list(chat_roi_debug.get("warnings") or []),
            }
        chat_coords = dict(chat_roi_debug.get("coordinates") or {})
        chat_crop_size = dict(chat_roi_debug.get("crop_size") or {})
        coords_w = int(chat_coords.get("w", 0) or 0)
        coords_h = int(chat_coords.get("h", 0) or 0)
        crop_w = int(chat_crop_size.get("w", 0) or 0)
        crop_h = int(chat_crop_size.get("h", 0) or 0)
        if coords_w > 0 and coords_h > 0 and crop_w > 0 and crop_h > 0:
            if coords_w == crop_w and coords_h == crop_h:
                chat_overlay_crop_match_count += 1
            else:
                chat_overlay_crop_mismatch_count += 1

        manual_sig = "|".join(
            [
                str(manual_roi_debug.get("source_file") or ""),
                str(manual_roi_debug.get("source_scope") or ""),
                str(bool(manual_roi_debug.get("unified_source_used"))),
            ]
        )
        manual_roi_source_counts[manual_sig] = int(manual_roi_source_counts.get(manual_sig, 0)) + 1
        if manual_sig not in manual_roi_effective_mapping:
            manual_roi_effective_mapping[manual_sig] = {
                "source_file": str(manual_roi_debug.get("source_file") or ""),
                "source_scope": str(manual_roi_debug.get("source_scope") or ""),
                "unified_source_used": bool(manual_roi_debug.get("unified_source_used")),
                "nick_applied": bool(manual_roi_debug.get("nick_applied")),
                "seat_applied": bool(manual_roi_debug.get("seat_applied")),
                "chat_applied": bool(manual_roi_debug.get("chat_applied")),
                "global_applied": bool(manual_roi_debug.get("global_applied")),
                "warnings": list(manual_roi_debug.get("warnings") or []),
            }
        for w in parser_warnings:
            key = str(w or "").strip()
            if not key:
                continue
            chat_roi_warning_counts[key] = int(chat_roi_warning_counts.get(key, 0)) + 1
        for w in list(manual_roi_debug.get("warnings") or []):
            key = str(w or "").strip()
            if key:
                manual_roi_warning_counts[key] = int(manual_roi_warning_counts.get(key, 0)) + 1

        if roi_evidence_dir is not None:
            frame_evidence = parser.export_problem_roi_artifacts(
                image_path=str(fp),
                frame_name=Path(fp).name,
                output_dir=str(roi_evidence_dir),
            )
            roi_evidence_manifest.append(
                {
                    "frame_path": str(fp),
                    "artifacts_count": int(len(frame_evidence)),
                    "artifacts": frame_evidence,
                }
            )
        merge_nick_profile(nick_profile)
        rows.append(
            {
                "frame_path": fp,
                "elapsed_sec": round(elapsed, 3),
                "layout_code": fr.table_context.layout_code,
                "table_size_max": fr.table_context.table_size_max,
                "players_left": fr.tournament_context.players_left,
                "pot_bb": fr.table_context.pot_bb,
                "pot_chips": fr.table_context.pot_chips,
                "chat_events": len(fr.table_context.chat_events or []),
                "seats_detected": len([s for s in fr.seats if s.seat_active]),
                "vision_calls": (fr.parser_meta.vision_stats or {}).get("total_calls", 0),
                "nick_profile": nick_profile,
                "chat_roi_debug": chat_roi_debug,
                "manual_roi_debug": manual_roi_debug,
                "parser_warnings": parser_warnings,
            }
        )
        print(
            f"[8max-video] frame {i}/{len(keyframes)} "
            f"elapsed={round(elapsed,3)}s seats={rows[-1]['seats_detected']} "
            f"vision_calls={rows[-1]['vision_calls']}"
        )

    summary = {
        "frames_parsed": len(rows),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in rows) / len(rows), 3) if rows else 0.0,
        "avg_seats_detected": round(sum(r["seats_detected"] for r in rows) / len(rows), 2) if rows else 0.0,
        "total_chat_events": sum(r["chat_events"] for r in rows),
        "total_vision_calls": sum(r["vision_calls"] for r in rows),
        "classic_only_runtime": True,
        "manual_roi_path": str(manual_roi_path),
        "manual_seat_roi_path": str(manual_seat_roi_path),
        "debug_artifacts": bool(debug_artifacts),
        "nick_profile_enabled": bool(profile_nick),
        "idle_light_mode_enabled": str(os.getenv("ENABLE_NICK_TRANSITION_COARSE_SCAN", "1")).strip().lower() in ("1", "true", "yes", "on"),
        "chat_roi_source_counts": dict(chat_roi_source_counts),
        "chat_roi_warning_counts": dict(chat_roi_warning_counts),
        "chat_roi_effective_mapping": dict(chat_roi_effective_mapping),
        "chat_overlay_crop_match_count": int(chat_overlay_crop_match_count),
        "chat_overlay_crop_mismatch_count": int(chat_overlay_crop_mismatch_count),
        "manual_roi_source_counts": dict(manual_roi_source_counts),
        "manual_roi_warning_counts": dict(manual_roi_warning_counts),
        "manual_roi_effective_mapping": dict(manual_roi_effective_mapping),
        "nick_profile_summary": {
            **{
                k: nick_sum[k]
                for k in (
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
                    "coarse_scan_frames_count",
                    "coarse_scan_change_detected_count",
                    "coarse_scan_event_active_count",
                    "coarse_scan_heavy_skipped_count",
                    "idle_light_mode_frames_count",
                    "idle_wake_by_chat_count",
                    "idle_wake_by_timer_count",
                    "idle_wake_by_roi_count",
                    "chat_pattern_matched_count",
                    "chat_pattern_unmatched_count",
                    "chat_new_lines_count",
                    "chat_first_seen_lines_count",
                    "manual_roi_warning_count",
                )
            },
            "preprocess_ms": round(float(nick_sum["preprocess_ms"]), 3),
            "ocr_ms": round(float(nick_sum["ocr_ms"]), 3),
            "postfilter_ms": round(float(nick_sum["postfilter_ms"]), 3),
            "nick_total_ms": round(float(nick_sum["nick_total_ms"]), 3),
            "quality_counts": nick_sum["quality_counts"],
            "seat_cost_ms": {k: round(float(v), 3) for k, v in nick_sum["seat_cost_ms"].items()},
        },
    }
    out = {"summary": summary, "frames": rows}
    if roi_evidence_dir is not None:
        out["roi_evidence"] = {
            "path": str(roi_evidence_dir),
            "frames": roi_evidence_manifest,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 8-max only video probe.")
    ap.add_argument("--video", required=True, help="Path to input video file.")
    ap.add_argument("--out-dir", default="debug/video_probe_8max", help="Output root directory.")
    ap.add_argument("--step-sec", type=float, default=2.0, help="Keyframe extraction interval in seconds.")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional max number of keyframes (0 = all).")
    ap.add_argument("--debug-artifacts", action="store_true", help="Enable per-frame debug crops/raw OCR output.")
    ap.add_argument("--profile-nick", action="store_true", help="Enable nick latency profiling in parser.")
    ap.add_argument("--roi-evidence", action="store_true", help="Export per-frame problem ROI artifacts (chat/global/seat).")
    ap.add_argument("--idle-light-mode", choices=["on", "off"], default="on", help="Enable coarse idle/light-mode optimization.")
    ap.add_argument("--manual-roi-path", default=DEFAULT_MANUAL_NICK_ROI_PATH, help="Manual nick/unified ROI path.")
    ap.add_argument("--manual-seat-roi-path", default=DEFAULT_MANUAL_SEAT_ROI_PATH, help="Manual seat/action/chat ROI path.")
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    manual_roi_path, manual_seat_roi_path = resolve_manual_paths(args.manual_roi_path, args.manual_seat_roi_path)
    ensure_classic_only_runtime(
        manual_roi_path,
        manual_seat_roi_path,
        idle_light_mode=(args.idle_light_mode == "on"),
    )

    run_dir = Path(args.out_dir) / video_path.stem
    key_dir = run_dir / "keyframes"
    parse_debug_dir = run_dir / "parser_debug"
    roi_evidence_dir = run_dir / "roi_evidence" if args.roi_evidence else None
    run_dir.mkdir(parents=True, exist_ok=True)

    ingest = extract_keyframes(video_path, key_dir, args.step_sec, max_frames=args.max_frames)
    parse_report = parse_keyframes(
        ingest["keyframe_paths"],
        parse_debug_dir,
        debug_artifacts=bool(args.debug_artifacts),
        profile_nick=bool(args.profile_nick),
        roi_evidence_dir=roi_evidence_dir,
        manual_roi_path=manual_roi_path,
        manual_seat_roi_path=manual_seat_roi_path,
    )

    report = {
        "mode": "8max_only_classic",
        "video_path": str(video_path),
        "ingest": ingest,
        "parse": parse_report,
    }
    out_path = run_dir / "probe_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[8max-video] report={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

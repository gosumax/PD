#!/usr/bin/env python
"""Evaluate hand-assembly layer quality on a keyframe sequence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser
from app.pipeline.hand_aggregator import HandAggregator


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
    os.environ["ENABLE_NICK_TRANSITION_PATCH"] = "1" if transition_patch else "0"
    os.environ["ENABLE_NICK_TRANSITION_COARSE_SCAN"] = "1"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["NICK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_COOLDOWN"] = "5"
    os.environ["STACK_CYRILLIC_OVERLAY_RETRY_EXTRA"] = "3"


def list_keyframes(path: Path) -> List[Path]:
    return sorted(path.glob("key_*.png"))


def summarize_hand_for_preview(hand: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "hand_id": hand.get("hand_id"),
        "blinds": hand.get("blinds"),
        "ante": hand.get("ante"),
        "active_players_at_hand_start": hand.get("active_players_at_hand_start", []),
        "forced_bets_count": len(hand.get("forced_bets") or []),
        "preflop_events_count": len(hand.get("preflop_events") or []),
        "flop_events_count": len(hand.get("flop_events") or []),
        "turn_events_count": len(hand.get("turn_events") or []),
        "river_events_count": len(hand.get("river_events") or []),
        "showdown_events_count": len(hand.get("showdown_events") or []),
        "winner_events_count": len(hand.get("winner_events") or []),
        "uncalled_bet_returned_events_count": len(hand.get("uncalled_bet_returned_events") or []),
        "confidence_flags": hand.get("confidence_flags") or {},
        "preflop_inference": hand.get("preflop_inference") or {},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run hand assembly evaluation report over keyframes.")
    ap.add_argument("--keyframes-dir", default="debug/manual_roi_perf_tuning/after/probe_full/2026-03-09 00-09-34/keyframes")
    ap.add_argument("--manual-roi-path", default="config/manual_roi_8max_1920x1080.json")
    ap.add_argument("--manual-seat-roi-path", default="config/manual_roi_8max_1920x1080.json")
    ap.add_argument("--transition-patch", choices=["on", "off"], default="on")
    ap.add_argument("--out", default="debug/hand_assembly_eval/report.json")
    ap.add_argument("--debug-dir", default="debug/hand_assembly_eval/parser_debug")
    ap.add_argument("--debug-mode", action="store_true")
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

    frame_results = []
    for idx, keyframe in enumerate(keyframes, start=1):
        frame_results.append(parser.parse(str(keyframe), frame_index=idx))

    aggregator = HandAggregator()
    hand_record = aggregator.aggregate_frames(frame_results)
    assembly_report = dict(hand_record.hand_assembly_report or {})
    assembled_hands = list(hand_record.assembled_hands or [])

    output = {
        "frames_parsed": len(frame_results),
        "keyframes_dir": str(args.keyframes_dir),
        "canonical_events_count": len(hand_record.canonical_events or []),
        "assembled_hands_count": len(assembled_hands),
        "hand_assembly": assembly_report.get("hand_assembly", {}),
        "action_assembly": assembly_report.get("action_assembly", {}),
        "stack_inside_hand": assembly_report.get("stack_inside_hand", {}),
        "chat_to_hand_coverage": assembly_report.get("chat_to_hand_coverage", {}),
        "examples": assembly_report.get("examples", {}),
        "preflop_inference_validation": assembly_report.get("preflop_inference_validation", {}),
        "assembled_hands_preview": [summarize_hand_for_preview(h) for h in assembled_hands[:10]],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "summary": output}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

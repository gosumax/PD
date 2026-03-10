#!/usr/bin/env python
"""Classic-only 8max 1920x1080 field audit on video-domain frames."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser
from app.ocr.ocr_engine import parse_int


def parse_chips(text: str) -> int:
    if not text:
        return 0
    cleaned = text.replace(" ", "").replace(",", "").replace(".", "")
    digits = "".join(ch for ch in cleaned if ch.isdigit())
    return int(digits) if digits else 0


def force_classic_only() -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"


def crop_quality_hint(crop: Optional[np.ndarray]) -> str:
    if crop is None or crop.size == 0:
        return "empty"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    edge = float(np.mean(cv2.Canny(gray, 60, 140) > 0))
    if mean < 20 and std < 12:
        return "dark_low_contrast"
    if std < 10:
        return "flat_low_contrast"
    if edge < 0.012:
        return "weak_strokes"
    return "text_like"


def save_crop(path: Path, crop: Optional[np.ndarray]) -> Optional[str]:
    if crop is None or crop.size == 0:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), crop)
    return str(path)


def extract_keyframes(video_path: Path, out_dir: Path, step_sec: float, max_frames: int) -> List[Path]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step_frames = max(1, int(round(step_sec * fps)))
    idx = 0
    saved: List[Path] = []
    while len(saved) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step_frames == 0:
            fp = out_dir / f"key_{len(saved):04d}.png"
            fp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(fp), frame)
            saved.append(fp)
        idx += 1
    cap.release()
    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", default="debug/audit_8max_video_domain_classic")
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--keyframes", type=int, default=5)
    args = ap.parse_args()

    force_classic_only()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    video_path = Path(args.video)
    ref_path = Path(args.reference)
    key_dir = out_root / "keyframes"
    keyframes = extract_keyframes(video_path, key_dir, args.step_sec, args.keyframes)

    frame_paths = [ref_path] + keyframes

    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False

    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=False,
        use_ocr_stub=False,
        vision_settings=settings,
    )

    audit_rows: List[Dict[str, Any]] = []
    nick_cluster = Counter()
    stack_cluster = Counter()
    global_cluster = Counter()

    for i, fp in enumerate(frame_paths, 1):
        image = cv2.imread(str(fp))
        if image is None:
            continue
        parser._select_roi_template_for_image(image)
        tpl = parser.roi_template
        parsed = parser.parse(str(fp), frame_index=i)

        frame_id = fp.name
        row: Dict[str, Any] = {
            "frame": frame_id,
            "path": str(fp),
            "layout_code": parsed.table_context.layout_code,
            "table_size_max": parsed.table_context.table_size_max,
            "parser_output": {
                "players_left": parsed.tournament_context.players_left,
                "pot_bb": parsed.table_context.pot_bb,
                "pot_chips": parsed.table_context.pot_chips,
            },
            "players_left": {},
            "pot": {},
            "seats": [],
        }

        # players_left
        pl_roi = tpl.get_global_zone("players_left")
        pl_crop = parser._crop_roi(image, pl_roi, anchor="content")
        pl_remap = parser._remap_content_bbox(pl_crop, mode="numeric") if pl_crop is not None else None
        pl_ocr = parser.ocr_engine.read_text(pl_remap if pl_remap is not None and pl_remap.size > 0 else pl_crop, mode="numeric")
        pl_val, _ = parse_int(pl_ocr.text or "")
        row["players_left"] = {
            "quality_hint": crop_quality_hint(pl_crop),
            "raw_ocr": pl_ocr.text,
            "local_value": pl_val,
            "parser_value": parsed.tournament_context.players_left,
            "crop_raw": save_crop(out_root / "crops" / f"{fp.stem}_players_left_raw.png", pl_crop),
            "crop_remap": save_crop(out_root / "crops" / f"{fp.stem}_players_left_remap.png", pl_remap),
        }
        if parsed.tournament_context.players_left is None:
            global_cluster["players_left_missing"] += 1

        # pot
        pot_roi = tpl.get_table_region("pot_text_region") or tpl.get_global_zone("pot_value")
        pot_crop = parser._crop_roi(image, pot_roi)
        pot_remap = parser._remap_content_bbox(pot_crop, mode="numeric") if pot_crop is not None else None
        pot_ocr = parser.ocr_engine.read_text(pot_remap if pot_remap is not None and pot_remap.size > 0 else pot_crop, mode="numeric")
        pot_chips = parse_chips(pot_ocr.text or "")
        row["pot"] = {
            "quality_hint": crop_quality_hint(pot_crop),
            "raw_ocr": pot_ocr.text,
            "local_pot_chips": pot_chips if pot_chips > 0 else None,
            "parser_pot_bb": parsed.table_context.pot_bb,
            "parser_pot_chips": parsed.table_context.pot_chips,
            "crop_raw": save_crop(out_root / "crops" / f"{fp.stem}_pot_raw.png", pot_crop),
            "crop_remap": save_crop(out_root / "crops" / f"{fp.stem}_pot_remap.png", pot_remap),
        }
        if parsed.table_context.pot_bb is None and parsed.table_context.pot_chips is None:
            global_cluster["pot_missing"] += 1

        # seats nick + stack
        for seat in tpl.seats:
            seat_no = seat.get("seat_no")
            zones = tpl.get_all_seat_zones(seat_no)
            name_roi = zones.get("name")
            stack_roi = zones.get("stack_chips")

            name_crop = parser._crop_roi(image, name_roi, anchor="content")
            name_remap = parser._remap_content_bbox(name_crop, mode="text") if name_crop is not None else None
            ocr_text = parser.ocr_engine.read_text(name_remap if name_remap is not None and name_remap.size > 0 else name_crop, mode="text")
            ocr_def = parser.ocr_engine.read_text(name_remap if name_remap is not None and name_remap.size > 0 else name_crop, mode="default")
            nick_raw = ocr_text.text or ocr_def.text or ""
            nick_norm = parser._normalize_nick(nick_raw or "")
            seat_parsed = next((s for s in parsed.seats if s.seat_no == seat_no), None)
            parser_nick = seat_parsed.nick if seat_parsed else None

            if parser_nick is None:
                nick_cluster["nick_missing"] += 1
            elif len(parser_nick) <= 3:
                nick_cluster["nick_too_short"] += 1
            elif bool(re.fullmatch(r"[A-Z]{4,}", parser_nick or "")):
                nick_cluster["nick_all_caps_noise"] += 1
            elif re.search(r"[^A-Za-z0-9_.-]", parser_nick or ""):
                nick_cluster["nick_invalid_chars"] += 1
            else:
                nick_cluster["nick_present_noisy_or_unknown"] += 1

            stack_crop = parser._crop_roi(image, stack_roi, anchor="content") if stack_roi is not None else None
            stack_remap = parser._remap_content_bbox(stack_crop, mode="numeric") if stack_crop is not None else None
            stack_ocr = parser.ocr_engine.read_text(stack_remap if stack_remap is not None and stack_remap.size > 0 else stack_crop, mode="numeric")
            stack_val = parse_chips(stack_ocr.text or "")
            parser_stack = seat_parsed.stack_chips if seat_parsed else None

            if parser_stack is None:
                stack_cluster["stack_missing"] += 1
            elif parser_stack > 2_000_000:
                stack_cluster["stack_implausible_huge"] += 1
            elif parser_stack <= 10:
                stack_cluster["stack_tiny_noise"] += 1
            else:
                stack_cluster["stack_present"] += 1

            row["seats"].append(
                {
                    "seat_no": seat_no,
                    "nick": {
                        "quality_hint": crop_quality_hint(name_crop),
                        "raw_ocr_text_mode": ocr_text.text,
                        "raw_ocr_default_mode": ocr_def.text,
                        "local_nick": nick_norm,
                        "parser_nick": parser_nick,
                        "crop_raw": save_crop(out_root / "crops" / f"{fp.stem}_seat{seat_no}_nick_raw.png", name_crop),
                        "crop_remap": save_crop(out_root / "crops" / f"{fp.stem}_seat{seat_no}_nick_remap.png", name_remap),
                    },
                    "stack_chips": {
                        "quality_hint": crop_quality_hint(stack_crop),
                        "raw_ocr_numeric": stack_ocr.text,
                        "local_stack_chips": stack_val if stack_val > 0 else None,
                        "parser_stack_chips": parser_stack,
                        "parser_stack_bb": seat_parsed.stack_bb if seat_parsed else None,
                        "crop_raw": save_crop(out_root / "crops" / f"{fp.stem}_seat{seat_no}_stack_raw.png", stack_crop),
                        "crop_remap": save_crop(out_root / "crops" / f"{fp.stem}_seat{seat_no}_stack_remap.png", stack_remap),
                    },
                    "action": {
                        "parser_action_label_raw": seat_parsed.action_label_raw if seat_parsed else None,
                        "parser_parsed_action_type": seat_parsed.parsed_action_type if seat_parsed else None,
                        "parser_sizing_bb": seat_parsed.sizing_bb if seat_parsed else None,
                    },
                }
            )
        audit_rows.append(row)

    summary = {
        "frames_audited": len(audit_rows),
        "nick_clusters": dict(nick_cluster),
        "stack_clusters": dict(stack_cluster),
        "global_clusters": dict(global_cluster),
        "note": "classic-only, 8max domain, no gemini/hybrid",
    }
    report = {
        "video": str(video_path),
        "reference": str(ref_path),
        "summary": summary,
        "frames": audit_rows,
    }
    out_path = out_root / "audit_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "summary": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

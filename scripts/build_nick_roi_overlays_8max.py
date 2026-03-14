#!/usr/bin/env python
"""Build visual nick ROI overlays for 8-max 1920x1080 diagnostic review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _roi_rows(parser: FrameParser, image) -> Tuple[List[Dict[str, Any]], str, str]:
    parser._select_roi_template_for_image(image)
    tpl = parser.roi_template
    if tpl is None:
        raise RuntimeError("ROI template is not selected")

    rows: List[Dict[str, Any]] = []
    for seat in tpl.seats:
        seat_no = seat.get("seat_no")
        zones = tpl.get_all_seat_zones(seat_no)
        roi = zones.get("name")
        rect = parser._resolve_roi_rect(image, roi, anchor="content")
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        rows.append(
            {
                "seat_no": int(seat_no),
                "label": f"seat{int(seat_no)}",
                "rect": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2), "w": int(x2 - x1), "h": int(y2 - y1)},
            }
        )
    return rows, str(tpl.template_id), str(tpl.layout_code)


def _draw_overlays(image, rows: List[Dict[str, Any]]) -> Tuple[Any, Any]:
    boxes = image.copy()
    labels = image.copy()
    for r in rows:
        x1 = r["rect"]["x1"]
        y1 = r["rect"]["y1"]
        x2 = r["rect"]["x2"]
        y2 = r["rect"]["y2"]
        color = (0, 255, 0)
        cv2.rectangle(boxes, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(labels, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            labels,
            f"{r['label']} [{x1},{y1},{x2},{y2}]",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return boxes, labels


def _save_enlarged(img, out_path: Path, scale: float) -> None:
    h, w = img.shape[:2]
    out = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(out_path), out)


def _extract_keyframes(video_path: Path, step_sec: float, max_frames: int) -> List[Tuple[int, float, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        cap.release()
        raise RuntimeError("Cannot detect FPS from video")

    step_frames = max(1, int(round(step_sec * fps)))
    out: List[Tuple[int, float, Any]] = []
    frame_idx = 0
    while frame_idx < frame_count and len(out) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        ts = frame_idx / fps
        out.append((frame_idx, ts, frame))
        frame_idx += step_frames
    cap.release()
    return out


def _save_one(parser: FrameParser, image, stem: str, out_dir: Path, enlarge_scale: float) -> Dict[str, Any]:
    rows, template_id, layout_code = _roi_rows(parser, image)
    boxes, labels = _draw_overlays(image, rows)

    boxes_path = out_dir / f"{stem}_nick_boxes.png"
    labels_path = out_dir / f"{stem}_nick_boxes_labels.png"
    boxes_big_path = out_dir / f"{stem}_nick_boxes_x{enlarge_scale:.1f}.png"
    labels_big_path = out_dir / f"{stem}_nick_boxes_labels_x{enlarge_scale:.1f}.png"

    cv2.imwrite(str(boxes_path), boxes)
    cv2.imwrite(str(labels_path), labels)
    _save_enlarged(boxes, boxes_big_path, enlarge_scale)
    _save_enlarged(labels, labels_big_path, enlarge_scale)

    return {
        "stem": stem,
        "template_id": template_id,
        "layout_code": layout_code,
        "paths": {
            "boxes_only": str(boxes_path),
            "boxes_plus_labels": str(labels_path),
            "boxes_only_enlarged": str(boxes_big_path),
            "boxes_plus_labels_enlarged": str(labels_big_path),
        },
        "seats_total": len(rows),
        "seats": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", default="debug/nick_roi_visual_8max")
    ap.add_argument("--step-sec", type=float, default=8.0)
    ap.add_argument("--keyframes", type=int, default=4)
    ap.add_argument("--enlarge-scale", type=float, default=1.6)
    ap.add_argument("--manual-roi-path", default=DEFAULT_MANUAL_NICK_ROI_PATH)
    ap.add_argument("--manual-seat-roi-path", default=DEFAULT_MANUAL_SEAT_ROI_PATH)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes_dir = out_dir / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    manual_roi_path, manual_seat_roi_path = resolve_manual_paths(args.manual_roi_path, args.manual_seat_roi_path)
    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=False,
        vision_settings=load_vision_settings(),
        manual_nick_roi_path=manual_roi_path,
        enable_manual_nick_roi_override=True,
        manual_seat_roi_path=manual_seat_roi_path,
        enable_manual_seat_roi_override=True,
    )

    ref_path = Path(args.reference)
    ref_img = cv2.imread(str(ref_path))
    if ref_img is None:
        raise FileNotFoundError(ref_path)
    ref_entry = _save_one(parser, ref_img, ref_path.stem, out_dir, args.enlarge_scale)
    ref_entry["source"] = "reference"
    ref_entry["source_path"] = str(ref_path)

    key_entries: List[Dict[str, Any]] = []
    for idx, ts, frame in _extract_keyframes(Path(args.video), args.step_sec, args.keyframes):
        stem = f"video_f{idx:06d}_t{ts:07.2f}s"
        e = _save_one(parser, frame, stem, keyframes_dir, args.enlarge_scale)
        e["source"] = "video_keyframe"
        e["frame_index"] = idx
        e["timestamp_sec"] = round(ts, 3)
        key_entries.append(e)

    manifest = {
        "video": args.video,
        "reference": args.reference,
        "step_sec": args.step_sec,
        "keyframes_requested": args.keyframes,
        "manual_roi_path": manual_roi_path,
        "manual_seat_roi_path": manual_seat_roi_path,
        "reference_entry": ref_entry,
        "keyframes": key_entries,
    }
    manifest_path = out_dir / "overlay_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "keyframes_saved": len(key_entries), "out_dir": str(out_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

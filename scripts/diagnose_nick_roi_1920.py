#!/usr/bin/env python
"""Diagnose 1920x1080 8-max nick ROI geometry on a reference frame."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


def _content_bbox(crop: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.convertScaleAbs(cv2.Laplacian(blur, cv2.CV_16S, ksize=3))
    thr = np.percentile(lap, 85)
    mask = (lap >= thr).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) < 12:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return (x1, y1, x2 + 1, y2 + 1)


def _margin_flags(crop: np.ndarray, bbox: Optional[Tuple[int, int, int, int]]) -> Dict[str, Any]:
    if crop is None or crop.size == 0 or bbox is None:
        return {"status": "no_content_bbox"}
    h, w = crop.shape[:2]
    x1, y1, x2, y2 = bbox
    left = x1
    right = w - x2
    top = y1
    bottom = h - y2
    flags = []
    if left <= 2:
        flags.append("horizontal_cut_left")
    if right <= 2:
        flags.append("horizontal_cut_right")
    if top <= 1:
        flags.append("vertical_cut_top")
    if bottom <= 1:
        flags.append("vertical_cut_bottom")
    if left <= 4 or right <= 4:
        flags.append("insufficient_padding_horizontal")
    if top <= 3 or bottom <= 3:
        flags.append("insufficient_padding_vertical")
    return {
        "status": "ok",
        "margins_px": {"left": left, "right": right, "top": top, "bottom": bottom},
        "flags": flags,
    }


def _bg_contamination(crop: np.ndarray, bbox: Optional[Tuple[int, int, int, int]]) -> float:
    if crop is None or crop.size == 0 or bbox is None:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = bbox
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    edges = cv2.Canny(gray, 60, 140)
    total_bg = np.sum(mask == 0)
    if total_bg <= 0:
        return 0.0
    bg_edge = np.sum((edges > 0) & (mask == 0))
    return float(bg_edge / total_bg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out-dir", default="debug/nick_roi_diag_1920")
    args = ap.parse_args()

    frame_path = Path(args.frame)
    image = cv2.imread(str(frame_path))
    if image is None:
        raise FileNotFoundError(frame_path)

    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=load_vision_settings())
    parser._select_roi_template_for_image(image)
    tpl = parser.roi_template

    overlay = image.copy()
    rows: List[Dict[str, Any]] = []

    for seat in tpl.seats:
        seat_no = seat.get("seat_no")
        zones = tpl.get_all_seat_zones(seat_no)
        roi = zones.get("name")
        rect = parser._resolve_roi_rect(image, roi, anchor="content")
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        crop = image[y1:y2, x1:x2]
        bbox = _content_bbox(crop)
        margin = _margin_flags(crop, bbox)
        contam = _bg_contamination(crop, bbox)
        crop_path = crops_dir / f"{frame_path.stem}_seat{seat_no}_nick.png"
        cv2.imwrite(str(crop_path), crop)

        color = (0, 255, 0)
        if isinstance(margin, dict) and margin.get("flags"):
            color = (0, 140, 255)
        if contam > 0.025:
            color = (0, 0, 255)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            overlay,
            f"s{seat_no}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

        rows.append(
            {
                "seat_no": seat_no,
                "roi_rect": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1},
                "crop_path": str(crop_path),
                "content_bbox": None
                if bbox is None
                else {"x1": bbox[0], "y1": bbox[1], "x2": bbox[2], "y2": bbox[3], "w": bbox[2] - bbox[0], "h": bbox[3] - bbox[1]},
                "margin_analysis": margin,
                "bg_contamination_edge_ratio": round(contam, 5),
            }
        )

    overlay_path = out_dir / f"{frame_path.stem}_nick_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    # summarize seat-specific issues
    issue_counts: Dict[str, int] = {}
    for r in rows:
        flags = (r.get("margin_analysis") or {}).get("flags", [])
        for f in flags:
            issue_counts[f] = issue_counts.get(f, 0) + 1
        if r.get("bg_contamination_edge_ratio", 0.0) > 0.025:
            issue_counts["background_contamination"] = issue_counts.get("background_contamination", 0) + 1

    report = {
        "frame": str(frame_path),
        "template_id": tpl.template_id if tpl else None,
        "layout_code": tpl.layout_code if tpl else None,
        "overlay_path": str(overlay_path),
        "seat_rows": rows,
        "issue_counts": issue_counts,
    }
    report_path = out_dir / "diagnostic_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "issue_counts": issue_counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

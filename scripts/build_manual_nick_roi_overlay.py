#!/usr/bin/env python
"""Build diagnostic overlay from manual nick ROI config (classic 8-max 1920x1080)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.roi.manual_nick_roi import DEFAULT_MANUAL_NICK_ROI_PATH, SUPPORTED_SEATS, load_manual_nick_roi


def build_overlay(image, rois: Dict[int, tuple[int, int, int, int]]):
    out = image.copy()
    rows: List[Dict[str, Any]] = []
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        rect = rois.get(seat_no)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        color = (0, 255, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            f"seat{seat_no} [{x1},{y1},{x2},{y2}]",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        rows.append(
            {
                "seat_no": seat_no,
                "label": f"seat{seat_no}",
                "rect": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1},
            }
        )
    return out, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--manual-roi", default=str(DEFAULT_MANUAL_NICK_ROI_PATH))
    ap.add_argument("--out-dir", default="debug/manual_nick_roi_8max_1920x1080")
    args = ap.parse_args()

    ref_path = Path(args.reference)
    image = cv2.imread(str(ref_path))
    if image is None:
        raise FileNotFoundError(ref_path)

    rois = load_manual_nick_roi(args.manual_roi)
    if not rois:
        raise RuntimeError(f"manual roi is empty or missing: {args.manual_roi}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay, rows = build_overlay(image, rois)
    overlay_path = out_dir / f"{ref_path.stem}_manual_nick_roi_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    missing = [f"seat{i}" for i in range(1, SUPPORTED_SEATS + 1) if i not in rois]
    report = {
        "reference": str(ref_path),
        "manual_roi_path": str(Path(args.manual_roi)),
        "overlay_path": str(overlay_path),
        "seats_drawn": len(rows),
        "missing_seats": missing,
        "rows": rows,
    }
    report_path = out_dir / "manual_nick_roi_overlay_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "overlay": str(overlay_path), "seats_drawn": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

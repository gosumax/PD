#!/usr/bin/env python
"""Audit PokerDom hand-number identity before running full HH reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ocr.ocr_engine import OCREngine
from app.parsers.hand_number import HandNumberStabilizer, preprocess_hand_number_roi
from app.roi.manual_table_roi import extract_global_rois, load_manual_table_roi


def run(args: argparse.Namespace) -> dict:
    video = Path(args.video).resolve()
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    roi_data = load_manual_table_roi(Path(args.manual_roi).resolve())
    rect = extract_global_rois(roi_data).get("hand_number")
    if rect is None:
        raise RuntimeError("manual global.hand_number ROI is unavailable")
    x1, y1, x2, y2 = rect

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    step_frames = max(1, round(float(args.step_sec) * fps))
    engine = OCREngine()
    stabilizer = HandNumberStabilizer()
    timeline = []
    debug_dir = output / "debug_crops"
    debug_dir.mkdir(parents=True, exist_ok=True)

    def ocr(processed):
        result = engine.read_text(processed, mode="numeric")
        return result.text, result.confidence

    for frame_index in range(0, total_frames, step_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        raw = frame[y1:y2, x1:x2]
        reading = stabilizer.observe(raw, frame_index=frame_index, ocr=ocr)
        sec = frame_index / fps
        row = {
            "time_sec": round(sec, 3),
            "timestamp": f"{int(sec // 60):02d}:{sec % 60:06.3f}",
            "frame_index": frame_index,
            "raw_ocr": reading.raw_ocr,
            "normalized_ocr": reading.normalized_ocr,
            "stable_hand_number": reading.stable_hand_number,
            "roi_changed": reading.roi_changed,
            "visual_delta": reading.visual_delta,
            "ocr_performed": reading.ocr_performed,
            "boundary_emitted": reading.boundary_emitted,
            "boundary_frame_index": reading.boundary_frame_index,
        }
        timeline.append(row)
        if reading.ocr_performed or reading.boundary_emitted:
            stem = f"frame_{frame_index:07d}_{sec:09.3f}"
            cv2.imwrite(str(debug_dir / f"{stem}_raw.png"), raw)
            cv2.imwrite(
                str(debug_dir / f"{stem}_rotated_preprocessed.png"),
                preprocess_hand_number_roi(raw),
            )
            (debug_dir / f"{stem}_ocr.txt").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    capture.release()

    distinct = []
    for row in timeline:
        number = row["stable_hand_number"]
        if number and (not distinct or distinct[-1] != number):
            distinct.append(number)
    changes = []
    for source_row in timeline:
        if not source_row["boundary_emitted"]:
            continue
        row = dict(source_row)
        effective_frame = int(row["boundary_frame_index"])
        effective_sec = effective_frame / fps
        row["effective_frame_index"] = effective_frame
        row["effective_time_sec"] = round(effective_sec, 3)
        row["effective_timestamp"] = f"{int(effective_sec // 60):02d}:{effective_sec % 60:06.3f}"
        changes.append(row)
    payload = {
        "schema_version": "hand-number-timeline.v1",
        "video": str(video),
        "manual_roi": str(Path(args.manual_roi).resolve()),
        "roi_coordinates": [x1, y1, x2, y2],
        "preprocess": "crop -> rotate 90 degrees counter-clockwise -> scale 4x -> grayscale -> CLAHE -> digit-only OCR",
        "stabilization": {
            "confirmation_observations": 2,
            "visual_change_threshold": stabilizer.visual_change_threshold,
            "increment_assumption": False,
        },
        "distinct_stable_hand_numbers": distinct,
        "distinct_count": len(distinct),
        "resulting_hand_epochs": len(distinct),
        "changes": changes,
        "timeline": timeline,
    }
    (output / "hand_number_timeline.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "| Time/frame | Raw OCR | Stable hand number | ROI changed? | Boundary emitted? |",
        "|---|---|---|---:|---:|",
    ]
    for row in timeline:
        lines.append(
            f"| {row['timestamp']} / {row['frame_index']} | {row['raw_ocr'] or ''} | "
            f"{row['stable_hand_number'] or 'unresolved'} | {row['roi_changed']} | "
            f"{row['boundary_emitted']} |"
        )
    (output / "hand_number_timeline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "artifact": str(output / "hand_number_timeline.json"),
        "distinct_stable_hand_numbers": distinct,
        "changes": [row["effective_time_sec"] for row in changes],
        "resulting_hand_epochs": len(distinct),
    }, ensure_ascii=False, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--manual-roi", default="config/manual_roi_8max_1920x1080.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--step-sec", type=float, default=2.0)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Extract a short contiguous video segment for a single-hand workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract a contiguous [start, end] sample from video.")
    ap.add_argument("--src", required=True, help="Source video path.")
    ap.add_argument("--out", required=True, help="Output sample path.")
    ap.add_argument("--start-sec", type=float, required=True, help="Start time in seconds.")
    ap.add_argument("--end-sec", type=float, required=True, help="End time in seconds.")
    args = ap.parse_args()

    if args.end_sec <= args.start_sec:
        raise ValueError("--end-sec must be greater than --start-sec")

    src = Path(args.src)
    if not src.exists():
        raise FileNotFoundError(f"Source video not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0.0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata (fps/width/height)")

    start_frame = max(0, int(round(args.start_sec * fps)))
    end_frame = int(round(args.end_sec * fps))
    if end_frame <= start_frame:
        cap.release()
        raise ValueError("Computed end frame must be greater than start frame")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open output writer: {out}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    frame_idx = start_frame
    written = 0
    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        frame_idx += 1
        written += 1

    writer.release()
    cap.release()

    print(
        {
            "src": str(src),
            "out": str(out),
            "fps": fps,
            "start_sec": args.start_sec,
            "end_sec": args.end_sec,
            "start_frame": start_frame,
            "end_frame_exclusive": end_frame,
            "written_frames": written,
            "written_duration_sec": round(written / fps, 3),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

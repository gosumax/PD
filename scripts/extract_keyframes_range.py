#!/usr/bin/env python
"""Extract keyframes from a contiguous frame/time range of a source video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract key_XXXX.png frames from [start_sec, end_sec) with a fixed step.")
    ap.add_argument("--video", required=True, help="Source video path.")
    ap.add_argument("--out-dir", required=True, help="Output keyframes directory.")
    ap.add_argument("--start-sec", type=float, required=True, help="Range start time in seconds.")
    ap.add_argument("--end-sec", type=float, required=True, help="Range end time in seconds.")
    ap.add_argument("--step-sec", type=float, default=2.0, help="Sampling step in seconds.")
    args = ap.parse_args()

    if args.end_sec <= args.start_sec:
        raise ValueError("--end-sec must be greater than --start-sec")
    if args.step_sec <= 0:
        raise ValueError("--step-sec must be > 0")

    video = Path(args.video)
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        cap.release()
        raise RuntimeError("Invalid FPS from video")

    start_frame = int(round(args.start_sec * fps))
    end_frame = int(round(args.end_sec * fps))
    step_frames = max(1, int(round(args.step_sec * fps)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
    idx = start_frame
    saved = 0
    while idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start_frame) % step_frames == 0:
            out_path = out_dir / f"key_{saved:04d}.png"
            cv2.imwrite(str(out_path), frame)
            saved += 1
        idx += 1

    cap.release()
    print(
        json.dumps(
            {
                "video": str(video),
                "out_dir": str(out_dir),
                "fps": fps,
                "start_sec": args.start_sec,
                "end_sec": args.end_sec,
                "start_frame": start_frame,
                "end_frame_exclusive": end_frame,
                "step_sec": args.step_sec,
                "step_frames": step_frames,
                "saved_keyframes": saved,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

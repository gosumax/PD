#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check image dimensions and test basic parsing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def check_image_size(image_path):
    """Check image dimensions."""
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        return w, h
    except Exception as e:
        return str(e)


def main():
    results = []
    
    # Check sample screenshot
    sample_path = Path("samples/frames/Screenshot_1.png")
    if sample_path.exists():
        dims = check_image_size(sample_path)
        results.append(f"Screenshot_1.png: {dims}")
    else:
        results.append(f"Screenshot_1.png: NOT FOUND")
    
    # Check video frames
    video_frames_dir = Path("debug/video_frames")
    if video_frames_dir.exists():
        for i, frame_path in enumerate(sorted(video_frames_dir.glob("frame_*.png"))[:3]):
            dims = check_image_size(frame_path)
            results.append(f"{frame_path.name}: {dims}")
    
    # Check ROI template resolution
    try:
        from app.roi.roi_registry import load_roi_template
        template = load_roi_template("roi-template-v2.json")
        results.append(f"\nROI Template resolution: {template.resolution}")
        results.append(f"Expected: 1366x768")
    except Exception as e:
        results.append(f"ROI Template error: {e}")
    
    # Write results
    output_path = Path("debug/check_dimensions.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    
    print("\n".join(results))
    print(f"\nWritten to: {output_path}")


if __name__ == "__main__":
    main()

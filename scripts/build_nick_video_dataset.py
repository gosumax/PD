#!/usr/bin/env python
"""Build rich nick crop dataset from 8-max 1920x1080 video-domain."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


PADDING_PRESETS = {
    "base": (0, 0, 0, 0),
    "pad4": (4, 4, 4, 4),
    "pad8h4v": (8, 4, 8, 4),
    "pad12h6v": (12, 6, 12, 6),
    "pad8h_shift_up2": (8, 6, 8, 4),
}


def force_classic_only() -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"


def extract_keyframes(video_path: Path, out_dir: Path, step_sec: float, max_frames: int) -> Tuple[float, List[Path]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step_frames = max(1, int(round(step_sec * fps)))
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Path] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step_frames == 0:
            fp = out_dir / f"key_{len(saved):04d}.png"
            cv2.imwrite(str(fp), frame)
            saved.append(fp)
            if len(saved) >= max_frames:
                break
        i += 1
    cap.release()
    return fps, saved


def safe_crop(image: np.ndarray, rect: Tuple[int, int, int, int], pad: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = rect
    l, t, r, b = pad
    x1 = max(0, x1 - l)
    y1 = max(0, y1 - t)
    x2 = min(w, x2 + r)
    y2 = min(h, y2 + b)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def quality_stats(crop: Optional[np.ndarray]) -> Dict[str, Any]:
    if crop is None or crop.size == 0:
        return {"mean": 0.0, "std": 0.0, "edge_density": 0.0, "lap_var": 0.0, "shape": [0, 0]}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    edges = cv2.Canny(gray, 60, 140)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return {
        "mean": round(float(np.mean(gray)), 3),
        "std": round(float(np.std(gray)), 3),
        "edge_density": round(float(np.mean(edges > 0)), 5),
        "lap_var": round(float(np.var(lap)), 3),
        "shape": [int(gray.shape[0]), int(gray.shape[1])],
    }


def content_bbox(crop: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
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
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bg_contam_edge_ratio(crop: Optional[np.ndarray]) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    bbox = content_bbox(crop)
    if bbox is None:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    h, w = gray.shape[:2]
    x1, y1, x2, y2 = bbox
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    edges = cv2.Canny(gray, 60, 140)
    bg_total = int(np.sum(mask == 0))
    if bg_total <= 0:
        return 0.0
    bg_edges = int(np.sum((edges > 0) & (mask == 0)))
    return round(float(bg_edges / bg_total), 5)


def normalize(text: str) -> Optional[str]:
    if not text:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "", text.strip())
    if len(cleaned) < 3:
        return None
    if len(cleaned) > 18:
        return None
    if bool(re.fullmatch(r"[A-Z]{6,}", cleaned)):
        return None
    return cleaned


def run_baseline_nick(parser: FrameParser, crop: Optional[np.ndarray]) -> Dict[str, Any]:
    if crop is None or crop.size == 0:
        return {"quality": "empty", "accepted": False, "raw": None, "norm": None, "score": -1.0, "candidates": []}
    crop_ocr = parser._remap_content_bbox(crop, mode="text")
    quality = parser._nick_crop_quality(crop_ocr if crop_ocr is not None and crop_ocr.size > 0 else crop)
    candidates: List[Dict[str, Any]] = []
    if quality not in {"low_contrast_dark", "low_contrast_flat", "weak_strokes", "empty"}:
        for cimg, src in ((crop_ocr, "remap"), (crop, "raw")):
            if cimg is None or cimg.size == 0:
                continue
            txt = parser.ocr_engine.read_text(cimg, mode="text")
            if txt.text:
                s = parser._nick_candidate_score(txt.text, txt.confidence)
                candidates.append({"source": src, "mode": "text", "raw": txt.text, "norm": normalize(txt.text), "conf": txt.confidence, "score": s})
            de = parser.ocr_engine.read_text(cimg, mode="default")
            if de.text:
                s = parser._nick_candidate_score(de.text, de.confidence)
                candidates.append({"source": src, "mode": "default", "raw": de.text, "norm": normalize(de.text), "conf": de.confidence, "score": s})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    top = candidates[0] if candidates else None
    accepted = bool(top and top["score"] >= 0.25 and top.get("norm"))
    return {
        "quality": quality,
        "accepted": accepted,
        "raw": top["raw"] if accepted else None,
        "norm": top["norm"] if accepted else None,
        "score": round(float(top["score"]), 4) if top else -1.0,
        "candidates": candidates[:5],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", default="debug/nick_video_dataset")
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=38)
    args = ap.parse_args()

    force_classic_only()
    out_dir = Path(args.out_dir)
    crops_dir = out_dir / "crops"
    key_dir = out_dir / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    fps, keyframes = extract_keyframes(Path(args.video), key_dir, args.step_sec, args.max_frames)
    frames = [Path(args.reference)] + keyframes

    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False
    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=settings)

    records: List[Dict[str, Any]] = []
    for fi, fp in enumerate(frames):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        parser._select_roi_template_for_image(img)
        tpl = parser.roi_template
        for seat in tpl.seats:
            seat_no = seat.get("seat_no")
            zones = tpl.get_all_seat_zones(seat_no)
            roi = zones.get("name")
            rect = parser._resolve_roi_rect(img, roi, anchor="content")
            if rect is None:
                continue

            variants: Dict[str, str] = {}
            variant_stats: Dict[str, Any] = {}
            base_crop = None
            for vname, pad in PADDING_PRESETS.items():
                c = safe_crop(img, rect, pad)
                if c is None or c.size == 0:
                    continue
                if vname == "base":
                    base_crop = c
                outp = crops_dir / f"{fp.stem}_seat{seat_no}_{vname}.png"
                cv2.imwrite(str(outp), c)
                variants[vname] = str(outp)
                st = quality_stats(c)
                st["bg_contam_edge_ratio"] = bg_contam_edge_ratio(c)
                variant_stats[vname] = st

            baseline = run_baseline_nick(parser, base_crop)
            records.append(
                {
                    "frame_index": fi,
                    "timestamp_sec": round(fi * args.step_sec, 3),
                    "frame_path": str(fp),
                    "seat_no": seat_no,
                    "layout_code": tpl.layout_code,
                    "template_id": tpl.template_id,
                    "roi_rect": {"x1": rect[0], "y1": rect[1], "x2": rect[2], "y2": rect[3], "w": rect[2] - rect[0], "h": rect[3] - rect[1]},
                    "variant_paths": variants,
                    "variant_stats": variant_stats,
                    "baseline": baseline,
                }
            )

    manifest = {
        "video": args.video,
        "reference": args.reference,
        "fps": fps,
        "frames_total": len(frames),
        "records_total": len(records),
        "padding_presets": PADDING_PRESETS,
        "records": records,
    }
    out_path = out_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(out_path), "records_total": len(records), "frames_total": len(frames)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


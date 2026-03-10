#!/usr/bin/env python
"""Fast classic-only nick audit for 1920x1080 readable_and_wrong cases.

This path intentionally avoids full parser.parse() and runs only seat.name crop + nick OCR.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


def _load_env_from_config_example() -> None:
    p = Path("config/.env.example")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.startswith("#") or "=" not in t:
            continue
        k, v = t.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _select_cases() -> List[Dict[str, Any]]:
    payload = json.loads(Path("validation_sanitary_audit.json").read_text(encoding="utf-8"))
    cases = []
    for rec in payload.get("all_problem_cases", []):
        if rec.get("category") != "readable_and_wrong":
            continue
        field = str(rec.get("field_name", ""))
        m = re.match(r"^seats\[(\d+)\]\.nick$", field)
        if not m:
            continue
        frame = str(rec.get("frame_id", ""))
        fp = Path("dataset/golden/frames") / frame
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        if (w, h) != (1920, 1080):
            continue
        cases.append(
            {
                "frame": frame,
                "seat_no": int(m.group(1)),
                "field": field,
                "expected": rec.get("expected"),
                "prev_actual": rec.get("actual"),
            }
        )
    cases.sort(key=lambda x: (x["frame"], x["seat_no"]))
    return cases


def _classify_failure(crop: np.ndarray | None, raw_text: str, actual: str | None, expected: str | None) -> str:
    if crop is None or crop.size == 0:
        return "empty_crop"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    edges = cv2.Canny(gray, 60, 140)
    edge_density = float(np.mean(edges > 0))
    if actual and expected and actual.lower() == str(expected).lower():
        return "match"
    if mean < 18 and std < 12:
        return "low_contrast_dark"
    if std < 10:
        return "low_contrast_flat"
    if len((raw_text or "").strip()) <= 2:
        return "partial_read"
    if re.search(r"[^A-Za-z0-9_.-]", raw_text or ""):
        return "invalid_chars_noise"
    if edge_density < 0.015:
        return "weak_strokes"
    return "readable_but_wrong"


def _run_fast_nick_path(parser: FrameParser, image: np.ndarray, seat_no: int) -> Tuple[str | None, str | None]:
    parser._select_roi_template_for_image(image)
    zones = parser.roi_template.get_all_seat_zones(seat_no) if parser.roi_template else {}
    name_roi = zones.get("name") if zones else None
    crop = parser._crop_roi(image, name_roi, anchor="content") if name_roi else None
    if crop is None or crop.size == 0:
        return None, None

    crop_ocr = parser._remap_content_bbox(crop, mode="text")
    candidates: List[Tuple[str, float]] = []
    for cimg in (crop_ocr, crop):
        if cimg is None or cimg.size == 0:
            continue
        txt_res = parser.ocr_engine.read_text(cimg, mode="text")
        if txt_res.text:
            candidates.append((txt_res.text, txt_res.confidence))
        def_res = parser.ocr_engine.read_text(cimg, mode="default")
        if def_res.text:
            candidates.append((def_res.text, def_res.confidence))

    best_text = None
    best_score = -1.0
    for cand_text, cand_conf in candidates:
        score = parser._nick_candidate_score(cand_text, cand_conf)
        if score > best_score:
            best_score = score
            best_text = cand_text

    return parser._normalize_nick(best_text or ""), (best_text or None)


def main() -> int:
    _load_env_from_config_example()
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"

    cases = _select_cases()
    out_root = Path("debug/nick_audit_1920_fast")
    crops_dir = out_root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    parser = FrameParser(
        roi_template_path="roi-template-v2.json",
        debug_mode=False,
        vision_settings=load_vision_settings(),
    )
    # Force off at runtime object level, independent from env.
    parser.vision_settings.mode = "classic_only"
    parser.vision_settings.enabled_nicks = False
    parser.vision_settings.enabled_stacks = False
    parser.vision_settings.enabled_players_left = False
    parser.vision_settings.enabled_pot = False
    parser.vision_settings.enabled_chat = False

    print(f"[nick-fast] total_cases={len(cases)}")
    img_cache: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    elapsed_all: List[float] = []

    for i, case in enumerate(cases, 1):
        frame = case["frame"]
        seat_no = case["seat_no"]
        expected = case["expected"]

        if frame not in img_cache:
            img = cv2.imread(str(Path("dataset/golden/frames") / frame))
            if img is None:
                continue
            img_cache[frame] = img
        image = img_cache[frame]

        t0 = time.time()
        actual, raw_ocr = _run_fast_nick_path(parser, image, seat_no)
        elapsed = time.time() - t0
        elapsed_all.append(elapsed)

        # Save crop
        parser._select_roi_template_for_image(image)
        zones = parser.roi_template.get_all_seat_zones(seat_no) if parser.roi_template else {}
        crop = parser._crop_roi(image, zones.get("name"), anchor="content") if zones else None
        crop_path = crops_dir / f"{Path(frame).stem}_seat{seat_no}_nick.png"
        if crop is not None and crop.size > 0:
            cv2.imwrite(str(crop_path), crop)
            crop_path_str = str(crop_path)
        else:
            crop_path_str = None

        match = bool(actual is not None and expected is not None and actual.lower() == str(expected).lower())
        reason = _classify_failure(crop, raw_ocr or "", actual, str(expected) if expected is not None else None)
        rows.append(
            {
                "frame": frame,
                "seat_no": seat_no,
                "field": case["field"],
                "expected": expected,
                "actual": actual,
                "raw_ocr": raw_ocr,
                "crop_path": crop_path_str,
                "elapsed_sec": round(elapsed, 4),
                "match": match,
                "failure_pattern": reason,
            }
        )
        print(
            f"[nick-fast] case {i}/{len(cases)} frame={frame} seat={seat_no} "
            f"elapsed={round(elapsed, 4)}s actual={actual!r}"
        )

    total = len(rows)
    matches = sum(1 for r in rows if r["match"])
    errors = total - matches
    avg_elapsed = round(sum(elapsed_all) / len(elapsed_all), 4) if elapsed_all else 0.0
    patt = Counter(r["failure_pattern"] for r in rows if not r["match"])

    report = {
        "summary": {
            "total_cases": total,
            "matches": matches,
            "errors": errors,
            "avg_elapsed_sec_per_case": avg_elapsed,
            "vision_mode_runtime": parser.vision_settings.mode,
        },
        "failure_patterns": dict(patt),
        "rows": rows,
    }
    out_path = out_root / "report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[nick-fast] report={out_path}")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

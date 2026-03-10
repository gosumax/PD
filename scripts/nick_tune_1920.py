#!/usr/bin/env python
"""Tune classic nick OCR preprocessing on 1920x1080 readable_and_wrong cases."""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.parsers.frame_parser import FrameParser
from app.config.settings import load_vision_settings


def load_env() -> None:
    p = Path("config/.env.example")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        t = line.strip()
        if not t or t.startswith("#") or "=" not in t:
            continue
        k, v = t.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def normalize_nick(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "", (text or "").strip())


def select_cases_and_crops() -> List[Dict[str, Any]]:
    audit = json.loads(Path("validation_sanitary_audit.json").read_text(encoding="utf-8"))
    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=load_vision_settings())
    parser.vision_settings.mode = "classic_only"
    parser.vision_settings.enabled_nicks = False
    parser.vision_settings.enabled_stacks = False
    parser.vision_settings.enabled_players_left = False
    parser.vision_settings.enabled_pot = False
    parser.vision_settings.enabled_chat = False

    img_cache: Dict[str, np.ndarray] = {}
    out: List[Dict[str, Any]] = []
    for rec in audit.get("all_problem_cases", []):
        if rec.get("category") != "readable_and_wrong":
            continue
        field = str(rec.get("field_name", ""))
        m = re.match(r"^seats\[(\d+)\]\.nick$", field)
        if not m:
            continue
        frame = str(rec.get("frame_id"))
        seat_no = int(m.group(1))
        fp = Path("dataset/golden/frames") / frame
        if frame not in img_cache:
            img = cv2.imread(str(fp))
            if img is None:
                continue
            img_cache[frame] = img
        img = img_cache[frame]
        h, w = img.shape[:2]
        if (w, h) != (1920, 1080):
            continue
        parser._select_roi_template_for_image(img)
        zones = parser.roi_template.get_all_seat_zones(seat_no)
        crop = parser._crop_roi(img, zones.get("name"), anchor="content") if zones else None
        if crop is None or crop.size == 0:
            continue
        out.append(
            {
                "frame": frame,
                "seat_no": seat_no,
                "expected": rec.get("expected"),
                "crop": crop,
            }
        )
    out.sort(key=lambda x: (x["frame"], x["seat_no"]))
    return out


def preprocess_variant(crop: np.ndarray, name: str) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
    h, w = gray.shape[:2]

    def up(scale: int) -> np.ndarray:
        return cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    if name == "gray":
        return gray
    if name == "up2_gray":
        return up(2)
    if name == "up3_clahe":
        img = up(3)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)
    if name == "up3_clahe_sharp":
        img = up(3)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        img = clahe.apply(img)
        blur = cv2.GaussianBlur(img, (0, 0), 1.2)
        return cv2.addWeighted(img, 1.7, blur, -0.7, 0)
    if name == "up3_bilateral_clahe":
        img = up(3)
        img = cv2.bilateralFilter(img, 5, 60, 60)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(img)
    if name == "up4_norm_otsu":
        img = up(4)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(th) > 170:
            th = cv2.bitwise_not(th)
        return th
    if name == "up3_adaptive":
        img = up(3)
        return cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
        )
    if name == "center_band_up3_clahe":
        y1 = int(h * 0.2)
        y2 = int(h * 0.85)
        band = gray[y1:y2, :]
        band = cv2.resize(band, (w * 3, max(1, (y2 - y1) * 3)), interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(band)
    return gray


def run_ocr(pytesseract_mod: Any, img: np.ndarray, cfg: str) -> Tuple[str, float]:
    data = pytesseract_mod.image_to_data(img, output_type=pytesseract_mod.Output.DICT, config=cfg)
    texts = []
    confs = []
    for i, txt in enumerate(data["text"]):
        t = (txt or "").strip()
        if not t:
            continue
        texts.append(t)
        c = data["conf"][i]
        if c > 0:
            confs.append(c / 100.0)
    raw = normalize_nick("".join(texts))
    conf = (sum(confs) / len(confs)) if confs else 0.0
    return raw, conf


def main() -> int:
    load_env()
    cases = select_cases_and_crops()
    if not cases:
        print("No cases found.")
        return 0

    # Use parser OCR backend to ensure same local environment.
    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=load_vision_settings())
    pyt = parser.ocr_engine._pytesseract
    if pyt is None:
        raise RuntimeError("pytesseract not available")

    variants = [
        "gray",
        "up2_gray",
        "up3_clahe",
        "up3_clahe_sharp",
        "up3_bilateral_clahe",
        "up4_norm_otsu",
        "up3_adaptive",
        "center_band_up3_clahe",
    ]
    cfgs = [
        "--oem 1 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
        "--oem 1 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
        "--oem 1 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
    ]

    eval_rows: List[Dict[str, Any]] = []
    for v in variants:
        for c in cfgs:
            m = 0
            fail = Counter()
            for rec in cases:
                img = preprocess_variant(rec["crop"], v)
                txt, conf = run_ocr(pyt, img, c)
                exp = normalize_nick(str(rec["expected"]))
                ok = bool(txt and exp and txt.lower() == exp.lower())
                if ok:
                    m += 1
                else:
                    key = txt if txt else "<empty>"
                    fail[key] += 1
            eval_rows.append(
                {
                    "variant": v,
                    "ocr_config": c,
                    "matches": m,
                    "total": len(cases),
                    "accuracy": round((m / len(cases)) * 100.0, 2),
                    "top_wrong": fail.most_common(8),
                }
            )
            print(f"[nick-tune] {v} | matches={m}/{len(cases)}")

    eval_rows.sort(key=lambda x: x["matches"], reverse=True)
    out = {
        "cases_total": len(cases),
        "pipelines_tested": len(eval_rows),
        "variants": variants,
        "ocr_configs": cfgs,
        "best": eval_rows[0] if eval_rows else None,
        "results": eval_rows,
    }
    out_path = Path("debug/nick_tune_1920/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[nick-tune] saved={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


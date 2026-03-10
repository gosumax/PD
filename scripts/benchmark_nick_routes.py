#!/usr/bin/env python
"""Benchmark nick-only offline routes on built video-domain nick dataset."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser


def norm(text: str) -> Optional[str]:
    if not text:
        return None
    c = re.sub(r"[^A-Za-z0-9_.-]+", "", text.strip())
    if len(c) < 3 or len(c) > 18:
        return None
    if bool(re.fullmatch(r"[A-Z]{6,}", c)):
        return None
    return c


def is_garbage(n: Optional[str]) -> bool:
    if not n:
        return False
    if len(n) <= 3:
        return True
    if bool(re.fullmatch(r"[A-Z]{5,}", n)):
        return True
    if len(n) >= 14 and not re.search(r"\d", n):
        return True
    if bool(re.search(r"(.)\1\1\1", n.lower())):
        return True
    return False


def candidate_ok(n: Optional[str]) -> bool:
    if not n:
        return False
    if len(n) < 4 or len(n) > 16:
        return False
    if bool(re.fullmatch(r"[A-Z]{5,}", n)):
        return False
    return bool(re.search(r"[a-z0-9_.-]", n))


def preprocess_variant(img, name: str):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    if name == "base_gray":
        return gray
    if name == "up2_clahe":
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(up)
    if name == "up3_sharp":
        up = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(up, (0, 0), 1.2)
        return cv2.addWeighted(up, 1.7, blur, -0.7, 0)
    if name == "up2_otsu":
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    return gray


def run_tesseract_candidates(parser: FrameParser, img, mode_pack: str) -> List[Tuple[str, float, float]]:
    out = []
    if mode_pack == "classic_pair":
        t = parser.ocr_engine.read_text(img, mode="text")
        if t.text:
            out.append((t.text, t.confidence, parser._nick_candidate_score(t.text, t.confidence)))
        d = parser.ocr_engine.read_text(img, mode="default")
        if d.text:
            out.append((d.text, d.confidence, parser._nick_candidate_score(d.text, d.confidence)))
    elif mode_pack == "constrained_psm8":
        pyt = parser.ocr_engine._pytesseract
        cfg = "--oem 1 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-"
        data = pyt.image_to_data(img, output_type=pyt.Output.DICT, config=cfg)
        texts = []
        confs = []
        for i, txt in enumerate(data["text"]):
            s = (txt or "").strip()
            if not s:
                continue
            texts.append(s)
            cf = data["conf"][i]
            if cf > 0:
                confs.append(cf / 100.0)
        raw = "".join(texts)
        conf = sum(confs) / len(confs) if confs else 0.0
        if raw:
            out.append((raw, conf, parser._nick_candidate_score(raw, conf)))
    out.sort(key=lambda x: x[2], reverse=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="debug/nick_video_dataset/benchmark_report.json")
    args = ap.parse_args()

    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    records = data.get("records", [])

    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=load_vision_settings())
    variants = ["base_gray", "up2_clahe", "up3_sharp", "up2_otsu"]

    methods = {
        "baseline_classic": {"type": "baseline"},
        "preproc_enhanced_classic": {"type": "enhanced"},
        "constrained_recognizer": {"type": "constrained"},
    }

    sample_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    method_times: Dict[str, List[float]] = {m: [] for m in methods}

    # baseline from manifest
    for rec in records:
        b = rec.get("baseline", {})
        sample_results["baseline_classic"].append(
            {
                "frame_index": rec["frame_index"],
                "seat_no": rec["seat_no"],
                "nick": b.get("norm") if b.get("accepted") else None,
            }
        )

    # enhanced/classic and constrained
    for rec in records:
        base_path = rec.get("variant_paths", {}).get("base")
        if not base_path:
            for m in ("preproc_enhanced_classic", "constrained_recognizer"):
                sample_results[m].append({"frame_index": rec["frame_index"], "seat_no": rec["seat_no"], "nick": None})
            continue
        img0 = cv2.imread(base_path)
        if img0 is None:
            for m in ("preproc_enhanced_classic", "constrained_recognizer"):
                sample_results[m].append({"frame_index": rec["frame_index"], "seat_no": rec["seat_no"], "nick": None})
            continue

        # Method: enhanced classic (best over cheap preprocess variants)
        t0 = time.time()
        best_n = None
        best_s = -1.0
        for v in variants:
            prep = preprocess_variant(img0, v)
            cands = run_tesseract_candidates(parser, prep, "classic_pair")
            if not cands:
                continue
            raw, conf, score = cands[0]
            n = norm(raw)
            if not candidate_ok(n):
                continue
            # small penalty for heavy preprocessing to avoid over-amplifying noise
            if v in {"up3_sharp", "up2_otsu"}:
                score -= 0.06
            if score > best_s:
                best_s = score
                best_n = n
        method_times["preproc_enhanced_classic"].append(time.time() - t0)
        sample_results["preproc_enhanced_classic"].append(
            {"frame_index": rec["frame_index"], "seat_no": rec["seat_no"], "nick": best_n}
        )

        # Method: constrained recognizer
        t1 = time.time()
        prep = preprocess_variant(img0, "up2_clahe")
        cands = run_tesseract_candidates(parser, prep, "constrained_psm8")
        n2 = norm(cands[0][0]) if cands else None
        if not candidate_ok(n2):
            n2 = None
        method_times["constrained_recognizer"].append(time.time() - t1)
        sample_results["constrained_recognizer"].append(
            {"frame_index": rec["frame_index"], "seat_no": rec["seat_no"], "nick": n2}
        )

    # temporal stability helper
    def seat_stability(rows: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        by_seat = defaultdict(Counter)
        for r in rows:
            n = r.get("nick")
            if n:
                by_seat[r["seat_no"]][n] += 1
        out = {}
        for seat, ctr in by_seat.items():
            if not ctr:
                continue
            nick, cnt = ctr.most_common(1)[0]
            out[seat] = {"stable_nick": nick, "count": cnt}
        return out

    # evaluate by proxy metrics against baseline missing
    baseline_rows = sample_results["baseline_classic"]
    baseline_missing = sum(1 for r in baseline_rows if r["nick"] is None)
    baseline_garbage = sum(1 for r in baseline_rows if is_garbage(r["nick"]))

    reports = {}
    seat_reports = {}
    for mname, rows in sample_results.items():
        miss = sum(1 for r in rows if r["nick"] is None)
        gar = sum(1 for r in rows if is_garbage(r["nick"]))
        recovered = sum(
            1
            for rb, rm in zip(baseline_rows, rows)
            if rb["nick"] is None and rm["nick"] is not None
        )
        reports[mname] = {
            "nick_missing": miss,
            "garbage_buckets": gar,
            "recovered_candidates": recovered,
            "garbage_delta_vs_baseline": gar - baseline_garbage,
            "missing_delta_vs_baseline": miss - baseline_missing,
            "avg_latency_sec": round(sum(method_times.get(mname, [0.0])) / max(1, len(method_times.get(mname, []))), 4)
            if mname != "baseline_classic"
            else 0.0,
        }
        seat_reports[mname] = seat_stability(rows)

    # source quality diagnostics from manifest
    factor_counts = Counter()
    for rec in records:
        q = rec.get("baseline", {}).get("quality", "unknown")
        st = rec.get("variant_stats", {}).get("base", {}) or {}
        factor_counts[f"quality:{q}"] += 1
        if float(st.get("lap_var", 0.0)) < 40:
            factor_counts["blur_low_lap_var"] += 1
        if float(st.get("std", 0.0)) < 12:
            factor_counts["low_contrast_std"] += 1
        if float(st.get("bg_contam_edge_ratio", 0.0)) > 0.025:
            factor_counts["background_contam"] += 1

    verdict = "no_measurable_reserve"
    # pick best by recovered then garbage then latency
    cand_methods = [k for k in reports.keys() if k != "baseline_classic"]
    best = None
    for m in cand_methods:
        rep = reports[m]
        key = (rep["recovered_candidates"], -rep["garbage_delta_vs_baseline"], -rep["avg_latency_sec"])
        if best is None or key > best[0]:
            best = (key, m)
    if best is not None:
        m = best[1]
        rep = reports[m]
        if rep["recovered_candidates"] > 0 and rep["garbage_delta_vs_baseline"] <= 0:
            verdict = "measurable_reserve_found"

    out = {
        "manifest": args.manifest,
        "records_total": len(records),
        "benchmark_table": reports,
        "seat_level": seat_reports,
        "source_quality_factors": dict(factor_counts),
        "best_candidate_method": best[1] if best else None,
        "verdict": verdict,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(out_path), "benchmark_table": reports, "best": out.get("best_candidate_method"), "verdict": verdict}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


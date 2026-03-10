#!/usr/bin/env python
"""Offline temporal nick consensus prototype on 8-max 1920x1080 video-domain."""

from __future__ import annotations

import argparse
import json
import os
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


def force_classic_only() -> None:
    os.environ["VISION_MODE"] = "classic_only"
    os.environ["ENABLE_VISION_FOR_NICKS"] = "false"
    os.environ["ENABLE_VISION_FOR_STACKS"] = "false"
    os.environ["ENABLE_VISION_FOR_PLAYERS_LEFT"] = "false"
    os.environ["ENABLE_VISION_FOR_POT"] = "false"
    os.environ["ENABLE_VISION_FOR_CHAT"] = "false"


def extract_keyframes(video_path: Path, out_dir: Path, step_sec: float, max_frames: int) -> List[Path]:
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
    return saved


def is_garbage_nick(nick: Optional[str]) -> bool:
    if not nick:
        return False
    n = nick.strip()
    if len(n) <= 3:
        return True
    if bool(re.fullmatch(r"[A-Z]{5,}", n)):
        return True
    if len(n) >= 14 and not re.search(r"\d", n):
        return True
    if bool(re.search(r"(.)\1\1\1", n.lower())):
        return True
    return False


def candidate_allowed(norm: Optional[str]) -> bool:
    if not norm:
        return False
    if len(norm) < 4 or len(norm) > 16:
        return False
    if bool(re.fullmatch(r"[A-Z]{5,}", norm)):
        return False
    has_lower = bool(re.search(r"[a-z]", norm))
    has_digit = bool(re.search(r"\d", norm))
    has_sep = bool(re.search(r"[_.-]", norm))
    return has_lower or has_digit or has_sep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", default="debug/temporal_nick_consensus")
    ap.add_argument("--step-sec", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=38)
    args = ap.parse_args()

    force_classic_only()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key_dir = out_dir / "keyframes"
    keyframes = extract_keyframes(Path(args.video), key_dir, args.step_sec, args.max_frames)
    frame_paths = [Path(args.reference)] + keyframes

    settings = load_vision_settings()
    settings.mode = "classic_only"  # type: ignore[assignment]
    settings.enabled_nicks = False
    settings.enabled_stacks = False
    settings.enabled_players_left = False
    settings.enabled_pot = False
    settings.enabled_chat = False
    parser = FrameParser(roi_template_path="roi-template-v2.json", debug_mode=False, vision_settings=settings)

    baseline_rows: List[Dict[str, Any]] = []
    seat_candidate_events: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    parse_elapsed: List[float] = []
    consensus_elapsed: List[float] = []

    for fi, fp in enumerate(frame_paths):
        t0 = time.time()
        fr = parser.parse(str(fp), frame_index=fi)
        parse_elapsed.append(time.time() - t0)

        img = cv2.imread(str(fp))
        if img is None:
            continue
        parser._select_roi_template_for_image(img)
        tpl = parser.roi_template

        seat_map = {s.seat_no: s for s in fr.seats}
        for seat in tpl.seats:
            seat_no = seat.get("seat_no")
            zones = tpl.get_all_seat_zones(seat_no)
            crop = parser._crop_roi(img, zones.get("name"), anchor="content")
            crop_ocr = parser._remap_content_bbox(crop, mode="text") if crop is not None else None
            quality = parser._nick_crop_quality(crop_ocr if crop_ocr is not None and crop_ocr.size > 0 else crop)
            cands: List[Dict[str, Any]] = []
            if quality not in {"low_contrast_dark", "low_contrast_flat", "weak_strokes", "empty"}:
                for cimg in (crop_ocr, crop):
                    if cimg is None or cimg.size == 0:
                        continue
                    r_text = parser.ocr_engine.read_text(cimg, mode="text")
                    if r_text.text:
                        n = parser._normalize_nick(r_text.text)
                        cands.append(
                            {
                                "raw": r_text.text,
                                "norm": n,
                                "conf": r_text.confidence,
                                "score": parser._nick_candidate_score(r_text.text, r_text.confidence),
                                "mode": "text",
                            }
                        )
                    r_def = parser.ocr_engine.read_text(cimg, mode="default")
                    if r_def.text:
                        n = parser._normalize_nick(r_def.text)
                        cands.append(
                            {
                                "raw": r_def.text,
                                "norm": n,
                                "conf": r_def.confidence,
                                "score": parser._nick_candidate_score(r_def.text, r_def.confidence),
                                "mode": "default",
                            }
                        )

            cands.sort(key=lambda x: x["score"], reverse=True)
            top = cands[0] if cands else None
            parser_nick = seat_map.get(seat_no).nick if seat_no in seat_map else None
            baseline_rows.append(
                {
                    "frame_index": fi,
                    "frame": fp.name,
                    "seat_no": seat_no,
                    "quality": quality,
                    "parser_nick": parser_nick,
                    "candidates": cands[:4],
                }
            )
            for c in cands:
                if c.get("norm"):
                    seat_candidate_events[seat_no].append(
                        {
                            "frame_index": fi,
                            "frame": fp.name,
                            "quality": quality,
                            "norm": c["norm"],
                            "raw": c["raw"],
                            "score": float(c["score"]),
                            "conf": float(c["conf"]),
                        }
                    )

    t_cons0 = time.time()
    # Build consensus per seat
    seat_consensus: Dict[int, Dict[str, Any]] = {}
    garbage_repeats: Dict[int, List[Tuple[str, int]]] = {}
    stable_weak_candidates: Dict[int, List[Tuple[str, int, float]]] = {}
    for seat_no, events in seat_candidate_events.items():
        by_norm: Dict[str, Dict[str, Any]] = {}
        for ev in events:
            n = ev["norm"]
            slot = by_norm.setdefault(n, {"count": 0, "score_sum": 0.0, "frames": set(), "qualities": Counter()})
            slot["count"] += 1
            slot["score_sum"] += float(ev["score"])
            slot["frames"].add(ev["frame_index"])
            slot["qualities"][ev["quality"]] += 1

        # classify repeating garbage
        rep_g = []
        rep_w = []
        for n, st in by_norm.items():
            cnt = int(st["count"])
            if cnt >= 2 and is_garbage_nick(n):
                rep_g.append((n, cnt))
            if cnt >= 2 and (not is_garbage_nick(n)) and candidate_allowed(n):
                rep_w.append((n, cnt, round(float(st["score_sum"]), 3)))
        garbage_repeats[seat_no] = sorted(rep_g, key=lambda x: x[1], reverse=True)[:5]
        stable_weak_candidates[seat_no] = sorted(rep_w, key=lambda x: (x[1], x[2]), reverse=True)[:5]

        # consensus select
        best_norm = None
        best_val = -1.0
        best_cnt = 0
        for n, st in by_norm.items():
            if not candidate_allowed(n):
                continue
            if is_garbage_nick(n):
                continue
            cnt = int(st["count"])
            score_sum = float(st["score_sum"])
            # cheap temporal score: repetition + accumulated score
            val = cnt * 1.0 + score_sum * 0.35
            if cnt >= 2 and val > best_val:
                best_val = val
                best_norm = n
                best_cnt = cnt
        if best_norm:
            seat_consensus[seat_no] = {
                "nick": best_norm,
                "support_count": best_cnt,
                "temporal_score": round(best_val, 3),
            }
    consensus_elapsed.append(time.time() - t_cons0)

    # apply consensus to fill missing only
    applied_rows = []
    for r in baseline_rows:
        seat_no = r["seat_no"]
        base_nick = r["parser_nick"]
        out_nick = base_nick
        source = "baseline"
        if out_nick is None and seat_no in seat_consensus:
            out_nick = seat_consensus[seat_no]["nick"]
            source = "temporal_consensus"
        applied_rows.append({**r, "nick_after": out_nick, "source": source})

    def summarize(rows: List[Dict[str, Any]], key: str) -> Dict[str, int]:
        vals = [r.get(key) for r in rows]
        miss = sum(1 for v in vals if v is None)
        garb = sum(1 for v in vals if is_garbage_nick(v))
        return {"nick_missing": miss, "garbage_buckets": garb}

    base_summary = summarize(applied_rows, "parser_nick")
    cons_summary = summarize(applied_rows, "nick_after")
    recovered = base_summary["nick_missing"] - cons_summary["nick_missing"]
    garbage_delta = cons_summary["garbage_buckets"] - base_summary["garbage_buckets"]

    report = {
        "video": args.video,
        "reference": args.reference,
        "frames_total": len(frame_paths),
        "seat_slots_total": len(applied_rows),
        "baseline_summary": base_summary,
        "consensus_summary": cons_summary,
        "recovered_candidates": recovered,
        "garbage_delta": garbage_delta,
        "seat_consensus": seat_consensus,
        "stable_weak_candidates_by_seat": stable_weak_candidates,
        "repeating_garbage_by_seat": garbage_repeats,
        "latency": {
            "parse_avg_sec": round(sum(parse_elapsed) / len(parse_elapsed), 3) if parse_elapsed else 0.0,
            "consensus_total_sec": round(sum(consensus_elapsed), 3),
            "consensus_per_frame_sec": round((sum(consensus_elapsed) / len(frame_paths)), 4) if frame_paths else 0.0,
        },
    }
    report_path = out_dir / "temporal_consensus_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "baseline": base_summary, "consensus": cons_summary, "recovered": recovered, "garbage_delta": garbage_delta, "latency": report["latency"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


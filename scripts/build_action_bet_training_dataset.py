#!/usr/bin/env python
"""Extract expected-actor action/bet ROI evidence for human labeling.

This is deliberately a dataset builder, not an action recognizer.  Chat-derived
event text is retained only as an explicitly non-authoritative diagnostic hint;
every ground-truth label starts as UNLABELED.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

import cv2
import numpy as np


ACTION_EVENT_TYPES = frozenset(
    {"folds", "checks", "calls", "bets", "raises_to", "all_in", "is_all_in"}
)
STREET_GROUPS = (
    ("PREFLOP", "preflop_events"),
    ("FLOP", "flop_events"),
    ("TURN", "turn_events"),
    ("RIVER", "river_events"),
)
PHASES = ("before_change", "first_changed", "strongest_changed", "after_stabilization")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _source_frame(event: Mapping[str, Any]) -> int | None:
    source = event.get("source") or {}
    value = source.get("source_frame_index")
    if value is None:
        value = source.get("merge_frame_pos")
        if value is not None:
            # merge_frame_pos is an ordinal in the current 2-second sampler.
            value = int(value) * 40
    return int(value) if value is not None else None


def collect_opportunities(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return unique expected-actor windows; never derive a label from chat."""

    hands = smoke["production_result"]["data"]["hand"]["assembled_hands"]
    merged: dict[tuple[int, str, int, int], dict[str, Any]] = {}
    for hand_index, hand in enumerate(hands, start=1):
        seat_map = {int(k): str(v) for k, v in (hand.get("seat_map") or {}).items()}
        for street, group in STREET_GROUPS:
            for event in hand.get(group) or []:
                if str(event.get("event_type") or "") not in ACTION_EVENT_TYPES:
                    continue
                seat = event.get("expected_actor_seat")
                frame = _source_frame(event)
                if seat is None or frame is None:
                    continue
                seat = int(seat)
                key = (hand_index, street, seat, frame)
                row = merged.setdefault(
                    key,
                    {
                        "hand": f"H{hand_index}",
                        "hand_index": hand_index,
                        "hand_id": hand.get("hand_id"),
                        "street": street,
                        "seat": seat,
                        "nick_if_known": seat_map.get(seat),
                        "center_frame": frame,
                        "expected_actor": True,
                        "chat_hints": [],
                    },
                )
                # Diagnostic only.  It must never populate label/amount fields.
                hint = {
                    "event_type": event.get("event_type"),
                    "amount": event.get("amount"),
                    "actor": event.get("actor"),
                    "source_frame_index": frame,
                }
                if hint not in row["chat_hints"]:
                    row["chat_hints"].append(hint)
    return sorted(merged.values(), key=lambda r: (r["center_frame"], r["seat"], r["street"]))


def _visual_stack_rows(observations: Iterable[Mapping[str, Any]]) -> dict[int, list[tuple[int, int]]]:
    result: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for observation in observations:
        frame = int(observation.get("source_frame_index") or 0)
        for seat in (observation.get("frame_result") or {}).get("seats") or []:
            value = seat.get("stack_chips")
            trusted = seat.get("stack_trusted") is not False
            if value is not None and trusted:
                result[int(seat["seat_no"])].append((frame, int(value)))
    return result


def _nearest_context(
    timeline: list[tuple[int, int]], center_frame: int, max_gap_frames: int
) -> tuple[int | None, int | None, int | None]:
    before = [row for row in timeline if row[0] <= center_frame and center_frame - row[0] <= max_gap_frames]
    after = [row for row in timeline if row[0] >= center_frame and row[0] - center_frame <= max_gap_frames]
    before_value = before[-1][1] if before else None
    after_value = after[0][1] if after else None
    delta = after_value - before_value if before_value is not None and after_value is not None else None
    return before_value, after_value, delta


def _anchor_context(hand: Mapping[str, Any], center_frame: int, seat: int) -> tuple[int | None, int | None]:
    anchors = ((hand.get("table_anchor_signals") or {}).get("by_merge_frame_pos") or {}).values()
    candidates = [a for a in anchors if a.get("source_frame_index") is not None]
    if not candidates:
        return None, None
    anchor = min(candidates, key=lambda a: abs(int(a["source_frame_index"]) - center_frame))
    bets = {int(k): int(v) for k, v in (anchor.get("bet_amount_by_seat") or {}).items()}
    return (max(bets.values()) if bets else None), bets.get(seat)


def _diff_metrics(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    a = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(a, b)
    return float(diff.mean() / 255.0), float(np.count_nonzero(diff >= 18) / diff.size)


def choose_phase_indices(crops: list[np.ndarray]) -> tuple[dict[str, int], list[dict[str, float]]]:
    if len(crops) < 2:
        return {phase: 0 for phase in PHASES}, [{"baseline_delta": 0.0, "previous_delta": 0.0, "changed_pixel_ratio": 0.0}]
    metrics: list[dict[str, float]] = []
    for index, crop in enumerate(crops):
        base_delta, ratio = _diff_metrics(crops[0], crop)
        previous_delta = 0.0 if index == 0 else _diff_metrics(crops[index - 1], crop)[0]
        metrics.append(
            {
                "baseline_delta": round(base_delta, 6),
                "previous_delta": round(previous_delta, 6),
                "changed_pixel_ratio": round(ratio, 6),
            }
        )
    changed = [i for i, m in enumerate(metrics[1:], start=1) if m["baseline_delta"] >= 0.014 or m["changed_pixel_ratio"] >= 0.05]
    first = changed[0] if changed else min(1, len(crops) - 1)
    strongest = max(range(first, len(crops)), key=lambda i: metrics[i]["baseline_delta"])
    stable = len(crops) - 1
    for index in range(strongest + 1, max(strongest + 1, len(crops) - 2)):
        if all(metrics[j]["previous_delta"] < 0.004 for j in range(index, min(index + 3, len(crops)))):
            stable = index
            break
    return {
        "before_change": max(0, first - 1),
        "first_changed": first,
        "strongest_changed": strongest,
        "after_stabilization": stable,
    }, metrics


def _load_rois(path: Path) -> dict[int, tuple[int, int, int, int]]:
    payload = load_json(path)
    result = {}
    for seat in range(1, 9):
        value = payload["seats"][f"seat{seat}"]["action_bet"]
        if not value or len(value) != 4:
            raise ValueError(f"Missing seat{seat}.action_bet in {path}")
        result[seat] = tuple(int(v) for v in value)
    return result


def _decode_window(cap: cv2.VideoCapture, frames: list[int], roi: tuple[int, int, int, int]) -> list[np.ndarray]:
    crops: list[np.ndarray] = []
    x1, y1, x2, y2 = roi
    for frame_index in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not decode source frame {frame_index}")
        crops.append(frame[y1:y2, x1:x2].copy())
    return crops


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    smoke = load_json(args.smoke_json)
    observations = load_json(args.frame_observations) if args.frame_observations.exists() else []
    opportunities = collect_opportunities(smoke)
    rois = _load_rois(args.roi_config)
    fps = float(smoke["video"]["fps"])
    total_frames = int(smoke["video"]["total_frames"])
    step_frames = max(1, round(float(args.refine_step_sec) * fps))
    radius_frames = max(step_frames, round(float(args.window_radius_sec) * fps))
    stack_rows = _visual_stack_rows(observations)
    hands = smoke["production_result"]["data"]["hand"]["assembled_hands"]

    samples_dir = args.dataset / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    samples: list[dict[str, Any]] = []
    try:
        for opportunity_index, opportunity in enumerate(opportunities, start=1):
            center = int(opportunity["center_frame"])
            start = max(0, center - radius_frames)
            end = min(total_frames - 1, center + radius_frames)
            frames = list(range(start, end + 1, step_frames))
            if center not in frames:
                frames.append(center)
                frames.sort()
            crops = _decode_window(cap, frames, rois[int(opportunity["seat"])])
            phase_indices, metrics = choose_phase_indices(crops)
            stack_before, stack_after, stack_delta = _nearest_context(
                stack_rows.get(int(opportunity["seat"]), []), center, round(fps * 4.1)
            )
            current_bet, contribution = _anchor_context(
                hands[int(opportunity["hand_index"]) - 1], center, int(opportunity["seat"])
            )
            opportunity_id = f"{opportunity['hand'].lower()}_{opportunity['street'].lower()}_s{opportunity['seat']}_f{center:06d}"
            for phase in PHASES:
                local_index = phase_indices[phase]
                source_frame = frames[local_index]
                sample_id = f"{opportunity_id}_{phase}"
                relative_path = Path("samples") / f"{sample_id}.png"
                if not cv2.imwrite(str(args.dataset / relative_path), crops[local_index]):
                    raise RuntimeError(f"Could not write {relative_path}")
                sample = {
                    "sample_id": sample_id,
                    "opportunity_id": opportunity_id,
                    "phase": phase,
                    "hand": opportunity["hand"],
                    "hand_id": opportunity["hand_id"],
                    "timestamp": round(source_frame / fps, 3),
                    "frame": source_frame,
                    "street": opportunity["street"],
                    "seat": int(opportunity["seat"]),
                    "nick_if_known": opportunity["nick_if_known"],
                    "expected_actor": True,
                    "roi_path": relative_path.as_posix(),
                    "roi_coordinates": list(rois[int(opportunity["seat"])]),
                    "stack_before": stack_before,
                    "stack_after": stack_after,
                    "stack_delta": stack_delta,
                    "stack_context_source": "visual_stack_ocr_frame_observations" if stack_before is not None or stack_after is not None else None,
                    "current_bet_before": current_bet,
                    "street_contribution_before": contribution,
                    "bet_context_source": "visual_table_anchor_snapshot" if current_bet is not None else None,
                    "label": "UNLABELED",
                    "amount_text": "",
                    "amount_value": None,
                    "confidence": None,
                    "notes": "",
                    "chat_hint": opportunity["chat_hints"],
                    "chat_hint_is_ground_truth": False,
                    "change_metrics": metrics[local_index],
                }
                samples.append(sample)
            if opportunity_index % 10 == 0:
                print(f"extracted {opportunity_index}/{len(opportunities)} opportunities", flush=True)
    finally:
        cap.release()

    payload = {
        "schema_version": "action-bet-training.v1",
        "dataset_name": args.dataset.name,
        "source_video": str(args.video.resolve()),
        "source_smoke_result": str(args.smoke_json.resolve()),
        "source_frame_observations": str(args.frame_observations.resolve()),
        "roi_config": str(args.roi_config.resolve()),
        "chat_used_as_ground_truth": False,
        "ground_truth_source": "human_labeler_only",
        "refinement": {"window_radius_sec": args.window_radius_sec, "step_sec": args.refine_step_sec},
        "opportunities": len(opportunities),
        "samples": samples,
    }
    atomic_dump(args.dataset / "labels.json", payload)
    report = build_report(payload, time.perf_counter() - started)
    atomic_dump(args.dataset / "report.json", report)
    (args.dataset / "README.md").write_text(report_markdown(report), encoding="utf-8")
    return report


def build_report(payload: Mapping[str, Any], elapsed_sec: float) -> dict[str, Any]:
    samples = list(payload.get("samples") or [])
    return {
        "total_samples": len(samples),
        "action_opportunities": int(payload.get("opportunities") or 0),
        "by_seat": dict(sorted(Counter(f"seat{s['seat']}" for s in samples).items())),
        "by_street": dict(sorted(Counter(str(s["street"]) for s in samples).items())),
        "by_label": dict(sorted(Counter(str(s["label"]) for s in samples).items())),
        "by_phase": dict(sorted(Counter(str(s["phase"]) for s in samples).items())),
        "samples_with_stack_context": sum(s.get("stack_before") is not None or s.get("stack_after") is not None for s in samples),
        "samples_with_bet_context": sum(s.get("current_bet_before") is not None for s in samples),
        "chat_used_as_ground_truth": False,
        "elapsed_sec": round(elapsed_sec, 3),
    }


def report_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# action_bet training dataset: smoke_01",
        "",
        f"- Samples: {report['total_samples']}",
        f"- Expected-actor opportunities: {report['action_opportunities']}",
        f"- Visual stack context: {report['samples_with_stack_context']}",
        f"- Visual bet context: {report['samples_with_bet_context']}",
        "- Chat used as ground truth: NO",
        "- Labels: UNLABELED until assigned by a human",
        "",
        "## Counts",
        "",
        f"- By seat: {json.dumps(report['by_seat'], ensure_ascii=False)}",
        f"- By street: {json.dumps(report['by_street'], ensure_ascii=False)}",
        f"- By phase: {json.dumps(report['by_phase'], ensure_ascii=False)}",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=Path("video/hand_epoch_smoke/smoke_01.mkv"))
    parser.add_argument("--smoke-json", type=Path, default=Path("debug/expected_actor_smoke01_20260814.json"))
    parser.add_argument(
        "--frame-observations",
        type=Path,
        default=Path("debug/expected_actor_smoke01_20260814_profile_final/frame_observations.json"),
    )
    parser.add_argument("--roi-config", type=Path, default=Path("config/manual_roi_8max_1920x1080.json"))
    parser.add_argument("--dataset", type=Path, default=Path("debug/action_bet_training_smoke01"))
    parser.add_argument("--window-radius-sec", type=float, default=1.0)
    parser.add_argument("--refine-step-sec", type=float, default=0.1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_dataset(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Build a compact per-seat showdown timeline from a smoke_01 run."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.vision.showdown_overlay import normalize_displayed_hand_class


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-json", type=Path, required=True)
    parser.add_argument("--frame-observations", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    smoke = _load(args.smoke_json)
    frame_rows = _load(args.frame_observations)
    hands = (
        smoke.get("production_result", {})
        .get("data", {})
        .get("hand", {})
        .get("assembled_hands", [])
    )
    timeline: list[dict[str, Any]] = []
    for hand_ordinal, hand in enumerate(hands, 1):
        for raw in list(hand.get("visual_showdown_observations") or []):
            row = dict(raw)
            if not row.get("hand_class"):
                row["hand_class"] = normalize_displayed_hand_class(
                    str(row.get("raw_info_bar_ocr") or "")
                )
            row["hand_ordinal"] = hand_ordinal
            timeline.append(row)
    timeline.sort(
        key=lambda row: (
            int(row.get("first_frame_index") or row.get("frame_index") or -1),
            int(row.get("seat_no") or -1),
        )
    )

    candidate_only: list[dict[str, Any]] = []
    released: list[dict[str, Any]] = []
    stack_protection_violations: list[dict[str, Any]] = []
    for sample in frame_rows:
        frame = int(sample.get("source_frame_index") or 0)
        result = dict(sample.get("frame_result") or {})
        meta = dict(result.get("parser_meta") or {})
        debug = dict(meta.get("showdown_overlay_debug") or {})
        for seat, row in dict(debug.get("by_seat") or {}).items():
            if bool(row.get("ocr_performed")) and row.get("interpreted_state") == "NONE":
                candidate_only.append({"frame_index": frame, "seat_no": int(seat)})
        if debug.get("released_seats"):
            seats = {int(row["seat_no"]): row for row in list(result.get("seats") or [])}
            released.append({
                "frame_index": frame,
                "seats": [
                    {
                        "seat_no": int(seat),
                        "stack_chips": (seats.get(int(seat)) or {}).get("stack_chips"),
                        "stack_trusted": bool((seats.get(int(seat)) or {}).get("stack_trusted")),
                    }
                    for seat in debug.get("released_seats") or []
                ],
            })
        seats = {int(row["seat_no"]): row for row in list(result.get("seats") or [])}
        for observation in list(result.get("showdown_overlays") or []):
            seat_no = int(observation.get("seat_no") or 0)
            seat = seats.get(seat_no) or {}
            contaminated = {
                key: seat.get(key)
                for key in ("stack_chips", "stack_bb", "sizing_chips", "sizing_bb")
                if seat.get(key) is not None
            }
            if contaminated:
                stack_protection_violations.append({
                    "frame_index": frame,
                    "seat_no": seat_no,
                    "published_numeric_fields": contaminated,
                })

    state_counts = Counter(str(row.get("state") or "") for row in timeline)
    report = {
        "source_smoke": str(args.smoke_json.resolve()),
        "source_frame_observations": str(args.frame_observations.resolve()),
        "performance": smoke.get("performance") or {},
        "logical_observations": len(timeline),
        "unique_occurrence_ids": len({str(row.get("occurrence_id") or "") for row in timeline}),
        "state_counts": dict(sorted(state_counts.items())),
        "timeline": timeline,
        "rejected_action_label_candidates": candidate_only,
        "released_seat_resampling": released,
        "stack_protection_violations": stack_protection_violations,
    }
    _dump(args.out_json, report)

    perf = report["performance"]
    md = [
        "# smoke_01 showdown overlay timeline",
        "",
        f"- Logical observations: {report['logical_observations']}; unique occurrence IDs: {report['unique_occurrence_ids']}",
        f"- States: `{report['state_counts']}`",
        f"- Rejected ordinary action-label candidates: {len(candidate_only)}",
        f"- Stack/sizing publication violations while covered: {len(stack_protection_violations)}",
        f"- Runtime: {float(perf.get('wall_time_sec') or 0):.3f} s; RTF: {float(perf.get('real_time_factor') or 0):.6f}",
        "",
        "| Hand | Frame | Time | Seat | Player | State | Hand class | Equity | Split | Occurrence |",
        "|---:|---:|---:|---:|---|---|---|---:|---|---|",
    ]
    for row in timeline:
        md.append(
            "| {hand} | {frame} | {time} | {seat} | {player} | {state} | {hand_class} | {equity} | {split} | `{occurrence}` |".format(
                hand=row.get("hand_ordinal"),
                frame=row.get("frame_index"),
                time=row.get("timestamp_sec"),
                seat=row.get("seat_no"),
                player=row.get("player") or "UNKNOWN",
                state=row.get("state"),
                hand_class=row.get("hand_class") or "UNRESOLVED",
                equity=row.get("equity_percent") if row.get("equity_percent") is not None else "",
                split="yes" if row.get("split_marker") else "no",
                occurrence=row.get("occurrence_id"),
            )
        )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "json": str(args.out_json.resolve()),
        "markdown": str(args.out_md.resolve()),
        "logical_observations": len(timeline),
        "stack_protection_violations": len(stack_protection_violations),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

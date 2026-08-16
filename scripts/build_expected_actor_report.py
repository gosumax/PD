#!/usr/bin/env python
"""Build a readable expected-actor and math comparison report."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any


EVENT_GROUPS = (
    "preflop_events",
    "flop_events",
    "turn_events",
    "river_events",
)


def _actor_unresolved(hand: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        row
        for row in hand.get("unresolved_items") or []
        if str(row.get("kind") or "").startswith("unresolved_actor")
    ]


def _impossible(hand: dict[str, Any]) -> list[dict[str, Any]]:
    return list(
        ((hand.get("rules_validation") or {}).get("transitions") or {}).get(
            "impossible_observed"
        )
        or []
    )


def _stamp(event: dict[str, Any], fps: float) -> str:
    frame = (event.get("source") or {}).get("source_frame_index")
    if frame is None:
        return str((event.get("source") or {}).get("timestamp") or "UNKNOWN")
    seconds = float(frame) / fps
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--math", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    smoke = json.loads(args.smoke.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    math = json.loads(args.math.read_text(encoding="utf-8"))
    hands = smoke["production_result"]["data"]["hand"]["assembled_hands"]
    old_hands = baseline["production_result"]["data"]["hand"]["assembled_hands"]
    math_hands = math.get("math_hands") or []
    fps = float(smoke["video"]["fps"])

    old_unresolved = sum(len(_actor_unresolved(hand)) for hand in old_hands)
    new_unresolved = sum(len(_actor_unresolved(hand)) for hand in hands)
    old_impossible = sum(len(_impossible(hand)) for hand in old_hands)
    new_impossible = sum(len(_impossible(hand)) for hand in hands)
    unresolved_types = Counter(
        str(row.get("event_type") or "UNKNOWN")
        for hand in hands
        for row in _actor_unresolved(hand)
    )

    actor_totals: Counter[str] = Counter()
    per_hand: list[dict[str, Any]] = []
    md: list[str] = [
        "# Deterministic expected-actor smoke_01 report",
        "",
        "## Before / after",
        "",
        f"- Unresolved actors: {old_unresolved} -> {new_unresolved}",
        f"- Impossible transitions: {old_impossible} -> {new_impossible}",
        f"- Math statuses: {json.dumps((math.get('math_summary') or {}).get('statuses') or {}, ensure_ascii=False)}",
        f"- Wall time: {smoke['performance']['wall_time_sec']:.3f} s",
        f"- RTF: {smoke['performance']['real_time_factor']:.6f}",
        f"- Video duration: {smoke['performance']['video_duration_sec']:.3f} s",
        "",
        "Remaining unresolved actor event types: "
        + ", ".join(f"{key}={value}" for key, value in sorted(unresolved_types.items())),
        "",
    ]

    for index, hand in enumerate(hands, 1):
        actor_report = hand.get("expected_actor_report") or {}
        for key in (
            "resolved_by_chat",
            "resolved_by_expected_order_evidence",
            "contradictions",
            "illegal_actor_candidates_rejected",
            "multiple_roi_ambiguities_resolved",
        ):
            actor_totals[key] += int(actor_report.get(key) or 0)
        math_status = (
            math_hands[index - 1].get("math_status")
            if index <= len(math_hands)
            else "UNRESOLVED"
        )
        hand_row = {
            "hand": index,
            "hand_id": hand.get("hand_id"),
            "button_seat": hand.get("button_seat"),
            "actor_metrics": {
                key: actor_report.get(key)
                for key in (
                    "resolved_by_chat",
                    "resolved_by_expected_order_evidence",
                    "contradictions",
                    "illegal_actor_candidates_rejected",
                    "multiple_roi_ambiguities_resolved",
                )
            },
            "unresolved_actors": len(_actor_unresolved(hand)),
            "impossible_transitions": len(_impossible(hand)),
            "math_status": math_status,
            "actions": [],
        }
        md += [f"## H{index}", "", f"Button: seat{hand.get('button_seat')}; math: {math_status}", ""]
        for group in EVENT_GROUPS:
            street = group.replace("_events", "").upper()
            rows = [
                row
                for row in hand.get(group) or []
                if str(row.get("event_type") or "")
                in {"folds", "checks", "calls", "bets", "raises_to", "is_all_in"}
            ]
            if not rows:
                continue
            md += [f"### {street}", ""]
            for event in rows:
                evidence = dict(event.get("actor_evidence") or {})
                action = {
                    "timestamp": _stamp(event, fps),
                    "street": street.lower(),
                    "expected_seat": event.get("expected_actor_seat"),
                    "expected_actor": event.get("expected_actor"),
                    "actor_seat": event.get("actor_seat"),
                    "actor": event.get("actor"),
                    "event_type": event.get("event_type"),
                    "amount": event.get("amount"),
                    "status": event.get("actor_confidence_status"),
                    "support": {
                        "expected_order": event.get("expected_actor_seat") is not None,
                        "chat": evidence.get("chat_actor"),
                        "action_bet_roi": evidence.get("expected_roi_changed"),
                        "roi_candidates": evidence.get("roi_actor_candidates") or [],
                        "stack_delta": evidence.get("expected_stack_delta"),
                        "math_possible": bool(evidence.get("math_possible_actor_candidates")),
                    },
                }
                hand_row["actions"].append(action)
                amount = f" {event.get('amount')}" if event.get("amount") is not None else ""
                support = ["expected_order"]
                if evidence.get("chat_actor"):
                    support.append("chat")
                if evidence.get("expected_roi_changed"):
                    support.append("action_bet_ROI")
                if evidence.get("expected_stack_delta") is not None:
                    support.append("stack_delta")
                if evidence.get("math_possible_actor_candidates"):
                    support.append("math")
                md.append(
                    f"- {_stamp(event, fps)} expected seat{event.get('expected_actor_seat')}; "
                    f"seat{event.get('actor_seat')} / {event.get('actor')}: "
                    f"{event.get('event_type')}{amount} [{event.get('actor_confidence_status')}] "
                    f"({'+'.join(support)})"
                )
            md.append("")
        per_hand.append(hand_row)

    summary = {
        "baseline": {
            "unresolved_actors": old_unresolved,
            "impossible_transitions": old_impossible,
            "math_statuses": {"MATH_CONTRADICTED": 7},
        },
        "current": {
            "unresolved_actors": new_unresolved,
            "unresolved_actor_event_types": dict(sorted(unresolved_types.items())),
            "impossible_transitions": new_impossible,
            "math_statuses": (math.get("math_summary") or {}).get("statuses") or {},
            "actor_metrics": dict(actor_totals),
            "performance": smoke.get("performance") or {},
        },
        "hands": per_hand,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "expected_actor_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "expected_actor_report.md").write_text(
        "\n".join(md), encoding="utf-8"
    )
    print(json.dumps(summary["current"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

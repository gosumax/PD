#!/usr/bin/env python
"""Build the human-readable post-run audit from a canonical smoke artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


GT_STARTS = [10.0, 40.0, 61.0, 106.0, 123.0, 159.0, 203.0, 240.0, 340.0]
EVENT_GROUPS = (
    "forced_bets", "preflop_events", "flop_events", "turn_events",
    "river_events", "showdown_events", "winner_events",
)


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stamp(sec: float | None) -> str:
    if sec is None:
        return "UNKNOWN"
    minutes, seconds = divmod(sec, 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def events(hand: dict[str, Any]) -> list[dict[str, Any]]:
    return [event for key in EVENT_GROUPS for event in (hand.get(key) or [])]


def source_sec(event: dict[str, Any], fps: float) -> float | None:
    frame = (event.get("source") or {}).get("source_frame_index")
    return None if frame is None else float(frame) / fps


def describe_event(event: dict[str, Any], fps: float) -> str:
    actor = event.get("actor") or event.get("actor_raw") or "ACTOR UNCERTAIN"
    action = str(event.get("event_type") or "UNKNOWN ACTION").replace("_", " ")
    amount = event.get("amount")
    cards = " ".join(event.get("cards") or [])
    bits = [stamp(source_sec(event, fps)), str(actor), action]
    if amount is not None:
        bits.append(str(amount))
    if cards:
        bits.append(f"[{cards}]")
    if event.get("inferred"):
        bits.append("LOW CONFIDENCE / INFERRED")
    if not event.get("actor_resolved", True):
        bits.append("ACTOR UNCERTAIN")
    if event.get("amount") is None and action in {"calls", "bets", "raises to"}:
        bits.append("UNKNOWN SIZE")
    return " — ".join(bits)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    payload = json.loads((directory / "full_result.json").read_text(encoding="utf-8"))
    root_hand = payload["production_result"]["data"]["hand"]
    hands = root_hand.get("assembled_hands") or []
    fps = float(payload["video"]["fps"])
    perf = payload["performance"]
    profile = json.loads((directory / "performance_profile.json").read_text(encoding="utf-8"))
    state = perf.get("state_aware_profile") or {}
    nick = state.get("nick_identity_validator") or {}

    starts: list[float | None] = []
    ends: list[float | None] = []
    hand_rows: list[dict[str, Any]] = []
    md: list[str] = ["# Hand-by-hand canonical parser audit", ""]
    for index, hand in enumerate(hands, 1):
        hand_events = events(hand)
        times = [value for value in (source_sec(e, fps) for e in hand_events) if value is not None]
        start = min(times) if times else None
        end = max(times) if times else None
        starts.append(start)
        ends.append(end)
        violations = hand.get("structural_violation_codes") or []
        unresolved = hand.get("unresolved_items") or []
        flags = hand.get("confidence_flags") or {}
        readable = not violations and not unresolved
        md += [f"## HAND {index}", "", f"TIME: {stamp(start)}–{stamp(end)}; duration: {round(end-start,1) if start is not None and end is not None else 'UNKNOWN'} s", ""]
        seat_map = hand.get("seat_map") or {}
        stacks = hand.get("starting_stacks") or {}
        bb = (hand.get("blinds") or {}).get("big_blind")
        md += [f"TABLE: {len(hand.get('active_players_at_hand_start') or seat_map)} occupied seats", "", "ROSTER:", ""]
        for seat, player in sorted(seat_map.items(), key=lambda pair: int(pair[0])):
            stack = stacks.get(player)
            stack_text = "UNKNOWN STACK" if stack is None else f"{stack} chips" + (f" / {stack / bb:.1f} BB" if bb else "")
            md.append(f"- Seat {seat} — {player or 'UNKNOWN NICK'} — {stack_text} — position UNKNOWN")
        md += ["", f"FORCED BETS: ante={hand.get('ante') if hand.get('ante') is not None else 'UNKNOWN'}; SB={(hand.get('blinds') or {}).get('small_blind', 'UNKNOWN')}; BB={bb or 'UNKNOWN'}", ""]
        for title, key in (("PREFLOP", "preflop_events"), ("FLOP", "flop_events"), ("TURN", "turn_events"), ("RIVER", "river_events"), ("SHOWDOWN", "showdown_events"), ("HAND END", "winner_events")):
            rows = hand.get(key) or []
            md += [f"{title}:", ""]
            if rows:
                md.extend(f"{ordinal}. {describe_event(event, fps)}" for ordinal, event in enumerate(rows, 1))
            else:
                md.append("- POSSIBLE MISSED ACTION / no reliable parser events")
            md.append("")
        problems = []
        if violations:
            problems.append("STRUCTURAL CONFLICT: " + ", ".join(violations))
        if unresolved:
            problems.append(f"LOW CONFIDENCE: {len(unresolved)} unresolved items")
        if flags.get("has_inferred_events"):
            problems.append("LOW CONFIDENCE: inferred events present")
        if not hand.get("winner_events"):
            problems.append("UNKNOWN winner/pot")
        md += ["Простыми словами: парсер выделил эту раздачу, но восстановление неполное. " + ("; ".join(problems) if problems else "Последовательность выглядит согласованной."), ""]
        hand_rows.append({
            "hand": index, "id": hand.get("hand_id"), "start_sec": start, "end_sec": end,
            "players": len(hand.get("active_players_at_hand_start") or []),
            "actions": len(hand_events), "showdown": bool(hand.get("showdown_events")),
            "winner": bool(hand.get("winner_events")), "fully_readable": readable,
            "unresolved_items": len(unresolved), "structural_violations": violations,
        })

    (directory / "hands_human_readable.md").write_text("\n".join(md), encoding="utf-8")
    parsed_for_gt = starts[1:] if starts and starts[0] == 0.0 else starts
    comparisons = []
    for ordinal, expected in enumerate(GT_STARTS):
        parsed = parsed_for_gt[ordinal] if ordinal < len(parsed_for_gt) else None
        delta = None if parsed is None else round(parsed - expected, 3)
        comparisons.append({"gt": f"H{ordinal+1}", "expected_sec": expected, "parsed_sec": parsed, "delta_sec": delta, "result": "PASS" if delta is not None and abs(delta) <= 1.0 else "FAIL"})
    boundary = {
        "tolerance_sec": 1.0, "comparison": comparisons,
        "false_starts": [0.0] if starts and starts[0] == 0.0 else [],
        "missed_hands": max(0, len(GT_STARTS) - len(parsed_for_gt)),
        "raw_shadow_epochs": len(payload.get("detected_hand_epochs") or []),
        "assembled_hands": len(hands),
    }
    dump(directory / "boundary_comparison.json", boundary)

    problems = []
    for row in hand_rows:
        for code in row["structural_violations"]:
            problems.append({"hand": row["hand"], "timestamp_sec": row["start_sec"], "parser_output": code, "why_suspicious": "assembler emitted a structural violation", "likely_layer": "hand assembly"})
    problems.append({"hand": None, "timestamp_sec": None, "parser_output": f"{boundary['raw_shadow_epochs']} shadow epochs for 9 assembled hands", "why_suspicious": "replayed forced bets repeatedly start epochs", "likely_layer": "dedup/boundary"})
    dump(directory / "parser_problems.json", problems[:10])

    ocr = {
        "instrumentation_note": "Per-call OCR timer reported disabled/zero in final pipeline profile; state-aware counters below are authoritative for logical read decisions, but OCR wall time is unavailable.",
        "ocr_profile": perf.get("ocr_profile"),
        "nick": {key: nick.get(key) for key in (
            "nick_ocr_calls", "nick_first_resolutions", "nick_unresolved_retries",
            "nick_safe_reuses", "nick_visual_change_rereads", "nick_possible_occupant_changes",
            "nick_true_occupant_transitions", "nick_temporary_occlusions",
        )},
        "entities": state.get("entities"),
    }
    dump(directory / "ocr_counters.json", ocr)

    summary_lines = ["# Full smoke post-path-fix report", "", "## Performance", "", f"- Duration: {perf['video_duration_sec']} s; FPS: {fps}; source frames: {payload['video']['total_frames']}; sampled: {perf['extracted_sampled_frames']}", f"- Wall: {perf['wall_time_sec']:.3f} s; probe: {perf.get('video_probe_sec', 0):.3f} s; extraction: {perf['frame_extraction_sec']:.3f} s; parser: {perf['pipeline_parse_sec']:.3f} s; RTF: {perf['real_time_factor']:.6f}", f"- Sample cost avg/median/p95/max: {profile['sample_time_sec']['average']}/{profile['sample_time_sec']['median']}/{profile['sample_time_sec']['p95']}/{profile['sample_time_sec']['maximum']} s", "", "## Hands", "", f"- Assembled: {len(hands)}; fully readable: {sum(r['fully_readable'] for r in hand_rows)}; with structural conflicts: {sum(bool(r['structural_violations']) for r in hand_rows)}; with showdown observations: {sum(r['showdown'] for r in hand_rows)}; with winner: {sum(r['winner'] for r in hand_rows)}", "", "| Hand | Start | End | Players | Actions | Showdown | Confidence | Problems |", "|---|---:|---:|---:|---:|---|---|---|" ]
    for row in hand_rows:
        confidence = "LOW" if row["unresolved_items"] or row["structural_violations"] else "OK"
        problem = ", ".join(row["structural_violations"]) or ("UNKNOWN fields" if row["unresolved_items"] else "")
        summary_lines.append(f"| {row['hand']} | {stamp(row['start_sec'])} | {stamp(row['end_sec'])} | {row['players']} | {row['actions']} | {'yes' if row['showdown'] else 'no'} | {confidence} | {problem} |")
    summary_lines += ["", "## Boundary accuracy", "", "| GT | Expected | Parsed | Delta | Result |", "|---|---:|---:|---:|---|"]
    for row in comparisons:
        summary_lines.append(f"| {row['gt']} | {stamp(row['expected_sec'])} | {stamp(row['parsed_sec'])} | {row['delta_sec']} | {row['result']} |")
    summary_lines += ["", "See `hands_human_readable.md` for every emitted event and visible uncertainty."]
    (directory / "report.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

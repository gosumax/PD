#!/usr/bin/env python
"""Build the smoke_02 stack baseline artifacts from a completed diagnostic run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable


ACTION_TYPES = {"folds", "checks", "calls", "bets", "raises", "raises_to", "all_in"}
FORCED_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind", "ante_set"}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stamp(sec: float | None) -> str:
    if sec is None:
        return "UNKNOWN"
    minutes, seconds = divmod(float(sec), 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def source_sec(event: dict[str, Any], fps: float) -> float | None:
    frame = (event.get("source") or {}).get("source_frame_index")
    return None if frame is None else float(frame) / fps


def stable_runs(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for row in rows:
        value = row.get("stack")
        if value is None:
            continue
        if runs and runs[-1]["value"] == value:
            runs[-1]["end_sec"] = row["time_sec"]
            runs[-1]["observations"] += 1
        else:
            runs.append({
                "value": value,
                "start_sec": row["time_sec"],
                "end_sec": row["time_sec"],
                "observations": 1,
            })
    return runs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    full = load(directory / "full_result.json")
    observations = load(directory / "frame_observations.json")
    fps = float(full["video"]["fps"])
    epochs = list(full.get("detected_hand_epochs") or [])
    signature_log = list((full.get("shadow") or {}).get("blind_signature_log") or [])
    signature_by_frame = {
        int(row["timestamp_frame"]): row
        for row in signature_log
        if row.get("decision") == "CHANGED"
    }

    boundary_rows: list[dict[str, Any]] = []
    for epoch in epochs:
        start_frame = int(epoch["start_absolute_source_frame"])
        signature = signature_by_frame.get(start_frame, {})
        boundary_rows.append({
            "hand": int(epoch["ordinal"]),
            "start_sec": epoch.get("start_sec"),
            "end_sec": epoch.get("end_sec"),
            "duration_sec": (
                None if epoch.get("end_sec") is None
                else round(float(epoch["end_sec"]) - float(epoch["start_sec"]), 3)
            ),
            "boundary_type": (
                "PARTIAL_STREAM_START" if epoch.get("start_partial")
                else signature.get("signature_type", "UNKNOWN")
            ),
            "sb": {
                "actor": signature.get("sb_actor"),
                "amount": signature.get("sb_amount"),
            },
            "bb": {
                "actor": signature.get("bb_actor"),
                "amount": signature.get("bb_amount"),
            },
            "confidence": epoch.get("confidence"),
            "partial_first": bool(epoch.get("start_partial")),
            "partial_last": epoch.get("end_sec") is None,
            "start_boundary_reasons": epoch.get("start_boundary_reasons") or [],
        })
    boundary_payload = {
        "accepted_epoch_count": len(boundary_rows),
        "partial_first": boundary_rows[0] if boundary_rows else None,
        "full_accepted_epochs": [row for row in boundary_rows if not row["partial_first"] and not row["partial_last"]],
        "partial_last": boundary_rows[-1] if boundary_rows and boundary_rows[-1]["partial_last"] else None,
        "bb_only_candidates": (full.get("shadow") or {}).get("blind_signature_counters", {}).get("blind_signature_bb_only_candidates", 0),
        "bb_only_accepted": (full.get("shadow") or {}).get("blind_signature_counters", {}).get("blind_signature_bb_only_accepted", 0),
        "boundaries": boundary_rows,
        "baseline_warning": "Accepted boundaries include actor-OCR spelling drift and therefore do not map one-to-one to poker hands.",
    }
    dump(directory / "boundaries.json", boundary_payload)

    first_epoch = next(
        (row for row in boundary_rows if not row["partial_first"] and not row["partial_last"]),
        None,
    )
    if first_epoch is None:
        raise RuntimeError("No complete accepted HandEpoch interval")
    first_start = float(first_epoch["start_sec"])
    first_end = float(first_epoch["end_sec"])
    # Context continues through the first accepted boundary with a genuinely
    # different blind-seat rotation. This is diagnostic labeling only.
    context_end = first_end
    first_sb = first_epoch["sb"].get("actor")
    first_bb = first_epoch["bb"].get("actor")
    for row in boundary_rows:
        if float(row["start_sec"]) <= first_start or row["boundary_type"] != "SB_BB":
            continue
        if row["sb"].get("actor") != first_sb and row["bb"].get("actor") != first_bb:
            context_end = float(row["start_sec"])
            break

    stack_timeline: list[dict[str, Any]] = []
    nick_timeline: list[dict[str, Any]] = []
    for sample in observations:
        time_sec = float(sample["source_timestamp_sec"])
        frame = sample["frame_result"]
        seats = {int(row["seat_no"]): row for row in frame.get("seats") or []}
        profile = (frame.get("parser_meta") or {}).get("nick_profile") or {}
        stack_rows = {int(row["seat_no"]): row for row in profile.get("stack_transition_rows") or []}
        for seat_no in range(1, 9):
            seat = seats.get(seat_no, {})
            diag = stack_rows.get(seat_no, {})
            candidates = list(diag.get("raw_candidates") or [])
            raw_texts = list(dict.fromkeys(str(row.get("raw_text") or "") for row in candidates if str(row.get("raw_text") or "")))
            parsed_candidates = list(dict.fromkeys(row.get("normalized_value") for row in candidates if row.get("normalized_value") is not None))
            resolved = seat.get("stack_chips")
            stack_timeline.append({
                "time_sec": time_sec,
                "source_frame": int(sample["source_frame_index"]),
                "seat": seat_no,
                "raw_nick": seat.get("nick_raw"),
                "canonical_nick": seat.get("nick"),
                "raw_stack": " | ".join(raw_texts),
                "raw_parsed_candidates": parsed_candidates,
                "stack": resolved,
                "confidence": diag.get("candidate_conf", seat.get("confidence_score")),
                "reader_source": diag.get("candidate_source") or "NO_STACK_PROFILE_ROW",
                "success": resolved is not None,
                "reason": diag.get("missing_reason") or diag.get("stack_state") or ("resolved_frame_output" if resolved is not None else "UNKNOWN"),
                "raw_candidates": candidates,
                "within_first_accepted_epoch": first_start <= time_sec < first_end,
                "within_first_hand_diagnostic_context": first_start <= time_sec < context_end,
            })
            nick_timeline.append({
                "time_sec": time_sec,
                "seat": seat_no,
                "raw_nick": seat.get("nick_raw"),
                "canonical_nick": seat.get("nick"),
            })
    dump(directory / "raw_stack_timeline.json", stack_timeline)

    first_sample = next(row for row in observations if float(row["source_timestamp_sec"]) >= first_start)
    roster_rows = []
    for seat in first_sample["frame_result"].get("seats") or []:
        roster_rows.append({
            "seat": seat.get("seat_no"),
            "raw_nick": seat.get("nick_raw"),
            "canonical_nick": seat.get("nick"),
            "starting_stack": seat.get("stack_chips"),
            "confidence": seat.get("confidence_score"),
            "position": "UNKNOWN",
            "screen_position": seat.get("position_name"),
        })
    roster_payload = {
        "selected_accepted_epoch": {"start_sec": first_start, "end_sec": first_end},
        "selection_status": "INVALID_BOUNDARY_FRAGMENT",
        "diagnostic_context_end_sec": context_end,
        "occupied_seats": sum(1 for row in roster_rows if row["canonical_nick"] or row["starting_stack"] is not None),
        "ante": 300,
        "sb": first_epoch["sb"],
        "bb": first_epoch["bb"],
        "positions": "UNKNOWN",
        "rows": roster_rows,
        "warning": "At the accepted start, action overlays cover several stack/name ROIs; several values are history/cache reuse, not fresh OCR.",
    }

    chat_rows: list[dict[str, Any]] = []
    for sample in observations:
        time_sec = float(sample["source_timestamp_sec"])
        if not (first_start <= time_sec < context_end):
            continue
        context = sample["frame_result"].get("table_context") or {}
        for event in context.get("chat_events") or []:
            chat_rows.append({
                "time_sec": time_sec,
                "raw_text": event.get("raw_line"),
                "normalized_text": event.get("normalized_line"),
                "actor": event.get("nick_resolved") or event.get("nick_raw"),
                "action": event.get("event_type"),
                "amount": event.get("amount"),
                "confidence": event.get("parse_confidence"),
                "replay": bool(event.get("is_duplicate_line")),
                "source": "table_context.chat_events",
                "is_new_line": bool(event.get("is_new_line")),
            })
    dump(directory / "raw_chat_timeline.json", chat_rows)

    assembled = ((full["production_result"]["data"].get("hand") or {}).get("assembled_hands") or [])
    first_assembled = assembled[0] if assembled else {}
    roster_payload["production_assembled_snapshot"] = {
        "seat_map": first_assembled.get("seat_map") or {},
        "starting_stacks": first_assembled.get("starting_stacks") or {},
        "active_players": first_assembled.get("active_players_at_hand_start") or [],
    }
    dump(directory / "first_hand_roster.json", roster_payload)
    canonical = list(first_assembled.get("preflop_events") or [])
    dump(directory / "canonical_preflop.json", canonical)

    by_seat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in stack_timeline:
        by_seat[int(row["seat"])].append(row)
    stability_rows = []
    for seat_no, rows in sorted(by_seat.items()):
        valid = [row for row in rows if row.get("stack") is not None]
        values = [int(row["stack"]) for row in valid]
        runs = stable_runs(valid)
        stable = [row for row in runs if int(row["observations"]) >= 2]
        transitions = []
        for before, after in zip(stable, stable[1:]):
            delta = int(before["value"]) - int(after["value"])
            suspicious = (
                min(int(before["value"]), int(after["value"])) < 100
                or max(int(before["value"]), int(after["value"])) > 5 * max(1, min(int(before["value"]), int(after["value"])))
            )
            transitions.append({
                "time_sec": after["start_sec"],
                "before": before["value"],
                "after": after["value"],
                "delta": delta,
                "direction": "decrease" if delta > 0 else "increase" if delta < 0 else "same",
                "suspicious_jump": suspicious,
            })
        modes = Counter(values).most_common(5)
        raw_variants = Counter(str(row.get("raw_nick") or "") for row in nick_timeline if row["seat"] == seat_no and row.get("raw_nick"))
        canon_variants = Counter(str(row.get("canonical_nick") or "") for row in nick_timeline if row["seat"] == seat_no and row.get("canonical_nick"))
        stability_rows.append({
            "seat": seat_no,
            "canonical_nick_mode": canon_variants.most_common(1)[0][0] if canon_variants else None,
            "observations": len(rows),
            "valid": len(valid),
            "modal_values": [{"value": value, "count": count} for value, count in modes],
            "distinct_values": len(set(values)),
            "plausible_decreases": sum(1 for row in transitions if row["delta"] > 0 and not row["suspicious_jump"]),
            "increases": sum(1 for row in transitions if row["delta"] < 0),
            "obvious_ocr_jumps": sum(1 for row in transitions if row["suspicious_jump"]),
            "longest_stable_run": max((int(row["observations"]) for row in runs), default=0),
            "stable_transitions": transitions,
            "nick_raw_variants": [{"value": value, "count": count} for value, count in raw_variants.most_common(10)],
            "nick_canonical_variants": [{"value": value, "count": count} for value, count in canon_variants.most_common(10)],
            "nick_conflicts": max(0, len(canon_variants) - 1),
        })
    dump(directory / "stack_stability.json", {"seats": stability_rows})

    context_rows = [row for row in stack_timeline if row["within_first_hand_diagnostic_context"]]
    context_by_seat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in context_rows:
        context_by_seat[int(row["seat"])].append(row)
    delta_candidates = []
    for seat_no, rows in sorted(context_by_seat.items()):
        runs = [row for row in stable_runs(rows) if int(row["observations"]) >= 2]
        for before, after in zip(runs, runs[1:]):
            delta = int(before["value"]) - int(after["value"])
            if delta == 0:
                continue
            delta_candidates.append({
                "seat": seat_no,
                "nick": next((row.get("canonical_nick") for row in rows if row.get("canonical_nick")), None),
                "time_sec": after["start_sec"],
                "previous_stack": before["value"],
                "current_stack": after["value"],
                "newly_observed_stack_loss": delta,
                "temporal_support": after["observations"],
                "classification": "candidate_contribution" if 0 < delta <= 100_000 else "ocr_or_identity_anomaly",
            })
    delta_payload = {
        "accepted_epoch_interval_sec": [first_start, first_end],
        "diagnostic_context_interval_sec": [first_start, context_end],
        "forced_contributions": {"ante": 300, "small_blind": 1250, "big_blind": 2500},
        "candidates": delta_candidates,
        "verdict": "PARTIAL",
        "reason": "Several expected 300/1550/2800 forced-bet losses persist, but persistent OCR/identity jumps and broken hand boundaries prevent stack delta from being a primary sizing source.",
    }
    dump(directory / "stack_delta_diagnostic.json", delta_payload)

    comparison = [
        {"time_sec": 2.0, "player": "gosumax", "chat_says": "SB 1250 + ante 300", "stack_says": "46300 -> 44750 (1550)", "combined": "CONSISTENT", "confidence": "HIGH"},
        {"time_sec": 2.0, "player": "ibra05ru", "chat_says": "BB 2500 + ante 300", "stack_says": "294337 -> 291537 (2800)", "combined": "CONSISTENT", "confidence": "HIGH"},
        {"time_sec": 18.0, "player": "bsstxt", "chat_says": "RAISE TO 7500", "stack_says": "no timely trustworthy loss; seat identity/stack baseline is unstable", "combined": "CHAT_ONLY", "confidence": "MEDIUM"},
        {"time_sec": 26.0, "player": "gosumax", "chat_says": "CALL (amount missing)", "stack_says": "persistent 10x OCR jump appears in the same interval", "combined": "CONFLICT", "confidence": "LOW"},
        {"time_sec": 26.0, "player": "linkinil", "chat_says": "FOLD", "stack_says": "unchanged stack is not fold evidence", "combined": "CHAT_ONLY", "confidence": "MEDIUM"},
    ]
    dump(directory / "stack_chat_comparison.json", comparison)

    diagnostic_preflop = [
        {"ordinal": 1, "player": "linkinil", "action": "FOLD", "amount": None, "evidence": ["chat"], "confidence": "MEDIUM"},
        {"ordinal": 2, "player": "bsstxt", "action": "RAISE_TO", "amount": 7500, "evidence": ["chat"], "confidence": "HIGH"},
        {"ordinal": 3, "player": "gosumax", "action": "CALL", "amount": None, "evidence": ["chat", "stack conflict"], "confidence": "LOW"},
        {"ordinal": 4, "player": "remaining players", "action": "UNKNOWN", "amount": None, "evidence": ["insufficient reliable order/stack evidence"], "confidence": "LOW"},
    ]
    dump(directory / "diagnostic_preflop.json", diagnostic_preflop)

    other_hands = []
    all_action_observations = []
    for sample in observations:
        time_sec = float(sample["source_timestamp_sec"])
        for event in (sample["frame_result"].get("table_context") or {}).get("chat_events") or []:
            if event.get("event_type") in ACTION_TYPES and event.get("is_new_line"):
                all_action_observations.append({"time_sec": time_sec, **event})
    for boundary in boundary_rows:
        start = float(boundary["start_sec"])
        end = float(boundary["end_sec"] if boundary["end_sec"] is not None else full["video"]["duration_sec"])
        rows = [row for row in stack_timeline if start <= float(row["time_sec"]) < end]
        events = [row for row in all_action_observations if start <= float(row["time_sec"]) < end]
        valid = sum(bool(row.get("success")) for row in rows)
        other_hands.append({
            "hand": boundary["hand"], "start_sec": start,
            "players": len({row["seat"] for row in rows if row.get("canonical_nick")}),
            "sb": boundary["sb"], "bb": boundary["bb"],
            "canonical_preflop_events": len(events),
            "stack_data_quality": round(valid / len(rows), 4) if rows else 0.0,
        })
    dump(directory / "other_hands_light_audit.json", other_hands)

    profile = load(directory / "performance_profile.json")
    ocr_counts = load(directory / "ocr_counters.json")
    normal = load(directory / "overhead_normal_full_result.json")
    diagnostic = load(directory / "overhead_diagnostic_full_result.json")
    first_profile_rows = [row for row in profile.get("samples") or [] if first_start <= float(row["source_timestamp_sec"]) < first_end]
    first_context_profile_rows = [row for row in profile.get("samples") or [] if first_start <= float(row["source_timestamp_sec"]) < context_end]
    raw_candidates = [candidate for row in stack_timeline for candidate in row.get("raw_candidates") or []]
    performance = {
        "full_smoke_02": {
            **full["performance"],
            "probe_sec": full["performance"].get("video_probe_sec"),
            "extraction_sec": full["performance"].get("frame_extraction_sec"),
            "parser_sec": full["performance"].get("pipeline_parse_sec"),
            "aggregation_sec": (profile.get("finalize") or {}).get("aggregate_elapsed_sec"),
            "shadow_sec": (profile.get("finalize") or {}).get("shadow_elapsed_sec"),
            "accepted_hand_epochs": len(epochs),
        },
        "first_accepted_epoch": {
            "duration_sec": first_end - first_start,
            "samples": len(first_profile_rows),
            "processing_wall_sum_sec": round(sum(float(row.get("processing_sec") or 0) for row in first_profile_rows), 6),
        },
        "first_hand_diagnostic_context": {
            "duration_sec": context_end - first_start,
            "samples": len(first_context_profile_rows),
            "processing_wall_sum_sec": round(sum(float(row.get("processing_sec") or 0) for row in first_context_profile_rows), 6),
        },
        "counts": {
            "stack_frame_seat_observations": len(stack_timeline),
            "valid_resolved_stack_reads": sum(row.get("stack") is not None for row in stack_timeline),
            "raw_stack_candidates": len(raw_candidates),
            "valid_raw_stack_candidates": sum(row.get("normalized_value") is not None for row in raw_candidates),
            "chat_lines_found": full["production_result"].get("chat_lines_found"),
            "nick_frame_seat_observations": len(nick_timeline),
            "valid_canonical_nicks": sum(bool(row.get("canonical_nick")) for row in nick_timeline),
        },
        "ocr_counters": ocr_counts,
        "instrumentation_overhead_0_4_sec": {
            "normal_wall_sec": normal["performance"]["wall_time_sec"],
            "diagnostic_wall_sec": diagnostic["performance"]["wall_time_sec"],
            "delta_sec": round(diagnostic["performance"]["wall_time_sec"] - normal["performance"]["wall_time_sec"], 6),
            "delta_percent": round(100 * (diagnostic["performance"]["wall_time_sec"] / normal["performance"]["wall_time_sec"] - 1), 3),
            "production_semantic_hash_equal": normal["production_result"]["semantic_sha256"] == diagnostic["production_result"]["semantic_sha256"],
            "production_hand_semantic_hash_equal": normal["production_result"]["hand_semantic_sha256"] == diagnostic["production_result"]["hand_semantic_sha256"],
            "note": "Short paired run; measurement noise is larger than the observed difference.",
        },
    }
    dump(directory / "performance.json", performance)

    full_result_artifact = {
        "baseline_result": "FAIL",
        "video": full["video"],
        "pipeline": full["pipeline"],
        "production_result_summary": {key: value for key, value in full["production_result"].items() if key != "data"},
        "boundary_summary": boundary_payload,
        "stack_display": "CHIPS",
        "stack_delta_verdict": "PARTIAL",
        "main_bottleneck": "HandEpoch boundary signature treats OCR spelling drift in blind actors as a new hand; raw stack OCR also contains persistent magnitude errors.",
    }
    dump(directory / "baseline_summary.json", full_result_artifact)

    btable = ["| Hand | Start | End | Duration | Boundary type | SB | BB | Confidence |", "|---|---:|---:|---:|---|---|---|---|"]
    for row in boundary_rows:
        sb = "UNKNOWN" if not row["sb"]["actor"] else f"{row['sb']['actor']} {row['sb']['amount']}"
        bb = "UNKNOWN" if not row["bb"]["actor"] else f"{row['bb']['actor']} {row['bb']['amount']}"
        btable.append(f"| {row['hand']} | {stamp(row['start_sec'])} | {stamp(row['end_sec'])} | {row['duration_sec']} | {row['boundary_type']} | {sb} | {bb} | {row['confidence']} |")
    roster_table = ["| Seat | Raw nick | Canonical nick | Starting stack | Confidence |", "|---|---|---|---:|---:|"]
    for row in roster_rows:
        roster_table.append(f"| {row['seat']} | {row['raw_nick'] or 'UNKNOWN'} | {row['canonical_nick'] or 'UNKNOWN'} | {row['starting_stack'] if row['starting_stack'] is not None else 'UNKNOWN'} | {row['confidence']} |")
    stack_examples = [row for row in stack_timeline if row["time_sec"] in {26.0, 79.0, 138.0} and row["seat"] in {1, 2, 5, 6} and row["raw_stack"]][:6]
    example_lines = [f"- Time {stamp(row['time_sec'])}; Seat {row['seat']}; Raw OCR `{row['raw_stack']}`; Parsed stack `{row['stack']}`." for row in stack_examples]
    canonical_lines = [
        f"{index}. {row.get('actor') or row.get('actor_raw') or 'UNKNOWN'} — {row.get('event_type')}" + (f" {row.get('amount')}" if row.get("amount") is not None else "") + (" (inferred)" if row.get("inferred") else "")
        for index, row in enumerate(canonical, 1)
    ] or ["[]"]
    report = [
        "# 1. RESULT", "", "**FAIL.** Production pass completed, but accepted HandEpoch boundaries are not valid poker-hand boundaries: 23 epochs were emitted in 165.7 seconds, with several 1–4 second fragments caused by blind-actor OCR spelling drift.", "",
        "# 2. VIDEO", "", f"Path: `{full['video']['video_path']}`. Duration: {full['video']['duration_sec']} s; FPS: {fps}; resolution: {full['video']['width']}×{full['video']['height']}; source frames: {full['video']['total_frames']}.", "",
        "# 3. STACK DISPLAY MODE", "", "**CHIPS.** The table visibly shows integer chip stacks (for example 116 864, 125 500, 67 273), and the parser populated `stack_chips` while `stack_bb` stayed empty.", "", *example_lines, "",
        "# 4. HAND BOUNDARIES", "", *btable, "", "Epoch 0 is a partial first hand. Epoch 22 is a partial last hand. All accepted non-partial starts are SB_BB; BB_ONLY candidates: 6, accepted: 0. The 2 s → 4 s split is specifically `ibra0Sru` → `ibraO5ru`, not a blind-seat rotation.", "",
        "# 5. FIRST COMPLETE HAND", "", f"Current HandEpoch selects {stamp(first_start)}–{stamp(first_end)} ({first_end-first_start:.1f} s), but this is an invalid fragment, not a complete poker hand. For stack diagnostics only, the report keeps context through {stamp(context_end)}, where both blind actors rotate. This context label is not fed into production logic.", "",
        "# 6. ROSTER", "", *roster_table, "", f"Occupied seats reported: {roster_payload['occupied_seats']}. Poker positions: UNKNOWN. Several start-frame fields are obscured by ANTE/SB/BB overlays and come from history/cache reuse.", "",
        "# 7. FORCED BETS", "", "Ante 300; SB gosumax 1250; BB ibra0Sru 2500. Independent stack deltas support 1550 for SB+ante and 2800 for BB+ante on stable subsequent samples.", "",
        "# 8. RAW STACK TIMELINE", "", f"`raw_stack_timeline.json` contains {len(stack_timeline)} frame-seat rows (166×8), including raw candidates, normalized candidate values, resolved production value, source, confidence, and failure reason. Valid resolved rows: {performance['counts']['valid_resolved_stack_reads']}; raw candidates: {len(raw_candidates)}, numeric candidates: {performance['counts']['valid_raw_stack_candidates']}.", "",
        "# 9. STACK STABILITY", "", "Persistent real changes are visible (especially forced contributions 300/1550/2800), but persistent OCR errors also occur: e.g. 44 750→447 507, 117 400→78→100→270 765, and 92 650→66→92 650. Therefore a two-sample persistence check alone is insufficient.", "",
        "# 10. RAW CHAT/ACTION TIMELINE", "", f"Saved {len(chat_rows)} recognized observations for the first diagnostic context in `raw_chat_timeline.json`, including replay flags and confidence.", "",
        "# 11. CANONICAL PREFLOP", "", *canonical_lines, "", "This is exactly the first production assembled hand. It contains inferred folds and structural violations (`invalid_action_order`, `invalid_hand_structure`, `invalid_preflop_open_sequence`).", "",
        "# 12. STACK-DELTA DIAGNOSTIC", "", "Forced contributions are mathematically visible for several seats. Voluntary sizing is not consistently recoverable: action overlays hide the stack exactly when actions occur, cache/history values fill gaps, and some OCR magnitude errors persist for multiple samples.", "",
        "# 13. CHAT VS STACK", "", "Forced bets: CONSISTENT for gosumax and ibra05ru. bsstxt raise-to 7500: CHAT_ONLY. gosumax call: CONFLICT because the stack series contains a persistent 10× OCR jump. linkinil fold: CHAT_ONLY; unchanged stack is not treated as fold evidence.", "",
        "# 14. DIAGNOSTIC PREFLOP", "", "Best non-production reconstruction: linkinil FOLD (MEDIUM, chat); bsstxt RAISE TO 7500 (HIGH, chat); gosumax CALL amount UNKNOWN (LOW, chat plus conflicting stack); remaining order/actions UNKNOWN.", "",
        "# 15. HUMAN-READABLE HAND", "", "### Что знает production parser", "", "Parser увидел ante 300, малый блайнд 1250, большой блайнд 2500, несколько fold из чата и raise-to 7500. При этом его первая assembled hand структурно некорректна и содержит несколько автоматически додуманных fold. HandEpoch ошибочно разрезал одну и ту же раздачу на границах 4, 18, 19, 22 и 26 секунд из-за повторного текста блайндов и разных OCR-вариантов одного ника.", "", "### Что дополнительно удалось вывести через stack-delta diagnostic", "", "Стек действительно показан в фишках. Для части мест независимо подтверждаются обязательные вложения: обычный игрок теряет 300, SB — 1550 вместе с ante, BB — 2800 вместе с ante. Полную последовательность preflop и размеры добровольных ставок по одним стекам восстановить нельзя: в моменты действий стек закрывается оверлеем, parser подставляет cache/history, а некоторые ошибки разряда держатся несколько кадров подряд.", "",
        "# 16. OTHER HANDS LIGHT AUDIT", "", "See `other_hands_light_audit.json` for all 23 accepted epochs. The many short epochs and repeated same blind actors show that the first failure is typical, not isolated.", "",
        "# 17. PERFORMANCE", "", f"Full video: 165.7 s, 166 samples, wall {full['performance']['wall_time_sec']:.3f} s, RTF {full['performance']['real_time_factor']:.6f}, probe {full['performance']['video_probe_sec']:.3f} s, extraction {full['performance']['frame_extraction_sec']:.3f} s, parser {full['performance']['pipeline_parse_sec']:.3f} s, aggregation {performance['full_smoke_02']['aggregation_sec']:.3f} s, shadow {performance['full_smoke_02']['shadow_sec']:.3f} s. First accepted epoch: {len(first_profile_rows)} samples / {performance['first_accepted_epoch']['processing_wall_sum_sec']:.3f} s parser sum. Paired 0–4 s overhead: normal {performance['instrumentation_overhead_0_4_sec']['normal_wall_sec']:.3f} s vs diagnostic {performance['instrumentation_overhead_0_4_sec']['diagnostic_wall_sec']:.3f} s ({performance['instrumentation_overhead_0_4_sec']['delta_percent']:+.3f}%, within noise).", "",
        "# 18. STACK-DELTA VERDICT", "", "**Primary source for preflop sizes: PARTIAL (not safe as primary).**", "", "- Fold: NO from stack alone; PARTIAL with action order/chat.", "- Call: PARTIAL with chat/order and a stable delta.", "- Raise: PARTIAL with chat/order and a stable total contribution.", "- Raise-to size: PARTIAL; forced contribution must be added, but OCR anomalies prevent unconditional use.", "- All-in: NO on this baseline; no trustworthy terminal stack sequence was demonstrated.", "",
        "# 19. MAIN BOTTLENECK", "", "The main blocker is boundary/identity coupling: OCR spelling drift in a blind actor changes the SB_BB signature and creates false hand starts. For stack reconstruction itself, persistent magnitude OCR errors are the next blocker.", "",
        "# 20. NEXT SINGLE PRIORITY", "", "Make blind-signature identity comparison use the existing canonical nick identity (or stable seat identity) instead of raw actor spelling, while keeping amount and seat rotation checks. Do not implement it in this task.", "",
        "# 21. CHANGED FILES", "", "- `app/pipeline/hand_pipeline.py`: passes the already-produced FrameResult to the diagnostic progress callback only.", "- `scripts/run_hand_epoch_smoke.py`: appends those snapshots to `frame_observations.json`.", "- `scripts/build_smoke02_stack_baseline.py`: deterministic post-run artifact/report builder; does not affect parser decisions.", "",
        "# 22. ARTIFACTS", "", f"Directory: `{directory}`", "", "Core: `full_result.json`, `boundaries.json`, `first_hand_roster.json`, `raw_stack_timeline.json`, `raw_chat_timeline.json`, `canonical_preflop.json`, `stack_stability.json`, `stack_delta_diagnostic.json`, `stack_chat_comparison.json`, `diagnostic_preflop.json`, `performance.json`, `report.md`. Key frames are in `key_frames/`.", "",
    ]
    (directory / "report.md").write_text("\n".join(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

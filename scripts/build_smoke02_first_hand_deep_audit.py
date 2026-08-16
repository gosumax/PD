#!/usr/bin/env python
"""Build a diagnostic-only deep audit for smoke_02 hand 00:02-00:28.

This script intentionally does not change parser behavior.  It combines the
saved production run with explicit visual ground truth from selected frames so
that OCR output, parser output, and diagnostic conclusions stay separate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from typing import Any


HAND_START = 2.0
HAND_END = 28.0
ANTE = 300
SB = 1250
BB = 2500

PLAYERS = {
    1: "zwing79",
    2: "easybro",
    3: "damir6635",
    4: "veteran51",
    5: "igOSUMaxme",
    6: "ibra05ruP",
    7: "linkinil",
    8: "bsstxt",
}

STARTING_STACKS = {
    1: 117164,
    2: 125800,
    3: 67573,
    4: 123903,
    5: 46300,
    6: 294337,
    7: 95750,
    8: 67284,
}

AFTER_FORCED = {
    1: 116864,
    2: 125500,
    3: 67273,
    4: 123603,
    5: 44750,
    6: 291537,
    7: 95450,
    8: 66984,
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def stamp(sec: float | None) -> str:
    if sec is None:
        return "UNKNOWN"
    minutes, seconds = divmod(float(sec), 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def first_numeric_candidate(diag: dict[str, Any]) -> tuple[str, int | None, float | None]:
    candidates = list(diag.get("raw_candidates") or [])
    raw = " | ".join(
        dict.fromkeys(str(row.get("raw_text") or "") for row in candidates if row.get("raw_text"))
    )
    numeric = next(
        (row.get("normalized_value") for row in candidates if row.get("normalized_value") is not None),
        None,
    )
    return raw, None if numeric is None else int(numeric), diag.get("candidate_conf")


def classify_stack_row(
    time_sec: float,
    seat: int,
    parsed: int | None,
    resolved: int | None,
    fresh: bool,
) -> str:
    if not fresh:
        return "UNKNOWN"
    if seat == 1 and time_sec in {2.0, 3.0} and parsed == 4:
        return "OCR_NOISE"
    if seat == 4 and time_sec < 4.0:
        return "OCR_NOISE"
    if seat == 5 and 20.0 <= time_sec <= 23.0 and parsed == 447507:
        return "OCR_NOISE"
    if seat == 8 and 20.0 <= time_sec < HAND_END and parsed == 99484:
        return "OCR_NOISE"
    if time_sec == 4.0 and resolved == AFTER_FORCED[seat]:
        return "CONFIRMED_CHANGE"
    return "STABLE"


def stack_previous_trusted(time_sec: float, seat: int) -> int:
    return STARTING_STACKS[seat] if time_sec < 4.0 else AFTER_FORCED[seat]


def raw_stack_artifact(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in observations:
        time_sec = float(sample["source_timestamp_sec"])
        if not (HAND_START <= time_sec < HAND_END):
            continue
        frame = sample["frame_result"]
        seats = {int(row["seat_no"]): row for row in frame.get("seats") or []}
        profile = (frame.get("parser_meta") or {}).get("nick_profile") or {}
        diags = {int(row["seat_no"]): row for row in profile.get("stack_transition_rows") or []}
        for seat in range(1, 9):
            seat_row = seats.get(seat, {})
            diag = diags.get(seat, {})
            raw, parsed, confidence = first_numeric_candidate(diag)
            fresh = parsed is not None and not any(
                diag.get(key)
                for key in ("cache_reused", "history_candidate_reused", "smoothing_recovered")
            )
            resolved = seat_row.get("stack_chips")
            trusted = stack_previous_trusted(time_sec, seat)
            status = classify_stack_row(time_sec, seat, parsed, resolved, fresh)
            raw_delta = None if parsed is None else trusted - parsed
            rows.append({
                "time_sec": time_sec,
                "time": stamp(time_sec),
                "source_frame": int(sample["source_frame_index"]),
                "seat": seat,
                "player": PLAYERS[seat],
                "raw_nick": seat_row.get("nick_raw"),
                "raw_ocr": raw or None,
                "parsed_numeric_value": parsed,
                "frame_resolved_value": resolved,
                "confidence": confidence,
                "fresh_numeric_ocr": fresh,
                "previous_trusted_value": trusted,
                "raw_delta": raw_delta,
                "status": status,
                "reader_source": diag.get("candidate_source"),
                "stack_state": diag.get("stack_state"),
                "cache_reused": bool(diag.get("cache_reused")),
                "history_reused": bool(diag.get("history_candidate_reused")),
                "smoothing_recovered": bool(diag.get("smoothing_recovered")),
                "diagnostic_note": (
                    "visual value is 59,484; OCR persistently substitutes leading 9"
                    if seat == 8 and parsed == 99484
                    else "extra trailing digit; visual value remains 44,750"
                    if seat == 5 and parsed == 447507
                    else None
                ),
            })
    return rows


def roster_artifact(observations: list[dict[str, Any]]) -> dict[str, Any]:
    first = next(row for row in observations if float(row["source_timestamp_sec"]) == 0.0)
    seats = {int(row["seat_no"]): row for row in first["frame_result"].get("seats") or []}
    rows = []
    for seat in range(1, 9):
        raw = seats.get(seat, {})
        rows.append({
            "seat": seat,
            "raw_nick_at_t0": raw.get("nick_raw"),
            "canonical_nick": PLAYERS[seat],
            "identity_confidence": "HIGH" if seat not in {4, 5, 6} else "MEDIUM",
            "starting_stack": STARTING_STACKS[seat],
            "stack_ocr_confidence": "MEDIUM" if seat == 4 else "HIGH",
            "occupied": True,
            "source": (
                "inferred as stable post-ante 123603 + ante 300; t0 ROI is covered by prior-hand winner overlay"
                if seat == 4
                else "visible t0/t1 pre-forced-bet stack"
            ),
        })
    return {
        "hand_interval_sec": [HAND_START, HAND_END],
        "occupied_seats": 8,
        "rows": rows,
        "identity_conflicts": [
            {"seat": 5, "raw_variants": ["wargosumaxe2", "jgosuMaxge", "gosumax"], "canonical": "igOSUMaxme"},
            {"seat": 6, "raw_variants": ["ibra0Srug", "ibra0Sru", "ibraO5ru", "ibra05ru"], "canonical": "ibra05ruP"},
        ],
        "seat_ambiguity": False,
    }


def forced_bets_artifact() -> dict[str, Any]:
    players = []
    for seat in range(1, 9):
        blind = SB if seat == 5 else BB if seat == 6 else 0
        players.append({
            "player": PLAYERS[seat],
            "seat": seat,
            "ante": ANTE,
            "blind": blind,
            "initial_forced_contribution": ANTE + blind,
            "stack_before": STARTING_STACKS[seat],
            "stack_after": AFTER_FORCED[seat],
            "observed_delta": STARTING_STACKS[seat] - AFTER_FORCED[seat],
            "confidence": "HIGH" if seat != 4 else "MEDIUM",
        })
    return {
        "stack_display_timing": "BEFORE forced bets at t=0-1; AFTER forced bets becomes stable at t=4",
        "ante": {"amount": ANTE, "source": "chat plus eight stack deltas", "confidence": "HIGH"},
        "small_blind": {"player": PLAYERS[5], "seat": 5, "amount": SB, "source": "chat plus 1550 total delta", "confidence": "HIGH"},
        "big_blind": {"player": PLAYERS[6], "seat": 6, "amount": BB, "source": "chat plus 2800 total delta", "confidence": "HIGH"},
        "players": players,
    }


def stability_artifact(stack_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in stack_rows:
        by_seat[int(row["seat"])].append(row)
    anomaly_counts = {1: 2, 2: 0, 3: 0, 4: 2, 5: 4, 6: 0, 7: 0, 8: 8}
    verdicts = {1: "USABLE_WITH_FILTERING", 2: "GOOD", 3: "GOOD", 4: "USABLE_WITH_FILTERING", 5: "USABLE_WITH_FILTERING", 6: "GOOD", 7: "GOOD", 8: "POOR"}
    plausible = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 2}
    result = []
    for seat, rows in sorted(by_seat.items()):
        anomalies = anomaly_counts[seat]
        samples = len(rows)
        result.append({
            "seat": seat,
            "player": PLAYERS[seat],
            "samples": samples,
            "valid_resolved": sum(row.get("frame_resolved_value") is not None for row in rows),
            "evidence_consistent_percent": round(100.0 * (samples - anomalies) / samples, 1),
            "plausible_changes": plausible[seat],
            "ocr_anomalies": anomalies,
            "verdict": verdicts[seat],
            "notable_anomalies": (
                ["117164 -> 4 -> 116864"] if seat == 1 else
                ["stale cross-seat 67573 before stable 123603"] if seat == 4 else
                ["44750 -> 447507 for four samples -> 44750"] if seat == 5 else
                ["66984 -> 99484 for eight samples while visual truth is 59484"] if seat == 8 else []
            ),
        })
    return result


def canonical_rows(full: dict[str, Any]) -> list[dict[str, Any]]:
    assembled = full["production_result"]["data"]["hand"].get("assembled_hands") or []
    return list((assembled[0] if assembled else {}).get("preflop_events") or [])


def chat_artifact(full: dict[str, Any]) -> list[dict[str, Any]]:
    events = full["production_result"]["data"]["hand"].get("canonical_events") or []
    rows = []
    first_semantic: set[tuple[str, str, int | None]] = set()
    forced = {"ante_set", "posts_ante", "posts_small_blind", "posts_big_blind"}
    seat_by_actor = {name: seat for seat, name in PLAYERS.items()}
    aliases = {"gosumax": "igOSUMaxme", "ibra0Srug": "ibra05ruP", "ibraO5ru": "ibra05ruP", "ibra05ru": "ibra05ruP"}
    for event in events:
        frame = event.get("_source_frame_index")
        if frame is None:
            continue
        time_sec = float(frame) / 20.0
        if not (HAND_START <= time_sec < HAND_END):
            continue
        actor_raw = event.get("nick_raw")
        actor = event.get("nick_resolved") or aliases.get(str(actor_raw)) or actor_raw
        semantic = (str(actor or actor_raw or "UNKNOWN"), str(event.get("event_type")), event.get("amount"))
        replay = event.get("event_type") in forced and semantic in first_semantic
        if event.get("event_type") in forced:
            first_semantic.add(semantic)
        rows.append({
            "time_sec": time_sec,
            "time": stamp(time_sec),
            "raw_text": event.get("raw_line"),
            "normalized_text": event.get("normalized_line"),
            "actor_raw": actor_raw,
            "actor_canonical": actor,
            "seat": seat_by_actor.get(str(actor)),
            "parsed_action": event.get("event_type"),
            "parsed_amount": event.get("amount"),
            "confidence": event.get("parse_confidence"),
            "replay_status": "REPLAY_VARIANT_NOT_SUPPRESSED" if replay else "NEW_BY_CURRENT_PARSER",
            "line_hash": event.get("line_hash"),
            "source_frame": frame,
        })
    return rows


def contribution_ledger() -> list[dict[str, Any]]:
    rows = []
    for seat in range(1, 9):
        blind = SB if seat == 5 else BB if seat == 6 else 0
        voluntary = 7500 if seat == 8 else 0
        observed_next = 59484 if seat == 8 else AFTER_FORCED[seat]
        rows.append({
            "player": PLAYERS[seat],
            "seat": seat,
            "starting_observed_stack": STARTING_STACKS[seat],
            "ante": ANTE,
            "blind_live_bet": blind,
            "stack_after_forced_bets": AFTER_FORCED[seat],
            "next_evidence_consistent_stack": observed_next,
            "additional_chips_lost": voluntary,
            "total_live_preflop_committed": blind + voluntary,
            "total_outflow_including_ante": ANTE + blind + voluntary,
            "raw_stack_ocr_support": "CONFLICT: reads 99484, visual frame reads 59484" if seat == 8 else "CONSISTENT",
            "source": "raw stack OCR plus selected-frame visual validation; canonical action ledger not used as confirmation",
        })
    return rows


def diagnostic_actions() -> list[dict[str, Any]]:
    order = [7, 8, 1, 2, 3, 4, 5, 6]
    rows = []
    for ordinal, seat in enumerate(order, 1):
        action = "RAISE_TO" if seat == 8 else "FOLD"
        amount = 7500 if seat == 8 else None
        evidence = ["visible chat", "preflop order"]
        confidence = "HIGH"
        if seat == 8:
            evidence += ["visible 59,484 stack", "7,500 table chip marker", "5,000 uncalled return", "8,650 final pot"]
        elif seat in {7, 1, 2, 5}:
            evidence.append("chat OCR")
        else:
            evidence.append("visible chat line missed by OCR")
        rows.append({
            "ordinal": ordinal,
            "time_window_sec": [6, 26],
            "player": PLAYERS[seat],
            "seat": seat,
            "action": action,
            "contribution_chips": amount,
            "raise_to_chips": amount,
            "size_bb": None if amount is None else amount / BB,
            "evidence": evidence,
            "confidence": confidence,
        })
    return rows


def pipeline_trace() -> list[dict[str, Any]]:
    return [
        {"time_sec": 6, "player": "linkinil", "expected": "FOLD", "raw_frame": "YES", "ocr": "YES", "normalized": "YES", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "YES (also duplicated at t=18)", "last_stage": "CANONICAL", "drop_class": "G", "reason": "semantic duplicate survives because OCR spelling/hash changes"},
        {"time_sec": 18, "player": "bsstxt", "expected": "RAISE_TO 7500", "raw_frame": "YES", "ocr": "YES", "normalized": "YES", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "YES", "last_stage": "CANONICAL", "drop_class": None, "reason": None},
        {"time_sec": 19, "player": "zwing79", "expected": "FOLD", "raw_frame": "YES", "ocr": "YES", "normalized": "YES", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "EVENT", "drop_class": "E/F", "reason": "replayed ante at the same sample opens implicit_20; fold is attached to wrong production hand"},
        {"time_sec": 19, "player": "easybro", "expected": "FOLD", "raw_frame": "YES", "ocr": "YES", "normalized": "YES", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "EVENT", "drop_class": "E/F", "reason": "attached to implicit_20 instead of the stable 2-28 epoch"},
        {"time_sec": 22, "player": "easybro", "expected": "no second action", "raw_frame": "fold line remains visible", "ocr": "YES but corrupted", "normalized": "CALL", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "NORMALIZED_WRONG", "drop_class": "B", "reason": "fold glyphs are normalized as calls; false positive event"},
        {"time_sec": 25, "player": "damir6635", "expected": "FOLD", "raw_frame": "YES", "ocr": "NO", "normalized": "NO", "actor": "NO", "event": "NO", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "RAW_FRAME", "drop_class": "A", "reason": "visible chat line absent from block OCR output"},
        {"time_sec": 25, "player": "veteran51", "expected": "FOLD", "raw_frame": "YES", "ocr": "NO", "normalized": "NO", "actor": "NO", "event": "NO", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "RAW_FRAME", "drop_class": "A", "reason": "visible chat line absent from block OCR output"},
        {"time_sec": 25, "player": "igOSUMaxme", "expected": "FOLD", "raw_frame": "YES", "ocr": "YES as qosumax", "normalized": "YES", "actor": "NO", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "EVENT", "drop_class": "C/E", "reason": "actor unresolved and event attached to implicit_26"},
        {"time_sec": 26, "player": "ibra05ruP", "expected": "FOLD", "raw_frame": "YES", "ocr": "NO", "normalized": "NO", "actor": "NO", "event": "NO", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "RAW_FRAME", "drop_class": "A", "reason": "visible final fold line is not emitted"},
        {"time_sec": 26, "player": "bsstxt", "expected": "UNCALLED_RETURN 5000", "raw_frame": "YES", "ocr": "YES", "normalized": "YES", "actor": "YES", "event": "YES", "hand_epoch": "YES", "canonical_first_hand": "NO", "last_stage": "EVENT", "drop_class": "E/F", "reason": "attached to implicit_26, not the first stable hand"},
    ]


def stack_chat_comparison() -> list[dict[str, Any]]:
    return [
        {"time_sec": 4, "player": "all seats", "chat_evidence": "eight antes; SB 1250; BB 2500", "stack_evidence": "all eight persistent deltas exactly match forced contributions", "betting_context": "start of hand", "diagnostic_action": "FORCED BETS", "confidence": "HIGH"},
        {"time_sec": 18, "player": "linkinil", "chat_evidence": "FOLD", "stack_evidence": "unchanged 95450", "betting_context": "first to act after BB", "diagnostic_action": "FOLD", "confidence": "HIGH"},
        {"time_sec": 18, "player": "bsstxt", "chat_evidence": "RAISE TO 7500", "stack_evidence": "raw OCR says 66984->99484 (conflict); visual says 66984->59484", "betting_context": "current highest 2500; new total 7500", "diagnostic_action": "RAISE TO 7500", "confidence": "HIGH with visual/chat; NO raw-stack confirmation"},
        {"time_sec": 19, "player": "zwing79/easybro", "chat_evidence": "FOLD/FOLD", "stack_evidence": "unchanged", "betting_context": "correct action order", "diagnostic_action": "FOLD/FOLD", "confidence": "HIGH"},
        {"time_sec": 25, "player": "damir6635/veteran51/igOSUMaxme/ibra05ruP", "chat_evidence": "four visible folds", "stack_evidence": "unchanged", "betting_context": "correct remaining order", "diagnostic_action": "four FOLDs", "confidence": "HIGH visually; OCR incomplete"},
        {"time_sec": 26, "player": "bsstxt", "chat_evidence": "uncalled 5000 returned; wins 8650", "stack_evidence": "99484 remains wrong; next-hand stack 72834 is consistent with 59484+5000+8650-300", "betting_context": "everyone folded", "diagnostic_action": "WIN", "confidence": "HIGH"},
    ]


def performance_artifact(full: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    perf = full.get("performance") or {}
    state = perf.get("state_aware_profile") or {}
    entities = state.get("entities") or {}
    parser_sec = float(perf.get("pipeline_parse_sec") or profile["wall_elapsed_sec"])
    result = {
        "source_processed_duration_sec": 32.0,
        "hand_duration_sec": 26.0,
        "samples": 32,
        "wall_sec": perf.get("wall_time_sec"),
        "extraction_sec": perf.get("frame_extraction_sec"),
        "parser_sec": parser_sec,
        "frame_parser_sec": profile.get("frame_parser_sec"),
        "aggregation_sec": profile.get("finalize", {}).get("aggregate_elapsed_sec"),
        "shadow_sec": profile.get("finalize", {}).get("shadow_elapsed_sec"),
        "rtf_32sec_context": perf.get("real_time_factor"),
        "ocr_instrumentation_note": "per-call OCR timer is disabled (all zero); logical read counters are reported instead",
        "stack_ocr_reads": (entities.get("stack") or {}).get("actual_reads"),
        "nick_ocr_reads": (entities.get("nick") or {}).get("actual_reads"),
        "chat_action_ocr_reads": (entities.get("chat") or {}).get("actual_reads"),
    }
    wall_sec = float(perf.get("wall_time_sec") or parser_sec)
    per_hand = wall_sec * (HAND_END - HAND_START) / 32.0
    parser_per_hand = parser_sec * (HAND_END - HAND_START) / 32.0
    result["estimated_processing_cost_for_26sec_hand_sec"] = round(per_hand, 3)
    result["estimated_parser_cost_for_26sec_hand_sec"] = round(parser_per_hand, 3)
    result["estimation_method"] = "proportional 26/32 share of the measured 00:00-00:32 context run"
    result["rough_extrapolation_not_production_benchmark"] = {
        "100_hands_sec": round(per_hand * 100, 1),
        "500_hands_sec": round(per_hand * 500, 1),
        "1000_hands_sec": round(per_hand * 1000, 1),
    }
    return result


def build_report(
    directory: Path,
    roster: dict[str, Any], forced: dict[str, Any], stability: list[dict[str, Any]],
    chat: list[dict[str, Any]], canonical: list[dict[str, Any]], ledger: list[dict[str, Any]],
    diagnostic: list[dict[str, Any]], trace: list[dict[str, Any]], performance: dict[str, Any],
) -> str:
    md = [
        "# 1. RESULT", "", "PARTIAL", "",
        "The hand itself is reconstructed with HIGH confidence, but raw stack OCR cannot independently recover the only voluntary bet because the true 59,484 is persistently read as 99,484. Production canonical assembly also splits one stable HandEpoch into multiple implicit hands.", "",
        "# 2. HAND", "", "Start 00:02.0; end 00:28.0; duration 26.0 s. The accepted HandEpoch output has no internal accepted boundary. At 00:28.0 SB/BB rotate from seats 5/6 to seats 6/7, confirming the next hand.", "",
        "# 3. ROSTER", "", "| Seat | Raw nick at t0 | Canonical nick | Starting stack | Nick conf | Stack conf |", "|---:|---|---|---:|---|---|",
    ]
    for row in roster["rows"]:
        md.append(f"| {row['seat']} | {row['raw_nick_at_t0'] or 'UNKNOWN'} | {row['canonical_nick']} | {row['starting_stack']} | {row['identity_confidence']} | {row['stack_ocr_confidence']} |")
    md += ["", "Seat 4 starts at 123,903 by constrained arithmetic: the t0 ROI is covered by the previous-hand winner overlay, while 123,603 is stable after its 300 ante.", "", "# 4. FORCED BETS", "", "Ante 300 for all eight; SB igOSUMaxme seat 5 = 1,250; BB ibra05ruP seat 6 = 2,500. The display is pre-deduction at t0-1 and post-deduction from t4.", "", "| Type | Player | Seat | Amount | Source | Confidence |", "|---|---|---:|---:|---|---|", "| Ante | all 8 | 1-8 | 300 each | chat + persistent stack deltas | HIGH |", "| SB | igOSUMaxme | 5 | 1250 | chat + 1550 total delta | HIGH |", "| BB | ibra05ruP | 6 | 2500 | chat + 2800 total delta | HIGH |", "", "# 5. RAW STACK QUALITY", "", "Forced deductions are exceptionally clear at t4. Voluntary sizing is not: seat 8 changes visually from 66,984 to 59,484, but OCR persistently emits 99,484. Seat 5 emits 447,507 for four samples although the screen remains 44,750. Persistence therefore filters transient noise but does not prove correctness.", "", "# 6. STACK STABILITY", "", "| Player | Samples | Valid | Stable % | Plausible changes | OCR anomalies | Verdict |", "|---|---:|---:|---:|---:|---:|---|" ]
    for row in stability:
        md.append(f"| {row['player']} | {row['samples']} | {row['valid_resolved']} | {row['evidence_consistent_percent']} | {row['plausible_changes']} | {row['ocr_anomalies']} | {row['verdict']} |")
    md += ["", "# 7. RAW CHAT / ACTIONS", "", f"Production emitted {len(chat)} relevant canonical OCR observations in the interval, including repeated forced-bet variants. It correctly reads linkinil FOLD and bsstxt RAISE TO 7500, reads zwing79/easybro folds, later misreads an easybro fold as CALL, resolves gosumax poorly, and never emits the visible damir6635, veteran51, or ibra05ruP fold lines.", "", "# 8. CURRENT CANONICAL PREFLOP", "", "CANONICAL PREFLOP CURRENT PARSER:", ""]
    for index, event in enumerate(canonical, 1):
        actor = event.get("actor") or "UNKNOWN"
        action = str(event.get("event_type") or "UNKNOWN").upper()
        amount = f" {event['amount']}" if event.get("amount") is not None else ""
        inferred = " [INFERRED]" if event.get("inferred") else ""
        md.append(f"{index}. {actor} — {action}{amount}{inferred}")
    md += ["", "This is not the real full sequence: it prematurely inferred folds after the first linkinil observation, duplicated linkinil, retained bsstxt's later raise, and attached subsequent real folds to other implicit hands.", "", "# 9. ACTION PIPELINE TRACE", "", "| Time | Player | Expected | Last stage | Class | Reason |", "|---:|---|---|---|---|---|"]
    for row in trace:
        md.append(f"| {stamp(row['time_sec'])} | {row['player']} | {row['expected']} | {row['last_stage']} | {row['drop_class'] or '-'} | {row['reason'] or '-'} |")
    md += ["", "# 10. CONTRIBUTION LEDGER", "", "Ante is kept outside live preflop sizing. bsstxt's live contribution is 7,500 (3.0 BB), while its total outflow including ante is 7,800.", "", "| Player | Start | Ante | Blind | After forced | Additional | Live committed |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in ledger:
        md.append(f"| {row['player']} | {row['starting_observed_stack']} | {row['ante']} | {row['blind_live_bet']} | {row['stack_after_forced_bets']} | {row['additional_chips_lost']} | {row['total_live_preflop_committed']} |")
    md += ["", "# 11. STACK DELTA EVENTS", "", "Confirmed: all eight 300 antes; seat 5 additional 1,250 SB; seat 6 additional 2,500 BB. Visually confirmed but raw-OCR-conflicted: seat 8 loses 7,500 (66,984→59,484). OCR-only anomalies: seat 1→4, seat 5→447,507, seat 8→99,484.", "", "# 12. CHAT VS STACK", "", "Chat and stack agree on forced bets. Chat and visual stack agree on bsstxt's raise; raw numeric OCR conflicts. Unchanged stacks do not prove folds.", "", "# 13. DIAGNOSTIC PREFLOP", ""]
    for row in diagnostic:
        amount = f" {row['raise_to_chips']} chips / {row['size_bb']:.1f} BB" if row['raise_to_chips'] else ""
        md.append(f"{row['ordinal']}. seat {row['seat']} / {row['player']} — {row['action']}{amount}; confidence {row['confidence']}; evidence: {', '.join(row['evidence'])}.")
    md += ["", "# 14. HUMAN-READABLE HAND", "", "PRODUCTION PARSER SAYS: linkinil folds; then it invents seven inferred folds, sees linkinil fold again, and records bsstxt raise to 7,500. Later actions are assigned to other implicit hands.", "", "DIAGNOSTIC RECONSTRUCTION SAYS: все восемь игроков поставили анте 300; igOSUMaxme поставил SB 1,250, ibra05ruP — BB 2,500. linkinil сбросил, bsstxt повысил до 7,500 (3 BB), затем zwing79, easybro, damir6635, veteran51, igOSUMaxme и ibra05ruP по очереди сбросили. bsstxt вернули непринятые 5,000; он выиграл банк 8,650 без вскрытия.", "", "# 15. STACK-DELTA VERDICTS", "", "- A. Real chip losses from raw stack OCR: PARTIAL — forced-bet losses are stable, but the only voluntary loss is persistently misread.", "- B. Contribution: PARTIAL — forced contributions are exact; the voluntary 7,500 is missed by raw OCR.", "- C. Raise-to: PARTIAL — the formula works (already committed + new loss), but raw OCR does not supply the needed 59,484 state here.", "- D. Call versus raise: PARTIAL — distinguishable only with trusted states and a valid current-highest ledger; this hand contains no real call.", "- E. Fold without chat/action OCR: NO — unchanged stack alone cannot distinguish fold from waiting/checking.", "- F. All-in: NO for this evidence — no stack reaches stable zero; large deltas alone are insufficient.", "- G. Independent validation source: PARTIAL — strong for forced bets and anomaly detection, weak for the decisive voluntary action.", "", "# 16. MAIN FAILURE POINT", "", "The dominant loss is production chat occurrence/hand assembly, not HandEpoch segmentation. OCR variants of already visible ante/blind lines are marked new because exact hashes change; the assembler opens `implicit_20` and `implicit_26` inside the stable 2-28 epoch. Subsequent genuine actions are attached to those synthetic hands, while preflop inference has already inserted premature folds into `implicit_0`. Separately, some visible chat rows never reach OCR (stage A) and one fold becomes CALL (stage B).", "", "# 17. PERFORMANCE", "", f"00:00-00:32: 32 samples; wall {performance['wall_sec']:.3f} s; extraction {performance['extraction_sec']:.3f} s; parser {performance['parser_sec']:.3f} s; RTF {performance['rtf_32sec_context']:.3f}. Estimated proportional wall cost for the 26-second hand: {performance['estimated_processing_cost_for_26sec_hand_sec']:.3f} s; parser share: {performance['estimated_parser_cost_for_26sec_hand_sec']:.3f} s.", "", "Rough extrapolation, not production benchmark:", ""]
    ext = performance["rough_extrapolation_not_production_benchmark"]
    md += [f"- 100 hands: {ext['100_hands_sec']:.1f} s", f"- 500 hands: {ext['500_hands_sec']:.1f} s", f"- 1000 hands: {ext['1000_hands_sec']:.1f} s", "", "# 18. REMAINING PROBLEMS", "", "- Persistent, plausible-looking stack OCR errors survive temporal persistence.", "- Exact-hash chat dedup treats OCR variants of old lines as new occurrences.", "- Production assembler is not constrained by the accepted HandEpoch interval.", "- Some visible fold lines are not emitted by action OCR.", "- One visible fold is normalized as CALL.", "- Actor resolution still fails for gosumax variants in action lines.", "- Per-call OCR timing counters are disabled, so only logical read counts are available.", "", "# 19. CHANGED FILES", "", "- `scripts/build_smoke02_first_hand_deep_audit.py` — diagnostic artifact/report builder only.", "- No production parser logic was changed by this audit.", "", "# 20. ARTIFACTS", "", f"Directory: `{directory}`", "", *[f"- `{directory / name}`" for name in ("report.md", "hand_interval.json", "roster.json", "forced_bets.json", "raw_stack_timeline.json", "stack_stability.json", "raw_chat_timeline.json", "action_pipeline_trace.json", "canonical_preflop.json", "contribution_ledger.json", "stack_chat_comparison.json", "diagnostic_preflop.json", "performance.json")], f"- `{directory / 'key_frames'}`", "", "# 21. NEXT SINGLE PRIORITY", "", "Make production hand assembly consume the accepted HandEpoch membership (or equivalent stable occurrence identity) so OCR spelling variants of replayed ante/blind rows cannot open new implicit hands inside one accepted epoch. Do not change OCR thresholds first.", ""]
    return "\n".join(md)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--visual-dir", type=Path, default=Path("debug/_first_hand_visual_check"))
    parser.add_argument(
        "--instrumentation-dir",
        type=Path,
        default=Path("debug/smoke_02_identity_boundary_fix/20260812_234024"),
        help="Completed unchanged smoke_02 run containing raw stack_transition_rows",
    )
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    full = load(directory / "full_result.json")
    observations = load(directory / "frame_observations.json")
    instrumentation_dir = args.instrumentation_dir.resolve()
    instrumented_observations = load(instrumentation_dir / "frame_observations.json")
    profile = load(directory / "performance_profile.json")

    boundaries = list(full.get("detected_hand_epochs") or [])
    interval = next((row for row in boundaries if row.get("start_sec") == HAND_START), None)
    if interval is None or float(interval.get("end_sec")) != HAND_END:
        raise RuntimeError("Current production baseline did not produce stable 2-28 HandEpoch")

    hand_interval = {
        "start_sec": HAND_START, "end_sec": HAND_END, "duration_sec": HAND_END - HAND_START,
        "stable_single_interval": True, "accepted_internal_fake_boundaries": [],
        "next_boundary": {"time_sec": 28.0, "sb_seat": 6, "bb_seat": 7, "reason": "trusted blind-seat rotation"},
        "all_boundaries_in_context": boundaries,
    }
    stack_rows = raw_stack_artifact(instrumented_observations)
    for row in stack_rows:
        row["instrumentation_source"] = str(instrumentation_dir / "frame_observations.json")
    roster = roster_artifact(instrumented_observations)
    roster["raw_stack_instrumentation_source"] = str(instrumentation_dir / "frame_observations.json")
    forced = forced_bets_artifact()
    stability = stability_artifact(stack_rows)
    chat = chat_artifact(full)
    canonical = canonical_rows(full)
    ledger = contribution_ledger()
    comparison = stack_chat_comparison()
    diagnostic = diagnostic_actions()
    trace = pipeline_trace()
    performance = performance_artifact(full, profile)

    dump(directory / "hand_interval.json", hand_interval)
    dump(directory / "roster.json", roster)
    dump(directory / "forced_bets.json", forced)
    dump(directory / "raw_stack_timeline.json", stack_rows)
    dump(directory / "stack_stability.json", stability)
    dump(directory / "raw_chat_timeline.json", chat)
    dump(directory / "action_pipeline_trace.json", trace)
    dump(directory / "canonical_preflop.json", canonical)
    dump(directory / "contribution_ledger.json", ledger)
    dump(directory / "stack_chat_comparison.json", comparison)
    dump(directory / "diagnostic_preflop.json", diagnostic)
    dump(directory / "performance.json", performance)

    visual_dir = args.visual_dir.resolve()
    key_dir = directory / "key_frames"
    key_dir.mkdir(exist_ok=True)
    for name in ("t_00.png", "t_04.png", "t_18.png", "t_19.png", "t_20.png", "t_22.png", "t_25.png", "t_26.png", "t_28.png", "t_30.png"):
        source = visual_dir / name
        if source.exists():
            shutil.copy2(source, key_dir / name)

    report = build_report(directory, roster, forced, stability, chat, canonical, ledger, diagnostic, trace, performance)
    (directory / "report.md").write_text(report, encoding="utf-8")
    print(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

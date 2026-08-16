#!/usr/bin/env python
"""Read-only forensic audit for the 57 smoke_01 pot/ledger contradictions.

This script does not mutate parser state.  It combines the frozen smoke result,
the dual-pot audit, and a fresh shadow-math replay into diagnostic JSON/Markdown.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.poker.shadow_validation import ContinuousChipAccountingEngine


CATEGORY_NAMES = {
    "A": "FORCED_BET_NOT_IN_LEDGER",
    "B": "PRIMARY_ACTION_NOT_APPLIED_TO_LEDGER",
    "E": "POT_SWEEP_TIMING_ERROR",
    "F": "UNCALLED_RETURN_ERROR",
    "I": "STREET_ATTRIBUTION_ERROR",
    "J": "HAND_BOUNDARY/STALE_OBSERVATION_ERROR",
    "K": "SIZING_NUMERIC_ERROR",
    "N": "OTHER: LEDGER_CHECKPOINT/FORMAL_STATE_ERROR",
}


def _keys(hand: int, street: str, frames: list[int]) -> dict[tuple[int, int, str], str]:
    return {(hand, frame, street): "" for frame in frames}


# Every reported contradiction receives exactly one primary category.  The
# mapping is intentionally explicit so the forensic classification is stable
# and reviewable rather than inferred merely from the size of a difference.
CATEGORY_BY_KEY: dict[tuple[int, int, str], str] = {}
for category, hand, street, frames in (
    ("A", 1, "PREFLOP", [0, 480]),
    ("A", 1, "FLOP", [560]),
    ("A", 1, "TURN", [920]),
    ("N", 1, "PREFLOP", [200, 280, 320]),
    ("B", 1, "TURN", [1120, 1160, 1240]),
    ("B", 1, "RIVER", [1320, 1600]),
    ("A", 2, "PREFLOP", [1680, 1800]),
    ("N", 2, "PREFLOP", [2000, 2120]),
    ("N", 2, "FLOP", [2200]),
    ("N", 2, "TURN", [2360, 2400, 2440, 2480]),
    ("J", 2, "RIVER", [1640]),
    ("N", 2, "RIVER", [2560, 2640]),
    ("J", 4, "PREFLOP", [3560]),
    ("A", 4, "PREFLOP", [3600]),
    ("B", 4, "PREFLOP", [3680, 3920]),
    ("E", 4, "PREFLOP", [3760]),
    ("K", 4, "PREFLOP", [3840]),
    ("B", 4, "FLOP", [4000, 4160, 4240]),
    ("I", 4, "TURN", [4320]),
    ("B", 4, "RIVER", [4680]),
    ("F", 4, "RIVER", [4800]),
    ("J", 5, "RIVER", [4840]),
    ("A", 5, "PREFLOP", [4880]),
    ("I", 5, "PREFLOP", [5000, 5360, 5560, 5640]),
    ("K", 5, "PREFLOP", [5160]),
    ("J", 6, "FLOP", [5680]),
    ("A", 6, "PREFLOP", [5720]),
    ("K", 6, "PREFLOP", [6120]),
    ("F", 6, "PREFLOP", [6160]),
    ("A", 7, "PREFLOP", [6240]),
    ("B", 7, "PREFLOP", [6520, 6600]),
    ("B", 7, "FLOP", [6680, 6720]),
    ("B", 7, "TURN", [6800, 6840]),
    ("B", 7, "RIVER", [6880]),
    ("K", 7, "RIVER", [6960]),
    ("F", 7, "RIVER", [7000]),
):
    for key in _keys(hand, street, frames):
        CATEGORY_BY_KEY[key] = category


REASONS = {
    "A": "Known ante pool is absent or only partially projected; the remaining difference is the missing ante offset.",
    "B": "Physical pot/action evidence advances, but the mathematical ledger remains unchanged because accepted PRIMARY contributions are not its input stream.",
    "E": "The checkpoint declares the round closed/cleared while bets are still physically outstanding.",
    "F": "Return is missing, misread, or subtracted from a ledger that never received the corresponding aggression.",
    "I": "The observation/action is processed under the wrong street, so the monetary action cannot enter the intended round.",
    "J": "The first sample of the new epoch still carries an adjacent hand/street/pot observation.",
    "K": "Raw numeric evidence is demonstrably malformed or conflicts with the surrounding exact pot transition.",
    "N": "The smoke reporter selects a temporally wrong ledger checkpoint, or the formal state is stuck and rejects otherwise valid later actions.",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _int(value: Any) -> int | None:
    try:
        return None if value is None or isinstance(value, bool) else int(value)
    except (TypeError, ValueError):
        return None


def _source_frame(event: Mapping[str, Any]) -> int | None:
    direct = _int(event.get("source_frame_index"))
    if direct is not None:
        return direct
    return _int(dict(event.get("source") or {}).get("source_frame_index"))


def _time_label(seconds: float) -> str:
    minute = int(seconds // 60)
    second = int(round(seconds - minute * 60))
    return f"{minute:02d}:{second:02d}"


def _math_reports(hands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    engine = ContinuousChipAccountingEngine(checkpoint_interval=25)
    reports: list[dict[str, Any]] = []
    for hand in hands:
        clean = deepcopy(hand)
        clean["pot_observations"] = []
        if isinstance(clean.get("table_anchor_signals"), Mapping):
            clean["table_anchor_signals"] = {
                **dict(clean["table_anchor_signals"]),
                "pot_observations": [],
            }
        reports.append(
            engine.analyze_hand(
                clean,
                completed=bool((clean.get("lifecycle") or {}).get("hand_closed")),
            )
        )
    return reports


def _event_public(event: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if event is None:
        return None
    return {
        key: event.get(key)
        for key in (
            "event_position", "source_frame_index", "street", "semantic_type",
            "actor", "amount", "formal_status", "applied_delta",
            "stack_before", "stack_after", "pot_math_expected_chips",
        )
    }


def _ledger_context(events: list[dict[str, Any]], frame: int) -> dict[str, Any]:
    timed = [row for row in events if _int(row.get("source_frame_index")) is not None]
    before = [row for row in timed if int(row["source_frame_index"]) <= frame]
    temporal = sorted(before, key=lambda row: (int(row["source_frame_index"]), int(row.get("event_position") or 0)))
    selected = temporal[-1] if temporal else None
    prior = temporal[-2] if len(temporal) > 1 else None
    # This reproduces the old report lookup and exposes when canonical ordering
    # selects a future-ledger state for an earlier timestamp.
    old_selected = before[-1] if before else None
    return {
        "temporal_before": _event_public(prior),
        "temporal_after": _event_public(selected),
        "old_report_selected_event": _event_public(old_selected),
        "old_lookup_differs_from_temporal": bool(
            selected is not None
            and old_selected is not None
            and selected.get("event_position") != old_selected.get("event_position")
        ),
    }


def _frame_events(hand: Mapping[str, Any], frame: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    primary = [
        dict(row) for row in hand.get("primary_betting_events") or []
        if _source_frame(row) == frame
    ]
    chat: list[dict[str, Any]] = []
    for street in ("preflop", "flop", "turn", "river"):
        for row in hand.get(f"{street}_events") or []:
            if _source_frame(row) == frame:
                chat.append(
                    {
                        "street": street,
                        "event_type": row.get("event_type"),
                        "actor": row.get("actor"),
                        "actor_seat": row.get("actor_seat"),
                        "amount": row.get("amount"),
                        "raw_line": dict(row.get("source") or {}).get("raw_line"),
                    }
                )
    return primary, chat


def _primary_evidence(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "expected_actors": [
            {"seat": row.get("expected_actor_seat"), "actor": row.get("expected_actor")}
            for row in rows
        ],
        "actions": [
            {
                key: row.get(key)
                for key in (
                    "actor_seat", "actor", "semantic_action", "incremental_amount",
                    "total_street_contribution", "status", "evidence_source",
                )
            }
            for row in rows
        ],
        "stack_evidence": [
            {
                key: row.get(key)
                for key in ("actor_seat", "stack_before", "stack_after", "stack_delta", "stack_confidence")
            }
            for row in rows
        ],
        "sizing_evidence": [
            {
                key: row.get(key)
                for key in (
                    "actor_seat", "sizing_raw_text", "raw_sizing_ocr", "sizing_candidate",
                    "sizing_status", "pot_derived_outstanding", "chat_numeric_hint",
                    "chat_numeric_status",
                )
            }
            for row in rows
        ],
    }


def _projection(primary: Mapping[str, Any], ledger_events: list[dict[str, Any]]) -> dict[str, Any]:
    actor = str(primary.get("actor") or "")
    street = str(primary.get("street") or "")
    semantic = str(primary.get("semantic_action") or "").split("_")[0]
    total = _int(primary.get("total_street_contribution"))
    incremental = _int(primary.get("incremental_amount")) or 0
    same_actor_street = [
        row for row in ledger_events
        if str(row.get("actor") or "") == actor and str(row.get("street") or "") == street
    ]
    semantic_matches = [
        row for row in same_actor_street
        if str(row.get("semantic_type") or "").split("_")[0] == semantic
    ]
    monetary = semantic in {"CALL", "BET", "RAISE", "SMALL", "BIG", "ANTE"}
    amount_matches = (
        [
            row for row in semantic_matches
            if total is None or _int(row.get("amount")) in {total, incremental}
        ]
        if monetary
        else semantic_matches
    )
    applied = [
        row for row in amount_matches
        if abs(int(row.get("applied_delta") or 0)) == incremental
        and (monetary or str(row.get("formal_status") or "") == "SUPPORTED")
    ]
    if len(applied) > 1:
        result = "DUPLICATED"
    elif applied:
        result = "APPLIED"
    elif amount_matches:
        result = "LOST"
    elif semantic_matches:
        result = "WRONG_AMOUNT"
    elif same_actor_street:
        result = "LOST"
    else:
        result = "LOST"
    return {
        "source_frame_index": primary.get("source_frame_index"),
        "street": street,
        "actor": actor,
        "actor_seat": primary.get("actor_seat"),
        "primary_action": primary.get("semantic_action"),
        "primary_total": total,
        "expected_ledger_delta": incremental,
        "actual_matching_ledger_deltas": [abs(int(row.get("applied_delta") or 0)) for row in amount_matches],
        "matching_ledger_events": [_event_public(row) for row in amount_matches],
        "result": result,
    }


def _forced_bet_audit(hand: Mapping[str, Any], math: Mapping[str, Any], hand_no: int) -> dict[str, Any]:
    normalization = dict(hand.get("starting_stack_normalization") or {})
    center_ante = _int(normalization.get("displayed_ante_pool"))
    ante_amount = _int(normalization.get("ante_amount"))
    occupied = _int(normalization.get("occupied_seat_count"))
    center_ante_status = "SUPPORTED" if center_ante is not None else "UNRESOLVED"
    if center_ante is None and ante_amount is not None and occupied is not None:
        center_ante = int(ante_amount * occupied)
        center_ante_status = "DERIVED"
    math_events = list(math.get("events") or [])
    ante_rows = [row for row in math_events if row.get("semantic_type") == "ANTE"]
    applied_antes = [row for row in ante_rows if int(row.get("applied_delta") or 0) < 0]
    sb = next((row for row in math_events if row.get("semantic_type") == "SMALL_BLIND" and int(row.get("applied_delta") or 0) < 0), None)
    bb = next((row for row in math_events if row.get("semantic_type") == "BIG_BLIND" and int(row.get("applied_delta") or 0) < 0), None)
    applied_ante_total = sum(abs(int(row.get("applied_delta") or 0)) for row in applied_antes)
    sb_amount = abs(int(sb.get("applied_delta") or 0)) if sb else None
    bb_amount = abs(int(bb.get("applied_delta") or 0)) if bb else None
    observed_initial = {1: 730, 2: 695, 3: 695, 4: 695, 5: 805, 6: 805, 7: 805}.get(hand_no)
    expected = (
        center_ante + int(sb_amount or 0) + int(bb_amount or 0)
        if center_ante is not None and sb_amount is not None and bb_amount is not None
        else None
    )
    status = "SUPPORTED" if expected == observed_initial else "CONTRADICTED" if expected is not None else "UNRESOLVED"
    return {
        "hand": hand_no,
        "ante_per_player": ante_amount,
        "occupied_seats": occupied,
        "ante_posters_observed_by_math": len(ante_rows),
        "ante_posters_applied_to_math": len(applied_antes),
        "center_ante_pool": center_ante,
        "center_ante_status": center_ante_status,
        "ante_total_applied_to_math": applied_ante_total,
        "missing_ante_chips": None if center_ante is None else center_ante - applied_ante_total,
        "small_blind": sb_amount,
        "big_blind": bb_amount,
        "expected_initial_live_pot": expected,
        "observed_initial_top": observed_initial,
        "status": status,
    }


def build(smoke: Mapping[str, Any], pot_audit: Mapping[str, Any]) -> dict[str, Any]:
    hands = [dict(row) for row in smoke["production_result"]["data"]["hand"]["assembled_hands"]]
    math_reports = _math_reports(hands)
    fps = float((smoke.get("video") or {}).get("fps") or 20.0)
    contradictions: list[dict[str, Any]] = []
    for ordinal, row in enumerate(
        [item for item in pot_audit.get("round_close_rows") or [] if item.get("report_status") == "CONTRADICTED"],
        1,
    ):
        hand_no = int(row["hand"])
        frame = int(row["source_frame_index"])
        street = str(row["street"])
        category = CATEGORY_BY_KEY.get((hand_no, frame, street))
        if category is None:
            raise RuntimeError(f"unclassified contradiction: H{hand_no} frame={frame} street={street}")
        primary_rows, chat_rows = _frame_events(hands[hand_no - 1], frame)
        contradiction = {
            "ordinal": ordinal,
            "hand": hand_no,
            "source_frame_index": frame,
            "timestamp_sec": round(frame / fps, 3),
            "timestamp": _time_label(frame / fps),
            "street": street,
            **_primary_evidence(primary_rows),
            "chat_hints": chat_rows,
            "math_state": {
                "reported_pot_math_expected_chips": row.get("pot_math_expected_chips"),
                **_ledger_context(list(math_reports[hand_no - 1].get("events") or []), frame),
            },
            "center_collected_pot_chips": row.get("center_collected_pot_chips"),
            "top_live_pot_chips": row.get("top_live_pot_chips"),
            "outstanding_bets_by_seat": row.get("known_outstanding_bets_by_seat"),
            "sum_outstanding_bets_chips": row.get("sum_outstanding_bets_chips"),
            "computed_top_live_pot_chips": row.get("computed_top_live_pot_chips"),
            "exact_chip_difference": row.get("difference_chips"),
            "category": category,
            "contradiction_type": CATEGORY_NAMES[category],
            "classification_reason": REASONS[category],
        }
        contradictions.append(contradiction)
    if len(contradictions) != 57:
        raise RuntimeError(f"expected 57 contradictions, found {len(contradictions)}")

    projections = [
        _projection(primary, list(math_reports[index].get("events") or []))
        for index, hand in enumerate(hands)
        for primary in hand.get("primary_betting_events") or []
    ]
    forced = [_forced_bet_audit(hand, math_reports[index], index + 1) for index, hand in enumerate(hands)]
    category_counts: dict[str, int] = {}
    for row in contradictions:
        key = row["contradiction_type"]
        category_counts[key] = category_counts.get(key, 0) + 1

    h6 = hands[5]
    h6_rows = [row for row in contradictions if row["hand"] == 6]
    h6_norm = dict(h6.get("starting_stack_normalization") or {})
    h6_expected = dict(h6.get("expected_actor_report") or {})
    h6_seats = dict(h6_norm.get("seats") or {})
    h6_report = {
        "center_ante": h6_norm.get("displayed_ante_pool"),
        "small_blind": (h6.get("blinds") or {}).get("small_blind"),
        "big_blind": (h6.get("blinds") or {}).get("big_blind"),
        "observed_top_sequence": [805, 1330, 980],
        "raise_sizing_raw": "700 2.",
        "raise_sizing_status": "UNRESOLVED: invalid_numeric_grouping",
        "primary_raise_to": None,
        "observed_combined_stack_delta_after_raise_and_return": -175,
        "expected_incremental_raise_delta": -525,
        "uncalled_return_event": 350,
        "math_final_pot": 175,
        "observed_final_top": 980,
        "seat3_snapshot_state": (h6_seats.get("3") or {}).get("seat_state"),
        "seat3_in_active_action_order": 3 in list(h6_expected.get("active_seats_at_start") or []),
        "seat3_auto_fold_status": next(
            (row.get("status") for row in h6_expected.get("events") or [] if row.get("resolved_actor_seat") == 3),
            None,
        ),
        "seat4_in_roster": "4" in dict(h6.get("seat_map") or {}),
        "seat4_in_active_action_order": 4 in list(h6_expected.get("active_seats_at_start") or []),
        "first_frame_street": h6_rows[-1]["street"] if h6_rows else None,
        "primary_actions_emitted": len(h6.get("primary_betting_events") or []),
        "verdict": "PARTIAL",
    }

    root_summary = [
        {"root_cause": "FORCED_BET_NOT_IN_LEDGER", "root_errors": 7, "downstream_contradictions": 57, "hands": "H1-H7", "detail": "34 known ante contributions are absent across seven hand ledgers; SB/BB are applied correctly."},
        {"root_cause": "PRIMARY_ACTION_NOT_APPLIED_TO_LEDGER", "root_errors": 5, "downstream_contradictions": 18, "hands": "H1,H4,H7", "detail": "Five correctly reconstructed monetary PRIMARY actions are absent/rejected in shadow math."},
        {"root_cause": "STREET/HAND START ATTRIBUTION", "root_errors": 4, "downstream_contradictions": 24, "hands": "H2,H4,H5,H6", "detail": "First-frame stale street/pot state poisons H2/H5/H6 primary reconstruction; H4 has one stale initial top."},
        {"root_cause": "SIZING_NUMERIC_ERROR", "root_errors": 5, "downstream_contradictions": 5, "hands": "H1,H4,H5,H6,H7", "detail": "Includes 11415, 71295, 71505, raw '700 2.', and 1981 versus exact 981 transition."},
        {"root_cause": "UNCALLED_RETURN_ERROR", "root_errors": 3, "downstream_contradictions": 3, "hands": "H4,H6,H7", "detail": "H4 reads 596, H6 subtracts correct 350 from a ledger missing raise+ante, H7 return 981 is not represented as return."},
        {"root_cause": "LEDGER_CHECKPOINT_LOOKUP", "root_errors": 1, "downstream_contradictions": 3, "hands": "H1", "detail": "Old report lookup chooses the last canonical event with frame<=checkpoint rather than the temporally nearest event."},
        {"root_cause": "POT_SWEEP_TIMING_ERROR", "root_errors": 1, "downstream_contradictions": 1, "hands": "H4", "detail": "Frame 3760 is marked closed while the 600 raise remains outstanding."},
        {"root_cause": "SIT_OUT_ACTION_ORDER_ERROR", "root_errors": 1, "downstream_contradictions": 2, "hands": "H6", "detail": "Seat3 is detected SITOUT but remains in active_seats_at_start and its auto-fold is contradicted."},
    ]
    return {
        "schema_version": "smoke01.remaining-57-forensic.v1",
        "source_smoke": "debug/live_pot_semantics_smoke01_verified_20260815.json",
        "source_pot_audit": "debug/live_pot_semantics_smoke01_verified_20260815_pot_audit.json",
        "contradiction_count": len(contradictions),
        "category_counts": category_counts,
        "root_cause_summary": root_summary,
        "contradictions": contradictions,
        "primary_action_projection": projections,
        "forced_bet_audit": forced,
        "h6_real_smoke": h6_report,
        "systemic_root_cause_count": len(root_summary),
        "independent_bug_count": 8,
        "notes": [
            "Downstream counts overlap because one checkpoint can carry both a missing ante offset and a later missing action.",
            "The 57 report rows are symptoms, not 57 independent accounting bugs.",
            "H3 has no rows among the 57, but its shadow replay contains stale H2 return/payout events and is independently contradicted.",
            "No production behavior was changed by this audit.",
        ],
    }


def markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# smoke_01 — remaining 57 contradiction forensic audit",
        "",
        "Diagnostic only. No production behavior was changed.",
        "",
        "## Root-cause ranking",
        "",
        "| Root cause | Root errors | Downstream contradictions | Hands |",
        "|---|---:|---:|---|",
    ]
    for row in report["root_cause_summary"]:
        lines.append(f"| {row['root_cause']} | {row['root_errors']} | {row['downstream_contradictions']} | {row['hands']} |")
    lines += [
        "",
        "## All 57 contradictions",
        "",
        "| # | Hand | Time | Street | PRIMARY action(s) | Math | Center | Top | Outstanding | Difference | Category |",
        "|---:|---:|---:|---|---|---:|---:|---:|---|---:|---|",
    ]
    for row in report["contradictions"]:
        actions = ", ".join(
            f"s{item.get('actor_seat')} {item.get('semantic_action')} {item.get('total_street_contribution')}"
            for item in row["actions"]
        ) or "none"
        lines.append(
            f"| {row['ordinal']} | H{row['hand']} | {row['timestamp']} | {row['street']} | {actions} | "
            f"{row['math_state']['reported_pot_math_expected_chips']} | {row['center_collected_pot_chips']} | "
            f"{row['top_live_pot_chips']} | {row['outstanding_bets_by_seat']} | {row['exact_chip_difference']} | "
            f"{row['contradiction_type']} |"
        )
    lines += [
        "",
        "## PRIMARY action → ledger projection",
        "",
        "| Hand/Frame | Street | PRIMARY action | Expected delta | Actual matching deltas | Result |",
        "|---|---|---|---:|---|---|",
    ]
    hand_ranges = [(1, 0, 1600), (2, 1640, 2760), (3, 2800, 3520), (4, 3560, 4800), (5, 4840, 5640), (6, 5680, 6200), (7, 6240, 10**9)]
    for row in report["primary_action_projection"]:
        frame = int(row.get("source_frame_index") or -1)
        hand = next((number for number, start, end in hand_ranges if start <= frame <= end), "?")
        lines.append(
            f"| H{hand}/{row.get('source_frame_index')} | {row['street']} | s{row['actor_seat']} {row['primary_action']} {row['primary_total']} | "
            f"{row['expected_ledger_delta']} | {row['actual_matching_ledger_deltas']} | {row['result']} |"
        )
    lines += [
        "",
        "## Forced bets",
        "",
        "| Hand | Ante/player | Posters applied/observed | Center ante | Applied ante | Missing ante | SB | BB | Expected initial | Observed top | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["forced_bet_audit"]:
        lines.append(
            f"| H{row['hand']} | {row['ante_per_player']} | {row['ante_posters_applied_to_math']}/{row['ante_posters_observed_by_math']} | "
            f"{row['center_ante_pool']} | {row['ante_total_applied_to_math']} | {row['missing_ante_chips']} | {row['small_blind']} | "
            f"{row['big_blind']} | {row['expected_initial_live_pot']} | {row['observed_initial_top']} | {row['status']} |"
        )
    lines += [
        "",
        "## H6 real smoke",
        "",
        "```json",
        json.dumps(report["h6_real_smoke"], ensure_ascii=False, indent=2),
        "```",
        "",
        "The JSON companion contains full math-before/after, stack, sizing, and chat evidence for every row.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--pot-audit", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()
    report = build(_load(Path(args.smoke)), _load(Path(args.pot_audit)))
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(markdown(report), encoding="utf-8")
    print(json.dumps({
        "contradictions": report["contradiction_count"],
        "categories": report["category_counts"],
        "systemic_roots": report["systemic_root_cause_count"],
        "json": args.out_json,
        "markdown": args.out_md,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

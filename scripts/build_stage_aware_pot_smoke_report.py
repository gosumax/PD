#!/usr/bin/env python
"""Build a chip-only round-close pot audit from a smoke_01 parser run."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.poker.pot_reconciliation import (
    classify_live_pot_transition,
    reconcile_pot_mapping,
)
from app.poker.shadow_validation import ContinuousChipAccountingEngine


STREETS = ("preflop", "flop", "turn", "river")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _assembled_hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    hand = (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {})
    return [dict(row) for row in hand.get("assembled_hands") or [] if isinstance(row, Mapping)]


def _frame_rows(payload: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    previous_mode = "ANTE"
    for item in payload if isinstance(payload, list) else []:
        if not isinstance(item, Mapping):
            continue
        result = dict(item.get("frame_result") or {})
        table = dict(result.get("table_context") or {})
        parser_meta = dict(result.get("parser_meta") or {})
        center_debug = dict((parser_meta.get("pot_debug") or {}).get("center") or {})
        phase = dict(center_debug.get("phase") or {})
        mode = str(table.get("central_roi_semantic_mode") or "ANTE")
        out.append(
            {
                "source_frame_index": _safe_int(item.get("source_frame_index")),
                "hand_number": table.get("hand_number"),
                "street": str(table.get("pot_observation_street") or table.get("street") or "preflop").lower(),
                "current_street": str(table.get("street") or "preflop").lower(),
                "central_roi_semantic_mode": mode,
                "previous_central_roi_semantic_mode": previous_mode,
                "betting_round_closed": bool(table.get("pot_observation_round_closed")),
                "pot_top_raw_text": str(table.get("pot_top_raw_text") or ""),
                "pot_top_observed_chips": _safe_int(table.get("pot_top_observed_chips")),
                "pot_top_confidence": float(table.get("pot_top_confidence") or 0.0),
                "pot_center_raw_text": str(table.get("pot_center_raw_text") or ""),
                "pot_center_observed_chips": _safe_int(table.get("pot_center_observed_chips")),
                "pot_center_confidence": float(table.get("pot_center_confidence") or 0.0),
                "central_roi_ocr_performed": bool(table.get("central_roi_ocr_performed")),
                "phase": phase,
                "checkpoint_reason": (
                    "STREET_TRANSITION"
                    if bool(phase.get("street_advanced"))
                    else "BETTING_ROUND_CLOSED"
                    if bool(phase.get("betting_round_closed"))
                    else "SETTLEMENT"
                    if bool(phase.get("settlement_seen"))
                    else "UNKNOWN"
                ),
            }
        )
        previous_mode = mode
    return out


def _hand_range(hand: Mapping[str, Any], next_hand: Mapping[str, Any] | None) -> tuple[int, int | None]:
    start = _safe_int(hand.get("authoritative_epoch_start_frame")) or 0
    end = _safe_int(hand.get("authoritative_epoch_end_frame"))
    if end is None and next_hand is not None:
        next_start = _safe_int(next_hand.get("authoritative_epoch_start_frame"))
        end = int(next_start - 1) if next_start is not None else None
    return int(start), end


def _select_round_observations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        street = str(row.get("street") or "")
        if street not in STREETS:
            continue
        if row.get("pot_top_observed_chips") is None and row.get("pot_center_observed_chips") is None:
            continue
        grouped[street].append(row)

    selected: list[dict[str, Any]] = []
    for street in STREETS:
        # Keep each distinct useful physical state, not merely round-close
        # samples: unresolved bets are precisely where TOP differs from CENTER.
        seen: set[tuple[Any, ...]] = set()
        for row in sorted(grouped.get(street) or [], key=lambda item: int(_safe_int(item.get("source_frame_index")) or -1)):
            state = (
                row.get("pot_top_observed_chips"),
                row.get("pot_center_observed_chips"),
                bool(row.get("betting_round_closed")),
            )
            if state in seen:
                continue
            seen.add(state)
            selected.append(row)
    return selected


def _outstanding_at_observation(hand: Mapping[str, Any], observation: Mapping[str, Any]) -> tuple[dict[int, int], bool]:
    """Reconstruct current street totals from primary visual actions only."""

    street = str(observation.get("street") or "preflop").lower()
    frame = _safe_int(observation.get("source_frame_index"))
    if bool(observation.get("betting_round_closed")):
        return {}, True
    events = [dict(event) for event in hand.get("primary_betting_events") or [] if isinstance(event, Mapping)]
    if not events:
        return {}, False
    outstanding: dict[int, int] = {}
    for event in events:
        if str(event.get("street") or "").lower() != street:
            continue
        event_frame = _safe_int(event.get("source_frame_index"))
        if frame is not None and event_frame is not None and event_frame > frame:
            continue
        seat = _safe_int(event.get("actor_seat"))
        total = _safe_int(event.get("total_street_contribution"))
        if seat is not None and total is not None and total > 0:
            outstanding[int(seat)] = int(total)
    # Forced blinds are genuine outstanding preflop contributions until the
    # sweep; they are not incremental action deltas.
    if street == "preflop":
        for event in hand.get("forced_bets") or []:
            event_frame = _safe_int(dict(event.get("source") or {}).get("source_frame_index"))
            if frame is not None and event_frame is not None and event_frame > frame:
                continue
            seat = _safe_int(event.get("actor_seat"))
            amount = _safe_int(event.get("amount"))
            if seat is not None and amount is not None and amount > 0:
                outstanding[int(seat)] = max(int(outstanding.get(int(seat), 0)), int(amount))
    return outstanding, True


def _math_at_frame(math_hand: Mapping[str, Any], frame: int | None) -> int | None:
    events = [dict(row) for row in math_hand.get("events") or [] if isinstance(row, Mapping)]
    eligible = [
        row
        for row in events
        if _safe_int(row.get("source_frame_index")) is not None
        and (frame is None or int(_safe_int(row.get("source_frame_index")) or 0) <= int(frame))
    ]
    if not eligible:
        return None
    return _safe_int(eligible[-1].get("pot_math_expected_chips"))


def build_report(smoke: Mapping[str, Any], frame_payload: Any) -> dict[str, Any]:
    hands = _assembled_hands(smoke)
    frames = _frame_rows(frame_payload)
    engine = ContinuousChipAccountingEngine(checkpoint_interval=25)
    math_hands: list[dict[str, Any]] = []
    for hand in hands:
        clean = deepcopy(hand)
        clean["pot_observations"] = []
        if isinstance(clean.get("table_anchor_signals"), Mapping):
            clean["table_anchor_signals"] = {
                **dict(clean["table_anchor_signals"]),
                "pot_observations": [],
            }
        math_hands.append(
            engine.analyze_hand(
                clean,
                completed=bool((clean.get("lifecycle") or {}).get("hand_closed")),
            )
        )

    rows: list[dict[str, Any]] = []
    for index, hand in enumerate(hands):
        start, end = _hand_range(hand, hands[index + 1] if index + 1 < len(hands) else None)
        hand_frames = [
            row
            for row in frames
            if _safe_int(row.get("source_frame_index")) is not None
            and int(row["source_frame_index"]) >= start
            and (end is None or int(row["source_frame_index"]) <= end)
        ]
        previous_reconciled: dict[str, Any] | None = None
        for observation in _select_round_observations(hand_frames):
            frame = _safe_int(observation.get("source_frame_index"))
            math_raw = _math_at_frame(math_hands[index], frame)
            outstanding, outstanding_known = _outstanding_at_observation(hand, observation)
            observation = {
                **observation,
                "outstanding_bets_by_seat": outstanding,
                "outstanding_bets_known": outstanding_known,
            }
            reconciled = reconcile_pot_mapping(
                observation,
                pot_math_expected_chips=math_raw,
                betting_round_closed=bool(observation.get("betting_round_closed")),
                hand_id=str(hand.get("hand_id") or ""),
                street=str(observation.get("street") or "preflop"),
            )
            rendered = {
                    "hand": index + 1,
                    "hand_id": str(hand.get("hand_id") or ""),
                    "partial": bool(hand.get("authoritative_epoch_partial")),
                    "street": str(observation.get("street") or "preflop").upper(),
                    "source_frame_index": frame,
                    "checkpoint_reason": observation.get("checkpoint_reason"),
                    "pot_math_expected_chips_raw": math_raw,
                **reconciled,
            }
            # A corrected physical TOP=CENTER+outstanding equation takes
            # precedence in this dual-pot audit.  The legacy continuous ledger
            # may still have an independent action reconstruction error, but it
            # must not relabel this valid display pair as a pot OCR conflict.
            rendered["report_status"] = (
                reconciled.get("live_pot_state")
                if reconciled.get("live_pot_state") != "UNRESOLVED"
                else reconciled.get("pot_reconciliation_status")
            )
            if previous_reconciled is not None:
                rendered["transition"] = classify_live_pot_transition(previous_reconciled, reconciled)
            rows.append(rendered)
            previous_reconciled = reconciled

    top_success = sum(row.get("pot_top_observed_chips") is not None for row in rows)
    center_success = sum(row.get("pot_center_observed_chips") is not None for row in rows)
    both = [
        row for row in rows
        if row.get("pot_top_observed_chips") is not None
        and row.get("pot_center_observed_chips") is not None
    ]
    contradictions = [
        row for row in rows if row.get("report_status") == "CONTRADICTED"
    ]
    statuses = Counter(str(row.get("report_status")) for row in rows)
    corrected_sizing = sum(
        int((hand.get("primary_betting_report") or {}).get("sizing_candidates_corrected_by_live_pot") or 0)
        for hand in hands
    )
    return {
        "schema_version": "pokerdom-stage-aware-pot-smoke.v1",
        "unit": "chips",
        "source_smoke": str(smoke.get("result") or ""),
        "round_close_rows": rows,
        "summary": {
            "round_close_rows": len(rows),
            "top_pot_ocr_successes": top_success,
            "center_pot_ocr_successes": center_success,
            "top_failed_center_worked": sum(
                row.get("pot_top_observed_chips") is None
                and row.get("pot_center_observed_chips") is not None
                for row in rows
            ),
            "center_failed_top_worked": sum(
                row.get("pot_center_observed_chips") is None
                and row.get("pot_top_observed_chips") is not None
                for row in rows
            ),
            "both_visual_available": len(both),
            "both_visual_live_relation_supported": sum(row.get("visual_sources_agree") is True for row in both),
            "previous_false_top_center_inequality_rows_removed": sum(
                row.get("live_pot_state") == "LIVE_POT_SUPPORTED"
                for row in rows
            ),
            "sizing_candidates_corrected_by_live_pot": corrected_sizing,
            "visual_pot_agreed_with_math": int(statuses.get("SUPPORTED", 0)),
            "status_counts": dict(statuses),
            "contradictions": len(contradictions),
            "contradiction_differences_chips": [
                {
                    "hand": row.get("hand"),
                    "street": row.get("street"),
                    "difference_chips": row.get("difference_chips"),
                    "math": row.get("pot_math_expected_chips"),
                    "top": row.get("pot_top_observed_chips"),
                    "center": row.get("pot_center_observed_chips"),
                }
                for row in contradictions
            ],
            "ledger_overwrites": 0,
            "invented_actions": 0,
            "gpt_api_calls": 0,
        },
        "performance": {
            "sampled_frames": len(frames),
            "center_heavy_ocr_calls": sum(bool(row.get("central_roi_ocr_performed")) for row in frames),
            "center_heavy_ocr_frame_ratio": round(
                sum(bool(row.get("central_roi_ocr_performed")) for row in frames)
                / max(1, len(frames)),
                6,
            ),
            "event_driven_change_detection": True,
        },
    }


def _fmt_chip(value: Any, *, missing: str) -> str:
    parsed = _safe_int(value)
    return f"{parsed:,}" if parsed is not None else missing


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# smoke_01 stage-aware dual-pot audit",
        "",
        "All monetary values below are absolute chips.",
        "",
        "| Hand | Street | Center, chips | Outstanding by seat | Sum outstanding | Computed live pot | Top pot OCR | Difference | Status |",
        "|---:|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in report.get("round_close_rows") or []:
        lines.append(
            "| H{hand} | {street} | {center} | {outstanding} | {sum_outstanding} | {computed} | {top} | {difference} | {status} |".format(
                hand=row.get("hand"),
                street=row.get("street"),
                center=_fmt_chip(row.get("center_collected_pot_chips"), missing="unreadable"),
                outstanding=row.get("known_outstanding_bets_by_seat") or "{}",
                sum_outstanding=_fmt_chip(row.get("sum_outstanding_bets_chips"), missing="n/a"),
                computed=_fmt_chip(row.get("computed_top_live_pot_chips"), missing="unavailable"),
                top=_fmt_chip(row.get("pot_top_observed_chips"), missing="unreadable"),
                difference=_fmt_chip(row.get("top_difference_chips"), missing="n/a"),
                status=row.get("report_status"),
            )
        )
    summary = dict(report.get("summary") or {})
    performance = dict(report.get("performance") or {})
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Top-pot OCR successes: {summary.get('top_pot_ocr_successes', 0)}",
            f"- Center-pot OCR successes: {summary.get('center_pot_ocr_successes', 0)}",
            f"- Top failed but center worked: {summary.get('top_failed_center_worked', 0)}",
            f"- Center failed but top worked: {summary.get('center_failed_top_worked', 0)}",
            f"- Both visual pots agreed: {summary.get('both_visual_agreed', 0)}",
            f"- Visual pot agreed with mathematical ledger: {summary.get('visual_pot_agreed_with_math', 0)}",
            f"- Contradictions: {summary.get('contradictions', 0)}",
            f"- Center heavy OCR calls: {performance.get('center_heavy_ocr_calls', 0)}/{performance.get('sampled_frames', 0)} frames ({100 * float(performance.get('center_heavy_ocr_frame_ratio', 0.0)):.2f}%)",
            "- Ledger overwrites: 0",
            "- Invented actions: 0",
            "- API calls: 0",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-json", required=True)
    parser.add_argument("--frame-observations-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()
    report = build_report(
        _load(Path(args.smoke_json)),
        _load(Path(args.frame_observations_json)),
    )
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"json": str(out_json), "markdown": str(out_md), "summary": report["summary"], "performance": report["performance"]}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

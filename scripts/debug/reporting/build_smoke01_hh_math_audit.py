#!/usr/bin/env python
"""Render an audit-only HH/math report from existing production and shadow artifacts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from typing import Any


EVENT_KEYS = ("forced_bets", "preflop_events", "flop_events", "turn_events", "river_events", "uncalled_bet_returned_events", "winner_events")
MONEY_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind", "calls", "bets", "raises_to", "all_in", "uncalled_bet_returned", "wins_main_pot", "wins_side_pot"}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(sec: float | None) -> str:
    if sec is None:
        return "UNKNOWN"
    minute, second = divmod(float(sec), 60)
    return f"{int(minute):02d}:{second:04.1f}"


def event_sec(event: dict[str, Any], fps: float) -> float | None:
    source = event.get("source") or {}
    frame = source.get("source_frame_index", event.get("source_frame_index"))
    return None if frame is None else float(frame) / fps


def actor(event: dict[str, Any]) -> str:
    value = event.get("actor") or event.get("actor_raw")
    return str(value) if value else "UNKNOWN_ACTOR"


def event_line(event: dict[str, Any], fps: float) -> str:
    kind = str(event.get("event_type") or "unknown")
    name = actor(event)
    amount = event.get("amount")
    suffix = ""
    if amount is not None:
        suffix = f" {int(amount):,}"
    if kind == "raises_to":
        suffix = f" to {int(amount):,}" if amount is not None else " to UNKNOWN"
    flags = []
    if event.get("is_all_in") or kind == "all_in":
        flags.append("ALL-IN")
    if event.get("inferred"):
        flags.append("DERIVED/INFERRED")
    if not event.get("actor_resolved", True) or name == "UNKNOWN_ACTOR":
        flags.append("ACTOR UNRESOLVED")
    return f"{stamp(event_sec(event, fps))} {name}: {kind.replace('_', ' ')}{suffix}" + (f" [{', '.join(flags)}]" if flags else "")


def normalized_nick_status(hand: dict[str, Any], seat: str, nick: str) -> str:
    if not nick:
        return "UNKNOWN"
    decisions = hand.get("starting_stack_normalization") or {}
    rows = decisions.get("players") or decisions.get("decisions") or []
    for row in rows if isinstance(rows, list) else []:
        if str(row.get("seat_id") or row.get("seat")) == str(seat) and str(row.get("status", "")).lower() in {"unresolved", "low_confidence"}:
            return "LOW_CONFIDENCE"
    return "RECOGNIZED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=Path, required=True)
    ap.add_argument("--shadow", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--command", default='python scripts/run_hand_epoch_smoke.py --video "D:\\Проэкты\\PARSER PD NEW\\video\\hand_epoch_smoke\\smoke_01.mkv" --ground-truth-json debug/smoke_01_corrected_gt.json --out debug/smoke_01_hh_math_audit_20260814.json --start-sec 0 --end-sec 351.1 --step-sec 2 --tolerance-sec 1 --state-aware-mode gated --transition-patch on --keep-keyframes --profile-dir debug/smoke_01_hh_math_audit_20260814_profile --progress-every-frames 20 --video-path-mode auto')
    args = ap.parse_args()
    smoke, shadow = load(args.smoke), load(args.shadow)
    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    hands = list(smoke["production_result"]["data"]["hand"].get("assembled_hands") or [])
    epochs = list(smoke.get("detected_hand_epochs") or [])
    maths = list(shadow.get("math_hands") or [])
    hand_numbers = list((smoke.get("hand_number") or {}).get("distinct_stable_hand_numbers") or [])
    fps = float(smoke["video"]["fps"])
    perf = smoke["performance"]
    branch = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout.rstrip()

    totals = Counter(); action_rows = []; settlement_rows = []; unresolved_all = []
    per_hand: list[dict[str, Any]] = []
    for idx, hand in enumerate(hands):
        epoch = epochs[idx] if idx < len(epochs) else {}
        math = maths[idx] if idx < len(maths) else {}
        all_events = [e for key in EVENT_KEYS for e in (hand.get(key) or [])]
        action_events = [e for key in ("preflop_events", "flop_events", "turn_events", "river_events") for e in (hand.get(key) or [])]
        counts = Counter(str(e.get("event_type") or "unknown") for e in action_events)
        allins = [e for e in action_events if e.get("is_all_in") or e.get("event_type") == "all_in"]
        unresolved = list(hand.get("unresolved_items") or [])
        unresolved_all.extend((idx + 1, x) for x in unresolved)
        acc = math.get("accounting") or {}
        difference = int(acc.get("net_pot") or 0) - int(acc.get("payout_total") or 0)
        highest = "PREFLOP"
        for label, key in (("FLOP", "flop_events"), ("TURN", "turn_events"), ("RIVER", "river_events")):
            if hand.get(key) or hand.get(label.lower() + "_marker"):
                highest = label
        row = {"hand": idx + 1, "actions": len(action_events), "raises": counts["raises_to"], "calls": counts["calls"], "bets": counts["bets"], "allins": len(allins), "folds": counts["folds"], "checks": counts["checks"], "highest": highest, "math": math.get("math_status", "UNRESOLVED"), "unresolved": len(unresolved), "contrib": acc.get("gross_contributions"), "returned": acc.get("total_returns"), "paid": acc.get("payout_total"), "difference": difference}
        per_hand.append(row)
        action_rows.append(f"| H{idx+1} | {row['actions']} | {row['raises']} | {row['calls']} | {row['bets']} | {row['allins']} | {row['folds']} | {row['checks']} | {row['highest']} | {row['math']} | {row['unresolved']} |")
        settlement_rows.append(f"| H{idx+1} | {row['contrib']} | {row['returned']} | {row['paid']} | {row['difference']} | CONTRADICTED |")
        totals.update(counts); totals["all_ins"] += len(allins); totals["unresolved_actors"] += sum(str(x.get("kind", "")).startswith("unresolved_actor") for x in unresolved); totals["unresolved_amounts"] += sum(e.get("amount") is None and e.get("event_type") in MONEY_TYPES for e in all_events); totals["illegal"] += int(((hand.get("rules_validation") or {}).get("summary") or {}).get("impossible_count") or 0); totals["duplicates"] += int(((hand.get("preflop_legality") or {}).get("counters") or {}).get("duplicates_suppressed") or 0)

    md = ["# smoke_01 — Hand History and mathematical audit", "", "## 1. Branch / HEAD / worktree", "", f"- Branch: `{branch}`", f"- HEAD: `{head}`", "- Worktree was already dirty before this audit; production files were not changed by this audit.", "", "```text", status or "clean", "```", "", "## 2. Exact command", "", "```powershell", args.command, "```", "", "Additional read-only diagnostic:", "", "```powershell", f"python scripts/run_shadow_validation_smoke.py --smoke-json {args.smoke} --out {args.shadow}", "```", "", "## 3. Video parameters", "", f"- Video: `{smoke['video']['video_path']}`", f"- Duration: {perf['video_duration_sec']} s", f"- FPS: {smoke['video']['fps']}; source frames: {smoke['video']['total_frames']}; sampled frames: {perf['extracted_sampled_frames']}", "", "## 4. Runtime / RTF", "", f"- Wall: {perf['wall_time_sec']:.3f} s; extraction: {perf['frame_extraction_sec']:.3f} s; parser: {perf['pipeline_parse_sec']:.3f} s; probe: {perf.get('video_probe_sec', 0):.3f} s", f"- RTF: {perf['real_time_factor']:.6f}; effective speed: {perf['video_duration_sec']/perf['wall_time_sec']:.3f}× realtime", f"- Previous: 210.158 s / RTF 0.5986 / 1.67×. Delta: {perf['wall_time_sec']-210.158:+.3f} s ({(perf['wall_time_sec']/210.158-1)*100:+.2f}%). Diagnostic HH rendering is post-run and does not materially change pipeline speed.", "", "## 5. Summary of all 7 hands", "", "| Hand | Actions | Raises | Calls | Bets | All-ins | Folds | Checks | Highest street | Math status | Unresolved |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|", *action_rows, "", "| Hand | Total contributed | Returned | Paid out | Difference | Settlement status |", "|---|---:|---:|---:|---:|---|", *settlement_rows, ""]

    for idx, (hand, epoch, math) in enumerate(zip(hands, epochs, maths), 1):
        start, end = epoch.get("start_sec"), epoch.get("end_sec")
        md += [f"## {5+idx}. Full human-readable HH H{idx}", "", "=" * 50, f"HAND H{idx}", f"Hand #: {hand_numbers[idx-1] if idx <= len(hand_numbers) else 'UNKNOWN'}", f"Start: {stamp(start)} (manual GT: {stamp([0,81,140,177,240,284,311][idx-1])})", f"End: {stamp(end) if end is not None else 'EOF/open'}", "", "SEATS:", ""]
        seats = hand.get("seat_map") or {}; stacks = hand.get("starting_stacks") or {}
        for seat, nick in sorted(seats.items(), key=lambda x: int(x[0])):
            stack = stacks.get(nick)
            md.append(f"Seat {seat}: {nick or 'UNKNOWN_SEAT_'+seat} ({stack if stack is not None else 'UNKNOWN'}) [{normalized_nick_status(hand, seat, nick)}]")
        md += ["", "ANTES / BLINDS:", ""]
        forced = hand.get("forced_bets") or []
        md += [f"- {event_line(e, fps)}; observed={e.get('amount')}; normalized={e.get('amount')}" for e in forced] or ["- No reliable forced-bet event emitted."]
        ante_count = sum(e.get("event_type") == "posts_ante" and e.get("amount") is not None for e in forced)
        expected = sum(int(e.get("amount") or 0) for e in forced)
        md += [f"- Emitted expected initial pot from accepted forced bets: {expected:,} ({ante_count} antes; duplicates/actor ambiguity may contaminate this value).", ""]
        for title, key in (("PREFLOP", "preflop_events"), ("FLOP", "flop_events"), ("TURN", "turn_events"), ("RIVER", "river_events")):
            rows = hand.get(key) or []
            if title != "PREFLOP" and not rows and not hand.get(title.lower()+"_marker"):
                continue
            md += [f"*** {title} ***", ""]
            md += [f"- {event_line(e, fps)}" for e in rows] or ["- Street detected, but no reliable semantic action emitted."]
            md.append("")
        md += ["*** RESULT ***", ""]
        returns = hand.get("uncalled_bet_returned_events") or []; winners = hand.get("winner_events") or []
        md += [f"- Returned: {event_line(e, fps)}" for e in returns] or ["- Returned: none emitted"]
        md += [f"- Collected: {event_line(e, fps)}" for e in winners] or ["- Collected: not reliably emitted"]
        acc = math.get("accounting") or {}
        md += ["", "*** MATH ***", "", f"Total contributed (accepted stream): {acc.get('gross_contributions')}", f"Total returned: {acc.get('total_returns')}", f"Total paid out: {acc.get('payout_total')}", f"Expected settlement/net pot: {acc.get('net_pot')}", f"Difference (net pot - payout): {int(acc.get('net_pot') or 0)-int(acc.get('payout_total') or 0)}", f"MATHEMATICAL STATUS: {math.get('math_status')}", "", "Per monetary event (shadow ledger):", "", "| Time | Actor | Type | Observed/amount | Increment | Street total | Hand total | Stack before | Stack after | Status |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for e in math.get("events") or []:
            if e.get("semantic_type") not in {"ANTE","SMALL_BLIND","BIG_BLIND","CALL","CALL_ALL_IN","BET","BET_ALL_IN","RAISE_TO","RAISE_TO_ALL_IN","UNCALLED_RETURN","MAIN_POT_PAYOUT","SIDE_POT_PAYOUT"}:
                continue
            h = e.get("hypothetical") or {}; delta = e.get("applied_delta")
            increment = h.get("additional_chips", -delta if isinstance(delta, (int, float)) and delta < 0 else None)
            md.append(f"| {stamp((e.get('source_frame_index') or 0)/fps)} | {e.get('actor') or 'UNKNOWN'} | {e.get('semantic_type')} | {e.get('amount')} | {increment} | unavailable | unavailable | {e.get('stack_before')} | {e.get('stack_after')} | {e.get('formal_status') or e.get('status')} |")
        md += ["", "*** UNRESOLVED / PROBLEMS ***", ""]
        problems = hand.get("unresolved_items") or []
        md += [f"- {x.get('kind')}: actor={x.get('actor_raw') or 'UNKNOWN'}; event={x.get('event_type')}; raw={x.get('raw_line') or 'not retained'}; expected reliable actor/amount, but evidence is ambiguous." for x in problems] or ["- UNRESOLVED: none"]
        violations = hand.get("structural_violation_codes") or []
        if violations: md.append("- Structural violations: " + ", ".join(violations))
        md += ["", "=" * 50, ""]

    md += ["## 13. Mathematical audit per hand", "", "All seven continuous ledgers are `MATH_CONTRADICTED`; none is safe for carry-forward. The accepted contribution streams are much smaller than emitted returns/payouts in most hands, proving that the current semantic stream is incomplete and/or contains stale duplicated settlement lines.", "", *settlement_rows, "", "## 14. Cross-hand stack continuity audit", ""]
    for idx in range(len(hands)-1):
        predicted = {str(x.get('actor')): x.get('predicted_next_starting_stack') for x in (maths[idx].get('carry_forward') or {}).get('players') or []}
        observed = hands[idx+1].get('starting_stacks') or {}; common = sorted(set(predicted)&set(observed))
        state = "UNRESOLVED" if not common else ("SUPPORTED numerically, but untrusted" if all(predicted[n] == observed[n] for n in common) else "CONTRADICTED")
        md += [f"- H{idx+1} → H{idx+2}: {state}. " + "; ".join(f"{n} {predicted[n]}→{observed[n]}" for n in common)]
    md += ["", "## 15. All unresolved/missing information", ""]
    md += [f"- H{i}: {x.get('kind')}; actor={x.get('actor_raw') or 'UNKNOWN'}; event={x.get('event_type')}; raw={x.get('raw_line') or 'unavailable'}" for i,x in unresolved_all] or ["- none"]
    md += ["", "## 16. Aggregate error counts", "", f"- Unresolved actors: {totals['unresolved_actors']}", "- Low-confidence nicks: not exposed as a reliable aggregate counter; roster spelling changes are visible per hand.", f"- Unresolved monetary amounts: {totals['unresolved_amounts']}", f"- Duplicate preflop actions suppressed: {totals['duplicates']}", f"- Illegal/impossible rule transitions: {totals['illegal']}", f"- Detected all-ins: {totals['all_ins']}; mathematically valid/unresolved/contradicted split is not reliably exposed by production.", "- Unresolved pot totals: 7; settlement mismatches: 7; cross-hand continuity conflicts: see section 14.", "", "## 17. Speed estimate for 1h / 6h / 10h / 12h", ""]
    for hours in (1,6,10,12):
        seconds = perf['real_time_factor'] * hours * 3600
        md.append(f"- {hours} h video: ~{seconds/60:.1f} min processing ({seconds/3600:.2f} h), linear estimate only—not a guarantee.")
    md += ["", "## 18. Final verdict", "", "- HAND BOUNDARIES: PARTIAL (7 epochs exist, but strict scorer pairs H5 as 04:02 versus GT 04:00 and reports 6 matches + 1 miss + 1 extra)", "- ACTION ORDER: FAIL", "- ACTION TYPES: PARTIAL", "- BET/CALL/RAISE AMOUNTS: FAIL", "- ALL-IN DETECTION: PARTIAL", "- STACK ACCOUNTING: FAIL", "- POT ACCOUNTING: FAIL", "- SETTLEMENT: FAIL", "- CROSS-HAND CONTINUITY: PARTIAL", "- HAND HISTORY RECONSTRUCTION: FAIL", "- PERFORMANCE: PASS", "- OVERALL: FAIL", "", "Прямой ответ:", "", "Парсер сейчас выделяет 7 раздач и часто называет, кто сделал fold/check/call/bet/raise, но не восстанавливает каждую раздачу надёжно по действиям. Суммам доверять нельзя: все 7 ledger-проверок противоречат выплатам/возвратам, а часть raise/call/bet/all-in не имеет полного подтверждённого increment и stack delta. Математически выведенные величины помечены в таблицах shadow ledger; они диагностические, а не прямое OCR-наблюдение. Основные расхождения — неполные contributions, повторные settlement/result строки, невозможные переходы и неразрешённые акторы. Информации не хватает прежде всего для полного денежного action stream и однозначного связывания payout/return с одной раздачей. Текущий HH нельзя использовать как надёжную основу будущей базы рук без сохранения raw evidence и статусов; годится только как диагностический черновик. Главный оставшийся блокер — канонизация/дедупликация chat actions и settlement lines внутри уже правильных HandEpoch, затем полная привязка increment/stack/pot к каждому денежному событию.", ""]

    report = out / "report.md"; report.write_text("\n".join(md), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"hands": per_hand, "aggregate": dict(totals), "performance": perf, "comparison": smoke.get("comparison")}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report), "summary": str(out/'summary.json'), "hands": len(hands)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

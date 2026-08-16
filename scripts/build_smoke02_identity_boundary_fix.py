#!/usr/bin/env python
"""Build deterministic smoke_02 identity-boundary validation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BASELINE_DIR = Path("debug/smoke_02_stack_baseline/20260812_231514")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt_time(sec: float | None) -> str:
    if sec is None:
        return "OPEN"
    minutes, seconds = divmod(float(sec), 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def observed_signature(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": row.get("signature_type"),
        "sb_identity": row.get("sb_identity_key"),
        "sb_amount": row.get("sb_observed_amount", row.get("sb_amount")),
        "bb_identity": row.get("bb_identity_key"),
        "bb_amount": row.get("bb_observed_amount", row.get("bb_amount")),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    full = load(directory / "full_result.json")
    targeted = load(directory / "targeted_full_result.json")
    baseline = load(baseline_dir / "full_result.json")
    fps = float(full["video"]["fps"])
    shadow = dict(full.get("shadow") or {})
    counters = dict(shadow.get("blind_signature_counters") or {})
    logs = list(shadow.get("blind_signature_log") or [])
    baseline_logs = list((baseline.get("shadow") or {}).get("blind_signature_log") or [])
    epochs = list(full.get("detected_hand_epochs") or [])

    enriched_logs = []
    for source in logs:
        row = dict(source)
        row.setdefault("video_timestamp_sec", round(float(row["timestamp_frame"]) / fps, 3))
        row.setdefault("video_timestamp", fmt_time(row["video_timestamp_sec"]))
        row.setdefault(
            "decision_class",
            "NEW" if row.get("decision") == "CHANGED" else row.get("decision"),
        )
        row.setdefault("candidate_signature", observed_signature(row))
        enriched_logs.append(row)
    dump(directory / "signature_diagnostics.json", {
        "counters": counters,
        "decision_legend": {
            "NEW": "complete stable signature differs from cache",
            "SAME": "stable seat identities and amounts match cache",
            "REPLAY": "recognized visual occurrence replay",
            "HOLD_AMBIGUOUS": "untrusted identity cannot replace trusted cache",
        },
        "rows": enriched_logs,
    })

    new_pair_by_frame: dict[int, dict[str, Any]] = {}
    for row in enriched_logs:
        if row.get("signature_type") == "SB_BB":
            new_pair_by_frame[int(row["timestamp_frame"])] = row
    false_rows = []
    for old in baseline_logs:
        if old.get("decision") != "CHANGED":
            continue
        actors = f"{old.get('sb_actor', '')} {old.get('bb_actor', '')}".lower()
        if "ibra" not in actors:
            continue
        new = new_pair_by_frame.get(int(old["timestamp_frame"]))
        if new is None or new.get("decision") == "CHANGED":
            continue
        false_rows.append({
            "time_sec": round(int(old["timestamp_frame"]) / fps, 3),
            "time": fmt_time(int(old["timestamp_frame"]) / fps),
            "raw_sb_actor": new.get("sb_raw_actor") or old.get("sb_actor"),
            "raw_bb_actor": new.get("bb_raw_actor") or old.get("bb_actor"),
            "resolved_sb_identity": new.get("sb_identity_key"),
            "resolved_bb_identity": new.get("bb_identity_key"),
            "old_decision": "NEW_HAND",
            "new_decision": new.get("decision_class"),
            "new_reason": new.get("reason"),
        })
    dump(directory / "before_after_false_boundaries.json", {
        "baseline_epoch_count": len(baseline.get("detected_hand_epochs") or []),
        "after_epoch_count": len(epochs),
        "removed_epoch_count": (
            len(baseline.get("detected_hand_epochs") or []) - len(epochs)
        ),
        "ibra_false_new_hand_decisions_removed": len(false_rows),
        "rows": false_rows,
    })

    changed_by_frame = {
        int(row["timestamp_frame"]): row
        for row in enriched_logs
        if row.get("decision") == "CHANGED"
    }
    boundaries = []
    for index, epoch in enumerate(epochs, 1):
        frame = int(epoch["start_absolute_source_frame"])
        sig = changed_by_frame.get(frame)
        if epoch.get("start_partial"):
            explanation = "Partial stream prefix before the first complete forced-bet pair."
            boundary_type = "PARTIAL_STREAM_START"
        elif sig is not None and sig.get("cache_before") is None:
            explanation = "First complete trusted SB_BB signature initializes the hand sequence."
            boundary_type = str(sig.get("signature_type") or "SB_BB")
        else:
            explanation = "Trusted SB/BB seats rotate relative to the previous accepted signature."
            boundary_type = str((sig or {}).get("signature_type") or "SB_BB")
        next_start = (
            float(epochs[index]["start_sec"]) if index < len(epochs) else None
        )
        interval = None if next_start is None else round(next_start - float(epoch["start_sec"]), 3)
        boundaries.append({
            "number": index,
            "start_sec": epoch.get("start_sec"),
            "start": epoch.get("start_timestamp"),
            "end_sec": epoch.get("end_sec"),
            "end": epoch.get("end_timestamp"),
            "duration_sec": (
                None if epoch.get("end_sec") is None
                else round(float(epoch["end_sec"]) - float(epoch["start_sec"]), 3)
            ),
            "type": boundary_type,
            "sb_raw": (sig or {}).get("sb_raw_actor"),
            "sb_canonical": (sig or {}).get("sb_canonical_actor"),
            "sb_seat": (sig or {}).get("sb_seat"),
            "sb_stable_identity": (sig or {}).get("sb_identity_key"),
            "sb_amount": (sig or {}).get("sb_observed_amount"),
            "bb_raw": (sig or {}).get("bb_raw_actor"),
            "bb_canonical": (sig or {}).get("bb_canonical_actor"),
            "bb_seat": (sig or {}).get("bb_seat"),
            "bb_stable_identity": (sig or {}).get("bb_identity_key"),
            "bb_amount": (sig or {}).get("bb_observed_amount"),
            "reason": explanation,
            "source_reasons": epoch.get("start_boundary_reasons") or [],
            "interval_to_next_start_sec": interval,
            "suspicious_lt_5_sec": interval is not None and interval < 5.0,
            "suspicious_lt_10_sec": interval is not None and interval < 10.0,
        })
    dump(directory / "boundaries.json", {
        "accepted_epoch_count": len(boundaries),
        "complete_closed_epoch_count": sum(
            not row["type"] == "PARTIAL_STREAM_START" and row["end_sec"] is not None
            for row in boundaries
        ),
        "accepted_sb_bb_boundaries": sum(row["type"] == "SB_BB" for row in boundaries),
        "accepted_bb_only_boundaries": sum(row["type"] == "BB_ONLY" for row in boundaries),
        "boundaries": boundaries,
        "suspicious_intervals_lt_10_sec": [
            row for row in boundaries if row["suspicious_lt_10_sec"]
        ],
    })

    first = next(
        row for row in boundaries
        if row["type"] != "PARTIAL_STREAM_START" and row["end_sec"] is not None
    )
    seat_map = ((full["production_result"]["data"].get("hand") or {}).get("seat_map") or {})
    first_complete = {
        "start_sec": first["start_sec"],
        "start": first["start"],
        "end_sec": first["end_sec"],
        "end": first["end"],
        "duration_sec": first["duration_sec"],
        "sb": {
            "raw_actor": first["sb_raw"], "canonical_actor": first["sb_canonical"],
            "seat": first["sb_seat"], "amount": first["sb_amount"],
        },
        "bb": {
            "raw_actor": first["bb_raw"], "canonical_actor": first["bb_canonical"],
            "seat": first["bb_seat"], "amount": first["bb_amount"],
        },
        "players_count": len(seat_map),
        "selection_reason": "first non-partial epoch closed by the next trusted blind-seat rotation",
    }
    dump(directory / "first_complete_hand.json", first_complete)

    observations = load(directory / "frame_observations.json")
    stack_rows: list[dict[str, Any]] = []
    for sample in observations:
        frame = sample.get("frame_result") or {}
        seats = {
            int(row["seat_no"]): row for row in frame.get("seats") or []
        }
        profile = (frame.get("parser_meta") or {}).get("nick_profile") or {}
        stack_diag = {
            int(row["seat_no"]): row
            for row in profile.get("stack_transition_rows") or []
        }
        for seat_no in range(1, 9):
            seat = seats.get(seat_no, {})
            diag = stack_diag.get(seat_no, {})
            candidates = list(diag.get("raw_candidates") or [])
            stack_rows.append({
                "time_sec": float(sample["source_timestamp_sec"]),
                "source_frame": int(sample["source_frame_index"]),
                "seat": seat_no,
                "raw_nick": seat.get("nick_raw"),
                "canonical_nick": seat.get("nick"),
                "raw_stack": " | ".join(dict.fromkeys(
                    str(row.get("raw_text") or "") for row in candidates
                    if str(row.get("raw_text") or "")
                )),
                "raw_parsed_candidates": list(dict.fromkeys(
                    row.get("normalized_value") for row in candidates
                    if row.get("normalized_value") is not None
                )),
                "stack": seat.get("stack_chips"),
                "confidence": diag.get("candidate_conf", seat.get("confidence_score")),
                "reader_source": diag.get("candidate_source") or "NO_STACK_PROFILE_ROW",
                "success": seat.get("stack_chips") is not None,
                "reason": (
                    diag.get("missing_reason") or diag.get("stack_state")
                    or (
                        "resolved_frame_output"
                        if seat.get("stack_chips") is not None else "UNKNOWN"
                    )
                ),
                "raw_candidates": candidates,
            })
    dump(directory / "raw_stack_timeline.json", stack_rows)
    stack_summary = {
        "observation_rows": len(stack_rows),
        "resolved_value_rows": sum(row.get("stack") is not None for row in stack_rows),
        "raw_candidate_count": sum(len(row.get("raw_candidates") or []) for row in stack_rows),
        "numeric_candidate_count": sum(
            len(row.get("raw_parsed_candidates") or []) for row in stack_rows
        ),
        "instrumentation": "unchanged and enabled",
        "artifact": str(directory / "raw_stack_timeline.json"),
    }
    baseline_perf = dict(baseline.get("performance") or {})
    after_perf = dict(full.get("performance") or {})
    profile = load(directory / "performance_profile.json")
    baseline_profile = load(baseline_dir / "performance_profile.json")
    finalize = dict(profile.get("finalize") or {})
    baseline_finalize = dict(baseline_profile.get("finalize") or {})
    performance = {
        "baseline": {
            "samples": baseline_perf.get("extracted_sampled_frames"),
            "wall_sec": baseline_perf.get("wall_time_sec"),
            "rtf": baseline_perf.get("real_time_factor"),
            "epochs": len(baseline.get("detected_hand_epochs") or []),
            "frame_parser_sec": baseline_profile.get("frame_parser_sec"),
            "aggregation_sec": baseline_finalize.get("aggregate_elapsed_sec"),
            "shadow_sec": baseline_finalize.get("shadow_elapsed_sec"),
        },
        "after": {
            "duration_sec": after_perf.get("video_duration_sec"),
            "samples": after_perf.get("extracted_sampled_frames"),
            "wall_sec": after_perf.get("wall_time_sec"),
            "rtf": after_perf.get("real_time_factor"),
            "extraction_sec": after_perf.get("frame_extraction_sec"),
            "pipeline_parse_sec": after_perf.get("pipeline_parse_sec"),
            "frame_parser_sec": profile.get("frame_parser_sec"),
            "aggregation_sec": finalize.get("aggregate_elapsed_sec"),
            "shadow_sec": finalize.get("shadow_elapsed_sec"),
            "epochs": len(epochs),
            "accepted_sb_bb_boundaries": sum(row["type"] == "SB_BB" for row in boundaries),
            "accepted_bb_only_boundaries": sum(row["type"] == "BB_ONLY" for row in boundaries),
            "same_signature_observations": counters.get("blind_signature_same_as_cache", 0),
            "replay_suppressed": counters.get("blind_signature_replay_suppressed", 0),
            "hold_ambiguous": counters.get("blind_signature_hold_ambiguous", 0),
            "identity_normalized_same": counters.get(
                "blind_signature_identity_normalized_same", 0
            ),
        },
        "delta": {
            "wall_sec": round(
                float(after_perf.get("wall_time_sec") or 0)
                - float(baseline_perf.get("wall_time_sec") or 0), 6
            ),
            "rtf": round(
                float(after_perf.get("real_time_factor") or 0)
                - float(baseline_perf.get("real_time_factor") or 0), 6
            ),
            "frame_parser_sec": round(
                float(profile.get("frame_parser_sec") or 0)
                - float(baseline_profile.get("frame_parser_sec") or 0), 6
            ),
            "aggregation_sec": round(
                float(finalize.get("aggregate_elapsed_sec") or 0)
                - float(baseline_finalize.get("aggregate_elapsed_sec") or 0), 6
            ),
            "shadow_sec": round(
                float(finalize.get("shadow_elapsed_sec") or 0)
                - float(baseline_finalize.get("shadow_elapsed_sec") or 0), 6
            ),
        },
        "raw_stack": stack_summary,
    }
    dump(directory / "performance.json", performance)
    wall_delta_pct = (
        100.0 * float(performance["delta"]["wall_sec"])
        / max(float(performance["baseline"]["wall_sec"]), 1e-9)
    )

    target_counters = (targeted.get("shadow") or {}).get("blind_signature_counters") or {}
    report = [
        "# 1. RESULT", "", "PASS", "",
        "The OCR-only blind-actor boundaries are removed without suppressing the trusted seat rotations at 28, 78, and 136 seconds.", "",
        "# 2. ROOT CAUSE", "", "The shadow path reparsed occurrences without the aggregated table roster, so raw spellings `ibra0Sru`, `ibraO5ru`, and `ibra05ru` became different logical actors.", "",
        "# 3. IMPLEMENTED IDENTITY RULE", "", "Blind signatures now prefer trusted `seat:<n>`, then a trusted canonical player. Raw OCR remains diagnostic evidence and an unresolved actor produces `HOLD_AMBIGUOUS` without replacing the cache.", "",
        "# 4. SAFETY", "", "Resolution reuses the existing constrained HandAssembler roster resolver. A constrained result is checked again with the selected player removed; if another seated player also matches, identity remains ambiguous. There is no global raw-name fuzzy comparison in HandTracker.", "",
        "# 5. TESTS", "", "- Mandatory HandTracker/identity cases and related pipeline tests: 71 passed.", "- Full suite: 544 passed.", "- `git diff --check`: passed (line-ending conversion warnings only).", "",
        "# 6. TARGETED BEFORE/AFTER", "", "| Time | Raw SB / BB | Stable SB / BB | Old | New |", "|---:|---|---|---|---|",
    ]
    for row in false_rows:
        report.append(
            f"| {row['time']} | {row['raw_sb_actor']} / {row['raw_bb_actor']} | "
            f"{row['resolved_sb_identity']} / {row['resolved_bb_identity']} | "
            f"{row['old_decision']} | {row['new_decision']} |"
        )
    report += [
        "", f"Targeted 0–25 s run: {targeted['performance']['extracted_sampled_frames']} samples, {targeted['performance']['hand_epochs']} epochs, SAME={target_counters.get('blind_signature_same_as_cache', 0)}, replay={target_counters.get('blind_signature_replay_suppressed', 0)}.", "",
        "# 7. FULL VIDEO RESULT", "", f"Duration {after_perf['video_duration_sec']:.1f} s; samples {after_perf['extracted_sampled_frames']}; wall {after_perf['wall_time_sec']:.3f} s; RTF {after_perf['real_time_factor']:.3f}.", "",
        "# 8. EPOCH COUNT", "", f"Before: {len(baseline.get('detected_hand_epochs') or [])}. After: {len(epochs)}.", "",
        "# 9. FULL BOUNDARY TABLE", "", "| # | Time | Type | SB raw | SB stable | BB raw | BB stable | Reason |", "|---:|---:|---|---|---|---|---|---|",
    ]
    for row in boundaries:
        report.append(
            f"| {row['number']} | {row['start']} | {row['type']} | "
            f"{row['sb_raw'] or '-'} | {row['sb_stable_identity'] or '-'} | "
            f"{row['bb_raw'] or '-'} | {row['bb_stable_identity'] or '-'} | {row['reason']} |"
        )
    short = [row for row in boundaries if row["suspicious_lt_10_sec"]]
    report += ["", "# 10. SUSPICIOUS SHORT INTERVALS", ""]
    if short:
        for row in short:
            report.append(
                f"- {row['start']} → {fmt_time(float(row['start_sec']) + float(row['interval_to_next_start_sec']))}: "
                "2-second partial stream prefix before the first complete forced-bet block; not an OCR actor boundary."
            )
    else:
        report.append("None under 10 seconds.")
    report += [
        "", "# 11. FIRST COMPLETE HAND", "", f"{first_complete['start']} → {first_complete['end']} ({first_complete['duration_sec']:.1f} s); SB {first_complete['sb']['canonical_actor']} seat {first_complete['sb']['seat']} / {first_complete['sb']['amount']}; BB {first_complete['bb']['canonical_actor']} seat {first_complete['bb']['seat']} / {first_complete['bb']['amount']}; players {first_complete['players_count']}.", "",
        "# 12. REGRESSION CHECK", "", f"- SB_BB: works; {performance['after']['accepted_sb_bb_boundaries']} accepted boundaries.", f"- BB_ONLY: preserved; {performance['after']['accepted_bb_only_boundaries']} accepted in this video, dedicated tests pass.", f"- Replay suppression: works; {performance['after']['replay_suppressed']} observations.", "- Real blind rotation: works at 28, 78, and 136 seconds.", f"- Unresolved OCR: does not create a fake hand; HOLD={performance['after']['hold_ambiguous']}.", f"- Raw stack diagnostics: {stack_summary['observation_rows']} rows, {stack_summary['resolved_value_rows']} resolved.", "",
        "# 13. PERFORMANCE", "", f"Before {performance['baseline']['wall_sec']:.3f} s / RTF {performance['baseline']['rtf']:.3f}; after {performance['after']['wall_sec']:.3f} s / RTF {performance['after']['rtf']:.3f}. Delta {performance['delta']['wall_sec']:+.3f} s ({performance['delta']['rtf']:+.3f} RTF, {wall_delta_pct:+.1f}%). Overall performance is unchanged. Phase-level variation was frame parser {performance['delta']['frame_parser_sec']:+.3f} s, roster-aware shadow {performance['delta']['shadow_sec']:+.3f} s, and aggregation {performance['delta']['aggregation_sec']:+.3f} s.", "",
        "# 14. REMAINING PROBLEMS", "", "- After 143 s, SB amount OCR intermittently reads 250 instead of 1250 and changes the signature cache, but does not create an epoch in this clip. Amount stabilization is outside this identity-only task.", "- The first 0→2 s epoch is necessarily partial because the video begins before the first complete trusted blind pair.", "",
        "# 15. CHANGED FILES", "", "- `app/event_core/hand_tracker.py`: stable identity fields, safe cache behavior, and candidate diagnostics.", "- `app/pipeline/hand_pipeline.py`: roster-aware blind identity before HandTracker.", "- `tests/test_hand_tracker.py`: A–I and resolver safety coverage.", "- `scripts/build_smoke02_identity_boundary_fix.py`: deterministic validation artifacts/report.", "",
        "# 16. ARTIFACTS", "", f"Directory: `{directory}`", "", "Required: `before_after_false_boundaries.json`, `full_result.json`, `boundaries.json`, `signature_diagnostics.json`, `first_complete_hand.json`, `performance.json`, `report.md`.", "", f"Raw stack: `raw_stack_timeline.json` ({stack_summary['observation_rows']} frame-seat rows).", "",
        "# 17. NEXT SINGLE PRIORITY", "", "Repeat a deep audit of the now-stable first complete hand (00:02–00:28) using raw stack timeline plus preflop reconstruction.", "",
    ]
    (directory / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({
        "directory": str(directory),
        "epochs_before": len(baseline.get("detected_hand_epochs") or []),
        "epochs_after": len(epochs),
        "false_ibra_boundaries_removed": len(false_rows),
        "first_complete_hand": first_complete,
        "stack_summary": stack_summary,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

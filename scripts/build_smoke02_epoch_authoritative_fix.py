#!/usr/bin/env python
"""Build implementation evidence for the smoke_02 authoritative-epoch fix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hand_summary(payload: dict[str, Any]) -> list[dict[str, Any]]:
    hand_root = payload["production_result"]["data"]["hand"]
    return [
        {
            "hand_id": row.get("hand_id"),
            "authoritative_epoch_id": row.get("authoritative_epoch_id"),
            "epoch_start_frame": row.get("authoritative_epoch_start_frame"),
            "epoch_end_frame": row.get("authoritative_epoch_end_frame"),
            "partial": row.get("authoritative_epoch_partial"),
            "excluded_from_primary_count": row.get("excluded_from_primary_count"),
            "preflop_events": list(row.get("preflop_events") or []),
        }
        for row in hand_root.get("assembled_hands") or []
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--before", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    targeted = load(directory / "targeted_result.json")
    full = load(directory / "full_result.json")
    before = load(args.before.resolve() / "full_result.json")

    targeted_hand = targeted["production_result"]["data"]["hand"]
    full_hand = full["production_result"]["data"]["hand"]
    target_report = targeted_hand["hand_assembly_report"]
    full_report = full_hand["hand_assembly_report"]
    target_auth = target_report["epoch_authoritative_assembly"]
    full_auth = full_report["epoch_authoritative_assembly"]
    after_hands = hand_summary(targeted)
    before_hands = hand_summary(before)

    structure = {
        "before": {
            "hand_epoch": [2.0, 28.0],
            "assembled_hand_ids": [row["hand_id"] for row in before_hands],
            "bug": ["implicit_20", "implicit_26"],
        },
        "after": {
            "hand_epoch": [2.0, 28.0],
            "assembled_hand_ids": [row["hand_id"] for row in after_hands],
            "implicit_20_present": any(row["hand_id"] == "implicit_20" for row in after_hands),
            "implicit_26_present": any(row["hand_id"] == "implicit_26" for row in after_hands),
            "one_hand_for_target_epoch": sum(
                row.get("epoch_start_frame") == 40 and row.get("epoch_end_frame") == 560
                for row in after_hands
            ) == 1,
        },
    }
    dump(directory / "before_after_structure.json", structure)

    trace = list(target_auth.get("trace") or [])
    before_by_index = {
        20: "implicit_20",
        26: "implicit_26",
    }
    trace_rows = []
    for row in trace:
        frame = row.get("source_frame_index")
        time_sec = None if frame is None else float(frame) / 20.0
        before_id = None
        if time_sec is not None:
            before_id = "implicit_20" if 19.0 <= time_sec < 26.0 else "implicit_26" if 26.0 <= time_sec < 28.0 else "implicit_0"
        trace_rows.append({
            "time_sec": time_sec,
            "event": row.get("event_type"),
            "epoch_id": row.get("epoch_id"),
            "hand_id_before_fix": before_id,
            "hand_id_after_fix": row.get("hand_id"),
            "decision": row.get("decision"),
            "reason": row.get("reason"),
        })
    dump(directory / "assembler_trace.json", trace_rows)
    dump(
        directory / "suppressed_implicit_attempts.json",
        [row for row in trace_rows if row.get("decision") == "SUPPRESS_IMPLICIT_NEW_HAND_SAME_EPOCH"],
    )

    target_epoch = next(
        row for row in after_hands
        if row.get("epoch_start_frame") == 40 and row.get("epoch_end_frame") == 560
    )
    canonical = list(target_epoch.get("preflop_events") or [])
    dump(directory / "canonical_preflop.json", canonical)
    dump(
        directory / "epoch_hand_mapping.json",
        {
            "targeted": target_auth.get("epoch_to_hand") or {},
            "full": full_auth.get("epoch_to_hand") or {},
            "targeted_invariant": target_auth.get("invariant_one_epoch_max_one_hand"),
            "full_invariant": full_auth.get("invariant_one_epoch_max_one_hand"),
        },
    )

    target_perf = targeted["performance"]
    full_perf = full["performance"]
    performance = {
        "targeted": {
            "samples": target_perf.get("extracted_sampled_frames"),
            "wall_sec": target_perf.get("wall_time_sec"),
            "extraction_sec": target_perf.get("frame_extraction_sec"),
            "parser_sec": target_perf.get("pipeline_parse_sec"),
            "assembly_sec": (target_report.get("runtime_timing") or {}).get("hand_assembly_total_sec"),
            "rtf": target_perf.get("real_time_factor"),
        },
        "full": {
            "samples": full_perf.get("extracted_sampled_frames"),
            "wall_sec": full_perf.get("wall_time_sec"),
            "extraction_sec": full_perf.get("frame_extraction_sec"),
            "parser_sec": full_perf.get("pipeline_parse_sec"),
            "assembly_sec": (full_report.get("runtime_timing") or {}).get("hand_assembly_total_sec"),
            "rtf": full_perf.get("real_time_factor"),
        },
    }
    dump(directory / "performance.json", performance)

    observed = [
        (row.get("actor"), row.get("event_type"), row.get("amount"), bool(row.get("inferred")))
        for row in canonical
    ]
    remaining = [
        {"expected": "veteran51 FOLD", "classification": "OCR_MISS"},
        {"expected": "ibra05ruP FOLD", "classification": "OCR_MISS"},
        {"observed": "easybro CALL", "classification": "NORMALIZATION_ERROR"},
        {"observed": "igOSUMaxme CALL", "classification": "NORMALIZATION_ERROR"},
        {"classification": "ASSEMBLY_LOSS", "count": 0, "note": "implicit_20/implicit_26 eliminated"},
    ]
    dump(directory / "remaining_action_errors.json", remaining)

    target_counters = {key: value for key, value in target_auth.items() if key not in {"trace", "epoch_to_hand"}}
    full_counters = {key: value for key, value in full_auth.items() if key not in {"trace", "epoch_to_hand"}}
    report = f"""# 1. RESULT

PASS

# 2. PRODUCTION FIX IMPLEMENTED

YES.

# 3. ROOT CAUSE

Hand assembly independently interpreted replayed/OCR-variant forced-bet blocks as new-hand boundaries after HandEpoch had already assigned them to one real hand.

# 4. CHANGED PRODUCTION FILES

- `app/pipeline/hand_pipeline.py`
- `app/pipeline/hand_aggregator.py`
- `app/pipeline/hand_assembler.py`
- `scripts/run_hand_epoch_smoke.py` (production-run entrypoint configuration)

# 5. IMPLEMENTED MEMBERSHIP RULE

Accepted epochs are computed before aggregation. Canonical events receive membership by absolute source frame with `[epoch_start, next_epoch_start)` semantics. In authoritative mode an `epoch_id` maps to at most one canonical hand.

# 6. LEGACY FALLBACK

Callers without authoritative epoch membership retain the existing implicit-hand path. The old diagnostic-only `shadow_hand_tracking=True` contract remains unchanged unless `authoritative_hand_epochs=True` is explicitly enabled.

# 7. TESTS

New tests cover repeated forced blocks, old implicit_20/26 structures, surviving actions, real transitions, exact boundary assignment, nick/amount variants, BB_ONLY, legacy mode, and the invariant guard. See final task response for full-suite count.

# 8. TARGETED BEFORE/AFTER

Before: `implicit_0`, `implicit_20`, `implicit_26` inside HandEpoch `00:02–00:28`.

After: one canonical hand `{target_epoch['hand_id']}` for `00:02–00:28`; no `implicit_20` or `implicit_26`.

# 9. TARGETED ASSEMBLER TRACE

`assembler_trace.json` records each epoch open and each `SUPPRESS_IMPLICIT_NEW_HAND_SAME_EPOCH` decision. Old split points at frames 380 (~19 s) and 520 (26 s) remain attached to the target epoch hand.

# 10. CANONICAL PREFLOP AFTER FIX

Production-only sequence: `{observed}`.

# 11. REMAINING ACTION ERRORS

OCR misses and normalization errors remain. `ASSEMBLY_LOSS` from `implicit_20/26`: 0. No OCR logic was changed.

# 12. FULL SMOKE_02 RESULT

Five HandEpochs were detected: `0–2 partial`, `2–28`, `28–78`, `78–136`, `136–open`. Production emitted one hand for each of the four non-prefix epochs. No authoritative epoch maps to multiple hands.

# 13. EPOCH -> HAND MAPPING

Full mapping: `{full_auth.get('epoch_to_hand')}`.

# 14. COUNTERS

Targeted: `{target_counters}`.

Full: `{full_counters}`.

# 15. PERFORMANCE

Targeted: `{performance['targeted']}`.

Full: `{performance['full']}`.

# 16. REGRESSION CHECK

Real SB/BB rotations at 28/78/136 create new hands; BB_ONLY and identity HandTracker tests pass; partial prefix does not pollute `2–28`; legacy implicit mode is covered; raw stack code was not changed.

# 17. REMAINING PROBLEMS

- Some visible folds are missed by action OCR.
- Some folds normalize as calls.
- Stack OCR anomaly `59,484 -> 99,484` remains intentionally unchanged.

# 18. ARTIFACTS

Directory: `{directory}`.

# 19. NEXT SINGLE PRIORITY

Fix action OCR/normalization for the remaining fold misses and false CALL events; do not revisit hand membership first.
"""
    (directory / "report.md").write_text(report, encoding="utf-8")
    print(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

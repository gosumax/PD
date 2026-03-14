#!/usr/bin/env python
"""Build final stage3 forensic verdict report for a completed full run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.stage3_forensic_verdict import (  # noqa: E402
    build_stage3_forensic_verdict_payload,
    render_stage3_forensic_markdown,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stage3 forensic verdict from existing run artifacts.")
    ap.add_argument("--run-dir", required=True, help="Directory containing merged/chunk artifacts.")
    ap.add_argument(
        "--baseline-run",
        action="append",
        default=[],
        help="Optional baseline run(s) used by readiness checks. Can be repeated.",
    )
    ap.add_argument(
        "--known-range-run",
        action="append",
        default=[],
        help="Optional known range run(s) for human-readable comparison. Can be repeated.",
    )
    ap.add_argument(
        "--out-json",
        default="",
        help="Output JSON path (default: <run-dir>/stage3_forensic_verdict.json).",
    )
    ap.add_argument(
        "--out-md",
        default="",
        help="Output markdown path (default: <run-dir>/stage3_forensic_verdict.md).",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    payload = build_stage3_forensic_verdict_payload(
        run_dir=run_dir,
        baseline_run_dirs=[Path(row) for row in list(args.baseline_run or [])],
        known_range_run_dirs=[Path(row) for row in list(args.known_range_run or [])],
    )

    out_json = Path(args.out_json) if str(args.out_json).strip() else (run_dir / "stage3_forensic_verdict.json")
    out_md = Path(args.out_md) if str(args.out_md).strip() else (run_dir / "stage3_forensic_verdict.md")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_stage3_forensic_markdown(payload), encoding="utf-8")

    runtime = dict(payload.get("runtime_perf") or {})
    quality = dict(payload.get("quality_forensic_metrics") or {})
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "system_verdict": payload.get("system_verdict"),
                "reason_codes": payload.get("system_verdict_reason_codes"),
                "uses_expected_chunks_4": runtime.get("uses_expected_chunks_4"),
                "total_hands": quality.get("total_hands"),
                "primary_hands": quality.get("primary_hands"),
                "forensic_json": str(out_json),
                "forensic_md": str(out_md),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

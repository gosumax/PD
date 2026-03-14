#!/usr/bin/env python
"""Compute readiness verdict from existing merged/chunk artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.readiness_gate import evaluate_readiness, render_readiness_markdown


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only readiness gate over existing artifacts.")
    ap.add_argument("--run-dir", required=True, help="Directory containing merged/chunk artifacts.")
    ap.add_argument(
        "--baseline-run",
        action="append",
        default=[],
        help="Known-good run directory. Can be repeated.",
    )
    ap.add_argument("--out-json", default="", help="Output JSON path (default: <run-dir>/readiness_gate.json).")
    ap.add_argument("--out-md", default="", help="Output markdown path (default: <run-dir>/readiness_gate.md).")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    payload = evaluate_readiness(
        run_dir=run_dir,
        baseline_run_dirs=[Path(row) for row in list(args.baseline_run or [])],
    )

    out_json = Path(args.out_json) if str(args.out_json).strip() else (run_dir / "readiness_gate.json")
    out_md = Path(args.out_md) if str(args.out_md).strip() else (run_dir / "readiness_gate.md")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_readiness_markdown(payload), encoding="utf-8")

    print(
        json.dumps(
            {
                "verdict": payload.get("verdict"),
                "reason_codes": payload.get("reason_codes"),
                "readiness_json": str(out_json),
                "readiness_md": str(out_md),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

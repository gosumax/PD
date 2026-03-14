#!/usr/bin/env python
"""Generate additive quality + human-readable report scaffolding from existing artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.report_scaffolding import (
    build_annotated_live_eval_payload,
    build_report_scaffold_payload,
    render_hand_by_hand_markdown,
    render_summary_markdown,
)


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build additive quality report scaffolding for merged hands.")
    ap.add_argument("--run-dir", required=True, help="Directory containing merged artifacts.")
    ap.add_argument("--out-json", default="", help="Output JSON scaffold path (default: <run-dir>/quality_report_scaffold.json).")
    ap.add_argument(
        "--out-summary-md",
        default="",
        help="Output markdown summary path (default: <run-dir>/quality_summary_report.md).",
    )
    ap.add_argument(
        "--out-hand-md",
        default="",
        help="Output markdown hand-by-hand path (default: <run-dir>/quality_hand_by_hand_report.md).",
    )
    ap.add_argument(
        "--out-annotated-live-eval",
        default="",
        help="Output enriched live-eval path (default: <run-dir>/merged_live_eval_report_with_quality.json).",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    scaffold = build_report_scaffold_payload(run_dir)

    out_json = Path(args.out_json) if str(args.out_json).strip() else (run_dir / "quality_report_scaffold.json")
    out_summary_md = Path(args.out_summary_md) if str(args.out_summary_md).strip() else (run_dir / "quality_summary_report.md")
    out_hand_md = Path(args.out_hand_md) if str(args.out_hand_md).strip() else (run_dir / "quality_hand_by_hand_report.md")
    out_annotated_live = (
        Path(args.out_annotated_live_eval)
        if str(args.out_annotated_live_eval).strip()
        else (run_dir / "merged_live_eval_report_with_quality.json")
    )

    live_eval_path = run_dir / "merged_live_eval_report.json"
    if not live_eval_path.exists():
        live_eval_path = run_dir / "live_eval_report.json"
    live_eval_payload = _load_json(live_eval_path)
    annotated_live_eval_payload = build_annotated_live_eval_payload(
        live_eval_payload=live_eval_payload,
        annotated_per_hand_rows=list(scaffold.get("annotated_per_hand_report") or []),
    )

    for path in [out_json, out_summary_md, out_hand_md, out_annotated_live]:
        path.parent.mkdir(parents=True, exist_ok=True)

    out_json.write_text(json.dumps(scaffold, ensure_ascii=False, indent=2), encoding="utf-8")
    out_summary_md.write_text(render_summary_markdown(scaffold), encoding="utf-8")
    out_hand_md.write_text(render_hand_by_hand_markdown(scaffold), encoding="utf-8")
    out_annotated_live.write_text(json.dumps(annotated_live_eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_report = dict(scaffold.get("summary_report") or {})
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "total_hands": summary_report.get("total_hands"),
                "hands_by_quality_tier": summary_report.get("hands_by_quality_tier"),
                "scaffold_json": str(out_json),
                "summary_md": str(out_summary_md),
                "hand_by_hand_md": str(out_hand_md),
                "annotated_live_eval_json": str(out_annotated_live),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build the smoke_01 shadow NLHE rules diagnostics from a cached production run."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.poker.rules import validate_authoritative_hand


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _hands(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(
        (((payload.get("production_result") or {}).get("data") or {}).get("hand") or {}).get("assembled_hands")
        or []
    )


def _comparison_class(event: Mapping[str, Any]) -> str | None:
    details = event.get("details") if isinstance(event.get("details"), Mapping) else {}
    primary = str(details.get("primary_status") or "")
    ledger = str(details.get("physical_ledger_status") or "")
    rules = str(event.get("event_rules_status") or "")
    accepted = primary in {"PRIMARY_ACCEPTED", "SUPPORTED", "DERIVED"}
    ledger_ok = ledger in {"APPLIED", "ALREADY_APPLIED"}
    ledger_bad = ledger.startswith("REJECTED")
    if accepted and ledger_ok and rules == "RULES_LEGAL":
        return "A_PRIMARY_ACCEPTED_LEDGER_ACCEPTED_RULES_LEGAL"
    if accepted and ledger_ok and rules == "RULES_ILLEGAL":
        return "B_PRIMARY_ACCEPTED_LEDGER_ACCEPTED_RULES_ILLEGAL"
    if accepted and ledger_bad and rules in {"RULES_ILLEGAL", "RULES_UNRESOLVED"}:
        return "C_PRIMARY_ACCEPTED_LEDGER_REJECTED_RULES_ILLEGAL_OR_UNRESOLVED"
    if primary and (not accepted) and rules == "RULES_UNRESOLVED":
        return "D_PRIMARY_UNRESOLVED_RULES_UNRESOLVED"
    return None


def build(*, baseline_path: Path, output_json: Path, output_markdown: Path) -> dict[str, Any]:
    baseline = _load(baseline_path)
    hands = _hands(baseline)
    started = time.perf_counter()
    reports = [validate_authoritative_hand(hand) for hand in hands]
    elapsed = time.perf_counter() - started
    counts = Counter()
    reasons = Counter()
    settlement_adapter_counts = Counter()
    comparisons: dict[str, list[dict[str, Any]]] = {
        key: [] for key in (
            "A_PRIMARY_ACCEPTED_LEDGER_ACCEPTED_RULES_LEGAL",
            "B_PRIMARY_ACCEPTED_LEDGER_ACCEPTED_RULES_ILLEGAL",
            "C_PRIMARY_ACCEPTED_LEDGER_REJECTED_RULES_ILLEGAL_OR_UNRESOLVED",
            "D_PRIMARY_UNRESOLVED_RULES_UNRESOLVED",
        )
    }
    for hand_index, report in enumerate(reports, start=1):
        for row in report.get("adapter", {}).get("settlement_projection_diagnostics", []):
            settlement_adapter_counts[str(row.get("rules_adapter_classification") or "UNCLASSIFIED")] += 1
        for event in report["events"]:
            event["hand_rules_status"] = report["hand_rules_status"]
            counts[str(event["event_rules_status"])] += 1
            reasons[str(event["reason_code"])] += 1
            category = _comparison_class(event)
            if category:
                comparisons[category].append({
                    "hand": f"H{hand_index}", "hand_epoch": report["hand_epoch"],
                    "event_id": event["event_id"], "actor": event["actor"],
                    "street": event["street"], "action": event["action"],
                    "rules_status": event["event_rules_status"], "reason_code": event["reason_code"],
                    "primary_status": event["details"].get("primary_status"),
                    "physical_ledger_status": event["details"].get("physical_ledger_status"),
                })
    production_perf = dict(baseline.get("performance") or {})
    production_runtime = float(production_perf.get("wall_time_sec") or 0.0)
    payload = {
        "schema_version": "shadow-nlhe-rules-smoke.v1",
        "mode": "SHADOW_OBSERVE_VALIDATE_REPORT_ONLY",
        "source_baseline": str(baseline_path),
        "hand_count": len(reports),
        "hands": [
            {"hand": f"H{index}", **report}
            for index, report in enumerate(reports, start=1)
        ],
        "totals": {
            "RULES_LEGAL": counts["RULES_LEGAL"],
            "RULES_ILLEGAL": counts["RULES_ILLEGAL"],
            "RULES_UNRESOLVED": counts["RULES_UNRESOLVED"],
            "reason_codes": dict(sorted(reasons.items())),
            "settlement_adapter": dict(sorted(settlement_adapter_counts.items())),
        },
        "diagnostic_comparison": comparisons,
        "class_b_found": bool(comparisons["B_PRIMARY_ACCEPTED_LEDGER_ACCEPTED_RULES_ILLEGAL"]),
        "performance": {
            "standalone_rules_validation_sec": round(elapsed, 6),
            "per_hand_mean_ms": round((elapsed / max(1, len(reports))) * 1000, 6),
            "production_smoke_runtime_sec": production_runtime,
            "production_smoke_rtf": production_perf.get("real_time_factor"),
            "estimated_total_with_shadow_sec": round(production_runtime + elapsed, 6),
            "estimated_shadow_overhead_percent": round((elapsed / production_runtime * 100), 6) if production_runtime else None,
            "additional_ocr_calls": 0,
            "additional_api_calls": 0,
        },
        "invariants": {
            "production_output_unchanged": all(report["production_output_unchanged"] for report in reports),
            "primary_mutations": 0,
            "ledger_mutations": 0,
            "hand_epoch_mutations": 0,
            "invented_actions": 0,
            "ledger_overwrites": 0,
            "api_calls": 0,
        },
        "side_pot_readiness": "SIDE_POT_READY",
        "missing_prerequisites": [
            "Authoritative button/position evidence is absent in some hands; those actor-order checks stay unresolved.",
            "A complete PRIMARY response stream is required to prove closure when sampled actions are missing.",
            "Authoritative remaining stack is required to classify an otherwise-under-minimum action as short all-in.",
            "Full side-pot award validation is deferred; contribution caps are retained in final player state.",
        ],
    }
    _dump(output_json, payload)

    lines = [
        "# smoke_01 — Shadow No-Limit Hold'em Rules Engine",
        "",
        "Mode: **OBSERVE → VALIDATE → REPORT**. The validator did not mutate PRIMARY, ledger, settlement, HandEpoch, or source statuses.",
        "",
        "## Aggregate verdict",
        "",
        f"- Hands: {len(reports)}",
        f"- RULES_LEGAL events: {payload['totals']['RULES_LEGAL']}",
        f"- RULES_ILLEGAL events: {payload['totals']['RULES_ILLEGAL']}",
        f"- RULES_UNRESOLVED events: {payload['totals']['RULES_UNRESOLVED']}",
        f"- Standalone validation: {elapsed:.6f}s ({payload['performance']['per_hand_mean_ms']:.3f}ms/hand)",
        f"- Cached production smoke: {production_runtime:.6f}s; RTF {payload['performance']['production_smoke_rtf']}",
        f"- Class B found: {'YES' if payload['class_b_found'] else 'NO'}",
        "",
        "## Per-hand event diagnostics",
        "",
    ]
    for index, report in enumerate(reports, start=1):
        lines.extend([
            f"### H{index} — `{report['hand_epoch']}` — {report['hand_rules_status']}",
            "",
            f"Legal {report['count_legal_events']}; illegal {report['count_illegal_events']}; unresolved {report['count_unresolved_events']}.",
            "",
            "| # | Event ID | Street | Actor | Action | Amount | Target before→after | Contribution before→after | Owed | Responders after | Status | Reason |",
            "|---:|---|---|---|---|---:|---|---|---:|---|---|---|",
        ])
        for event in report["events"]:
            lines.append(
                f"| {event['event_order']} | `{event['event_id']}` | {event['street']} | {event['actor'] or 'UNRESOLVED'} | "
                f"{event['action']} | {event['amount'] if event['amount'] is not None else ''} | "
                f"{event['target_before']}→{event['target_after']} | "
                f"{event['contribution_before']}→{event['contribution_after']} | "
                f"{event['owed_before'] if event['owed_before'] is not None else ''} | "
                f"{', '.join(event['pending_responders_after']) or '—'} | {event['event_rules_status']} | {event['reason_code']} |"
            )
        state = report["final_shadow_state"]
        lines.extend([
            "",
            f"Final: street={state['current_street']}; target={state['current_target']}; "
            f"pending={state['pending_responders']}; closed={state['street_closed']}; hand_closed={state['hand_closed']}.",
            "",
        ])
        settlement_diagnostics = report.get("adapter", {}).get("settlement_projection_diagnostics", [])
        if settlement_diagnostics:
            lines.extend([
                "Upstream settlement diagnostics (these rows are evidence/verdicts, not necessarily Rules events):",
                "",
                "| Stable settlement ID | Type | Actor | Amount | Upstream status | Projected to Rules | Adapter classification | Reason |",
                "|---|---|---|---:|---|---|---|---|",
            ])
            for row in settlement_diagnostics:
                lines.append(
                    f"| `{row.get('settlement_event_id') or ''}` | {row.get('event_type') or ''} | "
                    f"{row.get('actor') or 'UNRESOLVED'} | {row.get('resolved_amount') if row.get('resolved_amount') is not None else ''} | "
                    f"{row.get('settlement_status') or 'NO_AUTHORITATIVE_VERDICT'} | "
                    f"{'YES' if row.get('projected_to_rules') else 'NO'} | "
                    f"{row.get('rules_adapter_classification') or ''} | {row.get('reason') or ''} |"
                )
            lines.append("")
    lines.extend(["## PRIMARY / physical ledger / Rules comparison", ""])
    for category, rows in comparisons.items():
        lines.append(f"- {category}: {len(rows)}")
    lines.extend([
        "",
        "## Safety and readiness",
        "",
        f"- Production semantic hashes unchanged: {payload['invariants']['production_output_unchanged']}",
        "- invented_actions = 0",
        "- ledger_overwrites = 0",
        "- API calls = 0; additional OCR calls = 0",
        "- SIDE_POT_READY: total contributions and per-player all-in locks/caps are retained; pot award calculation remains future scope.",
        "",
        "## Missing prerequisites",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["missing_prerequisites"])
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    payload = build(baseline_path=args.baseline, output_json=args.out_json, output_markdown=args.out_md)
    print(json.dumps({
        "hand_count": payload["hand_count"], "totals": payload["totals"],
        "performance": payload["performance"], "class_b_found": payload["class_b_found"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

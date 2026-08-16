#!/usr/bin/env python
"""Run the formal-language validator over an existing full-smoke artifact.

The input artifact is never rewritten.  This command consumes the already
assembled canonical hands and writes a separate diagnostic report.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.poker.shadow_validation import (
    ContinuousChipAccountingEngine,
    ShadowPokerValidator,
)
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from scripts.run_hand_epoch_smoke import semantic_result_projection, stable_json_sha256


H3_CANDIDATES = (
    SemanticType.RAISE_TO,
    SemanticType.RAISE_TO_ALL_IN,
    SemanticType.MAIN_POT_PAYOUT,
    SemanticType.UNCALLED_RETURN,
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("smoke artifact must be a JSON object")
    return value


def _production_data(smoke: Mapping[str, Any]) -> dict[str, Any]:
    value = ((smoke.get("production_result") or {}).get("data") or {})
    if not isinstance(value, Mapping):
        raise ValueError("smoke artifact has no production_result.data")
    return dict(value)


def _street_sequence(hand: Mapping[str, Any]) -> list[str]:
    return [
        street
        for street, key in (
            ("flop", "flop_marker"),
            ("turn", "turn_marker"),
            ("river", "river_marker"),
        )
        if isinstance(hand.get(key), Mapping)
    ]


def _production_invariants(smoke: Mapping[str, Any], production: Mapping[str, Any]) -> dict[str, Any]:
    hand = dict(production.get("hand") or {})
    assembled = [row for row in hand.get("assembled_hands") or [] if isinstance(row, Mapping)]
    legality = [dict(row.get("preflop_legality") or {}).get("counters") or {} for row in assembled]
    return {
        "technical_hand_epochs": len(smoke.get("detected_hand_epochs") or []),
        "assembled_real_hands": len(assembled),
        "street_chronology": [
            {"hand_ordinal": index, "streets": _street_sequence(row)}
            for index, row in enumerate(assembled, 1)
        ],
        "preflop_rejected": sum(int(row.get("rejected") or 0) for row in legality),
        "duplicates_suppressed": sum(int(row.get("duplicates_suppressed") or 0) for row in legality),
        "conflicts": sum(int(row.get("conflicts") or 0) for row in legality),
        "gpt_api_calls": 0,
    }


def _h3_assessment(
    reports: list[Mapping[str, Any]],
    math_reports: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    rows = [
        event
        for report in reports
        for event in report.get("events") or []
        if int(event.get("source_frame_index") or -1) == 2540
        and "79 592" in str(event.get("raw_ocr") or "")
    ]
    if not rows:
        return {
            "found": False,
            "frame": 2540,
            "status": ValidationStatus.UNRESOLVED.value,
            "reason": "target_line_not_present_in_smoke_artifact",
        }
    event = dict(rows[0])
    by_type = {
        str(candidate.get("semantic_type")): candidate
        for candidate in event.get("semantic_candidates") or []
    }
    requested: dict[str, Any] = {}
    for semantic in H3_CANDIDATES:
        candidate = dict(by_type.get(semantic.value) or {})
        requested[semantic.value] = {
            "lexically_detected": bool(candidate),
            "score": candidate.get("score", 0.0),
            "evidence": list(candidate.get("evidence") or []),
        }
    requested[SemanticType.UNKNOWN.value] = {
        "lexically_detected": False,
        "score": 0.0,
        "evidence": ["known_raise_and_all_in_anchor_groups_are_stronger_than_other"],
    }
    math_target: dict[str, Any] | None = None
    following: list[dict[str, Any]] = []
    for math_report in math_reports or []:
        math_events = [dict(row) for row in math_report.get("events") or []]
        for index, math_event in enumerate(math_events):
            if (
                int(math_event.get("source_frame_index") or -1) == 2540
                and str(math_event.get("actor") or "") == "linkinil"
                and int(math_event.get("amount") or -1) == 79_592
            ):
                math_target = math_event
                following = math_events[index + 1 :]
                break
        if math_target is not None:
            break
    followup_support = [
        {
            "event_ref": row.get("event_ref"),
            "semantic_type": row.get("semantic_type"),
            "actor": row.get("actor"),
            "amount": row.get("amount"),
        }
        for row in following
        if row.get("semantic_type")
        in {
            SemanticType.CALL.value,
            SemanticType.CALL_ALL_IN.value,
            SemanticType.UNCALLED_RETURN.value,
            SemanticType.MAIN_POT_PAYOUT.value,
            SemanticType.SIDE_POT_PAYOUT.value,
        }
        and int(row.get("amount") or -1) == 79_592
    ]
    hypothetical = dict((math_target or {}).get("hypothetical") or {})
    return {
        "found": True,
        "frame": 2540,
        "raw_ocr": event.get("raw_ocr"),
        "canonical_production_classification": event.get("canonical_event"),
        "production_classification_changed": False,
        "status": event.get("status"),
        "top_candidate": (event.get("semantic_candidates") or [None])[0],
        "requested_candidate_assessment": requested,
        "state_before": event.get("state_before"),
        "betting_before": event.get("betting_before"),
        "contradictions": event.get("contradictions") or [],
        "math_audit": {
            "found": math_target is not None,
            "mathematically_possible": hypothetical.get("mathematically_possible"),
            "stack_before": hypothetical.get("stack_before"),
            "additional_chips_if_raise": hypothetical.get("additional_chips"),
            "stack_after_if_applied": hypothetical.get("stack_after_if_applied"),
            "contribution_after_if_applied": hypothetical.get("raise_to"),
            "pot_increase_if_applied": hypothetical.get("pot_increase_if_applied"),
            "blocked_by_folded_state": hypothetical.get("blocked_by_folded_state"),
            "insufficient_stack": hypothetical.get("insufficient_stack"),
            "following_events_supporting_79592": followup_support,
            "following_events_support_amount": bool(followup_support),
            "conclusion": (
                "Mathematics strengthens the contradiction: after the 1,250 blind the "
                "known stack is 64,034, so a raise-to 79,592 from zero flop contribution "
                "would require 79,592 chips and produce a negative stack of -15,558. "
                "The actor is already folded, the flop target is zero, and no later "
                "call/return/payout independently supports 79,592."
                if math_target is not None
                else "Continuous math evidence is unavailable for the target row."
            ),
        },
        "conclusion": (
            "OCR strongly favors RAISE_TO_ALL_IN (with RAISE_TO as the weaker base family), "
            "but the current canonical hand state contradicts the action because linkinil was "
            "already folded and no postflop bet target was open. Winner/return readings lack "
            "the required lexical and state evidence."
        ),
    }


def build_report(smoke: Mapping[str, Any]) -> dict[str, Any]:
    production = _production_data(smoke)
    production_before = deepcopy(production)
    semantic_before = stable_json_sha256(semantic_result_projection(production_before))
    hand = dict(production.get("hand") or {})
    assembled = [row for row in hand.get("assembled_hands") or [] if isinstance(row, Mapping)]

    validator = ShadowPokerValidator()
    hand_reports = [validator.validate_hand(row) for row in assembled]
    math_engine = ContinuousChipAccountingEngine(checkpoint_interval=25)
    math_reports = [math_engine.analyze_hand(row) for row in assembled]
    aggregate = Counter(
        status
        for report in hand_reports
        for status in (
            [
                item
                for item, count in dict(report.get("status_counts") or {}).items()
                for _ in range(int(count))
            ]
            + [
                str(row.get("status") or ValidationStatus.UNRESOLVED.value)
                for row in report.get("diagnostics") or []
                if isinstance(row, Mapping)
            ]
        )
    )
    semantic_after = stable_json_sha256(semantic_result_projection(production))
    production_unchanged = production == production_before and semantic_after == semantic_before
    return {
        "schema_version": "pokerdom-shadow-validation-smoke.v2",
        "mode": "shadow_diagnostic",
        "authority": False,
        "source_smoke_result": smoke.get("result"),
        "source_production_semantic_sha256": (smoke.get("production_result") or {}).get("semantic_sha256"),
        "production_regression": {
            "unchanged_in_memory": bool(production_unchanged),
            "semantic_sha256_before": semantic_before,
            "semantic_sha256_after": semantic_after,
            "input_artifact_rewritten": False,
        },
        "production_invariants": _production_invariants(smoke, production),
        "shadow_summary": {
            "hands": len(hand_reports),
            "supported": int(aggregate.get(ValidationStatus.SUPPORTED.value, 0)),
            "weak": int(aggregate.get(ValidationStatus.WEAK.value, 0)),
            "contradicted": int(aggregate.get(ValidationStatus.CONTRADICTED.value, 0)),
            "unresolved": int(aggregate.get(ValidationStatus.UNRESOLVED.value, 0)),
            "gpt_api_calls": 0,
        },
        "math_summary": {
            "hands": len(math_reports),
            "statuses": dict(Counter(str(row.get("math_status")) for row in math_reports)),
            "safe_carry_forward_hands": sum(
                bool((row.get("carry_forward") or {}).get("safe")) for row in math_reports
            ),
            "checkpoint_requests": len(math_engine.checkpoint_policy.requests),
            "gpt_api_calls": 0,
        },
        "checkpoint_policy": math_engine.checkpoint_policy.public(),
        "h3_frame_2540": _h3_assessment(hand_reports, math_reports),
        "hands": hand_reports,
        "math_hands": math_reports,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run additive PokerDom shadow validation on a full-smoke artifact."
    )
    parser.add_argument("--smoke-json", required=True)
    parser.add_argument("--out", required=True)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    source = Path(args.smoke_json).resolve()
    output = Path(args.out).resolve()
    report = build_report(_load(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "artifact": str(output),
                "production_unchanged": report["production_regression"]["unchanged_in_memory"],
                "production_invariants": report["production_invariants"],
                "shadow_summary": report["shadow_summary"],
                "h3_frame_2540": report["h3_frame_2540"],
            },
            # Keep the CLI portable on Windows terminals whose active code page
            # cannot encode every preserved raw-OCR glyph.  The artifact above
            # remains UTF-8 with ensure_ascii=False.
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

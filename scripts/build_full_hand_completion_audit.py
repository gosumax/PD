#!/usr/bin/env python
"""Audit canonical betting-round completion for every hand and street."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline.hand_history_renderer import render_hand_history
from app.poker.primary_ledger_projection import project_primary_ledger_events


STREETS = ("preflop", "flop", "turn", "river")


def _canonical_semantic(row: Mapping[str, Any]) -> str:
    raw = str(
        row.get("semantic_action")
        or row.get("canonical_action")
        or row.get("action")
        or row.get("event_type")
        or ""
    ).strip().upper().replace(" ", "_")
    return {
        "FOLDS": "FOLD",
        "CHECKS": "CHECK",
        "CALLS": "CALL",
        "BETS": "BET",
        "RAISES": "RAISE_TO",
        "RAISES_TO": "RAISE_TO",
        "CALLS_ALL_IN": "CALL_ALL_IN",
        "BETS_ALL_IN": "BET_ALL_IN",
        "RAISES_TO_ALL_IN": "RAISE_TO_ALL_IN",
    }.get(raw, raw)


def _action_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
    semantic = _canonical_semantic(row)
    if semantic in {"RAISE_TO", "RAISE_TO_ALL_IN"}:
        incremental = int(
            row.get("total_street_contribution")
            or row.get("raise_to")
            or row.get("amount")
            or 0
        )
        total = incremental or None
    else:
        incremental = int(
            row.get("incremental_amount")
            or row.get("incremental_delta")
            or row.get("amount")
            or 0
        )
        # Calls/bets are identified by chips added at this action.  A primary
        # row may also carry its cumulative street bookkeeping whereas the
        # legacy canonical row often does not; that difference is not a lost
        # action.
        total = None
    return (
        str(row.get("street") or "preflop"),
        str(row.get("actor") or ""),
        semantic,
        incremental,
        total,
    )


def _comparison_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Use the frozen seat identity so nickname refinement is not a regression."""

    signature = list(_action_signature(row))
    seat = row.get("actor_seat")
    if seat is not None:
        signature[1] = f"seat:{int(seat)}"
    return tuple(signature)


def _signature_key(value: Sequence[Any]) -> str:
    normalized = list(value)
    if len(normalized) >= 5 and str(normalized[2]).upper() in {"FOLD", "CHECK"}:
        # A passive zero-chip action remains the same proven action when an
        # earlier recovered contribution changes its bookkeeping context.
        normalized[3] = 0
        normalized[4] = None
    return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))


def _best_known_contradictions(
    evidence_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return explicit evidence that an old canonical action was not confirmed."""

    contradictions: list[dict[str, Any]] = []
    for row in evidence_rows:
        chat = row.get("chat_hint")
        if (
            isinstance(chat, Mapping)
            and str(chat.get("status") or "").upper() == "CONTRADICTION"
        ):
            contradictions.append(
                {
                    "type": "PREEXISTING_SOURCE_CONTRADICTION",
                    "event_type": chat.get("event_type"),
                    "amount": chat.get("amount"),
                    "source": dict(chat.get("source") or {}),
                }
            )
        for conflict in row.get("contradictions") or []:
            if isinstance(conflict, Mapping):
                contradictions.append(
                    {
                        "type": "PREEXISTING_PRIMARY_CONTRADICTION",
                        **dict(conflict),
                    }
                )
    return contradictions


def _blocker_pattern(slot: Mapping[str, Any]) -> tuple[str, str]:
    hypotheses = {
        str(row.get("semantic_action") or "").upper()
        for row in slot.get("legal_action_hypotheses") or []
        if isinstance(row, Mapping)
    }
    next_event = dict(slot.get("next_observed_event") or {})
    owed = int(slot.get("amount_to_call") or 0)
    if owed == 0 and {"FOLD", "CHECK"} <= hypotheses:
        return (
            "MULTIWAY_PASSIVE_CYCLE_AMBIGUITY",
            "actor survival evidence (cards, later action, or showdown) is missing",
        )
    if any("ALL_IN" in action for action in hypotheses):
        return (
            "ALL_IN_OR_RESPONSE_AMOUNT_AMBIGUITY",
            "actor-bound contribution, stable stack delta, or unique pot checkpoint is missing",
        )
    if str(next_event.get("type") or "").upper() == "HAND_END":
        return (
            "TERMINAL_RESPONSE_AMBIGUITY",
            "unique uncalled-return/winner/showdown exclusion evidence is missing",
        )
    return (
        "REQUIRED_RESPONSE_EVIDENCE_GAP",
        "actor-bound action ROI, stable stack delta, or unique downstream consequence is missing",
    )


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = (
        (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
            "assembled_hands"
        )
        or []
    )
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _mandatory_slot_diagnostic(
    hand_label: str,
    slot: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the compact state-only legality explanation for one slot."""

    embedded = dict(slot.get("legal_hypothesis_diagnostic") or {})
    hypotheses = [
        dict(row)
        for row in slot.get("legal_action_hypotheses") or []
        if isinstance(row, Mapping)
    ]
    excluded = [
        dict(row)
        for row in slot.get("excluded_action_classes") or []
        if isinstance(row, Mapping)
    ]
    reopening = dict(slot.get("reopening_state") or {})
    return {
        "hand": str(hand_label),
        "hand_id": embedded.get("hand_id") or slot.get("hand_id"),
        "street": embedded.get("street") or slot.get("street"),
        "action_order_index": slot.get("action_order_index"),
        "expected_actor": embedded.get("expected_actor") or slot.get("actor"),
        "seat": embedded.get("seat") if "seat" in embedded else slot.get("seat"),
        "actor_contribution": embedded.get("actor_contribution")
        if "actor_contribution" in embedded
        else slot.get("actor_contribution"),
        "current_target": embedded.get("current_target")
        if "current_target" in embedded
        else slot.get("current_bet"),
        "amount_owed": embedded.get("amount_owed")
        if "amount_owed" in embedded
        else slot.get("amount_to_call"),
        "stack_remaining": embedded.get("stack_remaining")
        if "stack_remaining" in embedded
        else slot.get("actor_remaining_stack"),
        "last_full_raise": embedded.get("last_full_raise")
        if "last_full_raise" in embedded
        else slot.get("last_full_raise"),
        "reopening_blocked": bool(
            embedded.get("reopening_blocked")
            if "reopening_blocked" in embedded
            else reopening.get("reopen_blocked")
        ),
        "pending_responders": list(
            embedded.get("pending_responders")
            or slot.get("pending_responders_before")
            or []
        ),
        "legal_action_classes": [
            str(row.get("semantic_action")) for row in hypotheses
        ],
        "legal_sizing_domains": hypotheses,
        "excluded_action_classes": excluded,
        "state_source": "state_before_slot",
        "evidence_independent": True,
        "blocker": bool(slot.get("blocker")),
        "final_resolution": dict(slot.get("final_resolution") or {}),
    }


def _physical_streets(hand: Mapping[str, Any]) -> set[str]:
    slots = {
        str(row.get("slot") or ""): row
        for row in list((hand.get("board") or {}).get("slots") or [])
        if isinstance(row, Mapping)
    }
    present: set[str] = {"preflop"}
    if all(
        str((slots.get(key) or {}).get("presence_state") or "") == "PRESENT"
        for key in ("FLOP_1", "FLOP_2", "FLOP_3")
    ):
        present.add("flop")
    if str((slots.get("TURN") or {}).get("presence_state") or "") == "PRESENT":
        present.add("turn")
    if str((slots.get("RIVER") or {}).get("presence_state") or "") == "PRESENT":
        present.add("river")
    return present


def _street_status(
    row: Mapping[str, Any] | None,
    *,
    physically_present: bool,
    previous_blocked: bool,
) -> str:
    if row is None or not bool(row.get("reached")):
        if physically_present and previous_blocked:
            return "PHYSICAL_ONLY_NOT_CANONICAL_PREVIOUS_BLOCKER"
        return "NOT_REACHED"
    blockers = list(row.get("remaining_blockers") or [])
    pending = list(row.get("pending_responders_final") or [])
    if blockers or pending:
        return "BLOCKED_REQUIRED_ACTION"
    if bool(row.get("all_in_lock")) and bool(row.get("round_closed")):
        return "VALIDATED_ALL_IN_LOCK"
    if bool(row.get("round_closed")):
        return "VALIDATED_CLOSED"
    return "OPEN_EXPLICIT_BLOCKER"


def build_audit(
    smoke: Mapping[str, Any],
    *,
    source: str,
    best_known_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    hand_rows: list[dict[str, Any]] = []
    resolution_totals: Counter[str] = Counter()
    structural_violations: list[dict[str, Any]] = []
    blocker_map: list[dict[str, Any]] = []
    slot_diagnostics: list[dict[str, Any]] = []
    quality_totals: Counter[str] = Counter()
    for index, hand in enumerate(_hands(smoke), start=1):
        label = f"H{index}"
        report = dict(hand.get("primary_betting_report") or {})
        completion = dict(report.get("betting_round_completion_audit") or {})
        invariants = dict(report.get("state_invariants") or {})
        physical = _physical_streets(hand)
        slots = [
            dict(row)
            for row in report.get("mandatory_missing_action_slots") or []
            if isinstance(row, Mapping)
        ]
        blockers = [row for row in slots if bool(row.get("blocker"))]
        slot_diagnostics.extend(
            _mandatory_slot_diagnostic(label, slot) for slot in slots
        )
        resolved = [
            row
            for row in slots
            if not bool(row.get("blocker"))
            and isinstance(row.get("final_resolution"), Mapping)
        ]
        per_street: dict[str, Any] = {}
        previous_blocked = False
        for street in STREETS:
            raw = completion.get(street)
            row = dict(raw) if isinstance(raw, Mapping) else None
            status = _street_status(
                row,
                physically_present=street in physical,
                previous_blocked=previous_blocked,
            )
            street_slots = [slot for slot in slots if slot.get("street") == street]
            street_blockers = [slot for slot in street_slots if bool(slot.get("blocker"))]
            pending = list((row or {}).get("pending_responders_final") or [])
            transition_validated = bool(
                (row or {}).get("canonical_transition_validated")
            )
            if transition_validated and pending:
                structural_violations.append(
                    {
                        "hand": label,
                        "street": street,
                        "code": "CANONICAL_TRANSITION_WITH_PENDING_RESPONDER",
                        "pending_responders": pending,
                    }
                )
            per_street[street] = {
                "status": status,
                "physically_present": street in physical,
                "starting_active_actors": list(
                    (row or {}).get("starting_active_actors") or []
                ),
                "first_expected_actor": (row or {}).get("first_expected_actor"),
                "observed_actions": list((row or {}).get("observed_actions") or []),
                "missing_mandatory_slots": street_slots,
                "missing_slots_created": len(street_slots),
                "missing_slots_resolved": sum(
                    not bool(slot.get("blocker"))
                    and isinstance(slot.get("final_resolution"), Mapping)
                    for slot in street_slots
                ),
                "remaining_blockers": street_blockers,
                "pending_responders_final": pending,
                "round_closed": bool((row or {}).get("round_closed")),
                "canonical_street_transition": (row or {}).get(
                    "canonical_street_transition"
                ),
                "validation_status": (row or {}).get("validation_status")
                or status,
            }
            if status in {"BLOCKED_REQUIRED_ACTION", "OPEN_EXPLICIT_BLOCKER"}:
                previous_blocked = True

        lifecycle = dict(report.get("lifecycle_gate") or {})
        pending_at_end = list(lifecycle.get("pending_responders") or [])
        if bool(lifecycle.get("hand_end_allowed")) and pending_at_end:
            structural_violations.append(
                {
                    "hand": label,
                    "street": str((report.get("final_state") or {}).get("street") or ""),
                    "code": "HAND_END_WITH_PENDING_RESPONDER",
                    "pending_responders": pending_at_end,
                }
            )
        hh = render_hand_history(hand)
        explicit_blockers_rendered = all(
            f"UNRESOLVED: {slot.get('actor')} required response" in hh
            for slot in blockers
        )
        if blockers and not explicit_blockers_rendered:
            structural_violations.append(
                {
                    "hand": label,
                    "code": "REQUIRED_BLOCKER_NOT_RENDERED_IN_HH",
                }
            )
        structured_actions = [
            dict(action)
            for street in STREETS
            for action in list(
                (hand.get("actions_by_street") or {}).get(street) or []
            )
            if isinstance(action, Mapping)
        ]
        canonical_signatures = [
            _action_signature(action) for action in structured_actions
        ]
        ledger_projection = project_primary_ledger_events(hand)
        ledger_signatures = [
            _action_signature(
                {
                    "street": row.get("street"),
                    "actor": row.get("actor"),
                    "semantic_action": row.get("action"),
                    "incremental_delta": row.get("incremental_delta"),
                    "total_street_contribution": row.get(
                        "total_street_contribution"
                    ),
                }
            )
            for row in ledger_projection.get("projection_table") or []
            if str(row.get("projection_status") or "") == "APPLIED"
        ]
        ledger_matches_canonical = ledger_signatures == canonical_signatures
        if not ledger_matches_canonical:
            structural_violations.append(
                {
                    "hand": label,
                    "code": "LEDGER_ACTION_SEQUENCE_DIFFERS_FROM_CANONICAL_HH",
                    "canonical": canonical_signatures,
                    "ledger": ledger_signatures,
                }
            )
        categories = dict(report.get("resolution_category_counts") or {})
        resolution_totals.update(
            {str(key): int(value or 0) for key, value in categories.items()}
        )
        quality_totals["CANONICAL_ACTIONS_DIRECT"] += int(
            categories.get("DIRECT") or 0
        )
        quality_totals["DERIVED_MISSING_SLOT"] += int(
            categories.get("DERIVED_MISSING_SLOT") or 0
        )
        quality_totals["CANONICAL_ACTIONS_DERIVED"] += int(
            categories.get("DERIVED_EXISTING_SLOT") or 0
        ) + int(categories.get("DERIVED_MISSING_SLOT") or 0)
        quality_totals["DERIVED_AUTOMATIC"] += sum(
            bool(event.get("automatic"))
            for event in report.get("events") or []
            if isinstance(event, Mapping)
        )
        quality_totals["CONTRADICTED_RAW_OBSERVATIONS"] += int(
            categories.get("CONTRADICTED") or 0
        )
        for slot in blockers:
            pattern, missing_discriminator = _blocker_pattern(slot)
            blocker_map.append(
                {
                    "hand": label,
                    "street": slot.get("street"),
                    "actor": slot.get("actor"),
                    "seat": slot.get("seat"),
                    "pattern": pattern,
                    "amount_to_call": slot.get("amount_to_call"),
                    "current_bet": slot.get("current_bet"),
                    "actor_contribution": slot.get("actor_contribution"),
                    "actor_remaining_stack": slot.get("actor_remaining_stack"),
                    "previous_canonical_action": slot.get(
                        "previous_canonical_action"
                    ),
                    "next_observed_event": slot.get("next_observed_event"),
                    "evidence": list(slot.get("evidence") or []),
                    "legal_action_hypotheses": list(
                        slot.get("legal_action_hypotheses") or []
                    ),
                    "rejection_reasons": list(
                        slot.get("rejection_reasons") or []
                    ),
                    "missing_discriminator": missing_discriminator,
                }
            )
        hand_completeness = (
            "PARTIALLY_RECONSTRUCTED_PROVEN_BLOCKER"
            if blockers
            else "CONTRADICTED_SOURCE_DATA"
            if any(not bool(value) for value in invariants.values())
            else "FULLY_RECONSTRUCTED"
        )
        hand_rows.append(
            {
                "hand": label,
                "room_hand_number": hand.get("room_hand_number"),
                "streets": per_street,
                "missing_slots_created": len(slots),
                "missing_slots_resolved": len(resolved),
                "remaining_blockers": blockers,
                "lifecycle_gate": lifecycle,
                "state_invariants": invariants,
                "explicit_blockers_rendered": explicit_blockers_rendered,
                "canonical_hh_action_signatures": canonical_signatures,
                "canonical_actions": structured_actions,
                "ledger_action_signatures": ledger_signatures,
                "ledger_action_order_matches_canonical_hh": (
                    ledger_matches_canonical
                ),
                "hand_end": dict(hand.get("hand_end") or {}),
                "completeness_status": hand_completeness,
                "reconstructed_hh": hh,
            }
        )

    blocker_count = sum(len(row["remaining_blockers"]) for row in hand_rows)
    invariant_failures = [
        {
            "hand": row["hand"],
            "invariant": key,
        }
        for row in hand_rows
        for key, value in row["state_invariants"].items()
        if not bool(value)
    ]
    best_known_comparison = {
        "baseline_source": None,
        "actions_lost": [],
        "actions_invalidated_by_contradiction": [],
        "newly_resolved_actions": [],
        "best_known_actions_lost": 0,
        "newly_resolved_action_count": 0,
        "blockers_increased": False,
    }
    if best_known_audit is not None:
        old_hands = {
            str(row.get("room_hand_number") or row.get("hand") or ""): row
            for row in best_known_audit.get("hands") or []
            if isinstance(row, Mapping)
        }
        new_hands = {
            str(row.get("room_hand_number") or row.get("hand") or ""): row
            for row in hand_rows
        }
        for hand_key, old in old_hands.items():
            new = new_hands.get(hand_key, {})
            old_actions = [
                dict(row)
                for row in old.get("canonical_actions") or []
                if isinstance(row, Mapping)
            ]
            new_actions = [
                dict(row)
                for row in new.get("canonical_actions") or []
                if isinstance(row, Mapping)
            ]
            old_counter = Counter(
                _signature_key(_comparison_signature(row))
                for row in old_actions
            )
            new_counter = Counter(
                _signature_key(_comparison_signature(row))
                for row in new_actions
            )
            lost = old_counter - new_counter
            gained = new_counter - old_counter
            for key, count in lost.items():
                evidence = [
                    row
                    for row in old_actions
                    if _signature_key(_comparison_signature(row)) == key
                ]
                signature = (
                    list(_action_signature(evidence[0]))
                    if evidence
                    else json.loads(key)
                )
                contradiction_evidence = _best_known_contradictions(evidence)
                old_action = evidence[0] if evidence else {}
                old_semantic = str(
                    old_action.get("semantic_action") or ""
                ).upper()
                old_seat = old_action.get("actor_seat")
                new_slot_conflicts = [
                    row
                    for row in new_actions
                    if row.get("actor_seat") == old_seat
                    and str(row.get("street") or "preflop")
                    == str(old_action.get("street") or "preflop")
                    and (
                        old_semantic == "FOLD"
                        and str(row.get("semantic_action") or "").upper()
                        != "FOLD"
                        or old_semantic == "CHECK"
                        and str(row.get("semantic_action") or "").upper()
                        in {"BET", "BET_ALL_IN"}
                    )
                ]
                contradiction_evidence.extend(
                    {
                        "type": "CURRENT_CANONICAL_SLOT_CONTRADICTION",
                        "current_action": dict(row),
                    }
                    for row in new_slot_conflicts
                )
                if contradiction_evidence:
                    best_known_comparison[
                        "actions_invalidated_by_contradiction"
                    ].extend(
                        {
                            "hand": old.get("hand"),
                            "room_hand_number": old.get("room_hand_number"),
                            "old_action_signature": signature,
                            "old_action_evidence": evidence[:1],
                            "contradicting_evidence": contradiction_evidence,
                            "status": "BASELINE_ACTION_WAS_NOT_CONFIRMED",
                        }
                        for _ in range(count)
                    )
                    continue
                best_known_comparison["actions_lost"].extend(
                    {
                        "hand": old.get("hand"),
                        "room_hand_number": old.get("room_hand_number"),
                        "old_action_signature": signature,
                        "old_action_evidence": evidence[:1],
                        "new_contradicting_evidence": [],
                        "status": "REGRESSION_NO_NEW_CONTRADICTION",
                    }
                    for _ in range(count)
                )
            for key, count in gained.items():
                evidence = [
                    row
                    for row in new_actions
                    if _signature_key(_comparison_signature(row)) == key
                ]
                signature = (
                    list(_action_signature(evidence[0]))
                    if evidence
                    else json.loads(key)
                )
                best_known_comparison["newly_resolved_actions"].extend(
                    {
                        "hand": new.get("hand"),
                        "room_hand_number": new.get("room_hand_number"),
                        "action_signature": signature,
                        "action_evidence": evidence[:1],
                    }
                    for _ in range(count)
                )
        old_blockers = int(
            (best_known_audit.get("summary") or {}).get("remaining_blockers") or 0
        )
        best_known_comparison.update(
            {
                "baseline_source": best_known_audit.get("source_smoke"),
                "best_known_actions_lost": len(
                    best_known_comparison["actions_lost"]
                ),
                "best_known_actions_invalidated_by_contradiction": len(
                    best_known_comparison[
                        "actions_invalidated_by_contradiction"
                    ]
                ),
                "newly_resolved_action_count": len(
                    best_known_comparison["newly_resolved_actions"]
                ),
                "blockers_increased": blocker_count > old_blockers,
                "baseline_blockers": old_blockers,
                "current_blockers": blocker_count,
            }
        )
    quality_metrics = {
        "CANONICAL_ACTIONS_DIRECT": quality_totals["CANONICAL_ACTIONS_DIRECT"],
        "CANONICAL_ACTIONS_DERIVED": quality_totals["CANONICAL_ACTIONS_DERIVED"],
        "DERIVED_MISSING_SLOT": quality_totals["DERIVED_MISSING_SLOT"],
        "DERIVED_AUTOMATIC": quality_totals["DERIVED_AUTOMATIC"],
        "EXPLICIT_BLOCKERS": blocker_count,
        "CONTRADICTED_RAW_OBSERVATIONS": quality_totals[
            "CONTRADICTED_RAW_OBSERVATIONS"
        ],
        "STRUCTURAL_JUMPS": len(structural_violations),
        "BEST_KNOWN_ACTIONS_LOST": int(
            best_known_comparison["best_known_actions_lost"]
        ),
        "NEWLY_RESOLVED_ACTIONS": int(
            best_known_comparison["newly_resolved_action_count"]
        ),
    }
    legal_hypothesis_distribution = {
        "zero": sum(
            not row.get("legal_action_classes") for row in slot_diagnostics
        ),
        "exactly_one": sum(
            len(row.get("legal_action_classes") or []) == 1
            for row in slot_diagnostics
        ),
        "multiple": sum(
            len(row.get("legal_action_classes") or []) > 1
            for row in slot_diagnostics
        ),
    }
    return {
        "schema_version": "full-hand-completion-audit.v3",
        "source_smoke": source,
        "api_calls": int(smoke.get("api_calls") or 0),
        "summary": {
            "hands": len(hand_rows),
            "missing_slots_created": sum(
                row["missing_slots_created"] for row in hand_rows
            ),
            "missing_slots_resolved": sum(
                row["missing_slots_resolved"] for row in hand_rows
            ),
            "remaining_blockers": blocker_count,
            "canonical_structural_jump_violations": len(structural_violations),
            "remaining_gaps_are_explicit_blockers": bool(
                all(row["explicit_blockers_rendered"] for row in hand_rows)
            ),
            "ledger_action_order_matches_canonical_hh": bool(
                all(
                    row["ledger_action_order_matches_canonical_hh"]
                    for row in hand_rows
                )
            ),
            "resolution_categories": dict(resolution_totals),
            "state_invariant_failures": invariant_failures,
            "quality_metrics": quality_metrics,
            "legal_hypothesis_distribution": legal_hypothesis_distribution,
            "acceptance": {
                "structural_jumps_zero": quality_metrics["STRUCTURAL_JUMPS"] == 0,
                "best_known_actions_lost_zero": quality_metrics[
                    "BEST_KNOWN_ACTIONS_LOST"
                ]
                == 0,
                "blockers_not_increased": not bool(
                    best_known_comparison["blockers_increased"]
                ),
            },
        },
        "best_known_comparison": best_known_comparison,
        "blocker_pattern_map": blocker_map,
        "mandatory_slot_diagnostics": slot_diagnostics,
        "canonical_structural_jump_violations": structural_violations,
        "hands": hand_rows,
    }


def _markdown(audit: Mapping[str, Any]) -> str:
    summary = dict(audit.get("summary") or {})
    lines = [
        "# Full hand completion audit",
        "",
        f"Source: `{audit.get('source_smoke')}`",
        "",
        f"Canonical structural jumps through a required response: **{summary.get('canonical_structural_jump_violations', 0)}**.",
        f"Missing slots: **{summary.get('missing_slots_created', 0)} created / {summary.get('missing_slots_resolved', 0)} resolved / {summary.get('remaining_blockers', 0)} blockers**.",
        f"API calls: **{audit.get('api_calls', 0)}**.",
        "",
        "| Hand | PREFLOP | FLOP | TURN | RIVER | Completeness | Missing slots created | Missing slots resolved | Remaining blockers |",
        "| ---- | ------- | ---- | ---- | ----- | ------------ | --------------------- | ---------------------- | ------------------ |",
    ]
    for hand in audit.get("hands") or []:
        streets = dict(hand.get("streets") or {})
        lines.append(
            "| {hand} | {preflop} | {flop} | {turn} | {river} | {completeness} | {created} | {resolved} | {blockers} |".format(
                hand=hand.get("hand"),
                preflop=(streets.get("preflop") or {}).get("status"),
                flop=(streets.get("flop") or {}).get("status"),
                turn=(streets.get("turn") or {}).get("status"),
                river=(streets.get("river") or {}).get("status"),
                completeness=hand.get("completeness_status"),
                created=hand.get("missing_slots_created"),
                resolved=hand.get("missing_slots_resolved"),
                blockers=len(hand.get("remaining_blockers") or []),
            )
        )
    lines.extend(["", "## Resolution categories", ""])
    for key, value in dict(summary.get("resolution_categories") or {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Monotonic reconstruction quality", ""])
    for key, value in dict(summary.get("quality_metrics") or {}).items():
        lines.append(f"- {key}: {value}")
    blocker_patterns = Counter(
        str(row.get("pattern") or "UNKNOWN")
        for row in audit.get("blocker_pattern_map") or []
    )
    lines.extend(["", "## Remaining blocker patterns", ""])
    if blocker_patterns:
        lines.extend(f"- {key}: {value}" for key, value in blocker_patterns.items())
    else:
        lines.append("- None")
    lines.extend(["", "## Per-hand street detail", ""])
    for hand in audit.get("hands") or []:
        lines.extend([f"### {hand.get('hand')}", ""])
        for street in STREETS:
            row = dict((hand.get("streets") or {}).get(street) or {})
            lines.append(
                f"- {street.upper()}: {row.get('status')}; first actor={row.get('first_expected_actor')}; "
                f"actions={len(row.get('observed_actions') or [])}; slots={row.get('missing_slots_created', 0)}; "
                f"resolved={row.get('missing_slots_resolved', 0)}; pending={row.get('pending_responders_final') or []}."
            )
            for slot in row.get("missing_mandatory_slots") or []:
                candidates = [
                    str(candidate.get("semantic_action"))
                    for candidate in slot.get("legal_action_hypotheses") or []
                    if isinstance(candidate, Mapping)
                ]
                final = slot.get("final_resolution") or {}
                lines.append(
                    f"  - slot {slot.get('action_order_index')} {slot.get('actor')}: "
                    f"candidates={candidates}; resolved={final.get('semantic_action')}; blocker={bool(slot.get('blocker'))}."
                )
        lines.extend(["", "```text", str(hand.get("reconstructed_hh") or "").rstrip(), "```", ""])
    return "\n".join(lines).rstrip() + "\n"


def _slot_diagnostics_markdown(audit: Mapping[str, Any]) -> str:
    distribution = dict(
        (audit.get("summary") or {}).get("legal_hypothesis_distribution") or {}
    )
    lines = [
        "# Mandatory slot legal-hypothesis diagnostics",
        "",
        f"Source: `{audit.get('source_smoke')}`",
        "",
        "Generation source: `state_before_slot` (`BettingRound`); downstream evidence is not used to remove legal classes.",
        "",
        f"Distribution: zero={distribution.get('zero', 0)}, exactly_one={distribution.get('exactly_one', 0)}, multiple={distribution.get('multiple', 0)}.",
        "",
    ]
    for row in audit.get("mandatory_slot_diagnostics") or []:
        legal = list(row.get("legal_action_classes") or [])
        excluded = [
            f"{item.get('semantic_action')}:{item.get('reason_code')}"
            for item in row.get("excluded_action_classes") or []
            if isinstance(item, Mapping)
        ]
        lines.extend(
            [
                f"## {row.get('hand')} / {row.get('street')} / slot {row.get('action_order_index')}",
                "",
                f"- Expected actor: {row.get('expected_actor')} (seat {row.get('seat')})",
                f"- Contribution / target / owed: {row.get('actor_contribution')} / {row.get('current_target')} / {row.get('amount_owed')}",
                f"- Stack remaining: {row.get('stack_remaining')}; last full raise: {row.get('last_full_raise')}",
                f"- Reopening blocked: {bool(row.get('reopening_blocked'))}; pending order: {row.get('pending_responders') or []}",
                f"- Legal classes: {legal}",
                f"- Excluded classes: {excluded}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def build(
    *,
    smoke_path: Path,
    out_dir: Path,
    best_known_smoke_path: Path | None = None,
) -> dict[str, Any]:
    best_known_audit = None
    if best_known_smoke_path is not None:
        best_known_audit = build_audit(
            _load(best_known_smoke_path),
            source=str(best_known_smoke_path),
        )
    audit = build_audit(
        _load(smoke_path),
        source=str(smoke_path),
        best_known_audit=best_known_audit,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "full_hand_completion_audit.json"
    markdown_path = out_dir / "full_hand_completion_audit.md"
    histories_path = out_dir / "full_reconstructed_hand_histories.txt"
    slot_diagnostics_json_path = out_dir / "mandatory_slot_legal_hypotheses.json"
    slot_diagnostics_markdown_path = out_dir / "mandatory_slot_legal_hypotheses.md"
    _dump(json_path, audit)
    markdown_path.write_text(_markdown(audit), encoding="utf-8")
    _dump(
        slot_diagnostics_json_path,
        {
            "schema_version": "mandatory-slot-legal-hypotheses.v1",
            "source_smoke": audit.get("source_smoke"),
            "summary": {
                "slots": len(audit.get("mandatory_slot_diagnostics") or []),
                "distribution": dict(
                    (audit.get("summary") or {}).get(
                        "legal_hypothesis_distribution"
                    )
                    or {}
                ),
            },
            "slots": list(audit.get("mandatory_slot_diagnostics") or []),
        },
    )
    slot_diagnostics_markdown_path.write_text(
        _slot_diagnostics_markdown(audit),
        encoding="utf-8",
    )
    histories_path.write_text(
        "\n\n".join(
            str(row.get("reconstructed_hh") or "").rstrip()
            for row in audit.get("hands") or []
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "audit_json": str(json_path),
        "audit_markdown": str(markdown_path),
        "slot_diagnostics_json": str(slot_diagnostics_json_path),
        "slot_diagnostics_markdown": str(slot_diagnostics_markdown_path),
        "hand_histories": str(histories_path),
        "summary": audit["summary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--best-known-smoke", type=Path)
    args = parser.parse_args()
    result = build(
        smoke_path=args.smoke_json.resolve(),
        out_dir=args.out_dir.resolve(),
        best_known_smoke_path=(
            args.best_known_smoke.resolve() if args.best_known_smoke else None
        ),
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

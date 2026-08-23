from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.inference.engine import run_hand_inference_layer
from app.pipeline.complete_hand_record import enrich_complete_hand_records
from app.poker.canonical_hand_start import publish_canonical_hand_start_state
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.rules.adapter import validate_authoritative_hand
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.math_engine import ContinuousChipAccountingEngine
from app.poker.shadow_validation.models import SemanticType


FORCED_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
START_FIELDS = (
    "seat_to_player",
    "starting_stacks_pre_forced",
    "forced_bets",
    "ante",
    "small_blind",
    "big_blind",
    "active_players",
    "button_seat",
    "positions",
)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = (
        (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
            "assembled_hands"
        )
        or []
    )
    return [row for row in rows if isinstance(row, dict)]


def _event_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(event.get("street") or ""),
        _safe_int(event.get("actor_seat")),
        str(event.get("actor") or ""),
        str(event.get("semantic_action") or ""),
        _safe_int(event.get("incremental_amount")) or 0,
        _safe_int(event.get("total_street_contribution")) or 0,
    )


def _accepted_primary(event: Mapping[str, Any]) -> bool:
    return bool(event.get("primary", True)) and str(
        event.get("status") or ""
    ).upper() not in {"REJECTED", "CONTRADICTED"}


def _hand_identity(hand: Mapping[str, Any]) -> str:
    return str(
        hand.get("authoritative_epoch_id")
        or hand.get("hand_id")
        or hand.get("room_hand_number")
        or ""
    )


def _historical_derived_signature(
    hand_id: str, event: Mapping[str, Any]
) -> tuple[Any, ...]:
    """Match the Stage-4 derived-action artifact's evidence-bearing fields."""

    return (
        str(hand_id),
        str(event.get("actor") or ""),
        _safe_int(event.get("seat") or event.get("actor_seat")),
        str(event.get("semantic_action") or ""),
        _safe_int(event.get("incremental_amount")) or 0,
        _safe_int(
            event.get("contribution_after")
            if event.get("contribution_after") is not None
            else event.get("total_street_contribution")
        )
        or 0,
    )


def _hand_primary_signature(
    hand_id: str, event: Mapping[str, Any]
) -> tuple[Any, ...]:
    return (str(hand_id), *_event_signature(event))


def _public_derived_signature(signature: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "hand_id": signature[0],
        "actor": signature[1],
        "seat": signature[2],
        "semantic_action": signature[3],
        "incremental_amount": signature[4],
        "total_street_contribution": signature[5],
    }


def _expanded_counter_rows(
    counter: Counter[tuple[Any, ...]],
) -> list[dict[str, Any]]:
    return [
        {**_public_derived_signature(signature), "count": count}
        for signature, count in sorted(counter.items(), key=lambda item: repr(item[0]))
    ]


def _derived_preservation_metrics(
    *,
    hands: Sequence[Mapping[str, Any]],
    historical_derived_artifact: Mapping[str, Any],
    stage4_completion_audit: Mapping[str, Any],
    current_fixpoint_progress: int,
) -> dict[str, Any]:
    historical_rows = [
        row
        for row in historical_derived_artifact.get("actions") or []
        if isinstance(row, Mapping) and isinstance(row.get("action"), Mapping)
    ]
    historical = Counter(
        _historical_derived_signature(
            str(row.get("hand_id") or row.get("epoch") or ""),
            row.get("action") or {},
        )
        for row in historical_rows
    )
    fresh_primary = Counter(
        _historical_derived_signature(_hand_identity(hand), event)
        for hand in hands
        for event in hand.get("primary_betting_events") or []
        if isinstance(event, Mapping) and _accepted_primary(event)
    )
    current_fixpoint = Counter(
        _historical_derived_signature(
            _hand_identity(hand), row.get("derived_action") or {}
        )
        for hand in hands
        for row in (
            (hand.get("primary_betting_report") or {}).get(
                "reconstruction_fixpoint_trace"
            )
            or []
        )
        if isinstance(row, Mapping)
        and bool(row.get("progress_made"))
        and isinstance(row.get("derived_action"), Mapping)
    )
    preserved = historical & fresh_primary
    invalidated = historical - fresh_primary
    reclassified_before_fixpoint = preserved - current_fixpoint

    stage4_primary = Counter(
        _hand_primary_signature(
            str(action.get("epoch_id") or hand.get("hand") or ""), action
        )
        for hand in stage4_completion_audit.get("hands") or []
        if isinstance(hand, Mapping)
        for action in hand.get("canonical_actions") or []
        if isinstance(action, Mapping)
    )
    fresh_derived_primary = Counter(
        _hand_primary_signature(_hand_identity(hand), event)
        for hand in hands
        for event in hand.get("primary_betting_events") or []
        if isinstance(event, Mapping)
        and _accepted_primary(event)
        and (
            "DERIVED" in str(event.get("provenance_status") or "").upper()
            or str(event.get("derivation_category") or "").upper().startswith(
                "DERIVED"
            )
        )
    )
    new_stage6_candidates = fresh_derived_primary - stage4_primary
    baseline_total = sum(historical.values())
    preserved_total = sum(preserved.values())
    invalidated_total = sum(invalidated.values())
    # The Stage-4 completion audit is an accepted canonical projection, not
    # the immutable raw PRIMARY stream.  It can therefore omit or normalize a
    # small number of historical rows.  Use it to enumerate candidates, but
    # only claim the count that is proven by the accepted-stream cardinality.
    baseline_accepted_total = sum(stage4_primary.values())
    fresh_derived_total = sum(fresh_derived_primary.values())
    new_total = max(0, fresh_derived_total - baseline_accepted_total)
    new_candidates_total = sum(new_stage6_candidates.values())
    new_rows_exact = new_candidates_total == new_total
    semantic_total = preserved_total + new_total
    return {
        "baseline_stage4": baseline_total,
        "old_derived_preserved": preserved_total,
        "old_derived_invalidated_by_new_contradiction": invalidated_total,
        "new_stage6_derived": new_total,
        "new_stage6_derived_exact_in_artifact_only_audit": new_rows_exact,
        "new_stage6_derived_candidate_count": new_candidates_total,
        "total_derived": semantic_total,
        "current_fixpoint_progress": current_fixpoint_progress,
        "old_derived_reclassified_before_fixpoint": sum(
            reclassified_before_fixpoint.values()
        ),
        "preserved_rows": _expanded_counter_rows(preserved),
        "invalidated_rows": _expanded_counter_rows(invalidated),
        "new_stage6_rows": [
            {
                "hand_id": signature[0],
                "street": signature[1],
                "seat": signature[2],
                "actor": signature[3],
                "semantic_action": signature[4],
                "incremental_amount": signature[5],
                "total_street_contribution": signature[6],
                "count": count,
            }
            for signature, count in sorted(
                new_stage6_candidates.items(), key=lambda item: repr(item[0])
            )
        ]
        if new_rows_exact
        else [],
        "new_stage6_candidate_rows": [
            {
                "hand_id": signature[0],
                "street": signature[1],
                "seat": signature[2],
                "actor": signature[3],
                "semantic_action": signature[4],
                "incremental_amount": signature[5],
                "total_street_contribution": signature[6],
                "count": count,
            }
            for signature, count in sorted(
                new_stage6_candidates.items(), key=lambda item: repr(item[0])
            )
        ],
        "preservation_gate_pass": preserved_total == baseline_total
        and invalidated_total == 0
        and semantic_total >= baseline_total,
    }


def _forced_signature(event: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(event.get("event_type") or "").lower(),
        _safe_int(event.get("actor_seat")),
        str(event.get("actor") or ""),
        _safe_int(event.get("amount")),
        str(event.get("canonical_forced_bet_id") or ""),
    )


def _start_projection(canonical: Mapping[str, Any]) -> dict[str, Any]:
    return {field: deepcopy(canonical.get(field)) for field in START_FIELDS}


def _normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def _primary_betting_round_start(canonical: Mapping[str, Any]) -> dict[str, Any]:
    seats = {
        int(seat): str(row.get("occupant") or "")
        for seat, row in dict(canonical.get("seats") or {}).items()
        if isinstance(row, Mapping)
        and bool(row.get("active"))
        and str(row.get("occupant") or "")
    }
    players = [seats[seat] for seat in sorted(seats)]
    preflop_order = [
        str(actor)
        for actor in (canonical.get("positions") or {}).get("preflop_order") or []
        if str(actor) in players
    ]
    if not players or not preflop_order:
        return {
            "status": "UNRESOLVED_POSITION_BASIS",
            "players": {},
            "forced_bets_applied_once": [],
        }
    model = BettingRound(
        players,
        street="preflop",
        stacks=dict(canonical.get("starting_stacks_pre_forced") or {}),
        action_order=preflop_order,
        first_actor=preflop_order[0],
        enforce_action_order=True,
        minimum_open_size=int((canonical.get("big_blind") or {}).get("amount") or 0),
    )
    applied: list[str] = []
    semantic_by_type = {
        "posts_ante": SemanticType.ANTE,
        "posts_small_blind": SemanticType.SMALL_BLIND,
        "posts_big_blind": SemanticType.BIG_BLIND,
    }
    for row in canonical.get("forced_bets") or []:
        if not isinstance(row, Mapping):
            continue
        actor = str(row.get("actor") or "")
        amount = _safe_int(row.get("amount"))
        semantic = semantic_by_type.get(str(row.get("event_type") or ""))
        if actor in players and amount is not None and semantic is not None:
            model.observe_forced_bet(semantic, actor, amount)
            applied.append(str(row.get("canonical_forced_bet_id") or ""))
    return {
        "status": "BUILT_FROM_CANONICAL_START",
        "players": model.public().get("players") or {},
        "forced_bets_applied_once": applied,
    }


def _public_mismatch(
    hand_label: str,
    consumer: str,
    canonical: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> list[dict[str, Any]]:
    expected = _start_projection(canonical)
    return [
        {
            "hand": hand_label,
            "consumer": consumer,
            "field": field,
            "expected": expected.get(field),
            "observed": observed.get(field),
        }
        for field in START_FIELDS
        if _normalized(expected.get(field)) != _normalized(observed.get(field))
    ]


def _markdown_table(rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return ""
    header = "| " + " | ".join(str(value) for value in rows[0]) + " |"
    divider = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows[1:]]
    return "\n".join([header, divider, *body])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True)
    parser.add_argument("--stage4-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    smoke_path = Path(args.smoke).resolve()
    stage4_dir = Path(args.stage4_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    smoke = _load(smoke_path)
    hands = _hands(smoke)
    stage4_control = _load(stage4_dir / "cached-smoke03-final-control.json")
    stage4_fixpoint = _load(stage4_dir / "fixpoint-final-metrics.json")
    stage4_rules = _load(stage4_dir / "rules-final-comparison.json")
    stage4_rules_corpus = _load(stage4_dir / "rules-final.json")
    required_actions = _load(stage4_dir / "all-11-actions-preservation.json")
    historical_derived_artifact = _load(
        stage4_dir
        / "analysis-intermediate"
        / "derived-actions-by-iteration.json"
    )
    stage4_completion_audit = _load(
        stage4_dir / "completion-audit" / "full_hand_completion_audit.json"
    )
    baseline_rules_by_hand = {
        str(row.get("hand") or ""): row
        for row in stage4_rules_corpus.get("hands") or []
        if isinstance(row, Mapping)
    }

    byte_sha256 = _sha256(smoke_path)
    input_identity = {
        "mode": "artifact_only_reprocessing_of_saved_assembled_hands",
        "parity_mode": "ARTIFACT_ONLY_PARITY",
        "fresh_reassembly_parity": "NOT_EVALUATED",
        "saved_smoke_path": str(smoke_path),
        "saved_smoke_size_bytes": smoke_path.stat().st_size,
        "saved_smoke_byte_sha256": byte_sha256,
        "matches_stage4_control_sha256": byte_sha256
        == stage4_control.get("source_byte_sha256"),
        "cached_observations": deepcopy(stage4_control.get("input_identity") or {}),
        "hands": len(hands),
        "video_opened": False,
        "decoded_frames": 0,
        "pixels_read": False,
        "ocr_calls": 0,
        "api_hard_off": True,
        "api_calls": 0,
        "cached_replays_this_stage": 0,
        "saved_primary_stream_policy": "IMMUTABLE_AUDIT_INPUT",
    }

    math_engine = ContinuousChipAccountingEngine()
    parity_mismatches: list[dict[str, Any]] = []
    forced_rows: list[dict[str, Any]] = []
    ante_rows: list[dict[str, Any]] = []
    stack_rows: list[dict[str, Any]] = []
    late_rows: list[dict[str, Any]] = []
    primary_before: list[tuple[Any, ...]] = []
    primary_after: list[tuple[Any, ...]] = []
    primary_by_hand: dict[str, list[tuple[Any, ...]]] = {}
    blocker_count = 0
    rules_counts = Counter()
    rules_reason_codes = Counter()
    removed_rules_events: list[dict[str, Any]] = []
    added_rules_events: list[dict[str, Any]] = []
    chip_conservation_failures: list[dict[str, Any]] = []
    cross_street_before = 0
    cross_street_after = 0
    known_to_unknown = 0
    duplicate_forced = 0
    double_subtraction = 0
    canonical_unresolved = 0
    unresolved_field_counts = Counter()
    unattributed_ante_hands = 0
    fabricated_ante_events = 0
    late_rewrites = 0
    downstream_forced_mismatch = 0
    primary_round_mismatch = 0
    final_record_mismatch = 0

    for index, hand in enumerate(hands, start=1):
        label = f"H{index}"
        before_events = [
            deepcopy(row)
            for row in hand.get("primary_betting_events") or []
            if isinstance(row, Mapping)
        ]
        before_signatures = [_event_signature(row) for row in before_events]
        primary_before.extend((label, *row) for row in before_signatures)
        cross_street_before += sum(
            bool(row.get("source_street"))
            and str(row.get("source_street")) != str(row.get("street"))
            for row in before_events
        )
        blocker_count += sum(
            bool(row.get("blocker"))
            for row in (hand.get("primary_betting_report") or {}).get(
                "mandatory_missing_action_slots"
            )
            or []
            if isinstance(row, Mapping)
        )

        canonical = publish_canonical_hand_start_state(hand)
        fingerprint = str(canonical.get("fingerprint") or "")
        round_start = _primary_betting_round_start(canonical)
        ledger = project_primary_ledger_events(hand)
        math = math_engine.analyze_hand(hand)
        rules = validate_authoritative_hand(hand)
        inference = run_hand_inference_layer(hand)
        final_hand = {
            "hand_id": hand.get("hand_id"),
            "authoritative_epoch_id": hand.get("authoritative_epoch_id"),
            "seat_map": deepcopy(hand.get("seat_map") or {}),
            "active_players_at_hand_start": list(
                hand.get("active_players_at_hand_start") or []
            ),
            "starting_stacks": deepcopy(hand.get("starting_stacks") or {}),
            "forced_bets": deepcopy(hand.get("forced_bets") or []),
            "button_seat": hand.get("button_seat"),
            "blinds": deepcopy(hand.get("blinds") or {}),
            "ante": hand.get("ante"),
            "canonical_hand_start_state": deepcopy(canonical),
            "primary_betting_events": [],
            "primary_betting_report": {},
        }
        enrich_complete_hand_records([final_hand], [])
        final_start = dict(final_hand.get("final_authoritative_start_state") or {})

        after_events = [
            deepcopy(row)
            for row in hand.get("primary_betting_events") or []
            if isinstance(row, Mapping)
        ]
        after_signatures = [_event_signature(row) for row in after_events]
        primary_after.extend((label, *row) for row in after_signatures)
        primary_by_hand[label] = after_signatures
        cross_street_after += sum(
            bool(row.get("source_street"))
            and str(row.get("source_street")) != str(row.get("street"))
            for row in after_events
        )
        known_to_unknown += sum(
            before_value not in (None, "", "UNKNOWN", "UNRESOLVED")
            and after_value in (None, "", "UNKNOWN", "UNRESOLVED")
            for before, after in zip(before_events, after_events)
            for before_value, after_value in (
                (before.get("actor"), after.get("actor")),
                (before.get("incremental_amount"), after.get("incremental_amount")),
                (before.get("semantic_action"), after.get("semantic_action")),
            )
        )

        math_start = dict(math.get("math_start_state") or {})
        rules_start = dict((rules.get("adapter") or {}).get("rules_start_state") or {})
        parity_mismatches.extend(_public_mismatch(label, "Math", canonical, math_start))
        parity_mismatches.extend(_public_mismatch(label, "Rules", canonical, rules_start))
        for consumer, observed_fingerprint in (
            ("Ledger", ledger.get("canonical_start_state_fingerprint")),
            ("Math", math.get("canonical_start_state_fingerprint")),
            ("Rules", (rules.get("adapter") or {}).get("canonical_start_state_fingerprint")),
            ("Final hand record", final_start.get("canonical_start_state_fingerprint")),
        ):
            if str(observed_fingerprint or "") != fingerprint:
                parity_mismatches.append(
                    {
                        "hand": label,
                        "consumer": consumer,
                        "field": "canonical_start_state_fingerprint",
                        "expected": fingerprint,
                        "observed": observed_fingerprint,
                    }
                )
        final_expected = {
            "starting_stacks_pre_forced": canonical.get(
                "starting_stacks_pre_forced"
            ),
            "forced_bets": canonical.get("forced_bets"),
            "ante": canonical.get("ante"),
            "small_blind": canonical.get("small_blind"),
            "big_blind": canonical.get("big_blind"),
        }
        final_matches = all(
            _normalized(final_start.get(field))
            == _normalized(final_expected.get(field))
            for field in final_expected
        )
        if not final_matches:
            final_record_mismatch += 1
            parity_mismatches.append(
                {
                    "hand": label,
                    "consumer": "Final hand record",
                    "field": "final_authoritative_start_state",
                    "expected": final_expected,
                    "observed": final_start,
                }
            )

        canonical_forced = [
            row
            for row in canonical.get("forced_bets") or []
            if isinstance(row, Mapping)
        ]
        ledger_forced = [
            row
            for row in ledger.get("ledger_forced_bets") or []
            if isinstance(row, Mapping)
        ]
        canonical_forced_signatures = [_forced_signature(row) for row in canonical_forced]
        ledger_forced_signatures = [_forced_signature(row) for row in ledger_forced]
        math_forced_signatures = [
            _forced_signature(row)
            for row in math_start.get("forced_bets") or []
            if isinstance(row, Mapping)
        ]
        rules_forced_signatures = [
            _forced_signature(row)
            for row in rules_start.get("forced_bets") or []
            if isinstance(row, Mapping)
        ]
        forced_match = bool(
            canonical_forced_signatures
            == ledger_forced_signatures
            == math_forced_signatures
            == rules_forced_signatures
        )
        downstream_forced_mismatch += int(not forced_match)
        ids = [str(row.get("canonical_forced_bet_id") or "") for row in canonical_forced]
        duplicate_count = len(ids) - len(set(ids))
        duplicate_forced += duplicate_count

        active_players = {
            str(row.get("occupant"))
            for row in (canonical.get("seats") or {}).values()
            if isinstance(row, Mapping) and bool(row.get("active"))
        }
        expected_applied_ids = [
            str(row.get("canonical_forced_bet_id") or "")
            for row in canonical_forced
            if str(row.get("actor") or "") in active_players
        ]
        primary_applied_ids = list(round_start.get("forced_bets_applied_once") or [])
        primary_round_match = bool(
            expected_applied_ids == primary_applied_ids
            or (
                round_start.get("status") == "UNRESOLVED_POSITION_BASIS"
                and not before_events
            )
        )
        primary_round_mismatch += int(not primary_round_match)

        forced_rows.append(
            {
                "hand": label,
                "fingerprint": fingerprint,
                "canonical_forced_bets": len(canonical_forced),
                "forced_total": sum(int(row.get("amount") or 0) for row in canonical_forced),
                "duplicate_canonical_ids": duplicate_count,
                "all_have_provenance": all(
                    bool(row.get("canonical_provenance"))
                    and int(row.get("canonical_authority_rank") or 0) > 0
                    for row in canonical_forced
                ),
                "ledger_math_rules_exact_match": forced_match,
                "primary_betting_round_applied_once": primary_round_match,
                "unresolved_forced_observations": sum(
                    row.get("field") == "forced_bet"
                    for row in canonical.get("unresolved_fields") or []
                    if isinstance(row, Mapping)
                ),
                "contradictions_retained": len(canonical.get("contradictions") or []),
            }
        )

        ante = dict(canonical.get("ante") or {})
        ante_balance = int(ante.get("attributed") or 0) + int(
            ante.get("unattributed") or 0
        )
        unattributed_ante_hands += int(int(ante.get("unattributed") or 0) > 0)
        fabricated_ante_events += int(ante.get("fabricated_personal_events") or 0)
        ante_rows.append(
            {
                "hand": label,
                "total": int(ante.get("total") or 0),
                "attributed": int(ante.get("attributed") or 0),
                "unattributed": int(ante.get("unattributed") or 0),
                "fabricated_personal_events": int(
                    ante.get("fabricated_personal_events") or 0
                ),
                "identity_holds": int(ante.get("total") or 0) == ante_balance,
            }
        )

        hand_double_subtraction = 0
        for seat, row in sorted((canonical.get("seats") or {}).items(), key=lambda item: int(item[0])):
            if not isinstance(row, Mapping):
                continue
            pre = _safe_int(row.get("pre_forced_stack"))
            post = _safe_int(row.get("available_for_first_voluntary_action"))
            forced = int(row.get("forced_contribution") or 0)
            expected = pre - forced if pre is not None and pre >= forced else None
            formula_holds = post == expected
            hand_double_subtraction += int(not formula_holds)
            player = str(row.get("occupant") or "")
            primary_player = (round_start.get("players") or {}).get(player) or {}
            primary_remaining = _safe_int(primary_player.get("stack_remaining"))
            primary_matches = (
                primary_remaining == post
                if player in active_players and round_start.get("status") == "BUILT_FROM_CANONICAL_START"
                else True
            )
            hand_double_subtraction += int(not primary_matches)
            stack_rows.append(
                {
                    "hand": label,
                    "seat": int(seat),
                    "actor": player,
                    "raw_observed_visual_stack": row.get("raw_observed_visual_stack"),
                    "pre_forced_stack": pre,
                    "forced_contribution": forced,
                    "available_for_first_voluntary_action": post,
                    "formula_holds": formula_holds,
                    "primary_betting_round_matches": primary_matches,
                    "stack_semantics": row.get("stack_semantics"),
                    "stack_provenance": row.get("stack_provenance"),
                    "sitout": bool(row.get("sitout")),
                    "voluntary_responder": bool(row.get("voluntary_responder")),
                }
            )
        double_subtraction += hand_double_subtraction
        canonical_unresolved += len(canonical.get("unresolved_fields") or [])
        unresolved_field_counts.update(
            str(row.get("field") or "UNKNOWN")
            for row in canonical.get("unresolved_fields") or []
            if isinstance(row, Mapping)
        )

        for key, output_key in (
            ("LEGAL", "count_legal_events"),
            ("ILLEGAL", "count_illegal_events"),
            ("UNRESOLVED", "count_unresolved_events"),
        ):
            rules_counts[key] += int(rules.get(output_key) or 0)
        current_rules_events = [
            row for row in rules.get("events") or [] if isinstance(row, Mapping)
        ]
        rules_reason_codes.update(
            str(row.get("reason_code") or "")
            for row in current_rules_events
            if str(row.get("reason_code") or "")
        )
        baseline_rules_events = [
            row
            for row in (baseline_rules_by_hand.get(label) or {}).get("events") or []
            if isinstance(row, Mapping)
        ]

        def rules_signature(row: Mapping[str, Any]) -> tuple[Any, ...]:
            return (
                str(row.get("street") or ""),
                _safe_int(row.get("seat")),
                str(row.get("actor") or ""),
                str(row.get("action") or ""),
                _safe_int(row.get("amount")),
            )

        baseline_counter = Counter(rules_signature(row) for row in baseline_rules_events)
        current_counter = Counter(rules_signature(row) for row in current_rules_events)
        for signature, count in (baseline_counter - current_counter).items():
            matching = next(
                row
                for row in baseline_rules_events
                if rules_signature(row) == signature
            )
            actor = str(matching.get("actor") or "")
            canonical_ante_actors = {
                str(row.get("actor") or "")
                for row in canonical.get("forced_bets") or []
                if isinstance(row, Mapping)
                and str(row.get("event_type") or "") == "posts_ante"
            }
            conflicted_ante_seats = {
                _safe_int((row.get("identity") or [None, None])[1])
                for row in canonical.get("contradictions") or []
                if isinstance(row, Mapping)
                and list(row.get("identity") or [None])[0] == "posts_ante"
            }
            for ordinal in range(count):
                removed_rules_events.append(
                    {
                        "hand": label,
                        "street": signature[0],
                        "seat": signature[1],
                        "actor": actor,
                        "action": signature[3],
                        "amount": signature[4],
                        "baseline_reason_code": matching.get("reason_code"),
                        "canonical_direct_ante_exists": actor
                        in canonical_ante_actors,
                        "canonical_selected_amount": next(
                            (
                                _safe_int(row.get("amount"))
                                for row in canonical.get("forced_bets") or []
                                if isinstance(row, Mapping)
                                and str(row.get("event_type") or "")
                                == "posts_ante"
                                and str(row.get("actor") or "") == actor
                            ),
                            None,
                        ),
                        "classification": (
                            "REMOVED_UNRESOLVED_CONFLICTING_PERSONAL_ANTE"
                            if str(matching.get("action") or "") == "ANTE"
                            and signature[1] in conflicted_ante_seats
                            and actor not in canonical_ante_actors
                            else
                            "REMOVED_SYNTHETIC_PERSONAL_ANTE"
                            if str(matching.get("action") or "") == "ANTE"
                            and actor not in canonical_ante_actors
                            else "REMOVED_CONFLICTING_DUPLICATE_PERSONAL_ANTE"
                            if str(matching.get("action") or "") == "ANTE"
                            and actor in canonical_ante_actors
                            and _safe_int(matching.get("amount"))
                            != next(
                                (
                                    _safe_int(row.get("amount"))
                                    for row in canonical.get("forced_bets") or []
                                    if isinstance(row, Mapping)
                                    and str(row.get("event_type") or "")
                                    == "posts_ante"
                                    and str(row.get("actor") or "") == actor
                                ),
                                None,
                            )
                            else "REMOVED_EXACT_DUPLICATE_PERSONAL_ANTE"
                            if str(matching.get("action") or "") == "ANTE"
                            and actor in canonical_ante_actors
                            else "UNEXPLAINED_RULES_EVENT_LOSS"
                        ),
                        "ordinal": ordinal,
                    }
                )
        for signature, count in (current_counter - baseline_counter).items():
            matching = next(
                row for row in current_rules_events if rules_signature(row) == signature
            )
            for ordinal in range(count):
                added_rules_events.append(
                    {
                        "hand": label,
                        "street": signature[0],
                        "seat": signature[1],
                        "actor": signature[2],
                        "action": signature[3],
                        "amount": signature[4],
                        "reason_code": matching.get("reason_code"),
                        "classification": "NEW_RULES_EVENT",
                        "ordinal": ordinal,
                    }
                )
        conservation = dict(math.get("chip_conservation") or {})
        if bool(conservation.get("checkable")) and conservation.get("matches") is False:
            chip_conservation_failures.append(
                {"hand": label, "chip_conservation": conservation}
            )

        forced_report = dict((inference.get("reports") or {}).get("forced_bets") or {})
        same_fingerprint = (
            str(hand.get("canonical_hand_start_state", {}).get("fingerprint") or "")
            == fingerprint
        )
        rewrite_allowed = bool(forced_report.get("late_state_rewrite_allowed"))
        competing = bool(forced_report.get("competing_canonical_state_created"))
        late_rewrites += int(rewrite_allowed or competing or not same_fingerprint)
        late_rows.append(
            {
                "hand": label,
                "canonical_fingerprint_unchanged": same_fingerprint,
                "diagnostic_only": bool(forced_report.get("diagnostic_only")),
                "competing_canonical_state_created": competing,
                "late_state_rewrite_allowed": rewrite_allowed,
                "late_evidence_disposition": forced_report.get(
                    "late_evidence_disposition"
                ),
            }
        )

    requested_action_rows: list[dict[str, Any]] = []
    for expected in required_actions.get("actions") or []:
        label = str(expected.get("hand") or "")
        signature = (
            str(expected.get("street") or ""),
            None,
            str(expected.get("actor") or ""),
            str(expected.get("action") or ""),
            int(expected.get("incremental_amount") or 0),
            None,
        )
        matches = [
            row
            for row in primary_by_hand.get(label, [])
            if row[0] == signature[0]
            and row[2] == signature[2]
            and row[3] == signature[3]
            and row[4] == signature[4]
        ]
        requested_action_rows.append(
            {
                "hand": label,
                "street": signature[0],
                "actor": signature[2],
                "action": signature[3],
                "incremental_amount": signature[4],
                "match_count": len(matches),
                "classification": "PRESERVED" if len(matches) == 1 else "LOST_OR_DUPLICATED",
            }
        )

    primary_exact = primary_before == primary_after
    primary_counts = Counter(primary_after)
    primary_duplicate_excess = sum(count - 1 for count in primary_counts.values() if count > 1)
    all_eleven_preserved = all(
        row["classification"] == "PRESERVED" for row in requested_action_rows
    )
    current_fixpoint_progress = sum(
        int(value or 0)
        for hand in hands
        for value in dict(
            ((hand.get("primary_betting_report") or {}).get("reconstruction_fixpoint_summary") or {}).get(
                "derived_by_iteration"
            )
            or {}
        ).values()
    )
    derived_metrics = _derived_preservation_metrics(
        hands=hands,
        historical_derived_artifact=historical_derived_artifact,
        stage4_completion_audit=stage4_completion_audit,
        current_fixpoint_progress=current_fixpoint_progress,
    )
    rules_delta_explained = bool(
        not added_rules_events
        and removed_rules_events
        and all(
            row["classification"]
            in {
                "REMOVED_SYNTHETIC_PERSONAL_ANTE",
                "REMOVED_CONFLICTING_DUPLICATE_PERSONAL_ANTE",
                "REMOVED_UNRESOLVED_CONFLICTING_PERSONAL_ANTE",
                "REMOVED_EXACT_DUPLICATE_PERSONAL_ANTE",
            }
            for row in removed_rules_events
        )
        and len(removed_rules_events)
        == int(
            (stage4_rules.get("final_stage4_1_control") or {}).get("legal") or 0
        )
        - rules_counts["LEGAL"]
    )

    parity_summary = {
        "schema_version": "stage5-start-state-parity-audit.v1",
        "parity_mode": "ARTIFACT_ONLY_PARITY",
        "fresh_reassembly_parity": {
            "status": "NOT_EVALUATED",
            "reason": "saved assembled hands were reprocessed without rebuilding from cached frame observations",
        },
        "input_identity": input_identity,
        "hands": len(hands),
        "consumer_contract": [
            "PRIMARY BettingRound initialized from canonical pre-forced stacks and forced bets exactly once",
            "Ledger projects canonical forced-bet IDs",
            "Math exposes the canonical fingerprint and start projection",
            "Rules exposes the canonical fingerprint and start projection",
            "late inference is diagnostic-only after lock",
        ],
        "mismatch_count": len(parity_mismatches),
        "mismatches": parity_mismatches,
        "forced_stream_mismatch_hands": downstream_forced_mismatch,
        "primary_round_mismatch_hands": primary_round_mismatch,
        "double_subtraction_findings": double_subtraction,
        "late_rewrite_findings": late_rewrites,
        "final_record_mismatch_hands": final_record_mismatch,
        "mismatch_counts": {
            "stack_mismatches": sum(
                row.get("field") == "starting_stacks_pre_forced"
                for row in parity_mismatches
            ),
            "small_blind_mismatches": sum(
                row.get("field") == "small_blind" for row in parity_mismatches
            ),
            "big_blind_mismatches": sum(
                row.get("field") == "big_blind" for row in parity_mismatches
            ),
            "ante_mismatches": sum(
                row.get("field") == "ante" for row in parity_mismatches
            ),
            "active_player_mismatches": sum(
                row.get("field") == "active_players"
                for row in parity_mismatches
            ),
            "seat_player_mismatches": sum(
                row.get("field") == "seat_to_player"
                for row in parity_mismatches
            ),
            "position_mismatches": sum(
                row.get("field") == "positions" for row in parity_mismatches
            ),
            "forced_contribution_mismatches": downstream_forced_mismatch
            + primary_round_mismatch,
            "duplicate_forced_bets": duplicate_forced,
            "double_subtraction_cases": double_subtraction,
            "unattributed_ante_cases": unattributed_ante_hands,
            "unresolved_start_state_fields": canonical_unresolved,
            "unresolved_field_distribution": dict(
                sorted(unresolved_field_counts.items())
            ),
        },
        "gate_pass": not any(
            (
                parity_mismatches,
                downstream_forced_mismatch,
                primary_round_mismatch,
                double_subtraction,
                late_rewrites,
                final_record_mismatch,
            )
        ),
    }
    _dump(out_dir / "start-state-parity-audit.json", parity_summary)

    _dump(
        out_dir / "forced-bet-semantic-audit.json",
        {
            "schema_version": "stage5-forced-bet-semantic-audit.v1",
            "hands": len(hands),
            "rows": forced_rows,
            "duplicate_canonical_forced_bets": duplicate_forced,
            "downstream_mismatch_hands": downstream_forced_mismatch,
            "all_accepted_events_have_provenance": all(
                row["all_have_provenance"] for row in forced_rows
            ),
            "blind_ratio_policy": (
                "No 1:2 assumption. A missing blind is derived only from an explicit "
                "confirmed ratio; otherwise it remains unresolved."
            ),
            "gate_pass": duplicate_forced == 0
            and downstream_forced_mismatch == 0
            and all(row["all_have_provenance"] for row in forced_rows),
        },
    )
    _dump(
        out_dir / "ante-attribution-audit.json",
        {
            "schema_version": "stage5-ante-attribution-audit.v1",
            "hands": len(hands),
            "rows": ante_rows,
            "hands_with_unattributed_ante": unattributed_ante_hands,
            "fabricated_personal_ante_events": fabricated_ante_events,
            "identity_failures": sum(not row["identity_holds"] for row in ante_rows),
            "gate_pass": fabricated_ante_events == 0
            and all(row["identity_holds"] for row in ante_rows),
        },
    )
    _dump(
        out_dir / "regression-preservation.json",
        {
            "schema_version": "stage5-regression-preservation.v1",
            "input_identity": input_identity,
            "primary": {
                "baseline": len(primary_before),
                "final": len(primary_after),
                "ordered_semantic_stream_exact_match": primary_exact,
                "accepted_events_lost": max(0, len(primary_before) - len(primary_after)),
                "known_to_unknown": known_to_unknown,
                "duplicate_excess": primary_duplicate_excess,
            },
            "blockers": {
                "baseline_stage4": 26,
                "final": blocker_count,
                "exact_match": blocker_count == 26,
            },
            "derived_actions": derived_metrics,
            "mandatory_11_actions": {
                "rows": requested_action_rows,
                "preserved": sum(
                    row["classification"] == "PRESERVED"
                    for row in requested_action_rows
                ),
                "lost_or_duplicated": sum(
                    row["classification"] != "PRESERVED"
                    for row in requested_action_rows
                ),
                "gate_pass": all_eleven_preserved,
            },
            "rules": {
                "baseline_stage4": deepcopy(
                    stage4_rules.get("final_stage4_1_control") or {}
                ),
                "stage5": {
                    "legal": rules_counts["LEGAL"],
                    "illegal": rules_counts["ILLEGAL"],
                    "unresolved": rules_counts["UNRESOLVED"],
                    "reason_codes": dict(sorted(rules_reason_codes.items())),
                },
                "removed_events": removed_rules_events,
                "added_events": added_rules_events,
                "legal_count_delta": rules_counts["LEGAL"]
                - int(
                    (stage4_rules.get("final_stage4_1_control") or {}).get(
                        "legal"
                    )
                    or 0
                ),
                "legal_count_delta_explained_by_removed_synthetic_personal_ante": rules_delta_explained,
                "no_illegal_or_unresolved": rules_counts["ILLEGAL"] == 0
                and rules_counts["UNRESOLVED"] == 0,
            },
            "chip_conservation": {
                "checkable_failures": len(chip_conservation_failures),
                "rows": chip_conservation_failures,
            },
            "cross_street_source_mismatches": {
                "baseline": cross_street_before,
                "final": cross_street_after,
                "new_leakage": max(0, cross_street_after - cross_street_before),
            },
            "gate_pass": primary_exact
            and len(primary_before) == 178
            and blocker_count == 26
            and bool(derived_metrics["preservation_gate_pass"])
            and all_eleven_preserved
            and known_to_unknown == 0
            and rules_counts["ILLEGAL"] == 0
            and rules_counts["UNRESOLVED"] == 0
            and rules_delta_explained
            and not chip_conservation_failures
            and cross_street_after == cross_street_before,
        },
    )

    (out_dir / "consumer-parity.md").write_text(
        "# Stage 5 consumer parity\n\n"
        + _markdown_table(
            [
                ("Consumer", "Canonical input", "Corpus result"),
                ("PRIMARY / BettingRound", "pre-forced stacks + one forced stream", f"mismatches: {primary_round_mismatch}"),
                ("Ledger", "canonical forced IDs", f"mismatch hands: {downstream_forced_mismatch}"),
                ("Math", "fingerprint + full start projection", f"field mismatches: {sum(row['consumer'] == 'Math' for row in parity_mismatches)}"),
                ("Rules", "fingerprint + full start projection", f"field mismatches: {sum(row['consumer'] == 'Rules' for row in parity_mismatches)}"),
                ("Late inference", "diagnostic-only locked state", f"rewrite findings: {late_rewrites}"),
                ("Final hand record", "locked canonical final projection", f"mismatch hands: {final_record_mismatch}"),
            ]
        )
        + "\n\nThe audit reprocessed the saved 38 assembled hands only. It did not open video, decode frames, run OCR, call an API, or execute a cached replay.\n",
        encoding="utf-8",
    )
    (out_dir / "late-inference-audit.md").write_text(
        "# Late inference audit\n\n"
        f"Locked hands checked: {len(late_rows)}. Silent rewrites or competing canonical states: {late_rewrites}.\n\n"
        "After the canonical fingerprint is locked, inference runs with `diagnostic_only=True`. New evidence can only be recorded as a contradiction with `rebuild_required`; it cannot mutate the authoritative start in place.\n\n"
        + _markdown_table(
            [
                ("Hand", "Fingerprint unchanged", "Diagnostic only", "Competing state", "Rewrite allowed"),
                *[
                    (
                        row["hand"],
                        row["canonical_fingerprint_unchanged"],
                        row["diagnostic_only"],
                        row["competing_canonical_state_created"],
                        row["late_state_rewrite_allowed"],
                    )
                    for row in late_rows
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "stack-semantics-audit.md").write_text(
        "# Stack semantics audit\n\n"
        f"Seat rows checked: {len(stack_rows)}. Double-subtraction findings: {double_subtraction}. Canonical unresolved start fields retained: {canonical_unresolved}.\n\n"
        "`raw_observed_visual_stack`, `pre_forced_stack`, and `available_for_first_voluntary_action` are separate fields. The invariant is `available = pre_forced - canonical forced contribution` only when the pre-forced value is resolved; unknown visual timing remains explicit.\n\n"
        "Sitting-out occupants retain forced contributions but have `voluntary_responder=false`.\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "hands": len(hands),
                "primary": len(primary_after),
                "blockers": blocker_count,
                "derived": derived_metrics["total_derived"],
                "derived_fixpoint_progress": current_fixpoint_progress,
                "rules": dict(rules_counts),
                "parity_mismatches": len(parity_mismatches),
                "forced_mismatch_hands": downstream_forced_mismatch,
                "double_subtraction_findings": double_subtraction,
                "chip_conservation_failures": len(chip_conservation_failures),
                "late_rewrites": late_rewrites,
                "all_11_preserved": all_eleven_preserved,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

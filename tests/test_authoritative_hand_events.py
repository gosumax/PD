from __future__ import annotations

from copy import deepcopy
import json

from app.pipeline.hand_history_renderer import render_hand_history
from app.pipeline.complete_hand_record import enrich_complete_hand_records
from app.poker.authoritative_hand_events import (
    AUTHORITATIVE_SHADOW_FIELD,
    attach_authoritative_hand_events_shadow,
    project_authoritative_hand_events,
)
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.rules import validate_authoritative_hand


def _source(identity: str, frame: int) -> dict:
    return {
        "occurrence_id": identity,
        "event_index": frame,
        "source_frame_index": frame,
        "raw_line": f"source {identity}",
    }


def _forced(
    event_type: str,
    actor: str,
    seat: int,
    amount: int,
    *,
    identity: str,
    inferred: bool = False,
) -> dict:
    return {
        "event_type": event_type,
        "actor": actor,
        "actor_seat": seat,
        "actor_resolved": True,
        "amount": amount,
        "inferred": inferred,
        "source": _source(identity, seat),
    }


def _primary(
    event_id: str,
    *,
    actor: str = "A",
    seat: int = 1,
    semantic_action: str = "FOLD",
    event_type: str = "folds",
    status: str = "SUPPORTED",
    provenance_status: str = "DIRECT_OBSERVATION",
    frame: int = 20,
    incremental_amount: int = 0,
    total_street_contribution: int = 0,
    raise_to: int | None = None,
) -> dict:
    return {
        "primary": True,
        "primary_event_id": event_id,
        "primary_path_status": (
            "PRIMARY_DERIVED_CONSEQUENCE"
            if status == "DERIVED"
            else "PRIMARY_ACCEPTED"
        ),
        "provenance_status": provenance_status,
        "derivation_category": (
            "DERIVED_REQUIRED_RESPONSE" if status == "DERIVED" else "DIRECT_SOURCE_ACTION"
        ),
        "street": "preflop",
        "event_type": event_type,
        "semantic_action": semantic_action,
        "actor": actor,
        "actor_seat": seat,
        "expected_actor": actor,
        "expected_actor_seat": seat,
        "source_frame_index": frame,
        "merge_frame_pos": frame,
        "incremental_amount": incremental_amount,
        "total_street_contribution": total_street_contribution,
        "raise_to": raise_to,
        "status": status,
        "poker_math": {"status": "SUPPORTED"},
    }


def _hand(*, primary: list[dict] | None = None) -> dict:
    return {
        "hand_id": "hand-1",
        "authoritative_epoch_id": "epoch-1",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1000, "B": 1000},
        "button_seat": 2,
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            _forced("posts_small_blind", "B", 2, 50, identity="sb"),
            _forced("posts_big_blind", "A", 1, 100, identity="bb"),
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "primary_betting_events": list(primary or []),
        "uncalled_bet_returned_events": [],
        "winner_events": [],
        "showdown_events": [],
        "actions_by_street": {
            "preflop": [],
            "flop": [],
            "turn": [],
            "river": [],
        },
        "settlement": {"payouts": [], "uncalled_returns": []},
        "primary_betting_report": {
            "mandatory_missing_action_slots": [],
            "betting_round_completion_audit": {},
        },
        "hand_end": {"status": "HAND_END_PARTIAL"},
    }


def _events(projection: dict, category: str) -> list[dict]:
    return [row for row in projection["events"] if row["category"] == category]


def test_projection_includes_normalized_forced_bets_with_provenance() -> None:
    projection = project_authoritative_hand_events(_hand())

    forced = _events(projection, "FORCED_BET")
    assert [row["action"] for row in forced] == ["SMALL_BLIND", "BIG_BLIND"]
    assert all(row["provenance"] == "FORCED_BET_OBSERVED" for row in forced)


def test_accepted_primary_event_is_included_once_and_keeps_direct_provenance() -> None:
    hand = _hand(primary=[_primary("primary:one")])

    primary = _events(project_authoritative_hand_events(hand), "BETTING_ACTION")

    assert len(primary) == 1
    assert primary[0]["logical_event_id"] == "primary:one"
    assert primary[0]["provenance"] == "PRIMARY_DIRECT"


def test_rejected_contradicted_and_unresolved_primary_events_are_excluded() -> None:
    rejected = _primary("primary:rejected", status="CONTRADICTED")
    rejected["poker_math"] = {"status": "CONTRADICTED"}
    unresolved = _primary("primary:unresolved", status="UNRESOLVED")
    hand = _hand(primary=[rejected, unresolved])

    projection = project_authoritative_hand_events(hand)

    assert _events(projection, "BETTING_ACTION") == []
    assert {row["source_logical_event_id"] for row in projection["exclusions"]} == {
        "primary:rejected",
        "primary:unresolved",
    }


def test_accepted_derived_action_retains_derived_provenance() -> None:
    event = _primary(
        "primary:derived",
        status="DERIVED",
        provenance_status="DERIVED_MULTI_EVIDENCE",
    )

    primary = _events(
        project_authoritative_hand_events(_hand(primary=[event])),
        "BETTING_ACTION",
    )

    assert primary[0]["provenance"] == "PRIMARY_DERIVED"


def test_accepted_primary_without_provenance_evidence_remains_unknown() -> None:
    event = _primary("primary:unknown-provenance")
    event.pop("provenance_status")
    event.pop("derivation_category")

    primary = _events(
        project_authoritative_hand_events(_hand(primary=[event])),
        "BETTING_ACTION",
    )

    assert len(primary) == 1
    assert primary[0]["status"] == "SUPPORTED"
    assert primary[0]["provenance"] == "PRIMARY_UNKNOWN"


def test_forced_shadow_uses_canonical_seat_and_preserves_conflicting_raw_seat() -> None:
    hand = _hand()
    hand["seat_map"] = {2: "B", 6: "A"}
    forced = _forced(
        "posts_big_blind",
        "A",
        5,
        100,
        identity="forced-conflicting-seat",
    )
    forced["source"].pop("occurrence_id")
    hand["forced_bets"] = [forced]

    event = _events(project_authoritative_hand_events(hand), "FORCED_BET")[0]

    assert event["actor"] == "A"
    assert event["seat"] == 6
    assert event["source_reference"]["logical_identity"].endswith("|seat:6")
    assert event["source_reference"]["canonical_actor"] == "A"
    assert event["source_reference"]["canonical_actor_seat"] == 6
    assert event["source_reference"]["raw_actor"] == "A"
    assert event["source_reference"]["raw_actor_seat"] == 5
    assert event["event_id"].startswith("forced:logical:")


def test_forced_shadow_does_not_fabricate_unknown_identity() -> None:
    hand = _hand()
    hand["forced_bets"] = [
        {
            "event_type": "posts_big_blind",
            "actor": None,
            "actor_seat": None,
            "actor_resolved": False,
            "amount": 100,
            "source": _source("unbound-forced", 8),
        }
    ]

    projection = project_authoritative_hand_events(hand)

    assert _events(projection, "FORCED_BET") == []
    exclusion = next(
        row for row in projection["exclusions"]
        if row["source_stream"] == "forced_bets"
    )
    assert exclusion["actor"] is None
    assert exclusion["seat"] is None
    assert exclusion["reason_for_exclusion"] == "NON_AUTHORITATIVE_UNBOUND_OBSERVATION"


def test_legacy_only_betting_action_is_never_used_as_fallback() -> None:
    hand = _hand()
    legacy = {
        "event_type": "calls",
        "actor": "B",
        "actor_seat": 2,
        "amount": 50,
        "street": "preflop",
        "source": _source("legacy-call", 30),
    }
    hand["preflop_events"] = [legacy]
    hand["hh_like_canonical_order"] = [{"section": "preflop_action", "event": legacy}]

    projection = project_authoritative_hand_events(hand)

    assert _events(projection, "BETTING_ACTION") == []
    assert projection["policy"]["legacy_betting_fallback"] is False


def test_supported_uncalled_return_is_included() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    hand["uncalled_bet_returned_events"] = [
        {
            "event_type": "uncalled_bet_returned",
            "actor": "A",
            "actor_seat": 1,
            "amount": 50,
            "street": "preflop",
            "source": _source("return-1", 40),
        }
    ]

    returns = _events(project_authoritative_hand_events(hand), "UNCALLED_RETURN")

    assert len(returns) == 1
    assert returns[0]["action"] == "UNCALLED_RETURN"
    assert returns[0]["provenance"] == "UNCALLED_RETURN_SUPPORTED"


def test_rejected_settlement_is_not_promoted() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    hand["winner_events"] = [
        {
            "event_type": "collected_main_pot",
            "actor": "A",
            "actor_seat": 1,
            "amount": 10_000,
            "street": "preflop",
            "source": _source("payout-1", 50),
        }
    ]

    projection = project_authoritative_hand_events(hand)

    assert _events(projection, "SETTLEMENT") == []
    assert any(
        row["source_stream"] == "settlement_projection"
        and row["reason_for_exclusion"].startswith("REJECTED_")
        for row in projection["exclusions"]
    )


def test_duplicate_primary_logical_id_cannot_duplicate_canonical_event() -> None:
    duplicated = _primary("primary:same")
    projection = project_authoritative_hand_events(
        _hand(primary=[duplicated, deepcopy(duplicated)])
    )

    assert len(_events(projection, "BETTING_ACTION")) == 1
    assert any(
        row["reason_for_exclusion"] == "ALREADY_APPLIED"
        for row in projection["exclusions"]
    )


def test_validated_street_transition_is_included_but_unvalidated_is_not() -> None:
    next_street_action = _primary(
        "primary:flop-fold",
        actor="B",
        seat=2,
        frame=91,
    )
    next_street_action["street"] = "flop"
    hand = _hand(primary=[next_street_action])
    hand["primary_betting_report"]["betting_round_completion_audit"] = {
        "preflop": {
            "canonical_transition_validated": True,
            "canonical_street_transition": "flop",
        },
        "flop": {
            "canonical_transition_validated": False,
            "canonical_street_transition": "turn",
        },
    }

    transitions = _events(
        project_authoritative_hand_events(hand), "STREET_TRANSITION"
    )

    assert [(row["street"], row["action"]) for row in transitions] == [
        ("flop", "STREET_FLOP")
    ]
    assert transitions[0]["source_frame_index"] is None
    assert transitions[0]["source_reference"] == {
        "occurrence_id": None,
        "source_frame_index": None,
        "event_index": None,
        "timestamp": None,
    }


def test_projection_order_and_fingerprint_are_deterministic() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    first = project_authoritative_hand_events(hand)
    second = project_authoritative_hand_events(deepcopy(hand))

    assert [row["event_id"] for row in first["events"]] == [
        row["event_id"] for row in second["events"]
    ]
    assert first["fingerprint_sha256"] == second["fingerprint_sha256"]


def test_same_input_produces_byte_equivalent_projection() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    first = project_authoritative_hand_events(hand)
    second = project_authoritative_hand_events(deepcopy(hand))

    assert json.dumps(first, ensure_ascii=False, sort_keys=True) == json.dumps(
        second, ensure_ascii=False, sort_keys=True
    )


def test_projection_and_attachment_do_not_mutate_source_streams() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    before = deepcopy(hand)

    project_authoritative_hand_events(hand)
    assert hand == before

    attach_authoritative_hand_events_shadow(hand)
    shadow = hand.pop(AUTHORITATIVE_SHADOW_FIELD)
    assert hand == before
    assert shadow["mode"] == "SHADOW_COMPARE_ONLY"


def test_shadow_attachment_leaves_renderer_output_unchanged() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    before = render_hand_history(hand)

    attach_authoritative_hand_events_shadow(hand)

    assert render_hand_history(hand) == before


def test_shadow_attachment_leaves_ledger_output_unchanged() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    before = project_primary_ledger_events(hand)

    attach_authoritative_hand_events_shadow(hand)

    assert project_primary_ledger_events(hand) == before


def test_shadow_attachment_leaves_rules_events_and_verdict_unchanged() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    before = validate_authoritative_hand(hand)

    attach_authoritative_hand_events_shadow(hand)
    after = validate_authoritative_hand(hand)

    assert after["events"] == before["events"]
    assert after["hand_rules_status"] == before["hand_rules_status"]


def test_shadow_attachment_leaves_completion_inputs_unchanged() -> None:
    hand = _hand(primary=[_primary("primary:fold", actor="B", seat=2)])
    completion_before = {
        "hand_end": deepcopy(hand["hand_end"]),
        "mandatory_missing_action_slots": deepcopy(
            hand["primary_betting_report"]["mandatory_missing_action_slots"]
        ),
        "actions_by_street": deepcopy(hand["actions_by_street"]),
    }

    attach_authoritative_hand_events_shadow(hand)

    assert hand["hand_end"] == completion_before["hand_end"]
    assert (
        hand["primary_betting_report"]["mandatory_missing_action_slots"]
        == completion_before["mandatory_missing_action_slots"]
    )
    assert hand["actions_by_street"] == completion_before["actions_by_street"]


def test_complete_hand_enrichment_attaches_shadow_projection_to_each_hand() -> None:
    hands = [
        _hand(primary=[_primary("primary:first", actor="B", seat=2)]),
        {**_hand(primary=[]), "hand_id": "hand-2", "authoritative_epoch_id": "epoch-2"},
    ]

    enrich_complete_hand_records(hands, [])

    assert all(AUTHORITATIVE_SHADOW_FIELD in hand for hand in hands)
    assert all(
        hand[AUTHORITATIVE_SHADOW_FIELD]["mode"] == "SHADOW_COMPARE_ONLY"
        for hand in hands
    )

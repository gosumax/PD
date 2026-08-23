"""Authoritative HandEpoch membership contracts for production hand assembly."""

from __future__ import annotations

from typing import Any

import pytest

from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler
from app.poker.rules.adapter import validate_authoritative_hand


SEAT_MAP = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F", 7: "G", 8: "H"}


def event(
    index: int,
    event_type: str,
    actor: str | None = None,
    amount: int | None = None,
    *,
    epoch: str | None = "epoch-A",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_type": event_type,
        "street": "preflop",
        "raw_line": f"{actor or 'system'} {event_type} {amount or ''}",
        "normalized_line": f"{actor or 'system'} {event_type} {amount or ''}",
        "_source_frame_index": index,
    }
    if actor:
        row["nick_resolved"] = actor
    if amount is not None:
        row["amount"] = amount
    if epoch is not None:
        row["authoritative_epoch_id"] = epoch
        row["authoritative_epoch_start_frame"] = 0 if epoch == "epoch-A" else 30
        row["authoritative_epoch_end_frame"] = 30 if epoch == "epoch-A" else None
    return row


def assemble(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return HandAssembler().assemble(rows, seat_map=SEAT_MAP, starting_stacks={p: 100_000 for p in SEAT_MAP.values()})


def actions(hand: dict[str, Any]) -> list[tuple[str, str, int | None]]:
    return [
        (str(row.get("actor")), str(row.get("event_type")), row.get("amount"))
        for row in hand.get("preflop_events") or []
        if not row.get("inferred")
    ]


@pytest.mark.parametrize(
    "replay_rows",
    [
        [event(20, "posts_small_blind", "E", 1250), event(20, "posts_big_blind", "F", 2500), event(20, "posts_ante", "A", 300)],
        [event(20, "posts_ante", "A", 300), event(20, "posts_ante", "B", 300), event(20, "posts_small_blind", "E", 1250), event(20, "posts_big_blind", "F", 2500)],
        [event(26, "posts_ante", "A", 300), event(26, "posts_small_blind", "E", 1250), event(26, "posts_big_blind", "F", 2500)],
    ],
    ids=["multiple-forced-blocks", "old-implicit-20", "old-implicit-26"],
)
def test_same_epoch_forced_replays_never_open_second_hand(replay_rows: list[dict[str, Any]]) -> None:
    result = assemble([
        event(0, "posts_ante", "A", 300),
        event(1, "posts_small_blind", "E", 1250),
        event(2, "posts_big_blind", "F", 2500),
        event(3, "folds", "G"),
        *replay_rows,
        event(27, "folds", "A"),
    ])
    assert len(result["hands"]) == 1
    assert result["hands"][0]["authoritative_epoch_id"] == "epoch-A"
    counters = result["report"]["epoch_authoritative_assembly"]
    assert counters["implicit_new_hand_suppressed_same_epoch"] >= 1


def test_actions_survive_replayed_blind_block() -> None:
    result = assemble([
        event(0, "posts_small_blind", "E", 1250),
        event(1, "posts_big_blind", "F", 2500),
        event(2, "folds", "G"),
        event(3, "raises_to", "H", 7500),
        event(20, "posts_small_blind", "E", 1250),
        event(20, "posts_big_blind", "F", 2500),
        event(21, "folds", "A"),
        event(22, "folds", "B"),
    ])
    observed = actions(result["hands"][0])
    assert [(actor, kind) for actor, kind, _ in observed] == [
        ("G", "folds"), ("H", "raises_to"), ("A", "folds"), ("B", "folds")
    ]


def test_real_epoch_transition_creates_exactly_two_hands() -> None:
    result = assemble([
        event(0, "posts_small_blind", "E", 1250),
        event(1, "posts_big_blind", "F", 2500),
        event(29, "folds", "G"),
        event(30, "posts_small_blind", "F", 1250, epoch="epoch-B"),
        event(31, "posts_big_blind", "G", 2500, epoch="epoch-B"),
    ])
    assert [hand["authoritative_epoch_id"] for hand in result["hands"]] == ["epoch-A", "epoch-B"]
    assert result["report"]["epoch_authoritative_assembly"]["canonical_hands_created_from_epoch_transition"] == 1


def test_membership_boundary_is_half_open() -> None:
    epochs = [
        {"epoch_id": "epoch-A", "start_boundary": {"absolute_frame_index": 0}, "end_boundary": {"absolute_frame_index": 300}},
        {"epoch_id": "epoch-B", "start_boundary": {"absolute_frame_index": 300}, "end_boundary": None},
    ]
    rows = HandAggregator()._assign_authoritative_epoch_membership(
        [event(299, "folds", "A", epoch=None), event(300, "folds", "B", epoch=None)],
        authoritative_epochs=epochs,
    )
    assert [row["authoritative_epoch_id"] for row in rows] == ["epoch-A", "epoch-B"]


@pytest.mark.parametrize("variant", ["ibra0Sru", "ibraO5ru", "ibra05ru"])
def test_ocr_nick_variant_same_epoch_does_not_split(variant: str) -> None:
    rows = [event(0, "posts_small_blind", "E", 1250), event(1, "posts_big_blind", "F", 2500)]
    replay = event(20, "posts_big_blind", None, 2500)
    replay["nick_raw"] = variant
    result = assemble([*rows, replay, event(21, "folds", "A")])
    assert len(result["hands"]) == 1


def test_blind_amount_variant_same_epoch_does_not_split() -> None:
    result = assemble([
        event(0, "posts_small_blind", "E", 1250), event(1, "posts_big_blind", "F", 2500),
        event(20, "posts_small_blind", "E", 250), event(21, "folds", "A"),
    ])
    assert len(result["hands"]) == 1


def test_bb_only_replay_same_epoch_does_not_split() -> None:
    result = assemble([
        event(0, "posts_ante", "A", 300), event(1, "posts_big_blind", "F", 2500),
        event(20, "posts_big_blind", "F", 2500), event(21, "folds", "A"),
    ])
    assert len(result["hands"]) == 1


def test_legacy_mode_preserves_implicit_hand_behavior() -> None:
    result = assemble([
        event(0, "posts_small_blind", "E", 1250, epoch=None),
        event(1, "posts_big_blind", "F", 2500, epoch=None),
        event(2, "folds", "A", epoch=None),
        event(20, "posts_ante", "A", 300, epoch=None),
        event(20, "posts_ante", "B", 300, epoch=None),
        event(20, "posts_small_blind", "F", 1250, epoch=None),
        event(20, "posts_big_blind", "G", 2500, epoch=None),
    ])
    assert result["report"]["epoch_authoritative_assembly"]["epoch_authoritative_events"] == 0
    assert result["report"]["epoch_authoritative_assembly"]["legacy_implicit_hands_created"] >= 1


def test_one_epoch_one_hand_invariant_guard_is_exposed() -> None:
    result = assemble([
        event(0, "hand_start"), event(1, "posts_small_blind", "E", 1250),
        event(2, "posts_big_blind", "F", 2500), event(20, "hand_start"), event(21, "folds", "A"),
    ])
    report = result["report"]["epoch_authoritative_assembly"]
    assert len(result["hands"]) == 1
    assert report["invariant_one_epoch_max_one_hand"] is True
    assert report["implicit_new_hand_suppressed_same_epoch"] >= 2


def test_epoch_roster_freezes_api_identity_for_canonical_actors() -> None:
    rows = [
        event(0, "posts_small_blind", "ApiNick", 50),
        event(1, "posts_big_blind", "B", 100),
        event(2, "calls", "ApiNick", 100),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "LocalWrong", 2: "B"},
        starting_stacks={"LocalWrong": 1000, "B": 1000},
        epoch_production_values={
            "epoch-A": {
                "roster": {1: "ApiNick", 2: "B"},
                "initial_stacks": {1: 1234},
                "provenance": {1: {"effective": {"nickname_source": "OPENAI_HIGH_CONFIDENCE"}}},
            }
        },
    )
    hand = result["hands"][0]
    assert hand["seat_map"][1] == "ApiNick"
    assert hand["starting_stacks"]["ApiNick"] == 1234
    assert [row["actor"] for row in hand["preflop_events"] if not row.get("inferred")] == ["ApiNick"]
    assert hand["hand_start_snapshot_provenance"][1]["effective"]["nickname_source"] == "OPENAI_HIGH_CONFIDENCE"


def test_new_epoch_can_replace_same_seat_identity() -> None:
    rows = [
        event(0, "posts_small_blind", "First", 50),
        event(1, "posts_big_blind", "B", 100),
        event(30, "posts_small_blind", "Second", 50, epoch="epoch-B"),
        event(31, "posts_big_blind", "B", 100, epoch="epoch-B"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "LocalWrong", 2: "B"},
        starting_stacks={"LocalWrong": 1000, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "First", 2: "B"}},
            "epoch-B": {"roster": {1: "Second", 2: "B"}},
        },
    )
    assert [hand["seat_map"][1] for hand in result["hands"]] == ["First", "Second"]


def test_top_level_canonical_actor_projection_preserves_local_provenance() -> None:
    rows = [
        {
            "authoritative_epoch_id": "epoch-A",
            "nick_resolved": "LocalWrong",
            "event_type": "calls",
        }
    ]
    hands = [
        {
            "authoritative_epoch_id": "epoch-A",
            "preflop_events": [
                {"actor_seat": 1, "actor": "ApiNick", "source": {"event_index": 0}}
            ],
        }
    ]
    projected = HandAggregator._apply_frozen_epoch_actors(
        rows,
        hands,
        epoch_production_values={"epoch-A": {"roster": {1: "ApiNick"}}},
    )
    assert projected[0]["nick_resolved"] == "ApiNick"
    assert projected[0]["actor"] == "ApiNick"
    assert projected[0]["actor_seat"] == 1
    assert projected[0]["local_nick_resolved"] == "LocalWrong"
    assert projected[0]["event_type"] == "calls"


def test_dropped_canonical_event_uses_exact_snapshot_seat_alias_without_fuzzy_match() -> None:
    projected = HandAggregator._apply_frozen_epoch_actors(
        [{
            "authoritative_epoch_id": "epoch-A",
            "nick_resolved": "LocalWrong",
            "event_type": "posts_ante",
        }],
        [],
        epoch_production_values={
            "epoch-A": {
                "roster": {5: "ApiNick"},
                "provenance": {
                    5: {
                        "local": {"nickname": "LocalWrong"},
                        "api": {"nickname": "ApiNick"},
                        "effective": {"nickname": "ApiNick"},
                    }
                },
            }
        },
    )
    assert projected[0]["nick_resolved"] == "ApiNick"
    assert projected[0]["actor_seat"] == 5
    assert projected[0]["local_nick_resolved"] == "LocalWrong"


def test_rejected_preflop_action_is_removed_from_top_level_canonical_consumers() -> None:
    rows = [
        {"event_type": "folds", "authoritative_epoch_id": "epoch-A"},
        {"event_type": "calls", "authoritative_epoch_id": "epoch-A"},
        {"event_type": "street_flop", "authoritative_epoch_id": "epoch-A"},
    ]
    hands = [{
        "preflop_events": [{
            "event_type": "folds", "actor": "A", "actor_seat": 1,
            "evidence_strength": "CONFIRMED", "legality_status": "ACCEPTED",
            "legality_reason": "LEGALITY_ACCEPT_ACTION", "source": {"event_index": 0},
        }],
        "preflop_legality": {
            "diagnostics": [{
                "reason": "CONFLICT_CONFIRMED_ACTIONS",
                "status": "CONFLICT_SUPPRESSED",
                "original_event": {
                    "event_type": "calls", "actor": "A", "actor_seat": 1,
                    "inferred": False, "source": {"event_index": 1},
                },
            }]
        },
    }]
    projected = HandAggregator._apply_preflop_legality_decisions(rows, hands)
    assert [row["event_type"] for row in projected] == ["folds", "street_flop"]
    assert projected[0]["legality_status"] == "ACCEPTED"


def test_same_player_same_seat_carry_remains_available_across_epochs() -> None:
    rows = [
        event(0, "posts_small_blind", "A", 50),
        event(1, "posts_big_blind", "B", 100),
        event(30, "posts_small_blind", "A", 50, epoch="epoch-B"),
        event(31, "posts_big_blind", "B", 100, epoch="epoch-B"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {"roster": {1: "A", 2: "B"}},
        },
    )

    second = result["hands"][1]
    assert second["starting_stacks"] == {"A": 950, "B": 900}
    assert second["hand_start_stack_baseline"]["seats"][1][
        "carry_from_previous_hand"
    ] is True


def test_player_or_seat_change_blocks_cross_epoch_stack_carry() -> None:
    rows = [
        event(0, "posts_small_blind", "A", 50),
        event(1, "posts_big_blind", "B", 100),
        event(30, "posts_small_blind", "B", 50, epoch="epoch-B"),
        event(31, "posts_big_blind", "A", 100, epoch="epoch-B"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {"roster": {1: "B", 2: "A"}},
        },
    )

    assert result["hands"][1]["starting_stacks"] == {}


def test_authoritative_new_epoch_visual_stack_overrides_stale_carry() -> None:
    rows = [
        event(0, "posts_small_blind", "A", 50),
        event(1, "posts_big_blind", "B", 100),
        event(30, "posts_small_blind", "A", 50, epoch="epoch-B"),
        event(31, "posts_big_blind", "B", 100, epoch="epoch-B"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {
                "roster": {1: "A", 2: "B"},
                "initial_stacks": {1: 1500},
                "stack_baseline": {
                    "baseline_source_frame": 30,
                    "baseline_confirmation_frame": 30,
                    "seats": {
                        1: {
                            "seat_id": 1,
                            "nickname": "A",
                            "baseline_value": 1500,
                            "observed_visual_stack": 1500,
                            "baseline_source": "current_epoch_hand_start_snapshot",
                            "baseline_source_epoch": "epoch-B",
                            "carry_from_previous_hand": False,
                            "stack_changed_production": True,
                        }
                    },
                },
            },
        },
    )

    second = result["hands"][1]
    assert "A" not in second["starting_stacks"]
    assert second["canonical_hand_start_state"]["seats"][1][
        "raw_observed_visual_stack"
    ] == 1500
    assert second["canonical_hand_start_state"]["seats"][1][
        "pre_forced_stack"
    ] is None
    assert second["hand_start_stack_baseline"]["seats"][1][
        "carry_from_previous_hand"
    ] is False


def test_infeasible_carried_stack_is_quarantined_before_forced_bet_accounting() -> None:
    rows = [
        event(0, "posts_small_blind", "B", 50),
        event(1, "folds", "A"),
        event(30, "posts_ante", "A", 35, epoch="epoch-B"),
        event(31, "posts_big_blind", "B", 100, epoch="epoch-B"),
        event(60, "posts_small_blind", "B", 50, epoch="epoch-C"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 7, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {"roster": {1: "A", 2: "B"}},
            "epoch-C": {"roster": {1: "A", 2: "B"}},
        },
    )

    second = result["hands"][1]
    row = second["hand_start_stack_baseline"]["seats"][1]
    assert "A" not in second["starting_stacks"]
    assert row["baseline_value"] is None
    assert row["candidate_baseline_value"] == 7
    assert row["quarantine_reason"] == "carried_stack_below_observed_forced_contribution"
    assert row["forced_contribution_required"] == 35
    assert "A" not in result["hands"][2]["starting_stacks"]


def test_real_partial_forced_all_in_remains_a_compatible_carry() -> None:
    rows = [
        event(0, "posts_small_blind", "B", 50),
        event(1, "folds", "A"),
        event(30, "posts_ante", "A", 20, epoch="epoch-B"),
        event(31, "posts_big_blind", "B", 100, epoch="epoch-B"),
    ]
    result = HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 20, "B": 1000},
        epoch_production_values={
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {"roster": {1: "A", 2: "B"}},
        },
    )

    second = result["hands"][1]
    assert second["starting_stacks"]["A"] == 20
    assert second["stack_state"]["current_stacks"]["A"] == 0
    assert not second["hand_start_stack_baseline"]["seats"][1].get(
        "quarantine_reason"
    )
    ante = next(
        row
        for row in validate_authoritative_hand(second)["events"]
        if row.get("actor") == "A" and row.get("action") == "ANTE"
    )
    assert ante["event_rules_status"] == "RULES_LEGAL"
    assert "A" in ante["all_in_after"]


@pytest.mark.parametrize("stack", [35, 36, 1_000_007])
def test_compatible_arbitrary_carried_values_are_not_thresholded(stack: int) -> None:
    rows = [
        event(0, "posts_ante", "B", 1),
        event(1, "folds", "A"),
        event(30, "posts_ante", "A", 35, epoch="epoch-B"),
    ]
    kwargs = {
        "seat_map": {1: "A", 2: "B"},
        "starting_stacks": {"A": stack, "B": 1000},
        "epoch_production_values": {
            "epoch-A": {"roster": {1: "A", 2: "B"}},
            "epoch-B": {"roster": {1: "A", 2: "B"}},
        },
    }

    first = HandAssembler().assemble(rows, **kwargs)
    second = HandAssembler().assemble(rows, **kwargs)

    assert first["hands"][1]["starting_stacks"]["A"] == stack
    assert second["hands"][1]["starting_stacks"]["A"] == stack


def test_post_forced_bet_visual_baseline_is_normalized_exactly_once() -> None:
    assembler = HandAssembler()
    hand = {
        "authoritative_epoch_start_frame": 10,
        "starting_stacks": {"A": 900, "B": 800},
        "seat_map": {1: "A", 2: "B"},
        "forced_bets": [
            {"event_type": "posts_small_blind", "actor": "A", "amount": 100},
            {"event_type": "posts_big_blind", "actor": "B", "amount": 200},
        ],
        "starting_stack_normalization": {"displayed_ante_pool": 0},
        "table_anchor_signals": {
            "by_merge_frame_pos": {
                1: {
                    "source_frame_index": 10,
                    "pot_top_observed_chips": 300,
                    "pot_top_status": "VISIBLE",
                }
            }
        },
        "hand_start_stack_baseline": {
            "baseline_confirmation_frame": 10,
            "seats": {
                1: {
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "observed_visual_stack": 900,
                },
                2: {
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "observed_visual_stack": 800,
                },
            },
        },
        "_internal": {"stack_ledger": {"A": 800, "B": 600}},
    }

    assembler._reconcile_hand_start_stack_baseline(hand)
    assembler._reconcile_hand_start_stack_baseline(hand)

    assert hand["starting_stacks"] == {"A": 1000, "B": 1000}
    assert hand["_internal"]["stack_ledger"] == {"A": 900, "B": 800}
    assert hand["hand_start_stack_baseline"]["forced_bets_already_reflected"] is True

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from app.inference.table_anchors import extract_table_anchor_stream
from app.models.frame_record import FrameResult, SeatInfo
from app.pipeline.hand_assembler import HandAssembler
from scripts import run_hand_epoch_smoke as smoke_runner
from scripts.build_fresh_reassembly_parity import (
    build_fresh_reassembly_parity_report,
)
from scripts.build_stage5_start_state_audit import (
    _derived_preservation_metrics,
)
from app.poker.forced_blinds import (
    BlindObservation,
    pokerdom_mtt_blind_validation_config,
    resolve_forced_blinds,
)


def _event(
    index: int,
    event_type: str,
    *,
    actor: str | None = None,
    amount: int | None = None,
    hand_id: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_type": event_type,
        "line_hash": f"stage6-{index}-{event_type}",
        "line_index": index,
        "street": "preflop",
        "_merge_frame_pos": index,
        "_source_frame_index": index,
    }
    if actor is not None:
        row["nick_resolved"] = actor
    if amount is not None:
        row["amount"] = amount
    if hand_id is not None:
        row["hand_id"] = hand_id
    return row


def _trusted_blind(
    index: int,
    event_type: str,
    actor: str,
    amount: int,
) -> dict[str, Any]:
    row = _event(index, event_type, actor=actor, amount=amount)
    row.update(
        {
            "raw_line": f"{actor} {event_type} {amount}",
            "parse_confidence": 0.99,
        }
    )
    return row


def _level(index: int, small: int, big: int) -> dict[str, Any]:
    row = _event(index, "blinds_set")
    row.update(
        {
            "blind_small": small,
            "blind_big": big,
            "raw_line": f"Tournament blinds {small}/{big}",
            "parse_confidence": 0.99,
            "blind_level_trusted": True,
            "independent_evidence": True,
        }
    )
    return row


def _assemble(
    events: list[dict[str, Any]],
    *,
    seat_map: dict[int, str] | None = None,
    starting_stacks: dict[str, int] | None = None,
    table_anchor_stream: dict[str, Any] | None = None,
    epoch_production_values: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return HandAssembler().assemble(
        events,
        seat_map=seat_map or {1: "A", 2: "B", 3: "C"},
        starting_stacks=starting_stacks or {},
        room="PokerDom",
        table_anchor_stream=table_anchor_stream,
        epoch_production_values=epoch_production_values,
    )["hands"]


def _cached_anchor_stream(
    tmp_path: Path,
    *,
    role: str,
    actor: str,
    seat: int,
    amount: int,
) -> tuple[list[FrameResult], dict[str, Any]]:
    event_type = f"posts_{'small' if role == 'sb' else 'big'}_blind"
    rows: list[dict[str, Any]] = []
    for ordinal, frame_index in enumerate((100, 120, 140, 160), start=1):
        seats = [
            SeatInfo(
                seat_no=current_seat,
                nick=current_actor,
                seat_active=True,
                in_hand=True,
                stack_chips=10_000,
                stack_trusted=True,
                sizing_chips=amount if current_seat == seat else None,
            )
            for current_seat, current_actor in {1: "A", 2: "B", 3: "C"}.items()
        ]
        frame = FrameResult(
            parser_meta={"frame_index": frame_index},
            stage={"stage_code": "preflop", "stage_confidence": 0.99},
            table_context={
                "street": "preflop",
                "physical_board_street": "preflop",
                "seat_map": {1: "A", 2: "B", 3: "C"},
                "chat_events": [
                    {
                        "event_type": event_type,
                        "nick_resolved": actor,
                        "amount": amount,
                        "raw_line": f"{actor} posts {role.upper()} {amount}",
                        "parse_confidence": 0.99,
                    }
                ],
            },
            seats=seats,
        )
        rows.append(
            {
                "sample_ordinal": ordinal,
                "source_frame_index": frame_index,
                "source_timestamp_sec": frame_index / 20.0,
                "frame_result": frame.model_dump(mode="json"),
            }
        )
    path = tmp_path / f"cached-{role}.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    loaded = smoke_runner._load_cached_frame_results(path)
    return loaded, extract_table_anchor_stream(loaded, inference_roi_path=None)


def _one_blind_from_cached_anchor(
    tmp_path: Path, *, role: str, actor: str, seat: int, amount: int
) -> dict[str, Any]:
    loaded, anchors = _cached_anchor_stream(
        tmp_path,
        role=role,
        actor=actor,
        seat=seat,
        amount=amount,
    )
    assert loaded[0].table_context.chat_events[0]["amount"] == amount
    assert anchors["summary"][f"frames_with_{role}_anchor"] == 4
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id=f"cached-{role}"),
            _event(3, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
        table_anchor_stream=anchors,
    )[0]
    return hand


def test_stage6_cached_adapter_preserves_trusted_small_blind_to_canonical(
    tmp_path: Path,
) -> None:
    hand = _one_blind_from_cached_anchor(
        tmp_path, role="sb", actor="A", seat=1, amount=3_500
    )
    canonical = hand["canonical_hand_start_state"]

    assert [(row["actor"], row["amount"]) for row in hand["forced_bets"]] == [
        ("A", 3_500)
    ]
    assert canonical["small_blind"]["forced_contribution"] == 3_500
    assert canonical["small_blind"]["provenance"] == "TABLE_ANCHOR_DERIVED"


def test_stage6_cached_adapter_preserves_trusted_big_blind_to_canonical(
    tmp_path: Path,
) -> None:
    hand = _one_blind_from_cached_anchor(
        tmp_path, role="bb", actor="B", seat=2, amount=7_000
    )
    canonical = hand["canonical_hand_start_state"]

    assert [(row["actor"], row["amount"]) for row in hand["forced_bets"]] == [
        ("B", 7_000)
    ]
    assert canonical["big_blind"]["forced_contribution"] == 7_000
    assert canonical["big_blind"]["provenance"] == "TABLE_ANCHOR_DERIVED"


def _unknown_stack_hand(*, unknown: set[str]) -> dict[str, Any]:
    stacks = {
        actor: 10_000
        for actor in ("A", "B", "C")
        if actor not in unknown
    }
    return _assemble(
        [
            _event(0, "hand_start", hand_id="unknown-stack"),
            _level(1, 500, 1_000),
            _trusted_blind(2, "posts_small_blind", "B", 500),
            _trusted_blind(3, "posts_big_blind", "C", 1_000),
            _event(4, "hole_cards_dealt"),
        ],
        starting_stacks=stacks,
    )[0]


def test_stage6_unknown_stack_does_not_erase_known_small_blind() -> None:
    hand = _unknown_stack_hand(unknown={"B"})
    canonical = hand["canonical_hand_start_state"]
    state = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["available_stacks_post_forced"]["B"] is None
    assert state["players"]["B"]["stack_remaining"] is None
    assert state["players"]["B"]["street_contribution"] == 500


def test_stage6_unknown_stack_does_not_erase_known_big_blind() -> None:
    hand = _unknown_stack_hand(unknown={"C"})
    canonical = hand["canonical_hand_start_state"]
    state = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert canonical["big_blind"]["forced_contribution"] == 1_000
    assert canonical["available_stacks_post_forced"]["C"] is None
    assert state["players"]["C"]["stack_remaining"] is None
    assert state["players"]["C"]["street_contribution"] == 1_000


def test_stage6_two_unknown_blind_stacks_keep_full_preflop_target() -> None:
    hand = _unknown_stack_hand(unknown={"B", "C"})
    state = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert state["players"]["B"]["street_contribution"] == 500
    assert state["players"]["C"]["street_contribution"] == 1_000
    assert state["current_target"] == 1_000
    assert state["last_full_raise_size"] == 1_000


def test_stage6_short_all_in_blinds_preserve_level_and_actual_posts() -> None:
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="short-all-in"),
            _level(1, 500, 1_000),
            _trusted_blind(2, "posts_small_blind", "B", 300),
            _trusted_blind(3, "posts_big_blind", "C", 800),
            _event(4, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 10_000, "B": 300, "C": 800},
    )[0]
    canonical = hand["canonical_hand_start_state"]

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 300
    assert canonical["big_blind"]["level_amount"] == 1_000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["available_stacks_post_forced"]["B"] == 0
    assert canonical["available_stacks_post_forced"]["C"] == 0


def test_stage6_sitout_mandatory_post_semantics_are_preserved() -> None:
    hands = _assemble(
        [
            _event(0, "hand_start", hand_id="before-sitout"),
            _trusted_blind(1, "posts_small_blind", "A", 500),
            _trusted_blind(2, "posts_big_blind", "B", 1_000),
            _event(3, "player_sit_out", actor="B"),
            _event(4, "hand_start", hand_id="sitout-small-blind"),
            _trusted_blind(5, "posts_big_blind", "C", 1_000),
            _event(6, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
    )
    canonical = hands[1]["canonical_hand_start_state"]

    assert canonical["small_blind"]["actor"] == "B"
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["small_blind"]["provenance"] == (
        "MANDATORY_OCCUPIED_BLIND_AUTO_POST_DERIVED"
    )
    assert "B" in canonical["sitting_out_players"]


def _epoch_event(
    row: dict[str, Any], epoch: str, start_frame: int
) -> dict[str, Any]:
    row.update(
        {
            "authoritative_epoch_id": epoch,
            "authoritative_epoch_start_frame": start_frame,
        }
    )
    return row


def test_stage6_occupant_change_blocks_stale_rotation_transfer() -> None:
    events = [
        _epoch_event(_event(1, "hand_start", hand_id="h1"), "h1", 1),
        _epoch_event(_trusted_blind(2, "posts_small_blind", "A", 500), "h1", 1),
        _epoch_event(_trusted_blind(3, "posts_big_blind", "B", 1_000), "h1", 1),
        _epoch_event(_event(4, "hole_cards_dealt"), "h1", 1),
        _epoch_event(_event(5, "hand_start", hand_id="h2"), "h2", 5),
        _epoch_event(_trusted_blind(6, "posts_small_blind", "B", 500), "h2", 5),
        _epoch_event(_event(7, "hole_cards_dealt"), "h2", 5),
    ]
    hands = _assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "NEW"},
        starting_stacks={"A": 10_000, "B": 10_000, "NEW": 10_000},
        epoch_production_values={
            "h1": {
                "roster": {1: "A", 2: "B", 3: "OLD"},
                "initial_stacks": {1: 10_000, 2: 10_000, 3: 10_000},
            },
            "h2": {
                "roster": {1: "A", 2: "B", 3: "NEW"},
                "initial_stacks": {1: 10_000, 2: 10_000, 3: 10_000},
            },
        },
    )

    assert [row["event_type"] for row in hands[1]["forced_bets"]] == [
        "posts_small_blind"
    ]
    assert hands[1]["canonical_hand_start_state"]["big_blind"]["posted"] is False


def test_stage6_empty_seat_cannot_bind_unresolved_blind_actor() -> None:
    unresolved = _event(1, "posts_small_blind", amount=500)
    unresolved.update(
        {
            "normalized_amount_candidate": 500,
            "amount_resolution_source": "normalized_pattern",
            "raw_line": "posts small blind 500",
            "parse_confidence": 0.99,
        }
    )
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="empty-seat"),
            unresolved,
            _trusted_blind(2, "posts_big_blind", "P8", 1_000),
            _event(3, "hole_cards_dealt"),
        ],
        seat_map={1: "P1", 2: "P2", 3: "P3", 4: "P4", 5: "P5", 6: "P6", 8: "P8"},
        starting_stacks={f"P{seat}": 10_000 for seat in (1, 2, 3, 4, 5, 6, 8)},
    )[0]

    assert not any(
        row["event_type"] == "posts_small_blind"
        and row.get("actor_resolution_mode") == "filled_by_proven_blind_role"
        for row in hand["forced_bets"]
    )


def test_stage6_stale_anchor_outside_epoch_does_not_create_forced_bet() -> None:
    stale_anchor = {
        "config": {"loaded": True, "has_required_minimum": True},
        "by_merge_frame_pos": {
            index: {
                "street": "preflop",
                "street_confidence": 0.99,
                "sb_seat": 1,
                "sb_confidence": 0.99,
                "bet_amount_by_seat": {1: 500},
                "bet_amount_confidence_by_seat": {1: 0.99},
                "active_seat_signals": {1: True, 2: True},
            }
            for index in range(4)
        },
    }
    hand = _assemble(
        [
            _event(10, "hand_start", hand_id="later-epoch"),
            _event(12, "hole_cards_dealt"),
        ],
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 10_000, "B": 10_000},
        table_anchor_stream=stale_anchor,
    )[0]

    assert hand["forced_bets"] == []
    assert hand["canonical_hand_start_state"]["small_blind"]["posted"] is False


def test_stage6_duplicate_physical_blind_is_published_once() -> None:
    anchors = {
        "config": {"loaded": True, "has_required_minimum": True},
        "by_merge_frame_pos": {
            index: {
                "street": "preflop",
                "street_confidence": 0.99,
                "sb_seat": 1,
                "sb_confidence": 0.99,
                "bet_amount_by_seat": {1: 500},
                "bet_amount_confidence_by_seat": {1: 0.99},
                "active_seat_signals": {1: True, 2: True},
            }
            for index in range(4)
        },
    }
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="dedup"),
            _trusted_blind(1, "posts_small_blind", "A", 500),
            _event(3, "hole_cards_dealt"),
        ],
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 10_000, "B": 10_000},
        table_anchor_stream=anchors,
    )[0]
    rows = [
        row
        for row in hand["canonical_hand_start_state"]["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    ]

    assert len(rows) == 1
    assert rows[0]["amount"] == 500


def test_stage6_conflicting_anchor_amounts_fail_closed() -> None:
    anchors = {
        "config": {"loaded": True, "has_required_minimum": True},
        "by_merge_frame_pos": {
            0: {
                "street": "preflop",
                "street_confidence": 0.99,
                "sb_seat": 1,
                "sb_confidence": 0.99,
                "bet_amount_by_seat": {1: 500},
                "bet_amount_confidence_by_seat": {1: 0.99},
                "active_seat_signals": {1: True, 2: True},
            },
            3: {
                "street": "preflop",
                "street_confidence": 0.99,
                "sb_seat": 1,
                "sb_confidence": 0.99,
                "bet_amount_by_seat": {1: 600},
                "bet_amount_confidence_by_seat": {1: 0.99},
                "active_seat_signals": {1: True, 2: True},
            },
        },
    }
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="conflict"),
            _event(3, "hole_cards_dealt"),
        ],
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 10_000, "B": 10_000},
        table_anchor_stream=anchors,
    )[0]

    assert hand["forced_bets"] == []
    assert "conflicting_bet_amount_anchor:seat1" in hand["table_anchor_signals"][
        "issues"
    ]


def test_stage6_blind_level_transition_uses_current_level() -> None:
    hands = _assemble(
        [
            _event(0, "hand_start", hand_id="old-level"),
            _level(1, 500, 1_000),
            _trusted_blind(2, "posts_small_blind", "A", 500),
            _trusted_blind(3, "posts_big_blind", "B", 1_000),
            _event(4, "hole_cards_dealt"),
            _event(5, "hand_start", hand_id="new-level"),
            _level(6, 750, 1_500),
            _trusted_blind(7, "posts_small_blind", "B", 750),
            _trusted_blind(8, "posts_big_blind", "C", 1_500),
            _event(9, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 20_000, "B": 20_000, "C": 20_000},
    )
    canonical = hands[1]["canonical_hand_start_state"]

    assert canonical["small_blind"]["level_amount"] == 750
    assert canonical["big_blind"]["level_amount"] == 1_500
    assert canonical["small_blind"]["forced_contribution"] == 750
    assert canonical["big_blind"]["forced_contribution"] == 1_500


def test_stage6_first_hand_binds_unresolved_role_only_to_proven_full_cycle() -> None:
    unresolved = _event(1, "posts_small_blind", amount=500)
    unresolved.update(
        {
            "normalized_amount_candidate": 500,
            "amount_resolution_source": "normalized_pattern",
            "raw_line": "posts small blind 500",
            "parse_confidence": 0.99,
        }
    )
    seat_map = {seat: f"P{seat}" for seat in range(1, 9)}
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="first-hand-cycle"),
            unresolved,
            _trusted_blind(2, "posts_big_blind", "P8", 1_000),
            _event(3, "hole_cards_dealt"),
        ],
        seat_map=seat_map,
        starting_stacks={actor: 10_000 for actor in seat_map.values()},
    )[0]
    small_blind = next(
        row for row in hand["forced_bets"] if row["event_type"] == "posts_small_blind"
    )

    assert small_blind["actor"] == "P7"
    assert small_blind["actor_seat"] == 7
    assert small_blind["amount"] == 500
    assert small_blind["actor_resolution_mode"] == "filled_by_proven_blind_role"
    assert small_blind["blind_evidence"]["source"] == (
        "explicit_blind_role_amount_bound_to_proven_cycle_seat"
    )


def test_stage6_stable_active_rotation_restores_missing_companion_post() -> None:
    hands = _assemble(
        [
            _event(0, "hand_start", hand_id="rotation-before"),
            _trusted_blind(1, "posts_small_blind", "A", 500),
            _trusted_blind(2, "posts_big_blind", "B", 1_000),
            _event(3, "hole_cards_dealt"),
            _event(4, "hand_start", hand_id="rotation-after"),
            _trusted_blind(5, "posts_small_blind", "B", 500),
            _event(6, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
    )
    canonical = hands[1]["canonical_hand_start_state"]

    assert canonical["big_blind"]["actor"] == "C"
    assert canonical["big_blind"]["forced_contribution"] == 1_000
    assert canonical["big_blind"]["provenance"] == (
        "MANDATORY_OCCUPIED_BLIND_AUTO_POST_DERIVED"
    )


@pytest.mark.parametrize(
    ("kind", "observed", "expected_kind", "expected"),
    [
        ("big_blind", 12_500, "small_blind", 6_250),
        ("small_blind", 8_000, "big_blind", 16_000),
        ("big_blind", 9_000, "small_blind", 4_500),
    ],
)
def test_stage6_confirmed_room_ratio_accepts_structurally_valid_companion_levels(
    kind: str,
    observed: int,
    expected_kind: str,
    expected: int,
) -> None:
    result = resolve_forced_blinds(
        [
            BlindObservation(
                kind=kind,
                value=observed,
                evidence_type="actual_post",
                confidence=1.0,
                trusted=True,
                independent_evidence=True,
                metadata={"full_level_post_proven": True},
            )
        ],
        config=pokerdom_mtt_blind_validation_config(),
    )

    assert result[expected_kind] == expected
    assert result[f"{expected_kind}_evidence"]["state"] == "structurally_inferred"


def test_stage6_grouped_direct_blind_amount_keeps_full_post_evidence() -> None:
    small_blind = _event(1, "posts_small_blind", actor="B", amount=3_500)
    small_blind.update(
        {
            "raw_line": "B posts small blind 3 500",
            "parse_confidence": 0.94,
        }
    )
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="grouped-blind"),
            small_blind,
            _event(2, "hole_cards_dealt"),
        ],
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
    )[0]

    assert hand["blind_resolution"]["small_blind"] == 3_500
    assert hand["blind_resolution"]["big_blind"] == 7_000
    assert hand["blind_resolution"]["source"] == "confirmed_structure_from_sb"


def test_stage6_later_street_rejects_fold_set_that_would_close_hand() -> None:
    postflop_check = _event(7, "checks", actor="C")
    postflop_check.update(
        {"street": "flop", "physical_board_street": "flop"}
    )
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="future-street-constraint"),
            _trusted_blind(1, "posts_small_blind", "B", 500),
            _trusted_blind(2, "posts_big_blind", "C", 1_000),
            _event(3, "hole_cards_dealt"),
            _event(4, "folds", actor="A"),
            _event(5, "checks", actor="C"),
            _event(6, "street_flop"),
            postflop_check,
        ],
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
    )[0]

    inferred_gap_folds = [
        event
        for event in hand["preflop_events"]
        if event.get("inferred_reason")
        == "missing_preflop_fold_between_confirmed_active_actions"
    ]
    constraint = hand["preflop_inference"]["future_street_constraint"]

    assert inferred_gap_folds == []
    assert constraint["status"] == "REJECTED_CONTRADICTED_FOLD_HYPOTHESES"
    assert constraint["rejected_inferred_folds"] == 1
    assert constraint["live_players_after_rejection"] == ["B", "C"]


def test_stage6_directly_contradicted_rotation_does_not_assign_another_survivor() -> None:
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}
    postflop_check = _event(10, "checks", actor="A")
    postflop_check.update(
        {"street": "flop", "physical_board_street": "flop"}
    )
    hand = _assemble(
        [
            _event(0, "hand_start", hand_id="contradicted-rotation"),
            _trusted_blind(1, "posts_small_blind", "E", 500),
            _trusted_blind(2, "posts_big_blind", "A", 1_000),
            _event(3, "hole_cards_dealt"),
            _event(4, "raises_to", actor="B", amount=3_000),
            _event(5, "folds", actor="C"),
            _event(6, "calls", actor="D", amount=3_000),
            # The rotation infers folds for E and A before reaching B again.
            # A later appears on the physical flop, directly disproving that
            # rotation.  It cannot also be used to guess that E survived.
            _event(7, "folds", actor="B"),
            _event(8, "folds", actor="D"),
            _event(9, "street_flop"),
            postflop_check,
        ],
        seat_map=seat_map,
        starting_stacks={actor: 10_000 for actor in seat_map.values()},
    )[0]

    inferred_gap_folds = {
        str(event.get("actor"))
        for event in hand["preflop_events"]
        if event.get("inferred_reason")
        == "missing_preflop_fold_between_confirmed_active_actions"
    }
    constraint = hand["preflop_inference"]["future_street_constraint"]

    assert inferred_gap_folds == {"E"}
    assert constraint["rejected_inferred_folds"] == 1
    assert constraint["reason"] == (
        "later_street_actor_directly_proves_own_fold_hypothesis_false"
    )
    assert constraint["live_players_after_rejection"] == ["A"]


def test_stage6_current_big_blind_and_explicit_small_blind_override_stale_rotation() -> None:
    unresolved = _event(6, "posts_small_blind", amount=500)
    unresolved.update(
        {
            "normalized_amount_candidate": 500,
            "amount_resolution_source": "normalized_pattern",
            "raw_line": "posts small blind 500",
            "parse_confidence": 0.99,
        }
    )
    hands = _assemble(
        [
            _event(0, "hand_start", hand_id="before"),
            _trusted_blind(1, "posts_small_blind", "P7", 500),
            _trusted_blind(2, "posts_big_blind", "P8", 1_000),
            _event(3, "hole_cards_dealt"),
            _event(5, "hand_start", hand_id="after"),
            unresolved,
            _trusted_blind(7, "posts_big_blind", "P2", 1_000),
            _event(8, "hole_cards_dealt"),
        ],
        seat_map={seat: f"P{seat}" for seat in range(1, 9)},
        starting_stacks={f"P{seat}": 10_000 for seat in range(1, 9)},
    )
    small_blind = next(
        row
        for row in hands[1]["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    )

    assert small_blind["actor_seat"] == 1
    assert small_blind["actor"] == "P1"


def test_stage6_current_small_blind_and_explicit_big_blind_override_stale_rotation() -> None:
    unresolved = _event(6, "posts_big_blind", amount=1_000)
    unresolved.update(
        {
            "normalized_amount_candidate": 1_000,
            "amount_resolution_source": "normalized_pattern",
            "raw_line": "posts big blind 1000",
            "parse_confidence": 0.99,
        }
    )
    hands = _assemble(
        [
            _event(0, "hand_start", hand_id="before"),
            _trusted_blind(1, "posts_small_blind", "P7", 500),
            _trusted_blind(2, "posts_big_blind", "P8", 1_000),
            _event(3, "hole_cards_dealt"),
            _event(5, "hand_start", hand_id="after"),
            _trusted_blind(6, "posts_small_blind", "P7", 500),
            unresolved,
            _event(8, "hole_cards_dealt"),
        ],
        seat_map={seat: f"P{seat}" for seat in range(1, 9)},
        starting_stacks={f"P{seat}": 10_000 for seat in range(1, 9)},
    )
    big_blind = next(
        row
        for row in hands[1]["forced_bets"]
        if row["event_type"] == "posts_big_blind"
    )

    assert big_blind["actor_seat"] == 8
    assert big_blind["actor"] == "P8"


def _parity_hand(*, include_small_blind: bool = True) -> dict[str, Any]:
    forced = []
    if include_small_blind:
        forced.append(
            {
                "event_type": "posts_small_blind",
                "actor": "B",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 500,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 1,
                    "source_frame_index": 10,
                    "raw_line": "B posts small blind 500",
                },
            }
        )
    forced.append(
        {
            "event_type": "posts_big_blind",
            "actor": "C",
            "actor_seat": 3,
            "actor_resolved": True,
            "amount": 1_000,
            "parse_confidence": 0.99,
            "source": {
                "event_index": 2,
                "source_frame_index": 20,
                "raw_line": "C posts big blind 1000",
            },
        }
    )
    return {
        "authoritative_epoch_id": "parity-hand",
        "hand_id": "parity-hand",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 10_000, "B": 10_000, "C": 10_000},
        "forced_bets": forced,
        "primary_betting_events": [
            {"primary": True, "status": "SUPPORTED", "semantic_action": "FOLD"}
            for _ in range(178)
        ],
    }


def _smoke(hand: dict[str, Any]) -> dict[str, Any]:
    return {
        "production_result": {
            "data": {"hand": {"assembled_hands": [hand]}}
        }
    }


def _fresh_identity() -> dict[str, Any]:
    return {
        "parity_mode": "FRESH_REASSEMBLY_PARITY",
        "rebuilt_from_cached_frame_observations": True,
        "cached_replays_this_stage": 1,
        "api_hard_off": True,
        "video_opened": False,
        "decoded_frames": 0,
        "pixels_read": 0,
        "ocr_calls": 0,
        "api_calls": 0,
    }


def _completion_metrics() -> dict[str, Any]:
    return {
        "summary": {
            "remaining_blockers": 26,
            "quality_metrics": {
                "CANONICAL_ACTIONS_DIRECT": 108,
                "CANONICAL_ACTIONS_DERIVED": 70,
                "DERIVED_MISSING_SLOT": 70,
                "EXPLICIT_BLOCKERS": 26,
            },
        }
    }


def _regression_metrics() -> dict[str, Any]:
    return {
        "primary": {
            "ordered_semantic_stream_exact_match": True,
            "accepted_events_lost": 0,
            "known_to_unknown": 0,
            "duplicate_excess": 0,
        },
        "derived_actions": {
            "baseline_stage4": 70,
            "old_derived_preserved": 70,
            "old_derived_invalidated_by_new_contradiction": 0,
            "new_stage6_derived": 0,
            "total_derived": 70,
            "current_fixpoint_progress": 70,
            "preservation_gate_pass": True,
        },
        "mandatory_11_actions": {
            "preserved": 11,
            "lost_or_duplicated": 0,
        },
        "chip_conservation": {"checkable_failures": 0},
        "cross_street_source_mismatches": {"new_leakage": 0},
    }


def _rules_metrics() -> dict[str, Any]:
    return {
        "totals": {
            "RULES_LEGAL": 402,
            "RULES_ILLEGAL": 0,
            "RULES_UNRESOLVED": 0,
        }
    }


def _start_state_metrics() -> dict[str, Any]:
    return {
        "mismatch_count": 0,
        "forced_stream_mismatch_hands": 0,
        "primary_round_mismatch_hands": 0,
        "final_record_mismatch_hands": 0,
        "late_rewrite_findings": 0,
    }


def test_stage6_permanent_gate_distinguishes_artifact_only_from_fresh() -> None:
    smoke = _smoke(_parity_hand())
    fresh = build_fresh_reassembly_parity_report(
        baseline_smoke=smoke,
        fresh_smoke=deepcopy(smoke),
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )
    artifact_identity = _fresh_identity()
    artifact_identity.update(
        {
            "parity_mode": "ARTIFACT_ONLY_PARITY",
            "rebuilt_from_cached_frame_observations": False,
            "cached_replays_this_stage": 0,
        }
    )
    artifact_only = build_fresh_reassembly_parity_report(
        baseline_smoke=smoke,
        fresh_smoke=deepcopy(smoke),
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=artifact_identity,
    )

    assert fresh["fresh_reassembly_parity"]["gate_pass"] is True
    assert artifact_only["artifact_only_parity"][
        "can_satisfy_fresh_reassembly_gate"
    ] is False
    assert artifact_only["fresh_reassembly_parity"]["gate_pass"] is False


def test_stage6_derived_gate_tracks_semantic_preservation_not_repeated_fixpoint_work() -> None:
    regression = _regression_metrics()
    regression["derived_actions"].update(
        {
            "old_derived_preserved": 70,
            "new_stage6_derived": 2,
            "total_derived": 72,
            "current_fixpoint_progress": 64,
        }
    )
    smoke = _smoke(_parity_hand())
    fresh = deepcopy(smoke)
    fresh_hand = fresh["production_result"]["data"]["hand"][
        "assembled_hands"
    ][0]
    fresh_hand["primary_betting_events"].extend(
        [
            {
                "primary": True,
                "status": "SUPPORTED",
                "street": "preflop",
                "actor": actor,
                "actor_seat": seat,
                "semantic_action": "FOLD",
                "incremental_amount": 0,
                "total_street_contribution": 0,
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
            }
            for actor, seat in (("new-A", 1), ("new-B", 2))
        ]
    )

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=smoke,
        fresh_smoke=fresh,
        completion_audit=_completion_metrics(),
        regression_preservation=regression,
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    metrics = report["completion_and_rules"]
    assert metrics["derived_final"] == 72
    assert metrics["current_fixpoint_progress"] == 64
    assert metrics["old_derived_preserved"] == 70
    assert report["historical_minimum"]["derived_at_least_70"] is True
    assert report["gate_pass"] is True


def test_stage6_derived_preservation_classifies_reclassified_and_new_actions() -> None:
    def primary(actor: str, seat: int) -> dict[str, Any]:
        return {
            "primary": True,
            "status": "SUPPORTED",
            "street": "preflop",
            "actor": actor,
            "actor_seat": seat,
            "semantic_action": "FOLD",
            "incremental_amount": 0,
            "total_street_contribution": 0,
            "provenance_status": "DERIVED_MULTI_EVIDENCE",
        }

    old_a = primary("A", 1)
    old_b = primary("B", 2)
    new_c = primary("C", 3)
    hand = {
        "authoritative_epoch_id": "epoch-1",
        "primary_betting_events": [old_a, old_b, new_c],
        "primary_betting_report": {
            "reconstruction_fixpoint_trace": [
                {
                    "progress_made": True,
                    "derived_action": {
                        "actor": "A",
                        "seat": 1,
                        "semantic_action": "FOLD",
                        "incremental_amount": 0,
                        "contribution_after": 0,
                    },
                },
                {
                    "progress_made": True,
                    "derived_action": {
                        "actor": "C",
                        "seat": 3,
                        "semantic_action": "FOLD",
                        "incremental_amount": 0,
                        "contribution_after": 0,
                    },
                },
            ]
        },
    }
    historical = {
        "actions": [
            {
                "hand_id": "epoch-1",
                "action": {
                    "actor": actor,
                    "seat": seat,
                    "semantic_action": "FOLD",
                    "incremental_amount": 0,
                    "contribution_after": 0,
                },
            }
            for actor, seat in (("A", 1), ("B", 2))
        ]
    }
    baseline_completion = {
        "hands": [
            {
                "canonical_actions": [
                    {**old_a, "epoch_id": "epoch-1"},
                    {**old_b, "epoch_id": "epoch-1"},
                ]
            }
        ]
    }

    metrics = _derived_preservation_metrics(
        hands=[hand],
        historical_derived_artifact=historical,
        stage4_completion_audit=baseline_completion,
        current_fixpoint_progress=2,
    )

    assert metrics["old_derived_preserved"] == 2
    assert metrics["old_derived_invalidated_by_new_contradiction"] == 0
    assert metrics["old_derived_reclassified_before_fixpoint"] == 1
    assert metrics["new_stage6_derived"] == 1
    assert metrics["total_derived"] == 3
    assert metrics["preservation_gate_pass"] is True


def test_stage6_fresh_reassembly_gate_reports_missing_small_blind() -> None:
    baseline = _smoke(_parity_hand(include_small_blind=True))
    fresh = _smoke(_parity_hand(include_small_blind=False))
    report = build_fresh_reassembly_parity_report(
        baseline_smoke=baseline,
        fresh_smoke=fresh,
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["forced_bets"]["missing_total"] == 1
    assert report["forced_bets"]["missing_by_type"]["posts_small_blind"] == 1
    assert report["forced_bets"]["hands_with_semantic_loss_by_type"][
        "posts_small_blind"
    ] == 1
    assert report["forced_bets"]["fresh"]["hands_missing_by_type"][
        "posts_small_blind"
    ] == 1
    assert report["forced_bets"]["exact_match"] is False
    assert report["gate_pass"] is False


def test_stage6_permanent_gate_rejects_primary_reorder_even_when_counts_match() -> None:
    smoke = _smoke(_parity_hand())
    regression = _regression_metrics()
    regression["primary"]["ordered_semantic_stream_exact_match"] = False

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=smoke,
        fresh_smoke=deepcopy(smoke),
        completion_audit=_completion_metrics(),
        regression_preservation=regression,
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["primary"]["fresh"]["total"] == 178
    assert report["historical_minimum"]["primary_semantic_preservation"] is False
    assert report["gate_pass"] is False


def test_stage6_permanent_gate_compares_fresh_primary_to_historical_stream() -> None:
    baseline = _smoke(_parity_hand())
    changed_hand = _parity_hand()
    changed_hand["primary_betting_events"][0] = {
        "primary": True,
        "status": "SUPPORTED",
        "semantic_action": "CALL",
        "incremental_amount": 1_000,
    }
    fresh = _smoke(changed_hand)

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=baseline,
        fresh_smoke=fresh,
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["primary"]["historical_stream"]["missing_total"] == 1
    assert report["primary"]["historical_stream"]["added_total"] == 1
    assert report["historical_minimum"]["primary_semantic_preservation"] is False
    assert report["gate_pass"] is False


def test_stage6_permanent_gate_rejects_duplicate_settlement_credit() -> None:
    smoke = _smoke(_parity_hand())
    duplicate = {
        "event_id": "settlement:duplicate",
        "event_type": "collected_main_pot",
        "amount": 1_000,
        "settlement_status": "APPLIED",
    }
    smoke["production_result"]["data"]["hand"]["assembled_hands"][0][
        "settlement"
    ] = {"payouts": [duplicate, deepcopy(duplicate)], "uncalled_returns": []}

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=_smoke(_parity_hand()),
        fresh_smoke=smoke,
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=_start_state_metrics(),
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["completion_and_rules"]["duplicate_payout_events"] == 1
    assert report["historical_minimum"]["accounting_zero"] is False
    assert report["gate_pass"] is False


def test_stage6_permanent_gate_rejects_late_start_state_rewrite() -> None:
    start_state = _start_state_metrics()
    start_state["late_rewrite_findings"] = 1

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=_smoke(_parity_hand()),
        fresh_smoke=_smoke(_parity_hand()),
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=start_state,
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["completion_and_rules"]["late_canonical_rewrites"] == 1
    assert report["historical_minimum"]["accounting_zero"] is False
    assert report["gate_pass"] is False


def test_stage6_permanent_gate_rejects_consumer_start_state_mismatch() -> None:
    start_state = _start_state_metrics()
    start_state["primary_round_mismatch_hands"] = 1

    report = build_fresh_reassembly_parity_report(
        baseline_smoke=_smoke(_parity_hand()),
        fresh_smoke=_smoke(_parity_hand()),
        completion_audit=_completion_metrics(),
        regression_preservation=_regression_metrics(),
        rules_report=_rules_metrics(),
        start_state_parity=start_state,
        input_identity=_fresh_identity(),
    )["fresh_reassembly_parity"]

    assert report["completion_and_rules"]["consumer_start_state_mismatches"] == 1
    assert report["historical_minimum"]["accounting_zero"] is False
    assert report["gate_pass"] is False

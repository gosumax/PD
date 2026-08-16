from __future__ import annotations

from copy import deepcopy

from app.poker.primary_betting import (
    _street_transition_decision,
    apply_primary_betting_reconstruction,
)
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus


def _round(
    *,
    street: str = "preflop",
    players: tuple[str, ...] = ("A", "B"),
    stacks: dict[str, int] | None = None,
) -> BettingRound:
    return BettingRound(
        players,
        street=street,
        stacks=stacks or {player: 10**9 for player in players},
        action_order=players,
        first_actor=players[0],
        enforce_action_order=True,
        minimum_open_size=100,
    )


def _close_by_checks(model: BettingRound) -> None:
    for actor in tuple(model.action_order):
        result = model.apply(SemanticType.CHECK, actor)
        assert result.status is ValidationStatus.SUPPORTED
    assert model.closed is True


def _hand() -> dict:
    return {
        "seat_map": {1: "P1", 2: "P2"},
        "active_players_at_hand_start": ["P1", "P2"],
        "starting_stacks": {"P1": 100_000, "P2": 100_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "P1",
                "actor_seat": 1,
                "amount": 50,
            },
            {
                "event_type": "posts_big_blind",
                "actor": "P2",
                "actor_seat": 2,
                "amount": 100,
            },
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
    }


def _row(index: int, *, street: str, sizing: dict[int, int] | None = None) -> dict:
    sizing = dict(sizing or {})
    return {
        "timestamp_sec": float(index),
        "source_frame_index": index * 10,
        "merge_frame_pos": index,
        "street": street,
        "street_confidence": 0.96,
        "action_bet_changed_by_seat": {seat: True for seat in sizing},
        "sizing_candidate_by_seat": sizing,
        "sizing_raw_text_by_seat": {seat: str(value) for seat, value in sizing.items()},
        "sizing_confidence_by_seat": {seat: 0.95 for seat in sizing},
        "sizing_status_by_seat": {seat: "READ" for seat in sizing},
        "stack_delta_by_seat": {},
        "stack_chips_by_seat": {},
        "stack_observation_state_by_seat": {},
    }


def _run(rows: list[dict]) -> dict:
    hand = deepcopy(_hand())
    return apply_primary_betting_reconstruction(hand, anchors=rows)


def _closed_preflop_rows() -> list[dict]:
    return [
        _row(1, street="preflop", sizing={1: 200}),
        _row(2, street="preflop", sizing={2: 200}),
    ]


def test_a_preflop_to_flop_is_accepted_only_after_closed_round() -> None:
    report = _run(_closed_preflop_rows() + [_row(3, street="flop")])

    assert report["final_state"]["street"] == "flop"
    assert report["street_transitions_applied"] == 1
    assert report["street_transition_observations"][-1]["decision"] == "APPLIED"


def test_b_adjacent_flop_is_rejected_while_preflop_responders_are_pending() -> None:
    report = _run([_row(1, street="flop")])

    observation = report["street_transition_observations"][0]
    assert report["final_state"]["street"] == "preflop"
    assert observation["decision"] == "REJECTED_PREVIOUS_ROUND_OPEN"
    assert observation["pending_responders"] == ["P1", "P2"]
    assert observation["physical_street_retained"] is True
    assert report["events"] == []


def test_c_preflop_to_turn_structural_jump_is_rejected_without_synthetic_flop() -> None:
    report = _run(_closed_preflop_rows() + [_row(3, street="turn")])

    assert report["final_state"]["street"] == "preflop"
    assert report["street_transition_observations"][-1]["decision"] == (
        "REJECTED_STRUCTURAL_GAP"
    )
    assert "flop" not in report["monitored_seats_postflop"]


def test_d_flop_to_river_structural_jump_is_rejected_without_synthetic_turn() -> None:
    report = _run(
        _closed_preflop_rows()
        + [_row(3, street="flop"), _row(4, street="river")]
    )

    assert report["final_state"]["street"] == "flop"
    assert report["street_transition_observations"][-1]["decision"] == (
        "REJECTED_STRUCTURAL_GAP"
    )
    assert "turn" not in report["monitored_seats_postflop"]


def test_e_closed_flop_advances_to_turn() -> None:
    report = _run(
        _closed_preflop_rows()
        + [
            _row(3, street="flop", sizing={2: 100}),
            _row(4, street="flop", sizing={1: 100}),
            _row(5, street="turn"),
        ]
    )

    assert report["final_state"]["street"] == "turn"
    assert report["street_transitions_applied"] == 2


def test_f_closed_turn_advances_to_river() -> None:
    report = _run(
        _closed_preflop_rows()
        + [
            _row(3, street="flop", sizing={2: 100}),
            _row(4, street="flop", sizing={1: 100}),
            _row(5, street="turn", sizing={2: 100}),
            _row(6, street="turn", sizing={1: 100}),
            _row(7, street="river"),
        ]
    )

    assert report["final_state"]["street"] == "river"
    assert report["street_transitions_applied"] == 3


def test_g_check_around_closure_allows_adjacent_transition() -> None:
    model = _round(street="flop")
    _close_by_checks(model)

    decision = _street_transition_decision(
        current_street="flop", observed_street="turn", model=model
    )
    assert decision["decision"] == "APPLIED"
    assert decision["pending_responders"] == []


def test_h_all_in_lock_with_all_responses_finished_allows_transition() -> None:
    model = _round(stacks={"A": 50, "B": 50})
    assert model.apply(SemanticType.BET_ALL_IN, "A", 50).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL_ALL_IN, "B", 50).status is ValidationStatus.SUPPORTED

    decision = _street_transition_decision(
        current_street="preflop", observed_street="flop", model=model
    )
    assert model.closed is True
    assert model.all_in_lock is True
    assert decision["decision"] == "APPLIED"


def test_i_short_all_in_does_not_close_round_with_another_player_pending() -> None:
    model = _round(players=("A", "B", "C"), stacks={"A": 50, "B": 500, "C": 500})
    assert model.apply(SemanticType.BET_ALL_IN, "A", 50).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 50).status is ValidationStatus.SUPPORTED

    decision = _street_transition_decision(
        current_street="preflop", observed_street="flop", model=model
    )
    assert decision["decision"] == "REJECTED_PREVIOUS_ROUND_OPEN"
    assert decision["pending_responders"] == ["C"]


def test_j_duplicate_current_street_observation_is_idempotent() -> None:
    report = _run(
        _closed_preflop_rows()
        + [_row(3, street="flop"), _row(4, street="flop")]
    )

    assert report["final_state"]["street"] == "flop"
    assert report["street_transitions_applied"] == 1
    assert report["street_transition_duplicate_observations_ignored"] >= 1


def test_k_stale_previous_street_observation_does_not_roll_state_back() -> None:
    report = _run(
        _closed_preflop_rows()
        + [
            _row(3, street="flop", sizing={2: 100}),
            _row(4, street="flop", sizing={1: 100}),
            _row(5, street="turn"),
            _row(6, street="flop"),
        ]
    )

    assert report["final_state"]["street"] == "turn"
    assert report["street_transitions_applied"] == 2
    assert report["street_transition_stale_observations_ignored"] == 1
    assert report["street_transition_observations"][-1]["decision"] == "IGNORED_STALE"


def test_l_31_bet_round_closes_and_still_allows_adjacent_transition() -> None:
    model = _round(street="flop", stacks={"A": 10**12, "B": 10**12})
    assert model.apply(SemanticType.BET, "A", 100).status is ValidationStatus.SUPPORTED
    target = 100
    for action_number in range(2, 32):
        target += 100
        actor = "B" if action_number % 2 == 0 else "A"
        assert (
            model.apply(SemanticType.RAISE_TO, actor, target).status
            is ValidationStatus.SUPPORTED
        )
    responder = "A" if model.next_actor() == "A" else "B"
    owed = model.current_target - model.players[responder].street_contribution
    assert model.apply(SemanticType.CALL, responder, owed).status is ValidationStatus.SUPPORTED

    decision = _street_transition_decision(
        current_street="flop", observed_street="turn", model=model
    )
    assert model.aggression_depth == 31
    assert model.closed is True
    assert decision["decision"] == "APPLIED"

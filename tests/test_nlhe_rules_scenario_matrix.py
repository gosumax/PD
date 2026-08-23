"""Scenario matrix for the formal No-Limit Hold'em rules state."""

from __future__ import annotations

import pytest

from app.poker.rules.engine import RulesConfig, ShadowNLHERulesEngine
from app.poker.rules.models import RuleAction, RuleEvent, RulesStatus


def _event(
    order: int,
    action: RuleAction,
    actor: str,
    *,
    amount: int | None = None,
    target: int | None = None,
    street: str = "preflop",
) -> RuleEvent:
    return RuleEvent(
        event_id=f"{order}:{street}:{actor}:{action.value}",
        order=order,
        action=action,
        actor=actor,
        amount=amount,
        target=target,
        street=street,
    )


def _preflop_model(
    players=("UTG", "BTN", "SB", "BB"),
    *,
    stacks=None,
) -> ShadowNLHERulesEngine:
    stacks = dict(stacks or {actor: 10_000 for actor in players})
    order = tuple(players)
    model = ShadowNLHERulesEngine(
        RulesConfig(
            epoch_id="matrix",
            players=order,
            seat_by_player={actor: index + 1 for index, actor in enumerate(order)},
            starting_stacks=stacks,
            big_blind=100,
            action_order_by_street={street: order for street in ("preflop", "flop", "turn", "river")},
            order_authoritative_by_street={street: True for street in ("preflop", "flop", "turn", "river")},
        )
    )
    if "SB" in players:
        assert model.apply(_event(0, RuleAction.SMALL_BLIND, "SB", amount=50)).status is RulesStatus.LEGAL
    assert model.apply(_event(1, RuleAction.BIG_BLIND, "BB", amount=100)).status is RulesStatus.LEGAL
    return model


def _assert_invariants(model: ShadowNLHERulesEngine) -> None:
    report = model.final_report()
    assert report["failed_state_invariants"] == []
    assert all(state.remaining_stack is None or state.remaining_stack >= 0 for state in model.players.values())


@pytest.mark.parametrize(
    ("action", "amount", "target", "stacks"),
    [
        (RuleAction.FOLD, None, None, None),
        (RuleAction.CALL, 100, None, None),
        (RuleAction.RAISE_TO, None, 300, None),
        (RuleAction.RAISE_TO_ALL_IN, None, 700, {"UTG": 700, "BTN": 10_000, "SB": 10_000, "BB": 10_000}),
    ],
)
def test_unopened_pot_matrix(action, amount, target, stacks):
    model = _preflop_model(stacks=stacks)
    row = model.apply(_event(2, action, "UTG", amount=amount, target=target))
    assert row.status is RulesStatus.LEGAL
    _assert_invariants(model)


@pytest.mark.parametrize(
    ("action", "amount", "target", "btn_stack"),
    [
        (RuleAction.FOLD, None, None, 10_000),
        (RuleAction.CALL, 300, None, 10_000),
        (RuleAction.RAISE_TO, None, 900, 10_000),
        (RuleAction.CALL_ALL_IN, 300, None, 300),
        (RuleAction.RAISE_TO_ALL_IN, None, 900, 900),
    ],
)
def test_facing_open_matrix(action, amount, target, btn_stack):
    stacks = {actor: 10_000 for actor in ("UTG", "BTN", "SB", "BB")}
    stacks["BTN"] = btn_stack
    model = _preflop_model(stacks=stacks)
    assert model.apply(_event(2, RuleAction.RAISE_TO, "UTG", target=300)).status is RulesStatus.LEGAL
    row = model.apply(_event(3, action, "BTN", amount=amount, target=target))
    assert row.status is RulesStatus.LEGAL
    _assert_invariants(model)


@pytest.mark.parametrize(
    ("action", "amount", "target", "utg_stack"),
    [
        (RuleAction.FOLD, None, None, 10_000),
        (RuleAction.CALL, 600, None, 10_000),
        (RuleAction.RAISE_TO, None, 1_800, 10_000),
        (RuleAction.RAISE_TO_ALL_IN, None, 2_000, 2_000),
    ],
)
def test_facing_three_bet_matrix(action, amount, target, utg_stack):
    stacks = {actor: 10_000 for actor in ("UTG", "BTN", "SB", "BB")}
    stacks["UTG"] = utg_stack
    model = _preflop_model(stacks=stacks)
    model.apply(_event(2, RuleAction.RAISE_TO, "UTG", target=300))
    model.apply(_event(3, RuleAction.RAISE_TO, "BTN", target=900))
    model.apply(_event(4, RuleAction.FOLD, "SB"))
    model.apply(_event(5, RuleAction.FOLD, "BB"))
    row = model.apply(_event(6, action, "UTG", amount=amount, target=target))
    assert row.status is RulesStatus.LEGAL
    _assert_invariants(model)


def test_multiway_open_call_call_and_open_call_squeeze():
    calls = _preflop_model()
    calls.apply(_event(2, RuleAction.RAISE_TO, "UTG", target=300))
    calls.apply(_event(3, RuleAction.CALL, "BTN", amount=300))
    calls.apply(_event(4, RuleAction.CALL, "SB", amount=250))
    assert calls.players["SB"].street_contribution == 300
    _assert_invariants(calls)

    squeeze = _preflop_model()
    squeeze.apply(_event(2, RuleAction.RAISE_TO, "UTG", target=300))
    squeeze.apply(_event(3, RuleAction.CALL, "BTN", amount=300))
    row = squeeze.apply(_event(4, RuleAction.RAISE_TO, "SB", target=900))
    assert row.status is RulesStatus.LEGAL
    assert set(row.pending_responders_after) == {"BB", "BTN", "UTG"}
    _assert_invariants(squeeze)


def test_multiway_three_bet_fold_call_and_all_in_actor_is_skipped():
    model = _preflop_model(players=("UTG", "BTN", "BB"))
    model.apply(_event(2, RuleAction.RAISE_TO, "UTG", target=300))
    model.apply(_event(3, RuleAction.RAISE_TO, "BTN", target=900))
    model.apply(_event(4, RuleAction.FOLD, "BB"))
    call = model.apply(_event(5, RuleAction.CALL, "UTG", amount=600))
    assert call.street_closed_after
    _assert_invariants(model)

    all_in = _preflop_model(
        players=("UTG", "BTN", "BB"),
        stacks={"UTG": 500, "BTN": 10_000, "BB": 10_000},
    )
    all_in.apply(_event(2, RuleAction.RAISE_TO_ALL_IN, "UTG", target=500))
    assert "UTG" not in all_in.pending_responders
    assert all_in._expected_actor() == "BTN"
    _assert_invariants(all_in)


@pytest.mark.parametrize("response", [RuleAction.FOLD, RuleAction.CALL])
def test_heads_up_sb_complete_bb_raise_then_sb_response(response):
    model = _preflop_model(players=("SB", "BB"))
    model.apply(_event(2, RuleAction.CALL, "SB", amount=50))
    model.apply(_event(3, RuleAction.RAISE_TO, "BB", target=300))
    row = model.apply(
        _event(4, response, "SB", amount=200 if response is RuleAction.CALL else None)
    )
    assert row.status is RulesStatus.LEGAL
    assert row.street_closed_after
    _assert_invariants(model)


def test_heads_up_sb_complete_bb_check_closes_preflop():
    model = _preflop_model(players=("SB", "BB"))
    model.apply(_event(2, RuleAction.CALL, "SB", amount=50))
    row = model.apply(_event(3, RuleAction.CHECK, "BB"))
    assert row.status is RulesStatus.LEGAL
    assert row.street_closed_after
    _assert_invariants(model)

from __future__ import annotations

from app.poker.expected_actor import (
    apply_expected_actor_engine,
    clockwise_after,
    derive_button_seat,
)
from app.poker.shadow_validation import BettingRound, SemanticType, ValidationStatus


def _event(kind, *, actor=None, seat=None, amount=None, pos=10):
    return {
        "event_type": kind,
        "actor": actor,
        "actor_seat": seat,
        "actor_resolved": actor is not None,
        "unresolved_actor": actor is None,
        "amount": amount,
        "source": {"merge_frame_pos": pos, "timestamp": f"0:{pos:02d}"},
    }


def _hand(*, seats=None, sb=7, bb=8, streets=None):
    seat_map = seats or {seat: f"P{seat}" for seat in range(1, 9)}
    hand = {
        "seat_map": seat_map,
        "active_players_at_hand_start": list(seat_map.values()),
        "starting_stacks": {name: 10_000 for name in seat_map.values()},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            _event("posts_small_blind", actor=seat_map[sb], seat=sb, amount=50, pos=1),
            _event("posts_big_blind", actor=seat_map[bb], seat=bb, amount=100, pos=2),
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
    }
    for street, rows in dict(streets or {}).items():
        hand[f"{street}_events"] = rows
    return hand


def _roi_anchor(pos, *changed, stack_delta=None):
    return {
        pos: {
            "action_bet_changed_by_seat": {seat: True for seat in changed},
            "action_bet_delta_by_seat": {seat: 0.03 for seat in changed},
            "stack_delta_by_seat": dict(stack_delta or {}),
        }
    }


def test_8max_preflop_first_actor_after_bb() -> None:
    hand = _hand()
    hand["preflop_events"] = [_event("folds", actor="P1", seat=1)]
    apply_expected_actor_engine(hand)
    assert hand["preflop_events"][0]["expected_actor_seat"] == 1


def test_empty_seats_are_skipped() -> None:
    assert clockwise_after(8, [1, 3, 6, 8]) == [1, 3, 6, 8]


def test_folded_player_is_skipped_later() -> None:
    model = BettingRound(["A", "B", "C"], action_order=["A", "B", "C"], first_actor="A")
    model.apply(SemanticType.FOLD, "A")
    model.apply(SemanticType.CHECK, "B")
    assert model.next_actor() == "C"


def test_all_in_player_is_skipped() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 10, "B": 100, "C": 100},
        action_order=["A", "B", "C"],
        first_actor="A",
    )
    model.apply(SemanticType.BET_ALL_IN, "A", 10)
    model.apply(SemanticType.CALL, "B", 10)
    assert model.next_actor() == "C"


def test_flop_first_active_seat_after_button() -> None:
    hand = _hand(streets={"flop": [_event("checks", actor="P7", seat=7)]})
    apply_expected_actor_engine(hand)
    assert hand["button_seat"] == 6
    assert hand["flop_events"][0]["expected_actor_seat"] == 7


def test_turn_recomputes_first_actor_after_button() -> None:
    hand = _hand(streets={"turn": [_event("checks", actor="P7", seat=7)]})
    apply_expected_actor_engine(hand)
    assert hand["turn_events"][0]["expected_actor_seat"] == 7


def test_river_recomputes_first_actor_after_button() -> None:
    hand = _hand(streets={"river": [_event("checks", actor="P7", seat=7)]})
    apply_expected_actor_engine(hand)
    assert hand["river_events"][0]["expected_actor_seat"] == 7


def test_folded_button_still_anchors_new_street() -> None:
    hand = _hand(streets={
        "preflop": [_event("folds", actor="P6", seat=6, pos=3)],
        "flop": [_event("checks", actor="P7", seat=7, pos=4)],
    })
    apply_expected_actor_engine(hand)
    assert hand["flop_events"][0]["expected_actor_seat"] == 7


def test_check_around_closes_round_in_order() -> None:
    model = BettingRound(["A", "B", "C"], street="flop", action_order=["B", "C", "A"], first_actor="B")
    assert [model.next_actor(), model.apply(SemanticType.CHECK, "B").next_actor] == ["B", "C"]
    model.apply(SemanticType.CHECK, "C")
    end = model.apply(SemanticType.CHECK, "A")
    assert end.betting_round_closed is True


def test_bet_then_folds_closes_round() -> None:
    model = BettingRound(["A", "B", "C"], street="flop", action_order=["A", "B", "C"])
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.FOLD, "B")
    assert model.apply(SemanticType.FOLD, "C").betting_round_closed is True


def test_bet_call_call_uses_responder_order() -> None:
    model = BettingRound(["A", "B", "C"], street="flop", action_order=["A", "B", "C"])
    assert model.apply(SemanticType.BET, "A", 100).next_actor == "B"
    assert model.apply(SemanticType.CALL, "B", 100).next_actor == "C"
    assert model.apply(SemanticType.CALL, "C", 100).betting_round_closed is True


def test_full_raise_reopens_prior_actor() -> None:
    model = BettingRound(["A", "B", "C"], street="flop", action_order=["A", "B", "C"], minimum_open_size=100)
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.CALL, "B", 100)
    raised = model.apply(SemanticType.RAISE_TO, "C", 200)
    assert raised.next_actor == "A"
    assert model.pending_responders == {"A", "B"}


def test_short_all_in_does_not_reopen_raising_rights() -> None:
    model = BettingRound(["A", "B", "C"], stacks={"A": 1000, "B": 1000, "C": 150}, street="flop", action_order=["A", "B", "C"], minimum_open_size=100)
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.CALL, "B", 100)
    model.apply(SemanticType.RAISE_TO_ALL_IN, "C", 150)
    assert {"A", "B"} <= model.reopen_blocked


def test_heads_up_preflop_button_sb_acts_first() -> None:
    assert derive_button_seat(active_seats=[2, 6], sb_seat=2) == 2
    hand = _hand(seats={2: "SB", 6: "BB"}, sb=2, bb=6)
    hand["preflop_events"] = [_event("calls", actor="SB", seat=2, amount=50)]
    apply_expected_actor_engine(hand)
    assert hand["preflop_events"][0]["expected_actor_seat"] == 2


def test_heads_up_postflop_non_button_acts_first() -> None:
    hand = _hand(seats={2: "SB", 6: "BB"}, sb=2, bb=6, streets={"flop": [_event("checks", actor="BB", seat=6)]})
    apply_expected_actor_engine(hand)
    assert hand["flop_events"][0]["expected_actor_seat"] == 6


def test_expected_actor_matching_chat_is_supported() -> None:
    hand = _hand(streets={"preflop": [_event("folds", actor="P1", seat=1)]})
    apply_expected_actor_engine(hand)
    assert hand["preflop_events"][0]["actor_confidence_status"] == "SUPPORTED"


def test_expected_roi_and_stack_can_derive_missing_actor() -> None:
    row = _event("calls", amount=100, pos=10)
    hand = _hand(streets={"preflop": [row]})
    apply_expected_actor_engine(hand, anchors=_roi_anchor(10, 1, stack_delta={1: -100}))
    assert row["actor"] == "P1"
    assert row["actor_confidence_status"] == "DERIVED"


def test_multiple_roi_changes_do_not_select_arbitrary_actor() -> None:
    row = _event("folds", pos=10)
    hand = _hand(streets={"preflop": [row]})
    apply_expected_actor_engine(hand, anchors=_roi_anchor(10, 1, 4, 7))
    assert row["actor_seat"] == 1
    assert row["actor_evidence"]["roi_multiple_changed"] is True


def test_chat_conflict_is_not_silently_reassigned() -> None:
    row = _event("folds", actor="P2", seat=2)
    hand = _hand(streets={"preflop": [row]})
    apply_expected_actor_engine(hand)
    assert row["actor"] == "P2"
    assert row["actor_confidence_status"] == "CONTRADICTED"
    assert row["expected_actor_seat"] == 1


def test_folded_actor_supplied_again_is_rejected() -> None:
    rows = [
        _event("folds", actor="P1", seat=1, pos=10),
        _event("folds", actor="P1", seat=1, pos=11),
    ]
    hand = _hand(streets={"preflop": rows})
    apply_expected_actor_engine(hand)
    assert rows[1]["actor_confidence_status"] == "CONTRADICTED"
    assert rows[1]["expected_actor_seat"] == 2

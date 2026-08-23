from __future__ import annotations

from copy import deepcopy

from app.poker.expected_actor import apply_expected_actor_engine
from app.poker.primary_betting import apply_primary_betting_reconstruction
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import (
    SemanticType,
    ValidationStatus,
)
from app.poker.shadow_validation.reconstruction import (
    BettingRoundReconstructionEngine,
)


def _round(
    players=("A", "B", "C"),
    *,
    street="preflop",
    order=None,
    first=None,
    stacks=None,
) -> BettingRound:
    ordered = tuple(order or players)
    return BettingRound(
        list(players),
        street=street,
        stacks=stacks,
        action_order=ordered,
        first_actor=first or ordered[0],
        minimum_open_size=100,
    )


def _primary_hand() -> dict:
    return {
        "hand_id": "general-stage2-fixture",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1_000, "B": 1_000, "C": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "B",
                "actor_seat": 2,
                "amount": 50,
            },
            {
                "event_type": "posts_big_blind",
                "actor": "C",
                "actor_seat": 3,
                "amount": 100,
            },
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
    }


def _row(frame: int, *, sizing: dict[int, int]) -> dict:
    return {
        "source_frame_index": frame,
        "merge_frame_pos": frame,
        "timestamp_sec": float(frame),
        "street": "preflop",
        "action_bet_changed_by_seat": {seat: True for seat in sizing},
        "sizing_candidate_by_seat": dict(sizing),
        "sizing_raw_text_by_seat": {
            seat: str(amount) for seat, amount in sizing.items()
        },
        "sizing_confidence_by_seat": {seat: 0.99 for seat in sizing},
        "sizing_status_by_seat": {seat: "READ" for seat in sizing},
        "stack_delta_by_seat": {},
        "stack_chips_by_seat": {},
        "stack_observation_state_by_seat": {},
    }


def test_expected_actor_exists_before_required_response_slot_creation() -> None:
    model = _round()
    model.enable_expected_actor_trace(seat_by_actor={"A": 1, "B": 2, "C": 3})
    source = {"actor": "C", "semantic_action": "BIG_BLIND", "amount": 100}
    slot = BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="fixture",
        seat_by_actor={"A": 1, "B": 2, "C": 3},
        action_order_index=0,
        previous_canonical_action=source,
    )
    assert slot is not None
    public = slot.public()
    assert public["expected_actor"] == "A"
    assert public["expected_actor_seat"] == 1
    assert public["actor_known_at_slot_creation"] is True
    assert public["state_before_slot"]["expected_actor"] == "A"
    assert public["source_action"] == source
    assert public["actor_order_authority"].startswith("BettingRound.next_actor")


def test_normal_preflop_next_actor_is_first_after_big_blind() -> None:
    model = _round(order=("UTG", "SB", "BB"), players=("UTG", "SB", "BB"))
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    assert model.expected_actor_snapshot()["expected_actor"] == "UTG"


def test_normal_postflop_next_actor_is_first_live_after_button() -> None:
    model = _round(
        players=("SB", "BB", "BTN"),
        street="flop",
        order=("SB", "BB", "BTN"),
        first="SB",
    )
    assert model.expected_actor_snapshot()["expected_actor"] == "SB"


def test_heads_up_preflop_button_small_blind_acts_first() -> None:
    model = _round(players=("BTN_SB", "BB"), order=("BTN_SB", "BB"))
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "BTN_SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    assert model.next_actor() == "BTN_SB"


def test_heads_up_postflop_non_button_acts_first() -> None:
    model = _round(
        players=("BB", "BTN_SB"),
        street="flop",
        order=("BB", "BTN_SB"),
    )
    assert model.next_actor() == "BB"


def test_fold_removes_player_from_future_expected_actors() -> None:
    model = _round()
    model.apply(SemanticType.FOLD, "A")
    model.apply(SemanticType.CHECK, "B")
    assert model.next_actor() == "C"
    assert "A" not in model.expected_actor_snapshot()["active_players"]


def test_all_in_player_is_skipped_for_future_voluntary_action() -> None:
    model = _round(street="flop", stacks={"A": 10, "B": 100, "C": 100})
    model.apply(SemanticType.BET_ALL_IN, "A", 10)
    model.apply(SemanticType.CALL, "B", 10)
    assert model.next_actor() == "C"
    assert "A" in model.expected_actor_snapshot()["all_in_players"]


def test_multiway_raise_creates_ordered_pending_responders() -> None:
    model = _round(players=("A", "B", "C", "D"))
    raised = model.apply(SemanticType.BET, "A", 100)
    assert raised.status is ValidationStatus.SUPPORTED
    snapshot = model.expected_actor_snapshot()
    assert snapshot["pending_responders"] == ["B", "C", "D"]
    assert snapshot["expected_actor"] == "B"


def test_call_advances_to_next_pending_responder() -> None:
    model = _round(street="flop")
    model.apply(SemanticType.BET, "A", 100)
    result = model.apply(SemanticType.CALL, "B", 100)
    assert result.next_actor == "C"


def test_last_required_response_closes_round_and_expected_actor_is_none() -> None:
    model = _round(players=("A", "B"), street="flop")
    model.apply(SemanticType.BET, "A", 100)
    result = model.apply(SemanticType.CALL, "B", 100)
    assert result.betting_round_closed is True
    assert model.expected_actor_snapshot()["expected_actor"] is None


def test_pending_responder_prevents_street_closure() -> None:
    model = _round(street="flop")
    model.apply(SemanticType.BET, "A", 100)
    snapshot = model.expected_actor_snapshot()
    assert snapshot["pending_responders"] == ["B", "C"]
    assert snapshot["closed"] is False
    assert snapshot["closure_consistent"] is True


def test_short_all_in_does_not_reopen_already_acted_players() -> None:
    model = _round(
        street="flop",
        stacks={"A": 1_000, "B": 1_000, "C": 150},
    )
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.CALL, "B", 100)
    model.apply(SemanticType.RAISE_TO_ALL_IN, "C", 150)
    assert {"A", "B"} <= model.reopen_blocked
    assert model.next_actor() == "A"


def test_full_raise_rebuilds_and_reopens_pending_responders() -> None:
    model = _round(street="flop")
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.CALL, "B", 100)
    model.apply(SemanticType.RAISE_TO, "C", 200)
    assert model.pending_responders == {"A", "B"}
    assert model.next_actor() == "A"
    assert model.reopen_blocked == set()


def test_observed_actor_conflict_is_contradiction_without_rewrite() -> None:
    model = _round()
    model.enable_expected_actor_trace(seat_by_actor={"A": 1, "B": 2, "C": 3})
    result = model.apply(SemanticType.FOLD, "B")
    trace = model.expected_actor_trace()
    assert result.status is ValidationStatus.CONTRADICTED
    assert model.next_actor() == "A"
    assert trace[0]["expected_actor_before_event"] == "A"
    assert trace[0]["observed_action"]["actor"] == "B"
    assert trace[0]["actor_conflict"] is True
    assert trace[0]["action_disposition"] == "CONTRADICTED"


def test_existing_derived_action_updates_expected_actor_same_forward_pass() -> None:
    hand = _primary_hand()
    report = apply_primary_betting_reconstruction(
        hand,
        anchors=[_row(1, sizing={1: 300}), _row(2, sizing={2: 300})],
    )
    accepted = [
        step
        for step in report["expected_actor_flow"]
        if step["action_disposition"] == "ACCEPTED"
    ]
    assert accepted[0]["expected_actor_before_event"] == "A"
    assert accepted[0]["expected_actor_after"] == "B"
    assert accepted[1]["expected_actor_before_event"] == "B"
    assert accepted[1]["observed_action"]["actor"] == "B"
    assert report["expected_actor_contract"][
        "computed_before_required_response_resolution"
    ] is True


def test_unknown_order_remains_unresolved_when_authority_is_not_unique() -> None:
    model = _round(players=("A", "B"))
    model.pending_responders = {"GHOST"}
    snapshot = model.expected_actor_snapshot()
    assert snapshot["expected_actor"] is None
    assert snapshot["actor_order_authoritative"] is False
    assert snapshot["expected_actor_reason"] == "PENDING_ORDER_NOT_AUTHORITATIVE"
    assert BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="fixture",
        seat_by_actor={"A": 1, "B": 2},
        action_order_index=0,
    ) is None


def test_direct_primary_event_is_not_mutated_by_late_projection() -> None:
    hand = _primary_hand()
    apply_primary_betting_reconstruction(hand, anchors=[_row(1, sizing={1: 100})])
    before = deepcopy(hand["primary_betting_events"])
    report = apply_expected_actor_engine(hand)
    assert hand["primary_betting_events"] == before
    assert report["late_state_rebuild"] is False
    assert report["authority_mode"] == "PRIMARY_RECONSTRUCTION_PROJECTION"


def test_stage1_shadow_remains_non_consuming_for_primary_reconstruction() -> None:
    left = _primary_hand()
    right = deepcopy(left)
    right["authoritative_hand_events_shadow"] = [
        {
            "category": "BETTING_ACTION",
            "actor": "C",
            "action": "RAISE_TO",
            "amount": 999_999,
        }
    ]
    left_report = apply_primary_betting_reconstruction(
        left, anchors=[_row(1, sizing={1: 100})]
    )
    right_report = apply_primary_betting_reconstruction(
        right, anchors=[_row(1, sizing={1: 100})]
    )
    assert right["primary_betting_events"] == left["primary_betting_events"]
    assert right_report["final_state"] == left_report["final_state"]


def test_sb_bb_option_is_the_last_preflop_expected_actor_after_limps() -> None:
    model = _round(order=("UTG", "SB", "BB"), players=("UTG", "SB", "BB"))
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    model.apply(SemanticType.CALL, "UTG", 100)
    model.apply(SemanticType.CALL, "SB", 50)
    assert model.next_actor() == "BB"
    assert model.apply(SemanticType.CHECK, "BB").betting_round_closed is True


def test_only_one_responder_remaining_is_selected() -> None:
    model = _round(street="flop")
    model.apply(SemanticType.BET, "A", 100)
    model.apply(SemanticType.FOLD, "B")
    snapshot = model.expected_actor_snapshot()
    assert snapshot["pending_responders"] == ["C"]
    assert snapshot["expected_actor"] == "C"


def test_no_eligible_responder_all_in_lock_has_no_expected_actor() -> None:
    model = _round(
        players=("A", "B"),
        street="flop",
        stacks={"A": 10, "B": 10},
    )
    model.apply(SemanticType.BET_ALL_IN, "A", 10)
    model.apply(SemanticType.CALL_ALL_IN, "B", 10)
    snapshot = model.expected_actor_snapshot()
    assert snapshot["pending_responders"] == []
    assert snapshot["expected_actor"] is None
    assert snapshot["closed"] is True

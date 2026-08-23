from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.inference import (
    ConfidenceStatus,
    InferenceEvent,
    InferenceEventStatus,
    ReasonCode,
    infer_forced_bets,
    initialize_hand_inference_state,
    update_hand_inference_state,
)


def test_forced_bets_derives_sb_from_bb() -> None:
    state = initialize_hand_inference_state(
        hand_id="fb-1",
        seat_to_player={1: "A", 2: "B"},
        sb_seat=1,
        bb_seat=2,
        bb_amount=100,
    )

    report = infer_forced_bets(state, confirmed_blind_ratio=(1, 2))

    assert report["sb_derived"] is True
    assert state.sb_amount == 50
    assert state.field_confidence["sb_amount"].status == ConfidenceStatus.DERIVED
    assert state.field_confidence["sb_amount"].reason_codes == [ReasonCode.DERIVED_FROM_BLIND_RATIO]
    derived_sb = [ev for ev in state.derived_events if ev.event_type == "posts_small_blind"]
    assert len(derived_sb) == 1
    assert derived_sb[0].seat_no == 1
    assert derived_sb[0].amount == 50


def test_forced_bets_derives_ante_and_generates_missing_ante_events() -> None:
    state = initialize_hand_inference_state(
        hand_id="fb-2",
        seat_to_player={1: "A", 2: "B", 3: "C"},
        start_pot=90,
        sb_amount=10,
        bb_amount=20,
    )

    update_hand_inference_state(
        state,
        InferenceEvent(
            event_type="posts_ante",
            street="preflop",
            actor="A",
            seat_no=1,
            amount=20,
            status=InferenceEventStatus.CONFIRMED,
        ),
    )

    report = infer_forced_bets(state, allow_personal_ante_events=True)

    assert report["ante_derived"] is True
    assert state.ante_amount == 20
    assert report["forced_ante_events_added"] == 2
    derived_antes = [ev for ev in state.derived_events if ev.event_type == "posts_ante"]
    assert {ev.seat_no for ev in derived_antes} == {2, 3}


def test_forced_bets_derives_active_player_count_from_forced_math() -> None:
    state = initialize_hand_inference_state(
        hand_id="fb-3",
        seat_to_player={1: "A", 2: "B", 3: "C", 4: "D"},
        start_pot=70,
        sb_amount=10,
        bb_amount=20,
        ante_amount=10,
    )
    state.active_player_count = None
    state.active_seats = set()

    report = infer_forced_bets(state, allow_personal_ante_events=True)

    assert report["active_player_count_derived"] is True
    assert state.active_player_count == 4
    assert report["forced_ante_events_added"] == 4


def test_forced_bets_guardrail_marks_ambiguous_on_non_integer_ante_math() -> None:
    state = initialize_hand_inference_state(
        hand_id="fb-4",
        seat_to_player={1: "A", 2: "B", 3: "C"},
        start_pot=95,
        sb_amount=10,
        bb_amount=20,
    )

    report = infer_forced_bets(state)

    assert state.ante_amount is None
    assert "residual_not_divisible_by_active_count" in report["ambiguous_flags"]
    assert any(
        ReasonCode.FORCED_GUARDRAIL_RESIDUAL_NONZERO in ev.reason_codes
        for ev in state.ambiguous_events
        if ev.event_type == "forced_bet_inference_ambiguous"
    )

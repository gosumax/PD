from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.inference import (
    ConfidenceStatus,
    DerivedEvent,
    InferenceEvent,
    InferenceEventStatus,
    ReasonCode,
    check_event_legality_skeleton,
    initialize_hand_inference_state,
    set_field_confidence,
    update_hand_inference_state,
)


def test_initialize_hand_inference_state() -> None:
    state = initialize_hand_inference_state(
        hand_id="h-1",
        street="preflop",
        start_pot=150,
        seat_to_player={1: "A", 2: "B", 3: "C"},
    )

    assert state.hand_id == "h-1"
    assert state.street == "preflop"
    assert state.start_pot == 150
    assert state.current_pot == 150
    assert state.active_seats == {1, 2, 3}
    assert state.folded_seats == set()
    assert state.confirmed_events == []
    assert state.derived_events == []
    assert state.ambiguous_events == []


def test_update_state_writes_confirmed_derived_ambiguous_events() -> None:
    state = initialize_hand_inference_state(hand_id="h-2", seat_to_player={1: "A", 2: "B", 3: "C"})

    confirmed = InferenceEvent(
        event_type="posts_big_blind",
        actor="B",
        seat_no=2,
        amount=100,
        status=InferenceEventStatus.CONFIRMED,
    )
    derived = DerivedEvent(
        event_type="posts_small_blind",
        actor="A",
        seat_no=1,
        amount=50,
    )
    ambiguous = InferenceEvent(
        event_type="calls",
        actor="C",
        seat_no=3,
        amount=100,
        status=InferenceEventStatus.AMBIGUOUS,
    )

    update_hand_inference_state(state, confirmed)
    update_hand_inference_state(state, derived)
    update_hand_inference_state(state, ambiguous)

    assert len(state.confirmed_events) == 1
    assert len(state.derived_events) == 1
    assert len(state.ambiguous_events) == 1
    assert state.confirmed_events[0].status == InferenceEventStatus.CONFIRMED
    assert state.derived_events[0].status == InferenceEventStatus.DERIVED
    assert state.ambiguous_events[0].status == InferenceEventStatus.AMBIGUOUS


def test_reason_code_storage_for_event_and_field_confidence() -> None:
    state = initialize_hand_inference_state(hand_id="h-3", seat_to_player={1: "A", 2: "B"})

    derived = DerivedEvent(
        event_type="posts_ante",
        actor="A",
        seat_no=1,
        amount=10,
        reason_codes=[ReasonCode.DERIVED_FROM_START_POT],
    )
    ev = update_hand_inference_state(state, derived)
    set_field_confidence(
        state,
        "ante_amount",
        status=ConfidenceStatus.DERIVED,
        score=0.81,
        reason_codes=[ReasonCode.DERIVED_FROM_START_POT],
    )

    assert ev.reason_codes == [ReasonCode.DERIVED_FROM_START_POT]
    assert state.field_confidence["ante_amount"].reason_codes == [ReasonCode.DERIVED_FROM_START_POT]


def test_legality_skeleton_behavior() -> None:
    state = initialize_hand_inference_state(hand_id="h-4", seat_to_player={1: "A", 2: "B"})
    state.folded_seats.add(2)
    state.active_seats.discard(2)

    negative = InferenceEvent(
        event_type="calls",
        actor="A",
        seat_no=1,
        amount=-10,
        status=InferenceEventStatus.DERIVED,
    )
    folded_actor = InferenceEvent(
        event_type="bets",
        actor="B",
        seat_no=2,
        amount=20,
        status=InferenceEventStatus.DERIVED,
    )
    neutral = InferenceEvent(
        event_type="checks",
        actor="A",
        seat_no=1,
        status=InferenceEventStatus.DERIVED,
    )

    negative_result = check_event_legality_skeleton(state, negative)
    folded_result = check_event_legality_skeleton(state, folded_actor)
    neutral_result = check_event_legality_skeleton(state, neutral)

    assert negative_result.is_legal is False
    assert ReasonCode.LEGALITY_NEGATIVE_AMOUNT in negative_result.reason_codes

    assert folded_result.is_legal is False
    assert ReasonCode.LEGALITY_ACTOR_ALREADY_FOLDED in folded_result.reason_codes

    assert neutral_result.is_legal is True
    assert ReasonCode.LEGALITY_CHECK_SKIPPED_SKELETON in neutral_result.reason_codes

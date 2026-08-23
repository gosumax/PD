from copy import deepcopy

from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus


def _round(*, stacks=None) -> BettingRound:
    return BettingRound(
        ("A", "B", "C"),
        street="flop",
        stacks=stacks or {"A": 1000, "B": 1000, "C": 1000},
        action_order=("A", "B", "C"),
        first_actor="A",
        enforce_action_order=True,
        minimum_open_size=100,
    )


def test_out_of_turn_direct_claim_is_rejected_without_mutating_round():
    model = _round()
    before = model.public()

    result = model.apply(SemanticType.BET, "B", 100)

    assert result.status is ValidationStatus.CONTRADICTED
    assert model.public() == before


def test_impossible_call_amount_is_rejected_transactionally():
    model = _round()
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED
    before = model.public()

    result = model.apply(SemanticType.CALL, "B", 150)

    assert result.status is ValidationStatus.CONTRADICTED
    assert model.public() == before


def test_contribution_above_remaining_stack_never_clamps_and_advances():
    model = _round(stacks={"A": 80, "B": 1000, "C": 1000})
    before = model.public()

    result = model.apply(SemanticType.BET, "A", 100)

    assert result.status is ValidationStatus.CONTRADICTED
    assert result.contradictions[0]["code"] == "contribution_exceeds_available_stack"
    assert model.public() == before


def test_false_all_in_label_with_chips_behind_is_diagnostic_only():
    model = _round(stacks={"A": 500, "B": 1000, "C": 1000})
    before = model.public()

    result = model.apply(SemanticType.BET_ALL_IN, "A", 100)

    assert result.status is ValidationStatus.CONTRADICTED
    assert model.public() == before


def test_missing_call_amount_is_unresolved_without_advancing_state():
    model = _round()
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.CALL, "B", None)

    assert result.status is ValidationStatus.UNRESOLVED
    assert result.unresolved[0]["code"] == "call_amount_missing"
    assert model.__dict__ == before
    assert model.next_actor() == "B"
    assert model.pending_responders == {"B", "C"}
    assert model.players["B"].street_contribution == 0
    assert model.closed is False


def test_missing_bet_amount_is_unresolved_without_actor_or_round_progress():
    model = _round()
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.BET, "A", None)

    assert result.status is ValidationStatus.UNRESOLVED
    assert result.unresolved[0]["code"] == "bet_amount_missing"
    assert model.__dict__ == before
    assert model._last_actor is None
    assert model._first_action_seen is False
    assert model.next_actor() == "A"


def test_missing_raise_to_amount_is_unresolved_without_state_advancement():
    model = _round()
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 200).status is ValidationStatus.SUPPORTED
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.RAISE_TO, "C", None)

    assert result.status is ValidationStatus.UNRESOLVED
    assert result.unresolved[0]["code"] == "raise_to_amount_missing"
    assert model.__dict__ == before
    assert model.next_actor() == "C"


def test_short_all_in_with_unknown_stack_is_unresolved_and_transactional():
    model = _round(stacks={"A": None, "B": None, "C": None})
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.BET_ALL_IN, "A", 50)

    assert result.status is ValidationStatus.UNRESOLVED
    assert result.unresolved[0]["code"] == "all_in_stack_unknown"
    assert model.__dict__ == before
    assert model.players["A"].all_in is False
    assert model.players["A"].can_act is True
    assert model.players["A"].street_contribution == 0
    assert model.next_actor() == "A"


def test_short_call_all_in_with_unknown_stack_is_transactional():
    model = _round(stacks={"A": 1000, "B": None, "C": 1000})
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.CALL_ALL_IN, "B", 150)

    assert result.status is ValidationStatus.UNRESOLVED
    assert any(
        row["code"] == "short_call_all_in_stack_unknown"
        for row in result.unresolved
    )
    assert model.__dict__ == before
    assert model.players["B"].street_contribution == 0
    assert model.players["B"].all_in is False
    assert model.players["B"].can_act is True
    assert model.pending_responders == {"B", "C"}
    assert model.next_actor() == "B"


def test_short_raise_to_all_in_with_unknown_stack_is_transactional():
    model = _round(stacks={"A": 1000, "B": 1000, "C": None})
    assert model.apply(SemanticType.BET, "A", 100).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 100).status is ValidationStatus.SUPPORTED
    before = deepcopy(model.__dict__)

    result = model.apply(SemanticType.RAISE_TO_ALL_IN, "C", 150)

    assert result.status is ValidationStatus.UNRESOLVED
    assert any(row["code"] == "all_in_stack_unknown" for row in result.unresolved)
    assert model.__dict__ == before
    assert model.current_target == 100
    assert model.current_aggressor == "A"
    assert model.players["C"].street_contribution == 0
    assert model.players["C"].all_in is False
    assert model.players["C"].can_act is True
    assert model.reopen_blocked == before["reopen_blocked"]
    assert model.acted_since_full_raise == before["acted_since_full_raise"]
    assert model.pending_responders == {"C"}
    assert model.next_actor() == "C"


def test_unresolved_expected_actor_trace_records_unchanged_authoritative_state():
    model = _round()
    model.enable_expected_actor_trace(
        seat_by_actor={"A": 1, "B": 2, "C": 3}
    )
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED

    result = model.apply(SemanticType.CALL, "B", None)
    trace = model.expected_actor_trace()[-1]

    assert result.status is ValidationStatus.UNRESOLVED
    assert trace["action_disposition"] == "UNRESOLVED_STATE_UNCHANGED"
    assert trace["expected_actor_before_event"] == "B"
    assert trace["expected_actor_after"] == "B"
    assert trace["state_before"] == trace["state_after"]


def test_supported_call_still_advances_expected_actor_normally():
    model = _round()
    assert model.apply(SemanticType.BET, "A", 200).status is ValidationStatus.SUPPORTED

    result = model.apply(SemanticType.CALL, "B", 200)

    assert result.status is ValidationStatus.SUPPORTED
    assert model.players["B"].street_contribution == 200
    assert model.next_actor() == "C"

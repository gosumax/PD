from __future__ import annotations

from copy import deepcopy

from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.shadow_validation.reconstruction import (
    BettingRoundReconstructionEngine,
    ConsequenceActionResolver,
    DownstreamConsequence,
)


def _round(
    players: tuple[str, ...] = ("A", "B"),
    *,
    stacks: dict[str, int | None] | None = None,
    street: str = "flop",
    minimum: int = 100,
) -> BettingRound:
    return BettingRound(
        list(players),
        street=street,
        stacks=stacks or {actor: 2_000 for actor in players},
        action_order=list(players),
        first_actor=players[0],
        minimum_open_size=minimum,
    )


def _apply(
    model: BettingRound,
    action: SemanticType,
    actor: str,
    amount: int | None = None,
) -> None:
    result = model.apply(action, actor, amount)
    assert result.status is ValidationStatus.SUPPORTED, result.public()


def _rows(
    model: BettingRound,
    actor: str | None = None,
) -> list[dict[str, object]]:
    expected = actor or model.next_actor()
    assert expected is not None
    return BettingRoundReconstructionEngine.legal_hypotheses(model, expected)


def _classes(
    model: BettingRound,
    actor: str | None = None,
) -> set[str]:
    return {str(row["semantic_action"]) for row in _rows(model, actor)}


def _row(
    model: BettingRound,
    semantic_action: str,
    actor: str | None = None,
) -> dict[str, object]:
    return next(
        row for row in _rows(model, actor)
        if row["semantic_action"] == semantic_action
    )


def test_stage3_nothing_owed_has_check_bet_and_disjoint_all_in_bet() -> None:
    model = _round()

    assert _classes(model) == {"FOLD", "CHECK", "BET", "BET_ALL_IN"}
    assert _row(model, "FOLD")["reason_code"] == (
        "MODEL_POLICY_FOLD_ALLOWED_WITH_NOTHING_OWED"
    )
    assert _row(model, "BET")["maximum_amount"] == 1_999
    assert _row(model, "BET_ALL_IN")["amount"] == 2_000


def test_stage3_known_stack_exactly_minimum_bet_has_one_all_in_semantic() -> None:
    model = _round(stacks={"A": 100, "B": 2_000})

    assert _classes(model) == {"FOLD", "CHECK", "BET_ALL_IN"}
    assert _row(model, "BET_ALL_IN")["amount"] == 100


def test_stage3_preflop_facing_big_blind() -> None:
    model = _round(street="preflop")
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)

    assert model.next_actor() == "A"
    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"}
    assert _row(model, "CALL")["amount"] == 100
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 200


def test_stage3_limp_small_blind_complete_preserves_big_blind_option() -> None:
    model = _round(("UTG", "SB", "BB"), street="preflop")
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    _apply(model, SemanticType.CALL, "UTG", 100)
    _apply(model, SemanticType.CALL, "SB", 50)

    assert model.next_actor() == "BB"
    assert _classes(model) == {
        "FOLD", "CHECK", "RAISE_TO", "RAISE_TO_ALL_IN"
    }
    assert "CALL" not in _classes(model)


def test_stage3_facing_ordinary_bet() -> None:
    model = _round()
    _apply(model, SemanticType.BET, "A", 100)

    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"}
    assert _row(model, "CALL")["amount"] == 100
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 200


def test_stage3_facing_raise_uses_previous_contribution_and_minimum_raise() -> None:
    model = _round(("A", "B", "C"), street="preflop")
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    _apply(model, SemanticType.RAISE_TO, "A", 300)

    assert model.next_actor() == "B"
    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"}
    assert _row(model, "CALL")["amount"] == 300
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 500
    assert _row(model, "RAISE_TO")["maximum_raise_to"] == 1_999


def test_stage3_stack_smaller_than_call_has_only_fold_and_short_call_all_in() -> None:
    model = _round(stacks={"A": 2_000, "B": 300})
    _apply(model, SemanticType.BET, "A", 500)

    assert _classes(model) == {"FOLD", "CALL_ALL_IN"}
    assert _row(model, "CALL_ALL_IN")["amount"] == 300


def test_stage3_stack_equal_to_call_has_one_canonical_call_all_in() -> None:
    model = _round(stacks={"A": 2_000, "B": 500})
    _apply(model, SemanticType.BET, "A", 500)

    assert _classes(model) == {"FOLD", "CALL_ALL_IN"}
    assert _row(model, "CALL_ALL_IN")["amount"] == 500


def test_stage3_stack_between_call_and_minimum_raise_has_short_raise_all_in() -> None:
    model = _round(stacks={"A": 2_000, "B": 800})
    _apply(model, SemanticType.BET, "A", 500)

    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO_ALL_IN"}
    assert _row(model, "RAISE_TO_ALL_IN")["amount"] == 800
    assert _row(model, "RAISE_TO_ALL_IN")["short_raise"] is True


def test_stage3_exact_minimum_raise_cap_has_only_all_in_raise_semantic() -> None:
    model = _round(stacks={"A": 2_000, "B": 1_000})
    _apply(model, SemanticType.BET, "A", 500)

    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO_ALL_IN"}
    assert _row(model, "RAISE_TO_ALL_IN")["amount"] == 1_000
    assert _row(model, "RAISE_TO_ALL_IN")["full_raise"] is True


def test_stage3_partial_blind_contribution_is_included_in_raise_cap() -> None:
    model = _round(
        ("UTG", "SB", "BB"),
        stacks={"UTG": 2_000, "SB": 800, "BB": 2_000},
        street="preflop",
    )
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    _apply(model, SemanticType.RAISE_TO, "UTG", 300)

    assert model.next_actor() == "SB"
    assert _row(model, "CALL")["amount"] == 250
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 500
    assert _row(model, "RAISE_TO")["maximum_raise_to"] == 799
    assert _row(model, "RAISE_TO_ALL_IN")["amount"] == 800


def test_stage3_short_all_in_does_not_reopen_actor_who_already_acted() -> None:
    model = _round(
        ("A", "B", "C"),
        stacks={"A": 2_000, "B": 2_000, "C": 150},
    )
    _apply(model, SemanticType.BET, "A", 100)
    _apply(model, SemanticType.CALL, "B", 100)
    _apply(model, SemanticType.RAISE_TO_ALL_IN, "C", 150)

    assert model.next_actor() == "A"
    assert model.reopen_blocked == {"A", "B"}
    assert _classes(model) == {"FOLD", "CALL"}
    report = BettingRoundReconstructionEngine.legal_hypothesis_report(model, "A")
    excluded = {
        row["semantic_action"]: row["reason_code"]
        for row in report["excluded_action_classes"]
    }
    assert excluded["RAISE_TO"] == "SHORT_ALL_IN_DID_NOT_REOPEN_RAISE"
    assert excluded["RAISE_TO_ALL_IN"] == "SHORT_ALL_IN_DID_NOT_REOPEN_RAISE"


def test_stage3_short_all_in_preserves_raise_rights_for_unacted_player() -> None:
    model = _round(
        ("A", "B", "C", "D"),
        stacks={"A": 2_000, "B": 2_000, "C": 150, "D": 2_000},
    )
    _apply(model, SemanticType.BET, "A", 100)
    _apply(model, SemanticType.CALL, "B", 100)
    _apply(model, SemanticType.RAISE_TO_ALL_IN, "C", 150)

    assert model.next_actor() == "D"
    assert "D" not in model.reopen_blocked
    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"}
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 250


def test_stage3_full_all_in_raise_reopens_and_updates_minimum_raise() -> None:
    model = _round(
        ("A", "B", "C"),
        stacks={"A": 2_000, "B": 2_000, "C": 200},
    )
    _apply(model, SemanticType.BET, "A", 100)
    _apply(model, SemanticType.CALL, "B", 100)
    _apply(model, SemanticType.RAISE_TO_ALL_IN, "C", 200)

    assert model.next_actor() == "A"
    assert model.reopen_blocked == set()
    assert model.last_full_raise_size == 100
    assert _classes(model) == {"FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"}
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 300


def test_stage3_short_opening_all_in_keeps_full_minimum_bet_for_next_raise() -> None:
    model = _round(stacks={"A": 60, "B": 2_000}, minimum=100)
    _apply(model, SemanticType.BET_ALL_IN, "A", 60)

    assert model.last_full_raise_size is None
    assert model.next_actor() == "B"
    assert _row(model, "RAISE_TO")["minimum_raise_to"] == 160


def test_stage3_multiway_slot_uses_expected_actor_state_and_pending_order() -> None:
    model = _round(("A", "B", "C", "D"), street="preflop")
    model.observe_forced_bet(SemanticType.BIG_BLIND, "D", 100)
    _apply(model, SemanticType.RAISE_TO, "A", 300)
    _apply(model, SemanticType.CALL, "B", 300)

    slot = BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="multiway",
        seat_by_actor={"A": 1, "B": 2, "C": 3, "D": 4},
        action_order_index=2,
    )

    assert slot is not None
    assert slot.actor == "C"
    assert slot.pending_responders_before == ["C", "D"]
    assert {row["semantic_action"] for row in slot.legal_action_hypotheses} == {
        "FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN"
    }


def test_stage3_pending_responder_diagnostic_keeps_betting_not_name_order() -> None:
    model = _round(("Z", "A", "M"))

    slot = BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="ordered",
        seat_by_actor={"Z": 1, "A": 2, "M": 3},
        action_order_index=0,
    )

    assert slot is not None
    assert slot.actor == "Z"
    assert slot.pending_responders_before == ["Z", "A", "M"]


def test_stage3_folded_and_all_in_players_have_no_voluntary_hypotheses() -> None:
    folded = _round()
    _apply(folded, SemanticType.FOLD, "A")
    folded_report = BettingRoundReconstructionEngine.legal_hypothesis_report(
        folded, "A"
    )
    assert folded_report["legal_action_hypotheses"] == []
    assert {
        row["reason_code"] for row in folded_report["excluded_action_classes"]
    } == {"ACTOR_ALREADY_FOLDED"}

    all_in = _round(stacks={"A": 100, "B": 2_000})
    _apply(all_in, SemanticType.BET_ALL_IN, "A", 100)
    all_in_report = BettingRoundReconstructionEngine.legal_hypothesis_report(
        all_in, "A"
    )
    assert all_in_report["legal_action_hypotheses"] == []
    assert {
        row["reason_code"] for row in all_in_report["excluded_action_classes"]
    } == {"ACTOR_ALREADY_ALL_IN"}


def test_stage3_unknown_stack_preserves_all_possible_facing_bet_classes() -> None:
    model = _round(stacks={"A": 2_000, "B": None})
    _apply(model, SemanticType.BET, "A", 500)

    assert _classes(model) == {
        "FOLD", "CALL", "CALL_ALL_IN", "RAISE_TO", "RAISE_TO_ALL_IN"
    }
    call_all_in = _row(model, "CALL_ALL_IN")
    raise_all_in = _row(model, "RAISE_TO_ALL_IN")
    assert call_all_in["legality"] == "LEGALITY_UNRESOLVED"
    assert call_all_in["amount"] is None
    assert call_all_in["minimum_amount"] == 1
    assert call_all_in["maximum_amount"] == 500
    assert raise_all_in["legality"] == "LEGALITY_UNRESOLVED"
    assert raise_all_in["amount"] is None
    assert raise_all_in["minimum_raise_to"] == 501


def test_stage3_unknown_stack_preserves_bet_and_all_in_bet_domains() -> None:
    model = _round(stacks={"A": None, "B": 2_000})

    assert _classes(model) == {"FOLD", "CHECK", "BET", "BET_ALL_IN"}
    assert _row(model, "BET")["maximum_amount"] is None
    assert _row(model, "BET_ALL_IN")["amount"] is None
    assert _row(model, "BET_ALL_IN")["legality"] == "LEGALITY_UNRESOLVED"


def test_stage3_unknown_exact_raise_amount_survives_as_legal_range() -> None:
    model = _round()
    _apply(model, SemanticType.BET, "A", 500)

    raise_row = _row(model, "RAISE_TO")
    assert raise_row["legality"] == "LEGAL"
    assert raise_row["sizing_status"] == "RANGE"
    assert "amount" not in raise_row
    assert raise_row["minimum_raise_to"] == 1_000
    assert raise_row["maximum_raise_to"] == 1_999


def test_stage3_closed_round_produces_no_mandatory_slot() -> None:
    model = _round()
    _apply(model, SemanticType.CHECK, "A")
    _apply(model, SemanticType.CHECK, "B")

    assert model.closed
    assert model.next_actor() is None
    assert BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="closed",
        seat_by_actor={"A": 1, "B": 2},
        action_order_index=2,
    ) is None


def test_stage3_hypothesis_generation_leaves_authoritative_state_unchanged() -> None:
    model = _round(("A", "B", "C"), street="preflop")
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    _apply(model, SemanticType.RAISE_TO, "A", 300)
    before = deepcopy(model.public())

    report = BettingRoundReconstructionEngine.legal_hypothesis_report(model, "B")

    assert report["legal_action_hypotheses"]
    assert model.public() == before


def test_stage3_legality_map_is_independent_from_evidence_candidate_filter() -> None:
    model = _round()
    resolution = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        consequence=DownstreamConsequence.NEXT_STREET,
    )
    slot = BettingRoundReconstructionEngine().materialize_slot(
        model,
        hand_id="no-ocr",
        seat_by_actor={"A": 1, "B": 2},
        action_order_index=0,
    )

    assert resolution.candidate_actions_before == []
    assert slot is not None
    assert {row["semantic_action"] for row in slot.legal_action_hypotheses} == {
        "FOLD", "CHECK", "BET", "BET_ALL_IN"
    }
    public = slot.public()
    assert public["legal_generation_contract"]["evidence_independent"] is True
    assert public["legal_hypothesis_diagnostic"]["legal_action_classes"] == [
        "FOLD", "CHECK", "BET", "BET_ALL_IN"
    ]
    assert public["excluded_action_classes"]

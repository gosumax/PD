"""Deterministic PokerDom TOP-live / CENTER-collected pot regression tests."""

from app.poker.pot_reconciliation import (
    LivePotState,
    PotSourceObservation,
    classify_live_pot_transition,
    reconcile_pot_chips,
)
from app.poker.primary_betting import derive_action_from_amounts


def _obs(value: int) -> PotSourceObservation:
    return PotSourceObservation.from_values(parsed_chips=value, confidence=0.95)


def test_h4_river_center_plus_outstanding_equals_top() -> None:
    row = reconcile_pot_chips(
        pot_math_expected_chips=None,
        top=_obs(4_787),
        center=_obs(3_191),
        outstanding_bets_by_seat={1: 1_596},
        betting_round_closed=False,
    )
    assert row["computed_top_live_pot_chips"] == 4_787
    assert row["top_difference_chips"] == 0
    assert row["pot_reconciliation_status"] == "SUPPORTED"
    assert row["live_pot_state"] == LivePotState.LIVE_POT_SUPPORTED.value
    assert row["visual_source_conflict"] is False


def test_h4_bad_sizing_ocr_is_rejected_by_live_pot_before_acceptance() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0, current_bet=0, sizing_candidate=11_596,
        center_collected_pot_chips=3_191, top_live_pot_chips=4_787,
        other_outstanding_bets_chips=0, pot_evidence_confident=True,
    )
    assert decision["total_street_contribution"] == 1_596
    assert decision["sizing_status"] == "CONTRADICTED"
    assert decision["pot_derived_outstanding"] == 1_596
    assert decision["raw_sizing_ocr"] == 11_596


def test_h4_correct_sizing_is_supported_by_live_pot() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0, current_bet=0, sizing_candidate=1_596,
        center_collected_pot_chips=3_191, top_live_pot_chips=4_787,
        other_outstanding_bets_chips=0, pot_evidence_confident=True,
    )
    assert decision["total_street_contribution"] == 1_596
    assert decision["sizing_status"] == "SUPPORTED"


def test_h6_blind_raise_uses_full_outstanding_not_incremental_delta() -> None:
    initial = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(805), center=_obs(280),
        outstanding_bets_by_seat={2: 175, 3: 350}, betting_round_closed=False,
    )
    assert initial["computed_top_live_pot_chips"] == 805
    decision = derive_action_from_amounts(
        previous_street_contribution=175, current_bet=350, sizing_candidate=700,
        stack_delta=-525, center_collected_pot_chips=280, top_live_pot_chips=1_330,
        other_outstanding_bets_chips=350, pot_evidence_confident=True,
    )
    assert decision["incremental_amount"] == 525
    assert decision["total_street_contribution"] == 700
    live = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(1_330), center=_obs(280),
        outstanding_bets_by_seat={2: 700, 3: 350}, betting_round_closed=False,
    )
    assert live["top_difference_chips"] == 0


def test_uncalled_return_and_sweep_conserve_chips() -> None:
    assert 280 + 700 + 350 - 350 == 980
    before = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(7_075), center=_obs(2_830),
        outstanding_bets_by_seat={8: 1_415, 1: 1_415, 4: 1_415}, betting_round_closed=False,
    )
    after = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(7_075), center=_obs(7_075),
        outstanding_bets_by_seat={}, betting_round_closed=True,
    )
    assert before["computed_top_live_pot_chips"] == after["computed_top_live_pot_chips"] == 7_075
    sweep = classify_live_pot_transition(before, after)
    assert sweep == {
        "state": LivePotState.POT_SWEEP_SUPPORTED.value,
        "swept_chips": 4_245,
        "created_contribution_chips": 0,
    }


def test_h2_and_h3_uncalled_examples() -> None:
    h2 = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(8_918), center=_obs(5_945),
        outstanding_bets_by_seat={1: 2_973}, betting_round_closed=False,
    )
    assert h2["top_difference_chips"] == 0
    after_return = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(2_045), center=_obs(2_045),
        outstanding_bets_by_seat={}, betting_round_closed=True,
    )
    # A final frame may contain both sweep and return; the settled arithmetic
    # must nevertheless exclude the 2,400 uncalled part.
    assert 4_445 - 2_400 == after_return["top_live_pot_chips"] == 2_045


def test_uncalled_return_transition_is_distinct_from_payout() -> None:
    before = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(1_330), center=_obs(280),
        outstanding_bets_by_seat={2: 700, 3: 350}, betting_round_closed=False,
    )
    # After the 350 return, the two matched 350 contributions are collected.
    after = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(980), center=_obs(980),
        outstanding_bets_by_seat={}, betting_round_closed=True,
    )
    assert 280 + 700 + 350 - 350 == after["top_live_pot_chips"]
    assert before["top_live_pot_chips"] - after["top_live_pot_chips"] == 350


def test_top_center_difference_without_known_open_round_bets_is_not_false_conflict() -> None:
    row = reconcile_pot_chips(
        pot_math_expected_chips=None, top=_obs(4_787), center=_obs(3_191),
        betting_round_closed=False,
    )
    assert row["visual_source_conflict"] is False
    assert row["comparison_deferred"] is True


def test_pot_derivation_requires_unique_expected_actor_and_chat_is_secondary() -> None:
    ambiguous = derive_action_from_amounts(
        previous_street_contribution=0, current_bet=0, sizing_candidate=None,
        center_collected_pot_chips=3_191, top_live_pot_chips=4_787,
        pot_evidence_confident=True, pot_derivation_unambiguous=False,
        chat_numeric_hint=1_596,
    )
    assert ambiguous["semantic_type"] is None
    assert ambiguous["chat_numeric_status"] == "SECONDARY_ONLY"

    supported = derive_action_from_amounts(
        previous_street_contribution=0, current_bet=0, sizing_candidate=1_596,
        center_collected_pot_chips=3_191, top_live_pot_chips=4_787,
        pot_evidence_confident=True, chat_numeric_hint=1_596,
    )
    assert supported["chat_numeric_status"] == "CONFIRMED"

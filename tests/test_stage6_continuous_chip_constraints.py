from __future__ import annotations

from copy import deepcopy

import pytest

from app.pipeline.hand_assembler import HandAssembler
from app.poker.canonical_hand_start import publish_canonical_hand_start_state
from app.poker.primary_betting import (
    apply_primary_betting_reconstruction,
    build_future_hand_stack_constraints,
)
from app.poker.settlement_boundary import PAYOUT_TYPES
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.math_engine import (
    ContinuousChipAccountingEngine,
    HypothesisChipConstraints,
    KnownChipEvent,
    TrustedChipAnchor,
)
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    ActionResolutionStatus,
    BettingRoundReconstructionEngine,
    ConsequenceActionResolver,
    DownstreamConsequence,
)


def _raised_heads_up(*, b_stack: int = 1_000) -> BettingRound:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": b_stack},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    assert model.apply(SemanticType.RAISE_TO, "A", 300).status is ValidationStatus.SUPPORTED
    return model


def _stack_constraint(
    model: BettingRound,
    *,
    actor: str,
    value: int,
    phase: str = "FUTURE_STACK",
    events: tuple[KnownChipEvent, ...] = (),
    trusted: bool = True,
    confidence: float = 1.0,
    complete_accounting: bool = True,
    unknown_intervening_event: bool = False,
    identity_continuity_proven: bool = True,
    single_missing_action: bool = True,
) -> HypothesisChipConstraints:
    return HypothesisChipConstraints(
        hand_id="generic-stage6-hand",
        epoch_id="generic-stage6-epoch",
        street=model.street,
        actor=actor,
        seat=model.action_order.index(actor) + 1,
        canonical_start_stack=1_000,
        single_missing_action=single_missing_action,
        anchors=(
            TrustedChipAnchor(
                anchor_id=f"anchor:{actor}:{phase}",
                kind="STACK",
                value=value,
                actor=actor,
                seat=model.action_order.index(actor) + 1,
                phase=phase,
                trusted=trusted,
                confidence=confidence,
                complete_accounting=complete_accounting,
                unknown_intervening_event=unknown_intervening_event,
                identity_continuity_proven=identity_continuity_proven,
                intervening_events=events,
            ),
        ),
    )


def _pot_constraint(
    model: BettingRound,
    *,
    actor: str,
    value: int,
    trusted: bool = True,
    confidence: float = 1.0,
    timing_proven: bool = True,
    complete_accounting: bool = True,
) -> HypothesisChipConstraints:
    return HypothesisChipConstraints(
        hand_id="generic-stage6-pot",
        street=model.street,
        actor=actor,
        anchors=(
            TrustedChipAnchor(
                anchor_id="trusted-pot-anchor",
                kind="POT",
                value=value,
                phase="STREET_TRANSITION_POT",
                trusted=trusted,
                confidence=confidence,
                timing_proven=timing_proven,
                complete_accounting=complete_accounting,
            ),
        ),
    )


def test_stage6_a_future_trusted_stack_uniquely_proves_call() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="B", value=700)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.CALL
    ]
    assert result.resolved_sequence[0].incremental_amount == 200
    assert "MATH_UNIQUE_SURVIVOR" in result.reason_codes


def test_stage6_a_future_stack_accounts_for_known_later_debit() -> None:
    model = _raised_heads_up()
    later_debit = KnownChipEvent(
        event_id="later-debit:B:1",
        event_type="KNOWN_DEBIT",
        actor="B",
        amount=100,
    )
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=600,
                events=(later_debit,),
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    matching_anchor = next(
        anchor
        for audit in result.math_candidate_audits
        for anchor in audit.get("anchor_results") or []
        if anchor["status"] == ValidationStatus.SUPPORTED.value
    )
    assert matching_anchor["applied_stack_delta"] == -100


def test_stage6_b_future_trusted_stack_uniquely_proves_fold() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="B", value=900)],
        consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.FOLD
    ]


def test_stage6_c_future_stack_selects_supported_raise_and_all_in_sizes() -> None:
    ordinary = _raised_heads_up()
    ordinary_result = ConsequenceActionResolver().resolve(
        ordinary,
        evidence_by_actor={
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            )
        },
        chip_constraints=[
            _stack_constraint(ordinary, actor="B", value=500)
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )
    assert ordinary_result.resolved_sequence[0].semantic_type is SemanticType.RAISE_TO
    assert ordinary_result.resolved_sequence[0].amount_for_model == 500

    all_in = _raised_heads_up(b_stack=500)
    all_in_result = ConsequenceActionResolver().resolve(
        all_in,
        evidence_by_actor={
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            )
        },
        chip_constraints=[_stack_constraint(all_in, actor="B", value=0)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )
    assert (
        all_in_result.resolved_sequence[0].semantic_type
        is SemanticType.RAISE_TO_ALL_IN
    )
    assert all_in_result.resolved_sequence[0].amount_for_model == 500


def test_stage6_d_multiple_chip_consistent_hypotheses_remain_unresolved() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    constraints = [
        _stack_constraint(model, actor=actor, value=1_000)
        for actor in model.action_order
    ]
    result = ConsequenceActionResolver(max_solutions=64).resolve(
        model,
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []
    assert "MATH_MULTIPLE_SURVIVORS" in result.reason_codes
    assert len(result.surviving_sequences) > 1


def test_stage6_e_no_legal_hypothesis_matches_future_stack() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="B", value=850)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert result.resolved_sequence == []
    assert result.reason_codes == ["MATH_ZERO_SURVIVORS"]


def test_stage6_f_rejected_candidates_leave_authoritative_state_unchanged() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.public())
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="B", value=850)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert model.public() == before


def test_stage6_g_accepted_candidate_applies_exactly_once() -> None:
    model = _raised_heads_up()
    engine = BettingRoundReconstructionEngine()
    kwargs = {
        "hand_id": "stage6-exactly-once",
        "seat_by_actor": {"A": 1, "B": 2},
        "evidence_by_actor": {},
        "chip_constraints": [_stack_constraint(model, actor="B", value=700)],
        "consequence": DownstreamConsequence.NEXT_STREET,
    }
    first = engine.complete(model, **kwargs)
    after_first = deepcopy(model.public())
    second = engine.complete(model, **kwargs)

    assert len(first.resolved_sequence) == 1
    assert first.resolved_sequence[0].incremental_amount == 200
    assert model.players["B"].stack_remaining == 700
    assert second.resolved_sequence == []
    assert model.public() == after_first


def test_stage6_h_math_derived_action_reenters_fixpoint() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert model.apply(SemanticType.RAISE_TO, "A", 300).status is ValidationStatus.SUPPORTED

    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="stage6-fixpoint",
        seat_by_actor={"A": 1, "B": 2, "C": 3},
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(model, actor="B", value=700),
            _stack_constraint(model, actor="C", value=700),
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CALL,
        SemanticType.CALL,
    ]
    assert [row["iteration_index"] for row in completion.iteration_trace] == [1, 2]
    assert completion.transition_allowed is True


def test_stage6_i_ante_and_blinds_are_debited_exactly_once() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.ANTE, "A", 10)
    model.observe_forced_bet(SemanticType.ANTE, "B", 10)
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "A", 40)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100, level_amount=100)
    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="forced-exactly-once",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="A", value=890)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert completion.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert model.players["A"].stack_remaining == 890
    assert model.players["A"].total_hand_contribution == 110
    assert model.players["B"].stack_remaining == 890
    assert model.players["B"].total_hand_contribution == 110


def test_stage6_jk_short_blinds_preserve_actual_debit_and_full_bb_target() -> None:
    short_sb = BettingRound(
        ["A", "B"],
        stacks={"A": 40, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    short_sb.observe_forced_bet(SemanticType.SMALL_BLIND, "A", 40)
    short_sb.observe_forced_bet(
        SemanticType.BIG_BLIND, "B", 100, level_amount=100
    )
    assert short_sb.players["A"].stack_remaining == 0
    assert short_sb.players["A"].street_contribution == 40
    assert short_sb.current_target == 100

    short_bb = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 60},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    short_bb.observe_forced_bet(
        SemanticType.BIG_BLIND, "B", 60, level_amount=100
    )
    assert short_bb.players["B"].stack_remaining == 0
    assert short_bb.players["B"].street_contribution == 60
    assert short_bb.current_target == 100
    assert short_bb.minimum_open_size == 100


def test_stage6_l_uncalled_return_is_an_exactly_once_credit() -> None:
    model = _raised_heads_up()
    returned = KnownChipEvent(
        event_id="return:B:1",
        event_type="UNCALLED_BET_RETURNED",
        actor="B",
        amount=100,
    )
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=800,
                events=(returned,),
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    anchor = next(
        row
        for audit in result.math_candidate_audits
        for row in audit.get("anchor_results") or []
        if row["status"] == ValidationStatus.SUPPORTED.value
    )
    assert anchor["applied_stack_delta"] == 100
    assert anchor["applied_pot_delta"] == -100


def test_stage6_m_payout_is_credit_not_voluntary_contribution() -> None:
    model = _raised_heads_up()
    payout = KnownChipEvent(
        event_id="payout:B:1",
        event_type="WINS_MAIN_POT",
        actor="B",
        amount=500,
    )
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=1_200,
                events=(payout,),
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert result.resolved_sequence[0].incremental_amount == 200
    supported = [
        row
        for audit in result.math_candidate_audits
        for row in audit.get("anchor_results") or []
        if row["status"] == ValidationStatus.SUPPORTED.value
    ]
    assert supported[-1]["applied_stack_delta"] == 500
    assert supported[-1]["applied_pot_delta"] == -500


def test_stage6_n_short_all_in_candidate_uses_legal_stack_cap() -> None:
    model = _raised_heads_up(b_stack=250)
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="B", value=0)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL_ALL_IN
    assert result.resolved_sequence[0].incremental_amount == 150


def test_stage6_o_trusted_well_timed_pot_rejects_impossible_candidates() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                candidate_totals=(300, 500),
            ),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            ),
        },
        chip_constraints=[_pot_constraint(model, actor="B", value=1_000)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert result.resolved_sequence[0].semantic_type is SemanticType.RAISE_TO
    assert result.resolved_sequence[0].amount_for_model == 500
    assert any(
        rejection["reason_code"] == "MATH_POT_MISMATCH"
        for rejection in result.rejected_candidates
    )


def test_stage6_p_low_confidence_or_unsafe_pot_cannot_reject() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
            )
        },
        chip_constraints=[
            _pot_constraint(
                model,
                actor="B",
                value=9_999,
                confidence=0.40,
                timing_proven=False,
                complete_accounting=False,
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert not any(
        rejection["reason_code"] == "MATH_POT_MISMATCH"
        for rejection in result.rejected_candidates
    )


@pytest.mark.parametrize(
    ("event_type", "amount", "anchor_value"),
    [
        ("UNCALLED_RETURN", 100, 800),
        ("collected_main_pot", 500, 1_200),
    ],
)
def test_stage6_y_duplicate_return_and_payout_ids_apply_once(
    event_type: str,
    amount: int,
    anchor_value: int,
) -> None:
    model = _raised_heads_up()
    returned = KnownChipEvent(
        event_id="physical-settlement-row",
        event_type=event_type,
        actor="B",
        amount=amount,
    )
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=anchor_value,
                events=(returned, returned),
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert any(
        "physical-settlement-row" in anchor["duplicate_event_ids_ignored"]
        for audit in result.math_candidate_audits
        for anchor in audit.get("anchor_results") or []
    )


def test_stage6_q_unresolved_previous_hand_carry_is_quarantined_per_player() -> None:
    hand = {
        "stack_state": {"current_stacks": {"A": 900, "B": 800}},
        "primary_betting_report": {
            "mandatory_missing_action_slots": [
                {"actor": "B", "blocker": True}
            ]
        },
        "continuous_chip_math_report": {
            "carry_forward": {
                "safe": False,
                "players": [
                    {"actor": "A", "trusted": True},
                    {
                        "actor": "B",
                        "trusted": False,
                        "block_reason": "MATH_UNCLOSED_PREVIOUS_HAND_CARRY_BLOCKED",
                    },
                ],
            }
        },
    }
    carried = HandAssembler()._carry_stack_state_forward(
        hand, {"A": 1_000, "B": 1_000}
    )

    # Stage 5 already consumed the historical carry, so Stage 6 records its
    # stricter selection without rewriting that locked canonical input.
    assert carried == {"A": 900, "B": 800}
    decisions = {
        row["actor"]: row for row in hand["cross_hand_stack_carry"]["decisions"]
    }
    assert hand["cross_hand_stack_carry"]["stage6_selected_stacks"] == {"A": 900}
    assert hand["cross_hand_stack_carry"]["rebuild_required_players"] == ["B"]
    assert decisions["B"]["decision"] == "MATH_UNCLOSED_PREVIOUS_HAND_CARRY_BLOCKED"
    assert decisions["A"]["decision"] == "MATHEMATICALLY_PROVEN_PLAYER_CARRY"


def test_stage6_r_mathematically_closed_previous_hand_may_carry() -> None:
    hand = {
        "stack_state": {"current_stacks": {"A": 900, "B": 800}},
        "primary_betting_report": {"mandatory_missing_action_slots": []},
        "continuous_chip_math_report": {
            "carry_forward": {
                "safe": True,
                "players": [
                    {"actor": "A", "trusted": True},
                    {"actor": "B", "trusted": True},
                ],
            }
        },
    }

    assert HandAssembler()._carry_stack_state_forward(hand, {}) == {
        "A": 900,
        "B": 800,
    }
    assert hand["cross_hand_stack_carry"]["stage6_selected_stacks"] == {
        "A": 900,
        "B": 800,
    }


def test_stage6_q_locked_carry_is_excluded_from_new_carry_authority() -> None:
    hand = {
        "hand_id": "generic-stage6-quarantined-carry",
        "authoritative_epoch_id": "generic-stage6-quarantined-carry",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "button_seat": 1,
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1_000, "B": 1_000, "C": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "B",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 50,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 1,
                    "source_frame_index": 10,
                    "raw_line": "B posts small blind 50",
                },
            },
            {
                "event_type": "posts_big_blind",
                "actor": "C",
                "actor_seat": 3,
                "actor_resolved": True,
                "amount": 100,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 2,
                    "source_frame_index": 20,
                    "raw_line": "C posts big blind 100",
                },
            },
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "winner_events": [],
        "uncalled_bet_returned_events": [],
        "stage6_previous_hand_carry_projection": {
            "source_hand_id": "prior-generic-hand",
            "blocked_players": ["A"],
            "fresh_current_hand_players": [],
            "canonical_start_rewritten": False,
        },
    }
    canonical = publish_canonical_hand_start_state(hand)
    fingerprint = canonical["fingerprint"]

    primary = apply_primary_betting_reconstruction(hand, anchors=[])
    math = ContinuousChipAccountingEngine().analyze_hand(hand)

    assert hand["canonical_hand_start_state"]["fingerprint"] == fingerprint
    assert canonical["starting_stacks_pre_forced"]["A"] == 1_000
    betting_players = primary["betting_round_start_state"][
        "state_after_forced_bets"
    ]["players"]
    assert betting_players["A"]["stack_remaining"] is None
    assert betting_players["B"]["stack_remaining"] == 950
    assert betting_players["C"]["stack_remaining"] == 900
    assert primary["stage6_previous_hand_carry_quarantine"]["blocked_players"] == [
        "A"
    ]
    assert primary["stage6_previous_hand_carry_quarantine"][
        "stage6_effective_starting_stacks"
    ]["A"] is None
    assert math["math_start_state"]["monetary_calculation_stacks"]["A"] is None
    assert next(
        row
        for row in math["starting_stack_decisions"]
        if row["actor"] == "A"
    )["decision"] == "math_unclosed_previous_hand_carry_blocked"
    assert any(
        row.get("code") == "math_unclosed_previous_hand_carry_blocked"
        for row in math["diagnostics"]
    )
    carry_by_actor = {
        row["actor"]: row for row in math["carry_forward"]["players"]
    }
    assert carry_by_actor["A"]["trusted"] is False
    assert carry_by_actor["B"]["trusted"] is True
    assert carry_by_actor["C"]["trusted"] is True


def test_stage6_s_seat_occupant_change_blocks_future_hand_constraint() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=700,
                phase="NEXT_HAND_FUTURE_STACK",
                identity_continuity_proven=False,
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []
    assert any(
        "MATH_IDENTITY_CONTINUITY_UNPROVEN" in audit.get("reason_codes", [])
        or any(
            "MATH_IDENTITY_CONTINUITY_UNPROVEN" in row.get("reason_codes", [])
            for row in audit.get("anchor_projections") or []
        )
        for audit in result.math_candidate_audits
    )


def test_stage6_t_next_hand_stack_uniquely_proves_prior_action() -> None:
    model = _raised_heads_up()
    previous_hand = {
        "hand_id": "generic-previous-hand",
        "authoritative_epoch_id": "generic-previous-hand",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 1_000},
        "forced_bets": [],
        "primary_betting_events": [],
        "primary_betting_report": {
            "mandatory_missing_action_slots": [
                {
                    "actor": "B",
                    "seat": 2,
                    "street": "preflop",
                    "action_order_index": 0,
                    "blocker": True,
                }
            ]
        },
    }
    next_hand = {
        "hand_id": "generic-next-hand",
        "authoritative_epoch_id": "generic-next-hand",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 700},
        "forced_bets": [],
        "hand_start_stack_baseline": {
            "seats": {
                2: {
                    "nickname": "B",
                    "baseline_value": 700,
                    "observed_visual_stack": 700,
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "confidence": "high",
                    "carry_from_previous_hand": False,
                }
            }
        },
    }
    publish_canonical_hand_start_state(previous_hand)
    publish_canonical_hand_start_state(next_hand)
    constraints, constraint_report = build_future_hand_stack_constraints(
        previous_hand, next_hand
    )

    assert constraint_report["constraint_count"] == 1
    assert constraints[0].anchors[0].phase == "NEXT_HAND_FUTURE_STACK"
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL


def test_stage6_u_next_hand_stack_with_multiple_survivors_stays_unresolved() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    constraints = [
        _stack_constraint(
            model,
            actor=actor,
            value=1_000,
            phase="NEXT_HAND_FUTURE_STACK",
        )
        for actor in model.action_order
    ]
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert "MATH_MULTIPLE_SURVIVORS" in result.reason_codes


def test_stage6_v_one_uncertain_player_does_not_erase_unrelated_stack() -> None:
    engine = ContinuousChipAccountingEngine()
    hand = {
        "hand_id": "player-scoped",
        "authoritative_epoch_id": "player-scoped",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "uncalled_bet_returned_events": [],
        "winner_events": [],
    }
    publish_canonical_hand_start_state(hand)
    report = engine.analyze_hand(hand, uncertain_players=["B"])
    carries = {row["actor"]: row for row in report["carry_forward"]["players"]}

    assert carries["A"]["trusted"] is True
    assert carries["B"]["trusted"] is False
    assert report["carry_forward"]["safe"] is False


def test_stage6_w_direct_semantic_is_preserved_on_math_conflict() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.public())
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                evidence=("DIRECT_PRIMARY",),
            )
        },
        chip_constraints=[_stack_constraint(model, actor="B", value=900)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert model.public() == before
    assert any(row["semantic_type"] == "CALL" for row in result.evidence)


def test_stage6_x_locked_canonical_start_fingerprint_is_unchanged() -> None:
    hand = {
        "hand_id": "canonical-parity-stage6",
        "authoritative_epoch_id": "canonical-parity-stage6",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "A",
                "actor_seat": 1,
                "actor_resolved": True,
                "amount": 50,
                "parse_confidence": 0.99,
                "source": {"event_index": 1, "source_frame_index": 10},
            },
            {
                "event_type": "posts_big_blind",
                "actor": "B",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 100,
                "parse_confidence": 0.99,
                "source": {"event_index": 2, "source_frame_index": 20},
            },
        ],
    }
    canonical = publish_canonical_hand_start_state(hand)
    before = deepcopy(canonical)
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "A", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100, level_amount=100)
    BettingRoundReconstructionEngine().complete(
        model,
        hand_id="canonical-parity-stage6",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={},
        chip_constraints=[_stack_constraint(model, actor="A", value=900)],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert hand["canonical_hand_start_state"] == before
    assert hand["canonical_hand_start_state"]["fingerprint"] == before["fingerprint"]


def test_stage6_z_constraint_cannot_leak_across_streets() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.public())
    wrong_street = _stack_constraint(model, actor="B", value=700)
    wrong_street = HypothesisChipConstraints(
        **{**wrong_street.__dict__, "street": "flop"}
    )
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[wrong_street],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []
    assert model.public() == before


def _future_bridge_hands(
    *,
    next_stack: int,
    primary_events: tuple[dict, ...] = (),
    winner_events: tuple[dict, ...] = (),
    returned_events: tuple[dict, ...] = (),
    next_actor: str = "B",
) -> tuple[dict, dict]:
    previous = {
        "hand_id": "bridge-previous",
        "authoritative_epoch_id": "bridge-previous",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 1_000},
        "forced_bets": [],
        "primary_betting_events": [deepcopy(row) for row in primary_events],
        "winner_events": [deepcopy(row) for row in winner_events],
        "uncalled_bet_returned_events": [
            deepcopy(row) for row in returned_events
        ],
        "primary_betting_report": {
            "mandatory_missing_action_slots": [
                {
                    "actor": "B",
                    "seat": 2,
                    "street": "preflop",
                    "action_order_index": 0,
                    "blocker": True,
                }
            ]
        },
    }
    following = {
        "hand_id": "bridge-next",
        "authoritative_epoch_id": "bridge-next",
        "seat_map": {1: "A", 2: next_actor},
        "active_players_at_hand_start": ["A", next_actor],
        "starting_stacks": {"A": 1_000, next_actor: next_stack},
        "forced_bets": [],
        "hand_start_stack_baseline": {
            "seats": {
                2: {
                    "nickname": next_actor,
                    "baseline_value": next_stack,
                    "observed_visual_stack": next_stack,
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "confidence": "high",
                    "carry_from_previous_hand": False,
                }
            }
        },
    }
    publish_canonical_hand_start_state(previous)
    publish_canonical_hand_start_state(following)
    return previous, following


def test_stage6_fresh_current_hand_stack_supersedes_blocked_carry() -> None:
    hand = {
        "hand_id": "fresh-overrides-carry",
        "authoritative_epoch_id": "fresh-overrides-carry",
        "seat_map": {1: "A", 2: "B"},
        "button_seat": 1,
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 800, "B": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "A",
                "actor_seat": 1,
                "actor_resolved": True,
                "amount": 50,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 1,
                    "source_frame_index": 10,
                    "raw_line": "A posts small blind 50",
                },
            },
            {
                "event_type": "posts_big_blind",
                "actor": "B",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 100,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 2,
                    "source_frame_index": 20,
                    "raw_line": "B posts big blind 100",
                },
            },
        ],
        "stage6_previous_hand_carry_projection": {
            "blocked_players": ["A"],
            "fresh_current_hand_players": ["A"],
            "historical_calculated_stacks": {"A": 400},
            "stage6_effective_reconstruction_stacks": {"A": None},
        },
    }
    fingerprint = publish_canonical_hand_start_state(hand)["fingerprint"]

    report = apply_primary_betting_reconstruction(hand, anchors=[])

    assert report["stage6_previous_hand_carry_quarantine"]["blocked_players"] == []
    assert report["stage6_previous_hand_carry_quarantine"][
        "stage6_effective_starting_stacks"
    ]["A"] == 800
    assert report["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]["A"]["stack_remaining"] == 750
    assert hand["canonical_hand_start_state"]["fingerprint"] == fingerprint


def test_stage6_closed_carry_seeds_real_reconstruction_model() -> None:
    hand = {
        "hand_id": "closed-carry",
        "authoritative_epoch_id": "closed-carry",
        "seat_map": {1: "A", 2: "B"},
        "button_seat": 1,
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 900, "B": 800},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "A",
                "actor_seat": 1,
                "actor_resolved": True,
                "amount": 50,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 1,
                    "source_frame_index": 10,
                    "raw_line": "A posts small blind 50",
                },
            },
            {
                "event_type": "posts_big_blind",
                "actor": "B",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 100,
                "parse_confidence": 0.99,
                "source": {
                    "event_index": 2,
                    "source_frame_index": 20,
                    "raw_line": "B posts big blind 100",
                },
            },
        ],
        "stage6_previous_hand_carry_projection": {
            "blocked_players": [],
            "fresh_current_hand_players": [],
            "stage6_selected_stacks": {"A": 900, "B": 800},
        },
    }
    publish_canonical_hand_start_state(hand)

    report = apply_primary_betting_reconstruction(hand, anchors=[])

    players = report["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]
    assert players["A"]["stack_remaining"] == 850
    assert players["B"]["stack_remaining"] == 700


def test_stage6_future_stack_uses_stage5_post_ante_normalized_value() -> None:
    previous, following = _future_bridge_hands(next_stack=7_700)
    following.pop("canonical_hand_start_state")
    following["starting_stack_normalization"] = {
        "seats": {
            2: {
                "nickname": "B",
                "observed_stack": 7_700,
                "math_seed": 8_000,
                "trusted": True,
            }
        }
    }
    following["hand_start_stack_baseline"]["seats"][2].update(
        {
            "observation_semantics": "post_ante_reflection_unresolved",
            "observed_visual_stack": 7_700,
        }
    )
    publish_canonical_hand_start_state(following)

    constraints, report = build_future_hand_stack_constraints(
        previous, following
    )

    assert report["constraint_count"] == 1
    assert constraints[0].anchors[0].value == 8_000
    assert constraints[0].anchors[0].source == (
        "fresh_next_hand_canonical_pre_forced_stack"
    )


@pytest.mark.parametrize("semantic_action", ["CHECK", "FOLD"])
def test_stage6_future_bridge_treats_passive_action_as_known_zero_delta(
    semantic_action: str,
) -> None:
    previous, following = _future_bridge_hands(
        next_stack=700,
        primary_events=(
            {
                "primary_event_id": f"later-{semantic_action.lower()}",
                "actor": "B",
                "semantic_action": semantic_action,
                "status": "SUPPORTED",
                "street": "preflop",
            },
        ),
    )

    constraints, report = build_future_hand_stack_constraints(previous, following)
    event = constraints[0].anchors[0].intervening_events[0]

    assert report["decisions"][0]["decision"] == (
        "FUTURE_HAND_STACK_CONSTRAINT_READY"
    )
    assert constraints[0].anchors[0].unknown_intervening_event is False
    assert ContinuousChipAccountingEngine._event_deltas(event) == (0, 0)


@pytest.mark.parametrize(
    "event_type",
    [
        "collected_main_pot",
        "collected_side_pot",
        "collected_main_pot_with_hand",
    ],
)
def test_stage6_real_production_payout_names_credit_future_stack(
    event_type: str,
) -> None:
    previous, following = _future_bridge_hands(
        next_stack=1_200,
        winner_events=(
            {
                "settlement_event_id": f"settlement-{event_type}",
                "event_type": event_type,
                "actor": "B",
                "actor_seat": 2,
                "amount": 500,
                "street": "showdown",
                "settlement_status": "APPLIED",
            },
        ),
    )
    constraints, report = build_future_hand_stack_constraints(previous, following)
    model = _raised_heads_up()

    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert report["decisions"][0]["decision"] == (
        "FUTURE_HAND_STACK_CONSTRAINT_READY"
    )
    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert ContinuousChipAccountingEngine._event_deltas(
        constraints[0].anchors[0].intervening_events[0]
    ) == (500, -500)


def test_stage6_future_bridge_uncalled_return_credits_exactly_once() -> None:
    previous, following = _future_bridge_hands(
        next_stack=800,
        returned_events=(
            {
                "settlement_event_id": "return-once",
                "event_type": "uncalled_bet_returned",
                "actor": "B",
                "actor_seat": 2,
                "amount": 100,
                "street": "preflop",
                "settlement_status": "APPLIED",
            },
        ),
    )
    constraints, _ = build_future_hand_stack_constraints(previous, following)

    result = ConsequenceActionResolver().resolve(
        _raised_heads_up(),
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL


def test_stage6_already_applied_uncalled_return_enters_future_bridge_once() -> None:
    previous, following = _future_bridge_hands(
        next_stack=800,
        returned_events=(
            {
                "settlement_event_id": "already-return-once",
                "event_type": "uncalled_bet_returned",
                "actor": "B",
                "actor_seat": 2,
                "amount": 100,
                "street": "preflop",
                "settlement_status": "ALREADY_APPLIED",
            },
        ),
    )
    constraints, report = build_future_hand_stack_constraints(previous, following)

    result = ConsequenceActionResolver().resolve(
        _raised_heads_up(),
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert report["decisions"][0]["known_intervening_event_count"] == 1
    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL


@pytest.mark.parametrize("event_type", sorted(PAYOUT_TYPES))
def test_stage6_already_applied_payout_types_enter_future_bridge_once(
    event_type: str,
) -> None:
    previous, following = _future_bridge_hands(
        next_stack=1_200,
        winner_events=(
            {
                "settlement_event_id": f"already-{event_type}",
                "event_type": event_type,
                "actor": "B",
                "actor_seat": 2,
                "amount": 500,
                "street": "showdown",
                "settlement_status": "ALREADY_APPLIED",
            },
        ),
    )
    constraints, report = build_future_hand_stack_constraints(previous, following)

    result = ConsequenceActionResolver().resolve(
        _raised_heads_up(),
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert report["decisions"][0]["known_intervening_event_count"] == 1
    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL
    assert ContinuousChipAccountingEngine._event_deltas(
        constraints[0].anchors[0].intervening_events[0]
    ) == (500, -500)


def test_stage6_applied_and_already_applied_same_id_credit_only_once() -> None:
    shared = {
        "settlement_event_id": "shared-authoritative-payout",
        "event_type": "collected_main_pot",
        "actor": "B",
        "actor_seat": 2,
        "amount": 500,
        "street": "showdown",
    }
    previous, following = _future_bridge_hands(
        next_stack=1_200,
        winner_events=(
            {**shared, "settlement_status": "APPLIED"},
            {**shared, "settlement_status": "ALREADY_APPLIED"},
        ),
    )
    constraints, _ = build_future_hand_stack_constraints(previous, following)

    result = ConsequenceActionResolver().resolve(
        _raised_heads_up(),
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    supported_anchor = next(
        anchor
        for audit in result.math_candidate_audits
        for anchor in audit.get("anchor_results") or []
        if anchor["status"] == ValidationStatus.SUPPORTED.value
    )
    assert result.status is ActionResolutionStatus.DERIVED_MATH
    assert supported_anchor["applied_stack_delta"] == 500
    assert supported_anchor["duplicate_event_ids_ignored"] == [
        "shared-authoritative-payout"
    ]


def test_stage6_conflicting_applied_status_duplicates_make_bridge_unsafe() -> None:
    shared = {
        "settlement_event_id": "conflicting-authoritative-payout",
        "event_type": "collected_main_pot",
        "actor": "B",
        "actor_seat": 2,
        "street": "showdown",
    }
    previous, following = _future_bridge_hands(
        next_stack=1_200,
        winner_events=(
            {**shared, "amount": 500, "settlement_status": "APPLIED"},
            {
                **shared,
                "amount": 600,
                "settlement_status": "ALREADY_APPLIED",
            },
        ),
    )
    constraints, _ = build_future_hand_stack_constraints(previous, following)

    result = ConsequenceActionResolver().resolve(
        _raised_heads_up(),
        evidence_by_actor={},
        chip_constraints=constraints,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []
    assert any(
        "MATH_CONSTRAINT_UNSAFE" in audit.get("reason_codes", [])
        or any(
            "MATH_CONSTRAINT_UNSAFE" in anchor.get("reason_codes", [])
            for anchor in audit.get("anchor_projections") or []
        )
        or any(
            "MATH_CONSTRAINT_UNSAFE" in anchor.get("reason_codes", [])
            for anchor in audit.get("anchor_results") or []
        )
        for audit in result.math_candidate_audits
    )


def test_stage6_conflicting_duplicate_event_id_makes_constraint_unsafe() -> None:
    model = _raised_heads_up()
    conflicting = (
        KnownChipEvent("same-id", "collected_main_pot", "B", 500),
        KnownChipEvent("same-id", "collected_main_pot", "B", 600),
    )

    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        chip_constraints=[
            _stack_constraint(
                model,
                actor="B",
                value=1_200,
                events=conflicting,
            )
        ],
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []
    assert any(
        "MATH_CONSTRAINT_UNSAFE" in audit.get("reason_codes", [])
        or any(
            "MATH_CONSTRAINT_UNSAFE" in anchor.get("reason_codes", [])
            for anchor in audit.get("anchor_projections") or []
        )
        or any(
            "MATH_CONSTRAINT_UNSAFE" in anchor.get("reason_codes", [])
            for anchor in audit.get("anchor_results") or []
        )
        for audit in result.math_candidate_audits
    )


def test_stage6_unknown_intervening_monetary_event_fails_closed() -> None:
    previous, following = _future_bridge_hands(
        next_stack=700,
        primary_events=(
            {
                "primary_event_id": "unknown-money",
                "actor": "B",
                "semantic_action": "UNKNOWN_CHIP_TRANSFER",
                "incremental_amount": 25,
                "status": "SUPPORTED",
                "street": "preflop",
            },
        ),
    )

    constraints, report = build_future_hand_stack_constraints(previous, following)

    assert constraints[0].anchors[0].unknown_intervening_event is True
    assert constraints[0].anchors[0].complete_accounting is False
    assert report["decisions"][0]["decision"] == (
        "MATH_UNKNOWN_INTERVENING_EVENT"
    )


def test_stage6_future_constraint_is_player_scoped_not_whole_hand_scoped() -> None:
    previous, following = _future_bridge_hands(next_stack=700)
    previous["primary_betting_report"]["mandatory_missing_action_slots"].append(
        {
            "actor": "A",
            "seat": 1,
            "street": "preflop",
            "action_order_index": 0,
            "blocker": True,
        }
    )

    constraints, report = build_future_hand_stack_constraints(previous, following)

    by_actor = {row["actor"]: row for row in report["decisions"]}
    assert by_actor["B"]["decision"] == "FUTURE_HAND_STACK_CONSTRAINT_READY"
    assert any(constraint.actor == "B" for constraint in constraints)


def test_stage6_future_constraint_rejects_changed_seat_occupant() -> None:
    previous, following = _future_bridge_hands(
        next_stack=700,
        next_actor="C",
    )

    constraints, report = build_future_hand_stack_constraints(previous, following)

    assert constraints == []
    assert report["decisions"][0]["decision"] == (
        "MATH_IDENTITY_CONTINUITY_UNPROVEN"
    )

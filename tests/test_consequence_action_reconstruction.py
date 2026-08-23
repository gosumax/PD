from __future__ import annotations

from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    ActionHypothesis,
    ActionResolution,
    ActionResolutionReason,
    ActionResolutionStatus,
    BettingRoundReconstructionEngine,
    ConsequenceActionResolver,
    DownstreamConsequence,
)


def _heads_up(*, b_stack: int = 1_000) -> BettingRound:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": b_stack},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    applied = model.apply(SemanticType.RAISE_TO, "A", 300)
    assert not applied.contradictions
    return model


def test_call_is_derived_from_stack_contribution_and_next_street() -> None:
    model = _heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=900,
                stack_after=700,
                stack_delta=-200,
                stack_confirmed=True,
                sizing_total=300,
                action_roi_changed=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.CALL
    ]
    assert (
        ActionResolutionReason.DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE.value
        in result.reason_codes
    )


def test_fold_is_derived_from_unchanged_stack_and_uncontested_end() -> None:
    model = _heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=900,
                stack_after=900,
                stack_delta=0,
                stack_confirmed=True,
            )
        },
        consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert result.resolved_sequence[0].semantic_type is SemanticType.FOLD
    assert (
        ActionResolutionReason.DERIVED_FOLD_FROM_UNCHANGED_STACK_AND_UNCONTESTED_END.value
        in result.reason_codes
    )


def test_all_in_call_is_classified_from_zero_remaining_stack() -> None:
    model = _heads_up(b_stack=300)
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=200,
                stack_after=0,
                stack_delta=-200,
                stack_confirmed=True,
                visual_all_in=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert result.resolved_sequence[0].semantic_type is SemanticType.CALL_ALL_IN
    assert (
        ActionResolutionReason.DERIVED_ALL_IN_FROM_ZERO_REMAINING_STACK.value
        in result.reason_codes
    )


def test_raise_is_rejected_when_its_required_response_is_absent() -> None:
    model = _heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=900,
                stack_after=500,
                stack_delta=-400,
                stack_confirmed=True,
                sizing_total=500,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert any(
        row["reason_code"]
        == ActionResolutionReason.REJECTED_RAISE_MISSING_REQUIRED_RESPONSE.value
        for row in result.rejected_candidates
    )


def test_genuine_fold_or_check_ambiguity_remains_unresolved() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        street="flop",
        minimum_open_size=100,
    )
    evidence = {
        actor: ActionEvidence(
            actor=actor,
            seat=seat,
            stack_before=1_000,
            stack_after=1_000,
            stack_delta=0,
            stack_confirmed=True,
        )
        for seat, actor in enumerate(("A", "B", "C"), 1)
    }
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor=evidence,
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert len(result.surviving_sequences) > 1
    assert result.reason_codes == [
        ActionResolutionReason.UNRESOLVED_MULTIPLE_LEGAL_HYPOTHESES.value
    ]


def test_multiway_open_call_call_is_recovered_as_one_legal_sequence() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert not model.apply(SemanticType.RAISE_TO, "A", 300).contradictions
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                stack_before=1_000,
                stack_after=700,
                stack_delta=-300,
                stack_confirmed=True,
            ),
            "C": ActionEvidence(
                actor="C",
                stack_before=900,
                stack_after=700,
                stack_delta=-200,
                stack_confirmed=True,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.CALL,
        SemanticType.CALL,
    ]


def test_full_reraise_survives_only_when_original_raiser_response_is_observed() -> None:
    model = _heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                stack_before=900,
                stack_after=500,
                stack_delta=-400,
                stack_confirmed=True,
                sizing_total=500,
            ),
            "A": ActionEvidence(
                actor="A",
                stack_before=700,
                stack_after=500,
                stack_delta=-200,
                stack_confirmed=True,
                sizing_total=500,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.RAISE_TO,
        SemanticType.CALL,
    ]


def test_resolver_does_not_commit_candidate_with_unresolved_rules_application() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": None, "B": None},
        action_order=["A", "B"],
        first_actor="A",
        street="flop",
        minimum_open_size=100,
    )
    unresolved_probe = model.apply(SemanticType.BET_ALL_IN, "A", 50)
    assert unresolved_probe.status is ValidationStatus.UNRESOLVED
    assert model.next_actor() == "A"

    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "A": ActionEvidence(
                actor="A",
                sizing_total=50,
                action_roi_changed=True,
                visual_all_in=True,
            ),
            "B": ActionEvidence(
                actor="B",
                stack_before=1_000,
                stack_after=1_000,
                stack_delta=0,
                stack_confirmed=True,
            ),
        },
        consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert result.resolved_sequence == []
    assert any(
        row["candidate"] == SemanticType.BET_ALL_IN.value
        and row["reason_code"]
        == ActionResolutionReason.UNRESOLVED_INSUFFICIENT_EVIDENCE.value
        and row["details"]["validation_status"]
        == ValidationStatus.UNRESOLVED.value
        for row in result.rejected_candidates
    )


class _UnresolvedCandidateResolver:
    def resolve(self, model, **kwargs):
        actor = str(model.next_actor())
        hypothesis = ActionHypothesis(
            actor=actor,
            seat=1,
            semantic_type=SemanticType.BET_ALL_IN,
            amount_for_model=50,
            incremental_amount=50,
            contribution_before=0,
            contribution_after=50,
            current_bet_before=0,
            owed_before=0,
            stack_before=None,
            stack_after=None,
            evidence=("visual_all_in", "sizing_total"),
        )
        return ActionResolution(
            status=ActionResolutionStatus.DERIVED_MULTI_EVIDENCE,
            consequence=kwargs["consequence"],
            expected_actor=actor,
            resolved_sequence=[hypothesis],
        )


def test_reconstruction_engine_keeps_unresolved_candidate_as_blocker() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": None, "B": None},
        action_order=["A", "B"],
        first_actor="A",
        street="flop",
        minimum_open_size=100,
    )
    before = model.public()
    engine = BettingRoundReconstructionEngine(
        resolver=_UnresolvedCandidateResolver()
    )

    completion = engine.complete(
        model,
        hand_id="transactional-unresolved",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={},
        consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
    )

    assert completion.status is ActionResolutionStatus.UNRESOLVED
    assert completion.transition_allowed is False
    assert completion.round_closed is False
    assert completion.resolved_sequence == []
    assert len(completion.slots) == 1
    assert completion.slots[0].blocker is True
    assert completion.slots[0].final_resolution is None
    assert completion.slots[0].provenance == ActionResolutionStatus.UNRESOLVED.value
    assert completion.resolution.resolved_sequence == []
    assert model.public() == before

from __future__ import annotations

from copy import deepcopy

from app.poker.primary_betting import (
    _certified_current_hand_identity_by_seat,
    _merge_action_evidence,
    _terminal_aggressor_evidence,
)
from app.poker.shadow_validation import local_evidence
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.local_evidence import (
    LocalFactKind,
    LocalFrameObservation,
    TemporalRelation,
)
from app.poker.shadow_validation.math_engine import AmountInferenceEngine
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


def test_stage6_current_hand_identity_preserves_pre_action_cap_for_terminal_math() -> None:
    certified = _certified_current_hand_identity_by_seat(
        {
            "identity_by_seat": {
                "4": {
                    "actor": "A",
                    "status": "RESOLVED",
                    "confidence": 1.0,
                    "provenance": "CURRENT_HAND_AGGREGATE_ROSTER",
                }
            }
        },
        seats={4: "A"},
        active_seats=[4],
    )
    strong = ActionEvidence(
        actor="A",
        seat=4,
        stack_before=2_200_907,
        stack_after=2_200_907,
        stack_delta=0,
        stack_confirmed=True,
        evidence=("fresh_stack_pair",),
    )
    weaker_later_sample = ActionEvidence(
        actor="A",
        seat=4,
        stack_before=2_200_907,
        stack_after=2_186_107,
        stack_delta=-14_800,
        stack_confirmed=False,
    )
    merged = _merge_action_evidence(strong, weaker_later_sample)
    terminal = _terminal_aggressor_evidence(
        actor="A",
        seat=4,
        prior=merged,
        tracked_stack=None,
        aggressive_total=14_800,
        source_frame_index=34_720,
    )

    assert certified == {4: "A"}
    assert merged.stack_before == 2_200_907
    assert merged.stack_confirmed is True
    assert terminal.stack_before == 2_200_907
    assert terminal.stack_after is None
    assert terminal.stack_confirmed is False
    assert terminal.sizing_total == 14_800
    assert "trusted_pre_action_stack_cap" in terminal.evidence

    model = BettingRound(
        ["A", "B"],
        stacks={"A": None, "B": 887_497},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=12_500,
    )
    resolution = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "A": terminal,
            "B": ActionEvidence(
                actor="B",
                seat=5,
                stack_before=887_497,
                stack_after=887_497,
                stack_delta=0,
                stack_confirmed=True,
            ),
        },
        consequence=DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
        required_uncalled_return_actor="A",
        required_uncalled_return_amount=14_800,
    )

    assert resolution.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert [row.semantic_type for row in resolution.resolved_sequence] == [
        SemanticType.BET,
        SemanticType.FOLD,
    ]


def test_stage6_unique_call_amount_from_target_and_contribution() -> None:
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
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert len(result.resolved_sequence) == 1
    call = result.resolved_sequence[0]
    assert call.semantic_type is SemanticType.CALL
    assert call.incremental_amount == 200
    assert call.contribution_after == 300


def test_stage6_unique_raise_to_from_stack_delta_and_required_call() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                stack_before=900,
                stack_after=500,
                stack_delta=-400,
                stack_confirmed=True,
            ),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.RAISE_TO,
        SemanticType.CALL,
    ]
    assert result.resolved_sequence[0].amount_for_model == 500
    assert "constraint:stack_delta" in result.resolved_sequence[0].evidence


def test_stage6_short_all_in_call_uses_known_stack_cap() -> None:
    model = _raised_heads_up(b_stack=250)
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL_ALL_IN,
                semantic_confirmed=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
        must_remain_live=["B"],
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    call = result.resolved_sequence[0]
    assert call.semantic_type is SemanticType.CALL_ALL_IN
    assert call.incremental_amount == 150
    assert call.stack_after == 0


def test_stage6_short_all_in_raise_preserves_non_reopening_semantics() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 350, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert model.apply(SemanticType.RAISE_TO, "A", 300).status is ValidationStatus.SUPPORTED
    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="short-all-in-raise",
        seat_by_actor={"A": 1, "B": 2, "C": 3},
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.RAISE_TO_ALL_IN,
                semantic_confirmed=True,
                stack_before=350,
                stack_after=0,
                stack_delta=-350,
                stack_confirmed=True,
            ),
            "C": ActionEvidence(
                actor="C",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=350,
            ),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=350,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert completion.transition_allowed is True
    assert completion.applied_validations[0].short_all_in is True
    assert completion.applied_validations[0].full_raise is False
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.RAISE_TO_ALL_IN,
        SemanticType.CALL,
        SemanticType.CALL,
    ]


def test_stage6_multiple_exact_mathematical_solutions_stay_unresolved() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(actor="B", candidate_totals=(300, 500)),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    first_actions = {
        (rows[0]["semantic_action"], rows[0]["amount_for_model"])
        for rows in result.surviving_sequences
    }
    assert (SemanticType.CALL.value, 200) in first_actions
    assert (SemanticType.RAISE_TO.value, 500) in first_actions


def test_stage6_math_unique_but_rules_illegal_is_rejected() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.public())
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.RAISE_TO,
                semantic_confirmed=True,
                stack_before=900,
                stack_after=600,
                stack_delta=-300,
                stack_confirmed=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert result.resolved_sequence == []
    assert any(
        row["reason_code"] == "REJECTED_ACTION_ILLEGAL"
        for row in result.rejected_candidates
    )
    assert model.public() == before


def test_stage6_proven_later_call_derives_earlier_raise_target() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    without_future = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.RAISE_TO,
                semantic_confirmed=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )
    assert without_future.status is ActionResolutionStatus.UNRESOLVED

    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.RAISE_TO,
                semantic_confirmed=True,
            ),
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=300,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.RAISE_TO,
        SemanticType.CALL,
    ]
    assert result.resolved_sequence[0].amount_for_model == 300
    assert "backward_call_target_equation" in result.resolved_sequence[0].evidence


def test_stage6_street_transition_does_not_guess_call_over_fold_or_raise() -> None:
    model = _raised_heads_up()
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={},
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.UNRESOLVED
    assert result.resolved_sequence == []


def test_stage6_derived_actions_preserve_stack_and_contribution_conservation() -> None:
    model = _raised_heads_up()
    conserved_before = sum(
        int(player.stack_remaining or 0) + int(player.street_contribution)
        for player in model.players.values()
    )
    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="stack-conservation",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                stack_before=900,
                stack_after=500,
                stack_delta=-400,
                stack_confirmed=True,
            ),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )
    conserved_after = sum(
        int(player.stack_remaining or 0) + int(player.street_contribution)
        for player in model.players.values()
    )

    assert completion.transition_allowed is True
    assert conserved_after == conserved_before
    assert model.players["B"].stack_remaining == 500
    assert model.players["A"].stack_remaining == 500


def test_stage6_uncalled_return_is_part_of_commitment_equation() -> None:
    supported = AmountInferenceEngine.strict_total_domain(
        existing_street_contribution=0,
        sizing_total=300,
        stack_before=1_000,
        stack_after=800,
        stack_delta=-200,
        stack_confirmed=True,
        uncalled_return_after=100,
        final_contribution_after=300,
    )
    contradicted = AmountInferenceEngine.strict_total_domain(
        existing_street_contribution=0,
        sizing_total=200,
        stack_before=1_000,
        stack_after=800,
        stack_delta=-200,
        stack_confirmed=True,
        uncalled_return_after=100,
        final_contribution_after=300,
    )

    assert supported["status"] == ValidationStatus.SUPPORTED.value
    assert supported["selected_total"] == 300
    assert contradicted["status"] == ValidationStatus.CONTRADICTED.value
    assert contradicted["selected_total"] is None


def test_stage6_reliable_direct_conflict_is_preserved_as_contradiction() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.public())
    result = ConsequenceActionResolver().resolve(
        model,
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                sizing_total=250,
                stack_before=900,
                stack_after=700,
                stack_delta=-200,
                stack_confirmed=True,
                evidence=("reliable_direct_amount",),
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert result.status is ActionResolutionStatus.CONTRADICTED
    assert result.resolved_sequence == []
    contradiction = next(
        row for row in result.rejected_candidates
        if row["candidate"] == "MONETARY_ACTION"
    )
    assert contradiction["details"]["direct_preserved"] is True
    assert any(
        row["code"] == "MANDATORY_CHIP_EQUATIONS_DISAGREE"
        for row in contradiction["details"]["contradictions"]
    )
    assert model.public() == before


def test_stage6_second_resolution_pass_is_idempotent() -> None:
    model = _raised_heads_up()
    engine = BettingRoundReconstructionEngine()
    kwargs = {
        "hand_id": "idempotent-stage6",
        "seat_by_actor": {"A": 1, "B": 2},
        "evidence_by_actor": {
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
            )
        },
        "consequence": DownstreamConsequence.NEXT_STREET,
    }
    first = engine.complete(model, **kwargs)
    state_after_first = deepcopy(model.public())
    second = engine.complete(model, **kwargs)

    assert len(first.resolved_sequence) == 1
    assert second.resolved_sequence == []
    assert second.slots == []
    assert model.public() == state_after_first


def test_stage6_unresolved_slot_names_exact_missing_discriminator() -> None:
    model = _raised_heads_up()
    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="specific-requirements",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(actor="B", candidate_totals=(300, 500)),
            "A": ActionEvidence(
                actor="A",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                contribution_after=500,
            ),
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    assert completion.transition_allowed is False
    slot = completion.slots[0]
    facts = {row["fact"] for row in slot.missing_evidence_requirements}
    assert "distinguish_legal_sizing" in facts
    assert slot.partial_knowledge["candidate_street_totals"] == [300, 500]
    assert all(
        "math_rules_state_downstream" in row["recovery_chain"]
        for row in slot.missing_evidence_requirements
    )


def test_stage6_contradicted_slot_requests_conflict_resolution() -> None:
    model = _raised_heads_up()
    completion = BettingRoundReconstructionEngine().complete(
        model,
        hand_id="direct-contradiction-requirements",
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(
                actor="B",
                semantic_type=SemanticType.CALL,
                semantic_confirmed=True,
                sizing_total=250,
                stack_before=900,
                stack_after=700,
                stack_delta=-200,
                stack_confirmed=True,
            )
        },
        consequence=DownstreamConsequence.NEXT_STREET,
    )

    slot = completion.slots[0]
    assert slot.provenance == ActionResolutionStatus.CONTRADICTED.value
    facts = {row["fact"] for row in slot.missing_evidence_requirements}
    assert "conflicting_numeric_evidence" in facts
    assert slot.final_resolution is None


class _LogicalOnlyRecoveryEngine(BettingRoundReconstructionEngine):
    @staticmethod
    def _missing_evidence_requirements(*_args, **_kwargs) -> list[dict]:
        return [
            {
                "fact": "mathematical_uniqueness",
                "evidence_kind": "logical_constraint",
                "actor": "B",
                "seat": 2,
                "reason": (
                    "A later logical constraint is required; no visual fact "
                    "is missing."
                ),
                "recovery_chain": [
                    "math_rules_state_downstream",
                    "UNKNOWN_OR_UNRESOLVED",
                ],
            }
        ]


def test_stage6_logical_only_gap_skips_empty_roi_and_later_hand_continues(
    monkeypatch,
) -> None:
    constructed_requests: list[dict] = []
    request_type = local_evidence.LocalRecoveryRequest

    def tracked_request(*args, **kwargs):
        constructed_requests.append(dict(kwargs))
        return request_type(*args, **kwargs)

    monkeypatch.setattr(local_evidence, "LocalRecoveryRequest", tracked_request)
    model = _raised_heads_up()
    before = deepcopy(model.public())

    skipped = _LogicalOnlyRecoveryEngine().complete_with_local_evidence(
        model,
        hand_id="logical-only-gap",
        hand_epoch_id="logical-only-gap",
        hand_start_frame=10,
        hand_end_frame=90,
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={},
        consequence=DownstreamConsequence.NEXT_STREET,
        local_observations=[],
    )

    assert constructed_requests == []
    assert skipped.resolved_sequence == []
    assert skipped.final_completion.slots[0].blocker is True
    assert skipped.final_completion.slots[0].final_resolution is None
    assert model.public() == before
    audit = skipped.local_recovery_results[0]
    assert audit["status"] == ActionResolutionStatus.UNRESOLVED.value
    assert audit["diagnostic_code"] == (
        "LOCAL_RECOVERY_SKIPPED_NO_TARGETABLE_ROI"
    )
    assert audit["missing_requirements"] == ["mathematical_uniqueness"]
    assert audit["local_recovery_attempted"] is False
    assert audit["local_recovery_request_created"] is False
    assert audit["authoritative_betting_state_mutated"] is False
    assert audit["authoritative_state_fingerprint_before"] == (
        audit["authoritative_state_fingerprint_after"]
    )
    assert audit["roi_types"] == []
    assert audit["frames_inspected"] == []
    assert audit["ocr_calls"] == 0
    assert audit["api_calls"] == 0
    assert audit["cross_street_visual_leakage"] == 0

    later_model = _raised_heads_up()
    later = BettingRoundReconstructionEngine().complete_with_local_evidence(
        later_model,
        hand_id="later-independent-hand",
        hand_epoch_id="later-independent-hand",
        hand_start_frame=100,
        hand_end_frame=200,
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=140)
        },
        consequence=DownstreamConsequence.NEXT_STREET,
        local_observations=[
            LocalFrameObservation(
                hand_id="later-independent-hand",
                hand_epoch_id="later-independent-hand",
                street="preflop",
                physical_street="preflop",
                actor="B",
                seat=2,
                frame_index=150,
                roi_type="action_label",
                fact_kind=LocalFactKind.ACTION_SEMANTIC,
                raw_value="CALL",
                normalized_value="CALL",
                confidence=0.99,
                temporal_relation=TemporalRelation.EVENT_VISIBLE,
                hand_identity_confirmed=True,
                street_identity_confirmed=True,
            ),
            LocalFrameObservation(
                hand_id="later-independent-hand",
                hand_epoch_id="later-independent-hand",
                street="preflop",
                physical_street="preflop",
                actor="B",
                seat=2,
                frame_index=150,
                roi_type="action_sizing",
                fact_kind=LocalFactKind.SIZING_TOTAL,
                raw_value="300",
                normalized_value=300,
                confidence=0.99,
                temporal_relation=TemporalRelation.EVENT_VISIBLE,
                hand_identity_confirmed=True,
                street_identity_confirmed=True,
            ),
        ],
    )

    assert constructed_requests
    assert all(row["roi_types"] for row in constructed_requests)
    assert later.local_recovery_results[0]["status"] == "SUCCESS"
    assert [row.semantic_type for row in later.resolved_sequence] == [
        SemanticType.CALL
    ]

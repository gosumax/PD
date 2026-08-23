from __future__ import annotations

import pytest

from app.inference.table_anchors import _build_snapshot_from_frame
from app.models.frame_record import FrameResult
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.local_evidence import (
    LocalEvidenceRecoveryEngine,
    LocalFactKind,
    LocalFrameObservation,
    LocalRecoveryRequest,
    LocalRecoveryStatus,
    LocalVisibility,
    Stage6LocalDecision,
    TemporalRelation,
)
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    BettingRoundReconstructionEngine,
    DownstreamConsequence,
)
from app.poker.primary_betting import _same_street_local_observations


HAND_A = "hepoch-general-a"
HAND_B = "hepoch-general-b"


def _request(
    *,
    street: str = "preflop",
    roi_types: tuple[str, ...] = ("action_sizing",),
    boundary_safe: bool = True,
    action_order_index: int = 0,
) -> LocalRecoveryRequest:
    return LocalRecoveryRequest(
        hand_id=HAND_A,
        hand_epoch_id=HAND_A,
        street=street,
        actor="B",
        seat=2,
        action_order_index=action_order_index,
        anchor_frame_index=100,
        roi_types=roi_types,
        hand_start_frame=40,
        hand_end_frame=220,
        event_window_start=60,
        event_window_end=180,
        nearest_frame_distance=20,
        minimum_confidence=0.8,
        boundary_safe=boundary_safe,
    )


def _observation(
    *,
    frame: int,
    value: int | str | bool | None = 300,
    street: str = "preflop",
    physical_street: str | None = None,
    hand: str = HAND_A,
    epoch: str | None = HAND_A,
    roi_type: str = "action_sizing",
    fact_kind: LocalFactKind = LocalFactKind.SIZING_TOTAL,
    temporal: TemporalRelation = TemporalRelation.EVENT_VISIBLE,
    confidence: float = 0.95,
    visibility: LocalVisibility = LocalVisibility.VISIBLE,
    occluded: bool = False,
    transition_ambiguous: bool = False,
) -> LocalFrameObservation:
    return LocalFrameObservation(
        hand_id=hand,
        hand_epoch_id=epoch,
        street=street,
        physical_street=physical_street or street,
        actor="B",
        seat=2,
        frame_index=frame,
        roi_type=roi_type,
        fact_kind=fact_kind,
        raw_value=str(value or ""),
        normalized_value=value,
        confidence=confidence,
        visibility=visibility,
        occluded=occluded,
        temporal_relation=temporal,
        hand_identity_confirmed=True,
        street_identity_confirmed=True,
        transition_ambiguous=transition_ambiguous,
    )


def _unique(rows: tuple[LocalFrameObservation, ...]) -> Stage6LocalDecision:
    observation = rows[0]
    identity = {
        "hand_id": observation.hand_id,
        "street": observation.street,
        "actor": observation.actor,
        "seat": observation.seat,
        "action_order_index": 0,
    }
    final_resolution = {
        "actor": observation.actor,
        "seat": observation.seat,
        "semantic_action": "FOLD",
        "amount_for_model": None,
    }
    return Stage6LocalDecision(
        status="DERIVED_MULTI_EVIDENCE",
        unique_supported=bool(rows),
        surviving_hypotheses=1,
        domain_changed=bool(rows),
        target_resolution={
            "identity": identity,
            "target_slot_after": {
                **identity,
                "blocker": False,
                "final_resolution": final_resolution,
            },
            "semantic_candidates": [final_resolution],
            "apply_status": "SUPPORTED",
            "target_unresolved_after": False,
            "partial_common_prefix_only": False,
        },
    )


def _ambiguous(rows: tuple[LocalFrameObservation, ...]) -> Stage6LocalDecision:
    return Stage6LocalDecision(
        status="UNRESOLVED",
        unique_supported=False,
        surviving_hypotheses=2,
        domain_changed=bool(rows),
    )


def _raised_heads_up() -> BettingRound:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    assert (
        model.apply(SemanticType.RAISE_TO, "A", 300).status
        is ValidationStatus.SUPPORTED
    )
    return model


def test_stage7_preflop_visual_recovery_never_inspects_flop_frame() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(street="preflop"),
        [_observation(frame=120, street="flop", physical_street="flop")],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
    assert result.frames_inspected == []
    assert result.observations_used == []
    assert result.cross_street_visual_leakage == 0
    assert result.rejected_observations[0]["reason"].startswith("CROSS_STREET")


def test_stage7_flop_visual_recovery_never_inspects_turn_frame() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(street="flop"),
        [_observation(frame=120, street="turn", physical_street="turn")],
        stage6_resolve=_unique,
    )

    assert result.frames_inspected == []
    assert result.cross_street_visual_leakage == 0


def test_stage7_visual_recovery_never_crosses_hand_epoch() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=120, hand=HAND_B, epoch=HAND_B)],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
    assert result.frames_inspected == []
    assert result.rejected_observations[0]["reason"] == "CROSS_HAND_FORBIDDEN"


def test_stage7_neighbor_frame_returns_evidence_to_stage6_resolver() -> None:
    model = _raised_heads_up()
    engine = BettingRoundReconstructionEngine()
    observations = [
        _observation(
            frame=110,
            value="CALL",
            roi_type="action_label",
            fact_kind=LocalFactKind.ACTION_SEMANTIC,
            temporal=TemporalRelation.EVENT_VISIBLE,
        ),
        _observation(frame=110, value=300),
    ]
    result = engine.complete_with_local_evidence(
        model,
        hand_id=HAND_A,
        hand_epoch_id=HAND_A,
        hand_start_frame=40,
        hand_end_frame=220,
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=100)
        },
        consequence=DownstreamConsequence.NEXT_STREET,
        local_observations=observations,
        source_gap_boundaries={
            "after_source_frame_index": 80,
            "before_source_frame_index": 160,
        },
    )

    assert result.local_recovery_results[0]["status"] == "SUCCESS"
    assert result.local_recovery_results[0]["classification"] == (
        "A_RESOLVED_FROM_NEIGHBOR_FRAME"
    )
    assert [row.semantic_type for row in result.resolved_sequence] == [
        SemanticType.CALL
    ]
    assert model.closed is True


def test_stage7_temporary_occlusion_tries_next_same_street_frame() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [
            _observation(
                frame=100,
                visibility=LocalVisibility.TEMPORARILY_OCCLUDED,
                occluded=True,
            ),
            _observation(frame=120),
        ],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.SUCCESS
    assert {row.frame_index for row in result.observations_used} == {120}
    assert any(
        row["reason"] == "TEMPORARILY_OCCLUDED"
        for row in result.rejected_observations
    )


def test_stage7_cross_street_logic_is_allowed_but_visual_value_is_not() -> None:
    model = _raised_heads_up()
    result = BettingRoundReconstructionEngine().complete_with_local_evidence(
        model,
        hand_id=HAND_A,
        hand_epoch_id=HAND_A,
        hand_start_frame=40,
        hand_end_frame=220,
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=100)
        },
        consequence=DownstreamConsequence.NEXT_STREET,
        local_observations=[
            _observation(
                frame=110,
                value="CALL",
                roi_type="action_label",
                fact_kind=LocalFactKind.ACTION_SEMANTIC,
            ),
            _observation(frame=110, value=300),
            _observation(
                frame=160,
                value=300,
                street="flop",
                physical_street="flop",
            ),
        ],
    )

    audit = result.local_recovery_results[0]
    assert result.final_completion.transition_allowed is True
    assert 160 not in audit["frames_inspected"]
    assert audit["cross_street_visual_leakage"] == 0


def test_stage7_conflicting_same_street_values_are_not_majority_voted() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [
            _observation(frame=80, value=8_000),
            _observation(frame=100, value=8_000),
            _observation(frame=120, value=3_000),
        ],
        stage6_resolve=_ambiguous,
    )

    assert result.status is LocalRecoveryStatus.CONTRADICTION
    assert result.classification == "E_CONTRADICTORY_LOCAL_EVIDENCE"
    assert result.contradictions[0]["selection_policy"] == (
        "NO_MAJORITY_NO_SCORING"
    )


def test_stage7_stack_observation_is_bound_to_correct_action_side() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(roi_types=("stack_after",)),
        [
            _observation(
                frame=100,
                value=700,
                roi_type="stack_after",
                fact_kind=LocalFactKind.STACK_AFTER,
                temporal=TemporalRelation.BEFORE_ACTION,
            ),
            _observation(
                frame=120,
                value=500,
                roi_type="stack_after",
                fact_kind=LocalFactKind.STACK_AFTER,
                temporal=TemporalRelation.AFTER_ACTION,
            ),
        ],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.SUCCESS
    assert [row.normalized_value for row in result.observations_used] == [500]
    assert any(
        row["reason"] == "WRONG_TEMPORAL_SIDE_OF_ACTION"
        for row in result.rejected_observations
    )


def test_stage7_local_evidence_exhaustion_is_explicit() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=120, value=300)],
        stage6_resolve=_ambiguous,
    )

    assert result.status is LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
    assert result.classification == "C_NEW_EVIDENCE_BUT_STILL_AMBIGUOUS"
    assert "NON_UNIQUE" in str(result.exhaustion_reason)


def test_stage7_one_sizing_recovery_never_reads_unrequested_rois() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(roi_types=("action_sizing",)),
        [
            _observation(frame=100, value=300),
            _observation(
                frame=100,
                value="player-name",
                roi_type="nickname",
                fact_kind=LocalFactKind.ACTION_SEMANTIC,
            ),
        ],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.SUCCESS
    assert result.roi_reads == 1
    assert result.full_frame_parses == 0
    assert result.full_video_reruns == 0
    assert all(row.roi_type == "action_sizing" for row in result.observations_used)


def test_stage7_repeat_recovery_is_idempotent_after_stage6_commit() -> None:
    model = _raised_heads_up()
    engine = BettingRoundReconstructionEngine()
    observations = [
        _observation(
            frame=110,
            value="CALL",
            roi_type="action_label",
            fact_kind=LocalFactKind.ACTION_SEMANTIC,
        ),
        _observation(frame=110, value=300),
        _observation(frame=110, value=300),
    ]
    kwargs = {
        "hand_id": HAND_A,
        "hand_epoch_id": HAND_A,
        "hand_start_frame": 40,
        "hand_end_frame": 220,
        "seat_by_actor": {"A": 1, "B": 2},
        "evidence_by_actor": {
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=100)
        },
        "consequence": DownstreamConsequence.NEXT_STREET,
        "local_observations": observations,
    }
    first = engine.complete_with_local_evidence(model, **kwargs)
    second = engine.complete_with_local_evidence(model, **kwargs)

    assert len(first.resolved_sequence) == 1
    assert len(first.local_recovery_results[0]["observations_used"]) == 2
    assert second.resolved_sequence == []
    assert second.local_recovery_results == []


def test_stage7_ambiguous_street_boundary_fails_closed() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=100, transition_ambiguous=True)],
        stage6_resolve=_unique,
    )

    assert result.status is LocalRecoveryStatus.BOUNDARY_UNSAFE
    assert result.classification == "F_UNSAFE_STREET_BOUNDARY"
    assert result.frames_inspected == []
    assert result.cross_street_visual_leakage == 0


def test_stage7_primary_anchor_adapter_binds_trusted_stack_around_action() -> None:
    rows = []
    for frame, stack in (
        (60, 900),
        (80, 900),
        (100, 900),
        (120, 700),
        (140, 700),
    ):
        rows.append(
                {
                    "source_frame_index": frame,
                    "street": "preflop",
                    "physical_board_street": "preflop",
                    "action_bet_changed_by_seat": {2: frame == 100},
                "stack_chips_by_seat": {2: stack},
                "stack_observation_state_by_seat": {
                    2: "VALID_STACK_OBSERVATION"
                },
                "stack_confidence_by_seat": {2: 0.5},
            }
        )
    observations, boundary_safe = _same_street_local_observations(
        hand={
            "hand_id": HAND_A,
            "authoritative_epoch_id": HAND_A,
        },
        rows=rows,
        street="preflop",
        actor="B",
        seat=2,
        after_source_frame_index=60,
        before_source_frame_index=140,
    )

    assert boundary_safe is True
    assert {
        (row.fact_kind, row.temporal_relation, row.normalized_value)
        for row in observations
    } == {
        (LocalFactKind.STACK_BEFORE, TemporalRelation.BEFORE_ACTION, 900),
        (LocalFactKind.STACK_AFTER, TemporalRelation.AFTER_ACTION, 700),
    }
    assert all(row.confidence >= 0.9 for row in observations)


def _decision_with_target_proof(
    rows: tuple[LocalFrameObservation, ...],
    *,
    identity_override: dict[str, object] | None = None,
    blocker: bool = False,
    final_resolution: dict[str, object] | None = None,
    apply_status: str | None = "SUPPORTED",
    target_unresolved_after: bool = False,
    partial_common_prefix_only: bool = False,
    status: str = "DERIVED_MULTI_EVIDENCE",
) -> Stage6LocalDecision:
    observation = rows[0]
    identity: dict[str, object] = {
        "hand_id": observation.hand_id,
        "street": observation.street,
        "actor": observation.actor,
        "seat": observation.seat,
        "action_order_index": 0,
    }
    identity.update(identity_override or {})
    resolved = final_resolution
    if resolved is None and not blocker:
        resolved = {
            "actor": identity["actor"],
            "seat": identity["seat"],
            "semantic_action": "FOLD",
            "amount_for_model": None,
        }
    candidates = [dict(resolved)] if resolved else [
        {
            "actor": identity["actor"],
            "seat": identity["seat"],
            "semantic_action": "FOLD",
            "amount_for_model": None,
        }
    ]
    return Stage6LocalDecision(
        status=status,
        unique_supported=bool(rows),
        surviving_hypotheses=1,
        domain_changed=bool(rows),
        target_resolution={
            "identity": identity,
            "target_slot_after": {
                **identity,
                "blocker": blocker,
                "final_resolution": resolved,
            },
            "semantic_candidates": candidates,
            "apply_status": apply_status,
            "target_unresolved_after": target_unresolved_after,
            "partial_common_prefix_only": partial_common_prefix_only,
        },
        payload={"resolved_sequence": candidates},
    )


def _adapter_rows(
    physical_streets: tuple[str | None, str | None, str | None],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for frame, physical in zip((80, 100, 120), physical_streets):
        row: dict[str, object] = {
            "source_frame_index": frame,
            "street": "preflop",
            "sizing_candidate_by_seat": {2: 300} if frame == 100 else {},
            "sizing_raw_text_by_seat": {2: "300"} if frame == 100 else {},
            "sizing_confidence_by_seat": {2: 0.95} if frame == 100 else {},
            "action_bet_changed_by_seat": {2: frame == 100},
        }
        if physical is not None:
            row["physical_board_street"] = physical
        rows.append(row)
    return rows


def test_stage7_1_common_prefix_is_not_local_success() -> None:
    def common_prefix(
        rows: tuple[LocalFrameObservation, ...],
    ) -> Stage6LocalDecision:
        return _decision_with_target_proof(
            rows,
            blocker=True,
            apply_status=None,
            target_unresolved_after=True,
            partial_common_prefix_only=True,
            status="UNRESOLVED",
        )

    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=100)],
        stage6_resolve=common_prefix,
    )

    assert result.status is LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
    acceptance = result.stage6_attempts[-1]["target_acceptance"]
    assert acceptance["accepted"] is False
    assert "TARGET_SLOT_REMAINS_BLOCKER" in acceptance["rejection_reasons"]
    assert "PARTIAL_COMMON_PREFIX_ONLY" in acceptance["rejection_reasons"]


def test_stage7_1_exact_target_unique_supported_is_success() -> None:
    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=100)],
        stage6_resolve=_decision_with_target_proof,
    )

    assert result.status is LocalRecoveryStatus.SUCCESS
    assert result.stage6_attempts[-1]["target_acceptance"] == {
        "accepted": True,
        "rejection_reasons": [],
    }


def test_stage7_1_other_resolved_slot_does_not_close_target() -> None:
    def other_slot(
        rows: tuple[LocalFrameObservation, ...],
    ) -> Stage6LocalDecision:
        return _decision_with_target_proof(
            rows,
            identity_override={"actor": "A", "seat": 1},
        )

    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=100)],
        stage6_resolve=other_slot,
    )

    assert result.status is not LocalRecoveryStatus.SUCCESS
    assert "TARGET_STRUCTURAL_IDENTITY_MISMATCH" in result.stage6_attempts[-1][
        "target_acceptance"
    ]["rejection_reasons"]


@pytest.mark.parametrize(
    ("field", "wrong_value"),
    [
        ("hand_id", HAND_B),
        ("street", "flop"),
        ("actor", "A"),
        ("seat", 1),
        ("action_order_index", 1),
    ],
)
def test_stage7_1_exact_target_identity_rejects_any_mismatch(
    field: str,
    wrong_value: object,
) -> None:
    def mismatch(
        rows: tuple[LocalFrameObservation, ...],
    ) -> Stage6LocalDecision:
        return _decision_with_target_proof(
            rows,
            identity_override={field: wrong_value},
        )

    result = LocalEvidenceRecoveryEngine().recover(
        _request(),
        [_observation(frame=100)],
        stage6_resolve=mismatch,
    )

    assert result.status is not LocalRecoveryStatus.SUCCESS
    assert "TARGET_STRUCTURAL_IDENTITY_MISMATCH" in result.stage6_attempts[-1][
        "target_acceptance"
    ]["rejection_reasons"]


def test_stage7_1_primary_anchor_retains_independent_physical_board_source() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 100
    frame.table_context.street = "preflop"
    frame.table_context.physical_board_street = "flop"
    frame.table_context.board_confidence = 0.93
    frame.table_context.board_source = "visual_board_card_presence"

    snapshot, _ = _build_snapshot_from_frame(
        frame=frame,
        frame_pos=0,
        roi_runtime={},
        ocr=None,
    )

    assert snapshot["street"] == "preflop"
    assert snapshot["physical_board_street"] == "flop"
    assert snapshot["board_confidence"] == 0.93
    assert snapshot["board_source"] == "visual_board_card_presence"


def test_stage7_1_logical_preflop_physical_flop_is_rejected() -> None:
    observations, boundary_safe = _same_street_local_observations(
        hand={"hand_id": HAND_A, "authoritative_epoch_id": HAND_A},
        rows=_adapter_rows(("flop", "flop", "flop")),
        street="preflop",
        actor="B",
        seat=2,
        after_source_frame_index=60,
        before_source_frame_index=180,
    )
    assert boundary_safe is False
    assert observations[0].street == "preflop"
    assert observations[0].physical_street == "flop"

    result = LocalEvidenceRecoveryEngine().recover(
        _request(boundary_safe=True),
        observations,
        stage6_resolve=_unique,
    )
    assert result.status is not LocalRecoveryStatus.SUCCESS
    assert result.rejected_observations[0]["reason"] == (
        "CROSS_STREET_PHYSICAL_FORBIDDEN"
    )


def test_stage7_1_unknown_physical_street_fails_closed() -> None:
    observations, boundary_safe = _same_street_local_observations(
        hand={"hand_id": HAND_A, "authoritative_epoch_id": HAND_A},
        rows=_adapter_rows((None, None, None)),
        street="preflop",
        actor="B",
        seat=2,
        after_source_frame_index=60,
        before_source_frame_index=180,
    )
    assert boundary_safe is False
    assert observations[0].physical_street is None

    result = LocalEvidenceRecoveryEngine().recover(
        _request(boundary_safe=True),
        observations,
        stage6_resolve=_unique,
    )
    assert result.status is LocalRecoveryStatus.BOUNDARY_UNSAFE
    assert result.rejected_observations[0]["reason"] == (
        "PHYSICAL_STREET_UNCONFIRMED"
    )


def test_stage7_1_real_same_physical_street_is_eligible() -> None:
    observations, boundary_safe = _same_street_local_observations(
        hand={"hand_id": HAND_A, "authoritative_epoch_id": HAND_A},
        rows=_adapter_rows(("preflop", "preflop", "preflop")),
        street="preflop",
        actor="B",
        seat=2,
        after_source_frame_index=60,
        before_source_frame_index=180,
    )
    assert boundary_safe is True
    assert observations[0].street == "preflop"
    assert observations[0].physical_street == "preflop"

    result = LocalEvidenceRecoveryEngine().recover(
        _request(boundary_safe=boundary_safe),
        observations,
        stage6_resolve=_unique,
    )
    assert result.status is LocalRecoveryStatus.SUCCESS


def test_stage7_1_physical_transition_ambiguity_still_fails_closed() -> None:
    observations, boundary_safe = _same_street_local_observations(
        hand={"hand_id": HAND_A, "authoritative_epoch_id": HAND_A},
        rows=_adapter_rows(("preflop", "preflop", "flop")),
        street="preflop",
        actor="B",
        seat=2,
        after_source_frame_index=60,
        before_source_frame_index=180,
    )
    assert boundary_safe is False
    assert observations[0].transition_ambiguous is True

    result = LocalEvidenceRecoveryEngine().recover(
        _request(boundary_safe=True),
        observations,
        stage6_resolve=_unique,
    )
    assert result.status is LocalRecoveryStatus.BOUNDARY_UNSAFE
    assert result.rejected_observations[0]["reason"] == (
        "AMBIGUOUS_STREET_BOUNDARY"
    )


def test_stage7_1_production_callback_proves_exact_supported_target() -> None:
    model = _raised_heads_up()
    result = BettingRoundReconstructionEngine().complete_with_local_evidence(
        model,
        hand_id=HAND_A,
        hand_epoch_id=HAND_A,
        hand_start_frame=40,
        hand_end_frame=220,
        seat_by_actor={"A": 1, "B": 2},
        evidence_by_actor={
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=100)
        },
        consequence=DownstreamConsequence.NEXT_STREET,
        local_observations=[
            _observation(
                frame=110,
                value="CALL",
                roi_type="action_label",
                fact_kind=LocalFactKind.ACTION_SEMANTIC,
            ),
            _observation(frame=110, value=300),
        ],
    )

    audit = result.local_recovery_results[0]
    proof = audit["final_stage6_decision"]["target_resolution"]
    assert audit["status"] == "SUCCESS"
    assert proof["identity"] == {
        "hand_id": HAND_A,
        "street": "preflop",
        "actor": "B",
        "seat": 2,
        "action_order_index": 0,
    }
    assert proof["target_slot_after"]["blocker"] is False
    assert proof["target_slot_after"]["final_resolution"] is not None
    assert proof["apply_status"] == "SUPPORTED"
    assert proof["target_unresolved_after"] is False


def test_stage7_1_strict_target_commit_remains_idempotent() -> None:
    model = _raised_heads_up()
    engine = BettingRoundReconstructionEngine()
    kwargs = {
        "hand_id": HAND_A,
        "hand_epoch_id": HAND_A,
        "hand_start_frame": 40,
        "hand_end_frame": 220,
        "seat_by_actor": {"A": 1, "B": 2},
        "evidence_by_actor": {
            "B": ActionEvidence(actor="B", seat=2, source_frame_index=100)
        },
        "consequence": DownstreamConsequence.NEXT_STREET,
        "local_observations": [
            _observation(
                frame=110,
                value="CALL",
                roi_type="action_label",
                fact_kind=LocalFactKind.ACTION_SEMANTIC,
            ),
            _observation(frame=110, value=300),
        ],
    }

    first = engine.complete_with_local_evidence(model, **kwargs)
    second = engine.complete_with_local_evidence(model, **kwargs)

    assert len(first.resolved_sequence) == 1
    assert first.local_recovery_results[0]["status"] == "SUCCESS"
    assert second.resolved_sequence == []
    assert second.local_recovery_results == []

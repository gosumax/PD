from __future__ import annotations

from copy import deepcopy

from app.models.frame_record import FrameResult, ParserMeta, SeatInfo, TableContext
from app.poker.primary_betting import apply_primary_betting_reconstruction
from app.poker.seat_timeline_evidence import (
    SeatTimelineEvidence,
    SeatTimelineFrameObservation,
    SeatTimelineMode,
    SeatTimelineVisualState,
    TemporalSeatTimeline,
    apply_seat_timeline_candidate,
    bind_candidate_scope,
    reconcile_seat_timeline_candidates,
    scope_seat_timeline_candidates,
)
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.vision.seat_timeline import normalize_pokerdom_action_ocr


HAND_A = "epoch-general-a"
HAND_B = "epoch-general-b"


def _identity(
    frame: int,
    *,
    player: str = "PlayerA",
    stack: int = 1_000,
    hand: str = HAND_A,
    street: str = "preflop",
) -> SeatTimelineFrameObservation:
    return SeatTimelineFrameObservation(
        frame_index=frame,
        timestamp_sec=frame / 20.0,
        seat=2,
        state=SeatTimelineVisualState.IDENTITY_STACK,
        identity=player,
        identity_trusted=True,
        stack=stack,
        stack_trusted=True,
        hand_id=hand,
        street=street,
        physical_street=street,
    )


def _overlay(
    frame: int,
    action: str,
    *,
    hand: str = HAND_A,
    street: str = "preflop",
) -> SeatTimelineFrameObservation:
    return SeatTimelineFrameObservation(
        frame_index=frame,
        timestamp_sec=frame / 20.0,
        seat=2,
        state=SeatTimelineVisualState.ACTION_OVERLAY,
        action=action,
        raw_action=action,
        action_confidence=0.96,
        hand_id=hand,
        street=street,
        physical_street=street,
    )


def _candidate(
    action: str,
    *,
    player: str | None = "PlayerA",
    street: str = "preflop",
    hand: str = HAND_A,
    start_frame: int = 100,
    stack_before: int | None = 1_000,
    stack_after: int | None = 700,
    identity_evidence_type: str = "SAME_IDENTITY_ACTION_SANDWICH",
    actor_status: str = "RESOLVED",
) -> SeatTimelineEvidence:
    return SeatTimelineEvidence(
        occurrence_id=f"seat-timeline:{hand}:2:{start_frame}:{action}",
        hand_id=hand,
        hand_epoch_id=hand,
        street=street,
        physical_street=street,
        frame_start=start_frame,
        frame_end=start_frame + 3,
        representative_frame=start_frame + 1,
        timestamp_sec=(start_frame + 1) / 20.0,
        seat=2,
        player=player,
        action=action,
        raw_action=action,
        action_confidence=0.96,
        visual_confidence=0.94,
        identity_evidence_type=identity_evidence_type,
        actor_status=actor_status,
        stack_before=stack_before,
        stack_after=stack_after,
        stack_before_trusted=stack_before is not None,
        stack_after_trusted=stack_after is not None,
        boundary_safe=True,
        source="SEAT_TIMELINE_VISUAL",
    )


def _raised_heads_up() -> BettingRound:
    model = BettingRound(
        ["PlayerB", "PlayerA"],
        stacks={"PlayerA": 1_000, "PlayerB": 1_000},
        action_order=["PlayerB", "PlayerA"],
        first_actor="PlayerB",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "PlayerA", 100)
    assert (
        model.apply(SemanticType.RAISE_TO, "PlayerB", 300).status
        is ValidationStatus.SUPPORTED
    )
    assert model.next_actor() == "PlayerA"
    return model


def test_identity_call_same_identity_creates_one_candidate() -> None:
    timeline = TemporalSeatTimeline(max_overlay_gap_frames=2)
    timeline.observe(_identity(90, stack=1_000))
    timeline.observe(_overlay(100, "CALL"))
    timeline.observe(_identity(104, stack=800))

    events = timeline.finish()
    assert len(events) == 1
    assert events[0].action == "CALL"
    assert events[0].player == "PlayerA"
    assert events[0].stack_delta == 200


def test_identity_check_same_identity_creates_one_candidate() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, stack=1_000))
    timeline.observe(_overlay(100, "CHECK"))
    timeline.observe(_identity(104, stack=1_000))

    assert [event.action for event in timeline.finish()] == ["CHECK"]


def test_identity_raise_same_identity_creates_one_candidate() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, stack=1_000))
    timeline.observe(_overlay(100, "RAISE"))
    timeline.observe(_identity(104, stack=650))

    assert [event.action for event in timeline.finish()] == ["RAISE"]


def test_identical_overlay_frames_deduplicate_to_one_occurrence() -> None:
    timeline = TemporalSeatTimeline(max_overlay_gap_frames=2)
    timeline.observe(_identity(90))
    for frame in (100, 101, 102, 103):
        timeline.observe(_overlay(frame, "CALL"))
    timeline.observe(_identity(104, stack=800))

    event = timeline.finish()[0]
    assert event.frame_start == 100
    assert event.frame_end == 103
    assert event.overlay_frames == 4


def test_sequential_call_then_check_on_same_seat_are_two_occurrences() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, stack=1_000))
    timeline.observe(_overlay(100, "CALL"))
    timeline.observe(_identity(104, stack=800))
    timeline.observe(_overlay(130, "CHECK", street="flop"))
    timeline.observe(_identity(134, stack=800, street="flop"))

    assert [event.action for event in timeline.finish()] == ["CALL", "CHECK"]


def test_two_sided_same_identity_is_strong_actor_binding() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, player="PlayerA"))
    timeline.observe(_overlay(100, "CALL"))
    timeline.observe(_identity(104, player="PlayerA", stack=800))

    event = timeline.finish()[0]
    assert event.identity_evidence_type == "SAME_IDENTITY_ACTION_SANDWICH"
    assert event.actor_status == "RESOLVED"


def test_identity_conflict_is_not_silently_accepted() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, player="PlayerA"))
    timeline.observe(_overlay(100, "CALL"))
    timeline.observe(_identity(104, player="PlayerB", stack=800))

    event = timeline.finish()[0]
    assert event.player is None
    assert event.actor_status == "CONFLICT"
    assert event.acceptance_eligible is False


def test_action_without_identity_remains_unresolved() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_overlay(100, "CALL"))
    timeline.observe(
        SeatTimelineFrameObservation(
            frame_index=104,
            timestamp_sec=5.2,
            seat=2,
            state=SeatTimelineVisualState.UNKNOWN,
            hand_id=HAND_A,
            street="preflop",
            physical_street="preflop",
        )
    )

    event = timeline.finish()[0]
    assert event.actor_status == "UNRESOLVED"
    assert event.acceptance_eligible is False


def test_absence_never_synthesizes_fold() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90))
    timeline.observe(
        SeatTimelineFrameObservation(
            frame_index=100,
            timestamp_sec=5.0,
            seat=2,
            state=SeatTimelineVisualState.EMPTY_INACTIVE,
            hand_id=HAND_A,
            street="preflop",
            physical_street="preflop",
        )
    )

    assert timeline.finish() == []
    assert normalize_pokerdom_action_ocr("FOLD").action is None


def test_existing_identical_direct_action_is_corroborated_not_duplicated() -> None:
    existing = [
        {
            "hand_id": HAND_A,
            "street": "preflop",
            "actor": "PlayerA",
            "actor_seat": 2,
            "semantic_action": "CALL",
            "source_frame_index": 101,
            "provenance_status": "DIRECT_PRIMARY",
        }
    ]
    result = reconcile_seat_timeline_candidates(
        existing,
        [_candidate("CALL")],
        mode=SeatTimelineMode.APPLY,
        source_fps=20.0,
    )

    assert result.final_actions == existing
    assert result.candidates[0].disposition == "CORROBORATED"
    assert result.metrics["duplicate_candidates_suppressed"] == 1
    assert result.accepted_candidates == []


def test_existing_conflicting_direct_action_is_preserved() -> None:
    existing = [
        {
            "hand_id": HAND_A,
            "street": "preflop",
            "actor": "PlayerA",
            "actor_seat": 2,
            "semantic_action": "CALL",
            "source_frame_index": 101,
            "provenance_status": "DIRECT_PRIMARY",
        }
    ]
    result = reconcile_seat_timeline_candidates(
        existing,
        [_candidate("RAISE")],
        mode=SeatTimelineMode.APPLY,
        source_fps=20.0,
    )

    assert result.final_actions == existing
    assert result.candidates[0].disposition == "CONFLICT"
    assert result.metrics["conflicting_actions"] == 1
    assert result.accepted_candidates == []


def test_candidate_rejected_by_betting_rules_is_transactional() -> None:
    model = _raised_heads_up()
    before = deepcopy(model.__dict__)

    result = apply_seat_timeline_candidate(model, _candidate("CHECK", stack_after=1_000))

    assert result["status"] == "CONTRADICTED"
    assert model.__dict__ == before


def test_check_with_unchanged_stack_is_supporting_evidence() -> None:
    model = BettingRound(
        ["PlayerA", "PlayerB"],
        stacks={"PlayerA": 1_000, "PlayerB": 1_000},
        action_order=["PlayerA", "PlayerB"],
        first_actor="PlayerA",
        minimum_open_size=100,
    )
    result = apply_seat_timeline_candidate(
        model,
        _candidate("CHECK", stack_before=1_000, stack_after=1_000),
    )

    assert result["status"] == "SUPPORTED"
    assert result["stack_validation"] == "SUPPORTED_ZERO_DELTA"


def test_call_with_decreased_stack_is_supporting_evidence() -> None:
    model = _raised_heads_up()
    result = apply_seat_timeline_candidate(
        model,
        _candidate("CALL", stack_before=1_000, stack_after=800),
    )

    assert result["status"] == "SUPPORTED"
    assert result["semantic_action"] == "CALL"
    assert model.players["PlayerA"].street_contribution == 300


def test_bad_stack_ocr_does_not_override_authoritative_stack() -> None:
    model = _raised_heads_up()
    result = apply_seat_timeline_candidate(
        model,
        _candidate("CALL", stack_before=99_999, stack_after=99_998),
    )

    assert result["status"] == "SUPPORTED"
    assert result["stack_validation"] == "CONTRADICTED_DELTA"
    assert model.players["PlayerA"].stack_remaining == 700
    assert model.players["PlayerA"].street_contribution == 300


def test_aggressive_stack_delta_is_constraint_only_not_exact_raise_sizing() -> None:
    model = _raised_heads_up()
    before = deepcopy(model)
    candidate = _candidate(
        "RAISE",
        stack_before=1_000,
        stack_after=700,
    )

    result = apply_seat_timeline_candidate(model, candidate)

    assert result["status"] == "UNRESOLVED"
    assert "AGGRESSIVE_AMOUNT_REQUIRES_EXISTING_SIZING_AUTHORITY" in result[
        "rejection_reasons"
    ]
    assert model.__dict__ == before.__dict__


def test_cross_street_visual_sandwich_is_prohibited() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, street="preflop"))
    timeline.observe(_overlay(100, "CALL", street="preflop"))
    timeline.observe(_identity(104, stack=800, street="flop"))

    event = timeline.finish()[0]
    assert event.boundary_safe is False
    assert "CROSS_STREET" in event.rejection_reasons


def test_cross_hand_visual_sandwich_is_prohibited() -> None:
    timeline = TemporalSeatTimeline()
    timeline.observe(_identity(90, hand=HAND_A))
    timeline.observe(_overlay(100, "CALL", hand=HAND_A))
    timeline.observe(_identity(104, stack=800, hand=HAND_B))

    event = timeline.finish()[0]
    assert event.boundary_safe is False
    assert "CROSS_HAND" in event.rejection_reasons


def test_stable_same_hand_identity_can_bind_one_sided_candidate() -> None:
    candidate = _candidate(
        "CALL",
        player=None,
        identity_evidence_type="ONE_SIDED_IDENTITY",
        actor_status="UNRESOLVED",
    )
    candidate.before_identity = "PlayerA"
    candidate.before_identity_trusted = True

    bound = bind_candidate_scope(
        candidate,
        hand_id=HAND_A,
        hand_epoch_id=HAND_A,
        street="preflop",
        physical_street="preflop",
        stable_identity="PlayerA",
        boundary_safe=True,
    )

    assert bound.player == "PlayerA"
    assert bound.identity_evidence_type == "STABLE_SAME_HAND_SEAT_IDENTITY"
    assert bound.actor_status == "RESOLVED"


def test_feature_mode_default_is_off(monkeypatch) -> None:
    monkeypatch.delenv("SEAT_TIMELINE_DIRECT_EVIDENCE_MODE", raising=False)

    assert SeatTimelineMode.from_env() is SeatTimelineMode.OFF


def test_feature_mode_off_returns_no_events_or_metrics() -> None:
    result = reconcile_seat_timeline_candidates(
        [],
        [_candidate("CALL")],
        mode=SeatTimelineMode.OFF,
    )

    assert result.candidates == []
    assert result.accepted_candidates == []
    assert result.metrics["seat_visual_occurrences_total"] == 0


def test_shadow_creates_diagnostics_but_leaves_stream_unchanged() -> None:
    existing = [{"semantic_action": "FOLD", "actor": "PlayerB"}]
    result = reconcile_seat_timeline_candidates(
        existing,
        [_candidate("CALL")],
        mode=SeatTimelineMode.SHADOW,
    )

    assert result.final_actions == existing
    assert result.metrics["new_candidate_actions"] == 1
    assert result.metrics["accepted_candidates_if_apply"] == 1
    assert result.accepted_candidates == []


def test_apply_candidate_fills_missing_action_through_betting_round() -> None:
    model = _raised_heads_up()
    candidate = _candidate("CALL", stack_before=1_000, stack_after=800)
    reconciled = reconcile_seat_timeline_candidates(
        [],
        [candidate],
        mode=SeatTimelineMode.APPLY,
    )

    assert len(reconciled.accepted_candidates) == 1
    applied = apply_seat_timeline_candidate(model, reconciled.accepted_candidates[0])
    assert applied["status"] == "SUPPORTED"
    assert applied["provenance_status"] == "DIRECT_VISUAL"
    assert model.next_actor() is None


def test_visual_vocabulary_is_generic_and_rejects_unrelated_identity_text() -> None:
    assert normalize_pokerdom_action_ocr("_YPABHMBAET").action == "CALL"
    assert normalize_pokerdom_action_ocr("-4EK").action == "CHECK"
    assert normalize_pokerdom_action_ocr("tNOBbILUAET").action == "RAISE"
    assert normalize_pokerdom_action_ocr("tCTABUT").action == "BET"
    assert normalize_pokerdom_action_ocr("-BA-BAHK").action == "ALL_IN"
    assert normalize_pokerdom_action_ocr("PlayerA").action is None
    assert normalize_pokerdom_action_ocr("master3anosov").action is None


def _scope_frame(frame: int, *, street: str, player: str = "PlayerA") -> FrameResult:
    return FrameResult(
        parser_meta=ParserMeta(frame_index=frame),
        table_context=TableContext(
            street=street,
            physical_board_street=street,
        ),
        seats=[
            SeatInfo(
                seat_no=2,
                nick=player,
                nick_raw=player,
                seat_active=True,
            )
        ],
    )


def test_scope_binds_distinct_hand_id_and_epoch_id_without_false_conflict() -> None:
    source_occurrence_id = _candidate("CALL", hand="raw-unbound").occurrence_id
    scoped, report = scope_seat_timeline_candidates(
        [_candidate("CALL", hand="raw-unbound")],
        frame_results=[
            _scope_frame(90, street="preflop"),
            _scope_frame(110, street="preflop"),
        ],
        authoritative_epochs=[
            {
                "epoch_id": "epoch-current",
                "hand_id": "hand-number-current",
                "start_boundary": {"absolute_frame_index": 0},
                "end_boundary": {"absolute_frame_index": 200},
            }
        ],
    )

    assert report["boundary_safe"] == 1
    assert scoped[0].hand_id == "hand-number-current"
    assert scoped[0].hand_epoch_id == "epoch-current"
    assert scoped[0].boundary_safe is True
    assert scoped[0].player == "PlayerA"
    assert scoped[0].occurrence_id != source_occurrence_id
    assert (
        scoped[0].recognition_evidence["source_occurrence_id"]
        == source_occurrence_id
    )


def test_scoped_logical_id_distinguishes_action_with_same_interval() -> None:
    common = {
        "frame_results": [
            _scope_frame(90, street="preflop"),
            _scope_frame(110, street="preflop"),
        ],
        "authoritative_epochs": [
            {
                "epoch_id": HAND_A,
                "start_boundary": {"absolute_frame_index": 0},
                "end_boundary": {"absolute_frame_index": 200},
            }
        ],
    }
    call, _ = scope_seat_timeline_candidates([_candidate("CALL")], **common)
    check, _ = scope_seat_timeline_candidates([_candidate("CHECK")], **common)

    assert call[0].occurrence_id != check[0].occurrence_id


def test_scope_rejects_physical_street_transition_sandwich() -> None:
    scoped, report = scope_seat_timeline_candidates(
        [_candidate("CALL")],
        frame_results=[
            _scope_frame(90, street="preflop"),
            _scope_frame(110, street="flop"),
        ],
        authoritative_epochs=[
            {
                "epoch_id": HAND_A,
                "start_boundary": {"absolute_frame_index": 0},
                "end_boundary": {"absolute_frame_index": 200},
            }
        ],
    )

    assert report["boundary_safe"] == 0
    assert scoped[0].boundary_safe is False
    assert "PHYSICAL_STREET_SANDWICH_UNRESOLVED" in scoped[0].rejection_reasons


def _primary_hand_with_candidate(candidate: SeatTimelineEvidence) -> dict:
    return {
        "hand_id": "hand-current",
        "authoritative_epoch_id": HAND_A,
        "seat_map": {1: "P1", 2: "P2", 3: "P3"},
        "active_players_at_hand_start": ["P1", "P2", "P3"],
        "starting_stacks": {"P1": 1_000, "P2": 1_000, "P3": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind",
                "actor": "P2",
                "actor_seat": 2,
                "actor_resolved": True,
                "amount": 50,
            },
            {
                "event_type": "posts_big_blind",
                "actor": "P3",
                "actor_seat": 3,
                "actor_resolved": True,
                "amount": 100,
            },
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "seat_timeline_apply_candidates": [candidate.public()],
    }


def _primary_row(frame: int = 120) -> dict:
    return {
        "source_frame_index": frame,
        "merge_frame_pos": 0,
        "timestamp_sec": frame / 20.0,
        "street": "preflop",
        "physical_board_street": "preflop",
    }


def test_primary_reconstructor_publishes_supported_seat_timeline_direct_event() -> None:
    candidate = _candidate(
        "CALL",
        player="P1",
        hand=HAND_A,
        stack_before=1_000,
        stack_after=900,
    )
    hand = _primary_hand_with_candidate(candidate)

    report = apply_primary_betting_reconstruction(hand, anchors=[_primary_row()])

    direct = [
        event
        for event in report["events"]
        if event.get("seat_timeline_occurrence_id") == candidate.occurrence_id
    ]
    assert len(direct) == 1
    assert direct[0]["provenance_status"] == "DIRECT_VISUAL"
    assert direct[0]["semantic_action"] == "CALL"
    assert direct[0]["incremental_amount"] == 100
    assert report["seat_timeline_application"]["supported"] == 1


def test_primary_reconstructor_rejects_illegal_direct_candidate_without_state_commit() -> None:
    candidate = _candidate(
        "CHECK",
        player="P1",
        hand=HAND_A,
        stack_before=1_000,
        stack_after=1_000,
    )
    hand = _primary_hand_with_candidate(candidate)

    report = apply_primary_betting_reconstruction(hand, anchors=[_primary_row()])

    assert not any(
        event.get("seat_timeline_occurrence_id") == candidate.occurrence_id
        for event in report["events"]
    )
    application = report["seat_timeline_application"]
    assert application["supported"] == 0
    assert application["contradicted"] == 1
    assert application["rows"][0]["state_mutated"] is False

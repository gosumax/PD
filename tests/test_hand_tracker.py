"""Required shadow HandTracker/HandEpoch identity and lifecycle cases."""

from __future__ import annotations

from typing import Iterable

import pytest

from app.event_core import (
    BoundaryConfidence,
    HandBoundaryReason,
    HandEpochStatus,
    HandEvidence,
    HandTracker,
    MembershipRelationship,
    MessageOccurrenceBuilder,
    Observation,
    ObservationSource,
    SourceIdentity,
    TableIdentity,
    create_message_observation,
    create_source_identity,
    create_table_identity,
)
from app.models.frame_record import FrameResult
from app.pipeline.hand_pipeline import HandPipeline


def _source(key: str = "hand-tracker:test") -> SourceIdentity:
    return create_source_identity(stable_key=key, source_kind="synthetic")


def _table(source: SourceIdentity, slot: int = 0) -> TableIdentity:
    return create_table_identity(
        source,
        table_slot=slot,
        layout_profile="hand-tracker-test-layout",
    )


def _observation(
    source: SourceIdentity,
    table: TableIdentity,
    *,
    frame: int,
    text: str,
    visibility_break_before: bool = False,
):
    observation = Observation(
        source_id=source.source_id,
        table_id=table.table_id,
        frame_index=frame,
        video_time_ms=frame * 100,
        source=ObservationSource.MANUAL,
        kind="text",
        raw_value=text,
        normalized_value=text,
        extractor_version="hand-tracker-test-v1",
        normalizer_version="hand-tracker-test-v1",
        semantic_hint="dealer_chat_message",
    )
    return create_message_observation(
        observation,
        normalized_text=text,
        visibility_break_before=visibility_break_before,
    )


def _evidence_stream(
    source: SourceIdentity,
    table: TableIdentity,
    rows: Iterable[tuple[int, str, str, str | None]],
) -> tuple[HandEvidence, ...]:
    row_list = list(rows)
    observations = [
        _observation(source, table, frame=frame, text=text)
        for frame, text, _, _ in row_list
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    semantics = {frame: (event_type, actor) for frame, _, event_type, actor in row_list}
    return tuple(
        HandEvidence(
            occurrence=occurrence,
            event_type=semantics[occurrence.first_absolute_frame_index][0],
            actor=semantics[occurrence.first_absolute_frame_index][1],
        )
        for occurrence in occurrences
    )


def _track(
    source: SourceIdentity,
    table: TableIdentity,
    rows: Iterable[tuple[int, str, str, str | None]],
):
    tracker = HandTracker(table)
    tracker.track(_evidence_stream(source, table, rows))
    return tracker


def test_case_a_normal_two_hands() -> None:
    source, table = _source(), None
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A ante 10", "posts_ante", "A"),
            (1, "B small blind 50", "posts_small_blind", "B"),
            (2, "C big blind 100", "posts_big_blind", "C"),
            (3, "A raises 250", "raises_to", "A"),
            (4, "A collected 500", "collected_main_pot", "A"),
            (5, "A ante 10 hand two", "posts_ante", "A"),
            (6, "B small blind 50 hand two", "posts_small_blind", "B"),
            (7, "C big blind 100 hand two", "posts_big_blind", "C"),
            (8, "A folds hand two", "folds", "A"),
        ],
    )

    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[0].status is HandEpochStatus.CLOSED
    assert epochs[1].status is HandEpochStatus.OPEN
    assert epochs[0].epoch_id != epochs[1].epoch_id
    assert HandBoundaryReason.EXPLICIT_RESULT in {
        row.reason for row in epochs[0].end_evidence
    }


def test_case_b_repeated_frames_are_one_occurrence_and_one_epoch() -> None:
    source = _source("hand-tracker:repeated")
    table = _table(source)
    messages = [
        _observation(source, table, frame=frame, text="A raises 200")
        for frame in (100, 101, 102)
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)
    tracker = HandTracker(table)
    tracker.track([HandEvidence(occurrence=occurrences[0], event_type="raises_to", actor="A")])

    assert len(occurrences) == 1
    assert len(tracker.epochs(table.table_id)) == 1
    assert len(tracker.epochs(table.table_id)[0].occurrence_refs) == 1


def test_case_c_chunk_overlap_keeps_epoch_identity_and_membership() -> None:
    source = _source("hand-tracker:overlap")
    table = _table(source)
    original = [
        _observation(source, table, frame=0, text="A small blind"),
        _observation(source, table, frame=1, text="B big blind"),
        _observation(source, table, frame=2, text="A raises"),
        _observation(source, table, frame=3, text="A collected"),
        _observation(source, table, frame=4, text="A small blind next"),
    ]
    whole_occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(original)
    overlap_occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build([original[0], original[1], original[2], original[2], original[3], original[3], original[4]])
    event_types = {
        0: "posts_small_blind",
        1: "posts_big_blind",
        2: "raises_to",
        3: "collected_main_pot",
        4: "posts_small_blind",
    }

    def run(occurrences):
        tracker = HandTracker(table)
        tracker.track(
            HandEvidence(
                occurrence=row,
                event_type=event_types[row.first_absolute_frame_index],
            )
            for row in occurrences
        )
        return tracker.snapshot(table.table_id)

    whole = run(whole_occurrences)
    overlap = run(overlap_occurrences)
    assert [row.epoch_id for row in whole.epochs] == [row.epoch_id for row in overlap.epochs]
    assert [row.occurrence_refs for row in whole.epochs] == [row.occurrence_refs for row in overlap.epochs]


def test_partial_occurrence_groups_with_shared_absolute_evidence_do_not_split() -> None:
    source = _source("hand-tracker:partial-overlap-groups")
    table = _table(source)
    observations = [
        _observation(source, table, frame=100, text="A raises 200"),
        _observation(source, table, frame=101, text="A raises 200"),
        _observation(source, table, frame=102, text="A raises 200"),
    ]
    builder = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id)
    left = builder.build(observations[:2])[0]
    right = builder.build(observations[1:])[0]
    assert left.message_occurrence_id != right.message_occurrence_id
    assert set(left.source_observation_refs) & set(right.source_observation_refs)

    tracker = HandTracker(table)
    tracker.track(
        [
            HandEvidence(occurrence=left, event_type="raises_to", actor="A"),
            HandEvidence(occurrence=right, event_type="raises_to", actor="A"),
        ]
    )

    assert len(tracker.epochs(table.table_id)) == 1
    assert tracker.snapshot(table.table_id).occurrence_membership[-1].relationship is MembershipRelationship.OVERLAP_DUPLICATE


def test_case_d_range_start_mid_hand_creates_partial_then_normal_epoch() -> None:
    source = _source("hand-tracker:partial")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (10, "A calls 100", "calls", "A"),
            (11, "B collected", "collected_main_pot", "B"),
            (12, "A small blind next", "posts_small_blind", "A"),
            (13, "B big blind next", "posts_big_blind", "B"),
        ],
    )
    first, second = tracker.epochs(table.table_id)
    assert first.start_boundary.partial is True
    assert first.confidence is BoundaryConfidence.AMBIGUOUS
    assert first.start_evidence[0].reason is HandBoundaryReason.PARTIAL_STREAM_START
    assert first.status is HandEpochStatus.CLOSED
    assert second.start_boundary.partial is False


def test_case_e_missing_winner_uses_complete_next_forced_cycle() -> None:
    source = _source("hand-tracker:missing-winner")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A raises", "raises_to", "A"),
            (10, "A small blind", "posts_small_blind", "A"),
            (11, "B big blind", "posts_big_blind", "B"),
            (12, "A raises", "raises_to", "A"),
        ],
    )
    first, second = tracker.epochs(table.table_id)
    assert first.status is HandEpochStatus.CLOSED
    assert first.end_evidence[-1].reason is HandBoundaryReason.NEXT_HAND_START
    assert second.confidence is BoundaryConfidence.DERIVED
    assert second.start_evidence[0].reason is HandBoundaryReason.FORCED_BET_CYCLE


def test_case_f_incomplete_forced_prefix_uses_remaining_structure() -> None:
    source = _source("hand-tracker:incomplete-prefix")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind old", "posts_small_blind", "A"),
            (1, "B big blind old", "posts_big_blind", "B"),
            (2, "A calls old", "calls", "A"),
            (20, "B big blind only", "posts_big_blind", "B"),
            (21, "A raises after missing sb", "raises_to", "A"),
        ],
    )
    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[1].start_evidence[0].reason is HandBoundaryReason.INCOMPLETE_FORCED_BET_PREFIX
    assert epochs[1].confidence is BoundaryConfidence.DERIVED


def test_case_g_identical_consecutive_hands_do_not_false_merge() -> None:
    source = _source("hand-tracker:identical")
    table = _table(source)
    # Same textual events recur outside visual-continuity distance.  Occurrence
    # replay status remains only a candidate; structural chronology wins.
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind 50", "posts_small_blind", "A"),
            (1, "B big blind 100", "posts_big_blind", "B"),
            (2, "A folds", "folds", "A"),
            (3, "B collected 150", "collected_main_pot", "B"),
            (20, "A small blind 50", "posts_small_blind", "A"),
            (21, "B big blind 100", "posts_big_blind", "B"),
            (22, "A folds", "folds", "A"),
            (23, "B collected 150", "collected_main_pot", "B"),
        ],
    )
    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[0].epoch_id != epochs[1].epoch_id
    assert all(len(epoch.occurrence_refs) == 4 for epoch in epochs)


def test_case_h_ocr_gap_does_not_false_split() -> None:
    source = _source("hand-tracker:gap")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A raises", "raises_to", "A"),
            (200, "B calls after OCR gap", "calls", "B"),
        ],
    )
    assert len(tracker.epochs(table.table_id)) == 1


def test_confirmed_table_anchor_with_board_and_pot_reset_is_explainable_boundary() -> None:
    source = _source("hand-tracker:table-anchor")
    table = _table(source)
    evidence = _evidence_stream(
        source,
        table,
        [
            (0, "A raises", "raises_to", "A"),
            (10, "new table snapshot", "unknown", None),
        ],
    )
    anchored = evidence[1].model_copy(
        update={"strong_table_anchor": True, "board_reset": True, "pot_reset": True}
    )
    tracker = HandTracker(table)
    tracker.track([evidence[0], anchored])

    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[1].confidence is BoundaryConfidence.CONFIRMED
    assert {row.reason for row in epochs[1].start_evidence} == {
        HandBoundaryReason.STRONG_TABLE_ANCHOR,
        HandBoundaryReason.BOARD_RESET,
        HandBoundaryReason.POT_RESET,
    }


def test_case_i_table_state_isolation_for_interleaved_evidence() -> None:
    source = _source("hand-tracker:tables")
    table_a, table_b = _table(source, 0), _table(source, 1)
    evidence_a = _evidence_stream(
        source,
        table_a,
        [(0, "A raises", "raises_to", "A"), (2, "A collected", "collected_main_pot", "A")],
    )
    evidence_b = _evidence_stream(
        source,
        table_b,
        [(1, "B calls", "calls", "B"), (3, "B collected", "collected_main_pot", "B")],
    )
    tracker = HandTracker(table_identities=(table_a, table_b))
    tracker.track([evidence_a[0], evidence_b[0], evidence_a[1], evidence_b[1]])

    epoch_a = tracker.epochs(table_a.table_id)[0]
    epoch_b = tracker.epochs(table_b.table_id)[0]
    assert epoch_a.table_identity == table_a
    assert epoch_b.table_identity == table_b
    assert epoch_a.sequence_ordinal == epoch_b.sequence_ordinal == 0
    assert epoch_a.epoch_id != epoch_b.epoch_id


def test_case_j_deterministic_replay_has_same_ids_and_membership() -> None:
    source = _source("hand-tracker:deterministic")
    table = _table(source)
    evidence = _evidence_stream(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A folds", "folds", "A"),
            (3, "B collected", "collected_main_pot", "B"),
        ],
    )
    first, second = HandTracker(table), HandTracker(table)
    first.track(evidence)
    second.track(evidence)

    assert first.snapshot(table.table_id) == second.snapshot(table.table_id)


def test_replay_candidate_after_new_hand_can_attach_to_original_epoch() -> None:
    source = _source("hand-tracker:replay")
    table = _table(source)
    observations = [
        _observation(source, table, frame=0, text="A raises"),
        _observation(source, table, frame=1, text="B collected"),
        _observation(source, table, frame=10, text="A small blind next"),
        _observation(
            source,
            table,
            frame=20,
            text="B collected",
            visibility_break_before=True,
        ),
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    types = {0: "raises_to", 1: "collected_main_pot", 10: "posts_small_blind", 20: "collected_main_pot"}
    tracker = HandTracker(table)
    tracker.track(
        HandEvidence(occurrence=row, event_type=types[row.first_absolute_frame_index])
        for row in occurrences
    )

    membership = tracker.snapshot(table.table_id).occurrence_membership
    assert len(tracker.epochs(table.table_id)) == 2
    assert membership[-1].relationship is MembershipRelationship.REPLAY
    assert membership[-1].epoch_id == tracker.epochs(table.table_id)[0].epoch_id


def test_hand_epoch_models_are_deeply_immutable_at_the_public_boundary() -> None:
    source = _source("hand-tracker:immutable")
    table = _table(source)
    tracker = _track(source, table, [(0, "A calls", "calls", "A")])
    epoch = tracker.epochs(table.table_id)[0]

    with pytest.raises(Exception):
        epoch.status = HandEpochStatus.CLOSED  # type: ignore[misc]


def test_shadow_pipeline_hook_keeps_production_result_identical() -> None:
    source = _source("hand-tracker:pipeline-shadow")
    table = _table(source)

    def fake_parse(*, image_path: str, frame_index: int) -> FrameResult:
        if frame_index == 0:
            text = "[10:00] hand 1 starts"
            event = {
                "event_type": "hand_start",
                "hand_id": "1",
                "raw_line": text,
                "normalized_line": text,
            }
        else:
            text = "[10:01] A collected main pot 100"
            event = {
                "event_type": "collected_main_pot",
                "nick_resolved": "A",
                "amount": 100,
                "raw_line": text,
                "normalized_line": text,
            }
        return FrameResult(
            parser_meta={
                "frame_index": frame_index,
                "image_path": image_path,
                "parser_version": "shadow-integration-test-v1",
            },
            table_context={
                "chat_raw": text,
                "chat_normalized": text,
                "chat_reconstruction_lines": [text],
                "chat_events": [event],
            },
        )

    control = HandPipeline(use_ocr_stub=True)
    shadow = HandPipeline(
        use_ocr_stub=True,
        shadow_hand_tracking=True,
        shadow_source_identity=source,
        shadow_table_identity=table,
    )
    control.frame_parser.parse = fake_parse  # type: ignore[method-assign]
    shadow.frame_parser.parse = fake_parse  # type: ignore[method-assign]

    control_result = control.parse_hand(["frame-0.png", "frame-1.png"], frame_indices=[0, 1])
    shadow_result = shadow.parse_hand(["frame-0.png", "frame-1.png"], frame_indices=[0, 1])

    shadow_payload = shadow_result.model_dump()
    control_payload = control_result.model_dump()
    (shadow_payload.get("hand") or {}).get("hand_assembly_report", {}).pop("runtime_timing", None)
    (control_payload.get("hand") or {}).get("hand_assembly_report", {}).pop("runtime_timing", None)
    assert shadow_payload == control_payload
    assert shadow.shadow_hand_epoch_debug is not None
    assert shadow.shadow_hand_epoch_debug["status"] == "ok"
    assert shadow.shadow_hand_epoch_debug["message_observations_in_call"] == 2
    assert shadow.shadow_hand_epoch_debug["occurrences_in_call"] == 2
    assert [
        row["first_absolute_frame_index"]
        for row in shadow.shadow_hand_epoch_debug["occurrence_diagnostics"]
    ] == [0, 1]
    assert "epochs" not in shadow_result.model_dump()

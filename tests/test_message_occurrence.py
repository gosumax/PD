"""Focused tests for shadow dealer-chat message occurrence identity."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.event_core import (
    MessageObservation,
    MessageOccurrence,
    MessageOccurrenceBuilder,
    MessagePosition,
    Observation,
    ObservationSource,
    OccurrenceStatus,
    SourceIdentity,
    TableIdentity,
    adapt_frame_reconstructed_messages,
    create_chunk_identity,
    create_frame_identity,
    create_message_observation,
    create_source_identity,
    create_table_identity,
    extract_chat_timestamp,
)
from app.models.frame_record import FrameResult
from app.parsers.chat_reconstruction import ChatBlockReconstructor
from app.roi.chat_blocks import ChatBlock


def _source(stable_key: str = "message-test:source") -> SourceIdentity:
    return create_source_identity(stable_key=stable_key, source_kind="synthetic")


def _table(source: SourceIdentity, slot: int = 0) -> TableIdentity:
    return create_table_identity(
        source,
        table_slot=slot,
        layout_profile="message-test-layout",
    )


def _message(
    source: SourceIdentity,
    table: TableIdentity,
    *,
    frame: int,
    raw: str,
    normalized: str | None = None,
    position: MessagePosition | None = None,
    chat_timestamp: str | None = None,
    lineage_key: str | None = None,
    raw_text_lines: tuple[str, ...] | None = None,
    visibility_break_before: bool = False,
) -> MessageObservation:
    observation = Observation(
        source_id=source.source_id,
        table_id=table.table_id,
        frame_index=frame,
        video_time_ms=frame * 100,
        source=ObservationSource.MANUAL,
        kind="text",
        raw_value=raw,
        normalized_value=normalized or raw,
        extractor_version="message-test-v1",
        normalizer_version="message-test-normalizer-v1",
        semantic_hint="dealer_chat_message",
    )
    return create_message_observation(
        observation,
        raw_text_lines=raw_text_lines,
        normalized_text=normalized or raw,
        position=position,
        chat_timestamp=chat_timestamp,
        lineage_key=lineage_key,
        visibility_break_before=visibility_break_before,
    )


def _builder(source: SourceIdentity, table: TableIdentity) -> MessageOccurrenceBuilder:
    return MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id)


def test_persistent_visibility_three_frames_is_one_occurrence() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(source, table, frame=frame, raw="Alice folds")
        for frame in (100, 101, 102)
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(observations) == 3
    assert len(occurrences) == 1
    assert len(occurrences[0].observation_refs) == 3
    assert occurrences[0].status is OccurrenceStatus.CONTINUED
    assert occurrences[0].first_absolute_frame_index == 100
    assert occurrences[0].last_absolute_frame_index == 102


def test_ocr_raw_variants_are_preserved_in_one_continuous_occurrence() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(
            source,
            table,
            frame=100,
            raw="A1ice folds",
            normalized="Alice folds",
        ),
        _message(
            source,
            table,
            frame=101,
            raw="Alice folds",
            normalized="Alice folds",
        ),
    ]

    occurrence = _builder(source, table).build(observations)[0]

    assert occurrence.raw_text_variants == ("A1ice folds", "Alice folds")
    assert occurrence.normalized_text == "Alice folds"
    assert len(occurrence.source_observation_refs) == 2
    assert observations[0].observation.raw_value == "A1ice folds"


def test_same_normalized_text_later_starts_distinct_occurrence() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(source, table, frame=100, raw="Alice folds"),
        _message(source, table, frame=500, raw="Alice folds"),
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(occurrences) == 2
    assert occurrences[0].message_occurrence_id != occurrences[1].message_occurrence_id
    assert occurrences[1].status is OccurrenceStatus.FRESH
    assert occurrences[1].replay_candidate_of is None


def test_same_text_after_short_visibility_break_is_replay_candidate_not_deleted() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(source, table, frame=100, raw="Alice folds"),
        _message(
            source,
            table,
            frame=101,
            raw="Alice folds",
            visibility_break_before=True,
        ),
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(occurrences) == 2
    assert len(occurrences[0].observation_refs) == 1
    assert len(occurrences[1].observation_refs) == 1
    assert occurrences[1].status is OccurrenceStatus.REPLAY_CANDIDATE
    assert occurrences[1].replay_candidate_of == occurrences[0].message_occurrence_id


def test_immediate_same_text_with_new_timestamp_is_distinct_and_not_replay() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(
            source,
            table,
            frame=100,
            raw="12:10 Alice folds",
            normalized="12:10 Alice folds",
            chat_timestamp="12:10",
            position=MessagePosition(message_index=0),
        ),
        _message(
            source,
            table,
            frame=101,
            raw="12:11 Alice folds",
            normalized="12:10 Alice folds",
            chat_timestamp="12:11",
            position=MessagePosition(message_index=1),
        ),
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(occurrences) == 2
    assert all(row.status is OccurrenceStatus.FRESH for row in occurrences)


def test_same_text_same_frame_at_different_positions_is_distinct() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(
            source,
            table,
            frame=100,
            raw="Alice folds",
            position=MessagePosition(message_index=0, y_coordinate=100),
        ),
        _message(
            source,
            table,
            frame=100,
            raw="Alice folds",
            position=MessagePosition(message_index=1, y_coordinate=140),
        ),
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(occurrences) == 2
    assert occurrences[0].message_occurrence_id != occurrences[1].message_occurrence_id


def test_multiple_visible_messages_continue_independently_across_frames() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(
            source,
            table,
            frame=100,
            raw="Alice folds",
            position=MessagePosition(message_index=0),
        ),
        _message(
            source,
            table,
            frame=100,
            raw="Bob checks",
            position=MessagePosition(message_index=1),
        ),
        _message(
            source,
            table,
            frame=101,
            raw="Alice folds",
            position=MessagePosition(message_index=0),
        ),
        _message(
            source,
            table,
            frame=101,
            raw="Bob checks",
            position=MessagePosition(message_index=1),
        ),
    ]

    occurrences = _builder(source, table).build(observations)

    assert len(occurrences) == 2
    assert {row.normalized_text: len(row.observation_refs) for row in occurrences} == {
        "Alice folds": 2,
        "Bob checks": 2,
    }


def test_multiline_ocr_lines_form_one_message_occurrence() -> None:
    source = _source()
    table = _table(source)
    message = _message(
        source,
        table,
        frame=100,
        raw="12:10 Alice raises\nto 500",
        normalized="12:10 Alice raises to 500",
        raw_text_lines=("12:10 Alice raises", "to 500"),
        position=MessagePosition(message_index=0, line_index=4),
    )

    occurrence = _builder(source, table).build([message])[0]

    assert occurrence.raw_text_line_variants == (
        ("12:10 Alice raises", "to 500"),
    )
    assert occurrence.raw_text_variants == ("12:10 Alice raises\nto 500",)
    assert len(occurrence.observation_refs) == 1


def test_existing_chat_reconstructor_stitch_can_feed_one_message_occurrence() -> None:
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    block = ChatBlock(block_id="chat-1", x1=0, y1=0, x2=100, y2=40, order_index=1)
    reconstruction = reconstructor.process_frame(
        frame_index=1,
        blocks=[block],
        read_block_lines=lambda _block: ["12:10 Alice raises", "to 500"],
    )
    assert reconstruction["reconstructed_messages"] == ["12:10 Alice raises to 500"]

    source = _source()
    table = _table(source)
    frame_identity = create_frame_identity(
        source,
        table=table,
        absolute_frame_index=100,
        decoder_timestamp_ms=10_000,
    )
    frame_result = FrameResult()
    frame_result.table_context.chat_reconstruction_lines = list(
        reconstruction["reconstructed_messages"]
    )
    frame_result.parser_meta.chat_reconstruction_debug = dict(reconstruction)
    messages = adapt_frame_reconstructed_messages(
        frame_result,
        frame_identity=frame_identity,
        source=ObservationSource.OCR,
    )
    occurrences = _builder(source, table).build(messages)

    assert len(messages) == 1
    assert messages[0].raw_text_lines == ("12:10 Alice raises", "to 500")
    assert len(occurrences) == 1
    assert occurrences[0].raw_text_line_variants == (
        ("12:10 Alice raises", "to 500"),
    )
    assert occurrences[0].normalized_text == "12:10 Alice raises to 500"


def test_same_message_on_different_tables_has_distinct_identity() -> None:
    source = _source()
    table_zero = _table(source, 0)
    table_one = _table(source, 1)
    on_zero = _message(source, table_zero, frame=100, raw="Alice folds")
    on_one = _message(source, table_one, frame=100, raw="Alice folds")

    occurrence_zero = _builder(source, table_zero).build([on_zero])[0]
    occurrence_one = _builder(source, table_one).build([on_one])[0]

    assert occurrence_zero.table_id != occurrence_one.table_id
    assert occurrence_zero.message_occurrence_id != occurrence_one.message_occurrence_id


def test_same_message_on_different_sources_has_distinct_identity() -> None:
    source_a = _source("message-test:source-a")
    source_b = _source("message-test:source-b")
    table_a = _table(source_a)
    table_b = _table(source_b)
    occurrence_a = _builder(source_a, table_a).build(
        [_message(source_a, table_a, frame=100, raw="Alice folds")]
    )[0]
    occurrence_b = _builder(source_b, table_b).build(
        [_message(source_b, table_b, frame=100, raw="Alice folds")]
    )[0]

    assert occurrence_a.source_id != occurrence_b.source_id
    assert occurrence_a.message_occurrence_id != occurrence_b.message_occurrence_id


def test_chunked_and_unchunked_inputs_produce_same_occurrence_set() -> None:
    source = _source()
    table = _table(source)
    observations = {
        frame: _message(source, table, frame=frame, raw="Alice folds")
        for frame in (100, 101, 102)
    }
    whole = _builder(source, table).build(
        [observations[100], observations[101], observations[102]]
    )
    combined_overlapping_chunks = _builder(source, table).build(
        [observations[100], observations[101], observations[101], observations[102]]
    )

    assert whole == combined_overlapping_chunks
    assert whole[0].message_occurrence_id == combined_overlapping_chunks[0].message_occurrence_id
    assert len(combined_overlapping_chunks[0].observation_refs) == 3


def test_chunk_context_does_not_change_underlying_message_observation_identity() -> None:
    source = _source()
    table = _table(source)
    left = create_chunk_identity(
        source,
        start_absolute_frame=90,
        end_absolute_frame_exclusive=102,
        overlap_after_frames=2,
    )
    right = create_chunk_identity(
        source,
        start_absolute_frame=100,
        end_absolute_frame_exclusive=110,
        overlap_before_frames=2,
    )
    from_left = create_frame_identity(
        source,
        table=table,
        chunk=left,
        chunk_local_ordinal=10,
        absolute_frame_index=100,
        decoder_timestamp_ms=10_000,
    )
    from_right = create_frame_identity(
        source,
        table=table,
        chunk=right,
        chunk_local_ordinal=0,
        absolute_frame_index=100,
        decoder_timestamp_ms=10_000,
    )
    message = _message(source, table, frame=100, raw="Alice folds")

    assert from_left.chunk_id != from_right.chunk_id
    assert from_left.frame_id == from_right.frame_id == message.frame_id
    assert _builder(source, table).build([message, message])[0].observation_refs == (
        message.message_observation_id,
    )


def test_builder_is_deterministic_for_same_ordered_input() -> None:
    source = _source()
    table = _table(source)
    observations = [
        _message(source, table, frame=100, raw="Alice folds"),
        _message(source, table, frame=101, raw="Alice folds"),
        _message(source, table, frame=107, raw="Alice folds"),
    ]

    first = _builder(source, table).build(observations)
    second = _builder(source, table).build(observations)

    assert first == second
    assert [row.message_occurrence_id for row in first] == [
        row.message_occurrence_id for row in second
    ]


def test_available_lineage_is_part_of_message_observation_identity() -> None:
    source = _source()
    table = _table(source)
    observation = _message(source, table, frame=100, raw="Alice folds").observation

    left = create_message_observation(observation, lineage_key="visual-lineage-a")
    right = create_message_observation(observation, lineage_key="visual-lineage-b")

    assert left.message_observation_id != right.message_observation_id


def test_builder_rejects_out_of_order_or_foreign_stream_observations() -> None:
    source = _source()
    table = _table(source)
    earlier = _message(source, table, frame=100, raw="Alice folds")
    later = _message(source, table, frame=101, raw="Bob checks")
    with pytest.raises(ValueError, match="ordered"):
        _builder(source, table).build([later, earlier])

    other_source = _source("message-test:other")
    other_table = _table(other_source)
    foreign = _message(other_source, other_table, frame=100, raw="Alice folds")
    with pytest.raises(ValueError, match="another source"):
        _builder(source, table).build([foreign])


def test_message_models_and_nested_observation_are_immutable() -> None:
    source = _source()
    table = _table(source)
    message = _message(source, table, frame=100, raw="Alice folds")
    occurrence = _builder(source, table).build([message])[0]

    with pytest.raises(ValidationError):
        message.normalized_text = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        message.observation.raw_value = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        occurrence.status = OccurrenceStatus.CONTINUED  # type: ignore[misc]


def test_current_reconstruction_adapter_uses_only_available_snapshot_order() -> None:
    source = _source()
    table = _table(source)
    frame_identity = create_frame_identity(
        source,
        table=table,
        absolute_frame_index=100,
        decoder_timestamp_ms=10_000,
    )
    frame_result = FrameResult()
    frame_result.parser_meta.frame_index = 7
    frame_result.parser_meta.parser_version = "frame-parser-v1"
    frame_result.table_context.chat_reconstruction_lines = [
        "12:10 Alice raises to 500",
        "12:11 Bob folds",
    ]
    frame_result.table_context.chat_reconstruction_scan_mode = "incremental_bottom_up"

    messages = adapt_frame_reconstructed_messages(
        frame_result,
        frame_identity=frame_identity,
        source=ObservationSource.OCR,
    )

    assert len(messages) == 2
    assert [row.position.message_index for row in messages if row.position is not None] == [0, 1]
    assert [row.chat_timestamp for row in messages] == ["12:10", "12:11"]
    assert all(row.lineage_key is None for row in messages)
    assert all(row.observation.frame_index == 100 for row in messages)


def test_current_reconstruction_adapter_does_not_emit_cached_snapshot_as_fresh_read() -> None:
    source = _source()
    table = _table(source)
    frame_identity = create_frame_identity(source, table=table, absolute_frame_index=100)
    frame_result = FrameResult()
    frame_result.table_context.chat_reconstruction_lines = ["Alice folds"]
    frame_result.table_context.chat_snapshot_reused = True

    assert (
        adapt_frame_reconstructed_messages(
            frame_result,
            frame_identity=frame_identity,
            source=ObservationSource.OCR,
        )
        == ()
    )


def test_message_contract_has_no_poker_or_hand_semantics() -> None:
    forbidden = {
        "actor",
        "event_type",
        "hand_epoch",
        "hand_id",
        "street",
    }
    assert forbidden.isdisjoint(MessageObservation.model_fields)
    assert forbidden.isdisjoint(MessageOccurrence.model_fields)
    assert not hasattr(MessageOccurrenceBuilder, "current_hand")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12:10 Alice folds", "12:10"),
        ("[12:11] Bob checks", "12:11"),
        ("Alice folds", None),
    ],
)
def test_chat_timestamp_is_only_a_structural_anchor(text: str, expected: str | None) -> None:
    assert extract_chat_timestamp(text) == expected


def test_fractional_frame_timestamp_is_preserved_in_identity_but_refused_by_observation_adapter() -> None:
    source = _source()
    table = _table(source)
    frame_identity = create_frame_identity(
        source,
        table=table,
        absolute_frame_index=3,
        decoder_timestamp_ms=Decimal("100.125"),
    )
    frame_result = FrameResult()
    frame_result.table_context.chat_reconstruction_lines = ["Alice folds"]

    with pytest.raises(ValueError, match="precision loss"):
        adapt_frame_reconstructed_messages(
            frame_result,
            frame_identity=frame_identity,
            source=ObservationSource.OCR,
        )

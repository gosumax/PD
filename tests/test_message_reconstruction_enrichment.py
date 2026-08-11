"""Contracts for additive message reconstruction provenance enrichment."""

from __future__ import annotations

import json

import pytest

from app.event_core import (
    MessageLineRole,
    MessageOccurrenceBuilder,
    MessageVisibilityState,
    ObservationSource,
    OccurrenceStatus,
    adapt_frame_reconstructed_messages,
    create_chunk_identity,
    create_frame_identity,
    create_source_identity,
    create_table_identity,
)
from app.models.frame_record import FrameResult
from app.parsers.chat_reconstruction import ChatBlockReconstructor
from app.roi.chat_blocks import ChatBlock


def _source_and_table(*, stable_key: str = "enrichment:source", slot: int = 0):
    source = create_source_identity(stable_key=stable_key, source_kind="synthetic")
    table = create_table_identity(
        source,
        table_slot=slot,
        layout_profile="enrichment-layout",
    )
    return source, table


def _adapt(output, *, source, table, frame: int, chunk=None, chunk_ordinal=None):
    identity = create_frame_identity(
        source,
        table=table,
        chunk=chunk,
        chunk_local_ordinal=chunk_ordinal,
        absolute_frame_index=frame,
        decoder_timestamp_ms=frame * 100,
    )
    result = FrameResult()
    result.parser_meta.frame_index = frame
    result.parser_meta.parser_version = "enrichment-test-v1"
    result.table_context.chat_reconstruction_lines = list(
        output.get("reconstructed_messages") or []
    )
    result.table_context.chat_reconstruction_scan_mode = str(
        output.get("scan_mode") or ""
    ) or None
    result.parser_meta.chat_reconstruction_debug = dict(output)
    return adapt_frame_reconstructed_messages(
        result,
        frame_identity=identity,
        source=ObservationSource.OCR,
    )


def _one_block() -> ChatBlock:
    return ChatBlock(
        block_id="chat-01",
        x1=10,
        y1=20,
        x2=210,
        y2=50,
        order_index=1,
    )


def test_single_line_message_preserves_real_source_provenance() -> None:
    block = _one_block()
    output = ChatBlockReconstructor(min_bottom_scan_blocks=1).process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["12:34 Alice folds"],
    )
    source, table = _source_and_table()
    message = _adapt(output, source=source, table=table, frame=10)[0]
    lineage = message.reconstruction_lineage

    assert lineage is not None
    assert lineage.source_block_refs == ("chat-01",)
    assert lineage.source_line_count == 1
    assert lineage.head_source_line_indices == (0,)
    assert lineage.continuation_source_line_indices == ()
    assert lineage.ordered_source_lines[0].block_line_index == 0
    assert lineage.ordered_source_lines[0].raw_text == "12:34 Alice folds"
    json.dumps(message.model_dump(mode="json"), sort_keys=True)


def test_timestamp_and_continuation_keep_ordered_line_refs_and_raw_parts() -> None:
    blocks = [
        ChatBlock("chat-01", 10, 20, 210, 50, 1),
        ChatBlock("chat-02", 10, 50, 210, 80, 2),
    ]
    raw = {"chat-01": ["12:34 Alice raises"], "chat-02": ["to 2.5 BB"]}
    output = ChatBlockReconstructor(min_bottom_scan_blocks=2).process_frame(
        frame_index=10,
        blocks=blocks,
        read_block_lines=lambda block: raw[block.block_id],
    )
    source, table = _source_and_table()
    message = _adapt(output, source=source, table=table, frame=10)[0]
    lineage = message.reconstruction_lineage

    assert output["reconstructed_messages"] == ["12:34 Alice raises to 2.5 BB"]
    assert lineage is not None
    assert lineage.operation == "timestamp_head_with_continuations"
    assert [line.source_line_index for line in lineage.ordered_source_lines] == [0, 1]
    assert [line.role for line in lineage.ordered_source_lines] == [
        MessageLineRole.HEAD,
        MessageLineRole.CONTINUATION,
    ]
    assert lineage.timestamp_source_line_index == 0
    assert lineage.raw_text_parts == ("12:34 Alice raises", "to 2.5 BB")
    assert message.raw_text_lines == lineage.raw_text_parts


def test_block_bbox_and_y_are_carried_into_message_level_evidence() -> None:
    blocks = [
        ChatBlock("chat-01", 10, 20, 210, 50, 1),
        ChatBlock("chat-02", 10, 50, 210, 90, 2),
    ]
    raw = {"chat-01": ["12:34 Alice raises"], "chat-02": ["to 2.5 BB"]}
    output = ChatBlockReconstructor(min_bottom_scan_blocks=2).process_frame(
        frame_index=10,
        blocks=blocks,
        read_block_lines=lambda block: raw[block.block_id],
    )
    source, table = _source_and_table()
    lineage = _adapt(output, source=source, table=table, frame=10)[
        0
    ].reconstruction_lineage

    assert lineage is not None and lineage.bbox is not None
    assert lineage.bbox.model_dump() == {
        "x1": 10,
        "y1": 20,
        "x2": 210,
        "y2": 90,
        "top": 20,
        "bottom": 90,
        "center_y": 55.0,
    }
    assert [line.block_bbox.center_y for line in lineage.ordered_source_lines] == [
        35.0,
        70.0,
    ]


def test_adjacent_persistent_message_has_compatible_lineage_and_one_occurrence() -> None:
    block = _one_block()
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    outputs = [
        reconstructor.process_frame(
            frame_index=frame,
            blocks=[block],
            read_block_lines=lambda _block: ["Alice folds"],
        )
        for frame in (10, 11)
    ]
    source, table = _source_and_table()
    messages = tuple(
        message
        for frame, output in zip((10, 11), outputs)
        for message in _adapt(output, source=source, table=table, frame=frame)
    )

    assert messages[1].visibility is not None
    assert messages[1].visibility.state is MessageVisibilityState.CONTINUED
    assert [
        message.reconstruction_lineage.source_block_refs for message in messages
    ] == [("chat-01",), ("chat-01",)]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)
    assert len(occurrences) == 1
    assert occurrences[0].status is OccurrenceStatus.CONTINUED


def test_disappearance_emits_gap_only_when_source_block_was_scanned() -> None:
    block = _one_block()
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    reconstructor.process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    absent = reconstructor.process_frame(
        frame_index=11,
        blocks=[block],
        read_block_lines=lambda _block: [],
    )

    assert absent["reconstructed_messages"] == []
    assert absent["visibility_gaps"] == [
        {
            "state": "absent_after_previous_visibility",
            "absent_frame_index": 11,
            "last_visible_frame_index": 10,
            "reconstructed_text": "Alice folds",
            "source_block_refs": ["chat-01"],
            "ordered_source_line_refs": [
                {
                    "source_line_index": 0,
                    "block_id": "chat-01",
                    "block_line_index": 0,
                }
            ],
        }
    ]


def test_reappearance_after_gap_is_new_visual_occurrence_not_final_replay_claim() -> None:
    block = _one_block()
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = reconstructor.process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    reconstructor.process_frame(
        frame_index=11,
        blocks=[block],
        read_block_lines=lambda _block: [],
    )
    third = reconstructor.process_frame(
        frame_index=12,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    source, table = _source_and_table()
    messages = (
        *_adapt(first, source=source, table=table, frame=10),
        *_adapt(third, source=source, table=table, frame=12),
    )

    assert messages[1].visibility is not None
    assert messages[1].visibility.state is MessageVisibilityState.REAPPEARED
    assert messages[1].visibility.gap_start_frame_index == 11
    assert messages[1].visibility_break_before is True
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)
    assert len(occurrences) == 2

    assert occurrences[1].status is OccurrenceStatus.REPLAY_CANDIDATE


def test_same_text_at_another_visual_position_does_not_collapse() -> None:
    blocks = [
        ChatBlock("chat-01", 10, 20, 210, 50, 1),
        ChatBlock("chat-02", 10, 50, 210, 80, 2),
    ]
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=2)
    first = reconstructor.process_frame(
        frame_index=10,
        blocks=blocks,
        read_block_lines=lambda block: ["Alice folds"] if block.block_id == "chat-01" else [],
    )
    second = reconstructor.process_frame(
        frame_index=11,
        blocks=blocks,
        read_block_lines=lambda block: ["Alice folds"] if block.block_id == "chat-02" else [],
    )
    source, table = _source_and_table()
    messages = (
        *_adapt(first, source=source, table=table, frame=10),
        *_adapt(second, source=source, table=table, frame=11),
    )

    assert messages[1].visibility is not None
    assert messages[1].visibility.possible_viewport_change is True
    assert messages[1].visibility_break_before is True
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)
    assert len(occurrences) == 2

    # The structural anchors alone also keep independently reconstructed
    # chunks apart; this does not depend on stateful visibility history.
    independent_second = ChatBlockReconstructor(min_bottom_scan_blocks=2).process_frame(
        frame_index=11,
        blocks=blocks,
        read_block_lines=lambda block: ["Alice folds"] if block.block_id == "chat-02" else [],
    )
    independently_adapted = (
        messages[0],
        _adapt(independent_second, source=source, table=table, frame=11)[0],
    )
    assert len(
        MessageOccurrenceBuilder(
            source_id=source.source_id,
            table_id=table.table_id,
        ).build(independently_adapted)
    ) == 2


def test_same_text_after_large_temporal_gap_remains_separate() -> None:
    block = _one_block()
    reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    first = reconstructor.process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    later = reconstructor.process_frame(
        frame_index=100,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    source, table = _source_and_table()
    messages = (
        *_adapt(first, source=source, table=table, frame=10),
        *_adapt(later, source=source, table=table, frame=100),
    )
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)

    assert len(occurrences) == 2
    assert occurrences[0].message_occurrence_id != occurrences[1].message_occurrence_id


def test_chunk_overlap_reuses_same_message_and_evidence_identity() -> None:
    block = _one_block()
    output = ChatBlockReconstructor(min_bottom_scan_blocks=1).process_frame(
        frame_index=101,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    source, table = _source_and_table()
    left = create_chunk_identity(
        source,
        start_absolute_frame=100,
        end_absolute_frame_exclusive=102,
        overlap_after_frames=1,
    )
    right = create_chunk_identity(
        source,
        start_absolute_frame=101,
        end_absolute_frame_exclusive=103,
        overlap_before_frames=1,
    )
    from_left = _adapt(
        output,
        source=source,
        table=table,
        frame=101,
        chunk=left,
        chunk_ordinal=1,
    )[0]
    from_right = _adapt(
        output,
        source=source,
        table=table,
        frame=101,
        chunk=right,
        chunk_ordinal=0,
    )[0]

    assert from_left.message_observation_id == from_right.message_observation_id
    assert from_left.reconstruction_lineage == from_right.reconstruction_lineage
    occurrence = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build([from_left, from_right])[0]
    assert occurrence.observation_refs == (from_left.message_observation_id,)


def test_unchunked_and_overlapping_chunks_have_same_semantic_set() -> None:
    block = _one_block()
    source, table = _source_and_table()

    unchunked_reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
    unchunked = []
    for frame in (100, 101, 102):
        output = unchunked_reconstructor.process_frame(
            frame_index=frame,
            blocks=[block],
            read_block_lines=lambda _block: ["Alice folds"],
        )
        unchunked.extend(_adapt(output, source=source, table=table, frame=frame))

    left_chunk = create_chunk_identity(
        source,
        start_absolute_frame=100,
        end_absolute_frame_exclusive=102,
        overlap_after_frames=1,
    )
    right_chunk = create_chunk_identity(
        source,
        start_absolute_frame=101,
        end_absolute_frame_exclusive=103,
        overlap_before_frames=1,
    )
    chunked = []
    for chunk, frames in ((left_chunk, (100, 101)), (right_chunk, (101, 102))):
        reconstructor = ChatBlockReconstructor(min_bottom_scan_blocks=1)
        for ordinal, frame in enumerate(frames):
            output = reconstructor.process_frame(
                frame_index=frame,
                blocks=[block],
                read_block_lines=lambda _block: ["Alice folds"],
            )
            chunked.extend(
                _adapt(
                    output,
                    source=source,
                    table=table,
                    frame=frame,
                    chunk=chunk,
                    chunk_ordinal=ordinal,
                )
            )
    chunked.sort(key=lambda message: message.absolute_frame_index)

    builder = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id)
    unchunked_occurrences = builder.build(unchunked)
    chunked_occurrences = builder.build(chunked)
    assert {message.message_observation_id for message in unchunked} == {
        message.message_observation_id for message in chunked
    }
    assert [row.message_occurrence_id for row in unchunked_occurrences] == [
        row.message_occurrence_id for row in chunked_occurrences
    ]


def test_same_evidence_is_isolated_between_tables() -> None:
    block = _one_block()
    output = ChatBlockReconstructor(min_bottom_scan_blocks=1).process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    source, table_zero = _source_and_table(slot=0)
    _, table_one = _source_and_table(slot=1)
    on_zero = _adapt(output, source=source, table=table_zero, frame=10)[0]
    on_one = _adapt(output, source=source, table=table_one, frame=10)[0]

    # Observation/message v1 deliberately keeps its existing ID payload stable;
    # stream isolation is carried by the nested table and enriched lineage.
    assert on_zero.message_observation_id == on_one.message_observation_id
    assert on_zero.table_id != on_one.table_id
    assert on_zero.reconstruction_lineage != on_one.reconstruction_lineage
    occurrence_zero = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table_zero.table_id,
    ).build([on_zero])[0]
    occurrence_one = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table_one.table_id,
    ).build([on_one])[0]
    assert occurrence_zero.message_occurrence_id != occurrence_one.message_occurrence_id
    with pytest.raises(ValueError, match="another table"):
        MessageOccurrenceBuilder(
            source_id=source.source_id,
            table_id=table_zero.table_id,
        ).build([on_one])


def test_same_evidence_is_isolated_between_sources() -> None:
    block = _one_block()
    output = ChatBlockReconstructor(min_bottom_scan_blocks=1).process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["Alice folds"],
    )
    source_a, table_a = _source_and_table(stable_key="enrichment:a")
    source_b, table_b = _source_and_table(stable_key="enrichment:b")
    on_a = _adapt(output, source=source_a, table=table_a, frame=10)[0]
    on_b = _adapt(output, source=source_b, table=table_b, frame=10)[0]

    assert on_a.message_observation_id != on_b.message_observation_id
    assert on_a.source_id != on_b.source_id
    with pytest.raises(ValueError, match="another source"):
        MessageOccurrenceBuilder(
            source_id=source_a.source_id,
            table_id=table_a.table_id,
        ).build([on_b])


def test_missing_lineage_and_bbox_are_explicitly_unknown_not_fabricated() -> None:
    source, table = _source_and_table()
    result = FrameResult()
    result.table_context.chat_reconstruction_lines = ["Alice folds"]
    identity = create_frame_identity(source, table=table, absolute_frame_index=10)
    message = adapt_frame_reconstructed_messages(
        result,
        frame_identity=identity,
        source=ObservationSource.OCR,
    )[0]

    assert message.reconstruction_lineage is None
    assert message.visibility is not None
    assert message.visibility.state is MessageVisibilityState.UNKNOWN
    assert message.visibility.observed_in_current_frame is False
    assert message.lineage_key is None


def test_multiline_output_and_existing_identity_remain_backward_compatible() -> None:
    block = _one_block()
    output = ChatBlockReconstructor(min_bottom_scan_blocks=1).process_frame(
        frame_index=10,
        blocks=[block],
        read_block_lines=lambda _block: ["12:34 Alice raises", "to 2.5 BB"],
    )
    source, table = _source_and_table()
    enriched = _adapt(output, source=source, table=table, frame=10)[0]
    legacy_debug = dict(output)
    legacy_debug.pop("reconstructed_message_evidence")
    fallback = _adapt(legacy_debug, source=source, table=table, frame=10)[0]

    assert output["reconstructed_messages"] == ["12:34 Alice raises to 2.5 BB"]
    assert enriched.raw_text_lines == fallback.raw_text_lines == (
        "12:34 Alice raises",
        "to 2.5 BB",
    )
    assert enriched.normalized_text == fallback.normalized_text
    assert enriched.message_observation_id == fallback.message_observation_id

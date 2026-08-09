"""Golden-corpus bridge checks for source/table/frame/chunk identity only."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.event_core import (
    create_chunk_identity,
    create_frame_identity,
    create_single_table_identity,
    create_source_identity,
)
from golden_sequence_harness import case_map, load_corpus


CORPUS = load_corpus()
CASES = case_map(CORPUS)
IDENTITY_CASE_IDS = (
    "case_01_same_actions_in_adjacent_hands",
    "case_03_chat_message_persists_across_frames",
    "case_04_chat_scroll_replay",
    "case_06_hand_boundary_inside_chunk",
    "case_07_hand_boundary_at_chunk_overlap",
    "case_10_repeated_winner_like_message",
    "case_15_stale_previous_hand_lines_after_new_hand",
)


@pytest.mark.parametrize("case_id", IDENTITY_CASE_IDS)
def test_required_golden_cases_keep_one_source_and_table_identity(case_id: str) -> None:
    case = CASES[case_id]
    source = create_source_identity(
        stable_key=f"{CORPUS['corpus_id']}:{case_id}",
        source_kind="synthetic",
    )
    table = create_single_table_identity(source, layout_profile="golden-single-table-v1")
    frames = [
        create_frame_identity(
            source,
            table=table,
            absolute_frame_index=int(row["frame"]),
            decoder_timestamp_ms=Decimal(str(row["time_ms"])),
            sampled_ordinal=ordinal,
        )
        for ordinal, row in enumerate(case["source"])
    ]

    assert {frame.source_id for frame in frames} == {source.source_id}
    assert {frame.table_id for frame in frames} == {table.table_id}
    assert [frame.absolute_frame_index for frame in frames] == [
        int(row["frame"]) for row in case["source"]
    ]


def test_golden_overlap_copies_have_different_chunks_but_same_source_frame() -> None:
    case = CASES["case_07_hand_boundary_at_chunk_overlap"]
    source = create_source_identity(stable_key=f"{CORPUS['corpus_id']}:{case['case_id']}")
    table = create_single_table_identity(source, layout_profile="golden-single-table-v1")
    left = create_chunk_identity(
        source,
        chunk_ordinal=0,
        start_absolute_frame=0,
        end_absolute_frame_exclusive=7,
        overlap_after_frames=2,
    )
    right = create_chunk_identity(
        source,
        chunk_ordinal=1,
        start_absolute_frame=3,
        end_absolute_frame_exclusive=10,
        overlap_before_frames=2,
    )
    copied_rows = [
        row
        for row in case["source"]
        if row["observation_id"] in {"c07_o_win_a", "c07_o_win_b"}
    ]
    left_frame = create_frame_identity(
        source,
        table=table,
        chunk=left,
        absolute_frame_index=int(copied_rows[0]["frame"]),
        decoder_timestamp_ms=copied_rows[0]["time_ms"],
        sampled_ordinal=3,
        chunk_local_ordinal=5,
    )
    right_frame = create_frame_identity(
        source,
        table=table,
        chunk=right,
        absolute_frame_index=int(copied_rows[1]["frame"]),
        decoder_timestamp_ms=copied_rows[1]["time_ms"],
        sampled_ordinal=0,
        chunk_local_ordinal=2,
    )

    assert left_frame.chunk_id != right_frame.chunk_id
    assert left_frame.frame_id == right_frame.frame_id
    assert left_frame.source_moment_key == right_frame.source_moment_key


def test_same_golden_text_at_distinct_absolute_frames_stays_distinct() -> None:
    case = CASES["case_03_chat_message_persists_across_frames"]
    source = create_source_identity(stable_key=f"{CORPUS['corpus_id']}:{case['case_id']}")
    rows = [row for row in case["source"] if row.get("text") == "Alice folds"]
    frames = [
        create_frame_identity(
            source,
            absolute_frame_index=int(row["frame"]),
            decoder_timestamp_ms=row["time_ms"],
            sampled_ordinal=ordinal,
        )
        for ordinal, row in enumerate(rows)
    ]

    assert [frame.absolute_frame_index for frame in frames] == [1, 2, 3]
    assert len({frame.frame_id for frame in frames}) == 3

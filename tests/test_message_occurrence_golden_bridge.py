"""Golden proof for message occurrence identity without poker semantics."""

from __future__ import annotations

from collections import defaultdict

import pytest

from app.event_core import (
    MessageOccurrence,
    MessageVisibilityState,
    OccurrenceStatus,
)
from golden_message_bridge import (
    build_golden_message_occurrences,
    build_golden_message_stream,
)
from golden_sequence_harness import case_map, load_corpus


CORPUS = load_corpus()
CASES = case_map(CORPUS)
PARTITION_CASE_IDS = (
    "case_01_same_actions_in_adjacent_hands",
    "case_03_chat_message_persists_across_frames",
    "case_07_hand_boundary_at_chunk_overlap",
    "case_10_repeated_winner_like_message",
    "case_15_stale_previous_hand_lines_after_new_hand",
)


def _expected_partitions(rows: object) -> set[frozenset[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for row, message in rows:  # type: ignore[union-attr]
        grouped[str(row["occurrence_id"])].add(message.message_observation_id)
    return {frozenset(refs) for refs in grouped.values()}


def _actual_partitions(occurrences: object) -> set[frozenset[str]]:
    return {
        frozenset(occurrence.observation_refs)
        for occurrence in occurrences  # type: ignore[union-attr]
    }


@pytest.mark.parametrize("case_id", PARTITION_CASE_IDS)
def test_golden_message_partitions_match_visual_occurrence_truth(case_id: str) -> None:
    rows, occurrences = build_golden_message_occurrences(
        CASES[case_id],
        corpus_id=CORPUS["corpus_id"],
    )
    assert _actual_partitions(occurrences) == _expected_partitions(rows)


def test_case_01_identical_actions_in_later_series_are_distinct_occurrences() -> None:
    _, occurrences = build_golden_message_occurrences(
        CASES["case_01_same_actions_in_adjacent_hands"]
    )
    folds = [row for row in occurrences if row.normalized_text == "Alice folds"]
    assert len(folds) == 2
    assert folds[0].message_occurrence_id != folds[1].message_occurrence_id
    assert "hand_id" not in MessageOccurrence.model_fields


def test_case_03_persistent_line_keeps_all_three_observations() -> None:
    rows, occurrences = build_golden_message_occurrences(
        CASES["case_03_chat_message_persists_across_frames"]
    )
    assert len(occurrences) == 1
    assert len(occurrences[0].observation_refs) == 3
    assert occurrences[0].status is OccurrenceStatus.CONTINUED
    assert all(
        message.visibility is not None
        and message.visibility.state is MessageVisibilityState.OBSERVED
        and message.reconstruction_lineage is None
        for _, message in rows
    )


def test_case_04_scroll_reappearance_is_preserved_as_replay_candidate() -> None:
    rows, occurrences = build_golden_message_occurrences(
        CASES["case_04_chat_scroll_replay"]
    )
    assert len(rows) == 2
    assert len(occurrences) == 2
    assert occurrences[1].status is OccurrenceStatus.REPLAY_CANDIDATE
    assert occurrences[1].replay_candidate_of == occurrences[0].message_occurrence_id
    replay_observation = rows[1][1]
    assert replay_observation.visibility is not None
    assert replay_observation.visibility.possible_viewport_change is True
    assert replay_observation.reconstruction_lineage is None
    assert {
        ref
        for occurrence in occurrences
        for ref in occurrence.observation_refs
    } == {message.message_observation_id for _, message in rows}


def test_case_07_chunk_overlap_does_not_duplicate_winner_occurrence() -> None:
    rows, occurrences = build_golden_message_occurrences(
        CASES["case_07_hand_boundary_at_chunk_overlap"]
    )
    winner_rows = [pair for pair in rows if pair[0]["occurrence_id"] == "c07_occ_h1_win"]
    assert len(winner_rows) == 2
    assert winner_rows[0][1].message_observation_id == winner_rows[1][1].message_observation_id
    winners = [row for row in occurrences if row.normalized_text == "Alice collected 150"]
    assert len(winners) == 1
    assert len(winners[0].observation_refs) == 1


def test_case_10_repeated_winner_has_two_visibility_occurrences() -> None:
    _, occurrences = build_golden_message_occurrences(
        CASES["case_10_repeated_winner_like_message"]
    )
    winners = [row for row in occurrences if row.normalized_text == "Alice collected 150"]
    assert len(winners) == 2
    assert [len(row.observation_refs) for row in winners] == [2, 2]
    assert winners[0].message_occurrence_id != winners[1].message_occurrence_id


def test_case_15_stale_visibility_stays_with_prior_visual_occurrence_only() -> None:
    rows, occurrences = build_golden_message_occurrences(
        CASES["case_15_stale_previous_hand_lines_after_new_hand"]
    )
    folds = [row for row in occurrences if row.normalized_text == "Alice folds"]
    assert len(folds) == 2
    assert [row.first_absolute_frame_index for row in folds] == [3, 8]
    assert [row.last_absolute_frame_index for row in folds] == [5, 8]
    stale_message = next(
        message
        for row, message in rows
        if row["observation_id"] == "c15_o_h1_fold_stale"
    )
    assert stale_message.message_observation_id in folds[0].observation_refs
    assert "belongs_to_hand" not in MessageOccurrence.model_fields


def test_golden_builder_is_deterministic() -> None:
    case = CASES["case_10_repeated_winner_like_message"]
    source, table, rows = build_golden_message_stream(case)
    ordered = [message for _, message in rows]

    from app.event_core import MessageOccurrenceBuilder

    first = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id).build(
        ordered
    )
    second = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id).build(
        ordered
    )
    assert first == second

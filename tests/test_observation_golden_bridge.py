"""Golden-sequence evidence checks for the additive Observation layer."""

from __future__ import annotations

import pytest

from golden_observation_bridge import adapt_golden_case, adapt_golden_row
from golden_sequence_harness import case_map, load_corpus
from app.event_core.observation import Observation


CORPUS = load_corpus()
CASES = case_map(CORPUS)
MANDATORY_CASE_IDS = (
    "case_01_same_actions_in_adjacent_hands",
    "case_03_chat_message_persists_across_frames",
    "case_04_chat_scroll_replay",
    "case_06_hand_boundary_inside_chunk",
    "case_07_hand_boundary_at_chunk_overlap",
    "case_08_board_and_showdown_cards",
    "case_09_voluntary_shown_cards",
    "case_10_repeated_winner_like_message",
    "case_15_stale_previous_hand_lines_after_new_hand",
)


def _diagnostic(observation: object, key: str) -> str:
    entries = getattr(observation, "diagnostics")
    return str(next(entry.value for entry in entries if entry.key == key))


@pytest.mark.parametrize("case_id", MANDATORY_CASE_IDS)
def test_mandatory_golden_cases_bridge_every_source_row(case_id: str) -> None:
    case = CASES[case_id]
    observations = adapt_golden_case(case, corpus_id=CORPUS["corpus_id"])
    assert len(observations) == len(case["source"])
    if case_id == "case_07_hand_boundary_at_chunk_overlap":
        assert len({observation.observation_id for observation in observations}) < len(observations)
    else:
        assert len({observation.observation_id for observation in observations}) == len(observations)


def test_overlap_copies_share_observation_identity_before_any_event_dedup() -> None:
    observations = adapt_golden_case(CASES["case_07_hand_boundary_at_chunk_overlap"])
    by_corpus_id = {
        _diagnostic(observation, "corpus_observation_id"): observation
        for observation in observations
    }
    assert by_corpus_id["c07_o_win_a"].observation_id == by_corpus_id["c07_o_win_b"].observation_id
    assert by_corpus_id["c07_o_h1_end_a"].observation_id == by_corpus_id["c07_o_h1_end_b"].observation_id
    assert by_corpus_id["c07_o_h2_start_a"].observation_id == by_corpus_id["c07_o_h2_start_b"].observation_id


def test_repeated_visibility_creates_distinct_frame_observations() -> None:
    observations = adapt_golden_case(CASES["case_03_chat_message_persists_across_frames"])
    folds = [observation for observation in observations if observation.raw_value == "Alice folds"]
    assert [observation.frame_index for observation in folds] == [1, 2, 3]
    assert len({observation.observation_id for observation in folds}) == 3


def test_same_text_across_hands_is_not_deduplicated_or_hand_scoped() -> None:
    observations = adapt_golden_case(CASES["case_01_same_actions_in_adjacent_hands"])
    folds = [observation for observation in observations if observation.raw_value == "Alice folds"]
    assert len(folds) == 2
    assert folds[0].observation_id != folds[1].observation_id
    assert "hand_ref" not in Observation.model_fields


def test_replay_observation_remains_present() -> None:
    observations = adapt_golden_case(CASES["case_04_chat_scroll_replay"])
    folds = [observation for observation in observations if observation.raw_value == "Alice folds"]
    assert len(folds) == 2
    assert {_diagnostic(observation, "corpus_observation_id") for observation in folds} == {
        "c04_o_fold_initial",
        "c04_o_fold_replay",
    }


@pytest.mark.parametrize(
    "case_id",
    ["case_08_board_and_showdown_cards", "case_09_voluntary_shown_cards"],
)
def test_shown_card_source_stays_a_hint_and_never_becomes_a_board_event(case_id: str) -> None:
    observations = adapt_golden_case(CASES[case_id])
    shown = [observation for observation in observations if observation.semantic_hint == "shown_cards"]
    board = [observation for observation in observations if observation.semantic_hint == "board_cards"]
    assert len(shown) == 1
    assert board
    assert shown[0].kind.value == "cards"
    assert shown[0].raw_value not in {observation.raw_value for observation in board}
    assert "event_type" not in Observation.model_fields


def test_stale_prior_hand_visibility_is_not_filtered() -> None:
    observations = adapt_golden_case(CASES["case_15_stale_previous_hand_lines_after_new_hand"])
    stale = next(
        observation
        for observation in observations
        if _diagnostic(observation, "corpus_observation_id") == "c15_o_h1_fold_stale"
    )
    assert stale.raw_value == "Alice folds"
    assert stale.frame_index == 5


def test_partial_hand_evidence_does_not_require_a_fabricated_hand_start() -> None:
    case = CASES["case_05_partial_first_hand"]
    rows = [row for row in case["source"] if row["kind"] in {"chat_line", "board_cards"}]
    observations = [adapt_golden_row(case, row) for row in rows]
    assert [observation.frame_index for observation in observations] == [1, 2, 3]
    assert "hand_id" not in Observation.model_fields

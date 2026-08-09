"""Schema, integrity, domain, and old-pipeline checks for golden sequences."""

from __future__ import annotations

from collections import defaultdict
import json

import pytest

from golden_sequence_harness import (
    case_map,
    load_corpus,
    load_old_pipeline_baseline,
    load_real_video_manifest,
    validate_corpus,
    validate_old_pipeline_baseline,
    validate_real_video_manifest,
)
from golden_sequence_old_pipeline import compare_old_pipeline_case


CORPUS = load_corpus()
CASES = case_map(CORPUS)
OLD_BASELINE = load_old_pipeline_baseline()


def test_golden_corpus_schema_and_cross_references_are_valid() -> None:
    assert validate_corpus(CORPUS) == []


def test_all_mandatory_sequence_cases_are_present() -> None:
    expected_prefixes = {f"case_{index:02d}_" for index in range(1, 16)}
    actual_prefixes = {case_id[:8] for case_id in CASES}
    assert actual_prefixes == {prefix[:8] for prefix in expected_prefixes}
    assert len(CASES) == 15


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_one_event_per_occurrence_and_valid_hand_scope(case_id: str) -> None:
    case = CASES[case_id]
    occurrences: dict[str, list[dict]] = defaultdict(list)
    for observation in case["source"]:
        occurrences[str(observation["occurrence_id"])].append(observation)
    events_by_occurrence: dict[str, list[dict]] = defaultdict(list)
    for event in case["expected_events"]:
        events_by_occurrence[str(event["occurrence_id"])].append(event)
    assert all(len(events) == 1 for events in events_by_occurrence.values())
    for occurrence_id, observations in occurrences.items():
        represented = events_by_occurrence.get(occurrence_id, [])
        assert len(represented) <= 1
        if len(observations) > 1 and represented:
            assert len(represented) == 1


def test_identical_text_across_hands_is_distinct_from_repeated_visibility() -> None:
    adjacent = CASES["case_01_same_actions_in_adjacent_hands"]
    fold_observations = [row for row in adjacent["source"] if row.get("text") == "Alice folds"]
    assert len(fold_observations) == 2
    assert len({row["hand_ref"] for row in fold_observations}) == 2
    assert len({row["occurrence_id"] for row in fold_observations}) == 2

    persistent = CASES["case_03_chat_message_persists_across_frames"]
    visible = [row for row in persistent["source"] if row.get("text") == "Alice folds"]
    assert len(visible) == 3
    assert len({row["occurrence_id"] for row in visible}) == 1
    assert len(persistent["expected_events"]) == 1


def test_shown_cards_never_enter_community_board_truth() -> None:
    for case in CASES.values():
        for hand in case["expected_hands"]:
            board = set(hand["board"])
            shown = {
                card
                for row in hand["shown_cards"]
                for card in row["cards"]
            }
            assert board.isdisjoint(shown), case["case_id"]


def test_partial_start_and_unknown_values_are_not_fabricated() -> None:
    case = CASES["case_05_partial_first_hand"]
    hand = case["expected_hands"][0]
    assert hand["status"] == "partial_start"
    assert hand["boundary"] == "partial_start"
    assert {event["event_type"] for event in case["expected_events"]}.isdisjoint(
        {"posts_ante", "posts_small_blind", "posts_big_blind"}
    )
    assert "forced_bets_unobserved" in hand["ambiguities"]


def test_derived_fields_have_explicit_evidence_and_do_not_masquerade_as_observed() -> None:
    derived_rows: list[tuple[dict, str]] = []
    for case in CASES.values():
        for event in case["expected_events"]:
            for field, status in event["field_truth"].items():
                if status == "derived":
                    derived_rows.append((event, field))
                    matching = [row for row in event.get("derivations", []) if row.get("field") == field]
                    assert len(matching) == 1
                    assert matching[0]["reason"]
                    assert matching[0]["evidence"]
    assert derived_rows
    actor_event = next(
        event
        for event in CASES["case_11_missing_actor_recoverable"]["expected_events"]
        if event["event_id"] == "c11_e_call"
    )
    assert actor_event["truth_status"] == "observed"
    assert actor_event["field_truth"]["actor"] == "derived"


def test_old_pipeline_baseline_manifest_is_complete_and_valid() -> None:
    assert validate_old_pipeline_baseline(OLD_BASELINE, CORPUS) == []


@pytest.mark.parametrize("comparison", OLD_BASELINE["comparisons"], ids=lambda row: row["case_id"])
def test_old_pipeline_comparison_is_explicit_and_reproducible(comparison: dict) -> None:
    case = CASES[comparison["case_id"]]
    result = compare_old_pipeline_case(case, comparison)
    assert result["status"] == comparison["expected_status"], json.dumps(result, indent=2)


def test_real_video_corpus_manifest_is_complete_and_plan_only() -> None:
    manifest = load_real_video_manifest()
    assert validate_real_video_manifest(manifest, CORPUS) == []
    assert all(clip["status"] == "planned" for clip in manifest["clips"])

from __future__ import annotations

import cv2
import numpy as np

from app.event_core import (
    HandEvidence,
    HandTracker,
    MembershipRelationship,
    MessageOccurrenceBuilder,
    Observation,
    ObservationSource,
    create_message_observation,
    create_source_identity,
    create_table_identity,
)
from app.parsers.hand_number import HandNumberStabilizer, normalize_hand_number


def _roi(label: str) -> np.ndarray:
    horizontal = np.zeros((35, 128, 3), dtype=np.uint8)
    cv2.putText(horizontal, label, (2, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    return cv2.rotate(horizontal, cv2.ROTATE_90_CLOCKWISE)


def _reader(*values: str):
    queue = list(values)

    def read(_image):
        return queue.pop(0), 0.9

    return read


def test_hand_number_grammar_is_conservative() -> None:
    assert normalize_hand_number(" # 2837701977. ") == "2837701977"
    assert normalize_hand_number("id 2837701977 extra 44") is None
    assert normalize_hand_number("28377O1977") is None


def test_same_number_over_many_frames_is_one_stable_identity() -> None:
    stable = HandNumberStabilizer()
    read = _reader("2837701977", "2837701977")
    rows = [stable.observe(_roi("1977"), frame_index=i, ocr=read) for i in range(6)]
    assert rows[-1].stable_hand_number == "2837701977"
    assert not any(row.boundary_emitted for row in rows)
    assert sum(row.ocr_performed for row in rows) == 2


def test_confirmed_number_change_emits_one_boundary() -> None:
    stable = HandNumberStabilizer()
    read = _reader("2837701977", "2837701977", "2837702043", "2837702043")
    rows = [
        stable.observe(_roi("1977"), frame_index=0, ocr=read),
        stable.observe(_roi("1977"), frame_index=1, ocr=read),
        stable.observe(_roi("2043"), frame_index=2, ocr=read),
        stable.observe(_roi("2043"), frame_index=3, ocr=read),
    ]
    assert rows[-1].stable_hand_number == "2837702043"
    assert rows[-1].boundary_emitted
    assert rows[-1].boundary_frame_index == 2


def test_one_frame_ocr_error_and_visual_bounce_do_not_split() -> None:
    stable = HandNumberStabilizer()
    read = _reader("2837701977", "2837701977", "2837701971", "2837701977")
    rows = [
        stable.observe(_roi("1977"), frame_index=0, ocr=read),
        stable.observe(_roi("1977"), frame_index=1, ocr=read),
        stable.observe(_roi("1971"), frame_index=2, ocr=read),
        stable.observe(_roi("1977"), frame_index=3, ocr=read),
    ]
    assert rows[-1].stable_hand_number == "2837701977"
    assert not any(row.boundary_emitted for row in rows)


def test_brief_unreadable_visual_change_returns_without_false_split() -> None:
    stable = HandNumberStabilizer()
    read = _reader("2837701977", "2837701977", "", "2837701977")
    rows = [
        stable.observe(_roi("1977"), frame_index=0, ocr=read),
        stable.observe(_roi("1977"), frame_index=1, ocr=read),
        stable.observe(_roi("????"), frame_index=2, ocr=read),
        stable.observe(_roi("1977"), frame_index=3, ocr=read),
    ]
    assert rows[-1].stable_hand_number == "2837701977"
    assert not any(row.boundary_emitted for row in rows)


def test_temporarily_unavailable_roi_retains_current_identity() -> None:
    stable = HandNumberStabilizer()
    read = _reader("2837701977", "2837701977")
    stable.observe(_roi("1977"), frame_index=0, ocr=read)
    stable.observe(_roi("1977"), frame_index=1, ocr=read)
    row = stable.observe(None, frame_index=2, ocr=read)
    assert row.stable_hand_number == "2837701977"
    assert not row.boundary_emitted


def _tracker_evidence(rows):
    source = create_source_identity(stable_key="hand-number-tests", source_kind="synthetic")
    table = create_table_identity(source, table_slot=0, layout_profile="test")
    observations = []
    for frame, text, _event, _number, _actor, _amount, break_before in rows:
        observation = Observation(
            source_id=source.source_id,
            table_id=table.table_id,
            frame_index=frame,
            video_time_ms=frame * 100,
            source=ObservationSource.MANUAL,
            kind="text",
            raw_value=text,
            normalized_value=text,
            extractor_version="hand-number-test.v1",
        )
        observations.append(create_message_observation(
            observation,
            normalized_text=text,
            visibility_break_before=break_before,
        ))
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    semantics = {row[0]: row[2:] for row in rows}
    evidence = []
    for occurrence in occurrences:
        event, number, actor, amount, _break = semantics[occurrence.first_absolute_frame_index]
        evidence.append(HandEvidence(
            occurrence=occurrence,
            event_type=event,
            hand_number_id=number,
            actor=actor,
            amount=amount,
        ))
    return source, table, evidence


def test_stable_hand_number_blocks_delayed_blind_boundary() -> None:
    _source, table, evidence = _tracker_evidence([
        (0, "hand X", "hand_number_observed", "2837701977", None, None, False),
        (1, "old sb", "posts_small_blind", None, "A", 100, False),
        (2, "old bb", "posts_big_blind", None, "B", 200, False),
        (3, "action", "raises_to", None, "C", 500, False),
        (4, "delayed sb", "posts_small_blind", None, "D", 100, False),
        (5, "delayed bb", "posts_big_blind", None, "E", 200, False),
    ])
    tracker = HandTracker(table)
    tracker.track(evidence)
    assert len(tracker.epochs(table.table_id)) == 1


def test_new_number_splits_and_replayed_old_payout_stays_in_old_epoch() -> None:
    _source, table, evidence = _tracker_evidence([
        (0, "hand X", "hand_number_observed", "2837701977", None, None, False),
        (1, "B collected", "collected_main_pot", None, "B", None, False),
        (10, "hand Y", "hand_number_changed", "2837702043", None, None, False),
        (20, "B collected", "collected_main_pot", None, "B", None, True),
    ])
    tracker = HandTracker(table)
    tracker.track(evidence)
    epochs = tracker.epochs(table.table_id)
    membership = tracker.snapshot(table.table_id).occurrence_membership
    assert len(epochs) == 2
    assert membership[-1].relationship is MembershipRelationship.REPLAY
    assert membership[-1].epoch_id == epochs[0].epoch_id


def test_roi_unavailable_keeps_legacy_boundary_logic() -> None:
    _source, table, evidence = _tracker_evidence([
        (0, "old sb", "posts_small_blind", None, "A", 100, False),
        (1, "old bb", "posts_big_blind", None, "B", 200, False),
        (2, "action", "raises_to", None, "C", 500, False),
        (3, "new sb", "posts_small_blind", None, "D", 100, False),
        (4, "new bb", "posts_big_blind", None, "E", 200, False),
    ])
    tracker = HandTracker(table)
    tracker.track(evidence)
    assert len(tracker.epochs(table.table_id)) == 2

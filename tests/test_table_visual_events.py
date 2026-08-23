from __future__ import annotations

import numpy as np

from app.models.frame_record import FrameResult, TableVisualEventObservation
from app.vision.table_events import TableVisualEventDetector


def _textured_crop() -> np.ndarray:
    crop = np.zeros((40, 140, 3), dtype=np.uint8)
    crop[:, 30:110] = 220
    crop[10:30, 45:95] = 20
    return crop


def test_table_visual_event_is_a_separate_frame_observation_type():
    event = TableVisualEventObservation(
        event_type="KNOCKOUT_BOUNTY_REWARD",
        frame_index=12,
        raw_text="2250",
        numeric_value=2250,
        source_roi="tournament_bounty_popup",
    )
    frame = FrameResult()
    frame.table_context.table_visual_events.append(event)

    assert frame.table_context.table_visual_events[0].excludes_betting_sizing
    assert not hasattr(frame.table_context.table_visual_events[0], "bet_amount")


def test_calibrated_bounty_roi_publishes_numeric_reward_once():
    detector = TableVisualEventDetector()
    crops = {"tournament_bounty_popup": _textured_crop()}

    first = detector.observe(
        crops,
        frame_index=10,
        source_rects={"tournament_bounty_popup": (1, 2, 141, 42)},
        ocr=lambda _crop: ("Bounty reward 2 250", 0.92),
    )
    second = detector.observe(
        crops,
        frame_index=11,
        source_rects={"tournament_bounty_popup": (1, 2, 141, 42)},
        ocr=lambda _crop: ("Bounty reward 2 250", 0.92),
    )

    assert len(first.observations) == 1
    assert first.observations[0].event_type == "KNOCKOUT_BOUNTY_REWARD"
    assert first.observations[0].numeric_value == 2_250
    assert first.observations[0].excludes_stack_reconstruction
    assert second.observations == ()
    assert second.debug["tournament_bounty_popup"]["status"] == "UNCHANGED"


def test_generic_notification_does_not_accept_an_unlabelled_table_number():
    detector = TableVisualEventDetector()
    result = detector.observe(
        {"tournament_notification": _textured_crop()},
        frame_index=1,
        ocr=lambda _crop: ("2250", 0.99),
    )

    assert result.observations == ()
    assert result.debug["tournament_notification"]["status"] == "UNRESOLVED"


def test_missing_roi_is_explicitly_unavailable_and_never_scans_elsewhere():
    detector = TableVisualEventDetector()
    result = detector.observe({}, frame_index=1, ocr=lambda _crop: ("2250", 1.0))

    assert result.observations == ()
    assert all(
        row["status"] == "UNAVAILABLE"
        for row in result.debug.values()
    )

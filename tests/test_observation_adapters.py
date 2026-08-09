"""Safety and provenance tests for Observation adapters."""

from __future__ import annotations

import pytest

from app.event_core.adapters import adapt_chat_text_observation, adapt_frame_result_chat
from app.event_core.observation import ObservationSource, RoiCoordinates, build_source_id
from app.models.frame_record import FrameResult


def _frame_result() -> FrameResult:
    frame = FrameResult()
    frame.parser_meta.parser_version = "0.1.0"
    frame.parser_meta.frame_index = 240
    frame.parser_meta.image_hash = "frame-sha256"
    frame.parser_meta.roi_template_id = "layout-1920-v2"
    frame.parser_meta.chat_roi_debug = {
        "available": True,
        "zone_name": "chat_feed",
        "source_type": "manual_runtime",
        "coordinates": {"x1": 50, "y1": 100, "x2": 450, "y2": 500},
    }
    frame.table_context.chat_raw = "A1ice folds\nBob checks"
    frame.table_context.chat_normalized = "Alice folds\nBob checks"
    frame.table_context.chat_snapshot_reused = False
    return frame


def test_direct_chat_adapter_preserves_all_available_provenance() -> None:
    observation = adapt_chat_text_observation(
        raw_text="A1ice folds",
        normalized_text="Alice folds",
        source_id=build_source_id("video-sha256:abc"),
        frame_index=10,
        video_time_ms=400,
        source=ObservationSource.OCR,
        extractor_version="tesseract-5",
        normalizer_version="chat-normalizer-1",
        roi_id="chat_feed",
        roi_coordinates=RoiCoordinates(x=1, y=2, width=30, height=40),
        roi_profile_version="layout-v2",
        confidence=0.91,
        crop_ref="artifact:crop-10-chat",
        crop_hash="crop-sha256",
    )
    assert observation.raw_value == "A1ice folds"
    assert observation.normalized_value == "Alice folds"
    assert observation.confidence == 0.91
    assert observation.crop_hash == "crop-sha256"
    assert observation.video_time_ms == 400


def test_frame_result_adapter_is_non_mutating_and_does_not_invent_missing_data() -> None:
    frame = _frame_result()
    before = frame.model_dump(mode="json")
    source_id = build_source_id("capture-catalog:session-17", range_start_frame=200, range_end_frame=300)

    observations = adapt_frame_result_chat(
        frame,
        source_id=source_id,
        source=ObservationSource.OCR,
        absolute_frame_index=240,
        video_time_ms=9_600,
    )

    assert frame.model_dump(mode="json") == before
    assert len(observations) == 1
    observation = observations[0]
    assert observation.source_id == source_id
    assert observation.frame_index == 240
    assert observation.video_time_ms == 9_600
    assert observation.raw_value == "A1ice folds\nBob checks"
    assert observation.normalized_value == "Alice folds\nBob checks"
    assert observation.roi_id == "chat_feed"
    assert observation.roi_coordinates == RoiCoordinates(x=50, y=100, width=400, height=400)
    assert observation.roi_profile_version == "layout-1920-v2"
    assert observation.confidence is None
    assert observation.crop_ref is None
    assert observation.crop_hash is None
    assert observation.table_id is None
    assert {entry.key for entry in observation.diagnostics} == {
        "frame_result_index",
        "frame_image_hash",
        "roi_source_type",
    }


def test_frame_result_adapter_does_not_relabel_cached_text_as_fresh_extraction() -> None:
    frame = _frame_result()
    frame.table_context.chat_snapshot_reused = True
    assert (
        adapt_frame_result_chat(
            frame,
            source_id=build_source_id("capture:cached-snapshot"),
            source=ObservationSource.OCR,
            absolute_frame_index=240,
        )
        == ()
    )


def test_frame_result_without_raw_chat_does_not_fabricate_raw_evidence() -> None:
    frame = _frame_result()
    frame.table_context.chat_raw = None
    assert (
        adapt_frame_result_chat(
            frame,
            source_id=build_source_id("capture:no-raw-chat"),
            source=ObservationSource.OCR,
            absolute_frame_index=240,
        )
        == ()
    )


def test_sample_position_is_not_mislabeled_as_absolute_frame() -> None:
    frame = _frame_result()
    frame.parser_meta.frame_index = 7
    observation = adapt_frame_result_chat(
        frame,
        source_id=build_source_id("capture:sampled-input"),
        source=ObservationSource.OCR,
        absolute_frame_index=2_400,
    )[0]
    assert observation.frame_index == 2_400
    assert next(entry.value for entry in observation.diagnostics if entry.key == "frame_result_index") == 7


def test_source_identity_is_deterministic_and_portable() -> None:
    first = build_source_id("media-sha256:001", range_start_frame=10, range_end_frame=20)
    second = build_source_id("media-sha256:001", range_start_frame=10, range_end_frame=20)
    assert first == second
    assert first != build_source_id("media-sha256:001", range_start_frame=21, range_end_frame=30)
    with pytest.raises(ValueError, match="absolute filesystem path"):
        build_source_id(r"D:\videos\session.mp4")

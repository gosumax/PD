"""Contract and regression tests for the additive identity foundation."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import shutil

import pytest
from pydantic import ValidationError

from app.event_core import (
    ChunkIdentity,
    FrameIdentity,
    FrameRate,
    FrameRegion,
    ObservationSource,
    SourceIdentity,
    SourceKind,
    VideoTimeBasis,
    adapt_extracted_keyframe_identity,
    adapt_frame_identity_chat,
    create_chunk_identity,
    create_frame_identity,
    create_session_identity,
    create_single_table_identity,
    create_source_identity,
    create_source_identity_from_file,
    create_table_identity,
    normalize_source_moments,
)
from app.models.frame_record import FrameResult


def _source(**overrides: object) -> SourceIdentity:
    payload: dict[str, object] = {
        "stable_key": "capture-catalog:session-17",
        "source_kind": SourceKind.VIDEO_FILE,
        "content_fingerprint": "sampled-sha256.v1:abc123",
        "file_size_bytes": 1_000_000,
        "duration_ms": 10_000,
        "frame_rate": FrameRate(numerator=25),
    }
    payload.update(overrides)
    return create_source_identity(**payload)  # type: ignore[arg-type]


def _frame_result() -> FrameResult:
    result = FrameResult()
    result.parser_meta.parser_version = "0.1.0"
    result.parser_meta.frame_index = 7
    result.parser_meta.roi_template_id = "layout-1920-v2"
    result.table_context.chat_raw = "Alice folds"
    result.table_context.chat_normalized = "Alice folds"
    return result


def test_source_identity_is_deterministic_and_filename_independent() -> None:
    first = _source(filename_hint="session.mp4")
    moved = _source(filename_hint="renamed-copy.mp4")
    rerun = _source(filename_hint="session.mp4")

    assert first.source_id == moved.source_id == rerun.source_id
    assert first.filename_hint != moved.filename_hint


def test_lightweight_file_identity_survives_copy_to_another_path(tmp_path: Path) -> None:
    original = tmp_path / "source.mp4"
    copied_dir = tmp_path / "archive"
    copied_dir.mkdir()
    copied = copied_dir / "renamed.mp4"
    original.write_bytes((b"begin" * 20_000) + (b"middle" * 20_000) + (b"end" * 20_000))
    shutil.copyfile(original, copied)

    first = create_source_identity_from_file(original, stable_key="catalog:video-1")
    second = create_source_identity_from_file(copied, stable_key="catalog:video-1")

    assert first.content_fingerprint == second.content_fingerprint
    assert first.source_id == second.source_id
    assert first.filename_hint != second.filename_hint


def test_source_inputs_and_algorithm_versions_define_separate_namespaces() -> None:
    first = _source(stable_key="catalog:one")
    other_input = _source(stable_key="catalog:two")
    version_two = _source(stable_key="catalog:one", source_identity_version="source.v2")

    assert len({first.source_id, other_input.source_id, version_two.source_id}) == 3


@pytest.mark.parametrize("stable_key", ["", "   ", r"D:\videos\session.mp4", "/mnt/video/session.mp4"])
def test_source_identity_rejects_empty_or_absolute_stable_keys(stable_key: str) -> None:
    with pytest.raises((ValueError, ValidationError)):
        create_source_identity(stable_key=stable_key)


def test_session_identity_is_explicit_and_source_scoped() -> None:
    source = _source()
    first = create_session_identity(
        source,
        stable_session_key="ingest:17",
        layout_profile="default_single_table",
        processing_context="shadow-event-core",
    )
    rerun = create_session_identity(
        source,
        stable_session_key="ingest:17",
        layout_profile="default_single_table",
        processing_context="shadow-event-core",
    )

    assert first.session_id == rerun.session_id
    assert first.source_id == source.source_id


def test_table_identity_is_stable_rerun_and_future_multi_table_safe() -> None:
    source = _source()
    session = create_session_identity(source, stable_session_key="ingest:17")
    slot_zero = create_table_identity(
        source,
        session=session,
        table_slot=0,
        layout_profile="pokerdom-8max-1920-v2",
        region=FrameRegion(x=0, y=0, width=960, height=1080),
        region_reference="roi:calibration-a",
    )
    same_slot_new_calibration = create_table_identity(
        source,
        session=session,
        table_slot=0,
        layout_profile="pokerdom-8max-1920-v2",
        region=FrameRegion(x=960, y=0, width=960, height=1080),
        region_reference="roi:calibration-b",
    )
    slot_one = create_table_identity(
        source,
        session=session,
        table_slot=1,
        layout_profile="pokerdom-8max-1920-v2",
    )

    assert slot_zero.table_id == same_slot_new_calibration.table_id
    assert slot_zero.table_id != slot_one.table_id
    assert "roster" not in type(slot_zero).model_fields
    assert "ocr" not in type(slot_zero).model_fields


def test_single_table_adapter_uses_explicit_slot_zero() -> None:
    table = create_single_table_identity(_source(), layout_profile="default_single_table")
    assert table.table_slot == 0


def test_table_identity_rejects_invalid_slot_and_mismatched_session_source() -> None:
    source = _source(stable_key="catalog:one")
    other = _source(stable_key="catalog:two")
    other_session = create_session_identity(other, stable_session_key="ingest:other")
    with pytest.raises(ValidationError):
        create_table_identity(source, table_slot=-1, layout_profile="layout")
    with pytest.raises(ValueError, match="must match"):
        create_table_identity(
            source,
            session=other_session,
            table_slot=0,
            layout_profile="layout",
        )


def test_frame_identity_preserves_decoder_time_and_exact_cfr_fallback() -> None:
    source = _source()
    decoder = create_frame_identity(
        source,
        absolute_frame_index=3,
        decoder_timestamp_ms=Decimal("100.125"),
    )
    cfr = create_frame_identity(
        source,
        absolute_frame_index=3,
        cfr_frame_rate=FrameRate(numerator=30_000, denominator=1_001),
    )

    assert decoder.video_time_ms == Decimal("100.125")
    assert decoder.video_time_basis is VideoTimeBasis.DECODER_PTS
    assert cfr.video_time_ms == Decimal("100.1")
    assert cfr.video_time_basis is VideoTimeBasis.CFR_FRAME_RATE


def test_sampled_and_chunk_local_ordinals_never_change_source_moment() -> None:
    source = _source()
    table = create_single_table_identity(source, layout_profile="default_single_table")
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
    from_left = create_frame_identity(
        source,
        table=table,
        chunk=left,
        absolute_frame_index=5,
        decoder_timestamp_ms=500,
        sampled_ordinal=3,
        chunk_local_ordinal=5,
    )
    from_right = create_frame_identity(
        source,
        table=table,
        chunk=right,
        absolute_frame_index=5,
        decoder_timestamp_ms=500,
        sampled_ordinal=0,
        chunk_local_ordinal=2,
    )

    assert from_left.chunk_id != from_right.chunk_id
    assert from_left.frame_id == from_right.frame_id
    assert from_left.source_moment_key == from_right.source_moment_key


def test_current_extractor_adapter_keeps_absolute_and_local_indices_separate() -> None:
    source = _source()
    chunk = create_chunk_identity(
        source,
        start_absolute_frame=2_000,
        end_absolute_frame_exclusive=3_000,
    )
    frame = adapt_extracted_keyframe_identity(
        source,
        chunk=chunk,
        source_frame_index=2_400,
        local_index_one_based=7,
        cfr_frame_rate=FrameRate(numerator=25),
    )

    assert frame.absolute_frame_index == 2_400
    assert frame.sampled_ordinal == 6
    assert frame.chunk_local_ordinal == 6
    assert frame.video_time_ms == Decimal("96000")

    with pytest.raises(ValueError, match="positive"):
        adapt_extracted_keyframe_identity(
            source,
            source_frame_index=2_400,
            local_index_one_based=0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"absolute_frame_index": -1},
        {"absolute_frame_index": 1, "decoder_timestamp_ms": -1},
    ],
)
def test_frame_identity_rejects_negative_frame_and_timestamp(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        create_frame_identity(_source(), **kwargs)  # type: ignore[arg-type]


def test_frame_identity_refuses_ambiguous_time_and_incomplete_chunk_context() -> None:
    source = _source()
    chunk = create_chunk_identity(
        source,
        start_absolute_frame=0,
        end_absolute_frame_exclusive=10,
    )
    with pytest.raises(ValueError, match="not both"):
        create_frame_identity(
            source,
            absolute_frame_index=1,
            decoder_timestamp_ms=40,
            cfr_frame_rate=FrameRate(numerator=25),
        )
    with pytest.raises(ValueError, match="explicit"):
        create_frame_identity(source, chunk=chunk, absolute_frame_index=1)


def test_frame_version_changes_id_without_mixing_processing_context() -> None:
    source = _source()
    first = create_frame_identity(source, absolute_frame_index=20)
    version_two = create_frame_identity(
        source,
        absolute_frame_index=20,
        frame_identity_version="frame.v2",
    )
    later_sample = create_frame_identity(source, absolute_frame_index=20, sampled_ordinal=99)

    assert first.frame_id != version_two.frame_id
    assert first.frame_id == later_sample.frame_id


def test_chunk_identity_validates_half_open_ranges_and_overlap() -> None:
    source = _source()
    valid = create_chunk_identity(
        source,
        start_absolute_frame=100,
        end_absolute_frame_exclusive=200,
        overlap_before_frames=10,
        overlap_after_frames=20,
        start_video_time_ms=4_000,
        end_video_time_ms_exclusive=8_000,
        overlap_before_ms=400,
        overlap_after_ms=800,
    )
    assert valid.primary_start_absolute_frame == 110
    assert valid.primary_end_absolute_frame_exclusive == 180

    with pytest.raises(ValidationError, match="greater than"):
        create_chunk_identity(source, start_absolute_frame=10, end_absolute_frame_exclusive=10)
    with pytest.raises(ValidationError, match="overlap"):
        create_chunk_identity(
            source,
            start_absolute_frame=0,
            end_absolute_frame_exclusive=10,
            overlap_before_frames=6,
            overlap_after_frames=5,
        )
    with pytest.raises(ValidationError, match="both present"):
        create_chunk_identity(
            source,
            start_absolute_frame=0,
            end_absolute_frame_exclusive=10,
            start_video_time_ms=0,
        )


def test_chunked_and_unchunked_source_moment_sets_are_equivalent() -> None:
    source = _source()
    whole = [create_frame_identity(source, absolute_frame_index=index) for index in range(10)]
    left = create_chunk_identity(
        source,
        start_absolute_frame=0,
        end_absolute_frame_exclusive=7,
        overlap_after_frames=2,
    )
    right = create_chunk_identity(
        source,
        start_absolute_frame=3,
        end_absolute_frame_exclusive=10,
        overlap_before_frames=2,
    )
    chunked = [
        create_frame_identity(
            source,
            absolute_frame_index=index,
            chunk=left,
            chunk_local_ordinal=index,
            sampled_ordinal=index,
        )
        for index in range(0, 7)
    ] + [
        create_frame_identity(
            source,
            absolute_frame_index=index,
            chunk=right,
            chunk_local_ordinal=index - 3,
            sampled_ordinal=index - 3,
        )
        for index in range(3, 10)
    ]

    assert len(chunked) > len(whole)
    assert normalize_source_moments(chunked) == normalize_source_moments(whole)


def test_typed_frame_identity_integrates_with_observation_without_mutating_legacy_frame() -> None:
    source = _source()
    table = create_single_table_identity(source, layout_profile="default_single_table")
    identity = create_frame_identity(
        source,
        table=table,
        absolute_frame_index=2_400,
        decoder_timestamp_ms=9_600,
        sampled_ordinal=6,
    )
    frame_result = _frame_result()
    before = frame_result.model_dump(mode="json")

    observation = adapt_frame_identity_chat(
        frame_result,
        frame_identity=identity,
        source=ObservationSource.OCR,
    )[0]

    assert frame_result.model_dump(mode="json") == before
    assert observation.source_id == source.source_id
    assert observation.table_id == table.table_id
    assert observation.frame_index == 2_400
    assert observation.video_time_ms == 9_600
    assert next(entry.value for entry in observation.diagnostics if entry.key == "frame_result_index") == 7


def test_observation_v1_bridge_rejects_fractional_ms_instead_of_truncating() -> None:
    source = _source()
    identity = create_frame_identity(
        source,
        absolute_frame_index=3,
        decoder_timestamp_ms=Decimal("100.125"),
    )
    with pytest.raises(ValueError, match="precision loss"):
        adapt_frame_identity_chat(
            _frame_result(),
            frame_identity=identity,
            source=ObservationSource.OCR,
        )


def test_identity_objects_are_immutable() -> None:
    identity = _source()
    with pytest.raises(ValidationError):
        identity.source_id = "src_changed"  # type: ignore[misc]


def test_nested_identity_metadata_is_immutable() -> None:
    source = _source()
    assert source.frame_rate is not None
    with pytest.raises(ValidationError):
        source.frame_rate.numerator = 50  # type: ignore[misc]


def test_identity_json_round_trip_is_stable() -> None:
    source = _source(duration_ms=Decimal("10000.125"))
    restored = SourceIdentity.model_validate_json(source.model_dump_json())
    assert restored == source
    assert restored.model_dump_json() == source.model_dump_json()


def test_models_contain_no_hand_or_event_identity() -> None:
    for model in (SourceIdentity, FrameIdentity, ChunkIdentity):
        assert "hand_id" not in model.model_fields
        assert "event_id" not in model.model_fields

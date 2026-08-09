"""Contract tests for immutable source Observations."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.event_core.observation import (
    OBSERVATION_SCHEMA_VERSION,
    Observation,
    ObservationKind,
    ObservationSource,
    RoiCoordinates,
)


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "source_id": "src_video_001",
        "frame_index": 100,
        "video_time_ms": 4_000,
        "roi_id": "chat_feed",
        "source": ObservationSource.OCR,
        "kind": ObservationKind.TEXT,
        "raw_value": "A1ice folds",
        "normalized_value": "Alice folds",
        "confidence": 0.83,
        "extractor_version": "frame-parser-0.1.0",
        "normalizer_version": "chat-normalizer-1",
    }
    payload.update(overrides)
    return payload


def test_observation_validates_and_has_schema_version() -> None:
    observation = Observation(**_payload())
    assert observation.schema_version == OBSERVATION_SCHEMA_VERSION
    assert observation.observation_id.startswith("obs_")
    assert len(observation.observation_id) == 68


def test_observation_rejects_an_absolute_path_as_source_identity() -> None:
    with pytest.raises(ValidationError, match="absolute filesystem path"):
        Observation(**_payload(source_id=r"D:\videos\session.mp4"))


@pytest.mark.parametrize(
    "required_field",
    ["source_id", "frame_index", "source", "kind", "raw_value", "extractor_version"],
)
def test_required_identity_and_evidence_fields_are_enforced(required_field: str) -> None:
    payload = _payload()
    payload.pop(required_field)
    with pytest.raises(ValidationError):
        Observation(**payload)


@pytest.mark.parametrize("confidence", [-0.001, 1.001])
def test_invalid_confidence_is_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Observation(**_payload(confidence=confidence))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_index", -1),
        ("frame_index", "100"),
        ("video_time_ms", -1),
        ("video_time_ms", "4000"),
    ],
)
def test_invalid_frame_and_time_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Observation(**_payload(**{field: value}))


def test_observation_and_nested_values_are_immutable() -> None:
    observation = Observation(
        **_payload(
            roi_coordinates=RoiCoordinates(x=10, y=20, width=300, height=200),
            kind=ObservationKind.CARDS,
            raw_value=("Ah", "Kd", "7c"),
            normalized_value=("Ah", "Kd", "7c"),
        )
    )
    with pytest.raises(ValidationError):
        observation.raw_value = "changed"  # type: ignore[misc]
    assert observation.roi_coordinates is not None
    with pytest.raises(ValidationError):
        observation.roi_coordinates.x = 99  # type: ignore[misc]
    assert isinstance(observation.raw_value, tuple)


def test_identity_is_deterministic_for_exact_same_evidence() -> None:
    first = Observation(**_payload())
    second = Observation(**_payload())
    assert first.observation_id == second.observation_id


def test_same_text_on_next_frame_has_a_different_identity() -> None:
    first = Observation(**_payload(frame_index=100))
    second = Observation(**_payload(frame_index=101))
    assert first.observation_id != second.observation_id


def test_same_text_from_another_source_has_a_different_identity() -> None:
    first = Observation(**_payload(source_id="src_video_001"))
    second = Observation(**_payload(source_id="src_video_002"))
    assert first.observation_id != second.observation_id


def test_same_text_from_different_roi_coordinates_has_a_different_identity() -> None:
    first = Observation(
        **_payload(
            roi_id=None,
            roi_coordinates=RoiCoordinates(x=10, y=20, width=300, height=200),
        )
    )
    second = Observation(
        **_payload(
            roi_id=None,
            roi_coordinates=RoiCoordinates(x=20, y=20, width=300, height=200),
        )
    )
    assert first.observation_id != second.observation_id


def test_identity_has_no_hand_dependency_or_inference_fields() -> None:
    assert "hand_id" not in Observation.model_fields
    assert "actor" not in Observation.model_fields
    assert "event_type" not in Observation.model_fields
    with pytest.raises(ValidationError):
        Observation(**_payload(hand_id="hand-1"))


def test_supplied_identity_must_match_the_payload() -> None:
    with pytest.raises(ValidationError):
        Observation(**_payload(observation_id=f"obs_{'0' * 64}"))


def test_raw_and_normalized_evidence_remain_separate() -> None:
    observation = Observation(**_payload(raw_value="A1ice folds", normalized_value="Alice folds"))
    assert observation.raw_value == "A1ice folds"
    assert observation.normalized_value == "Alice folds"


def test_json_round_trip_is_stable() -> None:
    original = Observation(**_payload())
    encoded = original.model_dump_json()
    restored = Observation.model_validate_json(encoded)
    assert restored == original
    assert restored.model_dump_json() == encoded

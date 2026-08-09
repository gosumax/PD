"""Additive event-core contracts that do not alter the legacy pipeline."""

from .adapters import adapt_chat_text_observation, adapt_frame_result_chat
from .observation import (
    OBSERVATION_SCHEMA_VERSION,
    DiagnosticEntry,
    Observation,
    ObservationKind,
    ObservationSource,
    ObservationValue,
    RoiCoordinates,
    build_observation_id,
    build_source_id,
)

__all__ = [
    "OBSERVATION_SCHEMA_VERSION",
    "DiagnosticEntry",
    "Observation",
    "ObservationKind",
    "ObservationSource",
    "ObservationValue",
    "RoiCoordinates",
    "adapt_chat_text_observation",
    "adapt_frame_result_chat",
    "build_observation_id",
    "build_source_id",
]

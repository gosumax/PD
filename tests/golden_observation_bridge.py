"""Test-only bridge from golden-sequence-v1 rows to production Observations.

The corpus schema stays independent.  In particular, hand and occurrence truth
are not copied into production identity or promoted to poker events.
"""

from __future__ import annotations

from typing import Any

from app.event_core.observation import (
    DiagnosticEntry,
    Observation,
    ObservationKind,
    ObservationSource,
    build_source_id,
)


def adapt_golden_row(
    case: dict[str, Any],
    row: dict[str, Any],
    *,
    corpus_id: str = "golden-sequence-v1",
) -> Observation:
    source_kind = str(row["kind"])
    if "text" in row:
        kind = ObservationKind.TEXT
        raw_value: str | tuple[str, ...] = str(row["text"])
    elif "cards" in row:
        kind = ObservationKind.CARDS
        raw_value = tuple(str(card) for card in row["cards"])
    elif "marker" in row:
        kind = ObservationKind.IMAGE_SIGNAL
        raw_value = str(row["marker"])
    elif "change" in row:
        kind = ObservationKind.IMAGE_SIGNAL
        raw_value = str(row["change"])
    elif source_kind == "chunk_boundary":
        kind = ObservationKind.IMAGE_SIGNAL
        raw_value = "chunk_boundary"
    else:
        raise ValueError(f"golden source kind {source_kind!r} has no supported direct value")

    return Observation(
        source_id=build_source_id(f"{corpus_id}:{case['case_id']}"),
        frame_index=row["frame"],
        video_time_ms=row["time_ms"],
        roi_id=None,
        source=ObservationSource.MANUAL,
        kind=kind,
        raw_value=raw_value,
        normalized_value=None,
        confidence=None,
        crop_ref=None,
        crop_hash=None,
        extractor_version=corpus_id,
        normalizer_version=None,
        semantic_hint=source_kind,
        diagnostics=(
            DiagnosticEntry(key="corpus_observation_id", value=str(row["observation_id"])),
            DiagnosticEntry(key="corpus_occurrence_id", value=str(row["occurrence_id"])),
        ),
    )


def adapt_golden_case(
    case: dict[str, Any],
    *,
    corpus_id: str = "golden-sequence-v1",
) -> tuple[Observation, ...]:
    return tuple(adapt_golden_row(case, row, corpus_id=corpus_id) for row in case["source"])

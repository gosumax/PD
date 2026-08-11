"""Test-only bridge from golden chat rows to shadow message observations."""

from __future__ import annotations

from typing import Any

from app.event_core import (
    MessageObservation,
    MessageOccurrenceBuilder,
    MessageVisibilityEvidence,
    MessageVisibilityState,
    Observation,
    ObservationSource,
    SourceIdentity,
    TableIdentity,
    create_message_observation,
    create_single_table_identity,
    create_source_identity,
    normalize_message_text,
)


def build_golden_message_stream(
    case: dict[str, Any],
    *,
    corpus_id: str = "golden-sequence-v1",
) -> tuple[
    SourceIdentity,
    TableIdentity,
    tuple[tuple[dict[str, Any], MessageObservation], ...],
]:
    source = create_source_identity(
        stable_key=f"{corpus_id}:{case['case_id']}",
        source_kind="synthetic",
    )
    table = create_single_table_identity(source, layout_profile="golden-single-table-v1")
    rows: list[tuple[dict[str, Any], MessageObservation]] = []
    visibility_break_before_next_message = False

    for row in case["source"]:
        if row.get("kind") == "chat_view_change":
            visibility_break_before_next_message = True
            continue
        if row.get("kind") != "chat_line" or "text" not in row:
            continue
        raw_text = str(row["text"])
        normalized_text = normalize_message_text(raw_text)
        observation = Observation(
            source_id=source.source_id,
            table_id=table.table_id,
            frame_index=int(row["frame"]),
            video_time_ms=int(row["time_ms"]),
            source=ObservationSource.MANUAL,
            kind="text",
            raw_value=raw_text,
            normalized_value=normalized_text,
            extractor_version=corpus_id,
            normalizer_version="message-whitespace.v1",
            semantic_hint="dealer_chat_message",
        )
        rows.append(
            (
                row,
                create_message_observation(
                    observation,
                    normalized_text=normalized_text,
                    reconstruction_mode="golden-sequence-v1",
                    visibility=MessageVisibilityEvidence(
                        state=MessageVisibilityState.OBSERVED,
                        observed_in_current_frame=True,
                        possible_viewport_change=(
                            True if visibility_break_before_next_message else None
                        ),
                    ),
                    visibility_break_before=visibility_break_before_next_message,
                ),
            )
        )
        visibility_break_before_next_message = False
    return source, table, tuple(rows)


def build_golden_message_occurrences(
    case: dict[str, Any],
    *,
    corpus_id: str = "golden-sequence-v1",
):
    source, table, rows = build_golden_message_stream(case, corpus_id=corpus_id)
    builder = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id)
    occurrences = builder.build([message for _, message in rows])
    return rows, occurrences

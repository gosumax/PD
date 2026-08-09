"""Safe shadow adapters from existing parser data to Observations."""

from __future__ import annotations

from typing import Any

from app.models.frame_record import FrameResult

from .identity import FrameIdentity
from .observation import (
    DiagnosticEntry,
    Observation,
    ObservationSource,
    RoiCoordinates,
)


def adapt_chat_text_observation(
    *,
    raw_text: str,
    normalized_text: str | None,
    source_id: str,
    frame_index: int,
    video_time_ms: int | None,
    source: ObservationSource,
    extractor_version: str,
    normalizer_version: str | None = None,
    table_id: str | None = None,
    roi_id: str | None = None,
    roi_coordinates: RoiCoordinates | None = None,
    roi_profile_version: str | None = None,
    confidence: float | None = None,
    crop_ref: str | None = None,
    crop_hash: str | None = None,
    diagnostics: tuple[DiagnosticEntry, ...] = (),
) -> Observation:
    """Adapt chat text when its extraction provenance is explicitly available."""

    return Observation(
        source_id=source_id,
        table_id=table_id,
        frame_index=frame_index,
        video_time_ms=video_time_ms,
        roi_id=roi_id,
        roi_coordinates=roi_coordinates,
        roi_profile_version=roi_profile_version,
        source=source,
        kind="text",
        raw_value=raw_text,
        normalized_value=normalized_text,
        confidence=confidence,
        crop_ref=crop_ref,
        crop_hash=crop_hash,
        extractor_version=extractor_version,
        normalizer_version=normalizer_version,
        semantic_hint="chat_snapshot",
        diagnostics=diagnostics,
    )


def _chat_roi_coordinates(frame_result: FrameResult) -> RoiCoordinates | None:
    debug = dict(frame_result.parser_meta.chat_roi_debug or {})
    coords = dict(debug.get("coordinates") or {})
    try:
        x = int(coords["x1"])
        y = int(coords["y1"])
        width = int(coords.get("w") or (int(coords["x2"]) - x))
        height = int(coords.get("h") or (int(coords["y2"]) - y))
    except (KeyError, TypeError, ValueError):
        return None
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        return None
    return RoiCoordinates(x=x, y=y, width=width, height=height)


def _frame_diagnostics(frame_result: FrameResult) -> tuple[DiagnosticEntry, ...]:
    entries: list[DiagnosticEntry] = [
        DiagnosticEntry(key="frame_result_index", value=frame_result.parser_meta.frame_index)
    ]
    image_hash = str(frame_result.parser_meta.image_hash or "").strip()
    if image_hash:
        entries.append(DiagnosticEntry(key="frame_image_hash", value=image_hash))
    debug: dict[str, Any] = dict(frame_result.parser_meta.chat_roi_debug or {})
    source_type = str(debug.get("source_type") or "").strip()
    if source_type:
        entries.append(DiagnosticEntry(key="roi_source_type", value=source_type))
    return tuple(entries)


def adapt_frame_result_chat(
    frame_result: FrameResult,
    *,
    source_id: str,
    source: ObservationSource,
    absolute_frame_index: int,
    video_time_ms: int | None = None,
    table_id: str | None = None,
    normalizer_version: str | None = None,
) -> tuple[Observation, ...]:
    """Create a shadow chat-snapshot Observation without mutating FrameResult.

    ``source_id``, ``source``, and ``absolute_frame_index`` are mandatory because
    FrameResult currently carries neither a stable video/session identity, the
    chosen OCR/vision route, nor a guarantee that ``parser_meta.frame_index`` is
    more than the position in a sampled list.  A reused cached snapshot is not
    emitted as a fresh extraction.  Chat OCR confidence and crop hash are also
    absent from FrameResult, so this adapter leaves them ``None`` rather than
    substituting unrelated confidence or the full-frame image hash.
    """

    table_context = frame_result.table_context
    if table_context.chat_snapshot_reused or table_context.chat_raw is None:
        return ()

    parser_meta = frame_result.parser_meta
    debug = dict(parser_meta.chat_roi_debug or {})
    roi_id = str(debug.get("zone_name") or "").strip() or None
    roi_profile_version = str(parser_meta.roi_template_id or "").strip() or None
    normalized_text = table_context.chat_normalized
    observation = adapt_chat_text_observation(
        raw_text=table_context.chat_raw,
        normalized_text=normalized_text,
        source_id=source_id,
        frame_index=absolute_frame_index,
        video_time_ms=video_time_ms,
        source=source,
        extractor_version=parser_meta.parser_version,
        normalizer_version=normalizer_version,
        table_id=table_id,
        roi_id=roi_id,
        roi_coordinates=_chat_roi_coordinates(frame_result),
        roi_profile_version=roi_profile_version,
        confidence=None,
        crop_ref=None,
        crop_hash=None,
        diagnostics=_frame_diagnostics(frame_result),
    )
    return (observation,)


def adapt_frame_identity_chat(
    frame_result: FrameResult,
    *,
    frame_identity: FrameIdentity,
    source: ObservationSource,
    normalizer_version: str | None = None,
) -> tuple[Observation, ...]:
    """Adapt chat evidence through the official typed frame identity.

    Observation v1 stores integer milliseconds.  A fractional timestamp remains
    lossless in :class:`FrameIdentity`, but cannot be copied into the legacy
    scalar contract without truncation, so this bridge rejects it explicitly.
    """

    video_time_ms: int | None = None
    if frame_identity.video_time_ms is not None:
        integral = frame_identity.video_time_ms.to_integral_value()
        if frame_identity.video_time_ms != integral:
            raise ValueError(
                "Observation v1 cannot represent fractional video_time_ms without precision loss"
            )
        video_time_ms = int(integral)

    return adapt_frame_result_chat(
        frame_result,
        source_id=frame_identity.source_id,
        source=source,
        absolute_frame_index=frame_identity.absolute_frame_index,
        video_time_ms=video_time_ms,
        table_id=frame_identity.table_id,
        normalizer_version=normalizer_version,
    )

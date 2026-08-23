"""Hand Pipeline - integrated visual/table and chat evidence parsing.

Orchestrates the complete parsing flow:
1. Load frames
2. Parse each frame (chat + table)
3. Aggregate results
4. Output structured hand record
"""

import time
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Union

import cv2
import numpy as np

from app.models.frame_record import FrameResult
from app.models.hand_record import HandRecord, HandParsingResult
from app.event_core import (
    HandEvidence,
    HandEpochAuthorityMode,
    HandEpochAuthorityStatus,
    HandTracker,
    MessageOccurrence,
    MessageOccurrenceBuilder,
    ObservationSource,
    Observation,
    SourceIdentity,
    TableIdentity,
    adapt_frame_reconstructed_messages,
    create_frame_identity,
    create_message_observation,
)
from app.parsers.frame_parser import FrameParser
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler
from app.pipeline.hand_start_snapshot import (
    ConditionalBoundaryArbitrator,
    GeminiHandStartSnapshotProvider,
    HandStartSnapshotCoordinator,
    HandStartSnapshotProvider,
    HandStartSnapshotSettings,
    OpenAIHandStartSnapshotProvider,
    SnapshotMode,
)
from app.poker.seat_timeline_evidence import SeatTimelineMode
from app.roi.roi_registry import load_roi_template


class HandPipeline:
    """Main pipeline for parsing poker hands from screenshots/video frames.
    
    Betting architecture:
    1. Parse chat for boundaries, settlement, and secondary action hints
    2. Parse table sizing/stack observations
    3. Reconstruct the primary betting stream from expected actor + poker math
    """
    
    def __init__(
        self,
        roi_template_path: str = "roi-template-v2.json",
        debug_mode: bool = False,
        debug_output_dir: str = "debug",
        use_ocr_stub: bool = False,
        shadow_hand_tracking: bool = False,
        authoritative_hand_epochs: bool = False,
        hand_epoch_mode: HandEpochAuthorityMode | str | None = None,
        shadow_source_identity: SourceIdentity | None = None,
        shadow_table_identity: TableIdentity | None = None,
        hand_start_snapshot_settings: HandStartSnapshotSettings | None = None,
        hand_start_snapshot_provider: HandStartSnapshotProvider | None = None,
        replay_mode: bool = False,
        seat_timeline_mode: SeatTimelineMode | str | None = None,
    ):
        self.roi_template_path = roi_template_path
        self.debug_mode = debug_mode
        self.debug_output_dir = debug_output_dir
        if hand_epoch_mode is None:
            self.hand_epoch_mode = (
                HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
                if authoritative_hand_epochs
                else HandEpochAuthorityMode.SHADOW
                if shadow_hand_tracking
                else HandEpochAuthorityMode.OFF
            )
        else:
            self.hand_epoch_mode = (
                hand_epoch_mode
                if isinstance(hand_epoch_mode, HandEpochAuthorityMode)
                else HandEpochAuthorityMode(str(hand_epoch_mode).strip().upper())
            )
            if authoritative_hand_epochs and (
                self.hand_epoch_mode
                is not HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
            ):
                raise ValueError(
                    "authoritative_hand_epochs conflicts with hand_epoch_mode"
                )
            if shadow_hand_tracking and self.hand_epoch_mode is HandEpochAuthorityMode.OFF:
                raise ValueError("shadow_hand_tracking conflicts with hand_epoch_mode=OFF")
        self.shadow_hand_tracking = self.hand_epoch_mode in {
            HandEpochAuthorityMode.SHADOW,
            HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
        }
        self.authoritative_hand_epochs = (
            self.hand_epoch_mode
            is HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
        )
        self.shadow_source_identity = shadow_source_identity
        self.shadow_table_identity = shadow_table_identity
        self.shadow_hand_epoch_debug: dict[str, Any] | None = None
        self.replay_mode = bool(replay_mode)
        self.seat_timeline_mode = (
            SeatTimelineMode.from_env()
            if seat_timeline_mode is None
            else seat_timeline_mode
            if isinstance(seat_timeline_mode, SeatTimelineMode)
            else SeatTimelineMode.from_value(seat_timeline_mode)
        )
        self.seat_timeline_debug: dict[str, Any] = {
            "mode": self.seat_timeline_mode.value,
            "input_candidates": 0,
        }
        if self.replay_mode and self.seat_timeline_mode is not SeatTimelineMode.OFF:
            raise ValueError(
                "cached replay is fail-closed: seat timeline mode must be OFF "
                "because source pixels are unavailable"
            )
        self.hand_start_snapshot_settings = (
            hand_start_snapshot_settings or HandStartSnapshotSettings.from_env()
        )
        if (
            self.replay_mode
            and self.hand_start_snapshot_settings.mode is not SnapshotMode.OFF
        ):
            raise ValueError(
                "cached replay is fail-closed: hand-start snapshot mode must be OFF"
            )
        if self.replay_mode and hand_start_snapshot_provider is not None:
            raise ValueError(
                "cached replay is fail-closed: an API snapshot provider is forbidden"
            )
        self.hand_start_snapshot_provider = hand_start_snapshot_provider
        self.hand_start_snapshot_debug: dict[str, Any] = {
            "mode": self.hand_start_snapshot_settings.mode.value,
            "stats": {},
            "epochs": [],
        }

        if self.authoritative_hand_epochs and not self.shadow_hand_tracking:
            raise ValueError("authoritative hand epochs require hand tracking")
        if self.shadow_hand_tracking:
            if shadow_source_identity is None or shadow_table_identity is None:
                raise ValueError(
                    "shadow hand tracking requires explicit SourceIdentity and TableIdentity"
                )
            if shadow_table_identity.source_id != shadow_source_identity.source_id:
                raise ValueError("shadow source and table identities must refer to the same source")
            self.shadow_hand_tracker: HandTracker | None = HandTracker(shadow_table_identity)
        else:
            self.shadow_hand_tracker = None
        
        self.frame_parser = FrameParser(
            roi_template_path=roi_template_path,
            debug_mode=debug_mode,
            debug_output_dir=debug_output_dir,
            use_ocr_stub=use_ocr_stub
        )
        if shadow_source_identity is not None and shadow_source_identity.frame_rate is not None:
            self.frame_parser.source_fps = float(shadow_source_identity.frame_rate.decimal)
        self.aggregator = HandAggregator()
    
    def parse_hand(
        self, 
        image_paths: List[str],
        frame_indices: Optional[List[int]] = None,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
        *,
        _cached_frame_results: Optional[List[FrameResult]] = None,
        seat_timeline_candidates: Optional[List[Mapping[str, Any]]] = None,
    ) -> HandParsingResult:
        """Parse a hand from one or more frame images.
        
        Args:
            image_paths: List of paths to frame images
            frame_indices: Optional frame indices for logging
            
        Returns:
            HandParsingResult with the parsed hand or errors
        """
        result = HandParsingResult()
        effective_seat_timeline_candidates = (
            list(seat_timeline_candidates or [])
            if self.seat_timeline_mode is not SeatTimelineMode.OFF
            else []
        )
        self.seat_timeline_debug = {
            "mode": self.seat_timeline_mode.value,
            "input_candidates": len(effective_seat_timeline_candidates),
        }
        
        if self.replay_mode and _cached_frame_results is None:
            raise RuntimeError(
                "cached replay mode forbids image parsing; use parse_hand_from_frame_results"
            )
        if not image_paths and not _cached_frame_results:
            result.errors.append("No image paths provided")
            result.success = False
            return result
        
        start_time = time.time()
        
        # Parse each frame
        frame_results: List[FrameResult] = []
        
        ocr_cursor_getter = getattr(self.frame_parser.ocr_engine, "performance_profile_cursor", None)
        ocr_rows_getter = getattr(self.frame_parser.ocr_engine, "performance_rows_since", None)
        ocr_cursor = int(ocr_cursor_getter()) if callable(ocr_cursor_getter) else 0
        replay_rows = list(_cached_frame_results or [])
        input_count = len(replay_rows) if replay_rows else len(image_paths)
        for i in range(input_count):
            image_path = (
                image_paths[i]
                if i < len(image_paths)
                else f"cached-frame-{i}.json"
            )
            frame_index = frame_indices[i] if frame_indices and i < len(frame_indices) else i
            frame_started = time.perf_counter()
            frame_result: Optional[FrameResult] = None
            try:
                if replay_rows:
                    frame_result = replay_rows[i].model_copy(deep=True)
                    cached_index = int(frame_result.parser_meta.frame_index)
                    if cached_index != int(frame_index):
                        raise ValueError(
                            "cached frame identity mismatch: "
                            f"row={i} cached={cached_index} requested={frame_index}"
                        )
                else:
                    frame_result = self.frame_parser.parse(
                        image_path=image_path,
                        frame_index=frame_index
                    )
                frame_results.append(frame_result)
                result.frames_processed += 1
                
                # Count chat lines found
                if frame_result.table_context.chat_raw:
                    result.chat_lines_found += len(frame_result.table_context.chat_raw.split('\n'))
                
                # Count events extracted
                result.events_extracted += len(frame_result.table_context.chat_events)

            except Exception as e:
                result.warnings.append(f"Failed to parse frame {image_path}: {str(e)}")
            finally:
                if progress_callback is not None:
                    next_cursor, ocr_rows = (
                        ocr_rows_getter(ocr_cursor)
                        if callable(ocr_rows_getter)
                        else (ocr_cursor, [])
                    )
                    ocr_cursor = int(next_cursor)
                    try:
                        progress_callback({
                            "stage": "frame",
                            "sample_ordinal": i + 1,
                            "samples_total": input_count,
                            "source_frame_index": int(frame_index),
                            "image_path": image_path,
                            "elapsed_sec": time.perf_counter() - frame_started,
                            "ocr_rows": ocr_rows,
                            "frames_processed": int(result.frames_processed),
                            "events_extracted": int(result.events_extracted),
                            # Additive diagnostic snapshot only.  This is not fed
                            # back into aggregation or shadow tracking decisions.
                            "frame_result": (
                                frame_result.model_dump(mode="json")
                                if frame_result is not None
                                else None
                            ),
                        })
                    except Exception:
                        # Observability must never alter parsing semantics.
                        pass
        
        # HandEpoch membership is computed before assembly.  AUTHORITATIVE mode
        # fails closed: tracker failure/no unambiguous epoch is published as an
        # explicit boundary result and never promotes legacy segmentation.
        shadow_started = time.perf_counter()
        authoritative_epochs: list[dict[str, Any]] = []
        boundary_authority_ready = not self.authoritative_hand_epochs
        boundary_authority: dict[str, Any] = {
            "schema_version": "hand-epoch-authority.v1",
            "mode": self.hand_epoch_mode.value,
            "status": HandEpochAuthorityStatus.LEGACY_DIAGNOSTIC.value,
            "authoritative_epochs_total": 0,
            "boundary_resolved": 0,
            "boundary_unresolved": 0,
            "legacy_fallback_attempted": 0,
            "legacy_fallback_promoted_to_authority": 0,
        }
        if self.shadow_hand_tracking and frame_results:
            try:
                shadow_payload = self._run_shadow_hand_tracking(
                    frame_results,
                    seat_map=self.aggregator._build_seat_map(frame_results),
                )
                authoritative_epochs = list(shadow_payload.get("epochs") or [])
                ambiguous_epochs = [
                    row
                    for row in authoritative_epochs
                    if str(row.get("status") or "").strip().lower() == "ambiguous"
                    or not str(row.get("epoch_id") or "").strip()
                    or dict(row.get("start_boundary") or {}).get(
                        "absolute_frame_index"
                    )
                    is None
                ]
                if self.authoritative_hand_epochs:
                    boundary_authority["authoritative_epochs_total"] = len(
                        authoritative_epochs
                    )
                    boundary_authority["ambiguous_epochs"] = len(ambiguous_epochs)
                    if authoritative_epochs and not ambiguous_epochs:
                        boundary_authority_ready = True
                        boundary_authority["status"] = (
                            HandEpochAuthorityStatus.AUTHORITATIVE_HANDEPOCH.value
                        )
                        boundary_authority["boundary_resolved"] = len(
                            authoritative_epochs
                        )
                    else:
                        boundary_authority["status"] = (
                            HandEpochAuthorityStatus.BOUNDARY_UNRESOLVED.value
                        )
                        boundary_authority["boundary_unresolved"] = max(
                            1, len(ambiguous_epochs)
                        )
                        boundary_authority["reason"] = (
                            "ambiguous_hand_epoch"
                            if ambiguous_epochs
                            else "no_authoritative_hand_epoch"
                        )
            except Exception as exc:
                self.shadow_hand_epoch_debug = {
                    "enabled": True,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                if self.authoritative_hand_epochs:
                    boundary_authority["status"] = (
                        HandEpochAuthorityStatus.BOUNDARY_UNRESOLVED.value
                    )
                    boundary_authority["boundary_unresolved"] = 1
                    boundary_authority["reason"] = "hand_tracker_failure"
                    boundary_authority["error_type"] = type(exc).__name__
        if self.authoritative_hand_epochs and not frame_results:
            boundary_authority["status"] = (
                HandEpochAuthorityStatus.BOUNDARY_UNRESOLVED.value
            )
            boundary_authority["boundary_unresolved"] = 1
            boundary_authority["reason"] = "no_frame_evidence"
        if self.authoritative_hand_epochs:
            result.boundary_authority = dict(boundary_authority)
            if not boundary_authority_ready:
                result.errors.append(
                    "BOUNDARY_UNRESOLVED: authoritative HandEpoch membership unavailable"
                )
        shadow_elapsed = time.perf_counter() - shadow_started

        # Additive, once-per-authoritative-epoch remote snapshot layer. It runs
        # only after HandTracker has finished deciding membership and never feeds
        # back into boundary creation.
        snapshot_started = time.perf_counter()
        snapshot_manager: HandStartSnapshotCoordinator | None = None
        first_hand_initialization_ready = True
        first_hand_initialization_required = False
        if (
            self.hand_start_snapshot_settings.mode is not SnapshotMode.OFF
            and authoritative_epochs
            and boundary_authority_ready
            and self.shadow_source_identity is not None
            and self.shadow_table_identity is not None
        ):
            if self.hand_start_snapshot_provider is not None:
                provider = self.hand_start_snapshot_provider
            elif self.hand_start_snapshot_settings.provider == "gemini":
                provider = GeminiHandStartSnapshotProvider(
                    model=self.hand_start_snapshot_settings.model,
                    timeout_sec=self.hand_start_snapshot_settings.timeout_sec,
                )
            else:
                provider = OpenAIHandStartSnapshotProvider(
                    model=self.hand_start_snapshot_settings.model,
                    timeout_sec=self.hand_start_snapshot_settings.timeout_sec,
                )
            manager = HandStartSnapshotCoordinator(
                self.hand_start_snapshot_settings,
                provider,
            )
            hand_number_rows = list(
                dict(self.shadow_hand_epoch_debug or {}).get("hand_number_timeline") or []
            )
            first_stable_number = next(
                (
                    row for row in hand_number_rows
                    if str(row.get("stable_hand_number") or "").strip()
                ),
                {},
            )
            first_hand_initialization_required = bool(
                str(first_stable_number.get("stable_hand_number") or "").strip()
            )
            manager.set_first_hand_identity(
                hand_number=str(first_stable_number.get("stable_hand_number") or "") or None,
                frame_index=first_stable_number.get("absolute_frame_index"),
            )
            snapshot_manager = manager
            fps = 0.0
            if self.shadow_source_identity.frame_rate is not None:
                fps = float(self.shadow_source_identity.frame_rate.decimal)
            try:
                shadow_payload = dict(self.shadow_hand_epoch_debug or {})
                boundary_audit: dict[str, Any] = {"calls": [], "new_api_requests": 0}
                if self.hand_start_snapshot_settings.mode is SnapshotMode.CONDITIONAL_API:
                    authoritative_epochs, boundary_audit = ConditionalBoundaryArbitrator(
                        self.hand_start_snapshot_settings,
                        provider,
                    ).process(
                        epochs=authoritative_epochs,
                        frames=frame_results,
                        blind_log=shadow_payload.get("blind_signature_log") or (),
                        source_id=self.shadow_source_identity.source_id,
                        table_id=self.shadow_table_identity.table_id,
                        fps=fps,
                    )
                    shadow_payload["epochs"] = authoritative_epochs
                    self.shadow_hand_epoch_debug = shadow_payload
                self.hand_start_snapshot_debug = manager.process(
                    epochs=authoritative_epochs,
                    frames=frame_results,
                    source_id=self.shadow_source_identity.source_id,
                    table_id=self.shadow_table_identity.table_id,
                    fps=fps,
                    roi_template=self.frame_parser.roi_template,
                    roi_reference=self.shadow_table_identity.region_reference,
                    occurrence_diagnostics=shadow_payload.get("occurrence_diagnostics") or (),
                    occurrence_membership=shadow_payload.get("occurrence_membership") or (),
                )
                first_initialization = dict(
                    self.hand_start_snapshot_debug.get("first_hand_initialization") or {}
                )
                if (
                    first_hand_initialization_required
                    and
                    first_initialization
                    and not bool(first_initialization.get("terminal_before_assembly"))
                ):
                    first_hand_initialization_ready = False
                    raise RuntimeError(
                        "first-hand snapshot resolution is not terminal; authoritative assembly is gated"
                    )
                self.hand_start_snapshot_debug["boundary_arbitration"] = boundary_audit
                snapshot_stats = self.hand_start_snapshot_debug.get("stats") or {}
                boundary_calls = [
                    row for row in (boundary_audit.get("calls") or [])
                    if row.get("status") == "success"
                ]
                live_boundary_calls = [row for row in boundary_calls if not row.get("cache_hit")]
                snapshot_rows = list(self.hand_start_snapshot_debug.get("epochs") or [])
                successful_snapshot_rows = [
                    row for row in snapshot_rows if row.get("status") == "success"
                ]
                pricing_configured = bool(
                    self.hand_start_snapshot_settings.input_cost_per_1m
                    or self.hand_start_snapshot_settings.output_cost_per_1m
                )
                combined_input_tokens = int(snapshot_stats.get("input_tokens") or 0) + sum(
                    int(row.get("input_tokens") or 0) for row in live_boundary_calls
                )
                combined_output_tokens = int(snapshot_stats.get("output_tokens") or 0) + sum(
                    int(row.get("output_tokens") or 0) for row in live_boundary_calls
                )
                combined_cost = float(snapshot_stats.get("estimated_cost_usd") or 0.0) + sum(
                    float(row.get("estimated_cost_usd") or 0.0) for row in live_boundary_calls
                )
                self.hand_start_snapshot_debug["api_totals"] = {
                    "new_api_requests": int(snapshot_stats.get("new_api_requests") or 0)
                    + int(boundary_audit.get("new_api_requests") or 0),
                    "provider_calls_this_run": int(snapshot_stats.get("new_api_requests") or 0)
                    + int(boundary_audit.get("new_api_requests") or 0),
                    "logical_resolutions": len(successful_snapshot_rows) + len(boundary_calls),
                    "cache_hits": sum(bool(row.get("cache_hit")) for row in successful_snapshot_rows)
                    + sum(bool(row.get("cache_hit")) for row in boundary_calls),
                    "input_tokens": combined_input_tokens,
                    "output_tokens": combined_output_tokens,
                    "total_tokens": combined_input_tokens + combined_output_tokens,
                    "estimated_cost_usd": round(combined_cost, 8) if pricing_configured else None,
                    "cost_status": "ESTIMATED" if pricing_configured else "COST_UNKNOWN",
                }
                manager.apply_preferred_values(frame_results, authoritative_epochs)
            except Exception as exc:
                if first_hand_initialization_required:
                    first_hand_initialization_ready = False
                self.hand_start_snapshot_debug = {
                    "mode": self.hand_start_snapshot_settings.mode.value,
                    "status": "error",
                    "reason": f"{type(exc).__name__}:{str(exc)[:300]}",
                    "stats": {},
                    "epochs": [],
                }
        snapshot_elapsed = time.perf_counter() - snapshot_started
        if self.shadow_hand_epoch_debug is not None:
            self.shadow_hand_epoch_debug["hand_start_snapshot"] = self.hand_start_snapshot_debug

        # Aggregate results after authoritative membership is available.
        aggregate_started = time.perf_counter()
        if (
            frame_results
            and first_hand_initialization_ready
            and boundary_authority_ready
        ):
            try:
                epoch_production_values = (
                    snapshot_manager.epoch_production_values()
                    if snapshot_manager is not None
                    else None
                )
                hand_record = self.aggregator.aggregate_frames(
                    frame_results,
                    authoritative_epochs=(
                        authoritative_epochs
                        if self.authoritative_hand_epochs
                        else None
                    ),
                    epoch_production_values=epoch_production_values,
                    seat_timeline_candidates=effective_seat_timeline_candidates,
                    seat_timeline_mode=self.seat_timeline_mode,
                    seat_timeline_source_fps=getattr(
                        self.frame_parser, "source_fps", None
                    ),
                    hand_epoch_mode=(
                        self.hand_epoch_mode
                        if self.authoritative_hand_epochs
                        else HandEpochAuthorityMode.OFF
                    ),
                )
                result.hand = hand_record
                self.seat_timeline_debug["scope"] = dict(
                    hand_record.hand_assembly_report.get("seat_timeline_scope") or {}
                )
                if snapshot_manager is not None:
                    snapshot_manager.apply_to_hand_record(hand_record)
                if self.authoritative_hand_epochs:
                    membership = dict(
                        hand_record.hand_assembly_report.get(
                            "hand_epoch_membership"
                        )
                        or {}
                    )
                    boundary_authority["events_resolved"] = int(
                        membership.get("events_resolved") or 0
                    )
                    boundary_authority["events_boundary_unresolved"] = int(
                        membership.get("events_boundary_unresolved") or 0
                    )
                    boundary_authority["conflicting_memberships"] = int(
                        membership.get("conflicting_memberships") or 0
                    )
                    result.boundary_authority = dict(boundary_authority)
            except Exception as e:
                result.errors.append(f"Failed to aggregate frames: {str(e)}")
                result.success = False
        elif frame_results and boundary_authority_ready:
            result.errors.append(
                "Authoritative assembly gated: first-hand snapshot resolution is not terminal"
            )
            result.success = False
        aggregate_elapsed = time.perf_counter() - aggregate_started

        if progress_callback is not None:
            next_cursor, finalize_ocr_rows = (
                ocr_rows_getter(ocr_cursor)
                if callable(ocr_rows_getter)
                else (ocr_cursor, [])
            )
            ocr_cursor = int(next_cursor)
            try:
                progress_callback({
                    "stage": "finalize",
                    "aggregate_elapsed_sec": aggregate_elapsed,
                    "shadow_elapsed_sec": shadow_elapsed,
                    "hand_start_snapshot_elapsed_sec": snapshot_elapsed,
                    "frames_processed": int(result.frames_processed),
                    "events_extracted": int(result.events_extracted),
                    "completed_hands": 1 if result.hand is not None else 0,
                    "ocr_rows": finalize_ocr_rows,
                })
            except Exception:
                pass
        
        # Check success criteria
        if self.authoritative_hand_epochs and not boundary_authority_ready:
            result.success = False
        elif result.hand and result.events_extracted > 0:
            result.success = True
        elif result.hand and result.frames_processed > 0:
            result.warnings.append("No chat events extracted, but frames were processed")
            result.success = True
        else:
            result.success = False
            result.errors.append("No hand data could be extracted")
        
        return result

    def parse_hand_from_frame_results(
        self,
        frame_results: List[FrameResult],
        *,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> HandParsingResult:
        """Replay cached observations through the normal downstream pipeline.

        No image path is opened and ``FrameParser.parse`` is never invoked.
        Replay mode is mandatory so API snapshot settings are checked before
        any downstream work begins.
        """

        if not self.replay_mode:
            raise RuntimeError(
                "parse_hand_from_frame_results requires HandPipeline(replay_mode=True)"
            )
        validated = [
            row
            if isinstance(row, FrameResult)
            else FrameResult.model_validate(row)
            for row in frame_results
        ]
        frame_indices = [
            int(row.parser_meta.frame_index) for row in validated
        ]
        placeholders = [
            f"cached-frame-{frame_index}.json" for frame_index in frame_indices
        ]
        return self.parse_hand(
            placeholders,
            frame_indices=frame_indices,
            progress_callback=progress_callback,
            _cached_frame_results=validated,
        )

    def _run_shadow_hand_tracking(
        self,
        frame_results: List[FrameResult],
        *,
        seat_map: Mapping[int, str] | None = None,
    ) -> dict[str, Any]:
        """Feed normalized message occurrences to the optional shadow tracker."""

        source = self.shadow_source_identity
        table = self.shadow_table_identity
        tracker = self.shadow_hand_tracker
        if source is None or table is None or tracker is None:
            raise RuntimeError("shadow hand tracker is not configured")

        message_observations = []
        for frame in frame_results:
            absolute_frame_index = int(frame.parser_meta.frame_index)
            frame_identity = create_frame_identity(
                source,
                table=table,
                absolute_frame_index=absolute_frame_index,
            )
            message_observations.extend(
                adapt_frame_reconstructed_messages(
                    frame,
                    frame_identity=frame_identity,
                    source=ObservationSource.OCR,
                )
            )
        message_observations.sort(
            key=lambda row: (
                row.absolute_frame_index,
                row.position.message_index
                if row.position is not None and row.position.message_index is not None
                else -1,
            )
        )
        occurrences = MessageOccurrenceBuilder(
            source_id=source.source_id,
            table_id=table.table_id,
        ).build(message_observations)
        stable_roster = {
            int(seat): str(player)
            for seat, player in dict(seat_map or {}).items()
            if str(player).strip()
        }
        identity_resolver = HandAssembler()
        semantic_evidence = tuple(
            self._classify_shadow_occurrence(
                row,
                seat_map=stable_roster,
                identity_resolver=identity_resolver,
            )
            for row in occurrences
        )
        hand_number_evidence = self._hand_number_control_evidence(frame_results)
        ordered_evidence = sorted(
            (*semantic_evidence, *hand_number_evidence),
            key=lambda row: (
                row.occurrence.first_absolute_frame_index,
                0 if row.event_type in {"hand_number_observed", "hand_number_changed"} else 1,
                row.occurrence.normalized_text,
            ),
        )
        tracker.track(ordered_evidence, finalize_pending=True)
        payload = tracker.debug_payload(table.table_id)
        payload.update(
            {
                "enabled": True,
                "status": "ok",
                "message_observations_in_call": len(message_observations),
                "occurrences_in_call": len(occurrences),
                "hand_number_control_occurrences": len(hand_number_evidence),
                "hand_number_timeline": [
                    {
                        "absolute_frame_index": int(frame.parser_meta.frame_index),
                        "video_time_ms": self._frame_video_time_ms(
                            int(frame.parser_meta.frame_index)
                        ),
                        "raw_ocr": frame.table_context.hand_number_raw,
                        "stable_hand_number": frame.table_context.hand_number,
                        "roi_changed": frame.table_context.hand_number_roi_changed,
                        "boundary_emitted": frame.table_context.hand_number_boundary_emitted,
                        "boundary_frame_index": frame.table_context.hand_number_boundary_frame_index,
                        "ocr_performed": bool(
                            (frame.parser_meta.hand_number_debug or {}).get("ocr_performed")
                        ),
                        "visual_delta": (frame.parser_meta.hand_number_debug or {}).get(
                            "visual_delta"
                        ),
                    }
                    for frame in frame_results
                ],
                "occurrence_diagnostics": [
                    {
                        "occurrence_id": evidence.occurrence.message_occurrence_id,
                        "event_type": evidence.event_type,
                        "actor": evidence.actor,
                        "raw_actor": evidence.raw_actor,
                        "canonical_actor": evidence.canonical_actor,
                        "actor_seat": evidence.actor_seat,
                        "stable_identity_key": evidence.blind_identity_key(),
                        "identity_resolution_confidence": (
                            evidence.identity_resolution_confidence
                        ),
                        "identity_resolution_source": evidence.identity_resolution_source,
                        "identity_trusted": evidence.identity_trusted,
                        "amount": evidence.amount,
                        "confidence": evidence.confidence.value,
                        "status": evidence.occurrence.status.value,
                        "replay_candidate_of": evidence.occurrence.replay_candidate_of,
                        "first_absolute_frame_index": (
                            evidence.occurrence.first_absolute_frame_index
                        ),
                        "last_absolute_frame_index": (
                            evidence.occurrence.last_absolute_frame_index
                        ),
                        "normalized_text": evidence.occurrence.normalized_text,
                        "observation_refs": list(evidence.occurrence.observation_refs),
                        "source_observation_refs": list(
                            evidence.occurrence.source_observation_refs
                        ),
                    }
                    for evidence in semantic_evidence
                ],
            }
        )
        self.shadow_hand_epoch_debug = payload
        return payload

    def _frame_video_time_ms(self, absolute_frame_index: int) -> int | None:
        source = self.shadow_source_identity
        if source is None or source.frame_rate is None:
            return None
        fps = float(source.frame_rate.decimal)
        return round(int(absolute_frame_index) * 1000.0 / fps) if fps > 0 else None

    def _hand_number_control_evidence(
        self,
        frame_results: List[FrameResult],
    ) -> tuple[HandEvidence, ...]:
        """Create provenance-bearing control occurrences at stabilized ID anchors."""

        source = self.shadow_source_identity
        table = self.shadow_table_identity
        if source is None or table is None:
            return ()
        controls = []
        initial_added = False
        for frame in frame_results:
            number = str(frame.table_context.hand_number or "").strip()
            if not number:
                continue
            changed = bool(frame.table_context.hand_number_boundary_emitted)
            if initial_added and not changed:
                continue
            anchor = frame.table_context.hand_number_boundary_frame_index
            if anchor is None:
                anchor = int(frame.parser_meta.frame_index)
            event_type = "hand_number_changed" if changed else "hand_number_observed"
            observation = Observation(
                source_id=source.source_id,
                table_id=table.table_id,
                frame_index=int(anchor),
                video_time_ms=self._frame_video_time_ms(int(anchor)),
                source=ObservationSource.OCR,
                # MessageOccurrence is reused as the tracker provenance carrier;
                # its source Observation must therefore remain text-shaped.
                kind="text",
                raw_value=number,
                normalized_value=number,
                extractor_version="pokerdom-hand-number.v1",
                normalizer_version="digits-only.v1",
                semantic_hint=event_type,
            )
            controls.append(
                (
                    create_message_observation(
                        observation,
                        raw_text_lines=(f"hand_number:{number}",),
                        normalized_text=f"hand_number:{number}",
                        starts_new_message=True,
                    ),
                    event_type,
                    number,
                )
            )
            initial_added = True
        if not controls:
            return ()
        occurrences = MessageOccurrenceBuilder(
            source_id=source.source_id,
            table_id=table.table_id,
        ).build([row[0] for row in controls])
        semantics = {
            row[0].normalized_text: (row[1], row[2])
            for row in controls
        }
        return tuple(
            HandEvidence(
                occurrence=occurrence,
                event_type=semantics[occurrence.normalized_text][0],
                hand_number_id=semantics[occurrence.normalized_text][1],
            )
            for occurrence in occurrences
        )

    @classmethod
    def _classify_shadow_occurrence(
        cls,
        occurrence: MessageOccurrence,
        *,
        seat_map: Mapping[int, str] | None = None,
        identity_resolver: HandAssembler | None = None,
    ) -> HandEvidence:
        """Reuse the existing chat parser; the tracker never parses raw OCR."""

        roster = {
            int(seat): str(player)
            for seat, player in dict(seat_map or {}).items()
            if str(player).strip()
        }
        if not roster:
            parsed = ChatParser().parse_chat_text(occurrence.normalized_text)
            event = next(
                (
                    row
                    for row in parsed
                    if str(getattr(row, "event_type", "")).strip().lower()
                    != "unmatched"
                ),
                parsed[0] if parsed else None,
            )
            if event is None:
                return HandEvidence(occurrence=occurrence, event_type="unknown")
            return HandEvidence.from_event(occurrence, event)

        parser = ChatParser()
        snapshot = parser.process_snapshot(
            occurrence.normalized_text,
            frame_index=occurrence.first_absolute_frame_index,
            known_nicks_map=roster,
        )
        event = cls._first_shadow_semantic_event(snapshot)
        if event is None:
            return HandEvidence(occurrence=occurrence, event_type="unknown")
        event = dict(event)
        event_type = str(event.get("event_type") or "").strip().lower()
        if event_type not in {"posts_small_blind", "posts_big_blind"}:
            return HandEvidence.from_event(occurrence, event)

        raw_actor = str(event.get("nick_raw") or "").strip() or None
        known_players = {str(player) for player in roster.values()}
        player_to_seat = {str(player): int(seat) for seat, player in roster.items()}
        resolver = identity_resolver or HandAssembler()
        canonical_actor, actor_seat, trusted = resolver._resolve_actor(
            actor_raw=raw_actor or "",
            event_type=event_type,
            known_players=known_players,
            known_by_key={},
            player_to_seat=player_to_seat,
            allow_roster_new=False,
        )
        trusted = bool(trusted and canonical_actor is not None and actor_seat is not None)
        source = "roster_ambiguous_or_unresolved"
        if trusted:
            source = (
                "roster_exact"
                if raw_actor is not None
                and parser._normalize_nick_key(raw_actor)
                == parser._normalize_nick_key(canonical_actor)
                else "existing_constrained_roster_resolver"
            )
        if trusted and source == "existing_constrained_roster_resolver" and len(roster) > 1:
            alternate_players = known_players - {str(canonical_actor)}
            alternate_actor, _alternate_seat, alternate_trusted = (
                resolver._resolve_actor(
                    actor_raw=raw_actor or "",
                    event_type=event_type,
                    known_players=alternate_players,
                    known_by_key={},
                    player_to_seat=player_to_seat,
                    allow_roster_new=False,
                )
            )
            if alternate_trusted and alternate_actor != canonical_actor:
                trusted = False
                source = "roster_ambiguous_or_unresolved"

        parse_confidence = event.get("parse_confidence", event.get("confidence"))
        try:
            identity_confidence = float(parse_confidence)
        except (TypeError, ValueError):
            identity_confidence = None
        event.update(
            {
                "boundary_canonical_actor": canonical_actor,
                "boundary_actor_seat": actor_seat,
                "boundary_identity_key": (
                    f"seat:{actor_seat}" if trusted and actor_seat is not None else None
                ),
                "boundary_identity_confidence": identity_confidence,
                "boundary_identity_source": source,
                "boundary_identity_trusted": trusted,
            }
        )
        return HandEvidence.from_event(occurrence, event)

    @staticmethod
    def _first_shadow_semantic_event(snapshot: Mapping[str, Any]) -> dict[str, Any] | None:
        events = snapshot.get("all_events")
        if not isinstance(events, list):
            return None
        return next(
            (
                row
                for row in events
                if isinstance(row, dict)
                and str(row.get("event_type") or "").strip().lower() != "unmatched"
            ),
            None,
        )
    
    def parse_single_frame(self, image_path: str) -> HandParsingResult:
        """Parse a single frame image.
        
        Convenience method for single-frame parsing.
        
        Args:
            image_path: Path to frame image
            
        Returns:
            HandParsingResult
        """
        return self.parse_hand([image_path])
    
    def parse_video_frames(
        self,
        frame_paths: List[str],
        window_size: int = 5
    ) -> List[HandParsingResult]:
        """Parse video frames with sliding window aggregation.
        
        Args:
            frame_paths: List of frame image paths (in order)
            window_size: Number of frames to aggregate at once
            
        Returns:
            List of HandParsingResult for each window
        """
        results = []
        
        for i in range(0, len(frame_paths), window_size):
            window_paths = frame_paths[i:i + window_size]
            result = self.parse_hand(window_paths)
            results.append(result)
        
        return results
    
    def detect_hand_boundaries(
        self,
        frame_results: List[FrameResult]
    ) -> List[tuple]:
        """Detect hand boundaries from a sequence of frame results.
        
        Returns list of (start_frame_idx, end_frame_idx) tuples.
        """
        boundaries = []
        current_start = None
        
        for i, frame in enumerate(frame_results):
            # Check for new hand marker in chat events
            events = frame.table_context.chat_events
            has_new_hand = any(
                str(e.get("event_type", "")).strip().lower() in {"new_hand", "hand_start", "start_hand"}
                for e in events
            )
            
            if has_new_hand:
                if current_start is not None:
                    # End previous hand
                    boundaries.append((current_start, i - 1))
                current_start = i
        
        # Close last hand
        if current_start is not None:
            boundaries.append((current_start, len(frame_results) - 1))
        
        return boundaries


def parse_hand_from_images(
    image_paths: List[str],
    roi_template_path: str = "roi-template-v2.json",
    debug_mode: bool = False
) -> HandParsingResult:
    """Convenience function to parse a hand from images.
    
    Args:
        image_paths: List of image paths
        roi_template_path: Path to ROI template
        debug_mode: Enable debug output
        
    Returns:
        HandParsingResult
    """
    pipeline = HandPipeline(
        roi_template_path=roi_template_path,
        debug_mode=debug_mode
    )
    return pipeline.parse_hand(image_paths)


def parse_single_screenshot(
    image_path: str,
    roi_template_path: str = "roi-template-v2.json",
    debug_mode: bool = False,
    debug_output_dir: str = "debug"
) -> HandParsingResult:
    """Parse a single screenshot.
    
    Args:
        image_path: Path to screenshot
        roi_template_path: Path to ROI template
        debug_mode: Enable debug output
        debug_output_dir: Directory for debug output
        
    Returns:
        HandParsingResult
    """
    pipeline = HandPipeline(
        roi_template_path=roi_template_path,
        debug_mode=debug_mode,
        debug_output_dir=debug_output_dir
    )
    return pipeline.parse_single_frame(image_path)

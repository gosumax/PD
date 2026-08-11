"""Hand Pipeline - main integration pipeline for chat-first parsing.

Orchestrates the complete parsing flow:
1. Load frames
2. Parse each frame (chat + table)
3. Aggregate results
4. Output structured hand record
"""

import time
from pathlib import Path
from typing import Any, List, Optional, Union

import cv2
import numpy as np

from app.models.frame_record import FrameResult
from app.models.hand_record import HandRecord, HandParsingResult
from app.event_core import (
    HandEvidence,
    HandTracker,
    MessageOccurrence,
    MessageOccurrenceBuilder,
    ObservationSource,
    SourceIdentity,
    TableIdentity,
    adapt_frame_reconstructed_messages,
    create_frame_identity,
)
from app.parsers.frame_parser import FrameParser
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_aggregator import HandAggregator
from app.roi.roi_registry import load_roi_template


class HandPipeline:
    """Main pipeline for parsing poker hands from screenshots/video frames.
    
    Chat-first architecture:
    1. Parse chat region (primary source for actions)
    2. Parse table region (seat mapping, stacks)
    3. Aggregate multiple frames for stability
    """
    
    def __init__(
        self,
        roi_template_path: str = "roi-template-v2.json",
        debug_mode: bool = False,
        debug_output_dir: str = "debug",
        use_ocr_stub: bool = False,
        shadow_hand_tracking: bool = False,
        shadow_source_identity: SourceIdentity | None = None,
        shadow_table_identity: TableIdentity | None = None,
    ):
        self.roi_template_path = roi_template_path
        self.debug_mode = debug_mode
        self.debug_output_dir = debug_output_dir
        self.shadow_hand_tracking = bool(shadow_hand_tracking)
        self.shadow_source_identity = shadow_source_identity
        self.shadow_table_identity = shadow_table_identity
        self.shadow_hand_epoch_debug: dict[str, Any] | None = None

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
        self.aggregator = HandAggregator()
    
    def parse_hand(
        self, 
        image_paths: List[str],
        frame_indices: Optional[List[int]] = None
    ) -> HandParsingResult:
        """Parse a hand from one or more frame images.
        
        Args:
            image_paths: List of paths to frame images
            frame_indices: Optional frame indices for logging
            
        Returns:
            HandParsingResult with the parsed hand or errors
        """
        result = HandParsingResult()
        
        if not image_paths:
            result.errors.append("No image paths provided")
            result.success = False
            return result
        
        start_time = time.time()
        
        # Parse each frame
        frame_results: List[FrameResult] = []
        
        for i, image_path in enumerate(image_paths):
            frame_index = frame_indices[i] if frame_indices and i < len(frame_indices) else i
            
            try:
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
        
        # Aggregate results
        if frame_results:
            try:
                hand_record = self.aggregator.aggregate_frames(frame_results)
                result.hand = hand_record
            except Exception as e:
                result.errors.append(f"Failed to aggregate frames: {str(e)}")
                result.success = False

        # Strictly additive diagnostics: no shadow field is written to result or
        # HandRecord, and a shadow failure cannot change production HH behavior.
        if self.shadow_hand_tracking and frame_results:
            try:
                self._run_shadow_hand_tracking(frame_results)
            except Exception as exc:
                self.shadow_hand_epoch_debug = {
                    "enabled": True,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
        
        # Check success criteria
        if result.hand and result.events_extracted > 0:
            result.success = True
        elif result.hand and result.frames_processed > 0:
            result.warnings.append("No chat events extracted, but frames were processed")
            result.success = True
        else:
            result.success = False
            result.errors.append("No hand data could be extracted")
        
        return result

    def _run_shadow_hand_tracking(self, frame_results: List[FrameResult]) -> None:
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
        semantic_evidence = tuple(self._classify_shadow_occurrence(row) for row in occurrences)
        tracker.track(semantic_evidence, finalize_pending=True)
        payload = tracker.debug_payload(table.table_id)
        payload.update(
            {
                "enabled": True,
                "status": "ok",
                "message_observations_in_call": len(message_observations),
                "occurrences_in_call": len(occurrences),
                "occurrence_diagnostics": [
                    {
                        "occurrence_id": evidence.occurrence.message_occurrence_id,
                        "event_type": evidence.event_type,
                        "actor": evidence.actor,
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

    @staticmethod
    def _classify_shadow_occurrence(occurrence: MessageOccurrence) -> HandEvidence:
        """Reuse the existing chat parser; the tracker never parses raw OCR."""

        parsed = ChatParser().parse_chat_text(occurrence.normalized_text)
        event = next(
            (
                row
                for row in parsed
                if str(getattr(row, "event_type", "")).strip().lower() != "unmatched"
            ),
            parsed[0] if parsed else None,
        )
        if event is None:
            return HandEvidence(occurrence=occurrence, event_type="unknown")
        return HandEvidence.from_event(occurrence, event)
    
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

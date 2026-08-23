"""Frame Parser - single screenshot parser for PokerDom.

Per docs/frame-parser-spec.md:
- Input: screenshot path, ROI template
- Output: structured JSON with table_context, tournament_context, stage, seats, shown_cards, parser_meta, confidence

Chat-first architecture:
- Chat region is parsed for actions (primary source)
- Table region is parsed for seat mapping and stacks (support)
"""

import time
import hashlib
import re
import os
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, List, Dict, Any

import cv2
import numpy as np

from app.models.frame_record import (
    FrameResult, ParserMeta, TableContext, TournamentContext,
    StageInfo, SeatInfo, ShownCardInfo, ShowdownOverlayObservation,
    ConfidenceInfo, DebugInfo
)
from app.config.settings import VisionSettings, load_vision_settings
from app.roi.roi_registry import ROITemplate, ROIZone, load_roi_template
from app.roi.manual_nick_roi import (
    DEFAULT_MANUAL_NICK_ROI_PATH,
    SUPPORTED_RESOLUTION,
    apply_manual_nick_roi_to_template,
    is_supported_template,
    load_manual_nick_roi,
)
from app.roi.manual_seat_roi import (
    DEFAULT_MANUAL_SEAT_ROI_PATH,
    apply_manual_seat_roi_to_template,
    apply_manual_chat_roi_to_template,
    is_supported_template as is_supported_seat_template,
    load_manual_chat_roi,
    load_manual_seat_roi,
)
from app.roi.manual_table_roi import (
    DEFAULT_MANUAL_TABLE_ROI_PATH,
    extract_chat_rois,
    extract_global_rois,
    extract_nick_rois,
    extract_seat_zone_rois,
    load_manual_table_roi,
    apply_manual_global_roi_to_template,
)
from app.ocr.ocr_engine import OCREngine, parse_number, parse_int
from app.debug.debug_writer import DebugWriter
from app.parsers.chat_parser import ChatParser
from app.parsers.chat_reconstruction import ChatBlockReconstructor
from app.parsers.hand_number import HandNumberStabilizer, preprocess_hand_number_roi
from app.vision.cards import ASSET_SOURCE, PRESENCE_SOURCE, PokerDomCardMatcher, VisualCardState
from app.parsers.ante import normalize_chip_amount, preprocess_ante_roi
from app.parsers.central_ante_pot import (
    CentralROISemantic,
    StageAwareCentralROIReader,
)
from app.parsers.state_aware_cache import (
    NickIdentityDecision,
    ROIChangeDecision,
    ROIChangeState,
    SeatHandState,
    StateAwareMode,
    StateAwareParserCache,
)
from app.vision.pipeline import VisionPipeline
from app.vision.sitout import (
    DEFAULT_SITOUT_REFERENCE_DIR,
    SeatState,
    SitoutTemplateMatcher,
    SitoutTemporalConsensus,
)
from app.vision.showdown_overlay import (
    ShowdownOccurrenceTracker,
    ShowdownOverlayDetector,
    ShowdownOverlayState,
)
from app.vision.table_events import (
    TABLE_VISUAL_EVENT_ROIS,
    TableVisualEventDetector,
)
from app.roi.chat_blocks import (
    ChatBlock,
    DEFAULT_CHAT_BLOCKS_CONFIG_PATH,
    load_chat_blocks_config,
)


# Confidence thresholds
CONF_HIGH = 0.9
CONF_MEDIUM = 0.7
CONF_LOW = 0.5


def parse_chips(text: str) -> int:
    """Parse one absolute PokerDom chip amount; never convert it to BB."""

    return int(normalize_chip_amount(text) or 0)


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


class FrameParser:
    """Single-frame parser for PokerDom screenshots.

    Implements the contract from docs/frame-parser-spec.md.
    """

    def __init__(
        self,
        roi_template_path: str = "roi-template-v2.json",
        debug_mode: bool = False,
        debug_output_dir: str = "debug",
        use_ocr_stub: bool = False,
        vision_settings: Optional[VisionSettings] = None,
        manual_nick_roi_path: Optional[str] = None,
        enable_manual_nick_roi_override: Optional[bool] = None,
        manual_seat_roi_path: Optional[str] = None,
        enable_manual_seat_roi_override: Optional[bool] = None,
    ):
        self.roi_template_path = roi_template_path
        self.debug_mode = debug_mode
        self.debug_output_dir = debug_output_dir

        self.roi_template: Optional[ROITemplate] = None
        self._roi_templates_by_resolution: Dict[tuple[int, int], ROITemplate] = {}
        self.ocr_engine = OCREngine(use_stub=use_ocr_stub)
        self.debug_writer = DebugWriter(debug_output_dir) if debug_mode else None
        self.chat_parser = ChatParser()
        self._content_bbox_cache: Dict[tuple[int, int, int], Optional[tuple[int, int, int, int]]] = {}
        self.vision_settings = vision_settings or load_vision_settings()
        self.vision_pipeline = VisionPipeline(self.vision_settings, debug_output_dir=debug_output_dir)
        self._current_frame_index = 0
        self._frame_parse_ordinal = -1
        self._current_frame_hash = ""
        self.source_fps: Optional[float] = None
        try:
            hand_number_delta = float(os.getenv("HAND_NUMBER_VISUAL_CHANGE_DELTA", "0.01"))
        except ValueError:
            hand_number_delta = 0.01
        self.hand_number_stabilizer = HandNumberStabilizer(
            confirmation_observations=2,
            visual_change_threshold=hand_number_delta,
        )
        self.card_matcher = PokerDomCardMatcher()
        self.visual_card_state = VisualCardState(self.card_matcher.match)
        self._visual_card_lifetime_stats: Dict[str, int] = {
            "hand_resets": 0,
            "authoritative_slots_locked_before_reset": 0,
            "roi_checks": 0,
            "detector_calls": 0,
            "cache_hits": 0,
            "exact_matcher_calls": 0,
            "exact_match_cache_hits": 0,
        }
        self.showdown_overlay_detector = ShowdownOverlayDetector()
        self.table_visual_event_detector = TableVisualEventDetector()
        self.showdown_occurrence_tracker = ShowdownOccurrenceTracker()
        self._showdown_overlay_current: Dict[int, Dict[str, Any]] = {}
        self._showdown_overlay_released_seats: set[int] = set()
        self._card_participants: set[str] = set()
        self._card_folded_players: set[str] = set()
        self._card_all_in_players: set[str] = set()
        self._card_result_seen = False
        self.central_ante_pot_reader = StageAwareCentralROIReader()
        try:
            sitout_threshold = float(os.getenv("SITOUT_TEMPLATE_THRESHOLD", "0.80"))
        except ValueError:
            sitout_threshold = 0.80
        self.sitout_matcher = SitoutTemplateMatcher(
            os.getenv("SITOUT_REFERENCE_DIR", str(DEFAULT_SITOUT_REFERENCE_DIR)),
            threshold=sitout_threshold,
        )
        try:
            sitout_confirm = int(os.getenv("SITOUT_CONFIRM_OBSERVATIONS", "3"))
        except ValueError:
            sitout_confirm = 3
        try:
            sitout_release = int(
                os.getenv("SITOUT_ACTIVE_CONFIRM_OBSERVATIONS", "3")
            )
        except ValueError:
            sitout_release = 3
        self.sitout_consensus = SitoutTemporalConsensus(
            confirmation_observations=sitout_confirm,
            active_confirmation_observations=sitout_release,
            release_confidence=max(0.0, sitout_threshold - 0.15),
        )
        self._hand_number_last_frame_index: Optional[int] = None
        default_manual_path = str(DEFAULT_MANUAL_TABLE_ROI_PATH)
        self.manual_nick_roi_path = manual_nick_roi_path or os.getenv("MANUAL_NICK_ROI_PATH", default_manual_path)
        if enable_manual_nick_roi_override is None:
            raw = os.getenv("ENABLE_MANUAL_NICK_ROI_OVERRIDE", "0").strip().lower()
            self.enable_manual_nick_roi_override = raw in ("1", "true", "yes", "on")
        else:
            self.enable_manual_nick_roi_override = bool(enable_manual_nick_roi_override)
        self.manual_seat_roi_path = manual_seat_roi_path or os.getenv("MANUAL_SEAT_ROI_PATH", default_manual_path)
        if enable_manual_seat_roi_override is None:
            raw = os.getenv("ENABLE_MANUAL_SEAT_ROI_OVERRIDE", "1").strip().lower()
            self.enable_manual_seat_roi_override = raw in ("1", "true", "yes", "on")
        else:
            self.enable_manual_seat_roi_override = bool(enable_manual_seat_roi_override)
        raw_require_manual = os.getenv("REQUIRE_UNIFIED_MANUAL_ROI_1920", "1").strip().lower()
        self.require_unified_manual_roi_1920 = raw_require_manual in ("1", "true", "yes", "on")
        self._manual_roi_runtime_debug: Dict[str, Any] = {}
        self._manual_roi_warning_codes: List[str] = []
        self._manual_nick_roi_applied = False
        self._manual_nick_roi_source_file = ""
        self._manual_global_roi_applied = False
        self._manual_global_roi_source_file = ""
        self._manual_roi_source_file = ""
        self._manual_roi_unified_source_used = False
        self._nick_coarse_chat_event_override = False
        self._cyrillic_re = re.compile(r"[А-Яа-яЁё]")
        raw_profile = os.getenv("ENABLE_NICK_LATENCY_PROFILE", "0").strip().lower()
        self.enable_nick_latency_profile = raw_profile in ("1", "true", "yes", "on")
        self._nick_profile_frame: Optional[Dict[str, Any]] = None
        raw_dbg_nick = os.getenv("SAVE_NICK_DEBUG_RAW_OCR", "0").strip().lower()
        self.save_nick_debug_raw_ocr = raw_dbg_nick in ("1", "true", "yes", "on")
        raw_fast_nick = os.getenv("ENABLE_NICK_FAST_PATH", "1").strip().lower()
        self.enable_nick_fast_path = raw_fast_nick in ("1", "true", "yes", "on")
        raw_nick_route = os.getenv("NICK_ROUTE_MODE", "fast").strip().lower()
        self.nick_route_mode = "legacy" if raw_nick_route == "legacy" else "fast"
        if self.nick_route_mode == "legacy":
            self.enable_nick_fast_path = False

        raw_temporal = os.getenv("ENABLE_NICK_TEMPORAL_CACHE", "1").strip().lower()
        self.enable_nick_temporal_cache = raw_temporal in ("1", "true", "yes", "on")
        if self.nick_route_mode == "legacy":
            self.enable_nick_temporal_cache = False

        raw_unresolved_only = os.getenv("ENABLE_NICK_UNRESOLVED_ONLY_RETRY", "1").strip().lower()
        self.enable_nick_unresolved_only_retry = raw_unresolved_only in ("1", "true", "yes", "on")
        if not self.enable_nick_temporal_cache:
            self.enable_nick_unresolved_only_retry = False

        raw_occlusion_gate = os.getenv("ENABLE_NICK_OCCLUSION_GATE", "1").strip().lower()
        self.enable_nick_occlusion_gate = raw_occlusion_gate in ("1", "true", "yes", "on")
        if not self.enable_nick_temporal_cache:
            self.enable_nick_occlusion_gate = False

        raw_stable_skip = os.getenv("ENABLE_NICK_STABLE_SKIP", "1").strip().lower()
        self.enable_nick_stable_skip = raw_stable_skip in ("1", "true", "yes", "on")
        if not self.enable_nick_temporal_cache:
            self.enable_nick_stable_skip = False

        try:
            self.nick_stable_min_hits = max(1, int(os.getenv("NICK_STABLE_MIN_HITS", "2")))
        except ValueError:
            self.nick_stable_min_hits = 2
        try:
            self.nick_stable_skip_max_interval = max(1, int(os.getenv("NICK_STABLE_SKIP_MAX_INTERVAL", "12")))
        except ValueError:
            self.nick_stable_skip_max_interval = 12
        try:
            self.nick_occlusion_retry_cooldown = max(1, int(os.getenv("NICK_OCCLUSION_RETRY_COOLDOWN", "1")))
        except ValueError:
            self.nick_occlusion_retry_cooldown = 1
        try:
            self.nick_signature_skip_delta = float(os.getenv("NICK_SIGNATURE_SKIP_DELTA", "0.035"))
        except ValueError:
            self.nick_signature_skip_delta = 0.035
        try:
            self.nick_signature_change_delta = float(os.getenv("NICK_SIGNATURE_CHANGE_DELTA", "0.11"))
        except ValueError:
            self.nick_signature_change_delta = 0.11
        try:
            self.nick_stable_min_conf = float(os.getenv("NICK_STABLE_MIN_CONF", "0.45"))
        except ValueError:
            self.nick_stable_min_conf = 0.45
        raw_strict_heavy = os.getenv("ENABLE_NICK_STRICT_HEAVY_GATES", "1").strip().lower()
        self.enable_nick_strict_heavy_gates = raw_strict_heavy in ("1", "true", "yes", "on")
        try:
            self.nick_heavy_strong_candidate_score = float(os.getenv("NICK_HEAVY_STRONG_CANDIDATE_SCORE", "0.66"))
        except ValueError:
            self.nick_heavy_strong_candidate_score = 0.66
        try:
            self.nick_original_source_trigger_score = float(os.getenv("NICK_ORIGINAL_SOURCE_TRIGGER_SCORE", "0.37"))
        except ValueError:
            self.nick_original_source_trigger_score = 0.37
        try:
            self.nick_default_mode_conf_trigger = float(os.getenv("NICK_DEFAULT_MODE_CONF_TRIGGER", "0.62"))
        except ValueError:
            self.nick_default_mode_conf_trigger = 0.62
        raw_text_strict = os.getenv("ENABLE_NICK_TEXT_STRICT_GATES", "0").strip().lower()
        self.enable_nick_text_strict_gates = raw_text_strict in ("1", "true", "yes", "on")
        try:
            self.nick_stable_confirm_max_delta = float(os.getenv("NICK_STABLE_CONFIRM_MAX_DELTA", "0.056"))
        except ValueError:
            self.nick_stable_confirm_max_delta = 0.056
        try:
            self.nick_default_retry_cooldown = max(1, int(os.getenv("NICK_DEFAULT_RETRY_COOLDOWN", "4")))
        except ValueError:
            self.nick_default_retry_cooldown = 4
        try:
            self.nick_default_retry_signal_delta = float(os.getenv("NICK_DEFAULT_RETRY_SIGNAL_DELTA", "0.022"))
        except ValueError:
            self.nick_default_retry_signal_delta = 0.022
        try:
            self.nick_text_retry_cooldown = max(1, int(os.getenv("NICK_TEXT_RETRY_COOLDOWN", "2")))
        except ValueError:
            self.nick_text_retry_cooldown = 2
        try:
            self.nick_text_retry_signal_delta = float(os.getenv("NICK_TEXT_RETRY_SIGNAL_DELTA", "0.012"))
        except ValueError:
            self.nick_text_retry_signal_delta = 0.012
        try:
            self.nick_provisional_promote_hits = max(2, int(os.getenv("NICK_PROVISIONAL_PROMOTE_HITS", "2")))
        except ValueError:
            self.nick_provisional_promote_hits = 2
        try:
            self.nick_provisional_promote_score = float(os.getenv("NICK_PROVISIONAL_PROMOTE_SCORE", "0.58"))
        except ValueError:
            self.nick_provisional_promote_score = 0.58
        try:
            self.nick_no_stable_suppress_cooldown = max(1, int(os.getenv("NICK_NO_STABLE_SUPPRESS_COOLDOWN", "2")))
        except ValueError:
            self.nick_no_stable_suppress_cooldown = 2
        try:
            self.nick_no_stable_suppress_signal_delta = float(os.getenv("NICK_NO_STABLE_SUPPRESS_SIGNAL_DELTA", "0.010"))
        except ValueError:
            self.nick_no_stable_suppress_signal_delta = 0.010
        try:
            self.nick_no_stable_suppress_min_repeats = max(2, int(os.getenv("NICK_NO_STABLE_SUPPRESS_MIN_REPEATS", "2")))
        except ValueError:
            self.nick_no_stable_suppress_min_repeats = 2
        try:
            self.nick_default_seat_suppress_min_calls = max(3, int(os.getenv("NICK_DEFAULT_SEAT_SUPPRESS_MIN_CALLS", "6")))
        except ValueError:
            self.nick_default_seat_suppress_min_calls = 6
        try:
            self.nick_default_seat_suppress_max_winrate = float(os.getenv("NICK_DEFAULT_SEAT_SUPPRESS_MAX_WINRATE", "0.05"))
        except ValueError:
            self.nick_default_seat_suppress_max_winrate = 0.05
        try:
            self.nick_default_seat_suppress_min_score = float(os.getenv("NICK_DEFAULT_SEAT_SUPPRESS_MIN_SCORE", "0.45"))
        except ValueError:
            self.nick_default_seat_suppress_min_score = 0.45
        try:
            self.nick_overlay_release_delta = float(os.getenv("NICK_OVERLAY_RELEASE_DELTA", "0.030"))
        except ValueError:
            self.nick_overlay_release_delta = 0.030
        try:
            self.nick_overlay_extra_cooldown_max = max(0, int(os.getenv("NICK_OVERLAY_EXTRA_COOLDOWN_MAX", "3")))
        except ValueError:
            self.nick_overlay_extra_cooldown_max = 3
        try:
            self.nick_overlay_streak_step = max(1, int(os.getenv("NICK_OVERLAY_STREAK_STEP", "2")))
        except ValueError:
            self.nick_overlay_streak_step = 2
        try:
            self.nick_overlay_seat1_bonus = max(0, int(os.getenv("NICK_OVERLAY_SEAT1_BONUS", "1")))
        except ValueError:
            self.nick_overlay_seat1_bonus = 1
        try:
            self.nick_cyrillic_overlay_retry_cooldown = max(1, int(os.getenv("NICK_CYRILLIC_OVERLAY_RETRY_COOLDOWN", "5")))
        except ValueError:
            self.nick_cyrillic_overlay_retry_cooldown = 5
        try:
            self.nick_cyrillic_overlay_retry_extra = max(0, int(os.getenv("NICK_CYRILLIC_OVERLAY_RETRY_EXTRA", "3")))
        except ValueError:
            self.nick_cyrillic_overlay_retry_extra = 3
        raw_transition_patch = os.getenv("ENABLE_NICK_TRANSITION_PATCH", "1").strip().lower()
        self.enable_nick_transition_patch = raw_transition_patch in ("1", "true", "yes", "on")
        if not self.enable_nick_temporal_cache:
            self.enable_nick_transition_patch = False
        try:
            self.nick_transition_recent_window = max(1, int(os.getenv("NICK_TRANSITION_RECENT_WINDOW", "3")))
        except ValueError:
            self.nick_transition_recent_window = 3
        try:
            self.nick_transition_candidate_max_age = max(1, int(os.getenv("NICK_TRANSITION_CANDIDATE_MAX_AGE", "4")))
        except ValueError:
            self.nick_transition_candidate_max_age = 4
        try:
            self.nick_transition_candidate_min_score = float(os.getenv("NICK_TRANSITION_CANDIDATE_MIN_SCORE", "0.44"))
        except ValueError:
            self.nick_transition_candidate_min_score = 0.44
        try:
            self.nick_transition_reuse_signal_delta = float(os.getenv("NICK_TRANSITION_REUSE_SIGNAL_DELTA", "0.060"))
        except ValueError:
            self.nick_transition_reuse_signal_delta = 0.060
        try:
            self.nick_transition_reuse_retry_cooldown = max(1, int(os.getenv("NICK_TRANSITION_REUSE_RETRY_COOLDOWN", "2")))
        except ValueError:
            self.nick_transition_reuse_retry_cooldown = 2
        try:
            self.nick_transition_priority_repeats = max(1, int(os.getenv("NICK_TRANSITION_PRIORITY_REPEATS", "1")))
        except ValueError:
            self.nick_transition_priority_repeats = 1
        try:
            self.nick_transition_other_repeats = max(1, int(os.getenv("NICK_TRANSITION_OTHER_REPEATS", "2")))
        except ValueError:
            self.nick_transition_other_repeats = 2
        try:
            self.nick_transition_early_promote_score = float(os.getenv("NICK_TRANSITION_EARLY_PROMOTE_SCORE", "0.50"))
        except ValueError:
            self.nick_transition_early_promote_score = 0.50
        try:
            self.nick_transition_early_promote_conf = float(os.getenv("NICK_TRANSITION_EARLY_PROMOTE_CONF", "0.35"))
        except ValueError:
            self.nick_transition_early_promote_conf = 0.35
        raw_transition_seats = os.getenv("NICK_TRANSITION_PRIORITY_SEATS", "1,4,6,7").strip()
        self.nick_transition_priority_seats: set[int] = set()
        if raw_transition_seats:
            for token in re.split(r"[,\s;]+", raw_transition_seats):
                val = token.strip()
                if not val:
                    continue
                try:
                    seat_no = int(val)
                except ValueError:
                    continue
                if seat_no > 0:
                    self.nick_transition_priority_seats.add(seat_no)
        raw_coarse_scan = os.getenv("ENABLE_NICK_TRANSITION_COARSE_SCAN", "1").strip().lower()
        self.enable_nick_transition_coarse_scan = raw_coarse_scan in ("1", "true", "yes", "on")
        if not self.enable_nick_transition_patch:
            self.enable_nick_transition_coarse_scan = False
        try:
            self.nick_transition_event_window = max(0, int(os.getenv("NICK_TRANSITION_EVENT_WINDOW", "2")))
        except ValueError:
            self.nick_transition_event_window = 2
        try:
            self.nick_coarse_name_delta = float(os.getenv("NICK_COARSE_NAME_DELTA", "0.018"))
        except ValueError:
            self.nick_coarse_name_delta = 0.018
        try:
            self.nick_coarse_stack_delta = float(os.getenv("NICK_COARSE_STACK_DELTA", "0.020"))
        except ValueError:
            self.nick_coarse_stack_delta = 0.020
        try:
            self.nick_coarse_action_delta = float(os.getenv("NICK_COARSE_ACTION_DELTA", "0.024"))
        except ValueError:
            self.nick_coarse_action_delta = 0.024
        try:
            self.action_bet_sizing_change_delta = float(
                os.getenv("ACTION_BET_SIZING_CHANGE_DELTA", "0.014")
            )
        except ValueError:
            self.action_bet_sizing_change_delta = 0.014
        try:
            self.nick_coarse_board_delta = float(os.getenv("NICK_COARSE_BOARD_DELTA", "0.018"))
        except ValueError:
            self.nick_coarse_board_delta = 0.018
        try:
            self.nick_coarse_stage_delta = float(os.getenv("NICK_COARSE_STAGE_DELTA", "0.010"))
        except ValueError:
            self.nick_coarse_stage_delta = 0.010
        try:
            self.nick_coarse_pot_delta = float(os.getenv("NICK_COARSE_POT_DELTA", "0.016"))
        except ValueError:
            self.nick_coarse_pot_delta = 0.016
        try:
            self.nick_history_max_age = max(1, int(os.getenv("NICK_HISTORY_MAX_AGE", "150")))
        except ValueError:
            self.nick_history_max_age = 150
        try:
            self.nick_history_min_score = float(os.getenv("NICK_HISTORY_MIN_SCORE", "0.38"))
        except ValueError:
            self.nick_history_min_score = 0.38
        try:
            self.nick_history_reuse_signal_delta = float(os.getenv("NICK_HISTORY_REUSE_SIGNAL_DELTA", "0.085"))
        except ValueError:
            self.nick_history_reuse_signal_delta = 0.085
        try:
            self.nick_history_cold_start_window = max(0, int(os.getenv("NICK_HISTORY_COLD_START_WINDOW", "2")))
        except ValueError:
            self.nick_history_cold_start_window = 2

        raw_stack_read_on_change = os.getenv("ENABLE_STACK_READ_ON_CHANGE", "1").strip().lower()
        self.enable_stack_read_on_change = raw_stack_read_on_change in ("1", "true", "yes", "on")
        try:
            self.stack_change_delta = float(os.getenv("STACK_CHANGE_DELTA", "0.024"))
        except ValueError:
            self.stack_change_delta = 0.024
        try:
            self.stack_force_interval = max(1, int(os.getenv("STACK_FORCE_INTERVAL", "14")))
        except ValueError:
            self.stack_force_interval = 14
        try:
            self.stack_active_recheck_interval = max(1, int(os.getenv("STACK_ACTIVE_RECHECK_INTERVAL", "4")))
        except ValueError:
            self.stack_active_recheck_interval = 4
        raw_stack_transition_patch = os.getenv("ENABLE_STACK_TRANSITION_PATCH", "1").strip().lower()
        self.enable_stack_transition_patch = raw_stack_transition_patch in ("1", "true", "yes", "on")
        try:
            self.stack_transition_recent_window = max(1, int(os.getenv("STACK_TRANSITION_RECENT_WINDOW", "3")))
        except ValueError:
            self.stack_transition_recent_window = 3
        try:
            self.stack_transition_candidate_max_age = max(1, int(os.getenv("STACK_TRANSITION_CANDIDATE_MAX_AGE", "4")))
        except ValueError:
            self.stack_transition_candidate_max_age = 4
        try:
            self.stack_transition_candidate_min_score = float(os.getenv("STACK_TRANSITION_CANDIDATE_MIN_SCORE", "0.38"))
        except ValueError:
            self.stack_transition_candidate_min_score = 0.38
        try:
            self.stack_transition_reuse_signal_delta = float(os.getenv("STACK_TRANSITION_REUSE_SIGNAL_DELTA", "0.085"))
        except ValueError:
            self.stack_transition_reuse_signal_delta = 0.085
        try:
            self.stack_transition_min_repeats = max(1, int(os.getenv("STACK_TRANSITION_MIN_REPEATS", "2")))
        except ValueError:
            self.stack_transition_min_repeats = 2
        try:
            self.stack_transition_early_promote_conf = float(os.getenv("STACK_TRANSITION_EARLY_PROMOTE_CONF", "0.40"))
        except ValueError:
            self.stack_transition_early_promote_conf = 0.40
        try:
            self.stack_stable_min_hits = max(1, int(os.getenv("STACK_STABLE_MIN_HITS", "2")))
        except ValueError:
            self.stack_stable_min_hits = 2
        try:
            self.stack_stable_min_conf = float(os.getenv("STACK_STABLE_MIN_CONF", "0.45"))
        except ValueError:
            self.stack_stable_min_conf = 0.45
        try:
            self.stack_history_max_age = max(1, int(os.getenv("STACK_HISTORY_MAX_AGE", "120")))
        except ValueError:
            self.stack_history_max_age = 120
        try:
            self.stack_history_min_score = float(os.getenv("STACK_HISTORY_MIN_SCORE", "0.34"))
        except ValueError:
            self.stack_history_min_score = 0.34
        try:
            self.stack_history_reuse_signal_delta = float(os.getenv("STACK_HISTORY_REUSE_SIGNAL_DELTA", "0.120"))
        except ValueError:
            self.stack_history_reuse_signal_delta = 0.120
        try:
            self.stack_history_cold_start_window = max(0, int(os.getenv("STACK_HISTORY_COLD_START_WINDOW", "2")))
        except ValueError:
            self.stack_history_cold_start_window = 2
        try:
            self.stack_plausibility_min = max(1, int(os.getenv("STACK_PLAUSIBILITY_MIN", "1")))
        except ValueError:
            self.stack_plausibility_min = 1
        try:
            self.stack_plausibility_max = max(self.stack_plausibility_min + 1, int(os.getenv("STACK_PLAUSIBILITY_MAX", "20000000")))
        except ValueError:
            self.stack_plausibility_max = 20000000
        try:
            self.stack_plausibility_max_ratio = float(os.getenv("STACK_PLAUSIBILITY_MAX_RATIO", "3.50"))
        except ValueError:
            self.stack_plausibility_max_ratio = 3.50
        try:
            self.stack_plausibility_max_abs_jump = max(50, int(os.getenv("STACK_PLAUSIBILITY_MAX_ABS_JUMP", "80000")))
        except ValueError:
            self.stack_plausibility_max_abs_jump = 80000
        try:
            self.stack_overlay_retry_cooldown = max(1, int(os.getenv("STACK_OVERLAY_RETRY_COOLDOWN", "1")))
        except ValueError:
            self.stack_overlay_retry_cooldown = 1
        try:
            self.stack_overlay_release_delta = float(os.getenv("STACK_OVERLAY_RELEASE_DELTA", "0.030"))
        except ValueError:
            self.stack_overlay_release_delta = 0.030
        try:
            self.stack_overlay_extra_cooldown_max = max(0, int(os.getenv("STACK_OVERLAY_EXTRA_COOLDOWN_MAX", "2")))
        except ValueError:
            self.stack_overlay_extra_cooldown_max = 2
        try:
            self.stack_overlay_streak_step = max(1, int(os.getenv("STACK_OVERLAY_STREAK_STEP", "2")))
        except ValueError:
            self.stack_overlay_streak_step = 2
        try:
            self.stack_cyrillic_overlay_retry_cooldown = max(1, int(os.getenv("STACK_CYRILLIC_OVERLAY_RETRY_COOLDOWN", "5")))
        except ValueError:
            self.stack_cyrillic_overlay_retry_cooldown = 5
        try:
            self.stack_cyrillic_overlay_retry_extra = max(0, int(os.getenv("STACK_CYRILLIC_OVERLAY_RETRY_EXTRA", "3")))
        except ValueError:
            self.stack_cyrillic_overlay_retry_extra = 3
        try:
            self.stack_smoothing_window = max(2, int(os.getenv("STACK_TEMPORAL_SMOOTHING_WINDOW", "3")))
        except ValueError:
            self.stack_smoothing_window = 3
        try:
            self.stack_smoothing_min_votes = max(2, int(os.getenv("STACK_TEMPORAL_SMOOTHING_MIN_VOTES", "2")))
        except ValueError:
            self.stack_smoothing_min_votes = 2
        try:
            self.stack_manual_recovery_y_shift = max(4, int(os.getenv("STACK_MANUAL_RECOVERY_Y_SHIFT", "16")))
        except ValueError:
            self.stack_manual_recovery_y_shift = 16
        try:
            self.stack_manual_recovery_max_tries = max(0, int(os.getenv("STACK_MANUAL_RECOVERY_MAX_TRIES", "2")))
        except ValueError:
            self.stack_manual_recovery_max_tries = 2

        raw_action_read_on_change = os.getenv("ENABLE_ACTION_READ_ON_CHANGE", "1").strip().lower()
        self.enable_action_read_on_change = raw_action_read_on_change in ("1", "true", "yes", "on")
        try:
            self.action_change_delta = float(os.getenv("ACTION_CHANGE_DELTA", "0.028"))
        except ValueError:
            self.action_change_delta = 0.028
        try:
            self.action_force_interval = max(1, int(os.getenv("ACTION_FORCE_INTERVAL", "8")))
        except ValueError:
            self.action_force_interval = 8
        try:
            self.action_overlay_refresh_cooldown = max(1, int(os.getenv("ACTION_OVERLAY_REFRESH_COOLDOWN", "2")))
        except ValueError:
            self.action_overlay_refresh_cooldown = 2

        raw_chat_read_on_change = os.getenv("ENABLE_CHAT_READ_ON_CHANGE", "1").strip().lower()
        self.enable_chat_read_on_change = raw_chat_read_on_change in ("1", "true", "yes", "on")
        try:
            self.chat_change_delta = float(os.getenv("CHAT_CHANGE_DELTA_CLASSIC", "0.014"))
        except ValueError:
            self.chat_change_delta = 0.014
        try:
            self.chat_force_interval = max(1, int(os.getenv("CHAT_FORCE_INTERVAL_CLASSIC", "3")))
        except ValueError:
            self.chat_force_interval = 3
        try:
            self.chat_cold_start_frames = max(0, int(os.getenv("CHAT_COLD_START_FRAMES", "2")))
        except ValueError:
            self.chat_cold_start_frames = 2
        try:
            self.chat_transition_window = max(0, int(os.getenv("CHAT_TRANSITION_WINDOW", "2")))
        except ValueError:
            self.chat_transition_window = 2
        try:
            self.chat_targeted_retry_cooldown = max(0, int(os.getenv("CHAT_TARGETED_RETRY_COOLDOWN", "2")))
        except ValueError:
            self.chat_targeted_retry_cooldown = 2
        raw_chat_seg_exp = os.getenv("ENABLE_CHAT_SEGMENTATION_EXPERIMENT", "0").strip().lower()
        self.chat_segmentation_experiment = raw_chat_seg_exp in ("1", "true", "yes", "on")
        raw_chat_blocks_mode = os.getenv("ENABLE_CHAT_BLOCK_RECONSTRUCTION", "1").strip().lower()
        self.enable_chat_block_reconstruction = raw_chat_blocks_mode in ("1", "true", "yes", "on")
        self.chat_blocks_config_path = (
            str(os.getenv("CHAT_BLOCKS_CONFIG_PATH", str(DEFAULT_CHAT_BLOCKS_CONFIG_PATH)) or "").strip()
            or str(DEFAULT_CHAT_BLOCKS_CONFIG_PATH)
        )
        try:
            self.chat_block_stable_match_threshold = float(os.getenv("CHAT_BLOCK_STABLE_MATCH_THRESHOLD", "0.94"))
        except ValueError:
            self.chat_block_stable_match_threshold = 0.94
        try:
            self.chat_recon_message_match_threshold = float(os.getenv("CHAT_RECON_MESSAGE_MATCH_THRESHOLD", "0.97"))
        except ValueError:
            self.chat_recon_message_match_threshold = 0.97
        try:
            self.chat_block_min_bottom_scan_blocks = max(1, int(os.getenv("CHAT_BLOCK_MIN_BOTTOM_SCAN_BLOCKS", "3")))
        except ValueError:
            self.chat_block_min_bottom_scan_blocks = 3
        self._chat_block_reconstructor = ChatBlockReconstructor(
            stable_match_threshold=self.chat_block_stable_match_threshold,
            message_match_threshold=self.chat_recon_message_match_threshold,
            min_bottom_scan_blocks=self.chat_block_min_bottom_scan_blocks,
        )
        self._chat_blocks_runtime_config = self._load_chat_blocks_runtime_config(self.chat_blocks_config_path)
        self.nick_seat_allowlist: Optional[set[int]] = None
        raw_seat_allowlist = os.getenv("NICK_SEAT_ALLOWLIST", "").strip()
        if raw_seat_allowlist:
            parsed: set[int] = set()
            for token in re.split(r"[,\s;]+", raw_seat_allowlist):
                val = token.strip()
                if not val:
                    continue
                try:
                    seat_no = int(val)
                except ValueError:
                    continue
                if seat_no > 0:
                    parsed.add(seat_no)
            if parsed:
                self.nick_seat_allowlist = parsed

        self._nick_state_by_seat: Dict[int, Dict[str, Any]] = {}
        self._nick_history_by_seat: Dict[int, Dict[str, Any]] = {}
        self._nick_unresolved_seats: set[int] = set()
        self._nick_last_frame_index: Optional[int] = None
        self._nick_coarse_prev_by_seat: Dict[int, Dict[str, Optional[np.ndarray]]] = {}
        self._nick_coarse_prev_global: Dict[str, Optional[np.ndarray]] = {}
        self._nick_coarse_event_until_frame: int = -1
        self._nick_coarse_frame: Dict[str, Any] = {}
        self._stack_state_by_seat: Dict[int, Dict[str, Any]] = {}
        self._stack_history_by_seat: Dict[int, Dict[str, Any]] = {}
        self._action_state_by_seat: Dict[int, Dict[str, Any]] = {}
        self._manual_stack_roi_seats: set[int] = set()
        self._manual_stack_roi_active: bool = False
        self._manual_stack_fallback_zone_by_seat: Dict[int, ROIZone] = {}
        self._manual_seat_roi_applied: bool = False
        self._manual_seat_roi_source_file: str = ""
        self._manual_chat_roi_applied: bool = False
        self._manual_chat_roi_source_file: str = ""
        self._manual_chat_roi_source_key: str = ""
        self._manual_chat_roi_source_scope: str = ""
        self._chat_roi_runtime_debug: Dict[str, Any] = {}
        self._chat_state: Dict[str, Any] = {
            "last_signature": None,
            "last_frame": -1,
            "chat_raw": None,
            "chat_normalized": None,
            "chat_line_list": [],
            "chat_new_lines": [],
            "chat_first_seen_lines": [],
            "chat_duplicate_lines": [],
            "chat_disappeared_lines": [],
            "chat_reconstruction_lines": [],
            "chat_reconstruction_new_lines": [],
            "chat_reconstruction_scan_mode": None,
            "chat_reconstruction_scanned_blocks": [],
            "chat_reconstruction_changed_blocks": [],
            "chat_reconstruction_scan_stop_block": None,
            "chat_reconstruction_debug": {},
            "chat_noise_lines": [],
            "chat_unmatched_lines": [],
            "chat_unmatched_details": [],
            "chat_pattern_stats": {},
            "chat_events": [],
            "chat_examples": {},
            "hand_id": None,
            "players_from_chat": None,
            "known_nicks_map": {},
            "forced_bet_signatures": [],
            "forced_bet_rescued_types": [],
            "forced_bet_rescue_ante_seen_total": 0,
            "transition_until_frame": -1,
            "last_targeted_retry_frame": -1,
        }
        state_mode = StateAwareMode.parse(os.getenv("STATE_AWARE_MODE", "gated"))
        try:
            state_unchanged_mean = float(os.getenv("STATE_AWARE_UNCHANGED_MEAN_DELTA", "0.004"))
        except ValueError:
            state_unchanged_mean = 0.004
        try:
            state_changed_mean = float(os.getenv("STATE_AWARE_CHANGED_MEAN_DELTA", "0.014"))
        except ValueError:
            state_changed_mean = 0.014
        try:
            state_unchanged_ratio = float(os.getenv("STATE_AWARE_UNCHANGED_PIXEL_RATIO", "0.002"))
        except ValueError:
            state_unchanged_ratio = 0.002
        try:
            state_changed_ratio = float(os.getenv("STATE_AWARE_CHANGED_PIXEL_RATIO", "0.050"))
        except ValueError:
            state_changed_ratio = 0.050
        self.state_aware = StateAwareParserCache(
            mode=state_mode,
            unchanged_mean_delta=state_unchanged_mean,
            changed_mean_delta=state_changed_mean,
            unchanged_pixel_ratio=state_unchanged_ratio,
            changed_pixel_ratio=state_changed_ratio,
        )
        self.enable_nick_session_identity_reuse = os.getenv(
            "ENABLE_NICK_SESSION_IDENTITY_REUSE",
            "1",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.state_aware.nick_identity_production_enabled = bool(
            self.enable_nick_session_identity_reuse
            and self.state_aware.gating_enabled
        )
        self.enable_state_aware_stack_gating = os.getenv(
            "ENABLE_STATE_AWARE_STACK_GATING",
            "0",
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._state_hand_changed_this_frame = False
        self._state_chat_decision: Optional[ROIChangeDecision] = None

    def get_vision_stats(self) -> Dict[str, Any]:
        return self.vision_pipeline.get_stats()

    def get_ocr_performance_stats(self) -> Dict[str, Any]:
        getter = getattr(self.ocr_engine, "get_performance_stats", None)
        return dict(getter() or {}) if callable(getter) else {}

    def get_state_aware_stats(self) -> Dict[str, Any]:
        stats = self.state_aware.stats()
        card_stats = dict(self._visual_card_lifetime_stats)
        for key, value in self.visual_card_state.presence_stats.items():
            card_stats[key] = int(card_stats.get(key, 0)) + int(value)
        card_stats["authoritative_slots_current"] = len(self.visual_card_state.locked_slots)
        card_stats["api_calls"] = 0
        card_stats["method"] = "local_pokerdom_assets_and_temporal_consensus"
        stats["visual_cards"] = card_stats
        stats["gating_policy"] = {
            "chat_blocks": bool(self.enable_chat_block_reconstruction),
            "chat_full_frame": not bool(self.enable_chat_block_reconstruction),
            "forced_blind_rescue": "resolved_once",
            "nick": (
                "session_identity_reuse"
                if self.state_aware.nick_identity_production_enabled
                else "existing_temporal_policy_plus_shadow_identity"
            ),
            "stack": bool(self.enable_state_aware_stack_gating),
            "table_context": True,
            "fold_terminal": "trusted_production_boundary_only",
            "shadow_hand_epoch_resets_cache": False,
        }
        return stats

    def _reset_visual_card_state(self) -> None:
        self._visual_card_lifetime_stats["hand_resets"] += 1
        self._visual_card_lifetime_stats["authoritative_slots_locked_before_reset"] += len(
            self.visual_card_state.locked_slots
        )
        for key, value in self.visual_card_state.presence_stats.items():
            self._visual_card_lifetime_stats[key] = int(
                self._visual_card_lifetime_stats.get(key, 0)
            ) + int(value)
        self.visual_card_state.reset()

    def _ocr_read(self, image_region: np.ndarray, *, mode: str = "default", entity: str = "unknown") -> Any:
        """Call OCR with opt-in diagnostic context while preserving fake-engine compatibility."""

        set_context = getattr(self.ocr_engine, "set_profile_context", None)
        clear_context = getattr(self.ocr_engine, "clear_profile_context", None)
        if callable(set_context):
            set_context(entity=entity, frame_index=self._current_frame_index)
        self.state_aware.record_actual_read(entity)
        try:
            return self.ocr_engine.read_text(image_region, mode=mode)
        finally:
            if callable(clear_context):
                clear_context()

    def _new_nick_profile_frame(self) -> Dict[str, Any]:
        return {
            "seats_total": 0,
            "seats_with_name_crop": 0,
            "quality_counts": {},
            "quality_gate_skips": 0,
            "ocr_calls_text": 0,
            "ocr_calls_default": 0,
            "ocr_calls_by_source": {
                "remap": {"text": 0, "default": 0},
                "original": {"text": 0, "default": 0},
            },
            "sources_tried": 0,
            "early_exit_accepts": 0,
            "preprocess_ms": 0.0,
            "ocr_ms": 0.0,
            "postfilter_ms": 0.0,
            "nick_total_ms": 0.0,
            "default_mode_used": 0,
            "accepted_count": 0,
            "seat_cost_ms": defaultdict(float),
            "seats_reused_from_cache": 0,
            "seats_skipped_stable_cache": 0,
            "seats_skipped_unresolved_only": 0,
            "seats_skipped_occlusion": 0,
            "unresolved_seats_prev": 0,
            "unresolved_seats_curr": 0,
            "cache_resets": 0,
            "heavy_branch_calls": {
                "default_mode": 0,
                "original_source": 0,
            },
            "heavy_branch_ms": {
                "default_mode": 0.0,
                "original_source": 0.0,
            },
            "route_usefulness": {
                "default_mode": {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0},
                "original_source": {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0},
                "text_mode": {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0, "repeated_confirmation_count": 0},
            },
            "ocr_calls_saved_estimate": {
                "stable_cache": 0,
                "stable_confirm": 0,
                "unresolved_only": 0,
                "occlusion_skip": 0,
                "text_retry_skip": 0,
                "no_stable_retry_suppressed": 0,
                "session_identity": 0,
            },
            "text_call_conditions": {},
            "default_call_conditions": {},
            "text_calls_by_seat": {},
            "seat_status_counts": {},
            "stable_promotion_attempts": 0,
            "stable_promotion_success": 0,
            "stable_promotion_block_reasons": {},
            "no_stable_retry_suppressed_count": 0,
            "repeated_same_candidate_count": 0,
            "repeated_same_candidate_promoted_count": 0,
            "overlay_block_detected_count": 0,
            "overlay_retry_deferred_count": 0,
            "false_all_caps_filtered_count": 0,
            "noisy_candidate_filtered_count": 0,
            "normalization_changed_candidate_count": 0,
            "early_stable_promoted_count": 0,
            "early_stable_promoted_by_seat": {},
            "transition_candidate_reuse_count": 0,
            "historical_candidate_reuse_count": 0,
            "historical_candidate_reuse_by_seat": {},
            "transition_nick_missing_count": 0,
            "nick_missing_by_seat": {},
            "transition_rows": [],
            "coarse_scan_frames_count": 0,
            "coarse_scan_transition_frames_count": 0,
            "coarse_scan_change_detected_count": 0,
            "coarse_scan_event_active_count": 0,
            "coarse_scan_heavy_skipped_count": 0,
            "idle_light_mode_frames_count": 0,
            "idle_wake_by_chat_count": 0,
            "idle_wake_by_timer_count": 0,
            "idle_wake_by_roi_count": 0,
            "manual_roi_warning_count": 0,
            "stack_ocr_attempts": 0,
            "stack_ocr_attempts_by_seat": {},
            "stack_ocr_success": 0,
            "stack_ocr_reused_cache": 0,
            "stack_ocr_skipped_read_on_change": 0,
            "stack_ocr_success_by_seat": {},
            "stack_cache_reuse_count": 0,
            "stack_cache_reuse_by_seat": {},
            "stack_history_reuse_count": 0,
            "stack_history_reuse_by_seat": {},
            "stack_smoothing_recovery_count": 0,
            "stack_overlay_filtered_count": 0,
            "stack_overlay_filtered_by_seat": {},
            "stack_transition_missing_count": 0,
            "stack_transition_missing_by_seat": {},
            "stack_missing_by_seat": {},
            "stack_missing_reason_counts": {},
            "stack_normalization_filtered_count": 0,
            "stack_plausibility_filtered_count": 0,
            "stack_jump_filtered_count": 0,
            "stack_no_retry_missing_count": 0,
            "stack_ocr_garbage_count": 0,
            "stack_good_candidate_filtered_count": 0,
            "stack_manual_recovery_attempts": 0,
            "stack_manual_recovery_success": 0,
            "stack_manual_recovery_success_by_seat": {},
            "stack_transition_rows": [],
            "stack_promoted_count": 0,
            "stack_promoted_by_seat": {},
            "sizing_roi_cheap_checks": 0,
            "sizing_ocr_calls": 0,
            "sizing_ocr_success": 0,
            "sizing_ocr_calls_by_seat": {},
            "sizing_ocr_success_by_seat": {},
            "action_ocr_attempts": 0,
            "action_ocr_success": 0,
            "action_ocr_reused_cache": 0,
            "action_ocr_skipped_read_on_change": 0,
            "action_ocr_success_by_seat": {},
            "chat_ocr_attempts": 0,
            "chat_ocr_success": 0,
            "chat_ocr_reused_cache": 0,
            "chat_ocr_skipped_read_on_change": 0,
            "chat_read_on_change_skipped_count": 0,
            "chat_cache_reuse_count": 0,
            "chat_ocr_ms": 0.0,
            "chat_normalization_ms": 0.0,
            "chat_line_diffing_ms": 0.0,
            "chat_pattern_matching_ms": 0.0,
            "chat_extraction_ms": 0.0,
            "chat_processing_total_ms": 0.0,
            "chat_new_lines_count": 0,
            "chat_first_seen_lines_count": 0,
            "chat_duplicate_lines_skipped_count": 0,
            "chat_parse_cache_reuse_count": 0,
            "chat_pattern_matched_count": 0,
            "chat_pattern_unmatched_count": 0,
            "chat_nick_matched_known_count": 0,
            "chat_nick_unresolved_count": 0,
            "chat_amount_extracted_count": 0,
            "chat_street_extracted_count": 0,
            "chat_roster_event_count": 0,
            "chat_win_event_count": 0,
            "chat_targeted_retry_attempts": 0,
            "chat_targeted_retry_success": 0,
            "chat_roi_source_file": "",
            "chat_roi_source_key": "",
            "chat_roi_source_scope": "",
            "chat_roi_coordinates": None,
            "chat_roi_crop_size": None,
            "chat_roi_warning_codes": [],
            "matched_by_pattern_name": {},
            "chat_unmatched_reason_counts": {},
            "chat_unmatched_line_counter": {},
            "chat_unmatched_line_samples": {},
            "chat_examples_matched": [],
            "chat_examples_unmatched": [],
            "chat_examples_unmatched_detailed": [],
            "chat_examples_normalized_vs_raw": [],
            "chat_examples_unresolved_nick": [],
            "chat_examples_nick_matched_known": [],
            "chat_examples_bad_ocr": [],
        }

    def _nick_profile_enabled(self) -> bool:
        return self.enable_nick_latency_profile and self._nick_profile_frame is not None

    def _nick_profile_finalize(self) -> Dict[str, Any]:
        prof = self._nick_profile_frame or {}
        seat_cost_raw = prof.get("seat_cost_ms", {})
        seat_cost = {str(k): round(float(v), 3) for k, v in dict(seat_cost_raw).items()}
        out = dict(prof)
        out["seat_cost_ms"] = seat_cost
        out["preprocess_ms"] = round(float(out.get("preprocess_ms", 0.0)), 3)
        out["ocr_ms"] = round(float(out.get("ocr_ms", 0.0)), 3)
        out["postfilter_ms"] = round(float(out.get("postfilter_ms", 0.0)), 3)
        out["nick_total_ms"] = round(float(out.get("nick_total_ms", 0.0)), 3)
        heavy_ms = out.get("heavy_branch_ms", {}) or {}
        out["heavy_branch_ms"] = {
            "default_mode": round(float(heavy_ms.get("default_mode", 0.0)), 3),
            "original_source": round(float(heavy_ms.get("original_source", 0.0)), 3),
        }
        route_use = out.get("route_usefulness", {}) or {}
        ru_out: Dict[str, Dict[str, Any]] = {}
        for name in ("default_mode", "original_source", "text_mode"):
            slot = route_use.get(name, {}) or {}
            calls = int(slot.get("calls", 0) or 0)
            wins = int(slot.get("winning_candidate_count", 0) or 0)
            ru_out[name] = {
                "calls": calls,
                "total_ms": round(float(slot.get("total_ms", 0.0) or 0.0), 3),
                "winning_candidate_count": wins,
                "useless_call_count": max(0, calls - wins),
                "repeated_confirmation_count": int(slot.get("repeated_confirmation_count", 0) or 0),
            }
        out["route_usefulness"] = ru_out
        out["text_call_conditions"] = dict(out.get("text_call_conditions", {}) or {})
        out["default_call_conditions"] = dict(out.get("default_call_conditions", {}) or {})
        out["text_calls_by_seat"] = dict(out.get("text_calls_by_seat", {}) or {})
        out["seat_status_counts"] = dict(out.get("seat_status_counts", {}) or {})
        out["stable_promotion_attempts"] = int(out.get("stable_promotion_attempts", 0) or 0)
        out["stable_promotion_success"] = int(out.get("stable_promotion_success", 0) or 0)
        out["stable_promotion_block_reasons"] = dict(out.get("stable_promotion_block_reasons", {}) or {})
        out["no_stable_retry_suppressed_count"] = int(out.get("no_stable_retry_suppressed_count", 0) or 0)
        out["repeated_same_candidate_count"] = int(out.get("repeated_same_candidate_count", 0) or 0)
        out["repeated_same_candidate_promoted_count"] = int(out.get("repeated_same_candidate_promoted_count", 0) or 0)
        out["overlay_block_detected_count"] = int(out.get("overlay_block_detected_count", 0) or 0)
        out["overlay_retry_deferred_count"] = int(out.get("overlay_retry_deferred_count", 0) or 0)
        out["false_all_caps_filtered_count"] = int(out.get("false_all_caps_filtered_count", 0) or 0)
        out["noisy_candidate_filtered_count"] = int(out.get("noisy_candidate_filtered_count", 0) or 0)
        out["normalization_changed_candidate_count"] = int(out.get("normalization_changed_candidate_count", 0) or 0)
        out["early_stable_promoted_count"] = int(out.get("early_stable_promoted_count", 0) or 0)
        out["early_stable_promoted_by_seat"] = dict(out.get("early_stable_promoted_by_seat", {}) or {})
        out["transition_candidate_reuse_count"] = int(out.get("transition_candidate_reuse_count", 0) or 0)
        out["historical_candidate_reuse_count"] = int(out.get("historical_candidate_reuse_count", 0) or 0)
        out["historical_candidate_reuse_by_seat"] = dict(out.get("historical_candidate_reuse_by_seat", {}) or {})
        out["transition_nick_missing_count"] = int(out.get("transition_nick_missing_count", 0) or 0)
        out["nick_missing_by_seat"] = dict(out.get("nick_missing_by_seat", {}) or {})
        out["transition_rows"] = list(out.get("transition_rows", []) or [])
        out["coarse_scan_frames_count"] = int(out.get("coarse_scan_frames_count", 0) or 0)
        out["coarse_scan_transition_frames_count"] = int(out.get("coarse_scan_transition_frames_count", 0) or 0)
        out["coarse_scan_change_detected_count"] = int(out.get("coarse_scan_change_detected_count", 0) or 0)
        out["coarse_scan_event_active_count"] = int(out.get("coarse_scan_event_active_count", 0) or 0)
        out["coarse_scan_heavy_skipped_count"] = int(out.get("coarse_scan_heavy_skipped_count", 0) or 0)
        out["idle_light_mode_frames_count"] = int(out.get("idle_light_mode_frames_count", 0) or 0)
        out["idle_wake_by_chat_count"] = int(out.get("idle_wake_by_chat_count", 0) or 0)
        out["idle_wake_by_timer_count"] = int(out.get("idle_wake_by_timer_count", 0) or 0)
        out["idle_wake_by_roi_count"] = int(out.get("idle_wake_by_roi_count", 0) or 0)
        out["manual_roi_warning_count"] = int(out.get("manual_roi_warning_count", 0) or 0)
        out["stack_ocr_attempts"] = int(out.get("stack_ocr_attempts", 0) or 0)
        out["stack_ocr_attempts_by_seat"] = dict(out.get("stack_ocr_attempts_by_seat", {}) or {})
        out["stack_ocr_success"] = int(out.get("stack_ocr_success", 0) or 0)
        out["stack_ocr_reused_cache"] = int(out.get("stack_ocr_reused_cache", 0) or 0)
        out["stack_ocr_skipped_read_on_change"] = int(out.get("stack_ocr_skipped_read_on_change", 0) or 0)
        out["stack_ocr_success_by_seat"] = dict(out.get("stack_ocr_success_by_seat", {}) or {})
        out["stack_cache_reuse_count"] = int(out.get("stack_cache_reuse_count", 0) or 0)
        out["stack_cache_reuse_by_seat"] = dict(out.get("stack_cache_reuse_by_seat", {}) or {})
        out["stack_history_reuse_count"] = int(out.get("stack_history_reuse_count", 0) or 0)
        out["stack_history_reuse_by_seat"] = dict(out.get("stack_history_reuse_by_seat", {}) or {})
        out["stack_smoothing_recovery_count"] = int(out.get("stack_smoothing_recovery_count", 0) or 0)
        out["stack_overlay_filtered_count"] = int(out.get("stack_overlay_filtered_count", 0) or 0)
        out["stack_overlay_filtered_by_seat"] = dict(out.get("stack_overlay_filtered_by_seat", {}) or {})
        out["stack_transition_missing_count"] = int(out.get("stack_transition_missing_count", 0) or 0)
        out["stack_transition_missing_by_seat"] = dict(out.get("stack_transition_missing_by_seat", {}) or {})
        out["stack_missing_by_seat"] = dict(out.get("stack_missing_by_seat", {}) or {})
        out["stack_missing_reason_counts"] = dict(out.get("stack_missing_reason_counts", {}) or {})
        out["stack_normalization_filtered_count"] = int(out.get("stack_normalization_filtered_count", 0) or 0)
        out["stack_plausibility_filtered_count"] = int(out.get("stack_plausibility_filtered_count", 0) or 0)
        out["stack_jump_filtered_count"] = int(out.get("stack_jump_filtered_count", 0) or 0)
        out["stack_no_retry_missing_count"] = int(out.get("stack_no_retry_missing_count", 0) or 0)
        out["stack_ocr_garbage_count"] = int(out.get("stack_ocr_garbage_count", 0) or 0)
        out["stack_good_candidate_filtered_count"] = int(out.get("stack_good_candidate_filtered_count", 0) or 0)
        out["stack_manual_recovery_attempts"] = int(out.get("stack_manual_recovery_attempts", 0) or 0)
        out["stack_manual_recovery_success"] = int(out.get("stack_manual_recovery_success", 0) or 0)
        out["stack_manual_recovery_success_by_seat"] = dict(out.get("stack_manual_recovery_success_by_seat", {}) or {})
        out["stack_transition_rows"] = list(out.get("stack_transition_rows", []) or [])
        out["stack_promoted_count"] = int(out.get("stack_promoted_count", 0) or 0)
        out["stack_promoted_by_seat"] = dict(out.get("stack_promoted_by_seat", {}) or {})
        out["sizing_roi_cheap_checks"] = int(out.get("sizing_roi_cheap_checks", 0) or 0)
        out["sizing_ocr_calls"] = int(out.get("sizing_ocr_calls", 0) or 0)
        out["sizing_ocr_success"] = int(out.get("sizing_ocr_success", 0) or 0)
        out["sizing_ocr_calls_by_seat"] = dict(out.get("sizing_ocr_calls_by_seat", {}) or {})
        out["sizing_ocr_success_by_seat"] = dict(out.get("sizing_ocr_success_by_seat", {}) or {})
        out["action_ocr_attempts"] = int(out.get("action_ocr_attempts", 0) or 0)
        out["action_ocr_success"] = int(out.get("action_ocr_success", 0) or 0)
        out["action_ocr_reused_cache"] = int(out.get("action_ocr_reused_cache", 0) or 0)
        out["action_ocr_skipped_read_on_change"] = int(out.get("action_ocr_skipped_read_on_change", 0) or 0)
        out["action_ocr_success_by_seat"] = dict(out.get("action_ocr_success_by_seat", {}) or {})
        out["chat_ocr_attempts"] = int(out.get("chat_ocr_attempts", 0) or 0)
        out["chat_ocr_success"] = int(out.get("chat_ocr_success", 0) or 0)
        out["chat_ocr_reused_cache"] = int(out.get("chat_ocr_reused_cache", 0) or 0)
        out["chat_ocr_skipped_read_on_change"] = int(out.get("chat_ocr_skipped_read_on_change", 0) or 0)
        out["chat_read_on_change_skipped_count"] = int(out.get("chat_read_on_change_skipped_count", 0) or 0)
        out["chat_cache_reuse_count"] = int(out.get("chat_cache_reuse_count", 0) or 0)
        out["chat_ocr_ms"] = round(float(out.get("chat_ocr_ms", 0.0) or 0.0), 3)
        out["chat_normalization_ms"] = round(float(out.get("chat_normalization_ms", 0.0) or 0.0), 3)
        out["chat_line_diffing_ms"] = round(float(out.get("chat_line_diffing_ms", 0.0) or 0.0), 3)
        out["chat_pattern_matching_ms"] = round(float(out.get("chat_pattern_matching_ms", 0.0) or 0.0), 3)
        out["chat_extraction_ms"] = round(float(out.get("chat_extraction_ms", 0.0) or 0.0), 3)
        out["chat_processing_total_ms"] = round(float(out.get("chat_processing_total_ms", 0.0) or 0.0), 3)
        out["chat_new_lines_count"] = int(out.get("chat_new_lines_count", 0) or 0)
        out["chat_first_seen_lines_count"] = int(out.get("chat_first_seen_lines_count", 0) or 0)
        out["chat_duplicate_lines_skipped_count"] = int(out.get("chat_duplicate_lines_skipped_count", 0) or 0)
        out["chat_parse_cache_reuse_count"] = int(out.get("chat_parse_cache_reuse_count", 0) or 0)
        out["chat_pattern_matched_count"] = int(out.get("chat_pattern_matched_count", 0) or 0)
        out["chat_pattern_unmatched_count"] = int(out.get("chat_pattern_unmatched_count", 0) or 0)
        out["chat_nick_matched_known_count"] = int(out.get("chat_nick_matched_known_count", 0) or 0)
        out["chat_nick_unresolved_count"] = int(out.get("chat_nick_unresolved_count", 0) or 0)
        out["chat_amount_extracted_count"] = int(out.get("chat_amount_extracted_count", 0) or 0)
        out["chat_street_extracted_count"] = int(out.get("chat_street_extracted_count", 0) or 0)
        out["chat_roster_event_count"] = int(out.get("chat_roster_event_count", 0) or 0)
        out["chat_win_event_count"] = int(out.get("chat_win_event_count", 0) or 0)
        out["chat_targeted_retry_attempts"] = int(out.get("chat_targeted_retry_attempts", 0) or 0)
        out["chat_targeted_retry_success"] = int(out.get("chat_targeted_retry_success", 0) or 0)
        out["chat_roi_source_file"] = str(out.get("chat_roi_source_file", "") or "")
        out["chat_roi_source_key"] = str(out.get("chat_roi_source_key", "") or "")
        out["chat_roi_source_scope"] = str(out.get("chat_roi_source_scope", "") or "")
        out["chat_roi_coordinates"] = dict(out.get("chat_roi_coordinates", {}) or {})
        out["chat_roi_crop_size"] = dict(out.get("chat_roi_crop_size", {}) or {})
        out["chat_roi_warning_codes"] = list(out.get("chat_roi_warning_codes", []) or [])
        out["matched_by_pattern_name"] = dict(out.get("matched_by_pattern_name", {}) or {})
        out["chat_unmatched_reason_counts"] = dict(out.get("chat_unmatched_reason_counts", {}) or {})
        out["chat_unmatched_line_counter"] = dict(out.get("chat_unmatched_line_counter", {}) or {})
        out["chat_unmatched_line_samples"] = dict(out.get("chat_unmatched_line_samples", {}) or {})
        out["chat_examples_matched"] = list(out.get("chat_examples_matched", []) or [])
        out["chat_examples_unmatched"] = list(out.get("chat_examples_unmatched", []) or [])
        out["chat_examples_unmatched_detailed"] = list(out.get("chat_examples_unmatched_detailed", []) or [])
        out["chat_examples_normalized_vs_raw"] = list(out.get("chat_examples_normalized_vs_raw", []) or [])
        out["chat_examples_unresolved_nick"] = list(out.get("chat_examples_unresolved_nick", []) or [])
        out["chat_examples_nick_matched_known"] = list(out.get("chat_examples_nick_matched_known", []) or [])
        out["chat_examples_bad_ocr"] = list(out.get("chat_examples_bad_ocr", []) or [])
        return out

    def _zone_mode(self) -> str:
        mode = (self.vision_settings.mode or "classic_only").strip().lower()
        if mode == "hybrid":
            return "vision_first_then_classic"
        return mode

    def _should_try_vision_first(self) -> bool:
        return self._zone_mode() in ("vision_only", "vision_first_then_classic")

    def _should_try_classic_first(self) -> bool:
        return self._zone_mode() in ("classic_only", "classic_first_then_vision")

    def _allow_classic_fallback(self) -> bool:
        return self._zone_mode() != "vision_only" or not self.vision_pipeline.available

    def _load_chat_blocks_runtime_config(self, config_path: str) -> Dict[str, Any]:
        cfg = load_chat_blocks_config(config_path)
        blocks = list(cfg.get("blocks") or [])
        errors = list(cfg.get("errors") or [])
        resolution = dict(cfg.get("resolution") or {})
        chat_roi = dict(cfg.get("chat_roi") or {}) if isinstance(cfg.get("chat_roi"), dict) else None
        return {
            "path": str(config_path),
            "loaded": bool(blocks and not errors),
            "errors": errors,
            "resolution": {
                "width": int(resolution.get("width") or 1920),
                "height": int(resolution.get("height") or 1080),
            },
            "chat_roi": chat_roi,
            "blocks": blocks,
        }

    def _resolve_chat_blocks_for_frame(self, image: np.ndarray) -> Dict[str, Any]:
        cfg = dict(self._chat_blocks_runtime_config or {})
        blocks = list(cfg.get("blocks") or [])
        errors = list(cfg.get("errors") or [])
        if image is None or image.size == 0:
            return {
                "available": False,
                "reason": "frame_empty",
                "blocks": [],
                "errors": list(errors),
                "config_path": str(cfg.get("path") or self.chat_blocks_config_path),
            }
        if not blocks:
            return {
                "available": False,
                "reason": "chat_blocks_config_empty_or_invalid",
                "blocks": [],
                "errors": list(errors),
                "config_path": str(cfg.get("path") or self.chat_blocks_config_path),
            }

        frame_h, frame_w = image.shape[:2]
        ref = dict(cfg.get("resolution") or {})
        ref_w = max(1, int(ref.get("width") or frame_w or 1))
        ref_h = max(1, int(ref.get("height") or frame_h or 1))
        sx = float(frame_w) / float(ref_w)
        sy = float(frame_h) / float(ref_h)

        runtime_blocks: List[ChatBlock] = []
        for block in blocks:
            if not isinstance(block, ChatBlock):
                continue
            x1 = int(round(float(block.x1) * sx))
            y1 = int(round(float(block.y1) * sy))
            x2 = int(round(float(block.x2) * sx))
            y2 = int(round(float(block.y2) * sy))
            x1 = max(0, min(frame_w - 1, x1))
            y1 = max(0, min(frame_h - 1, y1))
            x2 = max(x1 + 1, min(frame_w, x2))
            y2 = max(y1 + 1, min(frame_h, y2))
            if (x2 - x1) < 4 or (y2 - y1) < 4:
                continue
            runtime_blocks.append(
                ChatBlock(
                    block_id=str(block.block_id),
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    order_index=int(block.order_index),
                )
            )

        return {
            "available": bool(runtime_blocks),
            "reason": "" if runtime_blocks else "chat_blocks_resolved_empty_after_scaling",
            "blocks": runtime_blocks,
            "errors": list(errors),
            "config_path": str(cfg.get("path") or self.chat_blocks_config_path),
            "reference_resolution": {"width": int(ref_w), "height": int(ref_h)},
            "frame_resolution": {"width": int(frame_w), "height": int(frame_h)},
        }

    def _chat_has_new_hand_event(self, events: List[Dict[str, Any]]) -> bool:
        """Detect explicit hand boundary marker from parsed chat events."""
        for event in events or []:
            et = str(event.get("event_type", "")).strip().lower()
            if et in {"new_hand", "newhand", "hand_start", "start_hand"}:
                return True
        return False

    def _reset_nick_temporal_state(self, clear_history: bool = False) -> None:
        self._nick_state_by_seat.clear()
        self._nick_unresolved_seats.clear()
        self._reset_transition_coarse_state()
        self._stack_state_by_seat.clear()
        self._action_state_by_seat.clear()
        self.chat_parser.reset_temporal_state(clear_history=clear_history)
        self._chat_block_reconstructor.reset()
        self._chat_state = {
            "last_signature": None,
            "last_frame": -1,
            "chat_raw": None,
            "chat_normalized": None,
            "chat_line_list": [],
            "chat_new_lines": [],
            "chat_first_seen_lines": [],
            "chat_duplicate_lines": [],
            "chat_disappeared_lines": [],
            "chat_reconstruction_lines": [],
            "chat_reconstruction_new_lines": [],
            "chat_reconstruction_scan_mode": None,
            "chat_reconstruction_scanned_blocks": [],
            "chat_reconstruction_changed_blocks": [],
            "chat_reconstruction_scan_stop_block": None,
            "chat_reconstruction_debug": {},
            "chat_noise_lines": [],
            "chat_unmatched_lines": [],
            "chat_unmatched_details": [],
            "chat_pattern_stats": {},
            "chat_events": [],
            "chat_examples": {},
            "hand_id": None,
            "players_from_chat": None,
            "known_nicks_map": {},
            "forced_bet_signatures": [],
            "forced_bet_rescued_types": [],
            "forced_bet_rescue_ante_seen_total": 0,
            "transition_until_frame": -1,
            "last_targeted_retry_frame": -1,
        }
        if clear_history:
            self._nick_history_by_seat.clear()
            self._stack_history_by_seat.clear()

    def _prepare_nick_temporal_state(
        self,
        result: FrameResult,
        *,
        hand_changed: Optional[bool] = None,
    ) -> None:
        """Reset/prepare nick temporal cache for current frame sequence."""
        prof = self._nick_profile_frame
        if not self.enable_nick_temporal_cache:
            self._nick_last_frame_index = result.parser_meta.frame_index
            return

        should_reset = False
        clear_history = False
        if self._nick_last_frame_index is not None and result.parser_meta.frame_index <= self._nick_last_frame_index:
            should_reset = True
            clear_history = True
        elif bool(
            self._chat_has_new_hand_event(result.table_context.chat_events)
            if hand_changed is None
            else hand_changed
        ):
            should_reset = True

        if should_reset:
            self._reset_nick_temporal_state(clear_history=clear_history)
            if prof is not None:
                prof["cache_resets"] = int(prof.get("cache_resets", 0)) + 1

        self._nick_last_frame_index = result.parser_meta.frame_index
        if prof is not None:
            prof["unresolved_seats_prev"] = len(self._nick_unresolved_seats)

    def _nick_get_state(self, seat_no: int) -> Dict[str, Any]:
        return self._nick_state_by_seat.setdefault(
            seat_no,
            {
                "stable_nick": None,
                "stable_conf": 0.0,
                "stable_hits": 0,
                "last_signature": None,
                "last_ocr_frame": -1,
                "last_status": "new",
                "last_ocr_call_count": 2 if self.enable_nick_fast_path else 4,
                "blocked_until_frame": -1,
                "last_seen_frame": -1,
                "last_default_ocr_frame": -1,
                "last_default_reason": "",
                "default_calls": 0,
                "default_wins": 0,
                "last_candidate_nick": "",
                "last_candidate_score": 0.0,
                "last_candidate_conf": 0.0,
                "last_candidate_frame": -1,
                "same_candidate_streak": 0,
                "overlay_block_streak": 0,
                "overlay_recent_until": -1,
            },
        )

    def _nick_signature(self, crop: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Build a tiny grayscale signature for cheap seat-change checks."""
        if crop is None or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        if gray.size == 0:
            return None
        small = cv2.resize(gray, (24, 8), interpolation=cv2.INTER_AREA)
        return small.astype(np.float32)

    def _nick_signature_delta(self, prev: Optional[np.ndarray], curr: Optional[np.ndarray]) -> Optional[float]:
        if prev is None or curr is None:
            return None
        if prev.shape != curr.shape:
            return None
        return float(np.mean(np.abs(prev - curr)) / 255.0)

    def _is_cacheable_nick(self, nick: Optional[str]) -> bool:
        """Conservative guard: only reuse names that look stable and non-garbage."""
        if not nick:
            return False
        val = str(nick).strip()
        if len(val) < 4 or len(val) > 16:
            return False
        if bool(re.fullmatch(r"[A-Z]{4,}", val)):
            return False
        return True

    def _nick_overlay_metrics(self, crop: Optional[np.ndarray]) -> Optional[Dict[str, float]]:
        """Extract cheap color/texture signals to detect action overlays in nick ROI."""
        if crop is None or crop.size == 0:
            return None
        if len(crop.shape) == 2:
            bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        else:
            bgr = crop
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        sat_ratio = float(np.mean((s > 95) & (v > 70)))
        action_color_ratio = float(
            np.mean(
                ((h >= 8) & (h <= 35) & (s > 90) & (v > 70))
                | ((h >= 35) & (h <= 95) & (s > 90) & (v > 70))
                | (((h <= 8) | (h >= 170)) & (s > 90) & (v > 70))
            )
        )
        edge = float(np.mean(cv2.Canny(gray, 70, 150) > 0))
        std = float(np.std(gray))
        bright = float(np.mean(gray > 170))
        return {
            "sat_ratio": sat_ratio,
            "action_color_ratio": action_color_ratio,
            "edge": edge,
            "std": std,
            "bright_ratio": bright,
        }

    def _is_nick_roi_occluded(self, crop: Optional[np.ndarray], seat_no: int = 0) -> bool:
        """Cheap gate for temporary action overlays in nick ROI."""
        m = self._nick_overlay_metrics(crop)
        if not m:
            return False
        sat_ratio = m["sat_ratio"]
        action_color_ratio = m["action_color_ratio"]
        edge = m["edge"]
        std = m["std"]

        if sat_ratio > 0.10 and action_color_ratio > 0.08 and std < 34:
            return True
        if sat_ratio > 0.07 and std < 24 and edge <= 0.058:
            return True
        if seat_no == 1 and sat_ratio > 0.06 and action_color_ratio > 0.05 and std < 28 and edge < 0.095:
            return True
        return False

    def _looks_like_overlay_action_token(self, value: str) -> bool:
        if not value:
            return False
        upper = re.sub(r"[^A-Z]", "", value.upper())
        if not upper:
            return False
        action_words = {
            "ANTE", "AUTO", "AUTE", "AUTC", "AUT", "CALL", "FOLD", "CHECK", "RAISE", "BET", "POST",
            "BLIND", "SITOUT", "TIMEBANK", "ALLIN", "MUCK",
        }
        if upper in action_words:
            return True
        if upper.startswith("AUT") and len(upper) <= 6:
            return True
        if upper.endswith("ANTE") and len(upper) <= 7:
            return True
        return False

    def _contains_cyrillic(self, value: str) -> bool:
        text = str(value or "")
        if not text:
            return False
        return bool(self._cyrillic_re.search(text))

    def _normalize_nick_candidate(self, text: str) -> tuple[Optional[str], Dict[str, Any]]:
        meta: Dict[str, Any] = {"changed": False, "filtered_reason": ""}
        if not text:
            meta["filtered_reason"] = "empty"
            return None, meta
        raw = str(text).strip()
        if self._contains_cyrillic(raw):
            meta["filtered_reason"] = "overlay_cyrillic"
            return None, meta
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "", raw)
        meta["changed"] = bool(cleaned != raw)
        if len(cleaned) < 3:
            meta["filtered_reason"] = "too_short"
            return None, meta
        if len(cleaned) > 18:
            meta["filtered_reason"] = "too_long"
            return None, meta
        if self._looks_like_overlay_action_token(cleaned):
            if bool(re.fullmatch(r"[A-Z]{4,}", cleaned)):
                meta["filtered_reason"] = "overlay_all_caps"
            else:
                meta["filtered_reason"] = "overlay_noisy"
            return None, meta
        if bool(re.fullmatch(r"[A-Z]{6,}", cleaned)):
            meta["filtered_reason"] = "all_caps_noise"
            return None, meta
        return cleaned, meta

    def _nick_stable_consistency_pass(self, crop: Optional[np.ndarray]) -> bool:
        """Cheap check: ROI still looks like text plate, so stable nick can be reused."""
        if crop is None or crop.size == 0:
            return False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        if gray.size == 0:
            return False
        edge_ratio = float(np.mean(cv2.Canny(gray, 70, 150) > 0))
        std = float(np.std(gray))
        bright = float(np.mean(gray > 170))
        return edge_ratio >= 0.012 and std >= 14.0 and bright >= 0.10

    def _nick_profile_save_estimate(self, prof: Optional[Dict[str, Any]], reason: str, count: int) -> None:
        if prof is None:
            return
        saved = prof.get("ocr_calls_saved_estimate") or {}
        saved[reason] = int(saved.get(reason, 0)) + int(max(0, count))
        prof["ocr_calls_saved_estimate"] = saved

    def _nick_profile_bump_status(self, prof: Optional[Dict[str, Any]], status: str) -> None:
        if prof is None:
            return
        bucket = prof.get("seat_status_counts") or {}
        bucket[status] = int(bucket.get(status, 0)) + 1
        prof["seat_status_counts"] = bucket

    def _nick_profile_bump_counter(self, prof: Optional[Dict[str, Any]], bucket_name: str, key: str, amount: int = 1) -> None:
        if prof is None:
            return
        bucket = prof.get(bucket_name) or {}
        bucket[key] = int(bucket.get(key, 0)) + int(amount)
        prof[bucket_name] = bucket

    def _profile_merge_counter_dict(self, prof: Optional[Dict[str, Any]], bucket_name: str, values: Dict[str, Any]) -> None:
        if prof is None or not isinstance(values, dict):
            return
        bucket = dict(prof.get(bucket_name) or {})
        for key, val in values.items():
            k = str(key)
            bucket[k] = int(bucket.get(k, 0) or 0) + int(val or 0)
        prof[bucket_name] = bucket

    def _profile_extend_examples_unique(self, prof: Optional[Dict[str, Any]], bucket_name: str, rows: List[Dict[str, Any]], *, limit: int = 20) -> None:
        if prof is None or not isinstance(rows, list) or limit <= 0:
            return
        existing = list(prof.get(bucket_name) or [])
        seen = {json.dumps(r, ensure_ascii=False, sort_keys=True) for r in existing if isinstance(r, dict)}
        for row in rows:
            if len(existing) >= limit:
                break
            if not isinstance(row, dict):
                continue
            key = json.dumps(row, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            existing.append(dict(row))
        prof[bucket_name] = existing

    def _nick_profile_route_call(self, prof: Optional[Dict[str, Any]], route: str, elapsed_ms: float) -> None:
        if prof is None:
            return
        slot = (prof.get("route_usefulness") or {}).get(route)
        if slot is None:
            base = prof.get("route_usefulness") or {}
            base[route] = {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0, "repeated_confirmation_count": 0}
            prof["route_usefulness"] = base
            slot = base[route]
        slot["calls"] = int(slot.get("calls", 0)) + 1
        slot["total_ms"] = float(slot.get("total_ms", 0.0)) + float(elapsed_ms)

    def _nick_profile_route_win(self, prof: Optional[Dict[str, Any]], route: str) -> None:
        if prof is None:
            return
        base = prof.get("route_usefulness") or {}
        slot = base.get(route)
        if slot is None:
            base[route] = {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0, "repeated_confirmation_count": 0}
            slot = base[route]
            prof["route_usefulness"] = base
        slot["winning_candidate_count"] = int(slot.get("winning_candidate_count", 0)) + 1

    def _nick_profile_route_repeat(self, prof: Optional[Dict[str, Any]], route: str) -> None:
        if prof is None:
            return
        base = prof.get("route_usefulness") or {}
        slot = base.get(route)
        if slot is None:
            base[route] = {"calls": 0, "total_ms": 0.0, "winning_candidate_count": 0, "repeated_confirmation_count": 0}
            slot = base[route]
            prof["route_usefulness"] = base
        slot["repeated_confirmation_count"] = int(slot.get("repeated_confirmation_count", 0)) + 1

    def _is_transition_priority_seat(self, seat_no: int) -> bool:
        if not self.nick_transition_priority_seats:
            return False
        return int(seat_no) in self.nick_transition_priority_seats

    def _transition_min_repeats(self, seat_no: int) -> int:
        if self._is_transition_priority_seat(seat_no):
            return int(self.nick_transition_priority_repeats)
        return int(self.nick_transition_other_repeats)

    def _transition_recent_active(self, state: Dict[str, Any], frame_idx: int) -> bool:
        if not state:
            return False
        return int(frame_idx) <= int(state.get("overlay_recent_until", -1) or -1)

    def _mark_transition_recent(self, state: Dict[str, Any], frame_idx: int) -> None:
        if not state:
            return
        current = int(state.get("overlay_recent_until", -1) or -1)
        state["overlay_recent_until"] = max(current, int(frame_idx) + int(self.nick_transition_recent_window))

    def _get_transition_candidate(
        self,
        state: Dict[str, Any],
        frame_idx: int,
        seat_no: int,
        sig_delta: Optional[float],
    ) -> Optional[tuple[str, float, float]]:
        if not self.enable_nick_transition_patch:
            return None
        if not state:
            return None
        cand = str(state.get("last_candidate_nick", "") or "")
        if not cand or not self._is_cacheable_nick(cand):
            return None
        same_streak = int(state.get("same_candidate_streak", 0) or 0)
        if same_streak < self._transition_min_repeats(seat_no):
            return None
        cand_score = float(state.get("last_candidate_score", 0.0) or 0.0)
        min_score = float(self.nick_transition_candidate_min_score)
        if self._is_transition_priority_seat(seat_no):
            min_score = max(0.35, min(min_score, self.nick_transition_early_promote_score - 0.04))
        if cand_score < min_score:
            return None
        cand_frame = int(state.get("last_candidate_frame", -1) or -1)
        if cand_frame < 0 or (int(frame_idx) - cand_frame) > self.nick_transition_candidate_max_age:
            return None
        if sig_delta is not None and sig_delta > self.nick_transition_reuse_signal_delta:
            return None
        cand_conf = float(state.get("last_candidate_conf", 0.0) or 0.0)
        return cand, float(max(CONF_MEDIUM, cand_conf)), cand_score

    def _nick_history_candidate(
        self,
        seat_no: int,
        frame_idx: int,
        curr_sig: Optional[np.ndarray],
        sig_delta: Optional[float],
    ) -> Optional[tuple[str, float, float]]:
        if not self.enable_nick_transition_patch:
            return None
        slot = self._nick_history_by_seat.get(int(seat_no))
        if not slot:
            return None
        cand = str(slot.get("nick", "") or "")
        if not cand or not self._is_cacheable_nick(cand):
            return None
        cand_frame = int(slot.get("frame", -1) or -1)
        if cand_frame < 0 or (int(frame_idx) - cand_frame) > self.nick_history_max_age:
            return None
        cand_score = float(slot.get("score", 0.0) or 0.0)
        if cand_score < self.nick_history_min_score:
            return None
        hist_sig = slot.get("signature")
        if curr_sig is not None and hist_sig is not None:
            hist_delta = self._nick_signature_delta(hist_sig, curr_sig)
            if hist_delta is not None and hist_delta > self.nick_history_reuse_signal_delta:
                return None
        elif sig_delta is not None and sig_delta > self.nick_history_reuse_signal_delta:
            return None
        cand_conf = float(slot.get("conf", 0.0) or 0.0)
        return cand, float(max(CONF_LOW, cand_conf, self.nick_stable_min_conf)), cand_score

    def _nick_history_store(
        self,
        seat_no: int,
        nick: str,
        conf: float,
        score: float,
        frame_idx: int,
        signature: Optional[np.ndarray],
    ) -> None:
        if not nick or not self._is_cacheable_nick(nick):
            return
        slot = self._nick_history_by_seat.get(int(seat_no), {})
        prev_nick = str(slot.get("nick", "") or "")
        hits = int(slot.get("hits", 0) or 0)
        if prev_nick == nick:
            hits += 1
        else:
            hits = 1
        self._nick_history_by_seat[int(seat_no)] = {
            "nick": nick,
            "conf": float(max(conf, slot.get("conf", 0.0) or 0.0)),
            "score": float(max(score, slot.get("score", 0.0) or 0.0)),
            "frame": int(frame_idx),
            "hits": int(hits),
            "signature": signature,
        }

    def _stack_value_bounds(self, zone_name: str) -> tuple[float, float]:
        if zone_name == "stack_chips":
            return float(self.stack_plausibility_min), float(self.stack_plausibility_max)
        # Legacy BB fallback bounds.
        return 0.1, 5000.0

    def _is_cacheable_stack_value(self, value: Optional[float], zone_name: str) -> bool:
        if value is None:
            return False
        low, high = self._stack_value_bounds(zone_name)
        return low <= float(value) <= high

    def _stack_value_to_text(self, value: Optional[float], zone_name: str) -> str:
        if value is None:
            return ""
        if zone_name == "stack_chips":
            return str(int(round(float(value))))
        return f"{float(value):.2f}"

    def _is_stack_roi_occluded(self, crop: Optional[np.ndarray], seat_no: int = 0) -> bool:
        m = self._nick_overlay_metrics(crop)
        if not m:
            return False
        sat_ratio = float(m.get("sat_ratio", 0.0))
        action_color_ratio = float(m.get("action_color_ratio", 0.0))
        edge = float(m.get("edge", 0.0))
        std = float(m.get("std", 0.0))
        if sat_ratio > 0.52 and action_color_ratio > 0.36 and std < 24:
            return True
        if sat_ratio > 0.42 and edge < 0.018 and std < 15:
            return True
        if seat_no == 1 and sat_ratio > 0.46 and action_color_ratio > 0.30 and std < 19:
            return True

        # Result/equity tooltips are horizontal bands.  They can be neutral
        # grey, saturated green, or payout yellow, and frequently contain a
        # short numeric fragment that looks like a perfectly valid stack to
        # OCR.  Detect the *shape and colour coverage* of that band before
        # considering its text; no chip value is involved in this decision.
        if crop is None or crop.size == 0:
            return False
        sample = crop
        if sample.ndim == 2:
            sample = cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR)
        elif sample.ndim != 3 or sample.shape[2] < 3:
            return False
        hsv = cv2.cvtColor(sample[:, :, :3], cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        action_band = (
            ((hue >= 18) & (hue <= 48) & (sat >= 105) & (val >= 85))
            | ((hue >= 48) & (hue <= 100) & (sat >= 70) & (val >= 70))
        )
        pale_band = (sat <= 85) & (val >= 145)

        def has_horizontal_band(
            mask: np.ndarray,
            *,
            area_ratio: float,
            row_ratio: float,
            height_ratio: float,
        ) -> bool:
            if mask.size == 0 or mask.shape[0] == 0:
                return False
            row_coverage = np.mean(mask, axis=1)
            covered_rows = int(np.count_nonzero(row_coverage >= row_ratio))
            required_rows = max(2, int(np.ceil(mask.shape[0] * height_ratio)))
            return bool(
                float(np.mean(mask)) >= area_ratio
                and float(np.max(row_coverage, initial=0.0)) >= row_ratio
                and covered_rows >= required_rows
            )

        if has_horizontal_band(
            action_band,
            area_ratio=0.10,
            row_ratio=0.45,
            height_ratio=0.12,
        ):
            return True
        if has_horizontal_band(
            pale_band,
            area_ratio=0.12,
            row_ratio=0.30,
            height_ratio=0.18,
        ):
            return True
        return False

    def _normalize_stack_numeric_candidate(
        self,
        text: str,
        zone_name: str,
    ) -> tuple[Optional[float], Optional[str], Dict[str, Any]]:
        meta: Dict[str, Any] = {"changed": False, "filtered_reason": ""}
        raw = str(text or "").strip()
        if not raw:
            meta["filtered_reason"] = "empty"
            return None, None, meta
        if self._contains_cyrillic(raw):
            meta["filtered_reason"] = "overlay_cyrillic"
            return None, None, meta
        if self._looks_like_overlay_action_token(raw):
            meta["filtered_reason"] = "overlay_token"
            return None, None, meta

        normalized = raw.upper()
        normalized = normalized.replace("BB", "")
        normalized = normalized.replace("CHIPS", "")
        normalized = normalized.replace("CHIP", "")
        normalized = normalized.replace("BBS", "")
        normalized = normalized.replace(",", ".")
        normalized = normalized.replace("O", "0")
        normalized = normalized.replace("Q", "0")
        normalized = normalized.replace("D", "0")
        normalized = normalized.replace("I", "1")
        normalized = normalized.replace("L", "1")
        normalized = normalized.replace("|", "1")
        normalized = normalized.replace("S", "5")
        normalized = normalized.replace("B", "8")
        normalized = re.sub(r"[^0-9.]", "", normalized)
        if normalized.count(".") > 1:
            first = normalized.find(".")
            normalized = normalized[: first + 1] + normalized[first + 1 :].replace(".", "")
        meta["changed"] = bool(normalized != raw)

        if zone_name == "stack_chips":
            digits = re.sub(r"\D", "", normalized)
            if not digits:
                meta["filtered_reason"] = "no_digits"
                return None, None, meta
            try:
                value = float(int(digits))
            except Exception:
                meta["filtered_reason"] = "parse_error"
                return None, None, meta
            return value, digits, meta

        if not normalized:
            meta["filtered_reason"] = "no_digits"
            return None, None, meta
        value, _ = parse_number(normalized)
        value = self._normalize_bb_value(value, normalized)
        if value is None:
            meta["filtered_reason"] = "parse_error"
            return None, None, meta
        return float(value), normalized, meta

    @staticmethod
    def _sizing_numeric_grouping_valid(text: str) -> bool:
        """Reject merged multi-token OCR while allowing grouped thousands."""

        raw = str(text or "").strip()
        if not re.search(r"\d\s+\d", raw):
            return True
        groups = re.findall(r"\d+", raw)
        return bool(
            len(groups) >= 2
            and 1 <= len(groups[0]) <= 3
            and all(len(group) == 3 for group in groups[1:])
        )

    def _stack_is_jump_implausible(
        self,
        value: float,
        anchor: Optional[float],
        zone_name: str,
        sig_delta: Optional[float],
        state: Optional[Dict[str, Any]],
    ) -> bool:
        if anchor is None:
            return False
        if zone_name == "stack_chips":
            abs_jump_limit = float(self.stack_plausibility_max_abs_jump)
        else:
            abs_jump_limit = 80.0
        diff = abs(float(value) - float(anchor))
        low = max(1.0, min(abs(float(value)), abs(float(anchor))))
        high = max(abs(float(value)), abs(float(anchor)))
        ratio = float(high / low)
        if ratio <= float(self.stack_plausibility_max_ratio) or diff <= abs_jump_limit:
            return False

        repeated = False
        if state:
            prev_val = state.get("last_candidate_value")
            streak = int(state.get("same_candidate_streak", 0) or 0)
            if prev_val is not None and abs(float(prev_val) - float(value)) <= max(2.0, abs(float(value)) * 0.001):
                repeated = streak >= int(self.stack_transition_min_repeats)
        strong_visual_change = bool(sig_delta is not None and sig_delta >= (self.stack_change_delta * 1.35))
        return not (repeated or strong_visual_change)

    def _stack_candidate_score(
        self,
        value: float,
        conf: float,
        anchor: Optional[float],
        zone_name: str,
        sig_delta: Optional[float],
    ) -> float:
        score = float(conf)
        low, high = self._stack_value_bounds(zone_name)
        if value < low or value > high:
            return -1.0
        if anchor is not None:
            diff = abs(float(value) - float(anchor))
            low_v = max(1.0, min(abs(float(value)), abs(float(anchor))))
            high_v = max(abs(float(value)), abs(float(anchor)))
            ratio = float(high_v / low_v)
            if diff <= max(4.0, abs(float(anchor)) * 0.03):
                score += 0.24
            elif ratio <= 1.18:
                score += 0.14
            elif ratio <= 1.40:
                score += 0.06
            elif ratio > float(self.stack_plausibility_max_ratio):
                score -= 0.28
        if sig_delta is not None:
            if anchor is not None and value != anchor and sig_delta < (self.stack_change_delta * 0.5):
                score -= 0.12
            if sig_delta >= (self.stack_change_delta * 1.35):
                score += 0.06
        return score

    def _stack_transition_recent_active(self, state: Dict[str, Any], frame_idx: int) -> bool:
        if not state:
            return False
        return int(frame_idx) <= int(state.get("overlay_recent_until", -1) or -1)

    def _mark_stack_transition_recent(self, state: Dict[str, Any], frame_idx: int) -> None:
        if not state:
            return
        current = int(state.get("overlay_recent_until", -1) or -1)
        state["overlay_recent_until"] = max(current, int(frame_idx) + int(self.stack_transition_recent_window))

    def _stack_transition_candidate(
        self,
        state: Dict[str, Any],
        frame_idx: int,
        zone_name: str,
        sig_delta: Optional[float],
    ) -> Optional[tuple[float, float, float]]:
        if not self.enable_stack_transition_patch:
            return None
        if not state:
            return None
        cand = state.get("last_candidate_value")
        if cand is None or not self._is_cacheable_stack_value(float(cand), zone_name):
            return None
        same_streak = int(state.get("same_candidate_streak", 0) or 0)
        if same_streak < int(self.stack_transition_min_repeats):
            return None
        cand_score = float(state.get("last_candidate_score", 0.0) or 0.0)
        if cand_score < float(self.stack_transition_candidate_min_score):
            return None
        cand_frame = int(state.get("last_candidate_frame", -1) or -1)
        if cand_frame < 0 or (int(frame_idx) - cand_frame) > int(self.stack_transition_candidate_max_age):
            return None
        if sig_delta is not None and sig_delta > float(self.stack_transition_reuse_signal_delta):
            return None
        cand_conf = float(state.get("last_candidate_conf", 0.0) or 0.0)
        return float(cand), float(max(CONF_MEDIUM, cand_conf)), float(cand_score)

    def _stack_history_candidate(
        self,
        seat_no: int,
        frame_idx: int,
        zone_name: str,
        curr_sig: Optional[np.ndarray],
        sig_delta: Optional[float],
    ) -> Optional[tuple[float, float, float]]:
        if not self.enable_stack_transition_patch:
            return None
        slot = self._stack_history_by_seat.get(int(seat_no))
        if not slot:
            return None
        cand = slot.get("value")
        if cand is None or not self._is_cacheable_stack_value(float(cand), zone_name):
            return None
        cand_frame = int(slot.get("frame", -1) or -1)
        if cand_frame < 0 or (int(frame_idx) - cand_frame) > int(self.stack_history_max_age):
            return None
        cand_score = float(slot.get("score", 0.0) or 0.0)
        if cand_score < float(self.stack_history_min_score):
            return None
        hist_sig = slot.get("signature")
        if curr_sig is not None and hist_sig is not None:
            hist_delta = self._nick_signature_delta(hist_sig, curr_sig)
            if hist_delta is not None and hist_delta > float(self.stack_history_reuse_signal_delta):
                return None
        elif sig_delta is not None and sig_delta > float(self.stack_history_reuse_signal_delta):
            return None
        cand_conf = float(slot.get("conf", 0.0) or 0.0)
        return float(cand), float(max(CONF_LOW, cand_conf)), float(cand_score)

    def _stack_history_store(
        self,
        seat_no: int,
        zone_name: str,
        value: float,
        conf: float,
        score: float,
        frame_idx: int,
        signature: Optional[np.ndarray],
    ) -> None:
        if not self._is_cacheable_stack_value(value, zone_name):
            return
        slot = self._stack_history_by_seat.get(int(seat_no), {})
        prev_val = slot.get("value")
        hits = int(slot.get("hits", 0) or 0)
        if prev_val is not None and abs(float(prev_val) - float(value)) <= max(2.0, abs(float(value)) * 0.001):
            hits += 1
        else:
            hits = 1
        self._stack_history_by_seat[int(seat_no)] = {
            "value": float(value),
            "zone_name": str(zone_name),
            "conf": float(max(conf, slot.get("conf", 0.0) or 0.0)),
            "score": float(max(score, slot.get("score", 0.0) or 0.0)),
            "frame": int(frame_idx),
            "hits": int(hits),
            "signature": signature,
        }

    def _stack_temporal_smoothing_candidate(self, state: Dict[str, Any], zone_name: str) -> Optional[float]:
        if not state:
            return None
        recent = list(state.get("recent_values", []) or [])
        if len(recent) < int(self.stack_smoothing_min_votes):
            return None
        buckets: Dict[float, int] = {}
        reps: Dict[float, float] = {}
        for value in recent:
            try:
                v = float(value)
            except Exception:
                continue
            if not self._is_cacheable_stack_value(v, zone_name):
                continue
            if zone_name == "stack_chips":
                key = float(int(round(v / 10.0)) * 10)
            else:
                key = float(round(v, 1))
            buckets[key] = int(buckets.get(key, 0)) + 1
            reps[key] = float(v)
        if not buckets:
            return None
        best_key = max(buckets, key=buckets.get)
        best_votes = int(buckets.get(best_key, 0) or 0)
        if best_votes < int(self.stack_smoothing_min_votes):
            return None
        return float(reps.get(best_key, best_key))

    def _stack_assign_value_to_seat(
        self,
        seat: SeatInfo,
        zone_name: str,
        value: Optional[float],
        raw_text: Optional[str],
    ) -> bool:
        if value is None:
            return False
        if zone_name == "stack_chips":
            intval = int(round(float(value)))
            if intval <= 0:
                return False
            seat.stack_chips = intval
            seat.stack_chips_raw = str(raw_text or str(intval))
            seat.stack_visible = True
            seat.stack_trusted = True
            seat.stack_state_reason = None
            seat.seat_active = True
            return True
        seat.stack_bb = float(value)
        seat.stack_bb_raw = str(raw_text or f"{float(value):.2f}")
        seat.stack_visible = True
        seat.stack_trusted = True
        seat.stack_state_reason = None
        seat.stack_bucket = self._get_stack_bucket(float(value))
        seat.seat_active = True
        return True

    def _stack_recovery_crops(
        self,
        image: np.ndarray,
        seat_no: int,
        zone_name: str,
        primary_zone: Optional[ROIZone],
    ) -> List[tuple[str, np.ndarray]]:
        """Build limited fallback crops when manual stack ROI likely misses digits."""
        if int(self.stack_manual_recovery_max_tries) <= 0:
            return []
        if zone_name != "stack_chips":
            return []
        if not self._manual_stack_roi_active or int(seat_no) not in self._manual_stack_roi_seats:
            return []
        if primary_zone is None:
            return []

        out: List[tuple[str, np.ndarray]] = []
        max_tries = int(self.stack_manual_recovery_max_tries)
        h, w = image.shape[:2]

        primary_rect = self._resolve_roi_rect(image, primary_zone, anchor="content")
        fallback_zone = self._manual_stack_fallback_zone_by_seat.get(int(seat_no))
        if fallback_zone is not None and len(out) < max_tries:
            fallback_rect = self._resolve_roi_rect(image, fallback_zone, anchor="content")
            if fallback_rect is not None and fallback_rect != primary_rect:
                fx1, fy1, fx2, fy2 = fallback_rect
                if fx2 > fx1 and fy2 > fy1:
                    fallback_crop = image[fy1:fy2, fx1:fx2]
                    if fallback_crop.size > 0:
                        out.append(("template_fallback", fallback_crop))

        if primary_rect is None:
            return out[:max_tries]

        x1, y1, x2, y2 = primary_rect
        rw = max(1, x2 - x1)
        rh = max(1, y2 - y1)
        shifts = [int(-self.stack_manual_recovery_y_shift), int(self.stack_manual_recovery_y_shift)]
        seen_rects = {primary_rect}
        for dy in shifts:
            if len(out) >= max_tries:
                break
            ny1 = int(max(0, min(h - rh, y1 + dy)))
            ny2 = int(min(h, ny1 + rh))
            nx1 = int(max(0, min(w - rw, x1)))
            nx2 = int(min(w, nx1 + rw))
            rect = (nx1, ny1, nx2, ny2)
            if rect in seen_rects or nx2 <= nx1 or ny2 <= ny1:
                continue
            seen_rects.add(rect)
            alt_crop = image[ny1:ny2, nx1:nx2]
            if alt_crop.size > 0:
                out.append((f"manual_shift_{dy:+d}", alt_crop))
        return out[:max_tries]

    def _stack_get_state(self, seat_no: int) -> Dict[str, Any]:
        return self._stack_state_by_seat.setdefault(
            int(seat_no),
            {
                "last_signature": None,
                "last_frame": -1,
                "last_ocr_frame": -1,
                "last_sample_ordinal": -1,
                "last_ocr_sample_ordinal": -1,
                "last_value": None,
                "last_text": "",
                "last_zone_name": "",
                "last_active_frame": -1,
                "missing_streak": 0,
                "stable_value": None,
                "stable_hits": 0,
                "stable_conf": 0.0,
                "is_promoted": False,
                "last_candidate_value": None,
                "last_candidate_score": 0.0,
                "last_candidate_conf": 0.0,
                "last_candidate_frame": -1,
                "same_candidate_streak": 0,
                "blocked_until_frame": -1,
                "overlay_block_streak": 0,
                "overlay_recent_until": -1,
                "last_status": "new",
                "recent_values": [],
            },
        )

    def _action_get_state(self, seat_no: int) -> Dict[str, Any]:
        return self._action_state_by_seat.setdefault(
            int(seat_no),
            {
                "last_signature": None,
                "last_frame": -1,
                "last_text": "",
                "last_action_type": "",
                "last_overlay_frame": -1,
            },
        )

    def _parse_action_label_type(self, text: str) -> Optional[str]:
        if not text:
            return None
        cleaned = re.sub(r"[^A-Za-z0-9]+", "", str(text).upper())
        if not cleaned:
            return None

        alias_map = {
            "ANTE": "ante",
            "AHTE": "ante",
            "ANTEE": "ante",
            "CHECK": "check",
            "CHEK": "check",
            "CALL": "call",
            "CAL": "call",
            "BET": "bet",
            "RAISE": "raise",
            "RAISETO": "raise",
            "FOLD": "fold",
            "ALLIN": "all_in",
            "ALLN": "all_in",
            "AUTO": "auto",
            "SITOUT": "sit_out",
        }
        if cleaned in alias_map:
            return alias_map[cleaned]
        for token, action_type in alias_map.items():
            if token in cleaned and len(cleaned) <= (len(token) + 4):
                return action_type
        return None

    def _coarse_signature(self, crop: Optional[np.ndarray], size: tuple[int, int] = (20, 6)) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        if gray.size == 0:
            return None
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return small.astype(np.float32)

    def _coarse_zone_signature(self, image: np.ndarray, roi: Optional[ROIZone], anchor: str = "frame") -> Optional[np.ndarray]:
        crop = self._crop_roi(image, roi, anchor=anchor)
        return self._coarse_signature(crop)

    def _reset_transition_coarse_state(self) -> None:
        self._nick_coarse_prev_by_seat.clear()
        self._nick_coarse_prev_global.clear()
        self._nick_coarse_event_until_frame = -1
        self._nick_coarse_frame = {}
        self._nick_coarse_chat_event_override = False

    def _update_transition_coarse_scan(self, image: np.ndarray) -> None:
        frame_idx = int(self._current_frame_index)
        prof = self._nick_profile_frame
        self._nick_coarse_frame = {
            "enabled": False,
            "event_active": False,
            "global_change_detected": False,
            "chat_event_override": False,
            "timer_change_detected": False,
            "seat_changes": {},
            "seat_change_reasons": {},
            "sizing_observation_by_seat": {},
        }
        if not (
            self.enable_nick_transition_patch
            and self.enable_nick_transition_coarse_scan
            and self.enable_nick_temporal_cache
            and self.roi_template is not None
        ):
            return
        if prof is not None:
            prof["coarse_scan_frames_count"] = int(prof.get("coarse_scan_frames_count", 0)) + 1

        seat_changes: Dict[int, bool] = {}
        seat_change_reasons: Dict[int, List[str]] = {}
        global_change = False
        chat_event_override = bool(self._nick_coarse_chat_event_override)
        timer_change_detected = False
        roi_change_detected = False

        board_roi = self.roi_template.get_table_region("board_region")
        pot_roi = self.roi_template.get_table_region("pot_text_region")
        if self._manual_global_roi_applied:
            manual_pot_roi = self.roi_template.get_global_zone("pot_value")
            if manual_pot_roi is not None:
                pot_roi = manual_pot_roi
        if pot_roi is None:
            pot_roi = self.roi_template.get_global_zone("pot_value")
        stage_roi = self.roi_template.get_global_zone("stage_color_banner")
        global_specs: List[tuple[str, Optional[ROIZone], float]] = [
            ("board", board_roi, self.nick_coarse_board_delta),
            ("pot", pot_roi, self.nick_coarse_pot_delta),
            ("stage", stage_roi, self.nick_coarse_stage_delta),
        ]
        for tag, roi, thr in global_specs:
            curr_sig = self._coarse_zone_signature(image, roi, anchor="frame")
            prev_sig = self._nick_coarse_prev_global.get(tag)
            delta = self._nick_signature_delta(prev_sig, curr_sig)
            if delta is not None and delta >= thr:
                global_change = True
            self._nick_coarse_prev_global[tag] = curr_sig

        seat_count = len(self.roi_template.seats)
        seat_iterable = range(1, seat_count + 1)
        if self.nick_seat_allowlist:
            seat_iterable = [s for s in seat_iterable if s in self.nick_seat_allowlist]
        for seat_no in seat_iterable:
            zones = self.roi_template.get_all_seat_zones(seat_no)
            if not zones:
                continue
            prev_slot = self._nick_coarse_prev_by_seat.setdefault(
                seat_no,
                {"name": None, "stack": None, "action": None, "timer": None, "action_bet": None},
            )
            seat_changed = False
            reasons: List[str] = []

            if int(seat_no) in self._showdown_overlay_current:
                # Keep the last unobscured signatures while all numeric/text
                # seat zones are covered by the result overlay.
                seat_changes[seat_no] = True
                seat_change_reasons[seat_no] = ["showdown_overlay_occluded"]
                roi_change_detected = True
                continue

            name_sig = self._coarse_zone_signature(image, zones.get("name"), anchor="content")
            name_delta = self._nick_signature_delta(prev_slot.get("name"), name_sig)
            if name_delta is not None and name_delta >= self.nick_coarse_name_delta:
                seat_changed = True
                reasons.append("name")
                roi_change_detected = True
            prev_slot["name"] = name_sig

            stack_zone = zones.get("stack_chips") or zones.get("stack_bb")
            stack_sig = self._coarse_zone_signature(image, stack_zone, anchor="content")
            stack_delta = self._nick_signature_delta(prev_slot.get("stack"), stack_sig)
            if stack_delta is not None and stack_delta >= self.nick_coarse_stack_delta:
                seat_changed = True
                reasons.append("stack")
                roi_change_detected = True
            prev_slot["stack"] = stack_sig

            action_sig = self._coarse_zone_signature(image, zones.get("action_label"), anchor="frame")
            action_delta = self._nick_signature_delta(prev_slot.get("action"), action_sig)
            if action_delta is not None and action_delta >= self.nick_coarse_action_delta:
                seat_changed = True
                reasons.append("action")
                roi_change_detected = True
            prev_slot["action"] = action_sig

            timer_zone = zones.get("action_label") or zones.get("bet_amount_bb")
            timer_sig = self._coarse_zone_signature(image, timer_zone, anchor="frame")
            timer_delta = self._nick_signature_delta(prev_slot.get("timer"), timer_sig)
            if timer_delta is not None and timer_delta >= self.nick_coarse_action_delta:
                seat_changed = True
                if "timer" not in reasons:
                    reasons.append("timer")
                timer_change_detected = True
            prev_slot["timer"] = timer_sig

            # action_bet is a chip sizing area, not an action-type label.  Every
            # seat gets a cheap signature check; local numeric OCR runs only
            # when that signature changes enough to warrant it.
            action_bet_sig = self._coarse_zone_signature(
                image, zones.get("action_bet"), anchor="frame"
            )
            action_bet_delta = self._nick_signature_delta(
                prev_slot.get("action_bet"), action_bet_sig
            )
            prev_slot["action_bet"] = action_bet_sig
            if action_bet_delta is not None:
                self._nick_coarse_frame.setdefault("action_bet_delta_by_seat", {})[
                    seat_no
                ] = float(round(action_bet_delta, 6))
            if zones.get("action_bet") is not None and prof is not None:
                prof["sizing_roi_cheap_checks"] = int(
                    prof.get("sizing_roi_cheap_checks", 0)
                ) + 1
            if (
                action_bet_delta is not None
                and action_bet_delta >= float(self.action_bet_sizing_change_delta)
            ):
                seat_changed = True
                reasons.append("sizing")
                roi_change_detected = True
                sizing_crop = self._crop_roi(
                    image, zones.get("action_bet"), anchor="frame"
                )
                raw_text = ""
                confidence = 0.0
                numeric_candidate: Optional[int] = None
                filtered_reason = "empty_crop"
                if sizing_crop is not None and sizing_crop.size > 0:
                    sizing_ocr = self._ocr_read(
                        self._remap_content_bbox(sizing_crop, mode="numeric"),
                        mode="numeric",
                        entity="sizing",
                    )
                    raw_text = str(sizing_ocr.text or "")
                    confidence = float(sizing_ocr.confidence or 0.0)
                    value, _normalized, numeric_meta = self._normalize_stack_numeric_candidate(
                        raw_text,
                        "stack_chips",
                    )
                    filtered_reason = str(numeric_meta.get("filtered_reason") or "")
                    if value is not None and int(round(float(value))) > 0:
                        numeric_candidate = int(round(float(value)))
                    if numeric_candidate is not None and not self._sizing_numeric_grouping_valid(
                        raw_text
                    ):
                        numeric_candidate = None
                        filtered_reason = "invalid_numeric_grouping"
                    if prof is not None:
                        prof["sizing_ocr_calls"] = int(prof.get("sizing_ocr_calls", 0)) + 1
                        self._nick_profile_bump_counter(
                            prof, "sizing_ocr_calls_by_seat", str(seat_no)
                        )
                        if numeric_candidate is not None:
                            prof["sizing_ocr_success"] = int(
                                prof.get("sizing_ocr_success", 0)
                            ) + 1
                            self._nick_profile_bump_counter(
                                prof, "sizing_ocr_success_by_seat", str(seat_no)
                            )
                self._nick_coarse_frame.setdefault(
                    "sizing_observation_by_seat", {}
                )[seat_no] = {
                    "seat": int(seat_no),
                    "timestamp_frame_index": int(frame_idx),
                    "raw_text": raw_text,
                    "numeric_candidate": numeric_candidate,
                    "confidence": float(round(confidence, 4)),
                    "status": "READ" if numeric_candidate is not None else "UNRESOLVED",
                    "filtered_reason": filtered_reason,
                }

            seat_changes[seat_no] = seat_changed
            seat_change_reasons[seat_no] = reasons

        cold_start = frame_idx <= 1
        any_change = bool(global_change or chat_event_override or any(seat_changes.values()) or cold_start)
        if any_change:
            self._nick_coarse_event_until_frame = frame_idx + int(self.nick_transition_event_window)
        event_active = frame_idx <= int(self._nick_coarse_event_until_frame)

        self._nick_coarse_frame = {
            "enabled": True,
            "event_active": bool(event_active),
            "global_change_detected": bool(global_change),
            "chat_event_override": bool(chat_event_override),
            "timer_change_detected": bool(timer_change_detected),
            "seat_changes": seat_changes,
            "seat_change_reasons": seat_change_reasons,
            "action_bet_delta_by_seat": dict(
                self._nick_coarse_frame.get("action_bet_delta_by_seat") or {}
            ),
            "sizing_observation_by_seat": dict(
                self._nick_coarse_frame.get("sizing_observation_by_seat") or {}
            ),
        }

        if prof is not None:
            if any_change:
                prof["coarse_scan_change_detected_count"] = int(prof.get("coarse_scan_change_detected_count", 0)) + 1
            if event_active:
                prof["coarse_scan_event_active_count"] = int(prof.get("coarse_scan_event_active_count", 0)) + 1
            if (not event_active) and self.enable_nick_transition_coarse_scan:
                prof["idle_light_mode_frames_count"] = int(prof.get("idle_light_mode_frames_count", 0)) + 1
            if chat_event_override:
                prof["idle_wake_by_chat_count"] = int(prof.get("idle_wake_by_chat_count", 0)) + 1
            if timer_change_detected:
                prof["idle_wake_by_timer_count"] = int(prof.get("idle_wake_by_timer_count", 0)) + 1
            if global_change or roi_change_detected:
                prof["idle_wake_by_roi_count"] = int(prof.get("idle_wake_by_roi_count", 0)) + 1

    def parse(
        self,
        image_path: str,
        frame_index: int = 0,
        import_job_id: Optional[str] = None
    ) -> FrameResult:
        """Parse a single screenshot.

        Args:
            image_path: Path to screenshot file
            frame_index: Optional frame index for logging
            import_job_id: Optional import job ID for tracing

        Returns:
            FrameResult with all parsed data
        """
        start_time = time.time()

        # Initialize result
        result = FrameResult()
        result.parser_meta.image_path = image_path
        result.parser_meta.frame_index = frame_index

        # Load ROI template if not loaded
        if self.roi_template is None:
            try:
                self.roi_template = load_roi_template(self.roi_template_path)
                result.parser_meta.roi_template_id = self.roi_template.template_id
            except FileNotFoundError as e:
                result.add_failed_field("roi_template")
                result.confidence.overall = 0.0
                return result

        # Load image
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Cannot load image: {image_path}")
        except Exception as e:
            result.add_failed_field("image")
            result.confidence.overall = 0.0
            return result

        self._select_roi_template_for_image(image)
        if self.roi_template is not None:
            result.parser_meta.roi_template_id = self.roi_template.template_id
        result.parser_meta.manual_roi_debug = dict(self._manual_roi_runtime_debug or {})
        for code in self._manual_roi_warning_codes:
            if code and code not in result.parser_meta.warnings:
                result.parser_meta.warnings.append(code)

        # Calculate hash
        result.parser_meta.image_hash = self._compute_file_hash(image_path)
        self._current_frame_index = frame_index
        self._frame_parse_ordinal += 1
        self._current_frame_hash = result.parser_meta.image_hash
        self.state_aware.begin_frame(frame_index)
        self._state_hand_changed_this_frame = False
        self._state_chat_decision = None
        self._nick_profile_frame = self._new_nick_profile_frame() if self.enable_nick_latency_profile else None
        self._chat_roi_runtime_debug = {}
        self._nick_coarse_chat_event_override = False
        if self._nick_profile_frame is not None:
            self._nick_profile_frame["manual_roi_warning_count"] = int(len(self._manual_roi_warning_codes or []))

        # Init debug session
        if self.debug_writer:
            self.debug_writer.init_session(result.parser_meta.image_hash)

        self._parse_hand_number(image, result)
        if result.table_context.hand_number_boundary_emitted:
            self._reset_visual_card_state()
            self.table_visual_event_detector.reset()
            self.showdown_occurrence_tracker.reset()
            self._showdown_overlay_current.clear()
            self._showdown_overlay_released_seats.clear()
            self._card_participants.clear()
            self._card_folded_players.clear()
            self._card_all_in_players.clear()
            self._card_result_seen = False
        self._parse_visual_board(image, result)
        self._parse_table_visual_events(image, result)

        # Parse all sections
        # Chat-first: parse chat region first if available
        if self.roi_template.is_chat_first:
            self._parse_chat_region(image, result)
            self._enforce_visual_street(result)
            self._state_hand_changed_this_frame = self.state_aware.observe_events(
                result.table_context.chat_events
            )
            if (
                self._state_hand_changed_this_frame
                and not result.table_context.hand_number_boundary_emitted
            ):
                # A chat/event HandEpoch boundary is authoritative even when
                # hand-number OCR is temporarily unavailable. Clear stale
                # card state and re-observe this frame's (normally empty)
                # board instead of leaking the previous hand.
                self._reset_visual_card_state()
                self.table_visual_event_detector.reset()
                result.table_context.table_visual_events = []
                self.showdown_occurrence_tracker.reset()
                self._showdown_overlay_current.clear()
                self._showdown_overlay_released_seats.clear()
                self._card_participants.clear()
                self._card_folded_players.clear()
                self._card_all_in_players.clear()
                self._card_result_seen = False
                # The event boundary can be visible in chat while the table is
                # still rendering the previous hand's board.  Do not seed the
                # new hand with that stale boundary-frame image.  The next
                # independent frame may start the normal two-frame presence
                # consensus again.
                result.table_context.street = "preflop"
                result.table_context.physical_board_street = "preflop"
                result.table_context.flop_present = False
                result.table_context.turn_present = False
                result.table_context.river_present = False
                result.table_context.board = []
                result.table_context.flop = []
                result.table_context.turn = None
                result.table_context.river = None
                result.table_context.board_slots = self.visual_card_state.board_slot_records()
                result.table_context.board_confidence = 0.0
                result.table_context.board_source = None
                for event in result.table_context.chat_events:
                    if isinstance(event, dict):
                        event.pop("physical_board_street", None)
                        event.pop("physical_board_evidence_source", None)
                result.parser_meta.visual_cards_debug["board"] = {
                    "hand": result.table_context.hand_number,
                    "street": "preflop",
                    "presence": {"flop": False, "turn": False, "river": False},
                    "slots": dict(result.table_context.board_slots),
                    "quarantined_boundary_frame": True,
                    "quarantine_reason": "chat_epoch_boundary_before_clean_table_frame",
                    "source": None,
                }
            self._nick_coarse_chat_event_override = bool(
                result.table_context.chat_new_lines or result.table_context.chat_first_seen_lines
            )

        central_phase = self.central_ante_pot_reader.update_phase(
            events=result.table_context.chat_events,
            street=result.table_context.street,
            new_hand_boundary=bool(
                result.table_context.hand_number_boundary_emitted
                or self._state_hand_changed_this_frame
            ),
            betting_round_closed=any(
                bool(event.get("betting_round_closed"))
                for event in result.table_context.chat_events
                if isinstance(event, dict)
            ),
        )
        self._parse_ante(
            image,
            result,
            checkpoint_due=bool(central_phase.get("checkpoint_due")),
            phase_debug=central_phase,
        )
        result.table_context.pot_observation_street = str(
            central_phase.get("checkpoint_street") or result.table_context.street
        ).lower()
        result.table_context.pot_observation_round_closed = bool(
            central_phase.get("checkpoint_due")
        )
        
        # Table parsing (support role in chat-first mode)
        self._parse_table_context(image, result)
        self._parse_tournament_context(image, result)
        self._parse_stage(image, result)
        self._prepare_nick_temporal_state(
            result,
            hand_changed=self._state_hand_changed_this_frame,
        )
        self._parse_showdown_overlays(image, result)
        self._update_transition_coarse_scan(image)
        self._parse_seats(image, result)
        self._parse_shown_cards(image, result)
        
        # Build seat map from parsed data
        self._build_seat_map(result)
        self._finalize_showdown_observations(result)
        if isinstance(self._chat_state, dict):
            known = dict(self._chat_state.get("known_nicks_map") or {})
            for seat_no, nick in (result.table_context.seat_map or {}).items():
                try:
                    s_no = int(seat_no)
                except Exception:
                    continue
                nick_val = str(nick or "").strip()
                if nick_val:
                    known[s_no] = nick_val
            self._chat_state["known_nicks_map"] = known

        # Recalculate overall confidence
        result.recalculate_overall_confidence()

        # Set timing
        result.parser_meta.parse_duration_ms = int((time.time() - start_time) * 1000)
        result.parser_meta.vision_stats = self.vision_pipeline.get_stats()
        action_bet_deltas = dict(
            (self._nick_coarse_frame or {}).get("action_bet_delta_by_seat") or {}
        )
        sizing_observations = dict(
            (self._nick_coarse_frame or {}).get("sizing_observation_by_seat") or {}
        )
        stack_watch_by_seat: Dict[int, Dict[str, Any]] = {}
        coarse_reasons_by_seat = dict(
            (self._nick_coarse_frame or {}).get("seat_change_reasons") or {}
        )
        for seat_no, stack_state in self._stack_state_by_seat.items():
            if int(stack_state.get("last_frame", -1) or -1) != int(frame_index):
                continue
            status = str(stack_state.get("last_status") or "")
            stack_watch_by_seat[int(seat_no)] = {
                "changed": "stack" in {
                    str(reason)
                    for reason in list(coarse_reasons_by_seat.get(seat_no) or [])
                },
                "ocr_ran": int(stack_state.get("last_ocr_frame", -1) or -1)
                == int(frame_index),
                "cache_reused": status
                in {
                    "cache_reuse",
                    "transition_candidate_reuse",
                    "history_candidate_reuse",
                    "smoothing_recovery",
                },
                "confidence": float(stack_state.get("stable_conf", 0.0) or 0.0),
                "status": status,
            }
        result.parser_meta.action_bet_debug = {
            "source": "manual_action_bet_sizing_read_on_change",
            "semantics": "chip_sizing_not_action_type",
            "ocr_used": bool(sizing_observations),
            "frame_index": int(frame_index),
            "delta_by_seat": action_bet_deltas,
            "sizing_observation_by_seat": sizing_observations,
            "stack_watch_by_seat": stack_watch_by_seat,
        }
        if self._nick_profile_enabled():
            result.parser_meta.nick_profile = self._nick_profile_finalize()

        # Save debug artifacts
        if self.debug_writer:
            self._save_debug_artifacts(image, result)

        return result

    def _enforce_visual_street(self, result: FrameResult) -> None:
        """Publish physical board evidence without bypassing the street gate.

        Betting-round closure, adjacency and pending responders remain the
        HandAssembler/primary-betting layer's responsibility.  Visual board
        presence can corroborate a transition, but cannot rewrite an action's
        authoritative street or delete a conflicting marker.
        """
        physical_street = result.table_context.physical_board_street
        for event in result.table_context.chat_events:
            if isinstance(event, dict):
                event["physical_board_street"] = physical_street
                event["physical_board_evidence_source"] = PRESENCE_SOURCE

    def _compute_file_hash(self, path: str) -> str:
        """Compute MD5 hash of file."""
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:12]

    def _crop_roi(self, image: np.ndarray, roi: Optional[ROIZone], anchor: str = "frame") -> Optional[np.ndarray]:
        """Crop image to ROI zone."""
        rect = self._resolve_roi_rect(image, roi, anchor=anchor)
        if rect is None:
            return None
        x1, y1, x2, y2 = rect
        return image[y1:y2, x1:x2]

    def _get_content_bbox(self, image: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """Detect main non-black content bbox for letterboxed/cropped frames."""
        img_h, img_w = image.shape[:2]
        key = (img_h, img_w, int(image[0, 0, 0]) if image.size else 0)
        if key in self._content_bbox_cache:
            return self._content_bbox_cache[key]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        ys, xs = np.where(gray > 4)
        if len(xs) < 100:
            self._content_bbox_cache[key] = None
            return None

        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        area_ratio = (bw * bh) / float(img_w * img_h)
        if area_ratio < 0.25:
            self._content_bbox_cache[key] = None
            return None

        bbox = (x1, y1, x2 + 1, y2 + 1)
        self._content_bbox_cache[key] = bbox
        return bbox

    def _resolve_roi_rect(self, image: np.ndarray, roi: Optional[ROIZone], anchor: str = "frame") -> Optional[tuple[int, int, int, int]]:
        """Resolve ROI coordinates to frame coordinates with template scaling."""
        if roi is None or not roi.is_valid():
            return None
        img_h, img_w = image.shape[:2]
        ref = getattr(self.roi_template, "resolution", {}) if self.roi_template else {}
        ref_w = int(ref.get("width", img_w)) if isinstance(ref, dict) else img_w
        ref_h = int(ref.get("height", img_h)) if isinstance(ref, dict) else img_h
        if ref_w <= 0:
            ref_w = img_w
        if ref_h <= 0:
            ref_h = img_h

        # Use content-anchored remap only when frame resolution differs from template reference.
        # If resolution already matches template, content remap can shift ROIs away from target text.
        use_content_anchor = anchor == "content" and (img_w != ref_w or img_h != ref_h)
        bbox = self._get_content_bbox(image) if use_content_anchor else None
        if bbox is not None:
            bx1, by1, bx2, by2 = bbox
            bw = max(1, bx2 - bx1)
            bh = max(1, by2 - by1)
            x = bx1 + int(round((roi.x / ref_w) * bw))
            y = by1 + int(round((roi.y / ref_h) * bh))
            w = max(1, int(round((roi.w / ref_w) * bw)))
            h = max(1, int(round((roi.h / ref_h) * bh)))
        else:
            sx = img_w / ref_w
            sy = img_h / ref_h
            x = int(round(roi.x * sx))
            y = int(round(roi.y * sy))
            w = max(1, int(round(roi.w * sx)))
            h = max(1, int(round(roi.h * sy)))

        x1 = max(0, min(img_w, x))
        y1 = max(0, min(img_h, y))
        x2 = max(x1, min(img_w, x + w))
        y2 = max(y1, min(img_h, y + h))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _select_roi_template_for_image(self, image: np.ndarray) -> None:
        """Switch ROI template by exact resolution when dedicated template exists."""
        h, w = image.shape[:2]
        key = (w, h)
        self._reset_manual_roi_runtime_state()
        if key in self._roi_templates_by_resolution:
            self.roi_template = self._roi_templates_by_resolution[key]
            self._apply_manual_nick_roi_override(image)
            self._apply_manual_seat_roi_override(image)
            return

        candidate_paths = [
            self.roi_template_path,
            "roi-template-1357x697.json",
            "roi-template-1920x1080.json",
        ]
        for p in candidate_paths:
            path = Path(p)
            if not path.exists():
                continue
            try:
                tpl = load_roi_template(str(path))
                ref = tpl.resolution if isinstance(tpl.resolution, dict) else {}
                rw = int(ref.get("width", 0))
                rh = int(ref.get("height", 0))
                if rw > 0 and rh > 0:
                    self._roi_templates_by_resolution[(rw, rh)] = tpl
            except Exception:
                continue

        if key in self._roi_templates_by_resolution:
            self.roi_template = self._roi_templates_by_resolution[key]
            self._apply_manual_nick_roi_override(image)
            self._apply_manual_seat_roi_override(image)

    def _is_unified_manual_roi(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return isinstance(payload, dict) and isinstance(payload.get("seats"), dict)

    def _reset_manual_roi_runtime_state(self) -> None:
        self._manual_stack_roi_active = False
        self._manual_stack_roi_seats.clear()
        self._manual_stack_fallback_zone_by_seat.clear()
        self._manual_nick_roi_applied = False
        self._manual_nick_roi_source_file = ""
        self._manual_seat_roi_applied = False
        self._manual_seat_roi_source_file = ""
        self._manual_chat_roi_applied = False
        self._manual_chat_roi_source_file = ""
        self._manual_chat_roi_source_key = ""
        self._manual_chat_roi_source_scope = ""
        self._manual_global_roi_applied = False
        self._manual_global_roi_source_file = ""
        self._manual_roi_source_file = ""
        self._manual_roi_unified_source_used = False
        self._manual_roi_warning_codes = []
        self._manual_roi_runtime_debug = {}
        self._chat_roi_runtime_debug = {}
        self._manual_unified_source_checked = False
        self._manual_unified_source_path: Optional[Path] = None
        self._manual_unified_source_scope = ""
        self._manual_unified_source_payload: Dict[str, Any] = {}

    def _register_manual_roi_warning(self, code: str) -> None:
        normalized = str(code or "").strip()
        if not normalized:
            return
        if normalized not in self._manual_roi_warning_codes:
            self._manual_roi_warning_codes.append(normalized)

    def _resolve_unified_manual_source(self) -> tuple[Optional[Path], Dict[str, Any], str]:
        if getattr(self, "_manual_unified_source_checked", False):
            return self._manual_unified_source_path, dict(self._manual_unified_source_payload or {}), str(self._manual_unified_source_scope or "")

        self._manual_unified_source_checked = True
        candidates: List[tuple[str, Path]] = []
        seen: set[str] = set()
        for scope, raw_path in (
            ("manual_seat_roi_path", self.manual_seat_roi_path),
            ("manual_nick_roi_path", self.manual_nick_roi_path),
            ("default_manual_table_roi_path", str(DEFAULT_MANUAL_TABLE_ROI_PATH)),
        ):
            p = Path(str(raw_path or ""))
            key = self._path_for_report(p)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((scope, p))

        for scope, path in candidates:
            if not path.exists():
                continue
            if not self._is_unified_manual_roi(path):
                continue
            try:
                payload = load_manual_table_roi(path)
            except Exception as exc:
                self._register_manual_roi_warning(f"manual_roi_unified_load_error:{type(exc).__name__}")
                continue
            self._manual_unified_source_path = path
            self._manual_unified_source_scope = scope
            self._manual_unified_source_payload = dict(payload or {})
            return path, dict(self._manual_unified_source_payload), scope
        return None, {}, ""

    def _finalize_manual_roi_runtime_debug(self) -> None:
        self._manual_roi_runtime_debug = {
            "unified_source_required": bool(self.require_unified_manual_roi_1920),
            "unified_source_used": bool(self._manual_roi_unified_source_used),
            "source_file": str(self._manual_roi_source_file or ""),
            "source_scope": str(getattr(self, "_manual_unified_source_scope", "") or ""),
            "nick_applied": bool(self._manual_nick_roi_applied),
            "seat_applied": bool(self._manual_seat_roi_applied),
            "chat_applied": bool(self._manual_chat_roi_applied),
            "global_applied": bool(self._manual_global_roi_applied),
            "warnings": list(self._manual_roi_warning_codes or []),
        }

    def _apply_manual_nick_roi_override(self, image: np.ndarray) -> None:
        """Apply manual nick ROI, preferring unified source-of-truth config."""
        if not self.enable_manual_nick_roi_override:
            self._finalize_manual_roi_runtime_debug()
            return
        if self.roi_template is None:
            self._finalize_manual_roi_runtime_debug()
            return
        if not is_supported_template(self.roi_template):
            self._finalize_manual_roi_runtime_debug()
            return
        img_h, img_w = image.shape[:2]
        if (img_w, img_h) != SUPPORTED_RESOLUTION:
            self._finalize_manual_roi_runtime_debug()
            return

        unified_path, unified_payload, unified_scope = self._resolve_unified_manual_source()
        if unified_path is not None:
            nick_rois = extract_nick_rois(unified_payload)
            if nick_rois:
                apply_manual_nick_roi_to_template(self.roi_template, nick_rois)
                self._manual_nick_roi_applied = True
                self._manual_nick_roi_source_file = self._path_for_report(unified_path)
                self._manual_roi_source_file = self._manual_nick_roi_source_file
                self._manual_roi_unified_source_used = True
            else:
                self._register_manual_roi_warning("manual_roi_nick_missing")
            self._finalize_manual_roi_runtime_debug()
            return

        if self.require_unified_manual_roi_1920:
            self._register_manual_roi_warning("manual_roi_unified_source_missing")
            self._finalize_manual_roi_runtime_debug()
            return

        path = Path(self.manual_nick_roi_path)
        if not path.exists():
            self._register_manual_roi_warning("manual_nick_roi_file_missing")
            self._finalize_manual_roi_runtime_debug()
            return
        try:
            rois = load_manual_nick_roi(path)
        except Exception as exc:
            self._register_manual_roi_warning(f"manual_nick_roi_load_error:{type(exc).__name__}")
            self._finalize_manual_roi_runtime_debug()
            return
        if not rois:
            self._register_manual_roi_warning("manual_nick_roi_empty")
            self._finalize_manual_roi_runtime_debug()
            return
        apply_manual_nick_roi_to_template(self.roi_template, rois)
        self._manual_nick_roi_applied = True
        self._manual_nick_roi_source_file = self._path_for_report(path)
        self._manual_roi_source_file = self._manual_nick_roi_source_file
        self._register_manual_roi_warning("manual_roi_legacy_nick_source_used")
        self._finalize_manual_roi_runtime_debug()

    def _apply_manual_seat_roi_override(self, image: np.ndarray) -> None:
        """Apply manual seat/chat/global ROI, preferring unified source-of-truth config."""
        if not self.enable_manual_seat_roi_override:
            self._finalize_manual_roi_runtime_debug()
            return
        if self.roi_template is None:
            self._finalize_manual_roi_runtime_debug()
            return
        if not is_supported_seat_template(self.roi_template):
            self._finalize_manual_roi_runtime_debug()
            return
        img_h, img_w = image.shape[:2]
        if (img_w, img_h) != SUPPORTED_RESOLUTION:
            self._finalize_manual_roi_runtime_debug()
            return

        unified_path, unified_payload, unified_scope = self._resolve_unified_manual_source()
        if unified_path is not None:
            fallback_zones: Dict[int, ROIZone] = {}
            for seat_no in range(1, len(self.roi_template.seats) + 1):
                zones = self.roi_template.get_all_seat_zones(seat_no)
                zone = zones.get("stack_chips") or zones.get("stack_bb")
                if zone is not None:
                    fallback_zones[int(seat_no)] = ROIZone(
                        name=str(zone.name),
                        x=int(zone.x),
                        y=int(zone.y),
                        w=int(zone.w),
                        h=int(zone.h),
                        type=str(zone.type),
                        notes=str(zone.notes),
                    )

            seat_rois = extract_seat_zone_rois(unified_payload)
            chat_rois = extract_chat_rois(unified_payload)
            global_rois = extract_global_rois(unified_payload)

            if seat_rois:
                apply_manual_seat_roi_to_template(self.roi_template, seat_rois)
                self._manual_stack_roi_seats = {
                    int(seat_no)
                    for seat_no, seat_data in seat_rois.items()
                    if isinstance(seat_data, dict) and "stack_chips" in seat_data
                }
                self._manual_seat_roi_applied = True
                self._manual_seat_roi_source_file = self._path_for_report(unified_path)
                self._manual_stack_roi_active = bool(self._manual_stack_roi_seats)
                if self._manual_stack_roi_active:
                    self._manual_stack_fallback_zone_by_seat = fallback_zones
            else:
                self._register_manual_roi_warning("manual_roi_seat_missing")

            if chat_rois:
                apply_manual_chat_roi_to_template(self.roi_template, chat_rois)
                self._manual_chat_roi_applied = True
                self._manual_chat_roi_source_file = self._path_for_report(unified_path)
                self._manual_chat_roi_source_key = "chat.chat_log"
                self._manual_chat_roi_source_scope = str(unified_scope or "unified_manual_roi")
            else:
                self._register_manual_roi_warning("manual_roi_chat_missing")

            if global_rois:
                apply_manual_global_roi_to_template(self.roi_template, global_rois)
                self._manual_global_roi_applied = True
                self._manual_global_roi_source_file = self._path_for_report(unified_path)
            else:
                self._register_manual_roi_warning("manual_roi_global_missing")

            self._manual_roi_source_file = self._path_for_report(unified_path)
            self._manual_roi_unified_source_used = True
            self._finalize_manual_roi_runtime_debug()
            return

        if self.require_unified_manual_roi_1920:
            self._register_manual_roi_warning("manual_roi_unified_source_missing")
            self._finalize_manual_roi_runtime_debug()
            return

        path = Path(self.manual_seat_roi_path)
        if not path.exists():
            self._register_manual_roi_warning("manual_seat_roi_file_missing")
            self._finalize_manual_roi_runtime_debug()
            return
        try:
            rois = load_manual_seat_roi(path)
        except Exception as exc:
            self._register_manual_roi_warning(f"manual_seat_roi_load_error:{type(exc).__name__}")
            self._finalize_manual_roi_runtime_debug()
            return
        if rois:
            fallback_zones = {}
            for seat_no in range(1, len(self.roi_template.seats) + 1):
                zones = self.roi_template.get_all_seat_zones(seat_no)
                zone = zones.get("stack_chips") or zones.get("stack_bb")
                if zone is not None:
                    fallback_zones[int(seat_no)] = ROIZone(
                        name=str(zone.name),
                        x=int(zone.x),
                        y=int(zone.y),
                        w=int(zone.w),
                        h=int(zone.h),
                        type=str(zone.type),
                        notes=str(zone.notes),
                    )
            apply_manual_seat_roi_to_template(self.roi_template, rois)
            self._manual_stack_roi_seats = {
                int(seat_no)
                for seat_no, seat_rois in rois.items()
                if isinstance(seat_rois, dict) and ("stack_chips" in seat_rois or "stack_bb" in seat_rois)
            }
            self._manual_seat_roi_applied = True
            self._manual_seat_roi_source_file = self._path_for_report(path)
            self._manual_stack_roi_active = bool(self._manual_stack_roi_seats)
            if self._manual_stack_roi_active:
                self._manual_stack_fallback_zone_by_seat = fallback_zones
        else:
            self._register_manual_roi_warning("manual_seat_roi_empty")

        chat_rois, chat_meta = self._resolve_runtime_manual_chat_rois()
        if chat_rois:
            apply_manual_chat_roi_to_template(self.roi_template, chat_rois)
            self._manual_chat_roi_applied = True
            self._manual_chat_roi_source_file = str(chat_meta.get("source_file", "") or "")
            self._manual_chat_roi_source_key = str(chat_meta.get("source_key", "") or "")
            self._manual_chat_roi_source_scope = str(chat_meta.get("source_scope", "") or "")
        else:
            self._register_manual_roi_warning("manual_chat_roi_empty")
        self._manual_roi_source_file = self._manual_seat_roi_source_file or self._manual_chat_roi_source_file
        self._register_manual_roi_warning("manual_roi_legacy_seat_source_used")
        self._finalize_manual_roi_runtime_debug()

    def _path_for_report(self, path: Path) -> str:
        try:
            return str(path.resolve())
        except Exception:
            return str(path)

    def _resolve_runtime_manual_chat_rois(self) -> tuple[Dict[str, tuple[int, int, int, int]], Dict[str, Any]]:
        """Resolve chat manual ROI source at runtime (seat-path first, then nick-path)."""
        candidates: List[tuple[str, Path]] = []
        seen: set[str] = set()
        for scope, raw_path in (
            ("manual_seat_roi_path", self.manual_seat_roi_path),
            ("manual_nick_roi_path", self.manual_nick_roi_path),
        ):
            p = Path(str(raw_path or ""))
            key = self._path_for_report(p)
            if key in seen:
                continue
            seen.add(key)
            candidates.append((scope, p))

        errors: List[Dict[str, str]] = []
        for scope, path in candidates:
            if not path.exists():
                continue
            try:
                chat_rois = load_manual_chat_roi(path)
            except Exception as exc:
                errors.append(
                    {
                        "scope": scope,
                        "path": self._path_for_report(path),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if chat_rois:
                return (
                    chat_rois,
                    {
                        "source_scope": scope,
                        "source_file": self._path_for_report(path),
                        "source_key": "chat.chat_log",
                        "errors": errors,
                    },
                )

        return (
            {},
            {
                "source_scope": "",
                "source_file": "",
                "source_key": "",
                "errors": errors,
            },
        )

    def _collect_chat_roi_warning_codes(self) -> List[str]:
        codes: List[str] = list(self._manual_roi_warning_codes or [])
        if self._manual_seat_roi_applied and not self._manual_chat_roi_applied:
            codes.append("seat_override_applied_without_chat_override")
        if (
            self._manual_seat_roi_applied
            and self._manual_chat_roi_applied
            and self._manual_chat_roi_source_file
            and self._manual_seat_roi_source_file
            and self._manual_chat_roi_source_file != self._manual_seat_roi_source_file
        ):
            codes.append("seat_and_chat_manual_sources_differ")
        dedup: List[str] = []
        for c in codes:
            if c and c not in dedup:
                dedup.append(c)
        return dedup

    def _resolve_chat_roi_runtime(self, image: np.ndarray) -> Dict[str, Any]:
        """Resolve effective chat ROI metadata + frame rect for OCR/overlay/debug."""
        chat_zone_name = "chat_log" if self.roi_template.get_chat_region("chat_log") is not None else "chat_feed"
        chat_roi = self.roi_template.get_chat_region(chat_zone_name)
        warnings = self._collect_chat_roi_warning_codes()
        source_type = "template"
        source_file = self._path_for_report(Path(self.roi_template_path))
        source_key = f"chat_regions.{chat_zone_name}"
        source_scope = "roi_template"
        if self._manual_chat_roi_applied:
            source_type = "manual_override"
            source_file = str(self._manual_chat_roi_source_file or source_file)
            source_key = str(self._manual_chat_roi_source_key or "chat.chat_log")
            source_scope = str(self._manual_chat_roi_source_scope or "manual_seat_roi_path")
        elif "seat_override_applied_without_chat_override" in warnings:
            source_type = "template_fallback_missing_manual_chat_override"

        rect = self._resolve_roi_rect(image, chat_roi, anchor="frame") if chat_roi is not None else None
        coords: Dict[str, int] = {}
        if rect is not None:
            x1, y1, x2, y2 = rect
            coords = {
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "w": int(max(0, x2 - x1)),
                "h": int(max(0, y2 - y1)),
            }

        return {
            "source_type": source_type,
            "source_scope": source_scope,
            "source_file": source_file,
            "source_key": source_key,
            "zone_name": chat_zone_name,
            "coordinates": coords,
            "warnings": warnings,
            "available": bool(rect is not None),
        }

    def _remap_content_bbox(self, crop: Optional[np.ndarray], mode: str = "text") -> Optional[np.ndarray]:
        """Tighten OCR crop to text-like content inside the ROI; fallback to original crop."""
        if crop is None or crop.size == 0:
            return crop
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        h, w = gray.shape[:2]
        if h < 8 or w < 8:
            return crop

        # Weak-signal ROI: keep original crop to avoid destructive remap.
        if float(np.std(gray)) < 8.0:
            return crop

        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        lap = cv2.convertScaleAbs(cv2.Laplacian(blur, cv2.CV_16S, ksize=3))
        lap_thr = np.percentile(lap, 85)
        signal = (lap >= lap_thr).astype(np.uint8) * 255

        if mode == "numeric":
            _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            inv = cv2.bitwise_not(otsu)
            fg = otsu if np.mean(otsu == 255) < np.mean(inv == 255) else inv
            signal = cv2.bitwise_or(signal, fg)
            kernel = np.ones((2, 2), np.uint8)
        else:
            hi = (blur >= np.percentile(blur, 78)).astype(np.uint8) * 255
            signal = cv2.bitwise_or(signal, hi)
            kernel = np.ones((3, 3), np.uint8)

        signal = cv2.morphologyEx(signal, cv2.MORPH_CLOSE, kernel, iterations=1)
        ys, xs = np.where(signal > 0)
        if len(xs) < 10:
            return crop

        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())

        bbox_area = (x2 - x1 + 1) * (y2 - y1 + 1)
        ratio = bbox_area / float(h * w)
        if ratio < 0.05 or ratio > 0.95:
            return crop

        pad_x = max(2, int(0.05 * w))
        pad_y = max(2, int(0.12 * h))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x + 1)
        y2 = min(h, y2 + pad_y + 1)
        if x2 <= x1 or y2 <= y1:
            return crop
        return crop[y1:y2, x1:x2]

    def export_problem_roi_artifacts(self, image_path: str, frame_name: str, output_dir: str) -> List[Dict[str, Any]]:
        """Export crops/overlay for players_left + seat name/stack zones for debug evidence."""
        if self.roi_template is None:
            self.roi_template = load_roi_template(self.roi_template_path)

        image = cv2.imread(image_path)
        if image is None:
            return []
        self._select_roi_template_for_image(image)

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        frame_stem = Path(frame_name).stem
        frame_dir = out_root / frame_stem
        frame_dir.mkdir(parents=True, exist_ok=True)

        overlay = image.copy()
        artifacts: List[Dict[str, Any]] = []

        def crop_metrics(c: Optional[np.ndarray]) -> Dict[str, Any]:
            if c is None or c.size == 0:
                return {"mean": 0.0, "std": 0.0, "edge_density": 0.0, "shape": [0, 0]}
            gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if len(c.shape) == 3 else c
            edges = cv2.Canny(gray, 60, 140)
            return {
                "mean": round(float(np.mean(gray)), 2),
                "std": round(float(np.std(gray)), 2),
                "edge_density": round(float(np.mean(edges > 0)), 4),
                "shape": [int(gray.shape[0]), int(gray.shape[1])],
            }

        def export_zone(group: str, zone_name: str, roi: Optional[ROIZone], mode: str, seat_no: Optional[int] = None) -> None:
            anchor = "content" if group in ("players_left", "seat_name", "seat_stack") else "frame"
            rect = self._resolve_roi_rect(image, roi, anchor=anchor)
            if rect is None:
                return
            x1, y1, x2, y2 = rect
            raw = image[y1:y2, x1:x2]
            remap = self._remap_content_bbox(raw, mode=mode)

            seat_tag = f"_seat{seat_no}" if seat_no is not None else ""
            base = f"{frame_stem}{seat_tag}_{zone_name}"
            raw_path = frame_dir / f"{base}_raw.png"
            remap_path = frame_dir / f"{base}_remap.png"
            cv2.imwrite(str(raw_path), raw)
            if remap is not None and remap.size > 0:
                cv2.imwrite(str(remap_path), remap)

            color = (0, 255, 255) if group == "players_left" else ((0, 255, 0) if group == "seat_name" else (255, 180, 0))
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{group}:{seat_no}" if seat_no is not None else group
            cv2.putText(overlay, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            ocr_crop = remap if remap is not None and remap.size > 0 else raw
            ocr = self._ocr_read(ocr_crop, mode=mode, entity=group)

            artifacts.append({
                "frame": frame_name,
                "group": group,
                "seat_no": seat_no,
                "zone_name": zone_name,
                "mode": mode,
                "raw_path": str(raw_path),
                "remap_path": str(remap_path) if remap is not None and remap.size > 0 else None,
                "raw_metrics": crop_metrics(raw),
                "remap_metrics": crop_metrics(remap),
                "ocr_text": ocr.text or "",
                "ocr_confidence": ocr.confidence,
            })

        pl_roi = self.roi_template.get_global_zone("players_left")
        export_zone("players_left", "players_left", pl_roi, mode="numeric")

        for seat in self.roi_template.seats:
            seat_no = seat.get("seat_no")
            if not seat_no:
                continue
            zones = self.roi_template.get_all_seat_zones(seat_no)
            export_zone("seat_name", "name", zones.get("name"), mode="text", seat_no=seat_no)
            if "stack_chips" in zones:
                export_zone("seat_stack", "stack_chips", zones.get("stack_chips"), mode="numeric", seat_no=seat_no)
            elif "stack_bb" in zones:
                export_zone("seat_stack", "stack_bb", zones.get("stack_bb"), mode="numeric", seat_no=seat_no)

        chat_runtime = self._resolve_chat_roi_runtime(image)
        chat_coords = dict(chat_runtime.get("coordinates") or {})
        if chat_coords:
            x1 = int(chat_coords.get("x1", 0))
            y1 = int(chat_coords.get("y1", 0))
            x2 = int(chat_coords.get("x2", 0))
            y2 = int(chat_coords.get("y2", 0))
            if x2 > x1 and y2 > y1:
                raw = image[y1:y2, x1:x2]
                remap = self._remap_content_bbox(raw, mode="text")
                base = f"{frame_stem}_chat_{chat_runtime.get('zone_name', 'chat')}"
                raw_path = frame_dir / f"{base}_raw.png"
                remap_path = frame_dir / f"{base}_remap.png"
                cv2.imwrite(str(raw_path), raw)
                if remap is not None and remap.size > 0:
                    cv2.imwrite(str(remap_path), remap)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(
                    overlay,
                    "chat",
                    (x1, max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 165, 255),
                    1,
                    cv2.LINE_AA,
                )
                ocr_crop = remap if remap is not None and remap.size > 0 else raw
                ocr = self._ocr_read(ocr_crop, mode="text", entity="chat")
                artifacts.append(
                    {
                        "frame": frame_name,
                        "group": "chat_log",
                        "seat_no": None,
                        "zone_name": str(chat_runtime.get("zone_name") or "chat_log"),
                        "mode": "text",
                        "raw_path": str(raw_path),
                        "remap_path": str(remap_path) if remap is not None and remap.size > 0 else None,
                        "raw_metrics": crop_metrics(raw),
                        "remap_metrics": crop_metrics(remap),
                        "ocr_text": ocr.text or "",
                        "ocr_confidence": ocr.confidence,
                        "source_type": str(chat_runtime.get("source_type") or ""),
                        "source_file": str(chat_runtime.get("source_file") or ""),
                        "source_key": str(chat_runtime.get("source_key") or ""),
                        "source_scope": str(chat_runtime.get("source_scope") or ""),
                        "warnings": list(chat_runtime.get("warnings") or []),
                    }
                )

        overlay_path = frame_dir / f"{frame_stem}_overlay_problem_rois.png"
        cv2.imwrite(str(overlay_path), overlay)
        return artifacts

    def _chat_event_type_count(self, analysis: Optional[Dict[str, Any]], event_type: str) -> int:
        rows = list((analysis or {}).get("events") or [])
        target = str(event_type or "").strip().lower()
        if not target:
            return 0
        return sum(1 for row in rows if str(row.get("event_type") or "").strip().lower() == target)

    @staticmethod
    def _chat_heavy_semantic_projection(analysis: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Project OCR output to poker-relevant values for shadow validation.

        Tesseract can vary punctuation or unmatched noise without changing any
        usable event.  Gating safety is evaluated on the canonical values the
        parser can consume: event type, actor, amount, hand/street and cards.
        """

        out: List[Dict[str, Any]] = []
        for row in list((analysis or {}).get("all_events") or []):
            if not isinstance(row, dict):
                continue
            event_type = str(row.get("event_type") or "").strip().lower()
            if not event_type or event_type == "unmatched":
                continue
            out.append(
                {
                    "event_type": event_type,
                    "actor": str(
                        row.get("nick_resolved")
                        or row.get("nick_raw")
                        or row.get("actor")
                        or ""
                    ).strip(),
                    "amount": _safe_int(row.get("amount")),
                    "hand_id": str(row.get("hand_id") or "").strip(),
                    "street": str(row.get("street") or "").strip().lower(),
                    "cards": list(row.get("cards") or []),
                    "line_hash": str(row.get("line_hash") or ""),
                }
            )
        return out

    def _chat_dual_path_guard_eval(
        self,
        baseline_analysis: Dict[str, Any],
        candidate_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        baseline_metrics = dict((baseline_analysis or {}).get("metrics") or {})
        candidate_metrics = dict((candidate_analysis or {}).get("metrics") or {})

        baseline_matched = int(baseline_metrics.get("pattern_matched_count", 0) or 0)
        candidate_matched = int(candidate_metrics.get("pattern_matched_count", 0) or 0)
        baseline_unmatched = int(baseline_metrics.get("pattern_unmatched_count", 0) or 0)
        candidate_unmatched = int(candidate_metrics.get("pattern_unmatched_count", 0) or 0)
        baseline_score = int(baseline_metrics.get("parse_quality_score", 0) or 0)
        candidate_score = int(candidate_metrics.get("parse_quality_score", 0) or 0)
        baseline_posts_ante = self._chat_event_type_count(baseline_analysis, "posts_ante")
        candidate_posts_ante = self._chat_event_type_count(candidate_analysis, "posts_ante")

        matched_ge = bool(candidate_matched >= baseline_matched)
        posts_ante_ge = bool(candidate_posts_ante >= baseline_posts_ante)
        unmatched_le = bool(candidate_unmatched <= baseline_unmatched)
        unmatched_lt = bool(candidate_unmatched < baseline_unmatched)
        score_gt = bool(candidate_score > baseline_score)
        score_ge = bool(candidate_score >= baseline_score)

        guards = {
            "pattern_matched_ge_baseline": bool(matched_ge),
            "posts_ante_ge_baseline": bool(posts_ante_ge),
            "pattern_unmatched_le_baseline": bool(unmatched_le),
            "pattern_unmatched_lt_baseline": bool(unmatched_lt),
            "parse_quality_gt_baseline": bool(score_gt),
            "parse_quality_ge_baseline": bool(score_ge),
        }
        policy_current_strict = bool(matched_ge and posts_ante_ge and unmatched_le and score_gt)
        policy_relaxed_score_ge = bool(matched_ge and posts_ante_ge and unmatched_le and score_ge)
        policy_composite_safe = bool(matched_ge and posts_ante_ge and unmatched_lt and score_ge)
        accepted = bool(policy_composite_safe)
        return {
            "accepted": bool(accepted),
            "selected_policy": "composite_safe_unmatched_lt_score_ge",
            "policy_eval": {
                "current_strict": bool(policy_current_strict),
                "relaxed_score_ge": bool(policy_relaxed_score_ge),
                "composite_safe_unmatched_lt_score_ge": bool(policy_composite_safe),
            },
            "guards": guards,
            "baseline": {
                "pattern_matched_count": int(baseline_matched),
                "pattern_unmatched_count": int(baseline_unmatched),
                "parse_quality_score": int(baseline_score),
                "posts_ante_count": int(baseline_posts_ante),
            },
            "candidate": {
                "pattern_matched_count": int(candidate_matched),
                "pattern_unmatched_count": int(candidate_unmatched),
                "parse_quality_score": int(candidate_score),
                "posts_ante_count": int(candidate_posts_ante),
            },
        }

    def _forced_bet_signature(self, event: Dict[str, Any]) -> str:
        if not isinstance(event, dict):
            return ""
        et = str(event.get("event_type") or "").strip().lower()
        if et not in {"posts_small_blind", "posts_big_blind"}:
            return ""
        actor = str(event.get("nick_resolved") or event.get("nick_raw") or event.get("actor") or "").strip().lower()
        amount = _safe_int(event.get("amount"))
        if not et or not actor or amount is None:
            return ""
        return f"{et}|{actor}|{int(amount)}"

    def _chat_try_rescue_forced_blinds(
        self,
        *,
        analysis: Dict[str, Any],
        crop: np.ndarray,
        frame_idx: int,
        known_nicks_map: Dict[int, str],
        chat_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        posts_sb = self._chat_event_type_count(analysis, "posts_small_blind")
        posts_bb = self._chat_event_type_count(analysis, "posts_big_blind")
        if posts_sb > 0 and posts_bb > 0:
            return analysis

        missing_types = set()
        if posts_sb <= 0:
            missing_types.add("posts_small_blind")
        if posts_bb <= 0:
            missing_types.add("posts_big_blind")
        already_rescued = {
            str(value).strip().lower()
            for value in list(chat_state.get("forced_bet_rescued_types") or [])
            if str(value).strip()
        }
        if (
            self.state_aware.gating_enabled
            and missing_types
            and missing_types.issubset(already_rescued)
        ):
            self.state_aware.record_cache_reuse("forced_blind_rescue")
            return analysis

        rescue_decision = self.state_aware.evaluate_roi(
            key="chat:forced_blind_rescue",
            entity="forced_blind_rescue",
            crop=crop,
        )
        if self.state_aware.should_skip_unchanged(
            key="chat:forced_blind_rescue",
            decision=rescue_decision,
        ):
            self.state_aware.record_skip("forced_blind_rescue", reason="roi_unchanged")
            return analysis

        rescue_ocr = self._ocr_read(
            crop,
            mode="chat_lines",
            entity="forced_blind_rescue",
        )
        rescue_text = str(rescue_ocr.text or "").strip()
        if not rescue_text:
            self.state_aware.record_heavy_result(
                key="chat:forced_blind_rescue",
                entity="forced_blind_rescue",
                value=[],
                cacheable=False,
            )
            return analysis

        rescue_parser = ChatParser()
        rescue_analysis = rescue_parser.process_snapshot(
            rescue_text,
            frame_index=frame_idx,
            known_nicks_map=known_nicks_map,
        )
        rescue_events = list(rescue_analysis.get("events") or [])
        candidates: List[Dict[str, Any]] = []
        for ev in rescue_events:
            if not isinstance(ev, dict):
                continue
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"posts_small_blind", "posts_big_blind"}:
                continue
            actor = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            amount = _safe_int(ev.get("amount"))
            if not actor or amount is None:
                continue
            candidates.append(dict(ev))
        rescue_semantics = [
            {
                "event_type": str(ev.get("event_type") or "").strip().lower(),
                "actor": str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip(),
                "amount": _safe_int(ev.get("amount")),
            }
            for ev in candidates
        ]
        self.state_aware.record_heavy_result(
            key="chat:forced_blind_rescue",
            entity="forced_blind_rescue",
            value=rescue_semantics,
            # Partial rescue is unresolved: retry until the hand-local
            # ``forced_bet_rescued_types`` contains every missing blind type.
            cacheable=False,
        )
        if not candidates:
            return analysis

        existing_types = {
            str(ev.get("event_type") or "").strip().lower()
            for ev in list(analysis.get("events") or [])
            if isinstance(ev, dict)
        }
        rescued_types = {str(t).strip().lower() for t in list(chat_state.get("forced_bet_rescued_types") or []) if str(t).strip()}
        best_by_type: Dict[str, Dict[str, Any]] = {}
        for ev in candidates:
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"posts_small_blind", "posts_big_blind"}:
                continue
            score = float(ev.get("parse_confidence") or 0.0)
            prev = best_by_type.get(et)
            if prev is None or score > float(prev.get("parse_confidence") or 0.0):
                best_by_type[et] = dict(ev)
        selected_candidates: List[Dict[str, Any]] = []
        for et in ("posts_small_blind", "posts_big_blind"):
            if et in existing_types or et in rescued_types:
                continue
            cand = best_by_type.get(et)
            if cand:
                selected_candidates.append(cand)
        if not selected_candidates:
            return analysis

        seen_signatures = {str(sig) for sig in list(chat_state.get("forced_bet_signatures") or []) if str(sig)}
        existing_signatures = {
            self._forced_bet_signature(ev)
            for ev in list(analysis.get("events") or [])
            if isinstance(ev, dict)
        }
        existing_signatures = {sig for sig in existing_signatures if sig}

        events = list(analysis.get("events") or [])
        all_events = list(analysis.get("all_events") or [])
        players = list(analysis.get("players_from_events") or [])
        added = 0
        added_events: List[Dict[str, Any]] = []
        for ev in selected_candidates:
            sig = self._forced_bet_signature(ev)
            if not sig or sig in seen_signatures or sig in existing_signatures:
                continue
            seen_signatures.add(sig)
            existing_signatures.add(sig)
            events.append(dict(ev))
            all_events.append(dict(ev))
            added_events.append(dict(ev))
            rescued_types.add(str(ev.get("event_type") or "").strip().lower())
            actor = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if actor and actor not in players:
                players.append(actor)
            added += 1

        if added <= 0:
            chat_state["forced_bet_signatures"] = sorted(seen_signatures)
            chat_state["forced_bet_rescued_types"] = sorted(rescued_types)
            return analysis

        metrics = dict(analysis.get("metrics") or {})
        matched_by_pattern = dict(metrics.get("matched_by_pattern_name") or {})
        for ev in added_events:
            pname = str(ev.get("pattern_name") or "").strip()
            if pname:
                matched_by_pattern[pname] = int(matched_by_pattern.get(pname, 0) or 0) + 1

        metrics["matched_by_pattern_name"] = matched_by_pattern
        metrics["pattern_matched_count"] = int(metrics.get("pattern_matched_count", 0) or 0) + int(added)
        metrics["amount_extracted_count"] = int(metrics.get("amount_extracted_count", 0) or 0) + int(added)

        analysis["events"] = events
        analysis["all_events"] = all_events
        analysis["players_from_events"] = players
        analysis["metrics"] = metrics
        chat_state["forced_bet_signatures"] = sorted(seen_signatures)
        chat_state["forced_bet_rescued_types"] = sorted(rescued_types)
        return analysis
    
    def _parse_chat_region(self, image: np.ndarray, result: FrameResult) -> None:
        """Parse chat region for actions (chat-first mode)."""
        chat_runtime = self._resolve_chat_roi_runtime(image)
        warnings = list(chat_runtime.get("warnings") or [])
        for code in warnings:
            code_norm = str(code or "").strip()
            if code_norm and code_norm not in result.parser_meta.warnings:
                result.parser_meta.warnings.append(code_norm)

        coords = dict(chat_runtime.get("coordinates") or {})
        if not chat_runtime.get("available"):
            result.parser_meta.chat_roi_debug = {
                **chat_runtime,
                "coordinates": coords,
                "crop_size": {},
            }
            self._chat_roi_runtime_debug = dict(result.parser_meta.chat_roi_debug)
            result.add_low_field("chat_log")
            return

        x1 = int(coords.get("x1", 0))
        y1 = int(coords.get("y1", 0))
        x2 = int(coords.get("x2", 0))
        y2 = int(coords.get("y2", 0))
        crop = image[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            result.parser_meta.chat_roi_debug = {
                **chat_runtime,
                "coordinates": coords,
                "crop_size": {},
            }
            self._chat_roi_runtime_debug = dict(result.parser_meta.chat_roi_debug)
            result.add_low_field("chat_log")
            return

        chat_zone_name = str(chat_runtime.get("zone_name") or "chat_feed")
        crop_h, crop_w = crop.shape[:2]
        crop_size = {"w": int(crop_w), "h": int(crop_h)}
        result.parser_meta.chat_roi_debug = {
            **chat_runtime,
            "coordinates": coords,
            "crop_size": crop_size,
        }
        self._chat_roi_runtime_debug = dict(result.parser_meta.chat_roi_debug)

        prof = self._nick_profile_frame
        dual_path_debug: Dict[str, Any] = {
            "enabled": bool(self.chat_segmentation_experiment),
            "candidate_available": False,
            "candidate_selected": False,
            "fallback_reason": "experiment_disabled" if not self.chat_segmentation_experiment else "candidate_not_attempted",
            "guard_eval": {},
        }
        result.parser_meta.chat_dual_path_debug = dict(dual_path_debug)
        if prof is not None:
            prof["chat_roi_source_file"] = str(chat_runtime.get("source_file") or "")
            prof["chat_roi_source_key"] = str(chat_runtime.get("source_key") or "")
            prof["chat_roi_source_scope"] = str(chat_runtime.get("source_scope") or "")
            prof["chat_roi_coordinates"] = dict(coords)
            prof["chat_roi_crop_size"] = dict(crop_size)
            prof["chat_roi_warning_codes"] = list(warnings)
        frame_idx = int(self._current_frame_index)
        chat_state = self._chat_state
        chat_change_decision = self.state_aware.evaluate_roi(
            key="chat:main",
            entity="chat_full_shadow",
            crop=crop,
        )
        self._state_chat_decision = chat_change_decision
        chat_sig = self._coarse_signature(crop, size=(56, 18))
        prev_sig = chat_state.get("last_signature")
        last_frame = int(chat_state.get("last_frame", -1) or -1)
        delta = self._nick_signature_delta(prev_sig, chat_sig) if prev_sig is not None else None
        frames_since = frame_idx - last_frame if last_frame >= 0 else 10_000
        transition_active = frame_idx <= int(chat_state.get("transition_until_frame", -1) or -1)
        cold_start_phase = frame_idx <= int(self.chat_cold_start_frames) or last_frame < 0

        should_read = True
        if (
            self.enable_chat_read_on_change
            and prev_sig is not None
            and not transition_active
            and not cold_start_phase
            and delta is not None
            and delta < self.chat_change_delta
            and frames_since < self.chat_force_interval
        ):
            should_read = False

        structured_chat_runtime: Dict[str, Any] = {
            "available": False,
            "reason": "disabled",
            "blocks": [],
            "errors": [],
            "config_path": str(self.chat_blocks_config_path),
        }
        if self.enable_chat_block_reconstruction:
            structured_chat_runtime = self._resolve_chat_blocks_for_frame(image)
            for code in list(structured_chat_runtime.get("errors") or []):
                code_norm = str(code or "").strip()
                if code_norm and code_norm not in result.parser_meta.warnings:
                    result.parser_meta.warnings.append(code_norm)
        structured_chat_active = bool(self.enable_chat_block_reconstruction and structured_chat_runtime.get("available"))
        if structured_chat_active:
            should_read = True
        if (
            not structured_chat_active
            and self.state_aware.should_skip_unchanged(
                key="chat:main",
                decision=chat_change_decision,
            )
        ):
            should_read = False

        def apply_cached_snapshot() -> bool:
            cached_raw = chat_state.get("chat_raw")
            if not cached_raw:
                return False
            result.table_context.chat_raw = str(cached_raw or "")
            result.table_context.chat_normalized = str(chat_state.get("chat_normalized") or "")
            result.table_context.chat_lines = list(chat_state.get("chat_line_list") or [])
            result.table_context.chat_new_lines = list(chat_state.get("chat_new_lines") or [])
            result.table_context.chat_first_seen_lines = list(chat_state.get("chat_first_seen_lines") or [])
            result.table_context.chat_duplicate_lines = list(chat_state.get("chat_duplicate_lines") or [])
            result.table_context.chat_disappeared_lines = list(chat_state.get("chat_disappeared_lines") or [])
            result.table_context.chat_reconstruction_lines = list(chat_state.get("chat_reconstruction_lines") or [])
            result.table_context.chat_reconstruction_new_lines = list(chat_state.get("chat_reconstruction_new_lines") or [])
            result.table_context.chat_reconstruction_scan_mode = str(chat_state.get("chat_reconstruction_scan_mode") or "") or None
            result.table_context.chat_reconstruction_scanned_blocks = list(chat_state.get("chat_reconstruction_scanned_blocks") or [])
            result.table_context.chat_reconstruction_changed_blocks = list(chat_state.get("chat_reconstruction_changed_blocks") or [])
            result.table_context.chat_reconstruction_scan_stop_block = str(chat_state.get("chat_reconstruction_scan_stop_block") or "") or None
            result.table_context.chat_noise_lines = list(chat_state.get("chat_noise_lines") or [])
            result.table_context.chat_unmatched_lines = list(chat_state.get("chat_unmatched_lines") or [])
            result.table_context.chat_unmatched_details = list(chat_state.get("chat_unmatched_details") or [])
            result.table_context.chat_line_classification = list(chat_state.get("chat_line_classification") or [])
            result.table_context.chat_line_class_stats = dict(chat_state.get("chat_line_class_stats") or {})
            result.table_context.chat_skipped_lines_count = int(chat_state.get("chat_skipped_lines_count", 0) or 0)
            result.table_context.chat_pattern_stats = dict(chat_state.get("chat_pattern_stats") or {})
            result.table_context.chat_events = list(chat_state.get("chat_events") or [])
            result.table_context.hand_id = chat_state.get("hand_id")
            result.table_context.players_from_chat = list(chat_state.get("players_from_chat") or [])
            result.table_context.chat_snapshot_reused = True
            result.parser_meta.chat_reconstruction_debug = dict(chat_state.get("chat_reconstruction_debug") or {})
            return True

        if not should_read:
            if apply_cached_snapshot():
                self.state_aware.record_skip("chat", reason="roi_unchanged")
                result.parser_meta.chat_dual_path_debug = dict(dual_path_debug)
                if prof is not None:
                    prof["chat_ocr_reused_cache"] = int(prof.get("chat_ocr_reused_cache", 0)) + 1
                    prof["chat_ocr_skipped_read_on_change"] = int(prof.get("chat_ocr_skipped_read_on_change", 0)) + 1
                    prof["chat_read_on_change_skipped_count"] = int(prof.get("chat_read_on_change_skipped_count", 0)) + 1
                    prof["chat_cache_reuse_count"] = int(prof.get("chat_cache_reuse_count", 0)) + 1
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, f"chat_{chat_zone_name}")
                return
            # A boundary reset intentionally clears the semantic snapshot.  An
            # unchanged visual ROI without that snapshot is unresolved, so it
            # must be read again rather than silently yielding an empty frame.
            should_read = True

        known_nicks_map = dict(chat_state.get("known_nicks_map") or {})
        analysis: Optional[Dict[str, Any]] = None
        chat_text: Optional[str] = None
        chat_ocr_elapsed_ms = 0.0
        reconstructed_messages_stream: List[str] = []
        reconstruction_new_messages: List[str] = []
        chat_reconstruction_debug: Dict[str, Any] = {
            "enabled": bool(self.enable_chat_block_reconstruction),
            "active": bool(structured_chat_active),
            "config_path": str(structured_chat_runtime.get("config_path") or self.chat_blocks_config_path),
            "available": bool(structured_chat_runtime.get("available")),
            "reason": str(structured_chat_runtime.get("reason") or ""),
            "errors": list(structured_chat_runtime.get("errors") or []),
            "reference_resolution": dict(structured_chat_runtime.get("reference_resolution") or {}),
            "frame_resolution": dict(structured_chat_runtime.get("frame_resolution") or {}),
            "scan_mode": None,
            "scanned_blocks": [],
            "changed_blocks": [],
            "scan_stopped_on_block": None,
            "new_messages_count": 0,
            "reconstructed_messages_count": 0,
            "reconstructed_message_evidence": [],
            "ordered_source_lines": [],
            "visibility_gaps": [],
            "scanned_block_line_counts": {},
            "scanned_block_raw_text": {},
            "scanned_block_raw_lines": {},
            "stable_match_threshold": float(self.chat_block_stable_match_threshold),
            "message_match_threshold": float(self.chat_recon_message_match_threshold),
            "min_bottom_scan_blocks": int(self.chat_block_min_bottom_scan_blocks),
        }
        result.parser_meta.chat_reconstruction_debug = dict(chat_reconstruction_debug)

        if prof is not None:
            prof["chat_ocr_attempts"] = int(prof.get("chat_ocr_attempts", 0)) + 1

        if structured_chat_active:
            runtime_blocks = list(structured_chat_runtime.get("blocks") or [])
            runtime_block_by_id = {str(block.block_id): block for block in runtime_blocks if isinstance(block, ChatBlock)}
            scanned_block_line_counts: Dict[str, int] = {}
            scanned_block_raw_text: Dict[str, str] = {}
            scanned_block_raw_lines: Dict[str, List[str]] = {}

            def read_block_lines(block: ChatBlock) -> List[str]:
                nonlocal chat_ocr_elapsed_ms
                block_id = str(block.block_id)
                runtime_block = runtime_block_by_id.get(str(block.block_id), block)
                bx1 = max(0, int(runtime_block.x1))
                by1 = max(0, int(runtime_block.y1))
                bx2 = max(bx1 + 1, int(runtime_block.x2))
                by2 = max(by1 + 1, int(runtime_block.y2))
                block_crop = image[by1:by2, bx1:bx2]
                if block_crop is None or block_crop.size == 0:
                    scanned_block_line_counts[block_id] = 0
                    scanned_block_raw_text[block_id] = ""
                    scanned_block_raw_lines[block_id] = []
                    return []
                block_key = f"chat:block:{block_id}"
                block_decision = self.state_aware.evaluate_roi(
                    key=block_key,
                    entity="chat",
                    crop=block_crop,
                )
                if self.state_aware.should_skip_unchanged(
                    key=block_key,
                    decision=block_decision,
                ):
                    cached_lines = [
                        str(line)
                        for line in list(self.state_aware.cached_result(block_key, []) or [])
                    ]
                    scanned_block_line_counts[block_id] = int(len(cached_lines))
                    scanned_block_raw_text[block_id] = "\n".join(cached_lines)
                    scanned_block_raw_lines[block_id] = list(cached_lines)
                    self.state_aware.record_skip("chat", reason="roi_unchanged")
                    return cached_lines
                ocr_t0 = time.perf_counter()
                ocr_result = self._ocr_read(block_crop, mode="chat_lines", entity="chat")
                chat_ocr_elapsed_ms += (time.perf_counter() - ocr_t0) * 1000.0
                raw = str(ocr_result.text or "").replace("\r\n", "\n").replace("\r", "\n")
                raw_split = [str(ln or "") for ln in raw.split("\n")]
                raw_nonempty = [ln for ln in raw_split if str(ln or "").strip()]
                lines = [str(ln or "").strip() for ln in raw_nonempty if str(ln or "").strip()]
                if not lines and raw.strip():
                    lines = [raw.strip()]
                scanned_block_line_counts[block_id] = int(len(lines))
                scanned_block_raw_text[block_id] = raw
                scanned_block_raw_lines[block_id] = list(raw_nonempty)
                self.state_aware.record_heavy_result(
                    key=block_key,
                    entity="chat",
                    value=list(lines),
                    cacheable=True,
                )
                return lines

            reconstruction = self._chat_block_reconstructor.process_frame(
                frame_index=frame_idx,
                blocks=runtime_blocks,
                read_block_lines=read_block_lines,
            )
            reconstructed_messages = list(reconstruction.get("reconstructed_messages") or [])
            reconstructed_messages_stream = list(reconstructed_messages)
            reconstruction_new_messages = list(reconstruction.get("new_messages") or [])
            chat_text = "\n".join(reconstructed_messages).strip()
            if chat_text:
                occurrence_street_before_snapshot = str(
                    self.chat_parser.current_street or "preflop"
                )
                analysis = self.chat_parser.process_snapshot(
                    chat_text,
                    frame_index=frame_idx,
                    known_nicks_map=known_nicks_map,
                )
                action_types = {
                    "folds",
                    "calls",
                    "raises_to",
                    "checks",
                    "bets",
                    "is_all_in",
                }
                occurrence_action_messages = (
                    []
                    if str(reconstruction.get("scan_mode") or "")
                    == "baseline_full_scan"
                    else reconstruction_new_messages
                )
                occurrence_street_messages = occurrence_action_messages
                occurrence_street_ids = (
                    []
                    if not occurrence_street_messages
                    else list(reconstruction.get("new_message_occurrence_ids") or [])
                )
                occurrence_first_frames = (
                    []
                    if not occurrence_street_messages
                    else list(
                        reconstruction.get(
                            "new_message_occurrence_first_frame_indices"
                        )
                        or []
                    )
                )
                self.chat_parser.current_street = occurrence_street_before_snapshot
                occurrence_street_events: List[Dict[str, Any]] = []
                occurrence_action_events: List[Dict[str, Any]] = []
                occurrence_chip_events: List[Dict[str, Any]] = []
                for occurrence_index, occurrence_message in enumerate(
                    occurrence_street_messages
                ):
                    occurrence_id = (
                        str(occurrence_street_ids[occurrence_index] or "")
                        if occurrence_index < len(occurrence_street_ids)
                        else ""
                    )
                    occurrence_first_frame = (
                        int(occurrence_first_frames[occurrence_index])
                        if occurrence_index < len(occurrence_first_frames)
                        else int(frame_idx)
                    )
                    self.chat_parser.advance_occurrence_context(
                        occurrence_message,
                        known_nicks_map=known_nicks_map,
                    )
                    parsed_street_events = self.chat_parser.parse_street_occurrences(
                            [occurrence_message],
                            occurrence_ids=[occurrence_id],
                        )
                    parsed_action_events = self.chat_parser.parse_action_occurrences(
                            [occurrence_message],
                            known_nicks_map=known_nicks_map,
                            occurrence_ids=[occurrence_id],
                        )
                    parsed_chip_events = self.chat_parser.parse_chip_occurrences(
                            [occurrence_message],
                            known_nicks_map=known_nicks_map,
                            occurrence_ids=[occurrence_id],
                        )
                    for occurrence_event in (
                        parsed_street_events
                        + parsed_action_events
                        + parsed_chip_events
                    ):
                        occurrence_event[
                            "occurrence_first_source_frame_index"
                        ] = int(occurrence_first_frame)
                        if int(occurrence_first_frame) != int(frame_idx):
                            occurrence_event[
                                "occurrence_recognition_source_frame_index"
                            ] = int(frame_idx)
                    occurrence_street_events.extend(parsed_street_events)
                    occurrence_action_events.extend(parsed_action_events)
                    occurrence_chip_events.extend(parsed_chip_events)
                street_types = {"street_flop", "street_turn", "street_river"}
                chip_occurrence_types = {
                    "ante_set",
                    "posts_ante",
                    "posts_small_blind",
                    "posts_big_blind",
                    "uncalled_bet_returned",
                    "collected_main_pot",
                    "collected_side_pot",
                    "collected_main_pot_with_hand",
                }
                for event_key in ("events", "all_events"):
                    non_action_events = [
                        dict(event)
                        for event in list(analysis.get(event_key) or [])
                        if isinstance(event, dict)
                        and str(event.get("event_type") or "").strip().lower()
                        not in action_types
                        and str(event.get("event_type") or "").strip().lower()
                        not in street_types
                        and (
                            not occurrence_action_messages
                            or str(event.get("event_type") or "").strip().lower()
                            not in chip_occurrence_types
                        )
                    ]
                    analysis[event_key] = non_action_events + [
                        dict(event) for event in occurrence_street_events
                    ] + [
                        dict(event) for event in occurrence_action_events
                    ] + [
                        dict(event) for event in occurrence_chip_events
                    ]
                analysis["players_from_events"] = list(
                    dict.fromkeys(
                        str(
                            event.get("nick_resolved")
                            or event.get("nick_raw")
                            or ""
                        ).strip()
                        for event in list(analysis.get("events") or [])
                        if str(
                            event.get("nick_resolved")
                            or event.get("nick_raw")
                            or ""
                        ).strip()
                    )
                )
                metrics = dict((analysis.get("metrics") or {}))
                metrics["chat_reconstruction_mode"] = "manual_chat_blocks_structured_stream"
                metrics["chat_reconstruction_new_messages_count"] = int(len(reconstruction.get("new_messages") or []))
                metrics["chat_reconstruction_rebuilt_messages_count"] = int(len(reconstructed_messages))
                analysis["metrics"] = metrics
            chat_reconstruction_debug.update(
                {
                    "scan_mode": str(reconstruction.get("scan_mode") or ""),
                    "scanned_blocks": list(reconstruction.get("scanned_blocks") or []),
                    "changed_blocks": list(reconstruction.get("changed_blocks") or []),
                    "scan_stopped_on_block": str(reconstruction.get("scan_stopped_on_block") or "") or None,
                    "minimum_bottom_blocks_scanned": int(reconstruction.get("minimum_bottom_blocks_scanned") or 0),
                    "new_messages_count": int(len(reconstruction_new_messages)),
                    "reconstructed_messages_count": int(len(reconstructed_messages)),
                    "overlap_count": int(reconstruction.get("overlap_count") or 0),
                    "scanned_block_line_counts": dict(scanned_block_line_counts),
                    "scanned_block_raw_text": dict(scanned_block_raw_text),
                    "scanned_block_raw_lines": dict(scanned_block_raw_lines),
                    "reconstructed_messages": list(reconstructed_messages_stream),
                    "reconstructed_message_evidence": list(
                        reconstruction.get("reconstructed_message_evidence") or []
                    ),
                    "new_messages": list(reconstruction_new_messages),
                    "new_message_indices": list(
                        reconstruction.get("new_message_indices") or []
                    ),
                    "dropped_as_seen_messages": list(reconstruction.get("dropped_as_seen_messages") or []),
                    "occurrence_match_count": int(
                        reconstruction.get("occurrence_match_count") or 0
                    ),
                    "occurrence_reused_count": int(
                        reconstruction.get("occurrence_reused_count") or 0
                    ),
                    "occurrence_new_count": int(
                        reconstruction.get("occurrence_new_count") or 0
                    ),
                    "occurrence_recognition_upgrade_count": int(
                        reconstruction.get("occurrence_recognition_upgrade_count") or 0
                    ),
                    "stale_overlay_suppressed_count": int(
                        reconstruction.get("stale_overlay_suppressed_count") or 0
                    ),
                    "reconstructed_message_occurrence_ids": list(
                        reconstruction.get("reconstructed_message_occurrence_ids") or []
                    ),
                    "reconstructed_message_occurrence_first_frame_indices": list(
                        reconstruction.get(
                            "reconstructed_message_occurrence_first_frame_indices"
                        )
                        or []
                    ),
                    "new_message_occurrence_ids": list(
                        reconstruction.get("new_message_occurrence_ids") or []
                    ),
                    "new_message_occurrence_first_frame_indices": list(
                        reconstruction.get(
                            "new_message_occurrence_first_frame_indices"
                        )
                        or []
                    ),
                    "occurrence_diagnostics": list(
                        reconstruction.get("occurrence_diagnostics") or []
                    ),
                    "continuation_stitches": list(reconstruction.get("continuation_stitches") or []),
                    "dedup_dropped_messages": list(reconstruction.get("dedup_dropped_messages") or []),
                    "scan_trace": list(reconstruction.get("scan_trace") or []),
                    "ordered_block_lines": list(reconstruction.get("ordered_block_lines") or []),
                    "ordered_visual_lines": list(reconstruction.get("ordered_visual_lines") or []),
                    "ordered_source_lines": list(reconstruction.get("ordered_source_lines") or []),
                    "visibility_gaps": list(reconstruction.get("visibility_gaps") or []),
                }
            )
            result.parser_meta.chat_reconstruction_debug = dict(chat_reconstruction_debug)
        else:
            if self._should_try_vision_first():
                v_res = self.vision_pipeline.read_zone(
                    zone_type="chat",
                    zone_id=f"chat:{chat_zone_name}",
                    crop=crop,
                    frame_index=self._current_frame_index,
                    frame_hash=self._current_frame_hash,
                )
                if v_res and v_res.ok and v_res.value:
                    chat_text = str(v_res.value)

            if chat_text is None:
                ocr_t0 = time.perf_counter()
                ocr_result = self._ocr_read(crop, mode="chat", entity="chat")
                chat_ocr_elapsed_ms += (time.perf_counter() - ocr_t0) * 1000.0
                if ocr_result.text:
                    chat_text = ocr_result.text

                if chat_text is None and self._zone_mode() == "classic_first_then_vision":
                    v_res = self.vision_pipeline.read_zone(
                        zone_type="chat",
                        zone_id=f"chat:{chat_zone_name}",
                        crop=crop,
                        frame_index=self._current_frame_index,
                        frame_hash=self._current_frame_hash,
                    )
                    if v_res and v_res.ok and v_res.value:
                        chat_text = str(v_res.value)

        if chat_text and (not structured_chat_active):
            parser_state_before: Optional[Dict[str, Any]] = None
            if self.chat_segmentation_experiment:
                parser_state_before = self.chat_parser.export_temporal_state()

            analysis = self.chat_parser.process_snapshot(
                chat_text,
                frame_index=frame_idx,
                known_nicks_map=known_nicks_map,
            )

            metrics = dict((analysis or {}).get("metrics") or {})
            needs_retry = bool(metrics.get("needs_targeted_retry"))
            last_retry_frame = int(chat_state.get("last_targeted_retry_frame", -1) or -1)
            retry_allowed = frame_idx - last_retry_frame >= int(self.chat_targeted_retry_cooldown)
            retry_new_lines = int(metrics.get("new_lines_count", 0) or 0)
            retry_first_seen = int(metrics.get("first_seen_lines_count", 0) or 0)
            retry_unmatched = int(metrics.get("pattern_unmatched_count", 0) or 0)
            if needs_retry and retry_allowed and retry_new_lines > 0 and retry_first_seen > 0 and retry_unmatched >= 2:
                if prof is not None:
                    prof["chat_targeted_retry_attempts"] = int(prof.get("chat_targeted_retry_attempts", 0)) + 1
                retry_t0 = time.perf_counter()
                retry_ocr = self._ocr_read(crop, mode="chat_lines", entity="chat")
                chat_ocr_elapsed_ms += (time.perf_counter() - retry_t0) * 1000.0
                retry_text = str(retry_ocr.text or "").strip()
                if retry_text and retry_text != str(chat_text):
                    retry_analysis = self.chat_parser.process_snapshot(
                        retry_text,
                        frame_index=frame_idx,
                        known_nicks_map=known_nicks_map,
                    )
                    retry_score = int((retry_analysis.get("metrics") or {}).get("parse_quality_score", 0) or 0)
                    base_score = int(metrics.get("parse_quality_score", 0) or 0)
                    if retry_score > base_score:
                        chat_text = retry_text
                        analysis = retry_analysis
                        chat_state["last_targeted_retry_frame"] = frame_idx
                        if prof is not None:
                            prof["chat_targeted_retry_success"] = int(prof.get("chat_targeted_retry_success", 0)) + 1

            if (
                self.chat_segmentation_experiment
                and parser_state_before is not None
                and analysis is not None
            ):
                candidate_t0 = time.perf_counter()
                candidate_ocr = self._ocr_read(crop, mode="chat_lines", entity="chat")
                chat_ocr_elapsed_ms += (time.perf_counter() - candidate_t0) * 1000.0
                candidate_text = str(candidate_ocr.text or "").strip()
                baseline_text = str(chat_text or "").strip()
                if candidate_text and candidate_text != baseline_text:
                    dual_path_debug["candidate_available"] = True
                    self.chat_parser.restore_temporal_state(parser_state_before)
                    candidate_analysis = self.chat_parser.process_snapshot(
                        candidate_text,
                        frame_index=frame_idx,
                        known_nicks_map=known_nicks_map,
                    )
                    guard_eval = self._chat_dual_path_guard_eval(analysis, candidate_analysis)
                    dual_path_debug["guard_eval"] = dict(guard_eval)
                    if bool(guard_eval.get("accepted")):
                        dual_path_debug["candidate_selected"] = True
                        dual_path_debug["fallback_reason"] = ""
                        chosen_text = candidate_text
                    else:
                        dual_path_debug["fallback_reason"] = "acceptance_guards_failed"
                        chosen_text = baseline_text
                    self.chat_parser.restore_temporal_state(parser_state_before)
                    analysis = self.chat_parser.process_snapshot(
                        chosen_text,
                        frame_index=frame_idx,
                        known_nicks_map=known_nicks_map,
                    )
                    chat_text = chosen_text
                else:
                    dual_path_debug["fallback_reason"] = "candidate_empty_or_same"

            chat_state["dual_path_chat_ocr"] = dict(dual_path_debug)
            result.parser_meta.chat_dual_path_debug = dict(dual_path_debug)
            if prof is not None and self.chat_segmentation_experiment:
                prof["chat_dual_path_attempts"] = int(prof.get("chat_dual_path_attempts", 0)) + 1
                if bool(dual_path_debug.get("candidate_available")):
                    prof["chat_dual_path_candidate_available"] = int(prof.get("chat_dual_path_candidate_available", 0)) + 1
                if bool(dual_path_debug.get("candidate_selected")):
                    prof["chat_dual_path_candidate_selected"] = int(prof.get("chat_dual_path_candidate_selected", 0)) + 1

        if analysis is not None:
            ante_seen_total = int(chat_state.get("forced_bet_rescue_ante_seen_total", 0) or 0)
            ante_seen_total += int(self._chat_event_type_count(analysis, "posts_ante"))
            chat_state["forced_bet_rescue_ante_seen_total"] = int(ante_seen_total)
            if ante_seen_total >= 8:
                analysis = self._chat_try_rescue_forced_blinds(
                    analysis=analysis,
                    crop=crop,
                    frame_idx=frame_idx,
                    known_nicks_map=known_nicks_map,
                    chat_state=chat_state,
                )
            metrics = dict(analysis.get("metrics") or {})
            examples = dict(analysis.get("examples") or {})

            result.table_context.chat_raw = str(analysis.get("raw_snapshot") or chat_text or "")
            result.table_context.chat_normalized = str(analysis.get("normalized_snapshot") or "")
            result.table_context.chat_lines = list(analysis.get("line_list") or [])
            result.table_context.chat_new_lines = list(analysis.get("new_lines") or [])
            result.table_context.chat_first_seen_lines = list(analysis.get("first_seen_lines") or [])
            result.table_context.chat_duplicate_lines = list(analysis.get("duplicate_lines") or [])
            result.table_context.chat_disappeared_lines = list(analysis.get("disappeared_lines") or [])
            result.table_context.chat_reconstruction_lines = (
                list(reconstructed_messages_stream) if structured_chat_active else list(analysis.get("line_list") or [])
            )
            result.table_context.chat_reconstruction_new_lines = (
                list(reconstruction_new_messages) if structured_chat_active else list(analysis.get("new_lines") or [])
            )
            result.table_context.chat_reconstruction_scan_mode = str(chat_reconstruction_debug.get("scan_mode") or "") or None
            result.table_context.chat_reconstruction_scanned_blocks = list(chat_reconstruction_debug.get("scanned_blocks") or [])
            result.table_context.chat_reconstruction_changed_blocks = list(chat_reconstruction_debug.get("changed_blocks") or [])
            result.table_context.chat_reconstruction_scan_stop_block = (
                str(chat_reconstruction_debug.get("scan_stopped_on_block") or "") or None
            )
            result.table_context.chat_noise_lines = list(analysis.get("noise_lines") or [])
            result.table_context.chat_unmatched_lines = list(analysis.get("unmatched_lines") or [])
            result.table_context.chat_unmatched_details = list(analysis.get("unmatched_details") or [])
            result.table_context.chat_line_classification = list(analysis.get("line_classification") or [])
            result.table_context.chat_line_class_stats = dict(metrics.get("line_classification_counts") or {})
            result.table_context.chat_skipped_lines_count = int(metrics.get("skipped_lines_count", 0) or 0)
            result.table_context.chat_pattern_stats = dict(metrics.get("matched_by_pattern_name") or {})
            result.table_context.chat_events = list(analysis.get("events") or [])
            result.table_context.hand_id = analysis.get("hand_id")
            result.table_context.players_from_chat = list(analysis.get("players_from_events") or [])
            result.table_context.chat_snapshot_reused = False
            result.parser_meta.chat_reconstruction_debug = dict(chat_reconstruction_debug)

            chat_state["chat_raw"] = result.table_context.chat_raw
            chat_state["chat_normalized"] = result.table_context.chat_normalized
            chat_state["chat_line_list"] = list(result.table_context.chat_lines)
            chat_state["chat_new_lines"] = list(result.table_context.chat_new_lines)
            chat_state["chat_first_seen_lines"] = list(result.table_context.chat_first_seen_lines)
            chat_state["chat_duplicate_lines"] = list(result.table_context.chat_duplicate_lines)
            chat_state["chat_disappeared_lines"] = list(result.table_context.chat_disappeared_lines)
            chat_state["chat_reconstruction_lines"] = list(result.table_context.chat_reconstruction_lines)
            chat_state["chat_reconstruction_new_lines"] = list(result.table_context.chat_reconstruction_new_lines)
            chat_state["chat_reconstruction_scan_mode"] = result.table_context.chat_reconstruction_scan_mode
            chat_state["chat_reconstruction_scanned_blocks"] = list(result.table_context.chat_reconstruction_scanned_blocks)
            chat_state["chat_reconstruction_changed_blocks"] = list(result.table_context.chat_reconstruction_changed_blocks)
            chat_state["chat_reconstruction_scan_stop_block"] = result.table_context.chat_reconstruction_scan_stop_block
            chat_state["chat_reconstruction_debug"] = dict(chat_reconstruction_debug)
            chat_state["chat_noise_lines"] = list(result.table_context.chat_noise_lines)
            chat_state["chat_unmatched_lines"] = list(result.table_context.chat_unmatched_lines)
            chat_state["chat_unmatched_details"] = list(result.table_context.chat_unmatched_details)
            chat_state["chat_line_classification"] = list(result.table_context.chat_line_classification)
            chat_state["chat_line_class_stats"] = dict(result.table_context.chat_line_class_stats or {})
            chat_state["chat_skipped_lines_count"] = int(result.table_context.chat_skipped_lines_count or 0)
            chat_state["chat_pattern_stats"] = dict(result.table_context.chat_pattern_stats or {})
            chat_state["chat_events"] = list(result.table_context.chat_events or [])
            chat_state["chat_examples"] = dict(examples or {})
            chat_state["hand_id"] = result.table_context.hand_id
            chat_state["players_from_chat"] = list(result.table_context.players_from_chat or [])
            chat_state["dual_path_chat_ocr"] = dict(dual_path_debug)
            result.parser_meta.chat_dual_path_debug = dict(dual_path_debug)

            if prof is not None:
                prof["chat_ocr_success"] = int(prof.get("chat_ocr_success", 0)) + 1
                prof["chat_ocr_ms"] = float(prof.get("chat_ocr_ms", 0.0) or 0.0) + float(chat_ocr_elapsed_ms)
                prof["chat_new_lines_count"] = int(prof.get("chat_new_lines_count", 0)) + int(metrics.get("new_lines_count", 0) or 0)
                prof["chat_first_seen_lines_count"] = int(prof.get("chat_first_seen_lines_count", 0)) + int(metrics.get("first_seen_lines_count", 0) or 0)
                prof["chat_duplicate_lines_skipped_count"] = int(prof.get("chat_duplicate_lines_skipped_count", 0)) + int(metrics.get("duplicate_lines_skipped_count", 0) or 0)
                prof["chat_parse_cache_reuse_count"] = int(prof.get("chat_parse_cache_reuse_count", 0)) + int(metrics.get("line_event_cache_hits", 0) or 0)
                prof["chat_pattern_matched_count"] = int(prof.get("chat_pattern_matched_count", 0)) + int(metrics.get("pattern_matched_count", 0) or 0)
                prof["chat_pattern_unmatched_count"] = int(prof.get("chat_pattern_unmatched_count", 0)) + int(metrics.get("pattern_unmatched_count", 0) or 0)
                prof["chat_lines_total_count"] = int(prof.get("chat_lines_total_count", 0)) + int(metrics.get("lines_total", 0) or 0)
                prof["chat_skipped_lines_count"] = int(prof.get("chat_skipped_lines_count", 0)) + int(metrics.get("skipped_lines_count", 0) or 0)
                prof["chat_line_action_candidate_count"] = int(prof.get("chat_line_action_candidate_count", 0)) + int(metrics.get("action_candidate_count", 0) or 0)
                prof["chat_line_street_marker_candidate_count"] = int(prof.get("chat_line_street_marker_candidate_count", 0)) + int(metrics.get("street_marker_candidate_count", 0) or 0)
                prof["chat_line_winner_or_return_candidate_count"] = int(prof.get("chat_line_winner_or_return_candidate_count", 0)) + int(metrics.get("winner_or_return_candidate_count", 0) or 0)
                prof["chat_line_system_noise_count"] = int(prof.get("chat_line_system_noise_count", 0)) + int(metrics.get("system_noise_count", 0) or 0)
                prof["chat_line_player_chat_count"] = int(prof.get("chat_line_player_chat_count", 0)) + int(metrics.get("player_chat_count", 0) or 0)
                prof["chat_line_board_or_cards_candidate_count"] = int(prof.get("chat_line_board_or_cards_candidate_count", 0)) + int(metrics.get("board_or_cards_candidate_count", 0) or 0)
                prof["chat_line_unknown_noise_count"] = int(prof.get("chat_line_unknown_noise_count", 0)) + int(metrics.get("unknown_noise_count", 0) or 0)
                prof["chat_nick_matched_known_count"] = int(prof.get("chat_nick_matched_known_count", 0)) + int(metrics.get("nick_matched_known_count", 0) or 0)
                prof["chat_nick_unresolved_count"] = int(prof.get("chat_nick_unresolved_count", 0)) + int(metrics.get("nick_unresolved_count", 0) or 0)
                prof["chat_amount_extracted_count"] = int(prof.get("chat_amount_extracted_count", 0)) + int(metrics.get("amount_extracted_count", 0) or 0)
                prof["chat_street_extracted_count"] = int(prof.get("chat_street_extracted_count", 0)) + int(metrics.get("street_extracted_count", 0) or 0)
                prof["chat_roster_event_count"] = int(prof.get("chat_roster_event_count", 0)) + int(metrics.get("roster_event_count", 0) or 0)
                prof["chat_win_event_count"] = int(prof.get("chat_win_event_count", 0)) + int(metrics.get("win_event_count", 0) or 0)
                timings_ms = dict(metrics.get("timings_ms") or {})
                prof["chat_normalization_ms"] = float(prof.get("chat_normalization_ms", 0.0) or 0.0) + float(timings_ms.get("normalization", 0.0) or 0.0)
                prof["chat_line_diffing_ms"] = float(prof.get("chat_line_diffing_ms", 0.0) or 0.0) + float(timings_ms.get("line_diffing", 0.0) or 0.0)
                prof["chat_pattern_matching_ms"] = float(prof.get("chat_pattern_matching_ms", 0.0) or 0.0) + float(timings_ms.get("pattern_matching", 0.0) or 0.0)
                prof["chat_extraction_ms"] = float(prof.get("chat_extraction_ms", 0.0) or 0.0) + float(timings_ms.get("extraction", 0.0) or 0.0)
                prof["chat_processing_total_ms"] = float(prof.get("chat_processing_total_ms", 0.0) or 0.0) + float(timings_ms.get("total", 0.0) or 0.0)
                self._profile_merge_counter_dict(prof, "matched_by_pattern_name", dict(metrics.get("matched_by_pattern_name") or {}))
                self._profile_merge_counter_dict(prof, "chat_unmatched_reason_counts", dict(metrics.get("unmatched_reason_counts") or {}))
                self._profile_merge_counter_dict(prof, "chat_line_classification_counts", dict(metrics.get("line_classification_counts") or {}))

                unmatched_rows = list(analysis.get("unmatched_rows") or [])
                samples_map = dict(prof.get("chat_unmatched_line_samples") or {})
                for row in unmatched_rows:
                    norm = str(row.get("normalized_line") or "").strip()
                    if not norm:
                        continue
                    self._nick_profile_bump_counter(prof, "chat_unmatched_line_counter", norm)
                    if norm not in samples_map and len(samples_map) < 300:
                        samples_map[norm] = {
                            "raw_line": str(row.get("raw_line") or ""),
                            "normalized_line": norm,
                            "unmatched_reason": str(row.get("unmatched_reason") or ""),
                            "probable_intent": str(row.get("probable_intent") or ""),
                        }
                prof["chat_unmatched_line_samples"] = samples_map

                self._profile_extend_examples_unique(prof, "chat_examples_matched", list(examples.get("matched") or []), limit=20)
                self._profile_extend_examples_unique(prof, "chat_examples_unmatched", list(examples.get("unmatched") or []), limit=20)
                self._profile_extend_examples_unique(prof, "chat_examples_unmatched_detailed", list(examples.get("unmatched_detailed") or []), limit=40)
                self._profile_extend_examples_unique(prof, "chat_examples_normalized_vs_raw", list(examples.get("normalized_vs_raw") or []), limit=20)
                self._profile_extend_examples_unique(prof, "chat_examples_unresolved_nick", list(examples.get("unresolved_nick") or []), limit=20)
                self._profile_extend_examples_unique(prof, "chat_examples_nick_matched_known", list(examples.get("nick_matched_known") or []), limit=20)
                self._profile_extend_examples_unique(prof, "chat_examples_bad_ocr", list(examples.get("bad_ocr") or []), limit=20)
                self._profile_extend_examples_unique(
                    prof,
                    "chat_examples_line_classification_filtered",
                    list(examples.get("line_classification_filtered") or []),
                    limit=40,
                )

            significant_change = bool(
                result.table_context.chat_new_lines
                or result.table_context.chat_disappeared_lines
                or (delta is not None and delta >= self.chat_change_delta * 1.8)
            )
            if significant_change:
                chat_state["transition_until_frame"] = frame_idx + int(self.chat_transition_window)
        elif apply_cached_snapshot():
            result.parser_meta.chat_dual_path_debug = dict(dual_path_debug)
            if prof is not None:
                prof["chat_ocr_reused_cache"] = int(prof.get("chat_ocr_reused_cache", 0)) + 1
                prof["chat_cache_reuse_count"] = int(prof.get("chat_cache_reuse_count", 0)) + 1

        if prof is not None and analysis is None and chat_ocr_elapsed_ms > 0.0:
            prof["chat_ocr_ms"] = float(prof.get("chat_ocr_ms", 0.0) or 0.0) + float(chat_ocr_elapsed_ms)

        if should_read:
            self.state_aware.record_heavy_result(
                key="chat:main",
                entity="chat_full_shadow",
                value=self._chat_heavy_semantic_projection(analysis),
                cacheable=bool(result.table_context.chat_normalized or chat_text),
            )

        chat_state["last_signature"] = chat_sig
        chat_state["last_frame"] = frame_idx

        if self.debug_writer:
            self.debug_writer.save_crop(crop, f"chat_{chat_zone_name}")
            if chat_text:
                self.debug_writer.save_raw_ocr(chat_text, f"chat_{chat_zone_name}", 0.8 if self._should_try_vision_first() else 0.5)
    
    def _build_seat_map(self, result: FrameResult) -> None:
        """Build seat map from parsed nicknames."""
        seat_map = {}
        for seat in result.seats:
            if seat.nick and seat.seat_active:
                seat_map[seat.seat_no] = seat.nick
                seat.position_name = self.roi_template.get_seat_position_name(seat.seat_no)
        
        result.table_context.seat_map = seat_map

    def _parse_table_context(self, image: np.ndarray, result: FrameResult) -> None:
        """Parse table-level context."""
        result.table_context.room = self.roi_template.room
        result.table_context.layout_code = self.roi_template.layout_code

        # Estimate frame-level table size (6-max vs 8-max) from seat ROI signal
        result.table_context.table_size_max = self._estimate_table_size_max(image)
        
        # Pot value - try table_regions first (chat-first), then global zones (legacy)
        pot_roi = self.roi_template.get_table_region("pot_text_region")
        if self._manual_global_roi_applied:
            manual_pot_roi = self.roi_template.get_global_zone("pot_value")
            if manual_pot_roi is not None:
                pot_roi = manual_pot_roi
        if pot_roi is None:
            pot_roi = self.roi_template.get_global_zone("pot_value")
        
        if pot_roi:
            crop = self._crop_roi(image, pot_roi)
            if crop is not None:
                pot_text: Optional[str] = None
                pot_chips: Optional[int] = None
                pot_confidence = 0.0
                pot_decision = self.state_aware.evaluate_roi(
                    key="table:pot",
                    entity="pot",
                    crop=crop,
                )
                use_cached_pot = self.state_aware.should_skip_unchanged(
                    key="table:pot",
                    decision=pot_decision,
                )
                if use_cached_pot:
                    cached_pot = dict(self.state_aware.cached_result("table:pot", {}) or {})
                    pot_text = str(cached_pot.get("raw") or "") or None
                    pot_chips = _safe_int(cached_pot.get("chips"))
                    pot_confidence = float(cached_pot.get("confidence") or 0.0)
                    self.state_aware.record_skip("pot", reason="roi_unchanged")
                else:
                    if self._should_try_vision_first():
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="pot",
                            zone_id="table:pot",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            pot_text = v_res.raw_text
                            pot_chips = int(v_res.value) if v_res.value is not None else None
                            pot_confidence = float(getattr(v_res, "confidence", 0.0) or 0.0)

                    if pot_chips is None and self._allow_classic_fallback():
                        ocr_result = self._ocr_read(crop, mode="numeric", entity="pot")
                        if ocr_result.text:
                            pot_text = ocr_result.text
                            chips = parse_chips(ocr_result.text)
                            if chips > 0:
                                pot_chips = chips
                                pot_confidence = float(ocr_result.confidence or 0.0)

                    if pot_chips is None and self._zone_mode() == "classic_first_then_vision":
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="pot",
                            zone_id="table:pot",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            pot_text = v_res.raw_text
                            pot_chips = int(v_res.value) if v_res.value is not None else None
                            pot_confidence = float(getattr(v_res, "confidence", 0.0) or 0.0)

                if pot_chips is not None and pot_chips > 0:
                    result.table_context.pot_chips = int(pot_chips)
                    result.table_context.pot_top_observed_chips = int(pot_chips)
                    result.table_context.pot_top_status = "VISIBLE"
                elif pot_text:
                    result.table_context.pot_top_status = "UNREADABLE"
                result.table_context.pot_top_raw_text = pot_text
                result.table_context.pot_top_confidence = float(pot_confidence)
                # Explicitly do not populate the legacy display-unit field from
                # recorded-video chips.  Any BB presentation belongs downstream.
                result.table_context.pot_bb = None

                if not use_cached_pot:
                    self.state_aware.record_heavy_result(
                        key="table:pot",
                        entity="pot",
                        value={
                            "raw": pot_text,
                            "chips": pot_chips,
                            "confidence": float(pot_confidence),
                        },
                        cacheable=bool(
                            pot_chips is not None
                            or pot_text
                        ),
                    )

                result.parser_meta.pot_debug.update({
                    "top": {
                        "roi": "global.pot_value",
                        "raw_text": pot_text,
                        "parsed_chips": pot_chips,
                        "confidence": float(pot_confidence),
                        "status": result.table_context.pot_top_status,
                        "ocr_performed": not use_cached_pot,
                        "cache_reused": bool(use_cached_pot),
                        "unit": "chips",
                    }
                })

                if self.debug_writer:
                    self.debug_writer.save_crop(crop, "global_pot_value")
                    if pot_text:
                        self.debug_writer.save_raw_ocr(pot_text, "global_pot_value", 0.7)
        
        # Board region (chat-first)
        board_roi = self.roi_template.get_table_region("board_region")
        if board_roi:
            crop = self._crop_roi(image, board_roi)
            if crop is not None and self.debug_writer:
                self.debug_writer.save_crop(crop, "board_region")
            # TODO: Board card recognition not implemented yet

        # Hero cards
        hero_cards_roi = self.roi_template.get_hero_zone("cards")
        if hero_cards_roi is None:
            hero_cards_roi = self.roi_template.get_table_region("hero_seat_region")
        if hero_cards_roi:
            crop = self._crop_roi(image, hero_cards_roi)
            if crop is not None and self.debug_writer:
                self.debug_writer.save_crop(crop, "hero_cards")
            # TODO: Card recognition not implemented yet

    def _parse_hand_number(self, image: np.ndarray, result: FrameResult) -> None:
        """Read the manually calibrated vertical hand identifier conservatively."""

        if (
            self._hand_number_last_frame_index is not None
            and int(self._current_frame_index) <= self._hand_number_last_frame_index
        ):
            self.hand_number_stabilizer.reset()
        self._hand_number_last_frame_index = int(self._current_frame_index)

        zone = self.roi_template.get_global_zone("hand_number") if self.roi_template else None
        crop = self._crop_roi(image, zone) if zone is not None else None

        def read_number(processed: np.ndarray) -> tuple[str, float]:
            ocr_result = self._ocr_read(processed, mode="numeric", entity="hand_number")
            return str(getattr(ocr_result, "text", "") or ""), float(
                getattr(ocr_result, "confidence", 0.0) or 0.0
            )

        reading = self.hand_number_stabilizer.observe(
            crop,
            frame_index=int(self._current_frame_index),
            ocr=read_number,
        )
        result.table_context.hand_number_raw = reading.raw_ocr or None
        result.table_context.hand_number = reading.stable_hand_number
        result.table_context.hand_number_roi_changed = reading.roi_changed
        result.table_context.hand_number_boundary_emitted = reading.boundary_emitted
        result.table_context.hand_number_boundary_frame_index = reading.boundary_frame_index
        result.parser_meta.hand_number_debug = {
            "roi_available": bool(crop is not None and crop.size),
            "raw_ocr": reading.raw_ocr,
            "normalized_ocr": reading.normalized_ocr,
            "stable_hand_number": reading.stable_hand_number,
            "previous_hand_number": reading.previous_hand_number,
            "roi_changed": reading.roi_changed,
            "visual_delta": reading.visual_delta,
            "ocr_performed": reading.ocr_performed,
            "boundary_emitted": reading.boundary_emitted,
            "boundary_frame_index": reading.boundary_frame_index,
            "candidate_hand_number": reading.candidate_hand_number,
            "candidate_hits": reading.candidate_hits,
            "unresolved": reading.unresolved,
            "preprocess": "crop -> rotate_90_ccw -> scale_4x -> grayscale -> CLAHE -> digit OCR",
        }
        if zone is None:
            result.parser_meta.hand_number_debug["reason"] = "roi_unavailable"
        if self.debug_writer and crop is not None and crop.size:
            self.debug_writer.save_crop(crop, "hand_number_raw")
            self.debug_writer.save_crop(
                preprocess_hand_number_roi(crop),
                "hand_number_rotated_preprocessed",
            )
            self.debug_writer.save_raw_ocr(
                reading.raw_ocr,
                "hand_number",
                1.0 if reading.normalized_ocr is not None else 0.0,
            )

    def _parse_ante(
        self,
        image: np.ndarray,
        result: FrameResult,
        *,
        checkpoint_due: bool = False,
        phase_debug: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Read the stage-aware central ANTE/POT ROI without changing geometry."""

        zone = self.roi_template.get_global_zone("ante") if self.roi_template else None
        crop = self._crop_roi(image, zone) if zone is not None else None

        def read_amount(processed: np.ndarray) -> tuple[str, float]:
            entity = (
                "ante"
                if self.central_ante_pot_reader.mode is CentralROISemantic.ANTE
                else "pot_center"
            )
            ocr_result = self._ocr_read(processed, mode="numeric", entity=entity)
            return str(getattr(ocr_result, "text", "") or ""), float(
                getattr(ocr_result, "confidence", 0.0) or 0.0
            )

        reading = self.central_ante_pot_reader.observe(
            crop,
            frame_index=int(self._current_frame_index),
            checkpoint_due=bool(checkpoint_due),
            ocr=read_amount,
        )
        result.table_context.central_roi_semantic_mode = reading.semantic_mode.value
        result.table_context.central_roi_checkpoint_due = bool(reading.checkpoint_due)
        result.table_context.central_roi_ocr_performed = bool(reading.ocr_performed)
        if reading.semantic_mode is CentralROISemantic.ANTE:
            result.table_context.ante_visible = (
                True if reading.parsed_chips is not None else False if reading.status == "ABSENT" else None
            )
            result.table_context.ante_amount = reading.parsed_chips
            result.table_context.ante_confidence = reading.confidence
            result.table_context.ante_status = reading.status
            result.table_context.ante_observed_frame_index = reading.frame_index
            result.table_context.ante_observed_timestamp_sec = reading.timestamp_sec
        else:
            result.table_context.ante_visible = None
            result.table_context.ante_amount = None
            result.table_context.ante_confidence = 0.0
            result.table_context.ante_status = "NOT_ACTIVE"
            result.table_context.pot_center_raw_text = reading.raw_text or None
            result.table_context.pot_center_observed_chips = reading.parsed_chips
            result.table_context.pot_center_confidence = reading.confidence
            result.table_context.pot_center_status = reading.status

        central_debug = {
            "roi_available": bool(crop is not None and crop.size),
            "roi": "global.ante",
            "semantic_mode": reading.semantic_mode.value,
            "status": reading.status,
            "parsed_chips": reading.parsed_chips,
            "confidence": reading.confidence,
            "raw_text": reading.raw_text,
            "frame_index": reading.frame_index,
            "timestamp_sec": reading.timestamp_sec,
            "roi_changed": reading.roi_changed,
            "visual_delta": reading.visual_delta,
            "ocr_performed": reading.ocr_performed,
            "checkpoint_due": reading.checkpoint_due,
            "reason": reading.reason,
            "boundary_signal": False,
            "unit": "chips",
            "phase": dict(phase_debug or {}),
            "preprocess": "crop -> scale_4x -> grayscale -> CLAHE -> Otsu -> digit OCR",
        }
        result.parser_meta.ante_debug = dict(central_debug)
        result.parser_meta.pot_debug["center"] = dict(central_debug)
        if self.debug_writer and crop is not None and crop.size:
            semantic = reading.semantic_mode.value.lower()
            self.debug_writer.save_crop(crop, f"central_{semantic}_raw")
            self.debug_writer.save_crop(
                preprocess_ante_roi(crop), f"central_{semantic}_preprocessed"
            )
            self.debug_writer.save_raw_ocr(
                reading.raw_text, f"central_{semantic}", reading.confidence
            )

    def _parse_tournament_context(self, image: np.ndarray, result: FrameResult) -> None:
        """Parse tournament context."""
        # Players left
        pl_roi = self.roi_template.get_global_zone("players_left")
        if pl_roi:
            crop = self._crop_roi(image, pl_roi, anchor="content")
            if crop is not None:
                players_raw: Optional[str] = None
                players_val: Optional[int] = None
                players_conf = 0.0
                players_decision = self.state_aware.evaluate_roi(
                    key="table:players_left",
                    entity="players_left",
                    crop=crop,
                )
                use_cached_players = self.state_aware.should_skip_unchanged(
                    key="table:players_left",
                    decision=players_decision,
                )
                if use_cached_players:
                    cached_players = dict(
                        self.state_aware.cached_result("table:players_left", {}) or {}
                    )
                    players_raw = str(cached_players.get("raw") or "") or None
                    players_val = _safe_int(cached_players.get("value"))
                    players_conf = float(cached_players.get("confidence") or 0.0)
                    self.state_aware.record_skip("players_left", reason="roi_unchanged")
                else:
                    if self._should_try_vision_first():
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="players_left",
                            zone_id="global:players_left",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            players_raw = v_res.raw_text
                            players_val = int(v_res.value) if v_res.value is not None else None
                            players_conf = 0.8 if players_val is not None else 0.0

                    if players_val is None and self._allow_classic_fallback():
                        crop_ocr = self._remap_content_bbox(crop, mode="numeric")
                        ocr_result = self._ocr_read(crop_ocr, mode="numeric", entity="players_left")
                        players_raw = ocr_result.text or players_raw
                        val, conf = parse_int(ocr_result.text)
                        if val is not None:
                            players_val = val
                            players_conf = conf

                    if players_val is None and self._zone_mode() == "classic_first_then_vision":
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="players_left",
                            zone_id="global:players_left",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            players_raw = v_res.raw_text or players_raw
                            players_val = int(v_res.value) if v_res.value is not None else None
                            players_conf = 0.8 if players_val is not None else players_conf

                result.tournament_context.players_left_raw = players_raw
                result.tournament_context.players_left = players_val
                if not use_cached_players:
                    self.state_aware.record_heavy_result(
                        key="table:players_left",
                        entity="players_left",
                        value={
                            "raw": players_raw,
                            "value": players_val,
                            "confidence": players_conf,
                        },
                        cacheable=players_val is not None,
                    )
                if players_conf < CONF_MEDIUM and players_val is not None:
                    result.add_low_field("tournament_context.players_left")
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, "global_players_left")
                    if players_raw:
                        self.debug_writer.save_raw_ocr(players_raw, "global_players_left", players_conf)

        # Paid places
        pp_roi = self.roi_template.get_global_zone("paid_places")
        if pp_roi:
            crop = self._crop_roi(image, pp_roi)
            if crop is not None:
                paid_decision = self.state_aware.evaluate_roi(
                    key="table:paid_places",
                    entity="paid_places",
                    crop=crop,
                )
                use_cached_paid = self.state_aware.should_skip_unchanged(
                    key="table:paid_places",
                    decision=paid_decision,
                )
                if use_cached_paid:
                    cached_paid = dict(
                        self.state_aware.cached_result("table:paid_places", {}) or {}
                    )
                    paid_raw = str(cached_paid.get("raw") or "") or None
                    val = _safe_int(cached_paid.get("value"))
                    conf = float(cached_paid.get("confidence") or 0.0)
                    self.state_aware.record_skip("paid_places", reason="roi_unchanged")
                else:
                    ocr_result = self._ocr_read(crop, mode="numeric", entity="paid_places")
                    paid_raw = ocr_result.text or None
                    val, conf = parse_int(ocr_result.text)
                    self.state_aware.record_heavy_result(
                        key="table:paid_places",
                        entity="paid_places",
                        value={"raw": paid_raw, "value": val, "confidence": conf},
                        cacheable=val is not None,
                    )
                result.tournament_context.paid_places_raw = paid_raw
                result.tournament_context.paid_places = val
                if conf < CONF_MEDIUM and val is not None:
                    result.add_low_field("tournament_context.paid_places")
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, "global_paid_places")
                    self.debug_writer.save_raw_ocr(
                        str(paid_raw or ""),
                        "global_paid_places",
                        float(conf),
                    )

        # Tournament name
        tn_roi = self.roi_template.get_global_zone("tournament_name")
        if tn_roi:
            crop = self._crop_roi(image, tn_roi)
            if crop is not None:
                name_decision = self.state_aware.evaluate_roi(
                    key="table:tournament_name",
                    entity="tournament_name",
                    crop=crop,
                )
                use_cached_name = self.state_aware.should_skip_unchanged(
                    key="table:tournament_name",
                    decision=name_decision,
                )
                if use_cached_name:
                    tournament_name = str(
                        self.state_aware.cached_result("table:tournament_name", "") or ""
                    ) or None
                    self.state_aware.record_skip("tournament_name", reason="roi_unchanged")
                else:
                    ocr_result = self._ocr_read(crop, entity="tournament_name")
                    tournament_name = ocr_result.text or None
                    self.state_aware.record_heavy_result(
                        key="table:tournament_name",
                        entity="tournament_name",
                        value=tournament_name,
                        cacheable=bool(tournament_name),
                    )
                result.tournament_context.tournament_name_raw = tournament_name
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, "global_tournament_name")
                    self.debug_writer.save_raw_ocr(
                        str(tournament_name or ""),
                        "global_tournament_name",
                        0.7,
                    )

        # Buy-in
        bi_roi = self.roi_template.get_global_zone("buy_in")
        if bi_roi:
            crop = self._crop_roi(image, bi_roi)
            if crop is not None:
                buy_in_decision = self.state_aware.evaluate_roi(
                    key="table:buy_in",
                    entity="buy_in",
                    crop=crop,
                )
                use_cached_buy_in = self.state_aware.should_skip_unchanged(
                    key="table:buy_in",
                    decision=buy_in_decision,
                )
                if use_cached_buy_in:
                    buy_in = str(self.state_aware.cached_result("table:buy_in", "") or "") or None
                    self.state_aware.record_skip("buy_in", reason="roi_unchanged")
                else:
                    ocr_result = self._ocr_read(crop, entity="buy_in")
                    buy_in = ocr_result.text or None
                    self.state_aware.record_heavy_result(
                        key="table:buy_in",
                        entity="buy_in",
                        value=buy_in,
                        cacheable=bool(buy_in),
                    )
                result.tournament_context.buy_in_raw = buy_in
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, "global_buy_in")
                    self.debug_writer.save_raw_ocr(str(buy_in or ""), "global_buy_in", 0.7)

    def _parse_stage(self, image: np.ndarray, result: FrameResult) -> None:
        """Parse tournament stage from banner color."""
        stage_roi = self.roi_template.get_global_zone("stage_color_banner")
        if stage_roi is None:
            result.stage.stage_code = "unknown"
            result.stage.stage_confidence = 0.0
            return

        crop = self._crop_roi(image, stage_roi)
        if crop is None or crop.size == 0:
            result.stage.stage_code = "unknown"
            result.stage.stage_confidence = 0.0
            return

        stage_decision = self.state_aware.evaluate_roi(
            key="table:stage",
            entity="stage",
            crop=crop,
        )
        if self.state_aware.should_skip_unchanged(
            key="table:stage",
            decision=stage_decision,
        ):
            cached_stage = dict(self.state_aware.cached_result("table:stage", {}) or {})
            result.stage.stage_color_raw = str(cached_stage.get("color") or "") or None
            result.stage.stage_code = str(cached_stage.get("code") or "unknown")
            result.stage.stage_confidence = float(cached_stage.get("confidence") or 0.0)
            self.state_aware.record_skip("stage", reason="roi_unchanged")
            if self.debug_writer:
                self.debug_writer.save_crop(crop, "global_stage_color_banner")
            return

        self.state_aware.record_actual_read("stage")
        # Detect dominant color
        color = self._detect_banner_color(crop)
        # Empty/black banner crop in current layout -> deterministic fallback for dataset contract
        if color in ["dark", "unknown"] and float(np.mean(crop)) < 2.0:
            color = "orange"
        result.stage.stage_color_raw = color
        stage_code = self.roi_template.get_stage_by_color(color)
        stage_aliases = {
            "late_reg_or_running": "late_reg",
            "running": "late_reg",
        }
        result.stage.stage_code = stage_aliases.get(stage_code, stage_code)

        # Confidence based on whether we detected a known color
        if color in ["orange", "red", "green"]:
            result.stage.stage_confidence = CONF_HIGH
        elif color == "dark":
            result.stage.stage_confidence = CONF_LOW
        else:
            result.stage.stage_confidence = CONF_LOW
            result.add_low_field("stage.stage_code")

        self.state_aware.record_heavy_result(
            key="table:stage",
            entity="stage",
            value={
                "color": result.stage.stage_color_raw,
                "code": result.stage.stage_code,
                "confidence": result.stage.stage_confidence,
            },
        )

        if self.debug_writer:
            self.debug_writer.save_crop(crop, "global_stage_color_banner")

    def _detect_banner_color(self, crop: np.ndarray) -> str:
        """Detect dominant color in banner region.

        Returns: 'orange', 'dark', 'red', 'green', or 'unknown'
        """
        if crop is None or crop.size == 0:
            return "unknown"

        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Ignore dark/desaturated background and classify by colored pixels only
        colored_mask = (s > 45) & (v > 70)
        colored_ratio = float(np.mean(colored_mask))

        if colored_ratio < 0.01:
            return "dark" if float(np.mean(v)) < 110 else "unknown"

        orange_count = int(np.sum(colored_mask & (h >= 8) & (h <= 32)))
        red_count = int(np.sum(colored_mask & ((h <= 10) | (h >= 170))))
        green_count = int(np.sum(colored_mask & (h >= 35) & (h <= 85)))

        counts = {
            "orange": orange_count,
            "red": red_count,
            "green": green_count,
        }
        dominant = max(counts, key=counts.get)
        if counts[dominant] > 0:
            return dominant

        return "unknown"

    def _estimate_table_size_max(self, image: np.ndarray) -> int:
        """Estimate 6-max vs 8-max from seat regions on current frame."""
        seat_count = len(self.roi_template.seats)
        if seat_count < 8:
            return 6 if seat_count <= 6 else seat_count

        # In 6-max layout seats 7/8 are typically visually inactive.
        seat7_active = self._seat_has_textlike_signal(image, 7)
        seat8_active = self._seat_has_textlike_signal(image, 8)
        if seat7_active or seat8_active:
            return 8
        return 6

    def _seat_has_textlike_signal(self, image: np.ndarray, seat_no: int) -> bool:
        """Detect text-like/high-contrast signal in seat name/stack crops."""
        zones = self.roi_template.get_all_seat_zones(seat_no)
        if not zones:
            return False

        for zone_name in ("name", "stack_chips", "stack_bb"):
            zone = zones.get(zone_name)
            if zone is None:
                continue
            crop = self._crop_roi(image, zone)
            if crop is None or crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
            std_val = float(np.std(gray))
            bright_ratio = float(np.mean(gray > 165))
            mean_val = float(np.mean(gray))
            if mean_val > 20 and (std_val > 18 or bright_ratio > 0.04):
                return True
        return False

    def _showdown_player_identity(self, seat_no: int) -> Optional[str]:
        known = dict((self._chat_state or {}).get("known_nicks_map") or {})
        value = str(known.get(int(seat_no)) or known.get(str(int(seat_no))) or "").strip()
        if value:
            return value
        state = self._nick_get_state(int(seat_no)) if self.enable_nick_temporal_cache else {}
        value = str((state or {}).get("stable_nick") or "").strip()
        if value:
            return value
        cached = self.state_aware.cached_seat(int(seat_no))
        value = str(getattr(cached, "nick", None) or "").strip()
        return value or None

    def _parse_showdown_overlays(self, image: np.ndarray, result: FrameResult) -> None:
        """Run the per-seat visual gate before any nick/stack/sizing OCR."""

        previously_active = set(self._showdown_overlay_current)
        self._showdown_overlay_current = {}
        debug_by_seat: Dict[int, Dict[str, Any]] = {}
        seat_count = len(self.roi_template.seats) if self.roi_template else 0
        candidates: Dict[int, Dict[str, Any]] = {}
        for seat_no in range(1, seat_count + 1):
            zones = self.roi_template.get_all_seat_zones(seat_no)
            # Some calibrated layouts intentionally leave the optional
            # showdown zones unset.  PokerDom overlays replace the ordinary
            # nick/stack rows in the same seat band, so those calibrated ROIs
            # are a safe visual-gate fallback (OCR still runs only after the
            # pale/color overlay gate fires).
            status_zone = (
                zones.get("showdown_status")
                or zones.get("nick")
                or zones.get("name")
            )
            info_zone = (
                zones.get("showdown_info_bar")
                or zones.get("stack")
                or zones.get("stack_chips")
            )
            status_crop = self._crop_roi(image, status_zone) if status_zone is not None else None
            info_crop = self._crop_roi(image, info_zone) if info_zone is not None else None
            candidates[seat_no] = {
                "status_zone": status_zone,
                "info_zone": info_zone,
                "status_crop": status_crop,
                "info_crop": info_crop,
                "roi_fallback": {
                    "status_from_nick": zones.get("showdown_status") is None,
                    "info_from_stack": zones.get("showdown_info_bar") is None,
                },
                "features": self.showdown_overlay_detector.inspect(status_crop, info_crop),
            }
        green_candidate_count = sum(
            bool(row["features"].status_green_active) for row in candidates.values()
        )
        yellow_candidate_count = sum(
            bool(row["features"].status_yellow_active) for row in candidates.values()
        )
        for seat_no in range(1, seat_count + 1):
            candidate = candidates[seat_no]
            status_zone = candidate["status_zone"]
            info_zone = candidate["info_zone"]
            status_crop = candidate["status_crop"]
            info_crop = candidate["info_crop"]
            features = candidate["features"]
            same_color_count = (
                green_candidate_count
                if features.status_green_active
                else yellow_candidate_count
                if features.status_yellow_active
                else 0
            )
            status_context_supported = bool(same_color_count >= 2)
            debug_row: Dict[str, Any] = {
                "visual_gate_active": bool(features.active),
                "visual_features": features.as_dict(),
                "roi_fallback": dict(candidate.get("roi_fallback") or {}),
                "same_color_status_candidates": int(same_color_count),
                "status_context_supported": status_context_supported,
                "ocr_performed": False,
            }

            if not features.active:
                self.showdown_occurrence_tracker.observe(
                    seat_no, ShowdownOverlayState.NONE, self._current_frame_index
                )
                debug_by_seat[seat_no] = debug_row
                continue

            status_ocr = self._ocr_read(
                status_crop,
                mode="chat",
                entity="showdown_status",
            ) if status_crop is not None and status_crop.size else None
            info_ocr = self._ocr_read(
                info_crop,
                mode="chat",
                entity="showdown_info_bar",
            ) if info_crop is not None and info_crop.size else None
            reading = self.showdown_overlay_detector.interpret(
                features,
                raw_status_ocr=str(getattr(status_ocr, "text", "") or ""),
                status_ocr_confidence=float(getattr(status_ocr, "confidence", 0.0) or 0.0),
                raw_info_bar_ocr=str(getattr(info_ocr, "text", "") or ""),
                info_ocr_confidence=float(getattr(info_ocr, "confidence", 0.0) or 0.0),
                status_context_supported=status_context_supported,
            )
            debug_row.update({
                "ocr_performed": True,
                "interpreted_state": reading.state.value,
            })
            occurrence = self.showdown_occurrence_tracker.observe(
                seat_no, reading.state, self._current_frame_index
            )
            if occurrence is None:
                debug_by_seat[seat_no] = debug_row
                continue

            source_rois: Dict[str, List[int]] = {}
            for name, zone in (
                ("showdown_status", status_zone),
                ("showdown_info_bar", info_zone),
            ):
                rect = self._resolve_roi_rect(image, zone)
                if rect is not None:
                    source_rois[name] = [int(v) for v in rect]
            timestamp_sec = None
            if self.source_fps is not None and float(self.source_fps) > 0:
                timestamp_sec = round(
                    float(self._current_frame_index) / float(self.source_fps), 6
                )
            ocr_confidence = max(
                float(reading.status_ocr_confidence),
                float(reading.info_ocr_confidence),
            )
            observation = ShowdownOverlayObservation(
                seat_no=seat_no,
                player=self._showdown_player_identity(seat_no),
                frame_index=int(self._current_frame_index),
                timestamp_sec=timestamp_sec,
                hand_number=result.table_context.hand_number,
                state=reading.state.value,
                raw_status_ocr=reading.raw_status_ocr,
                normalized_status=reading.normalized_status,
                raw_info_bar_ocr=reading.raw_info_bar_ocr,
                normalized_info_bar=reading.normalized_info_bar,
                hand_class=reading.hand_class,
                displayed_hand_description=reading.displayed_hand_description,
                equity_percent=reading.equity_percent,
                split_marker=reading.split_marker,
                winner_marker=reading.winner_marker,
                showing_marker=reading.showing_marker,
                overlay_visual_confidence=reading.overlay_visual_confidence,
                status_ocr_confidence=reading.status_ocr_confidence,
                info_ocr_confidence=reading.info_ocr_confidence,
                ocr_confidence=ocr_confidence,
                source_rois=source_rois,
                occurrence_id=str(occurrence["occurrence_id"]),
                first_frame_index=int(occurrence["first_frame_index"]),
                last_frame_index=int(occurrence["last_frame_index"]),
                stable_frames=int(occurrence["stable_frames"]),
                is_new_occurrence=bool(occurrence["is_new_occurrence"]),
                visual_features=features.as_dict(),
            )
            result.showdown_overlays.append(observation)
            self._showdown_overlay_current[seat_no] = {
                "reading": reading,
                "observation": observation,
            }
            debug_row.update({
                "ocr_performed": True,
                "state": reading.state.value,
                "normalized_status": reading.normalized_status,
                "occurrence_id": observation.occurrence_id,
                "is_new_occurrence": observation.is_new_occurrence,
                "occluded_rois": ["nick", "stack", "sizing"],
            })
            debug_by_seat[seat_no] = debug_row

        self._showdown_overlay_released_seats = (
            previously_active - set(self._showdown_overlay_current)
        )
        result.parser_meta.showdown_overlay_debug = {
            "source": "pokerdom_per_seat_showdown_overlay",
            "gate_before_ocr": True,
            "status_context_policy": "same_color_multi_seat_or_showdown_word_or_info_bar",
            "active_seats": sorted(self._showdown_overlay_current),
            "released_seats": sorted(self._showdown_overlay_released_seats),
            "by_seat": debug_by_seat,
        }

    def _finalize_showdown_observations(self, result: FrameResult) -> None:
        seats = {int(seat.seat_no): seat for seat in result.seats}
        for observation in result.showdown_overlays:
            seat = seats.get(int(observation.seat_no))
            if seat is not None and seat.nick:
                observation.player = seat.nick
            observation.hand_number = result.table_context.hand_number
        result.parser_meta.showdown_overlay_debug["observations"] = [
            row.model_dump() for row in result.showdown_overlays
        ]

    def _parse_seats(self, image: np.ndarray, result: FrameResult) -> None:
        """Parse all seats."""
        # Get number of seats from template
        seat_count = len(self.roi_template.seats)
        if seat_count == 0:
            seat_count = result.table_context.table_size_max
        seat_iterable = range(1, seat_count + 1)
        if self.nick_seat_allowlist:
            seat_iterable = [s for s in seat_iterable if s in self.nick_seat_allowlist]

        unresolved_now: set[int] = set()
        prof = self._nick_profile_frame
        for i in seat_iterable:
            seat_info, nick_state = self._parse_single_seat(image, i)
            result.seats.append(seat_info)
            if nick_state in {"unresolved", "occluded", "overlay_retry_deferred", "transition_candidate_reuse"}:
                unresolved_now.add(i)
            if seat_info.nick is None and prof is not None:
                self._nick_profile_bump_counter(prof, "nick_missing_by_seat", str(i))

        if self.enable_nick_temporal_cache:
            self._nick_unresolved_seats = unresolved_now
        else:
            self._nick_unresolved_seats.clear()

        if self._nick_profile_frame is not None:
            self._nick_profile_frame["unresolved_seats_curr"] = len(unresolved_now)

    def _parse_single_seat(self, image: np.ndarray, seat_no: int) -> tuple[SeatInfo, str]:
        """Parse a single seat."""
        seat = SeatInfo(seat_no=seat_no, seat_active=False)
        zones = self.roi_template.get_all_seat_zones(seat_no)
        nick_state_label = "not_parsed"

        if not zones:
            seat.confidence_score = 0.0
            seat.confidence_low_fields.append("all")
            return seat, "unresolved"

        possible_entities: List[str] = []
        if "name" in zones:
            possible_entities.append("nick")
        if "stack_chips" in zones or "stack_bb" in zones:
            possible_entities.append("stack")
        if "action_label" in zones or "bet_amount_bb" in zones:
            possible_entities.append("action")
        showdown = self._showdown_overlay_current.get(int(seat_no))
        if showdown is not None:
            for entity in possible_entities:
                self.state_aware.mark_possible(entity)
                self.state_aware.record_skip(entity, reason="showdown_overlay_occluded")
            seat.nick = self._showdown_player_identity(seat_no)
            # The resolved seat identity is continuity evidence.  The covered
            # ROI produced no nickname observation in this frame, so do not
            # publish the cached identity as raw OCR.
            seat.nick_raw = None
            seat.seat_active = bool(seat.nick)
            seat.stack_visible = False
            seat.stack_trusted = False
            seat.stack_state_reason = "showdown_overlay_occluded"
            seat.occluded_rois = ["nick", "stack", "sizing"]
            seat.confidence_low_fields.extend(["nick_occluded", "stack_occluded", "sizing_occluded"])
            seat.confidence_score = 0.5 if seat.nick else 0.0
            return seat, "showdown_overlay_occluded"
        terminal_state = self.state_aware.terminal_state(seat_no)
        if terminal_state is not None:
            for entity in possible_entities:
                self.state_aware.mark_possible(entity)
            if not self.state_aware.gating_enabled:
                for entity in possible_entities:
                    self.state_aware.record_shadow_skip(entity)
            else:
                cached = self.state_aware.cached_seat(seat_no)
                seat.seat_active = True
                seat.in_hand = terminal_state is SeatHandState.ALL_IN
                seat.nick = cached.nick
                # Terminal-state reuse is resolved cache state, not a fresh
                # nickname observation.
                seat.nick_raw = None
                if cached.latest_stack is not None:
                    if cached.stack_zone_name == "stack_bb":
                        seat.stack_bb = float(cached.latest_stack)
                        seat.stack_bb_raw = self._stack_value_to_text(
                            cached.latest_stack,
                            "stack_bb",
                        )
                        seat.stack_bucket = self._get_stack_bucket(float(cached.latest_stack))
                    else:
                        seat.stack_chips = int(round(float(cached.latest_stack)))
                        seat.stack_chips_raw = self._stack_value_to_text(
                            cached.latest_stack,
                            "stack_chips",
                        )
                has_stack = seat.stack_chips is not None or seat.stack_bb is not None
                seat.confidence_score = 1.0 if seat.nick and has_stack else (0.5 if seat.nick or has_stack else 0.0)
                for entity in possible_entities:
                    if terminal_state is SeatHandState.FOLDED:
                        self.state_aware.record_fold_avoided(entity)
                    else:
                        self.state_aware.record_skip(entity, reason="state")
                return seat, f"{terminal_state.value}_cache"

        prof = self._nick_profile_frame
        frame_idx = int(self._current_frame_index)
        state = self._nick_get_state(seat_no) if self.enable_nick_temporal_cache else {}
        overlay_candidate_filtered = False
        filtered_reasons: List[str] = []
        transition_candidate_reused = False
        historical_candidate_reused = False
        overlay_action_hint: Optional[str] = None
        occluded_now = False
        nick_crop_present = False
        nick_roi_decision: Optional[ROIChangeDecision] = None
        nick_identity_decision: Optional[NickIdentityDecision] = None
        nick_ocr_calls_for_seat = 0
        nick_observed_conf = 0.0
        raw_nickname_observation: Optional[str] = None
        coarse_slot = self._nick_coarse_frame if (self.enable_nick_transition_coarse_scan and self.enable_nick_transition_patch) else {}

        # Parse nick
        if "name" in zones:
            nick_t0 = time.perf_counter()
            if prof is not None:
                prof["seats_total"] += 1
            crop = self._crop_roi(image, zones["name"], anchor="content")
            if crop is not None and crop.size > 0:
                nick_crop_present = True
                nick_roi_decision = self.state_aware.evaluate_roi(
                    key=f"seat:{seat_no}:nick",
                    entity="nick",
                    crop=crop,
                )
                if prof is not None:
                    prof["seats_with_name_crop"] += 1
                nick_text: Optional[str] = None
                nick_conf = 0.0
                winning_score = 0.0
                winning_route = ""
                ocr_calls_for_seat = 0
                text_calls_for_seat = 0
                default_calls_for_seat = 0
                stable_nick = str(state.get("stable_nick") or "") if state else ""
                stable_conf = float(state.get("stable_conf", 0.0) or 0.0) if state else 0.0
                stable_hits = int(state.get("stable_hits", 0) or 0) if state else 0
                stable_ready = bool(
                    stable_nick
                    and self._is_cacheable_nick(stable_nick)
                    and stable_hits >= self.nick_stable_min_hits
                    and stable_conf >= self.nick_stable_min_conf
                )
                has_stable = stable_ready
                provisional_stable_available = bool(
                    not has_stable and stable_nick and self._is_cacheable_nick(stable_nick)
                )
                was_unresolved = bool(self.enable_nick_temporal_cache and seat_no in self._nick_unresolved_seats)
                last_ocr_frame = int(state.get("last_ocr_frame", -1) or -1) if state else -1
                recent_ocr = last_ocr_frame >= 0 and (frame_idx - last_ocr_frame) <= self.nick_stable_skip_max_interval

                prev_sig = state.get("last_signature") if state else None
                curr_sig = self._nick_signature(crop)
                sig_delta = self._nick_signature_delta(prev_sig, curr_sig)
                player_change_signal = bool(has_stable and sig_delta is not None and sig_delta >= self.nick_signature_change_delta)
                if player_change_signal and self.enable_nick_temporal_cache:
                    state["stable_nick"] = None
                    state["stable_conf"] = 0.0
                    state["stable_hits"] = 0
                    state["overlay_block_streak"] = 0
                    state["blocked_until_frame"] = -1
                    state["overlay_recent_until"] = -1
                    has_stable = False
                    stable_nick = ""
                    stable_conf = 0.0
                    was_unresolved = True
                retry_reason = "stable_refresh"
                if player_change_signal:
                    retry_reason = "player_change"
                elif was_unresolved:
                    retry_reason = "was_unresolved"
                elif not has_stable:
                    retry_reason = "no_stable"

                blocked_until = int(state.get("blocked_until_frame", -1) or -1) if state else -1
                overlay_block_active = bool(self.enable_nick_temporal_cache and frame_idx <= blocked_until)
                overlay_recent_active = bool(self.enable_nick_temporal_cache and state and self._transition_recent_active(state, frame_idx))
                overlay_release_signal = bool(sig_delta is not None and sig_delta >= self.nick_overlay_release_delta)
                occluded_now = bool(self.enable_nick_occlusion_gate and self._is_nick_roi_occluded(crop, seat_no=seat_no))
                coarse_slot = self._nick_coarse_frame if (self.enable_nick_transition_coarse_scan and self.enable_nick_transition_patch) else {}
                coarse_enabled = bool(coarse_slot.get("enabled"))
                coarse_event_active = bool(coarse_slot.get("event_active"))
                coarse_global_change = bool(coarse_slot.get("global_change_detected"))
                coarse_seat_change = bool((coarse_slot.get("seat_changes") or {}).get(seat_no, False))
                coarse_transition_signal = bool(coarse_enabled and (coarse_seat_change or coarse_global_change))
                nick_identity_decision = self.state_aware.evaluate_nick_identity(
                    seat_no=seat_no,
                    roi_decision=nick_roi_decision,
                    crop_present=True,
                    temporarily_occluded=occluded_now,
                    production_new_hand=self._state_hand_changed_this_frame,
                    credible_transition_signal=bool(coarse_seat_change),
                )
                transition_context = bool(
                    self.enable_nick_transition_patch
                    and (
                        overlay_recent_active
                        or coarse_event_active
                        or retry_reason in {"no_stable", "was_unresolved", "stable_refresh"}
                        or transition_candidate_reused
                    )
                )
                historical_candidate = self._nick_history_candidate(
                    seat_no=seat_no,
                    frame_idx=frame_idx,
                    curr_sig=curr_sig,
                    sig_delta=sig_delta,
                )
                if prof is not None and (overlay_block_active or occluded_now or overlay_recent_active or coarse_transition_signal):
                    prof["coarse_scan_transition_frames_count"] = int(prof.get("coarse_scan_transition_frames_count", 0)) + 1

                production_identity_nick = self.state_aware.trusted_nick_for_seat(seat_no)
                if (
                    self.state_aware.nick_identity_production_enabled
                    and nick_identity_decision is NickIdentityDecision.SAFE_REUSE
                    and production_identity_nick is not None
                ):
                    nick_state_label = "session_identity_reuse"
                    nick_text = production_identity_nick
                    nick_conf = max(
                        CONF_MEDIUM,
                        float(self.state_aware.session.identity(seat_no).confidence),
                    )
                    if prof is not None:
                        prof["seats_reused_from_cache"] += 1
                    saved_calls = int(
                        state.get(
                            "last_ocr_call_count",
                            2 if self.enable_nick_fast_path else 4,
                        )
                        or 1
                    )
                    self._nick_profile_save_estimate(
                        prof,
                        "session_identity",
                        max(1, saved_calls),
                    )

                elif (
                    overlay_block_active
                    and not occluded_now
                    and not player_change_signal
                    and not overlay_release_signal
                ):
                    nick_state_label = "overlay_retry_deferred"
                    if prof is not None:
                        prof["overlay_retry_deferred_count"] = int(prof.get("overlay_retry_deferred_count", 0)) + 1
                    if has_stable:
                        nick_text = stable_nick
                        nick_conf = max(CONF_MEDIUM, stable_conf)
                        if prof is not None:
                            prof["seats_reused_from_cache"] += 1
                    elif self.enable_nick_transition_patch and provisional_stable_available and not player_change_signal:
                        nick_text = stable_nick
                        nick_conf = max(CONF_LOW, stable_conf)
                        winning_route = "provisional_stable_reuse"
                        transition_candidate_reused = True
                        if prof is not None:
                            prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                            prof["seats_reused_from_cache"] += 1
                    elif self.enable_nick_transition_patch and state:
                        trans_cand = self._get_transition_candidate(state, frame_idx, seat_no, sig_delta)
                        if trans_cand is not None:
                            cand_text, cand_conf, cand_score = trans_cand
                            nick_text = cand_text
                            nick_conf = cand_conf
                            winning_score = max(winning_score, cand_score)
                            winning_route = "transition_candidate_reuse"
                            transition_candidate_reused = True
                            if prof is not None:
                                prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                                prof["seats_reused_from_cache"] += 1
                    elif historical_candidate is not None:
                        hist_text, hist_conf, hist_score = historical_candidate
                        nick_text = hist_text
                        nick_conf = hist_conf
                        winning_score = max(winning_score, hist_score)
                        winning_route = "history_candidate_reuse"
                        transition_candidate_reused = True
                        historical_candidate_reused = True
                        if prof is not None:
                            prof["historical_candidate_reuse_count"] = int(prof.get("historical_candidate_reuse_count", 0)) + 1
                            self._nick_profile_bump_counter(prof, "historical_candidate_reuse_by_seat", str(seat_no))
                            prof["seats_reused_from_cache"] += 1
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1) if state else 1
                    self._nick_profile_save_estimate(prof, "occlusion_skip", max(1, saved_calls))

                elif occluded_now:
                    nick_state_label = "occluded"
                    if prof is not None:
                        prof["seats_skipped_occlusion"] += 1
                        prof["overlay_block_detected_count"] = int(prof.get("overlay_block_detected_count", 0)) + 1
                        prof["overlay_retry_deferred_count"] = int(prof.get("overlay_retry_deferred_count", 0)) + 1
                    if has_stable:
                        nick_text = stable_nick
                        nick_conf = max(CONF_MEDIUM, stable_conf)
                        if prof is not None:
                            prof["seats_reused_from_cache"] += 1
                    elif self.enable_nick_transition_patch and provisional_stable_available and not player_change_signal:
                        nick_text = stable_nick
                        nick_conf = max(CONF_LOW, stable_conf)
                        winning_route = "provisional_stable_reuse"
                        nick_state_label = "overlay_retry_deferred"
                        transition_candidate_reused = True
                        if prof is not None:
                            prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                            prof["seats_reused_from_cache"] += 1
                    elif self.enable_nick_transition_patch and state:
                        trans_cand = self._get_transition_candidate(state, frame_idx, seat_no, sig_delta)
                        if trans_cand is not None:
                            cand_text, cand_conf, cand_score = trans_cand
                            nick_text = cand_text
                            nick_conf = cand_conf
                            winning_score = max(winning_score, cand_score)
                            winning_route = "transition_candidate_reuse"
                            nick_state_label = "overlay_retry_deferred"
                            transition_candidate_reused = True
                            if prof is not None:
                                prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                                prof["seats_reused_from_cache"] += 1
                    elif historical_candidate is not None:
                        hist_text, hist_conf, hist_score = historical_candidate
                        nick_text = hist_text
                        nick_conf = hist_conf
                        winning_score = max(winning_score, hist_score)
                        winning_route = "history_candidate_reuse"
                        nick_state_label = "overlay_retry_deferred"
                        transition_candidate_reused = True
                        historical_candidate_reused = True
                        if prof is not None:
                            prof["historical_candidate_reuse_count"] = int(prof.get("historical_candidate_reuse_count", 0)) + 1
                            self._nick_profile_bump_counter(prof, "historical_candidate_reuse_by_seat", str(seat_no))
                            prof["seats_reused_from_cache"] += 1
                    if self.enable_nick_temporal_cache:
                        streak = int(state.get("overlay_block_streak", 0) or 0) + 1
                        state["overlay_block_streak"] = streak
                        extra = min(self.nick_overlay_extra_cooldown_max, streak // self.nick_overlay_streak_step)
                        if seat_no == 1:
                            extra += self.nick_overlay_seat1_bonus
                        state["blocked_until_frame"] = frame_idx + self.nick_occlusion_retry_cooldown + extra
                        if self.enable_nick_transition_patch:
                            self._mark_transition_recent(state, frame_idx)
                            overlay_recent_active = True
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1) if state else 1
                    self._nick_profile_save_estimate(prof, "occlusion_skip", max(1, saved_calls))

                elif (
                    self.enable_nick_temporal_cache
                    and has_stable
                    and not was_unresolved
                    and self.enable_nick_stable_skip
                    and sig_delta is not None
                    and sig_delta <= self.nick_signature_skip_delta
                ):
                    nick_state_label = "stable_cache_reuse"
                    nick_text = stable_nick
                    nick_conf = max(CONF_MEDIUM, stable_conf)
                    if prof is not None:
                        prof["seats_skipped_stable_cache"] += 1
                        prof["seats_reused_from_cache"] += 1
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                    self._nick_profile_save_estimate(prof, "stable_cache", max(1, saved_calls))

                elif (
                    self.enable_nick_temporal_cache
                    and self.enable_nick_text_strict_gates
                    and has_stable
                    and not was_unresolved
                    and recent_ocr
                    and sig_delta is not None
                    and sig_delta <= self.nick_stable_confirm_max_delta
                    and self._nick_stable_consistency_pass(crop)
                ):
                    nick_state_label = "stable_confirm_reuse"
                    nick_text = stable_nick
                    nick_conf = max(CONF_MEDIUM, stable_conf)
                    if prof is not None:
                        prof["seats_reused_from_cache"] += 1
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                    self._nick_profile_save_estimate(prof, "stable_confirm", max(1, saved_calls))

                elif (
                    self.enable_nick_temporal_cache
                    and has_stable
                    and not was_unresolved
                    and self.enable_nick_unresolved_only_retry
                    and recent_ocr
                    and sig_delta is not None
                    and sig_delta <= (self.nick_signature_skip_delta * 1.8)
                ):
                    nick_state_label = "unresolved_only_skip"
                    nick_text = stable_nick
                    nick_conf = max(CONF_MEDIUM, stable_conf)
                    if prof is not None:
                        prof["seats_skipped_unresolved_only"] += 1
                        prof["seats_reused_from_cache"] += 1
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                    self._nick_profile_save_estimate(prof, "unresolved_only", max(1, saved_calls))
                elif (
                    self.enable_nick_temporal_cache
                    and self.enable_nick_text_strict_gates
                    and not has_stable
                    and recent_ocr
                    and (frame_idx - last_ocr_frame) <= self.nick_text_retry_cooldown
                    and sig_delta is not None
                    and sig_delta <= self.nick_text_retry_signal_delta
                    and not player_change_signal
                    and str(state.get("last_status", "") or "") in {"unresolved", "text_retry_blocked"}
                ):
                    nick_state_label = "text_retry_blocked"
                    saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                    self._nick_profile_save_estimate(prof, "text_retry_skip", max(1, saved_calls))
                elif (
                    self.enable_nick_temporal_cache
                    and self.enable_nick_text_strict_gates
                    and not has_stable
                    and retry_reason == "no_stable"
                    and not player_change_signal
                    and state
                ):
                    last_cand = str(state.get("last_candidate_nick", "") or "")
                    last_cand_frame = int(state.get("last_candidate_frame", -1) or -1)
                    same_streak = int(state.get("same_candidate_streak", 0) or 0)
                    recent_cand = last_cand_frame >= 0 and (frame_idx - last_cand_frame) <= self.nick_no_stable_suppress_cooldown
                    sig_small = sig_delta is not None and sig_delta <= self.nick_no_stable_suppress_signal_delta
                    if (
                        last_cand
                        and self._is_cacheable_nick(last_cand)
                        and same_streak >= self.nick_no_stable_suppress_min_repeats
                        and recent_cand
                        and sig_small
                    ):
                        nick_text = last_cand
                        nick_conf = max(CONF_MEDIUM, float(state.get("last_candidate_conf", 0.0) or 0.0))
                        winning_score = float(state.get("last_candidate_score", 0.0) or 0.0)
                        nick_state_label = "no_stable_retry_suppressed"
                        if prof is not None:
                            prof["no_stable_retry_suppressed_count"] = int(prof.get("no_stable_retry_suppressed_count", 0)) + 1
                            prof["seats_reused_from_cache"] += 1
                        saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                        self._nick_profile_save_estimate(prof, "no_stable_retry_suppressed", max(1, saved_calls))
                elif (
                    self.enable_nick_transition_patch
                    and self.enable_nick_temporal_cache
                    and self.enable_nick_text_strict_gates
                    and not has_stable
                    and not player_change_signal
                    and state
                    and overlay_recent_active
                    and recent_ocr
                    and (frame_idx - last_ocr_frame) <= self.nick_transition_reuse_retry_cooldown
                ):
                    trans_cand = None
                    if provisional_stable_available:
                        nick_text = stable_nick
                        nick_conf = max(CONF_LOW, stable_conf)
                        winning_route = "provisional_stable_reuse"
                        transition_candidate_reused = True
                    else:
                        trans_cand = self._get_transition_candidate(state, frame_idx, seat_no, sig_delta)
                    if trans_cand is not None:
                        cand_text, cand_conf, cand_score = trans_cand
                        nick_text = cand_text
                        nick_conf = cand_conf
                        winning_score = max(winning_score, cand_score)
                        winning_route = "transition_candidate_reuse"
                        transition_candidate_reused = True
                    elif nick_text is None and historical_candidate is not None:
                        hist_text, hist_conf, hist_score = historical_candidate
                        nick_text = hist_text
                        nick_conf = hist_conf
                        winning_score = max(winning_score, hist_score)
                        winning_route = "history_candidate_reuse"
                        transition_candidate_reused = True
                        historical_candidate_reused = True
                    if nick_text is not None:
                        nick_state_label = "transition_candidate_reuse"
                        if prof is not None:
                            if historical_candidate_reused:
                                prof["historical_candidate_reuse_count"] = int(prof.get("historical_candidate_reuse_count", 0)) + 1
                                self._nick_profile_bump_counter(prof, "historical_candidate_reuse_by_seat", str(seat_no))
                            else:
                                prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                            prof["seats_reused_from_cache"] += 1
                        saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                        self._nick_profile_save_estimate(prof, "text_retry_skip", max(1, saved_calls))

                coarse_should_skip_heavy = False
                if (
                    nick_text is None
                    and transition_context
                    and coarse_enabled
                    and self.enable_nick_transition_coarse_scan
                    and self.enable_nick_temporal_cache
                    and not player_change_signal
                    and recent_ocr
                ):
                    no_change_signal = bool((not coarse_seat_change) and (not coarse_global_change) and (not occluded_now))
                    if no_change_signal:
                        if has_stable:
                            nick_text = stable_nick
                            nick_conf = max(CONF_MEDIUM, stable_conf)
                            winning_route = "coarse_scan_stable_reuse"
                        elif provisional_stable_available:
                            nick_text = stable_nick
                            nick_conf = max(CONF_LOW, stable_conf)
                            winning_route = "coarse_scan_provisional_reuse"
                        elif state:
                            trans_cand = self._get_transition_candidate(state, frame_idx, seat_no, sig_delta)
                            if trans_cand is not None:
                                cand_text, cand_conf, cand_score = trans_cand
                                nick_text = cand_text
                                nick_conf = cand_conf
                                winning_score = max(winning_score, cand_score)
                                winning_route = "coarse_scan_transition_candidate"
                                transition_candidate_reused = True
                                if prof is not None:
                                    prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                        if nick_text is None and historical_candidate is not None:
                            hist_text, hist_conf, hist_score = historical_candidate
                            nick_text = hist_text
                            nick_conf = hist_conf
                            winning_score = max(winning_score, hist_score)
                            winning_route = "coarse_scan_history_candidate"
                            transition_candidate_reused = True
                            historical_candidate_reused = True
                            if prof is not None:
                                prof["historical_candidate_reuse_count"] = int(prof.get("historical_candidate_reuse_count", 0)) + 1
                                self._nick_profile_bump_counter(prof, "historical_candidate_reuse_by_seat", str(seat_no))
                        nick_state_label = "coarse_scan_skip"
                        coarse_should_skip_heavy = True
                        if prof is not None:
                            prof["coarse_scan_heavy_skipped_count"] = int(prof.get("coarse_scan_heavy_skipped_count", 0)) + 1
                            if nick_text:
                                prof["seats_reused_from_cache"] += 1

                if self._should_try_vision_first():
                    v_res = self.vision_pipeline.read_zone(
                        zone_type="nick",
                        zone_id=f"seat:{seat_no}:nick",
                        crop=crop,
                        frame_index=self._current_frame_index,
                        frame_hash=self._current_frame_hash,
                    )
                    if v_res and v_res.ok and v_res.value:
                        nick_text = str(v_res.value)
                        nick_conf = 0.85
                        nick_state_label = "vision_resolved"

                if nick_text is None and (not coarse_should_skip_heavy) and self._allow_classic_fallback():
                    t_pre = time.perf_counter()
                    crop_ocr = self._remap_content_bbox(crop, mode="text")
                    quality = self._nick_crop_quality(crop_ocr if crop_ocr is not None and crop_ocr.size > 0 else crop)
                    if prof is not None:
                        prof["preprocess_ms"] += (time.perf_counter() - t_pre) * 1000.0
                        quality_counts = prof["quality_counts"]
                        quality_counts[quality] = int(quality_counts.get(quality, 0)) + 1
                    if quality not in {"low_contrast_dark", "low_contrast_flat", "weak_strokes", "empty"}:
                        best_text = None
                        best_score = -1.0
                        best_conf = 0.0
                        best_from_route = ""
                        overlay_candidate_filtered = False

                        # Fast-path thresholds: keep quality while reducing expensive fallback OCR calls.
                        fast_accept_score = 0.72
                        default_trigger_score = 0.52
                        remap_stop_score = 0.45
                        need_heavy_retry = bool(was_unresolved or player_change_signal or not has_stable)
                        allow_original_source = (not self.enable_nick_fast_path) or need_heavy_retry
                        allow_default_mode = (not self.enable_nick_fast_path) or need_heavy_retry

                        def consider_candidate(cand_text: str, cand_conf: float, route_name: str) -> float:
                            nonlocal best_text, best_score, best_conf, best_from_route, overlay_candidate_filtered, overlay_action_hint
                            if not cand_text:
                                return -1.0
                            norm, norm_meta = self._normalize_nick_candidate(cand_text)
                            if norm_meta.get("changed"):
                                if prof is not None:
                                    prof["normalization_changed_candidate_count"] = int(
                                        prof.get("normalization_changed_candidate_count", 0)
                                    ) + 1
                            reason = str(norm_meta.get("filtered_reason", "") or "")
                            if reason in {"overlay_all_caps", "overlay_noisy"}:
                                filtered_reasons.append(reason)
                                action_hint = self._parse_action_label_type(cand_text)
                                if action_hint:
                                    overlay_action_hint = action_hint
                            if reason == "overlay_all_caps":
                                overlay_candidate_filtered = True
                                if prof is not None:
                                    prof["false_all_caps_filtered_count"] = int(prof.get("false_all_caps_filtered_count", 0)) + 1
                                if has_stable and not player_change_signal:
                                    best_text = stable_nick
                                    best_conf = max(best_conf, max(CONF_MEDIUM, stable_conf))
                                    best_score = max(best_score, 0.48)
                                    best_from_route = "overlay_stable_reuse"
                                    return best_score
                                if state:
                                    prev_cand = str(state.get("last_candidate_nick", "") or "")
                                    prev_cand_frame = int(state.get("last_candidate_frame", -1) or -1)
                                    recent_prev = prev_cand_frame >= 0 and (frame_idx - prev_cand_frame) <= (self.nick_text_retry_cooldown + 1)
                                    if prev_cand and recent_prev and self._is_cacheable_nick(prev_cand) and not player_change_signal:
                                        best_text = prev_cand
                                        best_conf = max(best_conf, float(state.get("last_candidate_conf", 0.0) or 0.0), CONF_MEDIUM)
                                        best_score = max(best_score, 0.42)
                                        best_from_route = "overlay_prev_candidate"
                                        return best_score
                                return -1.0
                            if reason == "overlay_noisy":
                                overlay_candidate_filtered = True
                                if prof is not None:
                                    prof["noisy_candidate_filtered_count"] = int(prof.get("noisy_candidate_filtered_count", 0)) + 1
                                if has_stable and not player_change_signal:
                                    best_text = stable_nick
                                    best_conf = max(best_conf, max(CONF_MEDIUM, stable_conf))
                                    best_score = max(best_score, 0.46)
                                    best_from_route = "overlay_stable_reuse"
                                    return best_score
                                if state:
                                    prev_cand = str(state.get("last_candidate_nick", "") or "")
                                    prev_cand_frame = int(state.get("last_candidate_frame", -1) or -1)
                                    recent_prev = prev_cand_frame >= 0 and (frame_idx - prev_cand_frame) <= (self.nick_text_retry_cooldown + 1)
                                    if prev_cand and recent_prev and self._is_cacheable_nick(prev_cand) and not player_change_signal:
                                        best_text = prev_cand
                                        best_conf = max(best_conf, float(state.get("last_candidate_conf", 0.0) or 0.0), CONF_MEDIUM)
                                        best_score = max(best_score, 0.41)
                                        best_from_route = "overlay_prev_candidate"
                                        return best_score
                                return -1.0
                            if not norm:
                                return -1.0
                            t_post = time.perf_counter()
                            score = self._nick_candidate_score(cand_text, cand_conf, normalized=norm)
                            if prof is not None:
                                prof["postfilter_ms"] += (time.perf_counter() - t_post) * 1000.0
                            if score > best_score:
                                best_score = score
                                best_text = norm
                                best_conf = cand_conf
                                best_from_route = route_name
                            return score

                        sources: List[tuple[str, np.ndarray]] = []
                        seen_sources: set[int] = set()
                        for source_tag, cimg in (("remap", crop_ocr), ("original", crop)):
                            if cimg is None or cimg.size == 0:
                                continue
                            sid = id(cimg)
                            if sid in seen_sources:
                                continue
                            seen_sources.add(sid)
                            sources.append((source_tag, cimg))

                        for source_tag, cimg in sources:
                            if source_tag == "original":
                                if not allow_original_source:
                                    continue
                                if self.enable_nick_strict_heavy_gates:
                                    if best_score >= self.nick_original_source_trigger_score:
                                        continue
                                    if best_score >= self.nick_heavy_strong_candidate_score and self._is_cacheable_nick(self._normalize_nick(best_text or "")):
                                        continue
                            if prof is not None:
                                prof["sources_tried"] += 1

                            t_ocr = time.perf_counter()
                            txt_res = self._ocr_read(cimg, mode="text", entity="nick")
                            ocr_calls_for_seat += 1
                            text_calls_for_seat += 1
                            txt_ms = (time.perf_counter() - t_ocr) * 1000.0
                            if prof is not None:
                                prof["ocr_ms"] += txt_ms
                                prof["ocr_calls_text"] += 1
                                src_calls = prof["ocr_calls_by_source"].setdefault(source_tag, {"text": 0, "default": 0})
                                src_calls["text"] = int(src_calls.get("text", 0)) + 1
                                self._nick_profile_route_call(prof, "text_mode", txt_ms)
                                self._nick_profile_bump_counter(prof, "text_call_conditions", retry_reason)
                                self._nick_profile_bump_counter(prof, "text_calls_by_seat", str(seat_no))
                                if source_tag == "original":
                                    heavy_calls = prof.get("heavy_branch_calls") or {}
                                    heavy_ms = prof.get("heavy_branch_ms") or {}
                                    heavy_calls["original_source"] = int(heavy_calls.get("original_source", 0)) + 1
                                    heavy_ms["original_source"] = float(heavy_ms.get("original_source", 0.0)) + txt_ms
                                    prof["heavy_branch_calls"] = heavy_calls
                                    prof["heavy_branch_ms"] = heavy_ms
                                    self._nick_profile_route_call(prof, "original_source", txt_ms)
                            txt_score = consider_candidate(txt_res.text or "", txt_res.confidence, f"{source_tag}_text")
                            txt_norm = self._normalize_nick(txt_res.text or "")
                            if has_stable and txt_norm and txt_norm == stable_nick and sig_delta is not None and sig_delta <= self.nick_stable_confirm_max_delta:
                                self._nick_profile_route_repeat(prof, "text_mode")
                            normalized_best = self._normalize_nick(best_text or "")
                            strong_candidate_ready = bool(
                                best_score >= self.nick_heavy_strong_candidate_score and self._is_cacheable_nick(normalized_best)
                            )
                            if (
                                overlay_candidate_filtered
                                and self.enable_nick_fast_path
                                and self.enable_nick_temporal_cache
                                and state
                                and not player_change_signal
                            ):
                                streak = int(state.get("overlay_block_streak", 0) or 0) + 1
                                state["overlay_block_streak"] = streak
                                extra = min(self.nick_overlay_extra_cooldown_max, streak // self.nick_overlay_streak_step)
                                if seat_no == 1:
                                    extra += self.nick_overlay_seat1_bonus
                                state["blocked_until_frame"] = frame_idx + self.nick_occlusion_retry_cooldown + extra
                                if self.enable_nick_transition_patch:
                                    self._mark_transition_recent(state, frame_idx)
                                    overlay_recent_active = True
                                nick_state_label = "overlay_retry_deferred"
                                if prof is not None:
                                    prof["overlay_retry_deferred_count"] = int(prof.get("overlay_retry_deferred_count", 0)) + 1
                                if has_stable:
                                    nick_text = stable_nick
                                    nick_conf = max(CONF_MEDIUM, stable_conf)
                                    if prof is not None:
                                        prof["seats_reused_from_cache"] += 1
                                elif self.enable_nick_transition_patch and provisional_stable_available:
                                    nick_text = stable_nick
                                    nick_conf = max(CONF_LOW, stable_conf)
                                    winning_route = "provisional_stable_reuse"
                                    transition_candidate_reused = True
                                    if prof is not None:
                                        prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                                        prof["seats_reused_from_cache"] += 1
                                elif self.enable_nick_transition_patch:
                                    trans_cand = self._get_transition_candidate(state, frame_idx, seat_no, sig_delta)
                                    if trans_cand is not None:
                                        cand_text, cand_conf, cand_score = trans_cand
                                        nick_text = cand_text
                                        nick_conf = cand_conf
                                        winning_score = max(winning_score, cand_score)
                                        winning_route = "transition_candidate_reuse"
                                        transition_candidate_reused = True
                                        if prof is not None:
                                            prof["transition_candidate_reuse_count"] = int(prof.get("transition_candidate_reuse_count", 0)) + 1
                                            prof["seats_reused_from_cache"] += 1
                                saved_calls = int(state.get("last_ocr_call_count", 2 if self.enable_nick_fast_path else 4) or 1)
                                self._nick_profile_save_estimate(prof, "occlusion_skip", max(1, saved_calls))
                                break

                            if self.enable_nick_fast_path and best_score >= fast_accept_score:
                                if prof is not None:
                                    prof["early_exit_accepts"] += 1
                                break

                            should_try_default = ((best_score < default_trigger_score) if self.enable_nick_fast_path else True) and allow_default_mode
                            blocked_default_reason = ""
                            if should_try_default and overlay_candidate_filtered and self.enable_nick_fast_path:
                                allow_overlay_default_retry = bool(
                                    self.enable_nick_transition_patch
                                    and self._is_transition_priority_seat(seat_no)
                                    and not has_stable
                                    and not provisional_stable_available
                                    and retry_reason in {"no_stable", "was_unresolved"}
                                    and (
                                        frame_idx <= 2
                                        or overlay_recent_active
                                        or int(state.get("default_calls", 0) or 0) == 0
                                    )
                                )
                                if not allow_overlay_default_retry:
                                    should_try_default = False
                                    blocked_default_reason = "overlay_filtered"
                                    self._nick_profile_bump_counter(prof, "default_call_conditions", "overlay_filtered")
                            if self.enable_nick_strict_heavy_gates and should_try_default:
                                txt_conf = float(txt_res.confidence or 0.0)
                                txt_is_cacheable = self._is_cacheable_nick(txt_norm)
                                # default_mode is heavy branch: call only when text-mode confidence/signal is weak.
                                if txt_conf >= self.nick_default_mode_conf_trigger and txt_is_cacheable and txt_score >= self.nick_original_source_trigger_score:
                                    should_try_default = False
                                if strong_candidate_ready:
                                    should_try_default = False
                            if (
                                should_try_default
                                and self.enable_nick_fast_path
                                and self.enable_nick_text_strict_gates
                                and self.enable_nick_temporal_cache
                                and state
                            ):
                                seat_default_calls = int(state.get("default_calls", 0) or 0)
                                seat_default_wins = int(state.get("default_wins", 0) or 0)
                                seat_default_winrate = float(seat_default_wins / max(1, seat_default_calls))
                                if (
                                    seat_default_calls >= self.nick_default_seat_suppress_min_calls
                                    and seat_default_winrate <= self.nick_default_seat_suppress_max_winrate
                                    and best_score >= self.nick_default_seat_suppress_min_score
                                    and not player_change_signal
                                    and retry_reason in {"no_stable", "stable_refresh"}
                                ):
                                    should_try_default = False
                                    blocked_default_reason = "seat_suppressed"
                                    self._nick_profile_bump_counter(prof, "default_call_conditions", "seat_suppressed")
                            if (
                                should_try_default
                                and self.enable_nick_fast_path
                                and self.enable_nick_text_strict_gates
                                and self.enable_nick_temporal_cache
                                and state
                            ):
                                prev_reason = str(state.get("last_default_reason", "") or "")
                                last_default_frame = int(state.get("last_default_ocr_frame", -1) or -1)
                                recent_default = last_default_frame >= 0 and (frame_idx - last_default_frame) <= self.nick_default_retry_cooldown
                                sig_small = sig_delta is not None and sig_delta <= self.nick_default_retry_signal_delta
                                if recent_default and prev_reason == retry_reason and sig_small and not player_change_signal:
                                    should_try_default = False
                                    blocked_default_reason = "repeat_blocked"
                                    self._nick_profile_bump_counter(prof, "default_call_conditions", "repeat_blocked")
                            if should_try_default:
                                t_ocr = time.perf_counter()
                                def_res = self._ocr_read(cimg, mode="default", entity="nick")
                                ocr_calls_for_seat += 1
                                default_calls_for_seat += 1
                                def_ms = (time.perf_counter() - t_ocr) * 1000.0
                                if prof is not None:
                                    prof["ocr_ms"] += def_ms
                                    prof["ocr_calls_default"] += 1
                                    prof["default_mode_used"] += 1
                                    src_calls = prof["ocr_calls_by_source"].setdefault(source_tag, {"text": 0, "default": 0})
                                    src_calls["default"] = int(src_calls.get("default", 0)) + 1
                                    heavy_calls = prof.get("heavy_branch_calls") or {}
                                    heavy_ms = prof.get("heavy_branch_ms") or {}
                                    heavy_calls["default_mode"] = int(heavy_calls.get("default_mode", 0)) + 1
                                    heavy_ms["default_mode"] = float(heavy_ms.get("default_mode", 0.0)) + def_ms
                                    prof["heavy_branch_calls"] = heavy_calls
                                    prof["heavy_branch_ms"] = heavy_ms
                                    self._nick_profile_route_call(prof, "default_mode", def_ms)
                                    self._nick_profile_bump_counter(prof, "default_call_conditions", retry_reason)
                                    if source_tag == "original":
                                        heavy_calls["original_source"] = int(heavy_calls.get("original_source", 0)) + 1
                                        heavy_ms["original_source"] = float(heavy_ms.get("original_source", 0.0)) + def_ms
                                        prof["heavy_branch_calls"] = heavy_calls
                                        prof["heavy_branch_ms"] = heavy_ms
                                        self._nick_profile_route_call(prof, "original_source", def_ms)
                                consider_candidate(def_res.text or "", def_res.confidence, f"{source_tag}_default")
                                if self.enable_nick_fast_path and best_score >= fast_accept_score:
                                    if prof is not None:
                                        prof["early_exit_accepts"] += 1
                                    break
                                if self.enable_nick_temporal_cache:
                                    state["default_calls"] = int(state.get("default_calls", 0) or 0) + 1
                                    state["last_default_ocr_frame"] = frame_idx
                                    state["last_default_reason"] = retry_reason
                            elif (
                                blocked_default_reason in {"repeat_blocked", "seat_suppressed", "overlay_filtered"}
                                and self.enable_nick_fast_path
                                and self.enable_nick_text_strict_gates
                                and source_tag == "remap"
                            ):
                                # No new signal and default retry was blocked: don't escalate to original source.
                                break

                            # If remap already produced a decent candidate, skip expensive original fallback.
                            if self.enable_nick_fast_path and source_tag == "remap" and best_score >= remap_stop_score and not need_heavy_retry:
                                if prof is not None:
                                    prof["early_exit_accepts"] += 1
                                break

                        if best_score >= 0.25:
                            nick_text = best_text
                            nick_conf = best_conf
                            winning_score = max(0.0, float(best_score))
                            winning_route = str(best_from_route or "")
                            nick_state_label = "ocr_resolved"
                            if prof is not None:
                                if best_from_route.endswith("_text"):
                                    self._nick_profile_route_win(prof, "text_mode")
                                if best_from_route.startswith("original_"):
                                    self._nick_profile_route_win(prof, "original_source")
                                if best_from_route.endswith("_default"):
                                    self._nick_profile_route_win(prof, "default_mode")
                            if prof is not None:
                                prof["accepted_count"] += 1
                    else:
                        nick_state_label = "quality_gate_skip"
                        if prof is not None:
                            prof["quality_gate_skips"] += 1

                if nick_text is None and self._zone_mode() == "classic_first_then_vision":
                    v_res = self.vision_pipeline.read_zone(
                        zone_type="nick",
                        zone_id=f"seat:{seat_no}:nick",
                        crop=crop,
                        frame_index=self._current_frame_index,
                        frame_hash=self._current_frame_hash,
                    )
                    if v_res and v_res.ok and v_res.value:
                        nick_text = str(v_res.value)
                        nick_conf = 0.85
                        nick_state_label = "vision_fallback_resolved"

                # Reuse stable nick on temporary OCR miss, unless hard change signal.
                if (
                    nick_text is None
                    and self.enable_nick_temporal_cache
                    and has_stable
                    and not was_unresolved
                    and not player_change_signal
                    and (sig_delta is None or sig_delta <= self.nick_signature_change_delta)
                ):
                    nick_text = stable_nick
                    nick_conf = max(CONF_MEDIUM, stable_conf)
                    nick_state_label = "stable_cache_fallback"
                    if prof is not None:
                        prof["seats_reused_from_cache"] += 1

                if (
                    nick_text is None
                    and historical_candidate is not None
                    and not player_change_signal
                    and (
                        transition_context
                        or frame_idx <= self.nick_history_cold_start_window
                        or retry_reason in {"no_stable", "was_unresolved"}
                    )
                ):
                    hist_text, hist_conf, hist_score = historical_candidate
                    nick_text = hist_text
                    nick_conf = hist_conf
                    winning_score = max(winning_score, hist_score)
                    winning_route = "history_candidate_reuse"
                    historical_candidate_reused = True
                    transition_candidate_reused = True
                    nick_state_label = "transition_candidate_reuse" if transition_context else "history_candidate_reuse"
                    if prof is not None:
                        prof["historical_candidate_reuse_count"] = int(prof.get("historical_candidate_reuse_count", 0)) + 1
                        self._nick_profile_bump_counter(prof, "historical_candidate_reuse_by_seat", str(seat_no))
                        prof["seats_reused_from_cache"] += 1

                seat.nick_raw = nick_text or None
                seat.nick = self._normalize_nick(nick_text or "")
                if nick_conf >= CONF_MEDIUM and seat.nick:
                    seat.seat_active = True
                elif seat.nick:
                    seat.confidence_low_fields.append("nick")
                    seat.seat_active = True
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, f"seat_{seat_no}_name")
                    if seat.nick_raw and self.save_nick_debug_raw_ocr:
                        self.debug_writer.save_raw_ocr(seat.nick_raw, f"seat_{seat_no}_name", nick_conf)

                if self.enable_nick_temporal_cache:
                    state["last_seen_frame"] = frame_idx
                    if curr_sig is not None:
                        state["last_signature"] = curr_sig
                    if ocr_calls_for_seat > 0:
                        state["last_ocr_frame"] = frame_idx
                        state["last_ocr_call_count"] = int(ocr_calls_for_seat)
                    if seat.nick:
                        state["overlay_block_streak"] = 0
                        state["blocked_until_frame"] = -1
                        if self._is_cacheable_nick(seat.nick):
                            if prof is not None:
                                prof["stable_promotion_attempts"] = int(prof.get("stable_promotion_attempts", 0)) + 1
                            prev_stable = str(state.get("stable_nick") or "")
                            if seat.nick == prev_stable:
                                state["stable_hits"] = int(state.get("stable_hits", 0)) + 1
                            else:
                                state["stable_nick"] = seat.nick
                                state["stable_hits"] = 1
                                state["stable_conf"] = 0.0
                            state["stable_conf"] = float(max(nick_conf, state.get("stable_conf", 0.0) or 0.0))

                            prev_candidate = str(state.get("last_candidate_nick", "") or "")
                            if seat.nick == prev_candidate:
                                state["same_candidate_streak"] = int(state.get("same_candidate_streak", 0) or 0) + 1
                                if prof is not None:
                                    prof["repeated_same_candidate_count"] = int(prof.get("repeated_same_candidate_count", 0)) + 1
                            else:
                                state["same_candidate_streak"] = 1
                            state["last_candidate_nick"] = seat.nick
                            state["last_candidate_conf"] = float(max(nick_conf, state.get("last_candidate_conf", 0.0) or 0.0))
                            if winning_score > 0.0:
                                state["last_candidate_score"] = float(max(winning_score, state.get("last_candidate_score", 0.0) or 0.0))
                            state["last_candidate_frame"] = frame_idx

                            promoted = bool(
                                int(state.get("stable_hits", 0) or 0) >= self.nick_stable_min_hits
                                and float(state.get("stable_conf", 0.0) or 0.0) >= self.nick_stable_min_conf
                            )
                            if (
                                not promoted
                                and int(state.get("same_candidate_streak", 0) or 0) >= self.nick_provisional_promote_hits
                                and float(state.get("last_candidate_score", 0.0) or 0.0) >= self.nick_provisional_promote_score
                                and (sig_delta is None or sig_delta <= self.nick_signature_change_delta)
                            ):
                                state["stable_nick"] = seat.nick
                                state["stable_hits"] = max(
                                    int(state.get("stable_hits", 0) or 0),
                                    self.nick_stable_min_hits,
                                )
                                state["stable_conf"] = max(
                                    float(state.get("stable_conf", 0.0) or 0.0),
                                    self.nick_stable_min_conf,
                                )
                                promoted = True
                                if prof is not None:
                                    prof["repeated_same_candidate_promoted_count"] = int(prof.get("repeated_same_candidate_promoted_count", 0)) + 1
                            if (
                                self.enable_nick_transition_patch
                                and not promoted
                                and self._is_transition_priority_seat(seat_no)
                                and self._transition_recent_active(state, frame_idx)
                                and int(state.get("same_candidate_streak", 0) or 0) >= self.nick_transition_priority_repeats
                                and float(state.get("last_candidate_score", 0.0) or 0.0) >= self.nick_transition_early_promote_score
                                and float(state.get("last_candidate_conf", 0.0) or 0.0) >= self.nick_transition_early_promote_conf
                                and (sig_delta is None or sig_delta <= self.nick_signature_change_delta)
                            ):
                                state["stable_nick"] = seat.nick
                                state["stable_hits"] = max(
                                    int(state.get("stable_hits", 0) or 0),
                                    self.nick_stable_min_hits,
                                )
                                state["stable_conf"] = max(
                                    float(state.get("stable_conf", 0.0) or 0.0),
                                    self.nick_stable_min_conf,
                                    float(state.get("last_candidate_conf", 0.0) or 0.0),
                                )
                                promoted = True
                                if prof is not None:
                                    prof["early_stable_promoted_count"] = int(prof.get("early_stable_promoted_count", 0)) + 1
                                    self._nick_profile_bump_counter(prof, "early_stable_promoted_by_seat", str(seat_no))
                            if promoted:
                                if prof is not None:
                                    prof["stable_promotion_success"] = int(prof.get("stable_promotion_success", 0)) + 1
                                if nick_state_label in {"ocr_resolved", "quality_gate_skip", "no_stable_retry_suppressed"}:
                                    nick_state_label = "resolved"
                            else:
                                if prof is not None:
                                    if sig_delta is not None and sig_delta > self.nick_signature_change_delta:
                                        self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "visual_change")
                                    elif int(state.get("same_candidate_streak", 0) or 0) < self.nick_provisional_promote_hits:
                                        self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "insufficient_repeats")
                                    elif float(state.get("last_candidate_score", 0.0) or 0.0) < self.nick_provisional_promote_score:
                                        self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "low_score")
                                    elif float(state.get("stable_conf", 0.0) or 0.0) < self.nick_stable_min_conf:
                                        self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "low_conf")
                                    else:
                                        self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "guard_blocked")
                            if winning_route.endswith("_default"):
                                state["default_wins"] = int(state.get("default_wins", 0) or 0) + 1
                        else:
                            if prof is not None:
                                prof["stable_promotion_attempts"] = int(prof.get("stable_promotion_attempts", 0)) + 1
                                self._nick_profile_bump_counter(prof, "stable_promotion_block_reasons", "non_cacheable_nick")
                            state["same_candidate_streak"] = 0
                            state["last_candidate_nick"] = ""
                            state["last_candidate_score"] = 0.0
                            state["last_candidate_conf"] = 0.0
                            state["last_candidate_frame"] = frame_idx
                            if state.get("stable_hits", 0):
                                state["stable_hits"] = max(1, int(state.get("stable_hits", 0)) - 1)

                if seat.nick and self._is_cacheable_nick(seat.nick):
                    hist_score = float(max(winning_score, float(state.get("last_candidate_score", 0.0) or 0.0) if state else 0.0))
                    self._nick_history_store(
                        seat_no=seat_no,
                        nick=seat.nick,
                        conf=nick_conf,
                        score=hist_score,
                        frame_idx=frame_idx,
                        signature=curr_sig,
                    )

                filtered_set = set(filtered_reasons)
                overlay_filtered_now = bool(filtered_set.intersection({"overlay_all_caps", "overlay_noisy", "overlay_cyrillic"}))
                if seat.nick is None and overlay_filtered_now and nick_state_label in {"unresolved", "coarse_scan_skip"}:
                    nick_state_label = "overlay_retry_deferred"
                    if prof is not None:
                        prof["overlay_retry_deferred_count"] = int(prof.get("overlay_retry_deferred_count", 0)) + 1
                    if self.enable_nick_temporal_cache:
                        streak = int(state.get("overlay_block_streak", 0) or 0) + 1
                        state["overlay_block_streak"] = streak
                        cooldown = int(self.nick_occlusion_retry_cooldown)
                        if "overlay_cyrillic" in filtered_set:
                            cooldown = int(self.nick_cyrillic_overlay_retry_cooldown)
                        extra = min(self.nick_overlay_extra_cooldown_max, streak // self.nick_overlay_streak_step)
                        if "overlay_cyrillic" in filtered_set and streak > 1:
                            extra = max(extra, int(self.nick_cyrillic_overlay_retry_extra))
                        state["blocked_until_frame"] = max(
                            int(state.get("blocked_until_frame", -1) or -1),
                            int(frame_idx + cooldown + extra),
                        )
                        self._mark_transition_recent(state, frame_idx)
                if seat.nick is None and nick_state_label not in {"occluded", "overlay_retry_deferred", "transition_candidate_reuse", "history_candidate_reuse"}:
                    nick_state_label = "unresolved"
                elif seat.nick and nick_state_label in {"not_parsed", "quality_gate_skip"}:
                    nick_state_label = "resolved"
                if self.enable_nick_temporal_cache:
                    state["last_status"] = nick_state_label
                if ocr_calls_for_seat > 0:
                    self.state_aware.record_heavy_result(
                        key=f"seat:{seat_no}:nick",
                        entity="nick",
                        value=seat.nick,
                        cacheable=bool(seat.nick),
                    )
                elif seat.nick:
                    self.state_aware.record_cache_reuse("nick")
                nick_ocr_calls_for_seat = int(ocr_calls_for_seat)
                nick_observed_conf = float(nick_conf)
                raw_nickname_observation = (
                    str(seat.nick_raw or "").strip() or None
                    if nick_ocr_calls_for_seat > 0
                    else None
                )
                if prof is not None:
                    transition_active = bool(
                        overlay_block_active
                        or occluded_now
                        or overlay_candidate_filtered
                        or coarse_should_skip_heavy
                        or coarse_transition_signal
                        or bool(filtered_reasons)
                        or nick_state_label in {"overlay_retry_deferred", "transition_candidate_reuse", "history_candidate_reuse"}
                        or transition_candidate_reused
                        or historical_candidate_reused
                        or overlay_recent_active
                    )
                    if transition_active:
                        row = {
                            "frame_index": int(frame_idx),
                            "seat_no": int(seat_no),
                            "nick_state": str(nick_state_label),
                            "nick_missing": bool(seat.nick is None),
                            "retry_reason": str(retry_reason),
                            "filtered_reasons": sorted(set(filtered_reasons)),
                            "text_mode_calls": int(text_calls_for_seat),
                            "default_mode_calls": int(default_calls_for_seat),
                            "overlay_block_active": bool(overlay_block_active),
                            "occluded_now": bool(occluded_now),
                            "overlay_recent_active": bool(overlay_recent_active),
                            "transition_candidate_reused": bool(transition_candidate_reused),
                            "historical_candidate_reused": bool(historical_candidate_reused),
                            "final_nick": str(seat.nick or ""),
                        }
                        rows = prof.get("transition_rows") or []
                        rows.append(row)
                        prof["transition_rows"] = rows
                        if seat.nick is None:
                            prof["transition_nick_missing_count"] = int(prof.get("transition_nick_missing_count", 0)) + 1
            else:
                nick_roi_decision = self.state_aware.evaluate_roi(
                    key=f"seat:{seat_no}:nick",
                    entity="nick",
                    crop=crop,
                )
                nick_identity_decision = self.state_aware.evaluate_nick_identity(
                    seat_no=seat_no,
                    roi_decision=nick_roi_decision,
                    crop_present=False,
                    temporarily_occluded=False,
                    production_new_hand=self._state_hand_changed_this_frame,
                )
            if prof is not None:
                elapsed_ms = (time.perf_counter() - nick_t0) * 1000.0
                prof["nick_total_ms"] += elapsed_ms
                seat_cost = prof["seat_cost_ms"]
                seat_cost[seat_no] = float(seat_cost.get(seat_no, 0.0)) + elapsed_ms
                self._nick_profile_bump_status(prof, nick_state_label)

        # Parse stack with transition/cache logic (numeric adaptation of nick-path).
        stack_zone_name = ""
        if self._manual_stack_roi_active:
            if seat_no in self._manual_stack_roi_seats:
                if "stack_chips" in zones:
                    stack_zone_name = "stack_chips"
                elif "stack_bb" in zones:
                    stack_zone_name = "stack_bb"
        else:
            for zname in ("stack_chips", "stack_bb"):
                if zname in zones:
                    stack_zone_name = zname
                    break
        if stack_zone_name:
            crop = self._crop_roi(image, zones[stack_zone_name], anchor="content")
            if crop is not None and crop.size > 0:
                sitout_match = self.sitout_matcher.match(crop)
                sitout_status = self.sitout_consensus.observe(
                    seat=int(seat_no),
                    frame_index=int(frame_idx),
                    match=sitout_match,
                    # A raw non-match is deliberately not an ACTIVE signal.
                    # The status rectangle can disappear during PokerDom UI
                    # transitions while the player remains sat out.
                    active_evidence=False,
                )
                sitout_detected = bool(sitout_status.confirmed)
                # A raw positive overlay is enough to withhold its fake numeric
                # OCR, but only temporal confirmation changes the seat state or
                # enables automatic poker actions.
                sitout_stack_hidden = bool(
                    sitout_match.detected or sitout_status.confirmed
                )
                seat.sitout_evidence = {
                    **sitout_match.as_dict(),
                    **sitout_status.as_dict(),
                    "raw_template_detected": bool(sitout_match.detected),
                }
                if sitout_detected:
                    seat.seat_state = SeatState.SITOUT.value
                    seat.stack_visible = False
                    seat.stack_trusted = False
                    seat.stack_state_reason = "sitout_overlay"
                    seat.stack_chips = None
                    seat.stack_chips_raw = None
                    seat.stack_bb = None
                    seat.stack_bb_raw = None
                elif sitout_stack_hidden:
                    seat.seat_state = SeatState.ACTIVE.value
                    seat.stack_visible = False
                    seat.stack_trusted = False
                    seat.stack_state_reason = "sitout_candidate_unconfirmed"
                else:
                    seat.seat_state = SeatState.ACTIVE.value
                    seat.stack_visible = True
                stack_roi_decision = self.state_aware.evaluate_roi(
                    key=f"seat:{seat_no}:stack",
                    entity="stack",
                    crop=crop,
                )
                stack_state = self._stack_get_state(seat_no)
                curr_stack_sig = self._coarse_signature(crop, size=(24, 8))
                prev_stack_sig = stack_state.get("last_signature")
                stack_delta = self._nick_signature_delta(prev_stack_sig, curr_stack_sig)
                sample_ordinal = int(self._frame_parse_ordinal)
                last_stack_sample = int(
                    stack_state.get("last_sample_ordinal", -1)
                    if stack_state.get("last_sample_ordinal") is not None
                    else -1
                )
                frames_since_stack = (
                    sample_ordinal - last_stack_sample
                    if last_stack_sample >= 0
                    else 10_000
                )
                stack_changed = bool(stack_delta is None or stack_delta >= self.stack_change_delta)
                seat_active_signal = bool(
                    seat.seat_active
                    or bool(stack_state.get("last_value") is not None)
                    or nick_state_label in {"resolved", "ocr_resolved", "transition_candidate_reuse", "history_candidate_reuse"}
                )
                stable_value_raw = stack_state.get("stable_value")
                stable_value: Optional[float]
                if stable_value_raw is None:
                    stable_value = None
                else:
                    try:
                        stable_value = float(stable_value_raw)
                    except Exception:
                        stable_value = None
                stable_conf = float(stack_state.get("stable_conf", 0.0) or 0.0)
                stable_hits = int(stack_state.get("stable_hits", 0) or 0)
                stable_ready = bool(
                    stable_value is not None
                    and self._is_cacheable_stack_value(stable_value, stack_zone_name)
                    and stable_hits >= int(self.stack_stable_min_hits)
                    and stable_conf >= float(self.stack_stable_min_conf)
                )
                anchor_value: Optional[float] = stable_value if stable_ready else None
                if anchor_value is None:
                    last_val = stack_state.get("last_value")
                    try:
                        if last_val is not None and self._is_cacheable_stack_value(float(last_val), stack_zone_name):
                            anchor_value = float(last_val)
                    except Exception:
                        anchor_value = None

                blocked_until = int(stack_state.get("blocked_until_frame", -1) or -1)
                overlay_block_active = bool(frame_idx <= blocked_until)
                overlay_recent_active = bool(self._stack_transition_recent_active(stack_state, frame_idx))
                overlay_release_signal = bool(stack_delta is not None and stack_delta >= float(self.stack_overlay_release_delta))
                occluded_stack_now = bool(
                    self.enable_stack_transition_patch and self._is_stack_roi_occluded(crop, seat_no=seat_no)
                )
                if occluded_stack_now:
                    self._mark_stack_transition_recent(stack_state, frame_idx)

                coarse_reasons = (
                    (coarse_slot.get("seat_change_reasons") or {}).get(seat_no, [])
                    if isinstance(coarse_slot, dict)
                    else []
                )
                coarse_reasons_set = {str(x) for x in coarse_reasons}
                coarse_enabled = bool(coarse_slot.get("enabled")) if isinstance(coarse_slot, dict) else False
                coarse_event_active = bool(coarse_slot.get("event_active")) if isinstance(coarse_slot, dict) else False
                coarse_global_change = bool(coarse_slot.get("global_change_detected")) if isinstance(coarse_slot, dict) else False
                coarse_stack_signal = bool(
                    coarse_reasons_set.intersection({"stack", "name", "action", "sizing", "timer", "chat", "pot", "board", "stage"})
                )
                coarse_transition_signal = bool(coarse_enabled and (coarse_stack_signal or coarse_global_change))
                coarse_should_skip_heavy = bool(
                    self.enable_stack_transition_patch
                    and coarse_enabled
                    and not coarse_event_active
                    and not coarse_transition_signal
                    and not occluded_stack_now
                    and not overlay_recent_active
                    and not stack_changed
                    and frames_since_stack < self.stack_force_interval
                    and stack_state.get("last_value") is not None
                )
                last_stack_ocr_frame_ctx = int(stack_state.get("last_ocr_frame", -1) or -1)
                cold_start_phase = bool(
                    frame_idx <= int(self.stack_history_cold_start_window)
                    or (
                        last_stack_ocr_frame_ctx < 0
                        and frame_idx <= (int(self.stack_history_cold_start_window) + 2)
                    )
                )

                transition_context = bool(
                    self.enable_stack_transition_patch
                    and (
                        overlay_recent_active
                        or overlay_block_active
                        or occluded_stack_now
                        or coarse_event_active
                        or coarse_transition_signal
                        or cold_start_phase
                        or nick_state_label in {"transition_candidate_reuse", "history_candidate_reuse", "overlay_retry_deferred"}
                    )
                )
                transition_stack_candidate = self._stack_transition_candidate(
                    stack_state,
                    frame_idx=frame_idx,
                    zone_name=stack_zone_name,
                    sig_delta=stack_delta,
                )
                historical_stack_candidate = self._stack_history_candidate(
                    seat_no=seat_no,
                    frame_idx=frame_idx,
                    zone_name=stack_zone_name,
                    curr_sig=curr_stack_sig,
                    sig_delta=stack_delta,
                )
                smoothing_stack_candidate = self._stack_temporal_smoothing_candidate(
                    stack_state,
                    zone_name=stack_zone_name,
                )
                if str(stack_state.get("last_zone_name", "") or "") not in {"", stack_zone_name}:
                    smoothing_stack_candidate = None

                should_read_stack = True
                last_stack_ocr_sample = int(
                    stack_state.get("last_ocr_sample_ordinal", -1)
                    if stack_state.get("last_ocr_sample_ordinal") is not None
                    else -1
                )
                frames_since_stack_ocr = (
                    sample_ordinal - last_stack_ocr_sample
                    if last_stack_ocr_sample >= 0
                    else 10_000
                )
                has_cached_stack = bool(
                    stack_state.get("last_value") is not None
                    or historical_stack_candidate is not None
                    or transition_stack_candidate is not None
                )
                missing_streak = int(stack_state.get("missing_streak", 0) or 0)
                if self.enable_stack_read_on_change:
                    retry_interval_with_value = max(2, int(self.stack_active_recheck_interval))
                    retry_interval_missing = max(2, min(int(self.stack_active_recheck_interval), 6))
                    if missing_streak <= 1:
                        retry_interval_missing = 2
                    elif missing_streak <= 4:
                        retry_interval_missing = max(2, retry_interval_missing // 2)
                    if transition_context:
                        retry_interval_missing = min(retry_interval_missing, 2)
                    if cold_start_phase:
                        retry_interval_missing = 1
                    should_read_stack = bool(
                        frames_since_stack >= self.stack_force_interval
                        or (
                            seat_active_signal
                            and (
                                stack_changed
                                or (
                                    has_cached_stack
                                    and frames_since_stack_ocr >= retry_interval_with_value
                                )
                                or (
                                    (not has_cached_stack)
                                    and frames_since_stack_ocr >= retry_interval_missing
                                )
                            )
                        )
                    )
                if coarse_should_skip_heavy:
                    should_read_stack = False
                if (
                    overlay_block_active
                    and bool(stack_state.get("last_value") is not None)
                    and not occluded_stack_now
                    and not overlay_release_signal
                    and not stack_changed
                ):
                    should_read_stack = False
                if (
                    self.enable_state_aware_stack_gating
                    and self.state_aware.should_skip_unchanged(
                    key=f"seat:{seat_no}:stack",
                    decision=stack_roi_decision,
                    )
                ):
                    if should_read_stack:
                        self.state_aware.record_skip("stack", reason="roi_unchanged")
                    should_read_stack = False
                if (
                    int(seat_no) in self._showdown_overlay_released_seats
                    and not occluded_stack_now
                    and not sitout_stack_hidden
                ):
                    # First clear frame is an authoritative resampling point;
                    # never certify a pre-overlay cache value as this frame.
                    should_read_stack = True
                if sitout_stack_hidden:
                    # The overlay physically replaces the stack; neither OCR nor
                    # a frame-local cache value is an observation of this frame.
                    should_read_stack = False

                stack_value: Optional[float] = None
                stack_conf = 0.0
                stack_text: Optional[str] = None
                ocr_result = None
                stack_ocr_success = False
                stack_reused_cache = False
                stack_history_reused = False
                stack_smoothing_recovered = False
                stack_overlay_filtered = False
                stack_cyrillic_overlay_hit = False
                stack_promoted = False
                stack_state_label = "missing"
                stack_success = False
                candidate_score = 0.0
                attempted_stack_read = bool(should_read_stack)
                stack_source_route = ""
                stack_manual_recovery_attempted = False
                stack_manual_recovery_success = False
                stack_raw_candidates: List[Dict[str, Any]] = []
                stack_filtered_reasons: set[str] = set()
                stack_normalization_filtered = False
                stack_plausibility_filtered = False
                stack_jump_filtered = False
                stack_no_retry_missing = False
                stack_ocr_garbage = False
                stack_good_candidate_filtered = False
                stack_missing_reason = ""
                jump_implausible = False
                low_value_unconfirmed = False
                plausibility_rejected = False
                transition_candidate_available = transition_stack_candidate is not None
                history_candidate_available = historical_stack_candidate is not None

                def log_stack_candidate(
                    source: str,
                    raw_text: str,
                    confidence: float,
                    cand_value: Optional[float],
                    cand_text: Optional[str],
                    cand_meta: Optional[Dict[str, Any]],
                ) -> None:
                    nonlocal stack_normalization_filtered, stack_overlay_filtered
                    reason = str((cand_meta or {}).get("filtered_reason", "") or "")
                    norm_changed = bool((cand_meta or {}).get("changed", False))
                    stack_raw_candidates.append(
                        {
                            "source": str(source),
                            "raw_text": str(raw_text or ""),
                            "confidence": round(float(confidence), 4),
                            "normalized_text": str(cand_text or ""),
                            "normalized_value": None if cand_value is None else float(cand_value),
                            "filtered_reason": reason,
                            "changed_by_normalization": bool(norm_changed),
                        }
                    )
                    if reason:
                        stack_filtered_reasons.add(reason)
                    if reason in {"empty", "no_digits", "parse_error"}:
                        stack_normalization_filtered = True
                    if reason in {"overlay_token", "overlay_cyrillic"}:
                        stack_overlay_filtered = True
                        if reason == "overlay_cyrillic":
                            stack_cyrillic_overlay_hit = True

                if occluded_stack_now:
                    stack_overlay_filtered = True
                    streak = int(stack_state.get("overlay_block_streak", 0) or 0) + 1
                    stack_state["overlay_block_streak"] = streak
                    extra_cd = min(
                        int(self.stack_overlay_extra_cooldown_max),
                        int(streak // max(1, int(self.stack_overlay_streak_step))),
                    )
                    stack_state["blocked_until_frame"] = max(
                        int(stack_state.get("blocked_until_frame", -1) or -1),
                        int(frame_idx + int(self.stack_overlay_retry_cooldown) + extra_cd),
                    )
                elif overlay_release_signal:
                    stack_state["overlay_block_streak"] = 0
                    stack_state["blocked_until_frame"] = -1

                if not should_read_stack and prof is not None:
                    prof["stack_ocr_skipped_read_on_change"] = int(prof.get("stack_ocr_skipped_read_on_change", 0)) + 1

                if should_read_stack:
                    stack_state["last_ocr_frame"] = int(frame_idx)
                    stack_state["last_ocr_sample_ordinal"] = int(sample_ordinal)
                    if prof is not None:
                        prof["stack_ocr_attempts"] = int(prof.get("stack_ocr_attempts", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_ocr_attempts_by_seat", str(seat_no))

                    if stack_zone_name == "stack_chips" and self._should_try_vision_first():
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="stack",
                            zone_id=f"seat:{seat_no}:stack",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            if v_res.value is not None:
                                log_stack_candidate(
                                    "vision:first",
                                    str(v_res.raw_text or ""),
                                    0.80,
                                    float(v_res.value),
                                    str(v_res.raw_text or int(round(float(v_res.value)))),
                                    {"filtered_reason": "", "changed": False},
                                )
                                stack_value = float(v_res.value)
                                stack_text = str(v_res.raw_text or int(round(float(v_res.value))))
                                stack_conf = max(stack_conf, 0.80)
                                stack_source_route = "vision:first"
                            else:
                                cand_value, cand_text, cand_meta = self._normalize_stack_numeric_candidate(
                                    v_res.raw_text or "",
                                    stack_zone_name,
                                )
                                log_stack_candidate(
                                    "vision:first",
                                    str(v_res.raw_text or ""),
                                    0.74,
                                    cand_value,
                                    cand_text,
                                    cand_meta,
                                )
                                if cand_value is not None:
                                    stack_value = float(cand_value)
                                    stack_text = str(cand_text or v_res.raw_text or "")
                                    stack_conf = max(stack_conf, 0.74)
                                    stack_source_route = "vision:first"

                    if self._allow_classic_fallback():
                        ocr_sources: List[tuple[str, np.ndarray]] = [("remap", self._remap_content_bbox(crop, mode="numeric"))]
                        ocr_sources.append(("original", crop))
                        for src_name, ocr_crop in ocr_sources:
                            if stack_value is not None and src_name == "original":
                                break
                            ocr_try = self._ocr_read(ocr_crop, mode="numeric", entity="stack")
                            if ocr_result is None:
                                ocr_result = ocr_try
                            cand_value, cand_text, cand_meta = self._normalize_stack_numeric_candidate(
                                ocr_try.text or "",
                                stack_zone_name,
                            )
                            log_stack_candidate(
                                f"classic:{src_name}",
                                str(ocr_try.text or ""),
                                float(ocr_try.confidence),
                                cand_value,
                                cand_text,
                                cand_meta,
                            )
                            if cand_value is None:
                                continue
                            stack_value = float(cand_value)
                            stack_text = str(cand_text or ocr_try.text or "")
                            stack_conf = max(stack_conf, float(ocr_try.confidence))
                            ocr_result = ocr_try
                            stack_source_route = f"classic:{src_name}"
                            if src_name == "remap" and stack_delta is not None and stack_delta < (self.stack_change_delta * 0.4):
                                continue
                            break

                    if stack_zone_name == "stack_chips" and stack_value is None and self._zone_mode() == "classic_first_then_vision":
                        v_res = self.vision_pipeline.read_zone(
                            zone_type="stack",
                            zone_id=f"seat:{seat_no}:stack",
                            crop=crop,
                            frame_index=self._current_frame_index,
                            frame_hash=self._current_frame_hash,
                        )
                        if v_res and v_res.ok:
                            if v_res.value is not None:
                                log_stack_candidate(
                                    "vision:fallback",
                                    str(v_res.raw_text or ""),
                                    0.80,
                                    float(v_res.value),
                                    str(v_res.raw_text or int(round(float(v_res.value)))),
                                    {"filtered_reason": "", "changed": False},
                                )
                                stack_value = float(v_res.value)
                                stack_text = str(v_res.raw_text or int(round(float(v_res.value))))
                                stack_conf = max(stack_conf, 0.80)
                                stack_source_route = "vision:fallback"
                            else:
                                cand_value, cand_text, cand_meta = self._normalize_stack_numeric_candidate(
                                    v_res.raw_text or "",
                                    stack_zone_name,
                                )
                                log_stack_candidate(
                                    "vision:fallback",
                                    str(v_res.raw_text or ""),
                                    0.74,
                                    cand_value,
                                    cand_text,
                                    cand_meta,
                                )
                                if cand_value is not None:
                                    stack_value = float(cand_value)
                                    stack_text = str(cand_text or v_res.raw_text or "")
                                    stack_conf = max(stack_conf, 0.74)
                                    stack_source_route = "vision:fallback"

                    if (
                        stack_value is None
                        and stack_zone_name == "stack_chips"
                        and (transition_context or cold_start_phase or missing_streak >= 2)
                    ):
                        recovery_crops = self._stack_recovery_crops(
                            image=image,
                            seat_no=seat_no,
                            zone_name=stack_zone_name,
                            primary_zone=zones.get(stack_zone_name),
                        )
                        if recovery_crops:
                            stack_manual_recovery_attempted = True
                        for recovery_tag, recovery_crop in recovery_crops:
                            remapped_recovery = self._remap_content_bbox(recovery_crop, mode="numeric")
                            ocr_try = self._ocr_read(remapped_recovery, mode="numeric", entity="stack")
                            cand_value, cand_text, cand_meta = self._normalize_stack_numeric_candidate(
                                ocr_try.text or "",
                                stack_zone_name,
                            )
                            log_stack_candidate(
                                f"recovery:{recovery_tag}",
                                str(ocr_try.text or ""),
                                float(ocr_try.confidence),
                                cand_value,
                                cand_text,
                                cand_meta,
                            )
                            if cand_value is None:
                                continue
                            stack_value = float(cand_value)
                            stack_text = str(cand_text or ocr_try.text or "")
                            stack_conf = max(stack_conf, float(ocr_try.confidence))
                            ocr_result = ocr_try
                            stack_source_route = f"recovery:{recovery_tag}"
                            stack_manual_recovery_success = True
                            break

                if stack_cyrillic_overlay_hit:
                    stack_overlay_filtered = True
                    streak = int(stack_state.get("overlay_block_streak", 0) or 0) + 1
                    stack_state["overlay_block_streak"] = streak
                    extra_cd = min(
                        int(self.stack_overlay_extra_cooldown_max),
                        int(streak // max(1, int(self.stack_overlay_streak_step))),
                    )
                    if streak > 1:
                        extra_cd = max(extra_cd, int(self.stack_cyrillic_overlay_retry_extra))
                    stack_state["blocked_until_frame"] = max(
                        int(stack_state.get("blocked_until_frame", -1) or -1),
                        int(frame_idx + int(self.stack_cyrillic_overlay_retry_cooldown) + extra_cd),
                    )
                    self._mark_stack_transition_recent(stack_state, frame_idx)

                if stack_value is not None:
                    candidate_score = self._stack_candidate_score(
                        value=float(stack_value),
                        conf=float(max(0.0, stack_conf)),
                        anchor=anchor_value,
                        zone_name=stack_zone_name,
                        sig_delta=stack_delta,
                    )
                    tol = max(2.0, abs(float(stack_value)) * 0.001) if stack_zone_name == "stack_chips" else max(0.2, abs(float(stack_value)) * 0.01)
                    prev_cand = stack_state.get("last_candidate_value")
                    same_cand = bool(prev_cand is not None and abs(float(prev_cand) - float(stack_value)) <= tol)
                    same_streak = int(stack_state.get("same_candidate_streak", 0) or 0) + 1 if same_cand else 1
                    stack_state["same_candidate_streak"] = int(same_streak)
                    stack_state["last_candidate_value"] = float(stack_value)
                    stack_state["last_candidate_score"] = float(candidate_score)
                    stack_state["last_candidate_conf"] = float(stack_conf)
                    stack_state["last_candidate_frame"] = int(frame_idx)
                    jump_implausible = self._stack_is_jump_implausible(
                        value=float(stack_value),
                        anchor=anchor_value,
                        zone_name=stack_zone_name,
                        sig_delta=stack_delta,
                        state=stack_state,
                    )
                    low_value_unconfirmed = bool(
                        stack_zone_name == "stack_chips"
                        and float(stack_value) < 10.0
                        and int(stack_state.get("same_candidate_streak", 0) or 0) < int(self.stack_transition_min_repeats)
                    )
                    cacheable_stack_value = self._is_cacheable_stack_value(float(stack_value), stack_zone_name)
                    plausibility_rejected = bool((not cacheable_stack_value) or low_value_unconfirmed)
                    if jump_implausible:
                        stack_jump_filtered = True
                    if plausibility_rejected:
                        stack_plausibility_filtered = True
                    if (
                        cacheable_stack_value
                        and not jump_implausible
                        and not low_value_unconfirmed
                        and not occluded_stack_now
                        and not stack_overlay_filtered
                    ):
                        stack_success = self._stack_assign_value_to_seat(
                            seat,
                            stack_zone_name,
                            float(stack_value),
                            stack_text or self._stack_value_to_text(float(stack_value), stack_zone_name),
                        )
                        if stack_success:
                            stack_ocr_success = True
                            stack_state_label = "ocr_resolved"
                            if not stack_source_route:
                                stack_source_route = "candidate"
                    elif occluded_stack_now:
                        stack_overlay_filtered = True
                    else:
                        stack_good_candidate_filtered = True

                if (
                    not stack_success
                    and not sitout_stack_hidden
                    and not occluded_stack_now
                    and not stack_overlay_filtered
                ):
                    if transition_context and transition_stack_candidate is not None:
                        reuse_val, reuse_conf, _ = transition_stack_candidate
                        stack_success = self._stack_assign_value_to_seat(
                            seat,
                            stack_zone_name,
                            float(reuse_val),
                            self._stack_value_to_text(float(reuse_val), stack_zone_name),
                        )
                        if stack_success:
                            stack_value = float(reuse_val)
                            stack_conf = float(reuse_conf)
                            stack_text = self._stack_value_to_text(float(reuse_val), stack_zone_name)
                            stack_reused_cache = True
                            stack_state_label = "transition_candidate_reuse"
                            stack_source_route = "transition_candidate_reuse"
                    elif (
                        transition_context
                        or cold_start_phase
                        or stack_state.get("last_value") is None
                    ) and historical_stack_candidate is not None:
                        reuse_val, reuse_conf, _ = historical_stack_candidate
                        stack_success = self._stack_assign_value_to_seat(
                            seat,
                            stack_zone_name,
                            float(reuse_val),
                            self._stack_value_to_text(float(reuse_val), stack_zone_name),
                        )
                        if stack_success:
                            stack_value = float(reuse_val)
                            stack_conf = float(reuse_conf)
                            stack_text = self._stack_value_to_text(float(reuse_val), stack_zone_name)
                            stack_history_reused = True
                            stack_state_label = "history_candidate_reuse"
                            stack_source_route = "history_candidate_reuse"

                if (
                    not stack_success
                    and not sitout_stack_hidden
                    and not occluded_stack_now
                    and not stack_overlay_filtered
                ):
                    cached_val = stack_state.get("last_value")
                    if (
                        cached_val is not None
                        and self._is_cacheable_stack_value(float(cached_val), stack_zone_name)
                        and (not stack_changed or not should_read_stack or overlay_block_active or coarse_should_skip_heavy)
                    ):
                        reuse_val = float(cached_val)
                        stack_success = self._stack_assign_value_to_seat(
                            seat,
                            stack_zone_name,
                            reuse_val,
                            str(stack_state.get("last_text", "") or self._stack_value_to_text(reuse_val, stack_zone_name)),
                        )
                        if stack_success:
                            stack_value = reuse_val
                            stack_conf = float(max(CONF_LOW, float(stack_state.get("stable_conf", 0.0) or 0.0)))
                            stack_text = str(stack_state.get("last_text", "") or self._stack_value_to_text(reuse_val, stack_zone_name))
                            stack_reused_cache = True
                            stack_state_label = "cache_reuse"
                            stack_source_route = "cache_reuse"

                if (
                    not stack_success
                    and not sitout_stack_hidden
                    and not occluded_stack_now
                    and not stack_overlay_filtered
                    and smoothing_stack_candidate is not None
                ):
                    smooth_val = float(smoothing_stack_candidate)
                    stack_success = self._stack_assign_value_to_seat(
                        seat,
                        stack_zone_name,
                        smooth_val,
                        self._stack_value_to_text(smooth_val, stack_zone_name),
                    )
                    if stack_success:
                        stack_value = smooth_val
                        stack_conf = float(max(CONF_LOW, stack_conf))
                        stack_text = self._stack_value_to_text(smooth_val, stack_zone_name)
                        stack_smoothing_recovered = True
                        stack_state_label = "smoothing_recovery"
                        stack_source_route = "smoothing_recovery"

                if stack_success:
                    resolved_value = (
                        float(seat.stack_chips)
                        if stack_zone_name == "stack_chips" and seat.stack_chips is not None
                        else float(seat.stack_bb)
                        if stack_zone_name != "stack_chips" and seat.stack_bb is not None
                        else None
                    )
                    if resolved_value is not None:
                        stack_state["last_value"] = float(resolved_value)
                        stack_state["last_text"] = str(
                            (seat.stack_chips_raw if stack_zone_name == "stack_chips" else seat.stack_bb_raw)
                            or stack_text
                            or self._stack_value_to_text(resolved_value, stack_zone_name)
                        )
                        prev_stable = stack_state.get("stable_value")
                        tol = max(2.0, abs(resolved_value) * 0.003) if stack_zone_name == "stack_chips" else max(0.2, abs(resolved_value) * 0.01)
                        if prev_stable is not None and abs(float(prev_stable) - resolved_value) <= tol:
                            stack_state["stable_hits"] = int(stack_state.get("stable_hits", 0) or 0) + 1
                            stack_state["stable_conf"] = float(max(float(stack_state.get("stable_conf", 0.0) or 0.0), stack_conf))
                        else:
                            stack_state["stable_value"] = float(resolved_value)
                            stack_state["stable_hits"] = 1
                            stack_state["stable_conf"] = float(max(stack_conf, CONF_LOW))
                            stack_state["is_promoted"] = False

                        if (
                            not bool(stack_state.get("is_promoted"))
                            and int(stack_state.get("stable_hits", 0) or 0) >= int(self.stack_stable_min_hits)
                            and float(stack_state.get("stable_conf", 0.0) or 0.0) >= float(self.stack_stable_min_conf)
                        ):
                            stack_state["is_promoted"] = True
                            stack_promoted = True
                        elif (
                            self.enable_stack_transition_patch
                            and not bool(stack_state.get("is_promoted"))
                            and int(stack_state.get("same_candidate_streak", 0) or 0) >= int(self.stack_transition_min_repeats)
                            and float(stack_state.get("last_candidate_conf", 0.0) or 0.0) >= float(self.stack_transition_early_promote_conf)
                        ):
                            stack_state["stable_value"] = float(resolved_value)
                            stack_state["stable_hits"] = max(int(self.stack_stable_min_hits), int(stack_state.get("stable_hits", 0) or 0))
                            stack_state["stable_conf"] = float(max(float(stack_state.get("stable_conf", 0.0) or 0.0), stack_conf))
                            stack_state["is_promoted"] = True
                            stack_promoted = True

                        hist_score = float(
                            max(
                                candidate_score,
                                float(stack_state.get("last_candidate_score", 0.0) or 0.0),
                                float(stack_conf),
                                float(stack_state.get("stable_conf", 0.0) or 0.0),
                            )
                        )
                        self._stack_history_store(
                            seat_no=seat_no,
                            zone_name=stack_zone_name,
                            value=float(resolved_value),
                            conf=float(stack_conf),
                            score=hist_score,
                            frame_idx=frame_idx,
                            signature=curr_stack_sig,
                        )
                        recent_vals = list(stack_state.get("recent_values", []) or [])
                        recent_vals.append(float(resolved_value))
                        max_recent = max(2, int(self.stack_smoothing_window))
                        stack_state["recent_values"] = recent_vals[-max_recent:]
                    stack_state["missing_streak"] = 0
                else:
                    if attempted_stack_read:
                        stack_state["missing_streak"] = int(stack_state.get("missing_streak", 0) or 0) + 1
                    if not (stack_overlay_filtered or occluded_stack_now):
                        stack_state["stable_hits"] = max(0, int(stack_state.get("stable_hits", 0) or 0) - 1)
                    stack_state_label = (
                        "overlay_occluded"
                        if stack_overlay_filtered or occluded_stack_now
                        else "transition_missing"
                        if transition_context
                        else "missing"
                    )
                    if not attempted_stack_read:
                        stack_no_retry_missing = True
                        stack_missing_reason = "no_retry"
                    elif stack_overlay_filtered or occluded_stack_now:
                        stack_missing_reason = "overlay_filter"
                    elif stack_jump_filtered:
                        stack_missing_reason = "jump_check"
                    elif stack_plausibility_filtered:
                        stack_missing_reason = "plausibility"
                    elif stack_normalization_filtered:
                        stack_missing_reason = "normalization"
                    elif stack_value is None:
                        stack_ocr_garbage = True
                        stack_missing_reason = "ocr_garbage"
                    else:
                        stack_missing_reason = "unresolved"

                if not sitout_stack_hidden and (stack_overlay_filtered or occluded_stack_now):
                    # Preserve the last certified value only as internal history.
                    # The current frame is explicitly unavailable, never a cached
                    # or OCR-trusted observation, so downstream delta math bridges
                    # over it instead of consuming the tooltip's digits.
                    stack_success = False
                    stack_value = None
                    stack_text = None
                    stack_conf = 0.0
                    stack_state_label = "overlay_occluded"
                    stack_missing_reason = "overlay_filter"
                    seat.stack_chips = None
                    seat.stack_chips_raw = None
                    seat.stack_bb = None
                    seat.stack_bb_raw = None
                    seat.stack_visible = False
                    seat.stack_trusted = False
                    seat.stack_state_reason = "stack_overlay_occluded"

                if sitout_stack_hidden:
                    stack_success = False
                    stack_value = None
                    stack_text = None
                    stack_conf = 0.0
                    stack_state_label = (
                        "sitout" if sitout_detected else "sitout_candidate"
                    )
                    stack_missing_reason = (
                        "sitout_overlay"
                        if sitout_detected
                        else "sitout_candidate_unconfirmed"
                    )
                    stack_no_retry_missing = False
                    stack_ocr_garbage = False
                    seat.stack_chips = None
                    seat.stack_chips_raw = None
                    seat.stack_bb = None
                    seat.stack_bb_raw = None

                stack_state["last_signature"] = curr_stack_sig
                stack_state["last_frame"] = frame_idx
                stack_state["last_sample_ordinal"] = int(sample_ordinal)
                stack_state["last_zone_name"] = stack_zone_name
                if seat_active_signal:
                    stack_state["last_active_frame"] = frame_idx
                stack_state["last_status"] = str(stack_state_label)
                if attempted_stack_read:
                    resolved_stack_value: Optional[float] = None
                    if seat.stack_chips is not None:
                        resolved_stack_value = float(seat.stack_chips)
                    elif seat.stack_bb is not None:
                        resolved_stack_value = float(seat.stack_bb)
                    self.state_aware.record_heavy_result(
                        key=f"seat:{seat_no}:stack",
                        entity="stack",
                        value={
                            "zone": stack_zone_name,
                            "value": resolved_stack_value,
                        },
                        cacheable=bool(stack_success and resolved_stack_value is not None),
                    )
                elif stack_success:
                    self.state_aware.record_cache_reuse("stack")

                if prof is not None:
                    if stack_ocr_success:
                        prof["stack_ocr_success"] = int(prof.get("stack_ocr_success", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_ocr_success_by_seat", str(seat_no))
                    if stack_reused_cache:
                        prof["stack_ocr_reused_cache"] = int(prof.get("stack_ocr_reused_cache", 0)) + 1
                        prof["stack_cache_reuse_count"] = int(prof.get("stack_cache_reuse_count", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_cache_reuse_by_seat", str(seat_no))
                    if stack_history_reused:
                        prof["stack_history_reuse_count"] = int(prof.get("stack_history_reuse_count", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_history_reuse_by_seat", str(seat_no))
                    if stack_smoothing_recovered:
                        prof["stack_smoothing_recovery_count"] = int(prof.get("stack_smoothing_recovery_count", 0)) + 1
                    if stack_overlay_filtered:
                        prof["stack_overlay_filtered_count"] = int(prof.get("stack_overlay_filtered_count", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_overlay_filtered_by_seat", str(seat_no))
                    if stack_promoted:
                        prof["stack_promoted_count"] = int(prof.get("stack_promoted_count", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_promoted_by_seat", str(seat_no))
                    if stack_manual_recovery_attempted:
                        prof["stack_manual_recovery_attempts"] = int(prof.get("stack_manual_recovery_attempts", 0)) + 1
                    if stack_manual_recovery_success and stack_success:
                        prof["stack_manual_recovery_success"] = int(prof.get("stack_manual_recovery_success", 0)) + 1
                        self._nick_profile_bump_counter(prof, "stack_manual_recovery_success_by_seat", str(seat_no))
                    if not stack_success:
                        self._nick_profile_bump_counter(prof, "stack_missing_by_seat", str(seat_no))
                        if stack_missing_reason:
                            self._nick_profile_bump_counter(prof, "stack_missing_reason_counts", stack_missing_reason)
                        if stack_no_retry_missing:
                            prof["stack_no_retry_missing_count"] = int(prof.get("stack_no_retry_missing_count", 0)) + 1
                        if stack_ocr_garbage:
                            prof["stack_ocr_garbage_count"] = int(prof.get("stack_ocr_garbage_count", 0)) + 1
                        if stack_normalization_filtered:
                            prof["stack_normalization_filtered_count"] = int(prof.get("stack_normalization_filtered_count", 0)) + 1
                        if stack_plausibility_filtered:
                            prof["stack_plausibility_filtered_count"] = int(prof.get("stack_plausibility_filtered_count", 0)) + 1
                        if stack_jump_filtered:
                            prof["stack_jump_filtered_count"] = int(prof.get("stack_jump_filtered_count", 0)) + 1
                        if stack_good_candidate_filtered:
                            prof["stack_good_candidate_filtered_count"] = int(prof.get("stack_good_candidate_filtered_count", 0)) + 1
                        if transition_context:
                            prof["stack_transition_missing_count"] = int(prof.get("stack_transition_missing_count", 0)) + 1
                            self._nick_profile_bump_counter(prof, "stack_transition_missing_by_seat", str(seat_no))

                    row_active = bool(
                        transition_context
                        or attempted_stack_read
                        or not stack_success
                        or stack_manual_recovery_attempted
                        or stack_overlay_filtered
                    )
                    if row_active:
                        stack_rows = prof.get("stack_transition_rows") or []
                        stack_rows.append(
                            {
                                "frame_index": int(frame_idx),
                                "seat_no": int(seat_no),
                                "zone_name": str(stack_zone_name),
                                "stack_state": str(stack_state_label),
                                "stack_success": bool(stack_success),
                                "missing_reason": str(stack_missing_reason),
                                "attempted_stack_read": bool(attempted_stack_read),
                                "should_read_stack": bool(should_read_stack),
                                "stack_changed": bool(stack_changed),
                                "stack_delta": None if stack_delta is None else round(float(stack_delta), 5),
                                "frames_since_stack": int(frames_since_stack),
                                "frames_since_stack_ocr": int(frames_since_stack_ocr),
                                "missing_streak_before": int(missing_streak),
                                "anchor_value": None if anchor_value is None else float(anchor_value),
                                "candidate_value": None if stack_value is None else float(stack_value),
                                "candidate_text": str(stack_text or ""),
                                "candidate_score": round(float(candidate_score), 4),
                                "candidate_conf": round(float(stack_conf), 4),
                                "candidate_source": str(stack_source_route),
                                "transition_context": bool(transition_context),
                                "cold_start_phase": bool(cold_start_phase),
                                "coarse_should_skip_heavy": bool(coarse_should_skip_heavy),
                                "overlay_block_active": bool(overlay_block_active),
                                "overlay_recent_active": bool(overlay_recent_active),
                                "occluded_stack_now": bool(occluded_stack_now),
                                "overlay_filtered": bool(stack_overlay_filtered),
                                "normalization_filtered": bool(stack_normalization_filtered),
                                "plausibility_filtered": bool(stack_plausibility_filtered),
                                "jump_filtered": bool(stack_jump_filtered),
                                "no_retry_missing": bool(stack_no_retry_missing),
                                "ocr_garbage_missing": bool(stack_ocr_garbage),
                                "good_candidate_filtered": bool(stack_good_candidate_filtered),
                                "jump_implausible": bool(jump_implausible),
                                "low_value_unconfirmed": bool(low_value_unconfirmed),
                                "plausibility_rejected": bool(plausibility_rejected),
                                "transition_candidate_available": bool(transition_candidate_available),
                                "transition_candidate_reused": bool(stack_state_label == "transition_candidate_reuse"),
                                "history_candidate_available": bool(history_candidate_available),
                                "history_candidate_reused": bool(stack_history_reused),
                                "cache_reused": bool(stack_state_label == "cache_reuse"),
                                "smoothing_recovered": bool(stack_smoothing_recovered),
                                "promoted": bool(stack_promoted),
                                "manual_recovery_attempted": bool(stack_manual_recovery_attempted),
                                "manual_recovery_success": bool(stack_manual_recovery_success),
                                "seat_state": str(seat.seat_state),
                                "stack_visible": seat.stack_visible,
                                "sitout_evidence": dict(seat.sitout_evidence),
                                "raw_candidates": list(stack_raw_candidates[:8]),
                            }
                        )
                        prof["stack_transition_rows"] = stack_rows

                if self.debug_writer:
                    self.debug_writer.save_crop(crop, f"seat_{seat_no}_{stack_zone_name}")
                    raw_val = seat.stack_chips_raw if stack_zone_name == "stack_chips" else seat.stack_bb_raw
                    if raw_val:
                        conf = float(ocr_result.confidence) if ocr_result is not None else float(max(0.65, stack_conf))
                        self.debug_writer.save_raw_ocr(raw_val, f"seat_{seat_no}_{stack_zone_name}", conf)

        # Parse action label with trigger-gated read-on-change cache.
        if "action_label" in zones:
            crop = self._crop_roi(image, zones["action_label"], anchor="content")
            if crop is not None:
                action_roi_decision = self.state_aware.evaluate_roi(
                    key=f"seat:{seat_no}:action",
                    entity="action",
                    crop=crop,
                )
                action_state = self._action_get_state(seat_no)
                curr_action_sig = self._coarse_signature(crop, size=(22, 8))
                prev_action_sig = action_state.get("last_signature")
                action_delta = self._nick_signature_delta(prev_action_sig, curr_action_sig)
                last_action_frame = int(action_state.get("last_frame", -1) or -1)
                action_frames_since = frame_idx - last_action_frame if last_action_frame >= 0 else 10_000
                action_changed = bool(action_delta is None or action_delta >= self.action_change_delta)
                coarse_reasons = (coarse_slot.get("seat_change_reasons") or {}).get(seat_no, []) if isinstance(coarse_slot, dict) else []
                action_change_signal = bool(set(str(r) for r in coarse_reasons).intersection({"action", "timer"}))
                overlay_trigger = bool(
                    occluded_now
                    or overlay_candidate_filtered
                    or bool(set(filtered_reasons).intersection({"overlay_all_caps", "overlay_noisy", "overlay_cyrillic"}))
                    or nick_state_label in {"overlay_retry_deferred", "transition_candidate_reuse"}
                    or overlay_action_hint is not None
                )
                if overlay_trigger:
                    action_state["last_overlay_frame"] = frame_idx
                should_read_action = True
                if self.enable_action_read_on_change:
                    should_read_action = bool(
                        overlay_trigger
                        or action_change_signal
                        or (
                            seat.seat_active
                            and action_changed
                            and action_frames_since >= self.action_force_interval
                        )
                    )
                if self.state_aware.should_skip_unchanged(
                    key=f"seat:{seat_no}:action",
                    decision=action_roi_decision,
                ):
                    if should_read_action:
                        self.state_aware.record_skip("action", reason="roi_unchanged")
                    should_read_action = False

                action_raw: Optional[str] = None
                action_type: Optional[str] = None
                action_reused_cache = False
                ocr_result = None

                if not should_read_action:
                    action_raw_cached = str(action_state.get("last_text", "") or "")
                    action_type_cached = str(action_state.get("last_action_type", "") or "")
                    if action_raw_cached or action_type_cached:
                        seat.action_label_raw = action_raw_cached or None
                        seat.parsed_action_type = action_type_cached or None
                        action_reused_cache = True
                    if prof is not None:
                        prof["action_ocr_skipped_read_on_change"] = int(prof.get("action_ocr_skipped_read_on_change", 0)) + 1
                else:
                    if prof is not None:
                        prof["action_ocr_attempts"] = int(prof.get("action_ocr_attempts", 0)) + 1

                    if overlay_action_hint and overlay_trigger:
                        action_type = overlay_action_hint
                        action_raw = str(overlay_action_hint).upper()
                    else:
                        ocr_result = self._ocr_read(crop, mode="text", entity="action")
                        action_raw = ocr_result.text or None
                        action_type = self._parse_action_label_type(action_raw or "")
                        if action_type is None and overlay_action_hint and overlay_trigger:
                            action_type = overlay_action_hint

                    if action_type:
                        seat.parsed_action_type = action_type
                        seat.action_label_raw = action_raw or str(action_type).upper()
                        action_state["last_text"] = str(seat.action_label_raw or "")
                        action_state["last_action_type"] = str(action_type)
                        if prof is not None:
                            prof["action_ocr_success"] = int(prof.get("action_ocr_success", 0)) + 1
                            self._nick_profile_bump_counter(prof, "action_ocr_success_by_seat", str(seat_no))
                    elif (
                        self.enable_action_read_on_change
                        and not action_changed
                        and str(action_state.get("last_action_type", "") or "")
                    ):
                        seat.action_label_raw = str(action_state.get("last_text", "") or "") or None
                        seat.parsed_action_type = str(action_state.get("last_action_type", "") or "") or None
                        action_reused_cache = True

                action_state["last_signature"] = curr_action_sig
                action_state["last_frame"] = frame_idx
                if should_read_action:
                    self.state_aware.record_heavy_result(
                        key=f"seat:{seat_no}:action",
                        entity="action",
                        value=seat.parsed_action_type,
                        cacheable=bool(seat.parsed_action_type),
                    )
                elif action_reused_cache:
                    self.state_aware.record_cache_reuse("action")
                if action_reused_cache and prof is not None:
                    prof["action_ocr_reused_cache"] = int(prof.get("action_ocr_reused_cache", 0)) + 1

                if self.debug_writer:
                    self.debug_writer.save_crop(crop, f"seat_{seat_no}_action_label")
                    if seat.action_label_raw:
                        conf = ocr_result.confidence if ocr_result is not None else 0.75
                        self.debug_writer.save_raw_ocr(seat.action_label_raw, f"seat_{seat_no}_action_label", conf)

        # Parse bet amount
        if "bet_amount_bb" in zones:
            crop = self._crop_roi(image, zones["bet_amount_bb"])
            if crop is not None:
                sizing_decision = self.state_aware.evaluate_roi(
                    key=f"seat:{seat_no}:sizing",
                    entity="action",
                    crop=crop,
                )
                use_cached_sizing = self.state_aware.should_skip_unchanged(
                    key=f"seat:{seat_no}:sizing",
                    decision=sizing_decision,
                )
                if use_cached_sizing:
                    cached_sizing = dict(
                        self.state_aware.cached_result(f"seat:{seat_no}:sizing", {}) or {}
                    )
                    seat.sizing_bb_raw = str(cached_sizing.get("raw") or "") or None
                    val = cached_sizing.get("value")
                    seat.sizing_bb = float(val) if val is not None else None
                    conf = float(cached_sizing.get("confidence") or 0.0)
                    self.state_aware.record_skip("action", reason="roi_unchanged")
                    ocr_result = None
                else:
                    ocr_result = self._ocr_read(crop, entity="action")
                    seat.sizing_bb_raw = ocr_result.text or None
                    val, conf = parse_number(ocr_result.text)
                    seat.sizing_bb = val
                    self.state_aware.record_heavy_result(
                        key=f"seat:{seat_no}:sizing",
                        entity="action",
                        value={
                            "raw": seat.sizing_bb_raw,
                            "value": seat.sizing_bb,
                            "confidence": conf,
                        },
                        cacheable=seat.sizing_bb is not None,
                    )
                if val is not None and conf < CONF_MEDIUM:
                    seat.confidence_low_fields.append("sizing_bb")
                if self.debug_writer:
                    self.debug_writer.save_crop(crop, f"seat_{seat_no}_bet_amount_bb")
                    self.debug_writer.save_raw_ocr(
                        str(seat.sizing_bb_raw or ""),
                        f"seat_{seat_no}_bet_amount_bb",
                        float(ocr_result.confidence) if ocr_result is not None else float(conf),
                    )

        # Card visibility is published only by the exact asset matcher in
        # _parse_shown_cards; brightness in this ROI is not card evidence.
        if "cards_shown" in zones and self.debug_writer:
            crop = self._crop_roi(image, zones["cards_shown"])
            if crop is not None:
                self.debug_writer.save_crop(crop, f"seat_{seat_no}_cards_shown")

        # dealer_button visual source is intentionally disabled in runtime.

        # Keep a trusted resolved identity stable while a different raw OCR
        # candidate is still awaiting occupant-change confirmation.  The raw
        # candidate remains available in ``nick_raw`` and is what the identity
        # observer evaluates below.
        trusted_identity = self.state_aware.trusted_nick_for_seat(seat_no)
        if (
            self.state_aware.nick_identity_production_enabled
            and trusted_identity
            and nick_identity_decision in {
                NickIdentityDecision.SAFE_REUSE,
                NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE,
                NickIdentityDecision.TEMPORARILY_OCCLUDED,
            }
        ):
            seat.nick = trusted_identity
            seat.seat_active = True

        # Calculate seat confidence
        if seat.seat_active:
            # Check for either stack_chips or stack_bb
            has_stack = seat.stack_chips is not None or seat.stack_bb is not None
            has_nick = seat.nick is not None and "nick" not in seat.confidence_low_fields
            if has_nick and has_stack:
                seat.confidence_score = 1.0
            elif has_nick or has_stack:
                seat.confidence_score = 0.5
            else:
                seat.confidence_score = 0.0
        else:
            seat.confidence_score = 0.0

        if seat.nick is None and nick_state_label not in {"occluded", "unresolved", "overlay_retry_deferred", "transition_candidate_reuse", "history_candidate_reuse"}:
            nick_state_label = "unresolved"
        elif seat.nick and nick_state_label == "not_parsed":
            nick_state_label = "resolved"

        stack_value: Optional[float] = None
        stack_zone_for_cache = ""
        if seat.stack_chips is not None:
            stack_value = float(seat.stack_chips)
            stack_zone_for_cache = "stack_chips"
        elif seat.stack_bb is not None:
            stack_value = float(seat.stack_bb)
            stack_zone_for_cache = "stack_bb"
        self.state_aware.remember_seat(
            seat_no=seat_no,
            nick=seat.nick,
            nick_confidence=seat.confidence_score,
            stack_value=stack_value,
            stack_zone_name=stack_zone_for_cache,
            seat_active=seat.seat_active,
            action_type=seat.parsed_action_type,
        )
        if nick_identity_decision is not None and nick_roi_decision is not None:
            self.state_aware.observe_nick_identity(
                seat_no=seat_no,
                decision=nick_identity_decision,
                roi_decision=nick_roi_decision,
                baseline_nick=raw_nickname_observation,
                confidence=nick_observed_conf,
                ocr_calls=nick_ocr_calls_for_seat,
                seat_active=seat.seat_active,
                has_stack=bool(seat.stack_chips is not None or seat.stack_bb is not None),
                temporarily_occluded=bool(
                    occluded_now
                    or nick_state_label in {"occluded", "overlay_retry_deferred"}
                ),
                seat_disappeared=not nick_crop_present,
                production_new_hand=self._state_hand_changed_this_frame,
                known_nicks=list(self._chat_state.get("players_from_chat") or []),
            )

        return seat, nick_state_label

    def _normalize_nick(self, text: str) -> Optional[str]:
        """Normalize OCR nickname while keeping alnum/underscore/dash."""
        norm, _ = self._normalize_nick_candidate(text)
        return norm

    def _nick_candidate_score(self, text: str, conf: float, normalized: Optional[str] = None) -> float:
        """Score candidate nickname from OCR output."""
        norm = normalized if normalized is not None else self._normalize_nick(text or "")
        if not norm:
            return -1.0
        score = float(conf)
        score += min(len(norm), 12) * 0.035
        raw = (text or "").strip()
        if re.search(r"\s", raw):
            score -= 0.25
        if re.search(r"[^A-Za-z0-9_.\- ]", raw):
            score -= 0.2
        if bool(re.fullmatch(r"[A-Z]{5,}", norm)):
            score -= 0.55
        if len(norm) >= 15 and not re.search(r"\d", norm):
            score -= 0.35
        # Penalize common OCR garbage sequences from this domain.
        lower = norm.lower()
        for token in ("ii", "lll", "vvv", "rnrn", "cll", "oo0"):
            if token in lower:
                score -= 0.15
        return score

    def _nick_crop_quality(self, crop: Optional[np.ndarray]) -> str:
        """Classify nickname crop quality for strict OCR guard."""
        if crop is None or crop.size == 0:
            return "empty"
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        mean = float(np.mean(gray))
        std = float(np.std(gray))
        edge = float(np.mean(cv2.Canny(gray, 60, 140) > 0))
        if mean < 20 and std < 12:
            return "low_contrast_dark"
        if std < 10:
            return "low_contrast_flat"
        if edge < 0.012:
            return "weak_strokes"
        return "text_like"

    def _normalize_bb_value(self, value: Optional[float], raw_text: str) -> Optional[float]:
        """Normalize BB numeric OCR; recover implied decimal for compact digit strings."""
        if value is None:
            return None
        txt = (raw_text or "").strip()
        digits = re.sub(r"\D", "", txt)
        has_sep = "." in txt or "," in txt
        if not has_sep and len(digits) >= 3 and value >= 100:
            return round(value / 100.0, 2)
        return value

    def _get_stack_bucket(self, stack_bb: float) -> str:
        """Determine stack bucket from stack in BB."""
        buckets = self.roi_template.get_stack_buckets()
        for bucket in buckets:
            parts = bucket.replace("+", "").split("-")
            if len(parts) == 2:
                low, high = float(parts[0]), float(parts[1])
                if low <= stack_bb < high:
                    return bucket
            elif bucket.endswith("+"):
                low = float(parts[0])
                if stack_bb >= low:
                    return bucket
        return "unknown"

    def _parse_shown_cards(self, image: np.ndarray, result: FrameResult) -> None:
        """Read targeted shown-card ROIs only after a hand-state trigger."""
        participants = getattr(self, "_card_participants", set())
        folded_players = getattr(self, "_card_folded_players", set())
        all_in_players = getattr(self, "_card_all_in_players", set())
        result_seen = bool(getattr(self, "_card_result_seen", False))

        def actor_of(event: Dict[str, Any]) -> str:
            return str(
                event.get("nick_resolved")
                or event.get("nick_raw")
                or event.get("actor")
                or ""
            ).strip()

        explicit_show_players: set[str] = set()
        for event in result.table_context.chat_events:
            if not isinstance(event, dict):
                continue
            event_type = str(event.get("event_type") or "").strip().lower()
            actor = actor_of(event)
            actor_key = actor.casefold()
            if actor and event_type in {
                "posts_ante", "posts_small_blind", "posts_big_blind",
                "folds", "calls", "checks", "bets", "raises", "raises_to",
                "is_all_in", "all_in", "all_in_to", "shows", "shows_hand",
            }:
                participants.add(actor_key)
            if actor and event_type == "folds":
                folded_players.add(actor_key)
            if actor and event_type in {"is_all_in", "all_in", "all_in_to"}:
                all_in_players.add(actor_key)
            if actor and event_type in {"shows", "shows_hand"}:
                explicit_show_players.add(actor_key)
            if event_type in {
                "collected_main_pot", "collected_side_pot",
                "collected_main_pot_with_hand", "doesnt_show_hand",
            }:
                result_seen = True

        if hasattr(self, "_card_result_seen"):
            self._card_result_seen = result_seen
        debug_rows: List[Dict[str, Any]] = []
        seats_by_no = {int(seat.seat_no): seat for seat in result.seats}
        known_nicks = dict(
            (getattr(self, "_chat_state", {}) or {}).get("known_nicks_map") or {}
        )
        targeted_seats = set(seats_by_no) | {
            int(seat_no) for seat_no in self._showdown_overlay_current
        }
        showdown_sweep_trigger = bool(result_seen or self._showdown_overlay_current)
        if showdown_sweep_trigger and self.roi_template is not None:
            # A split-pot/result overlay can fully replace one survivor's
            # ordinary seat row while only the other survivor gets a parsed
            # overlay observation.  Sweep every configured fixed card ROI at
            # result time; the physical-card presence gate still has to pass
            # before the asset matcher or publication can run.
            for configured in list(getattr(self.roi_template, "seats", []) or []):
                if not isinstance(configured, dict):
                    continue
                try:
                    targeted_seats.add(int(configured.get("seat_no") or configured.get("seat")))
                except (TypeError, ValueError):
                    continue
        for actor_key in explicit_show_players:
            for seat_no, nickname in known_nicks.items():
                if str(nickname or "").strip().casefold() == actor_key:
                    targeted_seats.add(int(seat_no))
        for seat_no in sorted(targeted_seats):
            # A showdown overlay can occlude a seat so completely that the
            # ordinary seat parser omits it.  The fixed manual card ROI and
            # overlay trigger remain valid evidence and must still be read.
            seat = seats_by_no.get(int(seat_no)) or SeatInfo(
                seat_no=int(seat_no),
                nick=str(known_nicks.get(int(seat_no)) or "").strip() or None,
            )
            zones = self.roi_template.get_all_seat_zones(seat.seat_no) if self.roi_template else {}
            zone = zones.get("cards_shown")
            current = self._showdown_overlay_current.get(int(seat.seat_no))
            reading = current.get("reading") if isinstance(current, dict) else None
            observation = current.get("observation") if isinstance(current, dict) else None
            player_key = str(
                seat.nick
                or (getattr(observation, "player", None) if observation is not None else "")
                or ""
            ).strip().casefold()
            overlay_trigger = bool(
                reading is not None
                and reading.state is not ShowdownOverlayState.NONE
                and reading.state is not ShowdownOverlayState.UNKNOWN_SHOWDOWN_OVERLAY
            )
            explicit_show_trigger = bool(player_key and player_key in explicit_show_players)
            trigger = (
                "showdown_overlay"
                if overlay_trigger
                else "chat_voluntary_show"
                if explicit_show_trigger
                else "showdown_result_sweep"
                if showdown_sweep_trigger
                else None
            )
            folded_noise = bool(player_key and player_key in folded_players)
            if trigger is None:
                debug_rows.append({
                    "seat_no": int(seat.seat_no),
                    "scanned": False,
                    "reason": "no_show_trigger",
                })
                continue
            if observation is not None:
                observation.cards_read_triggered = True
            crop = self._crop_roi(image, zone) if zone is not None else None
            self.visual_card_state.observe_shown(
                seat.seat_no,
                crop,
                frame_index=self._current_frame_index,
            )
            slots = self.visual_card_state.shown_slot_records(seat.seat_no)
            cached = self.visual_card_state.shown.get(seat.seat_no)
            candidate_slots = [
                bool(row.get("authoritative") or row.get("recognized_candidate"))
                for row in slots
            ]
            has_visual_candidate = (
                len(candidate_slots) == 2 and all(candidate_slots)
                if trigger == "showdown_result_sweep"
                else any(candidate_slots)
            )
            if has_visual_candidate:
                seat.cards_visible = True
                seat.cards_parsed = [str(row.get("card") or "??") for row in slots]
                seat.cards_raw = " ".join(seat.cards_parsed)
                if observation is not None and cached:
                    observation.cards_confirmed = True
                    observation.cards = list(seat.cards_parsed)
                live_participants = participants - folded_players
                is_showdown = bool(
                    len(self._showdown_overlay_current) >= 2
                    or len(live_participants) >= 2 and (result_seen or all_in_players)
                )
                source_type = "showdown" if is_showdown else "voluntary_show"
                known_confidences = [
                    float(row.get("confidence") or 0.0)
                    for row in slots
                    if row.get("authoritative")
                ]
                card_info = ShownCardInfo(
                    seat_no=seat.seat_no,
                    cards_raw=seat.cards_raw or "",
                    cards_parsed=list(seat.cards_parsed or []),
                    source_type=source_type,
                    confidence=min(known_confidences, default=0.0),
                    player=seat.nick,
                    frame_index=self._current_frame_index,
                    hand_number=result.table_context.hand_number,
                    source=ASSET_SOURCE,
                    card_slots=slots,
                    trigger=str(trigger),
                    trigger_frame_index=self._current_frame_index,
                    authoritative=bool(cached),
                )
                result.shown_cards.append(card_info)
            debug_rows.append({
                "seat_no": int(seat.seat_no),
                "scanned": True,
                "trigger": trigger,
                "folded_chat_candidate_deferred_to_epoch_validator": folded_noise,
                "source_type": (
                    result.shown_cards[-1].source_type
                    if result.shown_cards and result.shown_cards[-1].seat_no == seat.seat_no
                    else None
                ),
                "slots": slots,
            })

        result.parser_meta.visual_cards_debug["shown_cards"] = {
            "published": [row.model_dump() for row in result.shown_cards],
            "seats": debug_rows,
            "scanned_seat_count": sum(bool(row.get("scanned")) for row in debug_rows),
            "participant_count": len(participants),
            "folded_player_count": len(folded_players),
        }

    def _parse_visual_board(self, image: np.ndarray, result: FrameResult) -> None:
        """Apply manual board ROIs and publish monotonic visual street evidence."""
        zones = self.roi_template.get_all_global_zones() if self.roi_template else {}
        crops = {}
        for street in ("flop", "turn", "river"):
            zone = zones.get(f"board_{street}")
            crops[street] = self._crop_roi(image, zone) if zone is not None else None
            if self.debug_writer and crops[street] is not None:
                self.debug_writer.save_crop(crops[street], f"board_{street}")
        self.visual_card_state.observe_board(
            crops["flop"],
            crops["turn"],
            crops["river"],
            frame_index=self._current_frame_index,
        )
        state = self.visual_card_state
        ctx = result.table_context
        ctx.street = state.street
        ctx.physical_board_street = state.street
        ctx.flop_present = state.flop_present
        ctx.turn_present = state.turn_present
        ctx.river_present = state.river_present
        ctx.board = state.board
        ctx.flop = [m.card for m in state.flop]
        ctx.turn = state.turn.card if state.turn else None
        ctx.river = state.river.card if state.river else None
        ctx.board_slots = state.board_slot_records()
        observations = list(state.flop) + ([state.turn] if state.turn else []) + ([state.river] if state.river else [])
        present_scores = list(state.presence_scores.get("flop") or [])
        if state.turn_present:
            present_scores.extend(state.presence_scores.get("turn") or [])
        if state.river_present:
            present_scores.extend(state.presence_scores.get("river") or [])
        ctx.board_confidence = min(present_scores, default=0.0) if state.street != "preflop" else 0.0
        ctx.board_source = PRESENCE_SOURCE if state.street != "preflop" else None
        result.parser_meta.visual_cards_debug["board"] = {
            "hand": ctx.hand_number,
            "street": ctx.street,
            "presence": {
                "flop": ctx.flop_present,
                "turn": ctx.turn_present,
                "river": ctx.river_present,
                "scores": dict(state.presence_scores),
                "hits": dict(state.presence_hits),
            },
            "flop": ctx.flop,
            "turn": ctx.turn,
            "river": ctx.river,
            "slots": dict(ctx.board_slots),
            "current_observations": dict(state.last_board_observations),
            "confidence": ctx.board_confidence,
            "source": ctx.board_source,
            "transitions": dict(state.transition_count),
            "performance": dict(state.presence_stats),
        }

    def _parse_table_visual_events(
        self,
        image: np.ndarray,
        result: FrameResult,
    ) -> None:
        """Publish calibrated non-betting overlays on an isolated data path."""

        zones = self.roi_template.get_all_global_zones() if self.roi_template else {}
        crops: Dict[str, Optional[np.ndarray]] = {}
        rects: Dict[str, Optional[tuple[int, int, int, int]]] = {}
        for roi_name in TABLE_VISUAL_EVENT_ROIS:
            zone = zones.get(roi_name)
            rects[roi_name] = self._resolve_roi_rect(image, zone) if zone is not None else None
            crops[roi_name] = self._crop_roi(image, zone) if zone is not None else None
            if self.debug_writer and crops[roi_name] is not None:
                self.debug_writer.save_crop(crops[roi_name], roi_name)

        def read_local(crop: np.ndarray) -> tuple[str, float]:
            reading = self._ocr_read(
                crop,
                mode="text",
                entity="table_visual_event",
            )
            return (
                str(getattr(reading, "text", "") or ""),
                float(getattr(reading, "confidence", 0.0) or 0.0),
            )

        timestamp = (
            float(self._current_frame_index) / float(self.source_fps)
            if self.source_fps is not None and self.source_fps > 0
            else None
        )
        detection = self.table_visual_event_detector.observe(
            crops,
            frame_index=self._current_frame_index,
            timestamp_sec=timestamp,
            source_rects=rects,
            ocr=read_local,
        )
        result.table_context.table_visual_events = list(detection.observations)
        result.parser_meta.table_visual_event_debug = {
            "source": "calibrated_non_betting_overlay_rois",
            "separate_from_betting_sizing": True,
            "configured_rois": {
                name: list(rect) if rect is not None else None
                for name, rect in rects.items()
            },
            "observations": [row.model_dump() for row in detection.observations],
            "detector": dict(detection.debug),
        }

    def _save_debug_artifacts(self, image: np.ndarray, result: FrameResult) -> None:
        """Save all debug artifacts."""
        # Collect all ROIs for debug image
        rois_to_draw = []

        # Global ROIs
        for name, zone in self.roi_template.get_all_global_zones().items():
            rois_to_draw.append({
                "name": name,
                "x": zone.x, "y": zone.y, "w": zone.w, "h": zone.h,
                "color": (255, 0, 0)  # Blue for global
            })

        # Seat ROIs
        for seat in self.roi_template.seats:
            seat_no = seat.get("seat_no", 0)
            for zone_name, z in seat.items():
                if zone_name in {"seat_no", "dealer_button"}:
                    continue
                if isinstance(z, dict) and all(k in z for k in ["x", "y", "w", "h"]):
                    rois_to_draw.append({
                        "name": f"s{seat_no}_{zone_name}",
                        "x": z["x"], "y": z["y"], "w": z["w"], "h": z["h"],
                        "color": (0, 255, 0)  # Green for seats
                    })

        # Chat ROI from the same resolved coordinates used for OCR crop.
        chat_debug = dict(self._chat_roi_runtime_debug or {})
        coords = dict(chat_debug.get("coordinates") or {})
        if coords:
            x1 = int(coords.get("x1", 0))
            y1 = int(coords.get("y1", 0))
            w = int(coords.get("w", 0))
            h = int(coords.get("h", 0))
            if w > 0 and h > 0:
                zone_name = str(chat_debug.get("zone_name") or "chat")
                source_type = str(chat_debug.get("source_type") or "unknown")
                rois_to_draw.append(
                    {
                        "name": f"chat_{zone_name}:{source_type}",
                        "x": x1,
                        "y": y1,
                        "w": w,
                        "h": h,
                        "color": (0, 165, 255),  # Orange for chat
                    }
                )

        # Save debug image
        debug_path = self.debug_writer.save_debug_image(image, rois_to_draw)
        result.debug.debug_image_path = debug_path

        # Set dirs
        result.debug.roi_crops_dir = self.debug_writer.crops_dir
        result.debug.raw_ocr_dir = self.debug_writer.ocr_dir

        # Save result JSON
        self.debug_writer.save_result_json(result.model_dump())

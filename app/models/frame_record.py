"""Frame Parser output models per docs/frame-parser-spec.md."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import hashlib


class ParserMeta(BaseModel):
    """Metadata about parsing operation."""
    parser_version: str = "0.1.0"
    parsed_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    image_path: str = ""
    image_hash: str = ""
    frame_index: int = 0
    roi_template_id: str = ""
    parse_duration_ms: int = 0
    vision_stats: Dict[str, Any] = Field(default_factory=dict)
    nick_profile: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    chat_roi_debug: Dict[str, Any] = Field(default_factory=dict)
    chat_dual_path_debug: Dict[str, Any] = Field(default_factory=dict)
    chat_reconstruction_debug: Dict[str, Any] = Field(default_factory=dict)
    manual_roi_debug: Dict[str, Any] = Field(default_factory=dict)
    hand_number_debug: Dict[str, Any] = Field(default_factory=dict)
    ante_debug: Dict[str, Any] = Field(default_factory=dict)
    pot_debug: Dict[str, Any] = Field(default_factory=dict)
    visual_cards_debug: Dict[str, Any] = Field(default_factory=dict)
    # Calibrated per-seat chip-sizing observations.  These boxes never classify
    # action types; local numeric OCR runs only after a cheap temporal change.
    action_bet_debug: Dict[str, Any] = Field(default_factory=dict)
    # Tournament/table overlays are deliberately separated from betting OCR.
    # A reward amount such as ``2250`` must never enter action sizing merely
    # because it is numeric.
    table_visual_event_debug: Dict[str, Any] = Field(default_factory=dict)
    showdown_overlay_debug: Dict[str, Any] = Field(default_factory=dict)


class TableVisualEventObservation(BaseModel):
    """One non-betting PokerDom table/tournament overlay observation."""

    event_type: str
    frame_index: int
    timestamp_sec: Optional[float] = None
    confidence: float = 0.0
    raw_text: str = ""
    numeric_value: Optional[int] = None
    affected_seats: List[int] = Field(default_factory=list)
    source_roi: Optional[str] = None
    source_rect: Optional[List[int]] = None
    occurrence_id: Optional[str] = None
    is_new_occurrence: bool = True
    excludes_betting_sizing: bool = True
    excludes_stack_reconstruction: bool = False
    visual_features: Dict[str, Any] = Field(default_factory=dict)


class TableContext(BaseModel):
    """Table-level context.
    
    In chat-first mode, includes chat parsing results.
    """
    room: str = "PokerDom"
    layout_code: str = "default_single_table"
    table_size_max: int = 8
    table_size_current: Optional[int] = None
    # pot_chips remains the compatibility alias for the top PokerDom "Bank"
    # observation.  Core parsing/math uses the explicit *_chips fields only.
    pot_bb: Optional[float] = None
    pot_chips: Optional[int] = None
    pot_top_raw_text: Optional[str] = None
    pot_top_observed_chips: Optional[int] = None
    pot_top_confidence: float = 0.0
    pot_top_status: str = "UNAVAILABLE"
    pot_center_raw_text: Optional[str] = None
    pot_center_observed_chips: Optional[int] = None
    pot_center_confidence: float = 0.0
    pot_center_status: str = "UNAVAILABLE"
    central_roi_semantic_mode: str = "ANTE"
    central_roi_checkpoint_due: bool = False
    central_roi_ocr_performed: bool = False
    pot_observation_street: Optional[str] = None
    pot_observation_round_closed: bool = False
    hero_cards: List[str] = Field(default_factory=list)
    street: str = "preflop"
    flop_present: bool = False
    turn_present: bool = False
    river_present: bool = False
    board: List[str] = Field(default_factory=list)
    flop: List[str] = Field(default_factory=list)
    turn: Optional[str] = None
    river: Optional[str] = None
    physical_board_street: str = "preflop"
    board_slots: Dict[str, Any] = Field(default_factory=dict)
    board_confidence: float = 0.0
    board_source: Optional[str] = None
    # Chat-first fields
    chat_raw: Optional[str] = None
    chat_normalized: Optional[str] = None
    chat_lines: List[str] = Field(default_factory=list)
    chat_new_lines: List[str] = Field(default_factory=list)
    chat_first_seen_lines: List[str] = Field(default_factory=list)
    chat_duplicate_lines: List[str] = Field(default_factory=list)
    chat_disappeared_lines: List[str] = Field(default_factory=list)
    chat_noise_lines: List[str] = Field(default_factory=list)
    chat_unmatched_lines: List[str] = Field(default_factory=list)
    chat_unmatched_details: List[Dict[str, Any]] = Field(default_factory=list)
    chat_line_classification: List[Dict[str, Any]] = Field(default_factory=list)
    chat_line_class_stats: Dict[str, int] = Field(default_factory=dict)
    chat_skipped_lines_count: int = 0
    chat_snapshot_reused: bool = False
    chat_reconstruction_lines: List[str] = Field(default_factory=list)
    chat_reconstruction_new_lines: List[str] = Field(default_factory=list)
    chat_reconstruction_scan_mode: Optional[str] = None
    chat_reconstruction_scanned_blocks: List[str] = Field(default_factory=list)
    chat_reconstruction_changed_blocks: List[str] = Field(default_factory=list)
    chat_reconstruction_scan_stop_block: Optional[str] = None
    chat_pattern_stats: Dict[str, int] = Field(default_factory=dict)
    chat_events: List[Dict] = Field(default_factory=list)
    table_visual_events: List[TableVisualEventObservation] = Field(default_factory=list)
    hand_id: Optional[str] = None
    hand_number_raw: Optional[str] = None
    hand_number: Optional[str] = None
    hand_number_roi_changed: Optional[bool] = None
    hand_number_boundary_emitted: bool = False
    hand_number_boundary_frame_index: Optional[int] = None
    ante_visible: Optional[bool] = None
    ante_amount: Optional[int] = None
    ante_confidence: float = 0.0
    ante_status: str = "UNAVAILABLE"
    ante_observed_frame_index: Optional[int] = None
    ante_observed_timestamp_sec: Optional[float] = None
    seat_map: Dict[int, str] = Field(default_factory=dict)  # seat_no -> player_name
    players_from_chat: List[str] = Field(default_factory=list)


class TournamentContext(BaseModel):
    """Tournament-level context."""
    tournament_name_raw: Optional[str] = None
    buy_in_raw: Optional[str] = None
    players_left_raw: Optional[str] = None
    players_left: Optional[int] = None
    paid_places_raw: Optional[str] = None
    paid_places: Optional[int] = None


class StageInfo(BaseModel):
    """Stage detection result."""
    stage_code: str = "unknown"
    stage_color_raw: Optional[str] = None
    stage_confidence: float = 0.0


class SeatInfo(BaseModel):
    """Single seat/player info.
    
    Supports both legacy (stack_bb) and new (stack_chips) formats.
    In chat-first architecture, stack_chips is preferred.
    """
    seat_no: int
    position_name: Optional[str] = None  # e.g., 'seat_top', 'seat_left'
    nick_raw: Optional[str] = None
    nick: Optional[str] = None
    # Legacy fields (stack in BB)
    stack_bb_raw: Optional[str] = None
    stack_bb: Optional[float] = None
    stack_bucket: Optional[str] = None
    # New fields (stack in chips) - preferred for chat-first
    stack_chips_raw: Optional[str] = None
    stack_chips: Optional[int] = None
    seat_state: str = "ACTIVE"
    stack_visible: Optional[bool] = None
    stack_trusted: bool = False
    stack_state_reason: Optional[str] = None
    sitout_evidence: Dict[str, Any] = Field(default_factory=dict)
    seat_active: bool = False
    in_hand: Optional[bool] = None
    has_dealer_button: Optional[bool] = None
    action_label_raw: Optional[str] = None
    parsed_action_type: Optional[str] = None
    sizing_bb_raw: Optional[str] = None
    sizing_bb: Optional[float] = None
    sizing_chips_raw: Optional[str] = None
    sizing_chips: Optional[int] = None
    cards_visible: Optional[bool] = None
    cards_raw: Optional[str] = None
    cards_parsed: Optional[List[str]] = None
    confidence_score: float = 0.0
    confidence_low_fields: List[str] = Field(default_factory=list)
    occluded_rois: List[str] = Field(default_factory=list)


class ShownCardInfo(BaseModel):
    """Shown cards entry."""
    seat_no: int
    cards_raw: str = ""
    cards_parsed: Optional[List[str]] = None
    source_type: str = "unknown"  # showdown, voluntary_show, unknown
    confidence: float = 0.0
    player: Optional[str] = None
    frame_index: Optional[int] = None
    hand_number: Optional[str] = None
    source: str = "visual_card_asset_match"
    card_slots: List[Dict[str, Any]] = Field(default_factory=list)
    trigger: str = "unknown"
    trigger_frame_index: Optional[int] = None
    authoritative: bool = False


class ShowdownOverlayObservation(BaseModel):
    """Visual/OCR evidence from one per-seat PokerDom showdown overlay."""

    seat_no: int
    player: Optional[str] = None
    frame_index: int
    timestamp_sec: Optional[float] = None
    hand_epoch_id: Optional[str] = None
    hand_number: Optional[str] = None
    state: str
    raw_status_ocr: str = ""
    normalized_status: str = ""
    raw_info_bar_ocr: str = ""
    normalized_info_bar: str = ""
    hand_class: Optional[str] = None
    displayed_hand_description: Optional[str] = None
    equity_percent: Optional[int] = None
    split_marker: bool = False
    winner_marker: bool = False
    showing_marker: bool = False
    overlay_visual_confidence: float = 0.0
    status_ocr_confidence: float = 0.0
    info_ocr_confidence: float = 0.0
    ocr_confidence: float = 0.0
    source_rois: Dict[str, List[int]] = Field(default_factory=dict)
    occurrence_id: str
    first_frame_index: int
    last_frame_index: int
    stable_frames: int = 1
    is_new_occurrence: bool = True
    cards_read_triggered: bool = False
    cards_confirmed: bool = False
    cards: List[str] = Field(default_factory=list)
    visual_features: Dict[str, Any] = Field(default_factory=dict)


class ConfidenceInfo(BaseModel):
    """Overall confidence tracking."""
    overall: float = 0.0
    low_fields: List[str] = Field(default_factory=list)
    failed_fields: List[str] = Field(default_factory=list)


class DebugInfo(BaseModel):
    """Debug artifacts paths."""
    debug_image_path: Optional[str] = None
    roi_crops_dir: Optional[str] = None
    raw_ocr_dir: Optional[str] = None


class FrameResult(BaseModel):
    """Complete frame parsing result per frame-parser-spec.md."""
    parser_meta: ParserMeta = Field(default_factory=ParserMeta)
    table_context: TableContext = Field(default_factory=TableContext)
    tournament_context: TournamentContext = Field(default_factory=TournamentContext)
    stage: StageInfo = Field(default_factory=StageInfo)
    seats: List[SeatInfo] = Field(default_factory=list)
    shown_cards: List[ShownCardInfo] = Field(default_factory=list)
    showdown_overlays: List[ShowdownOverlayObservation] = Field(default_factory=list)
    confidence: ConfidenceInfo = Field(default_factory=ConfidenceInfo)
    debug: DebugInfo = Field(default_factory=DebugInfo)

    def add_low_field(self, field_name: str) -> None:
        """Add field to low confidence list."""
        if field_name not in self.confidence.low_fields:
            self.confidence.low_fields.append(field_name)

    def add_failed_field(self, field_name: str) -> None:
        """Add field to failed list."""
        if field_name not in self.confidence.failed_fields:
            self.confidence.failed_fields.append(field_name)

    def recalculate_overall_confidence(self) -> None:
        """Recalculate overall confidence based on seats."""
        if not self.seats:
            self.confidence.overall = 0.0
            return
        total = sum(s.confidence_score for s in self.seats)
        self.confidence.overall = round(total / len(self.seats), 2)


# Legacy compatibility
PlayerSnapshot = SeatInfo
FrameRecord = FrameResult

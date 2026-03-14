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


class TableContext(BaseModel):
    """Table-level context.
    
    In chat-first mode, includes chat parsing results.
    """
    room: str = "PokerDom"
    layout_code: str = "default_single_table"
    table_size_max: int = 8
    table_size_current: Optional[int] = None
    pot_bb: Optional[float] = None
    pot_chips: Optional[int] = None  # New: pot in chips
    hero_cards: List[str] = Field(default_factory=list)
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
    hand_id: Optional[str] = None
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


class ShownCardInfo(BaseModel):
    """Shown cards entry."""
    seat_no: int
    cards_raw: str = ""
    cards_parsed: Optional[List[str]] = None
    source_type: str = "unknown"  # showdown, voluntary_show, unknown
    confidence: float = 0.0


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

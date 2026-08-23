"""Hand Record models for chat-first parsing architecture.

Per chat-first design:
- Chat is primary source for all actions
- Table provides seat mapping and stack values
- Multi-frame aggregation for stability
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime


class ChatEventType(str, Enum):
    """Event types extracted from chat."""
    NEW_HAND = "NEW_HAND"
    ANTE = "ANTE"
    SMALL_BLIND = "SMALL_BLIND"
    BIG_BLIND = "BIG_BLIND"
    DEAL_HOLE = "DEAL_HOLE"
    DEAL_FLOP = "DEAL_FLOP"
    DEAL_TURN = "DEAL_TURN"
    DEAL_RIVER = "DEAL_RIVER"
    CHECK = "CHECK"
    BET = "BET"
    CALL = "CALL"
    RAISE_TO = "RAISE_TO"
    FOLD = "FOLD"
    ALL_IN = "ALL_IN"
    UNCALLED_RETURN = "UNCALLED_RETURN"
    SHOW_HAND = "SHOW_HAND"
    SHOW_COMBINATION = "SHOW_COMBINATION"
    WIN_POT = "WIN_POT"
    IGNORE = "IGNORE"
    # Canonical english event layer
    HAND_START = "hand_start"
    HOLE_CARDS_DEALT = "hole_cards_dealt"
    STREET_FLOP = "street_flop"
    STREET_TURN = "street_turn"
    STREET_RIVER = "street_river"
    BLIND_LEVEL_UP = "blind_level_up"
    BLINDS_SET = "blinds_set"
    ANTE_SET = "ante_set"
    PLAYER_JOINED = "player_joined"
    PLAYER_LEFT = "player_left"
    PLAYER_SIT_OUT = "player_sit_out"
    PLAYER_BACK_IN = "player_back_in"
    PLAYER_TIME_BANK = "player_time_bank"
    POSTS_ANTE = "posts_ante"
    POSTS_SMALL_BLIND = "posts_small_blind"
    POSTS_BIG_BLIND = "posts_big_blind"
    FOLDS = "folds"
    CALLS = "calls"
    RAISES_TO = "raises_to"
    CHECKS = "checks"
    BETS = "bets"
    IS_ALL_IN = "is_all_in"
    UNCALLED_BET_RETURNED = "uncalled_bet_returned"
    DOESNT_SHOW_HAND = "doesnt_show_hand"
    SHOWS = "shows"
    SHOWS_HAND = "shows_hand"
    COLLECTED_MAIN_POT = "collected_main_pot"
    COLLECTED_SIDE_POT = "collected_side_pot"
    COLLECTED_MAIN_POT_WITH_HAND = "collected_main_pot_with_hand"
    UNMATCHED = "unmatched"


class Street(str, Enum):
    """Betting streets."""
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"


class ChatEvent(BaseModel):
    """Single event extracted from chat line."""
    event_type: str
    pattern_name: Optional[str] = None
    raw_text: str
    normalized_text: Optional[str] = None
    player_name: Optional[str] = None
    nick_raw: Optional[str] = None
    nick_resolved: Optional[str] = None
    amount: Optional[int] = None  # in chips
    cards: Optional[List[str]] = None
    street: Optional[Street] = None
    hand_id: Optional[str] = None
    hand_name: Optional[str] = None
    blind_small: Optional[int] = None
    blind_big: Optional[int] = None
    ante: Optional[int] = None
    pot_type: Optional[str] = None
    status_flag: Optional[str] = None
    combination_text: Optional[str] = None
    confidence: float = 0.0
    canonical_action: Optional[str] = None
    unmatched_reason: Optional[str] = None
    line_index: int = 0


class HandAction(BaseModel):
    """Normalized action in a hand."""
    street: Street
    actor: str
    action_type: str
    amount: Optional[int] = None
    raw_text: str
    confidence: float = 0.0
    order: int = 0


class ShowdownInfo(BaseModel):
    """Showdown information."""
    player: str
    shown_cards: List[str] = Field(default_factory=list)
    combination_text: Optional[str] = None
    confidence: float = 0.0


class WinnerInfo(BaseModel):
    """Winner information."""
    player: str
    amount: int = 0
    bank_type: Optional[str] = None  # "main", "side", etc.
    raw_text: str = ""


class StackSnapshot(BaseModel):
    """Stack value from a single frame."""
    player_name: str
    stack_chips: Optional[int] = None
    stack_raw: Optional[str] = None
    seat_no: Optional[int] = None
    frame_ref: str = ""
    confidence: float = 0.0


class BlindLevel(BaseModel):
    """Blind level information."""
    small_blind: int = 0
    big_blind: int = 0
    ante: int = 0
    level_raw: Optional[str] = None


class HandRecord(BaseModel):
    """Complete hand record from chat-first parsing."""
    
    # Identification
    hand_id: Optional[str] = None
    timestamp: Optional[str] = None
    frame_refs: List[str] = Field(default_factory=list)
    
    # Context
    room: str = "PokerDom"
    layout_code: str = "layout_chat_right_v1"
    blind_level: Optional[BlindLevel] = None
    
    # Players
    players: List[str] = Field(default_factory=list)
    seat_map: Dict[int, str] = Field(default_factory=dict)  # seat_no -> player_name
    starting_stacks: Dict[str, int] = Field(default_factory=dict)  # player_name -> chips
    
    # Actions (from chat)
    actions: List[HandAction] = Field(default_factory=list)
    chat_events: List[ChatEvent] = Field(default_factory=list)
    canonical_events: List[Dict[str, Any]] = Field(default_factory=list)
    hand_timeline: Dict[str, Any] = Field(default_factory=dict)
    assembled_hands: List[Dict[str, Any]] = Field(default_factory=list)
    hand_assembly_report: Dict[str, Any] = Field(default_factory=dict)
    complete_hand_report: Dict[str, Any] = Field(default_factory=dict)
    hand_histories: List[str] = Field(default_factory=list)
    human_readable_hand_history: str = ""
    
    # Board
    board: List[str] = Field(default_factory=list)
    board_from_chat: bool = False
    
    # Results
    showdown: List[ShowdownInfo] = Field(default_factory=list)
    winners: List[WinnerInfo] = Field(default_factory=list)
    pot_total: Optional[int] = None
    
    # Confidence
    confidence_summary: Dict[str, float] = Field(default_factory=dict)
    low_confidence_fields: List[str] = Field(default_factory=list)
    parsing_notes: List[str] = Field(default_factory=list)
    
    def get_player_seat(self, player_name: str) -> Optional[int]:
        """Get seat number for a player."""
        for seat_no, name in self.seat_map.items():
            if name == player_name:
                return seat_no
        return None
    
    def get_actions_by_street(self, street: Street) -> List[HandAction]:
        """Get all actions for a specific street."""
        return [a for a in self.actions if a.street == street]
    
    @property
    def overall_confidence(self) -> float:
        """Calculate overall confidence."""
        if not self.confidence_summary:
            return 0.0
        return round(sum(self.confidence_summary.values()) / len(self.confidence_summary), 2)


class HandParsingResult(BaseModel):
    """Result of parsing one or more frames into a hand."""
    success: bool = True
    hand: Optional[HandRecord] = None
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    boundary_authority: Dict[str, Any] = Field(default_factory=dict)
    frames_processed: int = 0
    chat_lines_found: int = 0
    events_extracted: int = 0


# Legacy compatibility
HandStructure = HandRecord

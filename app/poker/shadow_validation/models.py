"""Shared contracts for the additive PokerDom shadow validator.

The contracts deliberately do not depend on the OCR parser or hand assembler.
They describe evidence emitted *by* those production components and are used by
the read-only validation layer only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class ValidationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    WEAK = "WEAK"
    CONTRADICTED = "CONTRADICTED"
    UNRESOLVED = "UNRESOLVED"


class ShadowHandState(str, Enum):
    HAND_INIT = "HAND_INIT"
    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"
    RUNOUT = "RUNOUT"
    SHOWDOWN = "SHOWDOWN"
    RESULT = "RESULT"
    CLOSED = "CLOSED"


class SemanticType(str, Enum):
    # Forced bets.
    ANTE = "ANTE"
    SMALL_BLIND = "SMALL_BLIND"
    BIG_BLIND = "BIG_BLIND"

    # Betting actions. ALL_IN is the existing production umbrella and is
    # resolved contextually to bet/call/raise all-in by the shadow engine.
    FOLD = "FOLD"
    CHECK = "CHECK"
    CALL = "CALL"
    CALL_ALL_IN = "CALL_ALL_IN"
    BET = "BET"
    BET_ALL_IN = "BET_ALL_IN"
    RAISE_TO = "RAISE_TO"
    RAISE_TO_ALL_IN = "RAISE_TO_ALL_IN"
    ALL_IN = "ALL_IN"

    # Deal and street markers.
    HOLE_CARDS_DEALT = "HOLE_CARDS_DEALT"
    HERO_CARDS = "HERO_CARDS"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"

    # Showdown and visual card payloads.
    SHOWS_HAND = "SHOWS_HAND"
    SHOWS_COMBINATION = "SHOWS_COMBINATION"
    MUCKS_HAND = "MUCKS_HAND"
    HOLE_CARDS = "HOLE_CARDS"
    BOARD = "BOARD"
    BEST_FIVE = "BEST_FIVE"

    # Accounting and result.
    UNCALLED_RETURN = "UNCALLED_RETURN"
    MAIN_POT_PAYOUT = "MAIN_POT_PAYOUT"
    SIDE_POT_PAYOUT = "SIDE_POT_PAYOUT"

    # Boundaries.
    HAND_ID = "HAND_ID"
    HAND_FINISHED = "HAND_FINISHED"
    NEW_HAND = "NEW_HAND"

    # Tournament events.
    BOUNTY_AWARD = "BOUNTY_AWARD"
    TOURNAMENT_ELIMINATION = "TOURNAMENT_ELIMINATION"
    PLAYER_JOINS_TABLE = "PLAYER_JOINS_TABLE"
    PLAYER_LEAVES_TABLE = "PLAYER_LEAVES_TABLE"
    REBUY = "REBUY"

    # Service/status events; they advance chronology but never betting state.
    TIMEBANK = "TIMEBANK"
    RECONNECT_WAIT = "RECONNECT_WAIT"
    PLAYER_INACTIVE = "PLAYER_INACTIVE"
    PLAYER_ACTIVE_AGAIN = "PLAYER_ACTIVE_AGAIN"
    BREAK_STARTED = "BREAK_STARTED"

    UNKNOWN = "UNKNOWN"


ACTION_TYPES = frozenset(
    {
        SemanticType.FOLD,
        SemanticType.CHECK,
        SemanticType.CALL,
        SemanticType.CALL_ALL_IN,
        SemanticType.BET,
        SemanticType.BET_ALL_IN,
        SemanticType.RAISE_TO,
        SemanticType.RAISE_TO_ALL_IN,
        SemanticType.ALL_IN,
    }
)
AGGRESSION_TYPES = frozenset(
    {
        SemanticType.BET,
        SemanticType.BET_ALL_IN,
        SemanticType.RAISE_TO,
        SemanticType.RAISE_TO_ALL_IN,
    }
)
ALL_IN_TYPES = frozenset(
    {
        SemanticType.CALL_ALL_IN,
        SemanticType.BET_ALL_IN,
        SemanticType.RAISE_TO_ALL_IN,
        SemanticType.ALL_IN,
    }
)
FORCED_BET_TYPES = frozenset(
    {SemanticType.ANTE, SemanticType.SMALL_BLIND, SemanticType.BIG_BLIND}
)
STREET_TYPES = frozenset({SemanticType.FLOP, SemanticType.TURN, SemanticType.RIVER})
SERVICE_TYPES = frozenset(
    {
        SemanticType.TIMEBANK,
        SemanticType.RECONNECT_WAIT,
        SemanticType.PLAYER_INACTIVE,
        SemanticType.PLAYER_ACTIVE_AGAIN,
        SemanticType.BREAK_STARTED,
    }
)
PAYOUT_TYPES = frozenset(
    {SemanticType.MAIN_POT_PAYOUT, SemanticType.SIDE_POT_PAYOUT}
)


# This adapter intentionally reuses the production canonical vocabulary.  It
# is not a competing parser and does not change any canonical event.
CANONICAL_EVENT_ALIASES: Mapping[str, SemanticType] = {
    "posts_ante": SemanticType.ANTE,
    "posts_small_blind": SemanticType.SMALL_BLIND,
    "posts_big_blind": SemanticType.BIG_BLIND,
    "folds": SemanticType.FOLD,
    "checks": SemanticType.CHECK,
    "calls": SemanticType.CALL,
    "calls_all_in": SemanticType.CALL_ALL_IN,
    "bets": SemanticType.BET,
    "raises_to": SemanticType.RAISE_TO,
    "raises_to_all_in": SemanticType.RAISE_TO_ALL_IN,
    "all_in": SemanticType.ALL_IN,
    "is_all_in": SemanticType.ALL_IN,
    "street_flop": SemanticType.FLOP,
    "street_turn": SemanticType.TURN,
    "street_river": SemanticType.RIVER,
    "hole_cards_dealt": SemanticType.HOLE_CARDS_DEALT,
    "hero_cards": SemanticType.HERO_CARDS,
    "shows": SemanticType.SHOWS_HAND,
    "shows_hand": SemanticType.SHOWS_HAND,
    "shows_combination": SemanticType.SHOWS_COMBINATION,
    "doesnt_show_hand": SemanticType.MUCKS_HAND,
    "uncalled_bet_returned": SemanticType.UNCALLED_RETURN,
    "wins_main_pot": SemanticType.MAIN_POT_PAYOUT,
    "collected_main_pot": SemanticType.MAIN_POT_PAYOUT,
    "collected_main_pot_with_hand": SemanticType.MAIN_POT_PAYOUT,
    "wins_side_pot": SemanticType.SIDE_POT_PAYOUT,
    "collected_side_pot": SemanticType.SIDE_POT_PAYOUT,
    "hand_id": SemanticType.HAND_ID,
    "hand_finished": SemanticType.HAND_FINISHED,
    "hand_closed": SemanticType.HAND_FINISHED,
    "new_hand": SemanticType.NEW_HAND,
    "bounty_award": SemanticType.BOUNTY_AWARD,
    "tournament_elimination": SemanticType.TOURNAMENT_ELIMINATION,
    "player_joined": SemanticType.PLAYER_JOINS_TABLE,
    "player_back_in": SemanticType.PLAYER_JOINS_TABLE,
    "player_leaves_table": SemanticType.PLAYER_LEAVES_TABLE,
    "player_left": SemanticType.PLAYER_LEAVES_TABLE,
    "rebuy": SemanticType.REBUY,
    "timebank": SemanticType.TIMEBANK,
    "reconnect_wait": SemanticType.RECONNECT_WAIT,
    "player_inactive": SemanticType.PLAYER_INACTIVE,
    "player_active_again": SemanticType.PLAYER_ACTIVE_AGAIN,
    "break_started": SemanticType.BREAK_STARTED,
}


STATUS_PRIORITY = {
    ValidationStatus.SUPPORTED: 0,
    ValidationStatus.WEAK: 1,
    ValidationStatus.UNRESOLVED: 2,
    ValidationStatus.CONTRADICTED: 3,
}


def worst_status(*statuses: ValidationStatus) -> ValidationStatus:
    values = statuses or (ValidationStatus.SUPPORTED,)
    return max(values, key=lambda value: STATUS_PRIORITY[value])


@dataclass(frozen=True)
class SemanticCandidate:
    semantic_type: SemanticType
    score: float
    lexical_score: float
    context_score: float
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_type": self.semantic_type.value,
            "score": round(float(self.score), 6),
            "lexical_score": round(float(self.lexical_score), 6),
            "context_score": round(float(self.context_score), 6),
            "evidence": list(self.evidence),
        }


@dataclass
class ActionValidation:
    status: ValidationStatus = ValidationStatus.SUPPORTED
    semantic_type: SemanticType = SemanticType.UNKNOWN
    resolved_semantic_type: SemanticType = SemanticType.UNKNOWN
    actor: str | None = None
    amount: int | None = None
    contribution_before: int = 0
    contribution_after: int = 0
    target_before: int = 0
    target_after: int = 0
    pending_before: tuple[str, ...] = ()
    pending_after: tuple[str, ...] = ()
    next_actor: str | None = None
    aggression_depth: int = 0
    full_raise: bool | None = None
    short_all_in: bool = False
    betting_round_closed: bool = False
    all_in_lock: bool = False
    hand_result: bool = False
    evidence: list[str] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)

    def contradict(self, code: str, message: str, **context: Any) -> None:
        self.status = ValidationStatus.CONTRADICTED
        self.contradictions.append(
            {"code": str(code), "message": str(message), "context": dict(context)}
        )

    def mark_unresolved(self, code: str, message: str, **context: Any) -> None:
        if self.status is not ValidationStatus.CONTRADICTED:
            self.status = ValidationStatus.UNRESOLVED
        self.unresolved.append(
            {"code": str(code), "message": str(message), "context": dict(context)}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "semantic_type": self.semantic_type.value,
            "resolved_semantic_type": self.resolved_semantic_type.value,
            "actor": self.actor,
            "amount": self.amount,
            "contribution_before": int(self.contribution_before),
            "contribution_after": int(self.contribution_after),
            "target_before": int(self.target_before),
            "target_after": int(self.target_after),
            "pending_before": list(self.pending_before),
            "pending_after": list(self.pending_after),
            "next_actor": self.next_actor,
            "aggression_depth": int(self.aggression_depth),
            "full_raise": self.full_raise,
            "short_all_in": bool(self.short_all_in),
            "betting_round_closed": bool(self.betting_round_closed),
            "all_in_lock": bool(self.all_in_lock),
            "hand_result": bool(self.hand_result),
            "evidence": list(self.evidence),
            "contradictions": list(self.contradictions),
            "unresolved": list(self.unresolved),
        }


def canonical_semantic_type(event_type: Any) -> SemanticType:
    return CANONICAL_EVENT_ALIASES.get(
        str(event_type or "").strip().lower(), SemanticType.UNKNOWN
    )

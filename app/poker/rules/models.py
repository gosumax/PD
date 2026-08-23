"""Value objects for the shadow NLHE judge.

The objects in this module deliberately do not reference production models.
They are copied/adapted inputs and serializable diagnostic outputs only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


BETTING_STREETS = ("preflop", "flop", "turn", "river")
STREET_RANK = {street: index for index, street in enumerate(BETTING_STREETS)}


class RulesStatus(str, Enum):
    LEGAL = "RULES_LEGAL"
    ILLEGAL = "RULES_ILLEGAL"
    UNRESOLVED = "RULES_UNRESOLVED"


class HandRulesStatus(str, Enum):
    VALID = "RULES_VALID"
    CONTRADICTED = "RULES_CONTRADICTED"
    UNRESOLVED = "RULES_UNRESOLVED"


class HandPhase(str, Enum):
    INIT = "INIT"
    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"
    SHOWDOWN = "SHOWDOWN"
    HAND_END = "HAND_END"


class RuleAction(str, Enum):
    ANTE = "ANTE"
    SMALL_BLIND = "SMALL_BLIND"
    BIG_BLIND = "BIG_BLIND"
    FOLD = "FOLD"
    CHECK = "CHECK"
    CALL = "CALL"
    CALL_ALL_IN = "CALL_ALL_IN"
    BET = "BET"
    BET_ALL_IN = "BET_ALL_IN"
    RAISE_TO = "RAISE_TO"
    RAISE_TO_ALL_IN = "RAISE_TO_ALL_IN"
    RETURN = "UNCALLED_RETURN"
    SHOWDOWN = "SHOWDOWN"
    HAND_END = "HAND_END"


class RuleReason(str, Enum):
    LEGAL_ANTE = "LEGAL_ANTE"
    LEGAL_SMALL_BLIND = "LEGAL_SMALL_BLIND"
    LEGAL_BIG_BLIND = "LEGAL_BIG_BLIND"
    LEGAL_FOLD = "LEGAL_FOLD"
    LEGAL_CHECK = "LEGAL_CHECK"
    LEGAL_CALL = "LEGAL_CALL"
    LEGAL_SHORT_ALL_IN_CALL = "LEGAL_SHORT_ALL_IN_CALL"
    LEGAL_BET = "LEGAL_BET"
    LEGAL_ALL_IN_BET = "LEGAL_ALL_IN_BET"
    LEGAL_FULL_RAISE = "LEGAL_FULL_RAISE"
    LEGAL_SHORT_ALL_IN_RAISE = "LEGAL_SHORT_ALL_IN_RAISE"
    LEGAL_UNCALLED_RETURN = "LEGAL_UNCALLED_RETURN"
    LEGAL_SHOWDOWN_STATE = "LEGAL_SHOWDOWN_STATE"
    HAND_WON_BY_FOLDS = "HAND_WON_BY_FOLDS"
    ILLEGAL_ACTOR_STATE = "ILLEGAL_ACTOR_STATE"
    ILLEGAL_ACTION_AFTER_FOLD = "ILLEGAL_ACTION_AFTER_FOLD"
    ILLEGAL_ACTION_AFTER_ALL_IN = "ILLEGAL_ACTION_AFTER_ALL_IN"
    ILLEGAL_ACTION_AFTER_HAND_CLOSED = "ILLEGAL_ACTION_AFTER_HAND_CLOSED"
    ILLEGAL_ACTOR_ORDER = "ILLEGAL_ACTOR_ORDER"
    ILLEGAL_CHECK_FACING_BET = "ILLEGAL_CHECK_FACING_BET"
    ILLEGAL_CALL_NOTHING_TO_CALL = "ILLEGAL_CALL_NOTHING_TO_CALL"
    ILLEGAL_CALL_AMOUNT = "ILLEGAL_CALL_AMOUNT"
    ILLEGAL_BET_FACING_BET = "ILLEGAL_BET_FACING_BET"
    ILLEGAL_BET_BELOW_MINIMUM = "ILLEGAL_BET_BELOW_MINIMUM"
    ILLEGAL_RAISE_WITHOUT_BET = "ILLEGAL_RAISE_WITHOUT_BET"
    ILLEGAL_RAISE_NOT_ABOVE_TARGET = "ILLEGAL_RAISE_NOT_ABOVE_TARGET"
    ILLEGAL_RAISE_BELOW_MINIMUM = "ILLEGAL_RAISE_BELOW_MINIMUM"
    ILLEGAL_RAISE_NOT_REOPENED = "ILLEGAL_RAISE_NOT_REOPENED"
    ILLEGAL_AMOUNT_EXCEEDS_STACK = "ILLEGAL_AMOUNT_EXCEEDS_STACK"
    ILLEGAL_ALL_IN_AMOUNT_MISMATCH = "ILLEGAL_ALL_IN_AMOUNT_MISMATCH"
    ILLEGAL_STREET_TRANSITION = "ILLEGAL_STREET_TRANSITION"
    ILLEGAL_STREET_TRANSITION_WITH_PENDING_RESPONDERS = (
        "ILLEGAL_STREET_TRANSITION_WITH_PENDING_RESPONDERS"
    )
    ILLEGAL_RETURN_WITHOUT_UNMATCHED = "ILLEGAL_RETURN_WITHOUT_UNMATCHED"
    ILLEGAL_RETURN_EXCEEDS_UNMATCHED = "ILLEGAL_RETURN_EXCEEDS_UNMATCHED"
    ILLEGAL_RETURN_AMOUNT_MISMATCH = "ILLEGAL_RETURN_AMOUNT_MISMATCH"
    ILLEGAL_SHOWDOWN_STATE = "ILLEGAL_SHOWDOWN_STATE"
    UNRESOLVED_ACTOR = "UNRESOLVED_ACTOR"
    UNRESOLVED_ACTOR_ORDER = "UNRESOLVED_ACTOR_ORDER"
    UNRESOLVED_ORDER_GAP = "UNRESOLVED_ORDER_GAP"
    UNRESOLVED_AMOUNT = "UNRESOLVED_AMOUNT"
    UNRESOLVED_STACK = "UNRESOLVED_STACK"
    UNRESOLVED_RULE_STATE = "UNRESOLVED_RULE_STATE"
    UNRESOLVED_STREET = "UNRESOLVED_STREET"
    UNRESOLVED_SHOWDOWN_STATE = "UNRESOLVED_SHOWDOWN_STATE"
    DUPLICATE_EVENT_IGNORED = "DUPLICATE_EVENT_IGNORED"


@dataclass(frozen=True)
class RuleEvent:
    event_id: str
    order: int
    action: RuleAction
    actor: str | None = None
    seat: int | None = None
    street: str = "preflop"
    amount: int | None = None
    target: int | None = None
    authoritative_stack_before: int | None = None
    source: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class PlayerRulesState:
    actor: str
    seat: int | None = None
    folded: bool = False
    all_in: bool = False
    street_contribution: int = 0
    total_contribution: int = 0
    remaining_stack: int | None = None
    last_action_target: int | None = None
    reopen_threshold: int | None = None
    sitting_out: bool = False
    acted_since_last_full_raise: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "seat": self.seat,
            "folded": self.folded,
            "all_in": self.all_in,
            "street_contribution": self.street_contribution,
            "total_contribution": self.total_contribution,
            "remaining_stack": self.remaining_stack,
            "last_action_target": self.last_action_target,
            "reopen_threshold": self.reopen_threshold,
            "active": not self.folded,
            "occupied": True,
            "live": not self.folded,
            "seat_state": "SITOUT" if self.sitting_out else "ACTIVE",
            "sitting_out": self.sitting_out,
            "acted_since_last_full_raise": self.acted_since_last_full_raise,
        }


@dataclass
class EventRulesResult:
    event_id: str
    event_order: int
    actor: str | None
    seat: int | None
    street: str
    action: str
    amount: int | None
    status: RulesStatus
    reason_code: RuleReason
    target_before: int
    target_after: int
    contribution_before: int | None
    contribution_after: int | None
    owed_before: int | None
    min_full_raise: int
    last_full_raise_increment: int
    pending_responders_after: tuple[str, ...]
    folded_after: tuple[str, ...]
    all_in_after: tuple[str, ...]
    street_closed_after: bool
    action_reopened_before: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_order": self.event_order,
            "actor": self.actor,
            "seat": self.seat,
            "street": self.street,
            "action": self.action,
            "amount": self.amount,
            "event_rules_status": self.status.value,
            "reason_code": self.reason_code.value,
            "target_before": self.target_before,
            "target_after": self.target_after,
            "contribution_before": self.contribution_before,
            "contribution_after": self.contribution_after,
            "owed_before": self.owed_before,
            "min_full_raise": self.min_full_raise,
            "last_full_raise_increment": self.last_full_raise_increment,
            "pending_responders_after": list(self.pending_responders_after),
            "folded_after": list(self.folded_after),
            "all_in_after": list(self.all_in_after),
            "street_closed_after": self.street_closed_after,
            "action_reopened_before": self.action_reopened_before,
            "details": dict(self.details),
        }


def unique_names(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))

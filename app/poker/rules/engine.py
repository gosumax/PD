"""Independent, mutation-free-input shadow judge for No-Limit Hold'em."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.poker.shadow_validation.betting import ContributionLedger

from .models import (
    BETTING_STREETS,
    STREET_RANK,
    EventRulesResult,
    HandPhase,
    HandRulesStatus,
    PlayerRulesState,
    RuleAction,
    RuleEvent,
    RuleReason,
    RulesStatus,
    unique_names,
)


ALL_IN_ACTIONS = {
    RuleAction.CALL_ALL_IN,
    RuleAction.BET_ALL_IN,
    RuleAction.RAISE_TO_ALL_IN,
}
FORCED_ACTIONS = {RuleAction.ANTE, RuleAction.SMALL_BLIND, RuleAction.BIG_BLIND}
STACK_CAP_ACTIONS = {
    RuleAction.CALL,
    RuleAction.CALL_ALL_IN,
    RuleAction.BET,
    RuleAction.BET_ALL_IN,
    RuleAction.RAISE_TO,
    RuleAction.RAISE_TO_ALL_IN,
}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class RulesConfig:
    epoch_id: str
    players: tuple[str, ...]
    seat_by_player: Mapping[str, int | None]
    starting_stacks: Mapping[str, int | None]
    big_blind: int
    action_order_by_street: Mapping[str, Sequence[str]]
    order_authoritative_by_street: Mapping[str, bool]
    forced_bets_already_reflected: bool = False
    sitting_out_players: tuple[str, ...] = ()


class ShadowNLHERulesEngine:
    """Validate an observed sequence without changing or repairing it."""

    def __init__(self, config: RulesConfig) -> None:
        names = unique_names(config.players)
        if len(names) < 2:
            raise ValueError("shadow NLHE state requires at least two players")
        self.config = config
        self.players = {
            actor: PlayerRulesState(
                actor=actor,
                seat=_safe_int(config.seat_by_player.get(actor)),
                remaining_stack=_safe_int(config.starting_stacks.get(actor)),
                sitting_out=actor in set(config.sitting_out_players),
            )
            for actor in names
        }
        self.initial_stacks = {
            actor: _safe_int(config.starting_stacks.get(actor)) for actor in names
        }
        self.phase = HandPhase.INIT
        self.phase_history: list[str] = [HandPhase.INIT.value]
        self.current_street = "preflop"
        self.current_target = 0
        self.last_full_raise_increment = max(1, int(config.big_blind or 0))
        self.minimum_bet = max(1, int(config.big_blind or 0))
        self.current_aggressor: str | None = None
        self.pending_responders = set(self.eligible_players)
        self.current_order = self._order_for("preflop")
        self.order_authoritative = bool(
            config.order_authoritative_by_street.get("preflop", False)
        )
        self.last_actor: str | None = None
        self.street_closed = False
        self.hand_closed = False
        self.won_by_folds = False
        self.state_uncertain = False
        self.transition_blocked = False
        self.seen_event_ids: set[str] = set()
        self.results: list[EventRulesResult] = []
        self.violations: list[dict[str, Any]] = []

    @property
    def live_players(self) -> set[str]:
        return {
            name
            for name, state in self.players.items()
            if not state.folded
        }

    @property
    def eligible_players(self) -> set[str]:
        return {
            name
            for name, state in self.players.items()
            if not state.folded and not state.all_in and not state.sitting_out
        }

    def _set_phase(self, phase: HandPhase) -> None:
        self.phase = phase
        if not self.phase_history or self.phase_history[-1] != phase.value:
            self.phase_history.append(phase.value)

    def owed(self, actor: str) -> int:
        return max(0, self.current_target - self.players[actor].street_contribution)

    def _order_for(self, street: str) -> tuple[str, ...]:
        supplied = tuple(
            actor
            for actor in self.config.action_order_by_street.get(street, ())
            if actor in self.players
        )
        fallback = tuple(
            actor for actor in self.players
        )
        return unique_names(supplied + fallback)

    def _expected_actor(self) -> str | None:
        pending = self.pending_responders & self.eligible_players
        if not pending:
            return None
        if not self.current_order:
            return None
        if self.last_actor in self.current_order:
            start = (self.current_order.index(self.last_actor) + 1) % len(self.current_order)
        else:
            start = 0
        for offset in range(len(self.current_order)):
            actor = self.current_order[(start + offset) % len(self.current_order)]
            if actor in pending:
                return actor
        return None

    def _raise_reopened(self, actor: str) -> bool:
        player = self.players[actor]
        if player.last_action_target is None:
            return True
        threshold = player.reopen_threshold or self.last_full_raise_increment
        return (self.current_target - player.last_action_target) >= threshold

    def _snapshot_result(
        self,
        event: RuleEvent,
        *,
        status: RulesStatus,
        reason: RuleReason,
        target_before: int,
        contribution_before: int | None,
        owed_before: int | None,
        reopened_before: bool | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> EventRulesResult:
        player = self.players.get(str(event.actor or ""))
        result = EventRulesResult(
            event_id=event.event_id,
            event_order=event.order,
            actor=event.actor,
            seat=event.seat,
            street=event.street,
            action=event.action.value,
            amount=event.target if event.action in {RuleAction.RAISE_TO, RuleAction.RAISE_TO_ALL_IN} else event.amount,
            status=status,
            reason_code=reason,
            target_before=target_before,
            target_after=self.current_target,
            contribution_before=contribution_before,
            contribution_after=None if player is None else player.street_contribution,
            owed_before=owed_before,
            # Expose the next legal full-raise target in the resulting state.
            # The event's own legality used the pre-event increment separately.
            min_full_raise=self.current_target + self.last_full_raise_increment,
            last_full_raise_increment=self.last_full_raise_increment,
            pending_responders_after=tuple(sorted(self.pending_responders)),
            folded_after=tuple(sorted(name for name, row in self.players.items() if row.folded)),
            all_in_after=tuple(sorted(name for name, row in self.players.items() if row.all_in)),
            street_closed_after=self.street_closed,
            action_reopened_before=reopened_before,
            details=dict(details or {}),
        )
        self.results.append(result)
        if status is RulesStatus.ILLEGAL:
            self.violations.append(result.public())
        return result

    def _reject(
        self,
        event: RuleEvent,
        reason: RuleReason,
        *,
        status: RulesStatus = RulesStatus.ILLEGAL,
        target_before: int,
        contribution_before: int | None,
        owed_before: int | None,
        reopened_before: bool | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> EventRulesResult:
        if status is RulesStatus.UNRESOLVED:
            self.state_uncertain = True
        return self._snapshot_result(
            event,
            status=status,
            reason=reason,
            target_before=target_before,
            contribution_before=contribution_before,
            owed_before=owed_before,
            reopened_before=reopened_before,
            details=details,
        )

    def apply_forced(self, event: RuleEvent) -> EventRulesResult:
        before_target = self.current_target
        if event.event_id in self.seen_event_ids:
            return self._snapshot_result(
                event, status=RulesStatus.LEGAL, reason=RuleReason.DUPLICATE_EVENT_IGNORED,
                target_before=before_target, contribution_before=None, owed_before=None,
                details={"idempotent": True},
            )
        actor = str(event.actor or "")
        before_contribution = self.players[actor].street_contribution if actor in self.players else None
        if not actor or actor not in self.players:
            return self._reject(
                event, RuleReason.UNRESOLVED_ACTOR, status=RulesStatus.UNRESOLVED,
                target_before=before_target, contribution_before=before_contribution, owed_before=None,
            )
        amount = _safe_int(event.amount)
        if amount is None or amount < 0:
            return self._reject(
                event, RuleReason.UNRESOLVED_AMOUNT, status=RulesStatus.UNRESOLVED,
                target_before=before_target, contribution_before=before_contribution, owed_before=None,
            )
        player = self.players[actor]
        self._set_phase(HandPhase.PREFLOP)
        if event.authoritative_stack_before is not None:
            stack_for_cap = _safe_int(event.authoritative_stack_before)
            stack_source = "authoritative_event_stack_before"
        elif self.config.forced_bets_already_reflected and player.remaining_stack is not None:
            stack_for_cap = player.remaining_stack + amount
            stack_source = "post_forced_stack_plus_observed_forced_amount"
        else:
            stack_for_cap = player.remaining_stack
            stack_source = "tracked_remaining_stack"
        if (
            stack_for_cap is not None
            and amount > stack_for_cap
        ):
            self.state_uncertain = True
            return self._reject(
                event, RuleReason.ILLEGAL_AMOUNT_EXCEEDS_STACK,
                target_before=before_target, contribution_before=before_contribution, owed_before=None,
                details={
                    "stack": stack_for_cap,
                    "stack_evidence_source": stack_source,
                    "forced_amount": amount,
                    "structural_legality": RulesStatus.LEGAL.value,
                    "numeric_stack_cap_legality": RulesStatus.ILLEGAL.value,
                },
            )
        player.total_contribution += amount
        if player.remaining_stack is not None and not self.config.forced_bets_already_reflected:
            player.remaining_stack = max(0, player.remaining_stack - amount)
            if player.remaining_stack == 0:
                player.all_in = True
                self.pending_responders.discard(actor)
        if event.action is not RuleAction.ANTE:
            player.street_contribution += amount
            self.current_target = max(self.current_target, player.street_contribution)
        if event.action is RuleAction.BIG_BLIND:
            self.minimum_bet = max(1, amount)
            self.last_full_raise_increment = max(1, amount)
        reason = {
            RuleAction.ANTE: RuleReason.LEGAL_ANTE,
            RuleAction.SMALL_BLIND: RuleReason.LEGAL_SMALL_BLIND,
            RuleAction.BIG_BLIND: RuleReason.LEGAL_BIG_BLIND,
        }[event.action]
        self.seen_event_ids.add(event.event_id)
        details = {
            "structural_legality": RulesStatus.LEGAL.value,
            "numeric_stack_cap_legality": (
                RulesStatus.LEGAL.value
                if stack_for_cap is not None
                else RulesStatus.UNRESOLVED.value
            ),
            "stack_evidence_source": stack_source,
            "state_advanced_from_authoritative_event": True,
        }
        if stack_for_cap is None:
            self.state_uncertain = True
            return self._snapshot_result(
                event,
                status=RulesStatus.UNRESOLVED,
                reason=RuleReason.UNRESOLVED_STACK,
                target_before=before_target,
                contribution_before=before_contribution,
                owed_before=None,
                details=details,
            )
        return self._snapshot_result(
            event, status=RulesStatus.LEGAL, reason=reason,
            target_before=before_target, contribution_before=before_contribution, owed_before=None,
            details=details,
        )

    def transition_street(self, street: str, *, source_event: RuleEvent) -> EventRulesResult | None:
        target = str(street or "").lower()
        if target == self.current_street:
            return None
        before_target = self.current_target
        if target not in BETTING_STREETS or STREET_RANK[target] != STREET_RANK[self.current_street] + 1:
            self.transition_blocked = True
            self.state_uncertain = True
            return self._reject(
                source_event, RuleReason.ILLEGAL_STREET_TRANSITION,
                target_before=before_target, contribution_before=None, owed_before=None,
                details={"from_street": self.current_street, "to_street": target},
            )
        pending = sorted(self.pending_responders & self.eligible_players)
        if len(self.live_players) > 1 and (pending or not self.street_closed):
            self.transition_blocked = True
            self.state_uncertain = True
            return self._reject(
                source_event, RuleReason.ILLEGAL_STREET_TRANSITION_WITH_PENDING_RESPONDERS,
                target_before=before_target, contribution_before=None, owed_before=None,
                details={"from_street": self.current_street, "to_street": target, "pending": pending},
            )
        self.current_street = target
        self._set_phase(HandPhase(target.upper()))
        self.current_target = 0
        self.current_aggressor = None
        self.last_full_raise_increment = self.minimum_bet
        self.current_order = self._order_for(target)
        self.order_authoritative = bool(self.config.order_authoritative_by_street.get(target, False))
        self.pending_responders = set(self.eligible_players)
        self.last_actor = None
        self.street_closed = not bool(self.pending_responders)
        self.transition_blocked = False
        for player in self.players.values():
            player.street_contribution = 0
            player.last_action_target = None
            player.reopen_threshold = None
            player.acted_since_last_full_raise = False
        return None

    def apply(self, event: RuleEvent) -> EventRulesResult:
        if event.action in FORCED_ACTIONS:
            return self.apply_forced(event)
        if event.event_id in self.seen_event_ids:
            return self._snapshot_result(
                event, status=RulesStatus.LEGAL, reason=RuleReason.DUPLICATE_EVENT_IGNORED,
                target_before=self.current_target, contribution_before=None, owed_before=None,
                details={"idempotent": True},
            )
        if self.transition_blocked and event.street != self.current_street:
            return self._reject(
                event, RuleReason.UNRESOLVED_RULE_STATE, status=RulesStatus.UNRESOLVED,
                target_before=self.current_target, contribution_before=None, owed_before=None,
                details={"missing_prerequisite": "previous street transition was illegal"},
            )
        if event.street != self.current_street and event.action not in {RuleAction.RETURN, RuleAction.SHOWDOWN, RuleAction.HAND_END}:
            transition = self.transition_street(event.street, source_event=event)
            if transition is not None:
                return transition
        target_before = self.current_target
        actor = str(event.actor or "")
        player = self.players.get(actor)
        contribution_before = None if player is None else player.street_contribution
        owed_before = None if player is None else self.owed(actor)
        if event.action is RuleAction.RETURN:
            return self._apply_return(event, target_before)
        if event.action in {RuleAction.SHOWDOWN, RuleAction.HAND_END}:
            return self._apply_terminal(event, target_before)
        if self.hand_closed:
            return self._reject(
                event, RuleReason.ILLEGAL_ACTION_AFTER_HAND_CLOSED,
                target_before=target_before, contribution_before=contribution_before, owed_before=owed_before,
            )
        if not actor or player is None:
            return self._reject(
                event, RuleReason.UNRESOLVED_ACTOR, status=RulesStatus.UNRESOLVED,
                target_before=target_before, contribution_before=contribution_before, owed_before=owed_before,
            )
        if player.folded:
            return self._reject(
                event, RuleReason.ILLEGAL_ACTION_AFTER_FOLD,
                target_before=target_before, contribution_before=contribution_before, owed_before=owed_before,
            )
        if player.all_in:
            return self._reject(
                event, RuleReason.ILLEGAL_ACTION_AFTER_ALL_IN,
                target_before=target_before, contribution_before=contribution_before, owed_before=owed_before,
            )
        automatic_sitout = bool(
            player.sitting_out
            and bool(event.source.get("automatic"))
            and event.action in {RuleAction.FOLD, RuleAction.CHECK}
        )
        if player.sitting_out and not automatic_sitout:
            return self._reject(
                event,
                RuleReason.UNRESOLVED_RULE_STATE,
                status=RulesStatus.UNRESOLVED,
                target_before=target_before,
                contribution_before=contribution_before,
                owed_before=owed_before,
                details={
                    "seat_state": "SITOUT",
                    "ordinary_voluntary_response_allowed": False,
                },
            )
        if self.phase is HandPhase.INIT:
            self._set_phase(HandPhase.PREFLOP)
        expected = self._expected_actor()
        order_gap = bool(
            not automatic_sitout
            and
            self.order_authoritative and expected is not None and expected != actor
        )
        if order_gap:
            self.state_uncertain = True
            return self._reject(
                event,
                RuleReason.UNRESOLVED_ORDER_GAP,
                status=RulesStatus.UNRESOLVED,
                target_before=target_before,
                contribution_before=contribution_before,
                owed_before=owed_before,
                reopened_before=self._raise_reopened(actor),
                details={
                    "expected_actor": expected,
                    "observed_actor": actor,
                    "state_advanced_from_authoritative_event": False,
                },
            )
        reopened = self._raise_reopened(actor)
        validation = self._validate_action(event, player, owed_before or 0, reopened)
        if validation is not None:
            status, reason, details = validation
            if status is RulesStatus.UNRESOLVED and reason is RuleReason.UNRESOLVED_STACK:
                structural_reason = self._apply_legal_action(event, player, owed_before or 0)
                self.seen_event_ids.add(event.event_id)
                self.state_uncertain = True
                details = {
                    **details,
                    "structural_legality": RulesStatus.LEGAL.value,
                    "structural_reason_code": structural_reason.value,
                    "numeric_stack_cap_legality": RulesStatus.UNRESOLVED.value,
                    "state_advanced_from_authoritative_event": True,
                }
                if order_gap:
                    details.update({
                        "actor_order_legality": RulesStatus.UNRESOLVED.value,
                        "expected_actor": expected,
                        "observed_actor": actor,
                    })
                return self._snapshot_result(
                    event,
                    status=RulesStatus.UNRESOLVED,
                    reason=reason,
                    target_before=target_before,
                    contribution_before=contribution_before,
                    owed_before=owed_before,
                    reopened_before=reopened,
                    details=details,
                )
            return self._reject(
                event, reason, status=status, target_before=target_before,
                contribution_before=contribution_before, owed_before=owed_before,
                reopened_before=reopened, details=details,
            )
        reason = self._apply_legal_action(event, player, owed_before or 0)
        self.seen_event_ids.add(event.event_id)
        return self._snapshot_result(
            event, status=RulesStatus.LEGAL, reason=reason,
            target_before=target_before, contribution_before=contribution_before,
            owed_before=owed_before, reopened_before=reopened,
            details=self._legality_dimensions(event, player),
        )

    def _effective_stack(
        self, event: RuleEvent, player: PlayerRulesState
    ) -> tuple[int | None, str]:
        tracked = player.remaining_stack
        event_stack = _safe_int(event.authoritative_stack_before)
        if tracked is not None:
            return tracked, "tracked_remaining_stack"
        if event_stack is not None:
            return event_stack, "authoritative_event_stack_before"
        return None, "unknown"

    def _stack_cap_validation(
        self,
        event: RuleEvent,
        player: PlayerRulesState,
        *,
        committed: int,
    ) -> tuple[RulesStatus, RuleReason, dict[str, Any]] | None:
        stack, source = self._effective_stack(event, player)
        details = {
            "stack_evidence_source": source,
            "player_increment": committed,
        }
        if stack is None:
            return RulesStatus.UNRESOLVED, RuleReason.UNRESOLVED_STACK, details
        details["remaining_stack"] = stack
        if event.action in ALL_IN_ACTIONS and committed != stack:
            return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_ALL_IN_AMOUNT_MISMATCH, details
        if committed > stack:
            return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_AMOUNT_EXCEEDS_STACK, details
        return None

    def _legality_dimensions(
        self, event: RuleEvent, player: PlayerRulesState
    ) -> dict[str, Any]:
        if event.action not in STACK_CAP_ACTIONS:
            return {
                "structural_legality": RulesStatus.LEGAL.value,
                "numeric_stack_cap_legality": "NOT_REQUIRED",
            }
        return {
            "structural_legality": RulesStatus.LEGAL.value,
            "numeric_stack_cap_legality": RulesStatus.LEGAL.value,
            "stack_evidence_source": self._effective_stack(event, player)[1],
        }

    def _validate_action(
        self, event: RuleEvent, player: PlayerRulesState, owed: int, reopened: bool
    ) -> tuple[RulesStatus, RuleReason, dict[str, Any]] | None:
        action = event.action
        amount = _safe_int(event.amount)
        if action is RuleAction.CHECK and owed > 0:
            return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_CHECK_FACING_BET, {}
        if action in {RuleAction.CALL, RuleAction.CALL_ALL_IN}:
            if owed <= 0:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_CALL_NOTHING_TO_CALL, {}
            if amount is None:
                return RulesStatus.UNRESOLVED, RuleReason.UNRESOLVED_AMOUNT, {}
            if amount > owed:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_CALL_AMOUNT, {"expected": owed}
            if amount < owed:
                if action is not RuleAction.CALL_ALL_IN:
                    return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_CALL_AMOUNT, {"expected": owed}
            cap = self._stack_cap_validation(event, player, committed=amount)
            if cap is not None:
                return cap
        if action in {RuleAction.BET, RuleAction.BET_ALL_IN}:
            if self.current_target != 0:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_BET_FACING_BET, {}
            if amount is None or amount <= 0:
                return RulesStatus.UNRESOLVED, RuleReason.UNRESOLVED_AMOUNT, {}
            if amount < self.minimum_bet:
                if action is not RuleAction.BET_ALL_IN:
                    return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_BET_BELOW_MINIMUM, {}
            cap = self._stack_cap_validation(event, player, committed=amount)
            if cap is not None:
                return cap
        if action in {RuleAction.RAISE_TO, RuleAction.RAISE_TO_ALL_IN}:
            new_target = _safe_int(event.target)
            if self.current_target <= 0:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_RAISE_WITHOUT_BET, {}
            if not reopened:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_RAISE_NOT_REOPENED, {}
            if new_target is None:
                return RulesStatus.UNRESOLVED, RuleReason.UNRESOLVED_AMOUNT, {}
            if new_target <= self.current_target:
                return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_RAISE_NOT_ABOVE_TARGET, {}
            actor_increment = new_target - player.street_contribution
            raise_increment = new_target - self.current_target
            if raise_increment < self.last_full_raise_increment:
                if action is not RuleAction.RAISE_TO_ALL_IN:
                    return RulesStatus.ILLEGAL, RuleReason.ILLEGAL_RAISE_BELOW_MINIMUM, {}
            cap = self._stack_cap_validation(event, player, committed=actor_increment)
            if cap is not None:
                return cap
        return None

    def _apply_legal_action(
        self, event: RuleEvent, player: PlayerRulesState, owed: int
    ) -> RuleReason:
        action = event.action
        old_target = self.current_target
        amount = _safe_int(event.amount) or 0
        reason = RuleReason.LEGAL_FOLD
        if action is RuleAction.FOLD:
            player.folded = True
            self.pending_responders.discard(player.actor)
            reason = RuleReason.LEGAL_FOLD
        elif action is RuleAction.CHECK:
            self.pending_responders.discard(player.actor)
            reason = RuleReason.LEGAL_CHECK
        elif action in {RuleAction.CALL, RuleAction.CALL_ALL_IN}:
            self._commit(player, amount)
            self.pending_responders.discard(player.actor)
            reason = RuleReason.LEGAL_SHORT_ALL_IN_CALL if amount < owed else RuleReason.LEGAL_CALL
        elif action in {RuleAction.BET, RuleAction.BET_ALL_IN}:
            self._commit(player, amount)
            self.current_target = player.street_contribution
            self.current_aggressor = player.actor
            if amount >= self.minimum_bet:
                self.last_full_raise_increment = amount
                for state in self.players.values():
                    state.acted_since_last_full_raise = False
            self.pending_responders = {
                actor for actor in self.eligible_players if actor != player.actor and self.owed(actor) > 0
            }
            reason = RuleReason.LEGAL_ALL_IN_BET if action is RuleAction.BET_ALL_IN else RuleReason.LEGAL_BET
        elif action in {RuleAction.RAISE_TO, RuleAction.RAISE_TO_ALL_IN}:
            new_target = int(event.target or 0)
            actor_increment = new_target - player.street_contribution
            raise_increment = new_target - old_target
            self._commit(player, actor_increment)
            self.current_target = new_target
            self.current_aggressor = player.actor
            full = raise_increment >= self.last_full_raise_increment
            if full:
                self.last_full_raise_increment = raise_increment
                for state in self.players.values():
                    state.acted_since_last_full_raise = False
                reason = RuleReason.LEGAL_FULL_RAISE
            else:
                reason = RuleReason.LEGAL_SHORT_ALL_IN_RAISE
            self.pending_responders = {
                actor for actor in self.eligible_players if actor != player.actor and self.owed(actor) > 0
            }
        player.last_action_target = self.current_target
        player.reopen_threshold = self.last_full_raise_increment
        player.acted_since_last_full_raise = True
        if action in ALL_IN_ACTIONS:
            player.all_in = True
            self.pending_responders.discard(player.actor)
        self.last_actor = player.actor
        if len(self.live_players) == 1:
            self.hand_closed = True
            self.won_by_folds = True
            self._set_phase(HandPhase.HAND_END)
            self.pending_responders.clear()
            self.street_closed = True
        else:
            self.pending_responders &= self.eligible_players
            self.street_closed = not self.pending_responders and all(
                state.folded or state.all_in or state.sitting_out or self.owed(actor) == 0
                for actor, state in self.players.items()
            )
        return reason

    def _commit(self, player: PlayerRulesState, amount: int) -> None:
        player.street_contribution += amount
        player.total_contribution += amount
        if player.remaining_stack is not None:
            player.remaining_stack -= amount
            if player.remaining_stack == 0:
                player.all_in = True
                self.pending_responders.discard(player.actor)

    def _apply_return(self, event: RuleEvent, target_before: int) -> EventRulesResult:
        actor = str(event.actor or "")
        player = self.players.get(actor)
        contribution_before = None if player is None else player.street_contribution
        if not actor or player is None:
            return self._reject(
                event, RuleReason.UNRESOLVED_ACTOR, status=RulesStatus.UNRESOLVED,
                target_before=target_before, contribution_before=contribution_before, owed_before=None,
            )
        amount = _safe_int(event.amount)
        if amount is None:
            return self._reject(
                event, RuleReason.UNRESOLVED_AMOUNT, status=RulesStatus.UNRESOLVED,
                target_before=target_before, contribution_before=contribution_before, owed_before=None,
            )
        max_other = max(
            (state.street_contribution for name, state in self.players.items() if name != actor),
            default=0,
        )
        unmatched = max(0, player.street_contribution - max_other)
        if unmatched <= 0:
            return self._reject(
                event, RuleReason.ILLEGAL_RETURN_WITHOUT_UNMATCHED,
                target_before=target_before, contribution_before=contribution_before, owed_before=None,
            )
        if amount > unmatched:
            return self._reject(
                event, RuleReason.ILLEGAL_RETURN_EXCEEDS_UNMATCHED,
                target_before=target_before, contribution_before=contribution_before, owed_before=None,
                details={"unmatched": unmatched},
            )
        if amount < unmatched:
            return self._reject(
                event, RuleReason.ILLEGAL_RETURN_AMOUNT_MISMATCH,
                target_before=target_before, contribution_before=contribution_before, owed_before=None,
                details={"unmatched": unmatched},
            )
        player.street_contribution -= amount
        player.total_contribution -= amount
        if player.remaining_stack is not None:
            player.remaining_stack += amount
        self.current_target = max(state.street_contribution for state in self.players.values())
        self.seen_event_ids.add(event.event_id)
        return self._snapshot_result(
            event, status=RulesStatus.LEGAL, reason=RuleReason.LEGAL_UNCALLED_RETURN,
            target_before=target_before, contribution_before=contribution_before, owed_before=None,
            details={"unmatched": unmatched},
        )

    def _apply_terminal(self, event: RuleEvent, target_before: int) -> EventRulesResult:
        if event.action is RuleAction.SHOWDOWN:
            if len(self.live_players) < 2:
                return self._reject(
                    event, RuleReason.ILLEGAL_SHOWDOWN_STATE,
                    target_before=target_before, contribution_before=None, owed_before=None,
                )
            if self.current_street != "river" and not all(
                state.all_in or state.folded for state in self.players.values()
            ):
                return self._reject(
                    event, RuleReason.UNRESOLVED_SHOWDOWN_STATE, status=RulesStatus.UNRESOLVED,
                    target_before=target_before, contribution_before=None, owed_before=None,
                )
            reason = RuleReason.LEGAL_SHOWDOWN_STATE
            self._set_phase(HandPhase.SHOWDOWN)
        else:
            reason = RuleReason.HAND_WON_BY_FOLDS if self.won_by_folds else RuleReason.LEGAL_SHOWDOWN_STATE
            self._set_phase(HandPhase.HAND_END)
        self.hand_closed = True
        self.pending_responders.clear()
        self.street_closed = True
        self.seen_event_ids.add(event.event_id)
        return self._snapshot_result(
            event, status=RulesStatus.LEGAL, reason=reason,
            target_before=target_before, contribution_before=None, owed_before=None,
        )

    def _pot_projection(self) -> list[dict[str, Any]]:
        """Expose the existing ContributionLedger's main/side-pot projection."""

        ledger = ContributionLedger(self.players)
        for actor, state in self.players.items():
            # The ledger already owns the layer/cap algorithm.  Rules only
            # supplies its validated total contribution snapshot.
            ledger.entries[actor].street_contributions["preflop"] = max(
                0, int(state.total_contribution)
            )
        ineligible = {
            actor
            for actor, state in self.players.items()
            if state.folded
        }
        raw_pots = ledger.pot_slices(folded_players=ineligible)
        previous = 0
        pots: list[dict[str, Any]] = []
        for index, row in enumerate(raw_pots):
            cap = int(row.get("cap") or 0)
            pots.append(
                {
                    "pot_index": index,
                    "pot_type": "MAIN_POT" if index == 0 else f"SIDE_POT_{index}",
                    "amount": int(row.get("amount") or 0),
                    "lower_cap_exclusive": previous,
                    "upper_cap_inclusive": cap,
                    "contributors": list(row.get("contributors") or []),
                    "eligible_winners": list(row.get("eligible_players") or []),
                }
            )
            previous = cap
        return pots

    def _state_invariants(self, pots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        max_contribution = max(
            (state.street_contribution for state in self.players.values()),
            default=0,
        )
        checks: list[tuple[str, bool, dict[str, Any]]] = [
            (
                "remaining_stack_non_negative",
                all(
                    state.remaining_stack is None or state.remaining_stack >= 0
                    for state in self.players.values()
                ),
                {},
            ),
            (
                "contributions_non_negative",
                all(
                    state.street_contribution >= 0 and state.total_contribution >= 0
                    for state in self.players.values()
                ),
                {},
            ),
            (
                "street_contribution_not_above_hand_contribution",
                all(
                    state.street_contribution <= state.total_contribution
                    for state in self.players.values()
                ),
                {},
            ),
            (
                "current_bet_matches_max_legal_contribution",
                self.current_target == max_contribution,
                {"current_target": self.current_target, "max_contribution": max_contribution},
            ),
            (
                "pending_responders_are_action_eligible",
                self.pending_responders <= self.eligible_players,
                {
                    "pending_responders": sorted(self.pending_responders),
                    "eligible_players": sorted(self.eligible_players),
                },
            ),
            (
                "closed_round_has_no_pending_responder",
                not self.street_closed or not (self.pending_responders & self.eligible_players),
                {"street_closed": self.street_closed},
            ),
            (
                "pot_layers_have_eligible_winner",
                all(bool(row.get("eligible_winners")) for row in pots),
                {},
            ),
            (
                "pot_projection_preserves_contributions",
                sum(int(row.get("amount") or 0) for row in pots)
                == sum(state.total_contribution for state in self.players.values()),
                {},
            ),
        ]
        return [
            {"name": name, "passed": bool(passed), "details": details}
            for name, passed, details in checks
        ]

    def final_report(self) -> dict[str, Any]:
        legal = sum(row.status is RulesStatus.LEGAL for row in self.results)
        illegal = sum(row.status is RulesStatus.ILLEGAL for row in self.results)
        unresolved = sum(row.status is RulesStatus.UNRESOLVED for row in self.results)
        pots = self._pot_projection()
        invariants = self._state_invariants(pots)
        failed_invariants = [row for row in invariants if not row["passed"]]
        if illegal or failed_invariants:
            status = HandRulesStatus.CONTRADICTED
        elif unresolved or self.state_uncertain:
            status = HandRulesStatus.UNRESOLVED
        else:
            status = HandRulesStatus.VALID
        expected_actor = self._expected_actor()
        player_rows: dict[str, dict[str, Any]] = {}
        for name, player in sorted(self.players.items()):
            public = player.public()
            action_owed = name in self.pending_responders and name in self.eligible_players
            public.update(
                {
                    "action_owed": action_owed,
                    "amount_to_call": self.owed(name) if action_owed else 0,
                    "reopening_eligible": (
                        self._raise_reopened(name) if name in self.eligible_players else False
                    ),
                    "showdown_eligible": (
                        not player.folded
                    ),
                }
            )
            player_rows[name] = public
        return {
            "schema_version": "shadow-nlhe-rules.v1",
            "hand_epoch": self.config.epoch_id,
            "hand_rules_status": status.value,
            "count_legal_events": legal,
            "count_illegal_events": illegal,
            "count_unresolved_events": unresolved,
            "violations": list(self.violations),
            "first_violation": self.violations[0] if self.violations else None,
            "state_invariants_status": (
                "INVARIANTS_VALID" if not failed_invariants else "INVARIANTS_CONTRADICTED"
            ),
            "state_invariants": invariants,
            "failed_state_invariants": failed_invariants,
            "events": [row.public() for row in self.results],
            "final_shadow_state": {
                "current_street": self.current_street,
                "phase": self.phase.value,
                "phase_history": list(self.phase_history),
                "current_target": self.current_target,
                "minimum_legal_full_raise_to": (
                    self.current_target + self.last_full_raise_increment
                ),
                "last_full_raise_increment": self.last_full_raise_increment,
                "current_aggressor": self.current_aggressor,
                "expected_actor": expected_actor,
                "live_non_all_in_players": sorted(self.eligible_players),
                "live_non_all_in_player_count": len(self.eligible_players),
                "pending_responders": sorted(self.pending_responders),
                "street_closed": self.street_closed,
                "hand_closed": self.hand_closed,
                "winner_without_showdown_proven": self.won_by_folds,
                "players": player_rows,
            },
            "side_pot_readiness": "SIDE_POT_READY",
            "pot_projection": pots,
            "total_pot_projected": sum(int(row["amount"]) for row in pots),
        }


__all__ = ["RulesConfig", "ShadowNLHERulesEngine"]

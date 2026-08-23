"""Depth-independent betting grammar and contribution accounting.

There is one raise primitive.  A legal full raise reopens the response cycle;
there is no N-bet table and no maximum depth.  Actual limits come from stacks,
minimum-raise rules, folded/all-in state and round closure.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .models import (
    ALL_IN_TYPES,
    ActionValidation,
    SemanticType,
    ValidationStatus,
)


BETTING_STREETS = ("preflop", "flop", "turn", "river")


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class PlayerState:
    name: str
    live: bool = True
    folded: bool = False
    all_in: bool = False
    can_act: bool = True
    has_pending_response: bool = True
    street_contribution: int = 0
    total_hand_contribution: int = 0
    stack_remaining: int | None = None

    def public(self) -> dict[str, Any]:
        return {
            "live": bool(self.live),
            "folded": bool(self.folded),
            "all_in": bool(self.all_in),
            "can_act": bool(self.can_act),
            "has_pending_response": bool(self.has_pending_response),
            "street_contribution": int(self.street_contribution),
            "total_hand_contribution": int(self.total_hand_contribution),
            "stack_remaining": self.stack_remaining,
        }


@dataclass
class LedgerEntry:
    actor: str
    ante: int = 0
    small_blind: int = 0
    big_blind: int = 0
    street_contributions: dict[str, int] = field(
        default_factory=lambda: {street: 0 for street in BETTING_STREETS}
    )
    all_in_amount: int | None = None
    returned_amount: int = 0

    @property
    def total_hand_contribution(self) -> int:
        # Blinds are already included in the preflop street contribution.
        return int(self.ante + sum(self.street_contributions.values()))

    @property
    def net_contribution(self) -> int:
        return max(0, int(self.total_hand_contribution - self.returned_amount))

    def public(self) -> dict[str, Any]:
        return {
            "ante": int(self.ante),
            "small_blind": int(self.small_blind),
            "big_blind": int(self.big_blind),
            "preflop_contribution": int(self.street_contributions["preflop"]),
            "flop_contribution": int(self.street_contributions["flop"]),
            "turn_contribution": int(self.street_contributions["turn"]),
            "river_contribution": int(self.street_contributions["river"]),
            "all_in_amount": self.all_in_amount,
            "returned_amount": int(self.returned_amount),
            "total_hand_contribution": int(self.total_hand_contribution),
            "net_contribution": int(self.net_contribution),
        }


class ContributionLedger:
    """Shadow-only chip ledger; it never edits a canonical amount."""

    def __init__(self, players: Iterable[str] = ()) -> None:
        self.entries: dict[str, LedgerEntry] = {}
        self.payouts: dict[str, list[dict[str, Any]]] = {"main": []}
        for player in players:
            self.ensure_player(str(player))

    def ensure_player(self, actor: str) -> LedgerEntry:
        name = str(actor or "").strip()
        if not name:
            raise ValueError("ledger actor must not be blank")
        return self.entries.setdefault(name, LedgerEntry(actor=name))

    def record_forced(self, semantic_type: SemanticType, actor: str, amount: int) -> None:
        value = max(0, int(amount))
        entry = self.ensure_player(actor)
        if semantic_type is SemanticType.ANTE:
            entry.ante += value
        elif semantic_type is SemanticType.SMALL_BLIND:
            entry.small_blind += value
            entry.street_contributions["preflop"] += value
        elif semantic_type is SemanticType.BIG_BLIND:
            entry.big_blind += value
            entry.street_contributions["preflop"] += value
        else:
            raise ValueError(f"not a forced bet: {semantic_type.value}")

    def record_action(
        self,
        *,
        actor: str,
        street: str,
        contribution_before: int,
        contribution_after: int,
        all_in: bool = False,
    ) -> None:
        entry = self.ensure_player(actor)
        street_key = str(street).lower()
        if street_key not in entry.street_contributions:
            raise ValueError(f"unsupported betting street: {street}")
        delta = max(0, int(contribution_after) - int(contribution_before))
        entry.street_contributions[street_key] += delta
        if all_in:
            entry.all_in_amount = int(entry.total_hand_contribution)

    def unmatched_amount(self, actor: str, street: str) -> int:
        actor_entry = self.ensure_player(actor)
        actor_value = int(actor_entry.street_contributions[str(street)])
        other_values = [
            int(entry.street_contributions[str(street)])
            for name, entry in self.entries.items()
            if name != actor
        ]
        return max(0, actor_value - max(other_values or [0]))

    def validate_return(self, actor: str, amount: int, street: str) -> dict[str, Any]:
        expected = self.unmatched_amount(actor, street)
        observed = max(0, int(amount))
        return {
            "supported": bool(observed == expected),
            "observed": observed,
            "expected_unmatched": int(expected),
            "suspicious_numeric_set": [
                int(self.ensure_player(actor).street_contributions[str(street)]),
                max(
                    [
                        int(entry.street_contributions[str(street)])
                        for name, entry in self.entries.items()
                        if name != actor
                    ]
                    or [0]
                ),
                observed,
            ],
        }

    def record_return(self, actor: str, amount: int) -> None:
        entry = self.ensure_player(actor)
        entry.returned_amount += max(0, int(amount))

    def record_payout(
        self,
        *,
        actor: str,
        amount: int,
        pot: str = "main",
        event_ref: Any = None,
    ) -> None:
        pot_key = str(pot or "main").lower()
        self.payouts.setdefault(pot_key, []).append(
            {"actor": str(actor), "amount": max(0, int(amount)), "event_ref": event_ref}
        )

    @property
    def total_pot(self) -> int:
        return int(sum(entry.net_contribution for entry in self.entries.values()))

    def payout_total(self, pot: str | None = None) -> int:
        if pot is None:
            rows = [row for values in self.payouts.values() for row in values]
        else:
            rows = list(self.payouts.get(str(pot).lower(), []))
        return int(sum(int(row["amount"]) for row in rows))

    def pot_slices(self, *, folded_players: Iterable[str] = ()) -> list[dict[str, Any]]:
        folded = {str(player) for player in folded_players}
        contributions = {
            actor: entry.net_contribution
            for actor, entry in self.entries.items()
            if entry.net_contribution > 0
        }
        levels = sorted(set(contributions.values()))
        previous = 0
        raw_layers: list[dict[str, Any]] = []
        for level in levels:
            contributors = sorted(
                actor for actor, value in contributions.items() if value >= level
            )
            amount = int((level - previous) * len(contributors))
            if amount <= 0:
                previous = level
                continue
            eligible = [actor for actor in contributors if actor not in folded]
            raw_layers.append(
                {
                    "cap": int(level),
                    "amount": amount,
                    "contributors": contributors,
                    "eligible_players": eligible,
                }
            )
            previous = level
        merged_layers: list[dict[str, Any]] = []
        for layer in raw_layers:
            eligible = tuple(layer.get("eligible_players") or [])
            if (
                merged_layers
                and tuple(merged_layers[-1].get("eligible_players") or [])
                == eligible
            ):
                merged_layers[-1]["amount"] = int(
                    merged_layers[-1]["amount"] + layer["amount"]
                )
                merged_layers[-1]["cap"] = int(layer["cap"])
                merged_layers[-1]["contributors"] = sorted(
                    set(merged_layers[-1].get("contributors") or [])
                    | set(layer.get("contributors") or [])
                )
            else:
                merged_layers.append(dict(layer))
        pots: list[dict[str, Any]] = []
        for index, layer in enumerate(merged_layers):
            pot_id = "main" if index == 0 else f"side_{index}"
            pots.append(
                {
                    **layer,
                    "pot_id": pot_id,
                    "payouts": list(self.payouts.get(pot_id, [])),
                }
            )
        return pots

    def public(self, *, folded_players: Iterable[str] = ()) -> dict[str, Any]:
        payout_total = self.payout_total()
        return {
            "players": {
                actor: entry.public() for actor, entry in sorted(self.entries.items())
            },
            "total_pot": int(self.total_pot),
            "payout_total": int(payout_total),
            "payouts": {key: list(value) for key, value in sorted(self.payouts.items())},
            "pots": self.pot_slices(folded_players=folded_players),
            "payout_matches_contributions": bool(
                payout_total == 0 or payout_total == self.total_pot
            ),
        }


class BettingRound:
    """Generic recursive response engine for every betting street."""

    def __init__(
        self,
        players: Sequence[str],
        *,
        street: str = "preflop",
        stacks: Mapping[str, int | None] | None = None,
        action_order: Sequence[str] | None = None,
        first_actor: str | None = None,
        enforce_action_order: bool = True,
        minimum_open_size: int = 0,
    ) -> None:
        names = tuple(dict.fromkeys(str(player) for player in players if str(player).strip()))
        if len(names) < 2:
            raise ValueError("betting round requires at least two players")
        stack_map = dict(stacks or {})
        self.players: dict[str, PlayerState] = {
            name: PlayerState(name=name, stack_remaining=_safe_int(stack_map.get(name)))
            for name in names
        }
        ordered = tuple(
            name
            for name in (action_order or names)
            if name in self.players
        )
        self.action_order = tuple(dict.fromkeys(ordered + names))
        self.first_actor = (
            str(first_actor)
            if first_actor is not None and str(first_actor) in self.action_order
            else (self.action_order[0] if self.action_order else None)
        )
        self.enforce_action_order = bool(enforce_action_order)
        self.street = str(street).lower()
        if self.street not in BETTING_STREETS:
            raise ValueError(f"unsupported betting street: {street}")
        self.minimum_open_size = max(0, int(minimum_open_size))
        self.current_target = 0
        self.current_aggressor: str | None = None
        self.last_full_raise_size: int | None = None
        self.pending_responders: set[str] = set(names)
        self.reopen_blocked: set[str] = set()
        self.acted_since_full_raise: set[str] = set()
        self.aggression_depth = 0
        self.closed = False
        self.all_in_lock = False
        self.hand_result = False
        self._last_actor: str | None = None
        self._first_action_seen = False
        # Stage 2 observability is opt-in so ordinary Rules/ledger consumers
        # keep the same public state.  When enabled by PRIMARY reconstruction,
        # every action records the Expected Actor derived from this exact
        # BettingRound before and after the transition.  No second order model
        # is constructed for the trace.
        self._expected_actor_trace_enabled = False
        self._expected_actor_seat_by_actor: dict[str, int] = {}
        self._expected_actor_trace: list[dict[str, Any]] = []

    @property
    def live_players(self) -> set[str]:
        return {name for name, player in self.players.items() if player.live}

    @property
    def eligible_players(self) -> set[str]:
        return {
            name
            for name, player in self.players.items()
            if player.live and player.can_act and not player.folded and not player.all_in
        }

    def actor_can_act(self, actor: str | None) -> bool | None:
        if not actor or actor not in self.players:
            return None
        return bool(self.players[actor].can_act and self.players[actor].live)

    def enable_expected_actor_trace(
        self,
        *,
        seat_by_actor: Mapping[str, int] | None = None,
        reset: bool = True,
    ) -> None:
        """Expose same-pass actor decisions without creating parallel state."""

        self._expected_actor_trace_enabled = True
        self._expected_actor_seat_by_actor = {
            str(actor): int(seat)
            for actor, raw_seat in dict(seat_by_actor or {}).items()
            if (seat := _safe_int(raw_seat)) is not None
        }
        if reset:
            self._expected_actor_trace = []

    def expected_actor_snapshot(self) -> dict[str, Any]:
        """Return the actor/order view of the current authoritative state."""

        eligible = set(self.eligible_players)
        raw_pending = set(self.pending_responders)
        pending = raw_pending & eligible
        unbound_pending = raw_pending - pending
        ordered_pending = [
            actor for actor in self.action_order if actor in pending
        ]
        ordered_pending.extend(sorted(pending - set(ordered_pending)))
        actor = self.next_actor()
        actor_player = self.players.get(str(actor)) if actor is not None else None
        amount_to_call = (
            max(0, int(self.current_target - actor_player.street_contribution))
            if actor_player is not None
            else None
        )
        if actor is not None:
            reason = (
                "NEXT_PENDING_RESPONDER_FACING_TARGET"
                if int(amount_to_call or 0) > 0
                else "NEXT_PENDING_RESPONDER_OWES_ACTION"
            )
        elif raw_pending:
            reason = "PENDING_ORDER_NOT_AUTHORITATIVE"
        elif self.all_in_lock:
            reason = "NO_ELIGIBLE_RESPONDER_ALL_IN_LOCK"
        elif self.closed:
            reason = "NO_PENDING_RESPONDERS_ROUND_CLOSED"
        else:
            reason = "NO_PENDING_RESPONDERS"
        return {
            "street": self.street,
            "expected_actor": actor,
            "expected_actor_seat": (
                self._expected_actor_seat_by_actor.get(str(actor))
                if actor is not None
                else None
            ),
            "expected_actor_known": bool(actor is not None),
            "expected_actor_reason": reason,
            "actor_order_authority": "BettingRound.next_actor/current_reconstruction_state",
            "actor_order_authoritative": bool(
                actor is not None or not raw_pending
            ),
            "pending_responders": ordered_pending,
            "unbound_pending_responders": sorted(unbound_pending),
            "active_players": [
                name for name in self.action_order if name in self.live_players
            ],
            "eligible_players": [
                name for name in self.action_order if name in eligible
            ],
            "folded_players": sorted(
                name for name, player in self.players.items() if player.folded
            ),
            "all_in_players": sorted(
                name for name, player in self.players.items() if player.all_in
            ),
            "action_order": list(self.action_order),
            "first_actor": self.first_actor,
            "last_actor": self._last_actor,
            "current_target": int(self.current_target),
            "current_aggressor": self.current_aggressor,
            "last_full_raise_size": self.last_full_raise_size,
            "reopen_blocked": sorted(self.reopen_blocked),
            "acted_since_full_raise": sorted(self.acted_since_full_raise),
            "aggression_depth": int(self.aggression_depth),
            "contributions": {
                name: int(player.street_contribution)
                for name, player in self.players.items()
            },
            "players": {
                name: player.public() for name, player in self.players.items()
            },
            "amount_to_call": amount_to_call,
            "closed": bool(self.closed),
            "all_in_lock": bool(self.all_in_lock),
            "hand_result": bool(self.hand_result),
            "first_action_seen": bool(self._first_action_seen),
            "closure_consistent": bool(
                (not raw_pending and actor is None)
                or (bool(pending) and actor in pending and not self.closed)
            ),
        }

    def expected_actor_trace(self) -> list[dict[str, Any]]:
        return deepcopy(self._expected_actor_trace)

    def _record_expected_actor_transition(
        self,
        *,
        before: Mapping[str, Any],
        requested_semantic_type: SemanticType,
        actor: str | None,
        amount: int | None,
        result: ActionValidation,
    ) -> None:
        if not self._expected_actor_trace_enabled:
            return
        after = self.expected_actor_snapshot()
        expected_before = before.get("expected_actor")
        state_changed = any(
            before.get(key) != after.get(key)
            for key in (
                "pending_responders",
                "eligible_players",
                "folded_players",
                "all_in_players",
                "current_target",
                "current_aggressor",
                "last_full_raise_size",
                "reopen_blocked",
                "acted_since_full_raise",
                "aggression_depth",
                "contributions",
                "players",
                "closed",
                "all_in_lock",
                "hand_result",
                "last_actor",
                "first_action_seen",
            )
        )
        if result.status is ValidationStatus.CONTRADICTED:
            disposition = "CONTRADICTED"
        elif result.status is ValidationStatus.UNRESOLVED:
            disposition = (
                "UNRESOLVED_STATE_ADVANCED"
                if state_changed
                else "UNRESOLVED_STATE_UNCHANGED"
            )
        else:
            disposition = "ACCEPTED"
        self._expected_actor_trace.append(
            {
                "step_index": len(self._expected_actor_trace),
                "street": str(before.get("street") or self.street),
                "state_before": dict(before),
                "expected_actor_before_event": expected_before,
                "expected_actor_seat_before_event": before.get(
                    "expected_actor_seat"
                ),
                "why_actor_owes_action": before.get("expected_actor_reason"),
                "observed_action": {
                    "actor": actor,
                    "actor_seat": self._expected_actor_seat_by_actor.get(
                        str(actor)
                    )
                    if actor is not None
                    else None,
                    "semantic_action": requested_semantic_type.value,
                    "amount": _safe_int(amount),
                },
                "resolved_action": {
                    "actor": actor,
                    "semantic_action": result.resolved_semantic_type.value,
                    "amount": result.amount,
                },
                "action_disposition": disposition,
                "validation_status": result.status.value,
                "actor_conflict": bool(
                    expected_before is not None
                    and actor is not None
                    and str(actor) != str(expected_before)
                ),
                "contradictions": deepcopy(result.contradictions),
                "state_after": after,
                "pending_responders_after": list(
                    after.get("pending_responders") or []
                ),
                "expected_actor_after": after.get("expected_actor"),
                "expected_actor_seat_after": after.get(
                    "expected_actor_seat"
                ),
                "actor_order_authority": before.get("actor_order_authority"),
            }
        )

    def observe_forced_bet(
        self,
        semantic_type: SemanticType,
        actor: str,
        amount: int,
        *,
        level_amount: int | None = None,
    ) -> None:
        if actor not in self.players:
            return
        player = self.players[actor]
        value = max(0, int(amount))
        player.total_hand_contribution += value
        if player.stack_remaining is not None:
            player.stack_remaining = max(0, player.stack_remaining - value)
            if value > 0 and player.stack_remaining == 0:
                player.all_in = True
                player.can_act = False
                player.has_pending_response = False
                self.pending_responders.discard(player.name)
        if semantic_type is SemanticType.ANTE:
            return
        player.street_contribution += value
        self.current_target = max(self.current_target, player.street_contribution)
        if semantic_type is SemanticType.BIG_BLIND:
            nominal_level = max(0, int(level_amount or 0))
            full_blind_size = max(value, nominal_level)
            self.minimum_open_size = max(self.minimum_open_size, full_blind_size)
            self.current_target = max(self.current_target, full_blind_size)
            self.last_full_raise_size = max(
                int(self.last_full_raise_size or 0), max(1, full_blind_size)
            )

    def start_new_street(
        self,
        street: str,
        *,
        action_order: Sequence[str] | None = None,
        first_actor: str | None = None,
    ) -> None:
        target = str(street).lower()
        if target not in BETTING_STREETS:
            raise ValueError(f"unsupported betting street: {street}")
        self.street = target
        if action_order is not None:
            ordered = tuple(
                name for name in action_order if str(name) in self.players
            )
            self.action_order = tuple(
                dict.fromkeys(ordered + tuple(self.players.keys()))
            )
        self.first_actor = (
            str(first_actor)
            if first_actor is not None and str(first_actor) in self.action_order
            else (self.action_order[0] if self.action_order else None)
        )
        for player in self.players.values():
            player.street_contribution = 0
            player.has_pending_response = bool(player.live and player.can_act)
        self.current_target = 0
        self.current_aggressor = None
        self.last_full_raise_size = None
        self.pending_responders = set(self.eligible_players)
        self.reopen_blocked = set()
        self.acted_since_full_raise = set()
        self.aggression_depth = 0
        self.closed = False
        self.all_in_lock = False
        self.hand_result = False
        self._last_actor = None
        self._first_action_seen = False
        # If every live opponent but one is already all-in, no player can
        # initiate a meaningful response cycle on the new street.  The board
        # may run out immediately without manufacturing CHECK actions.
        if (
            len(self.live_players) > 1
            and len(self.eligible_players) <= 1
            and all(
                self.players[name].street_contribution >= self.current_target
                for name in self.eligible_players
            )
        ):
            self.pending_responders.clear()
            self.closed = True
            self.all_in_lock = True
            self._refresh_player_pending_flags()

    def apply(
        self,
        semantic_type: SemanticType,
        actor: str | None,
        amount: int | None = None,
    ) -> ActionValidation:
        expected_actor_before = self.expected_actor_snapshot()
        pending_before = tuple(sorted(self.pending_responders))
        result = ActionValidation(
            semantic_type=semantic_type,
            resolved_semantic_type=semantic_type,
            actor=actor,
            amount=_safe_int(amount),
            target_before=int(self.current_target),
            pending_before=pending_before,
            aggression_depth=int(self.aggression_depth),
        )

        def finalize() -> ActionValidation:
            finalized = self._finalize_result(result, actor)
            self._record_expected_actor_transition(
                before=expected_actor_before,
                requested_semantic_type=semantic_type,
                actor=actor,
                amount=amount,
                result=finalized,
            )
            return finalized

        if not actor or actor not in self.players:
            result.mark_unresolved(
                "actor_not_in_frozen_roster",
                "Betting action cannot be assigned outside the frozen authoritative roster.",
                actor=actor,
            )
            return finalize()

        player = self.players[actor]
        result.contribution_before = int(player.street_contribution)
        result.contribution_after = int(player.street_contribution)
        if self.closed:
            result.contradict(
                "action_after_betting_round_closed",
                "Betting action appeared after the round had closed.",
                street=self.street,
            )
            return finalize()
        if player.folded or not player.live:
            result.contradict(
                "action_from_folded_player",
                "A folded player cannot act later in the same hand.",
                actor=actor,
            )
            return finalize()
        if player.all_in or not player.can_act:
            result.contradict(
                "action_from_all_in_player",
                "An all-in player remains live for pots but cannot act again.",
                actor=actor,
            )
            return finalize()

        expected = self.next_actor()
        if (
            self.enforce_action_order
            and expected is not None
            and actor != expected
        ):
            result.contradict(
                "action_out_of_turn",
                "Actor is not the next player with a pending response.",
                expected_actor=expected,
                observed_actor=actor,
            )
            return finalize()
        if self.pending_responders and actor not in self.pending_responders:
            result.contradict(
                "actor_has_no_pending_response",
                "Actor has already answered the current response cycle.",
                pending=sorted(self.pending_responders),
            )
            return finalize()

        resolved = self._resolve_all_in_semantics(semantic_type, player, amount)
        result.resolved_semantic_type = resolved
        owed = max(0, int(self.current_target - player.street_contribution))
        value = _safe_int(amount)
        incremental = None
        if resolved in {SemanticType.CALL, SemanticType.CALL_ALL_IN}:
            incremental = value
        elif resolved in {SemanticType.BET, SemanticType.BET_ALL_IN}:
            incremental = value
        elif resolved in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}:
            incremental = (
                None if value is None else int(value - player.street_contribution)
            )
        if (
            incremental is not None
            and incremental > 0
            and player.stack_remaining is not None
            and incremental > player.stack_remaining
        ):
            result.contradict(
                "contribution_exceeds_available_stack",
                "Voluntary contribution cannot exceed the actor's remaining stack.",
                required_increment=incremental,
                stack_remaining=player.stack_remaining,
            )
            return finalize()

        # Semantic helpers may discover a contradiction or an unresolved
        # proof after they start applying an action.  Keep the authoritative
        # state transactional: only a fully supported action may commit.
        state_before = deepcopy(self.__dict__)

        if resolved is SemanticType.FOLD:
            player.folded = True
            player.live = False
            player.can_act = False
            self.pending_responders.discard(actor)
            result.evidence.append("fold_closes_pending_response")
        elif resolved is SemanticType.CHECK:
            if owed > 0:
                result.contradict(
                    "check_facing_bet",
                    "Check is illegal while chips are owed to the current target.",
                    owed=owed,
                    current_target=self.current_target,
                )
            else:
                self.pending_responders.discard(actor)
                result.evidence.append("check_available_nothing_owed")
        elif resolved in {SemanticType.CALL, SemanticType.CALL_ALL_IN}:
            self._apply_call(result, player, resolved, value, owed)
        elif resolved in {SemanticType.BET, SemanticType.BET_ALL_IN}:
            self._apply_bet(result, player, resolved, value)
        elif resolved in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}:
            self._apply_raise(result, player, resolved, value)
        else:
            result.mark_unresolved(
                "unsupported_betting_semantic",
                "Canonical all-in/action semantics could not be resolved safely.",
                semantic_type=semantic_type.value,
            )

        if result.status in {
            ValidationStatus.CONTRADICTED,
            ValidationStatus.UNRESOLVED,
        }:
            self.__dict__.clear()
            self.__dict__.update(state_before)
            return finalize()

        self.acted_since_full_raise.add(actor)
        self._last_actor = actor
        self._first_action_seen = True
        self._refresh_player_pending_flags()
        self._resolve_round_state()
        return finalize()

    def _resolve_all_in_semantics(
        self,
        semantic_type: SemanticType,
        player: PlayerState,
        amount: int | None,
    ) -> SemanticType:
        if semantic_type is not SemanticType.ALL_IN:
            return semantic_type
        value = _safe_int(amount)
        if self.current_target <= 0:
            return SemanticType.BET_ALL_IN
        if value is None:
            return SemanticType.CALL_ALL_IN
        owed = max(0, self.current_target - player.street_contribution)
        if value <= owed:
            return SemanticType.CALL_ALL_IN
        if value > self.current_target:
            return SemanticType.RAISE_TO_ALL_IN
        # Existing PokerDom all-in events may report the added amount.  If it
        # exactly reaches the target this is a call all-in; otherwise ambiguity
        # is surfaced by call math rather than guessed into a raise.
        return SemanticType.CALL_ALL_IN

    def _apply_call(
        self,
        result: ActionValidation,
        player: PlayerState,
        semantic_type: SemanticType,
        amount: int | None,
        owed: int,
    ) -> None:
        actor = player.name
        if owed <= 0:
            result.contradict(
                "call_with_nothing_owed",
                "Call requires a positive amount owed.",
                current_target=self.current_target,
            )
            return
        is_all_in = semantic_type is SemanticType.CALL_ALL_IN
        if amount is None:
            result.mark_unresolved(
                "call_amount_missing",
                "Call math cannot be proven without the added amount.",
                expected=owed,
            )
            added = owed
        else:
            added = max(0, int(amount))
            if added != owed:
                if not is_all_in or added > owed:
                    result.contradict(
                        "call_amount_mismatch",
                        "PokerDom call amount must equal target minus current contribution.",
                        observed=added,
                        expected=owed,
                        target=self.current_target,
                        actor_contribution=player.street_contribution,
                    )
                elif player.stack_remaining is None:
                    result.mark_unresolved(
                        "short_call_all_in_stack_unknown",
                        "Short all-in call is plausible but stack exhaustion is unavailable.",
                        observed=added,
                        owed=owed,
                    )
                elif added != player.stack_remaining:
                    result.contradict(
                        "short_call_not_stack_exhausting",
                        "A short call is legal only when it exhausts the actor stack.",
                        observed=added,
                        stack_remaining=player.stack_remaining,
                    )
        final = player.street_contribution + added
        self._commit(player, final)
        self.pending_responders.discard(actor)
        if is_all_in:
            self._mark_all_in(player, result)
        result.evidence.append(f"call_math:{self.current_target}-{result.contribution_before}={owed}")

    def _apply_bet(
        self,
        result: ActionValidation,
        player: PlayerState,
        semantic_type: SemanticType,
        amount: int | None,
    ) -> None:
        actor = player.name
        is_all_in = semantic_type is SemanticType.BET_ALL_IN
        if self.current_target > 0:
            result.contradict(
                "bet_when_target_already_open",
                "BET cannot follow an open target; CALL or RAISE_TO is required.",
                current_target=self.current_target,
            )
            return
        if amount is None or amount <= 0:
            result.mark_unresolved(
                "bet_amount_missing",
                "Opening bet amount is required for betting math.",
            )
            return
        final = player.street_contribution + int(amount)
        minimum = int(self.minimum_open_size)
        if minimum > 0 and int(amount) < minimum:
            if not is_all_in:
                result.contradict(
                    "bet_below_minimum",
                    "Opening bet is smaller than the known minimum bet.",
                    observed=amount,
                    minimum=minimum,
                )
                return
            self._validate_stack_exhaustion(result, player, final)
            result.short_all_in = True
            result.full_raise = False
        else:
            result.full_raise = True
        self._commit(player, final)
        self.current_target = int(final)
        if result.full_raise:
            self.last_full_raise_size = int(amount)
        self.current_aggressor = actor
        self.aggression_depth += 1
        self.pending_responders = set(self.eligible_players) - {actor}
        self.acted_since_full_raise = {actor}
        self.reopen_blocked.clear()
        if is_all_in:
            self._mark_all_in(player, result)
            self.pending_responders.discard(actor)
        result.evidence.append("bet_opens_recursive_response_cycle")

    def _apply_raise(
        self,
        result: ActionValidation,
        player: PlayerState,
        semantic_type: SemanticType,
        amount: int | None,
    ) -> None:
        actor = player.name
        is_all_in = semantic_type is SemanticType.RAISE_TO_ALL_IN
        if self.current_target <= 0:
            result.contradict(
                "raise_without_open_target",
                "RAISE_TO requires an existing bet or blind target.",
            )
            return
        if amount is None:
            result.mark_unresolved(
                "raise_to_amount_missing",
                "Raise-to math cannot be proven without the final contribution.",
            )
            return
        target = int(amount)
        if target <= self.current_target:
            result.contradict(
                "raise_to_not_above_target",
                "Raise-to must increase the current target contribution.",
                observed=target,
                current_target=self.current_target,
            )
            return
        if actor in self.reopen_blocked:
            result.contradict(
                "short_all_in_did_not_reopen_action",
                "Actor already acted and an insufficient all-in raise did not reopen raising rights.",
                actor=actor,
            )
            return
        raise_size = target - self.current_target
        minimum_raise = int(
            self.last_full_raise_size
            or self.minimum_open_size
            or self.current_target
        )
        full_raise = raise_size >= minimum_raise
        result.full_raise = bool(full_raise)
        if not full_raise:
            if not is_all_in:
                result.contradict(
                    "raise_below_minimum",
                    "A non-all-in raise must be at least the previous full raise size.",
                    observed_raise_size=raise_size,
                    minimum_raise_size=minimum_raise,
                )
                return
            result.short_all_in = True
            self._validate_stack_exhaustion(result, player, target)

        previously_acted = set(self.acted_since_full_raise)
        self._commit(player, target)
        old_target = self.current_target
        self.current_target = target
        self.current_aggressor = actor
        self.aggression_depth += 1
        if full_raise:
            self.last_full_raise_size = int(raise_size)
            self.pending_responders = set(self.eligible_players) - {actor}
            self.reopen_blocked.clear()
            self.acted_since_full_raise = {actor}
            result.evidence.append("full_raise_reopens_all_eligible_responses")
        else:
            # The short all-in changes the amount owed, but players who already
            # acted since the last full raise do not regain raising rights.
            self.pending_responders = {
                name
                for name in self.eligible_players
                if name != actor
                and self.players[name].street_contribution < self.current_target
            }
            self.reopen_blocked.update(previously_acted - {actor})
            result.evidence.append("short_all_in_updates_owed_without_full_reopen")
        if is_all_in:
            self._mark_all_in(player, result)
            self.pending_responders.discard(actor)
        result.evidence.append(f"raise_to_math:{old_target}+{raise_size}={target}")

    def _validate_stack_exhaustion(
        self, result: ActionValidation, player: PlayerState, final_contribution: int
    ) -> None:
        delta = max(0, int(final_contribution) - player.street_contribution)
        if player.stack_remaining is None:
            result.mark_unresolved(
                "all_in_stack_unknown",
                "All-in amount is structurally plausible but stack exhaustion is unavailable.",
                required_delta=delta,
            )
        elif delta != player.stack_remaining:
            result.contradict(
                "all_in_not_stack_exhausting",
                "All-in contribution does not exhaust the known remaining stack.",
                required_delta=delta,
                stack_remaining=player.stack_remaining,
            )

    def _commit(self, player: PlayerState, final_contribution: int) -> None:
        final = max(player.street_contribution, int(final_contribution))
        delta = final - player.street_contribution
        player.street_contribution = final
        player.total_hand_contribution += delta
        if player.stack_remaining is not None:
            player.stack_remaining = max(0, player.stack_remaining - delta)

    def _mark_all_in(self, player: PlayerState, result: ActionValidation) -> None:
        if player.stack_remaining is not None and player.stack_remaining != 0:
            result.contradict(
                "all_in_stack_not_zero_after_action",
                "Known stack remains after an action labelled all-in.",
                stack_remaining=player.stack_remaining,
            )
        player.all_in = True
        player.can_act = False
        player.has_pending_response = False
        self.pending_responders.discard(player.name)
        result.evidence.append("all_in_player_live_but_cannot_act")

    def _resolve_round_state(self) -> None:
        self.pending_responders.intersection_update(self.eligible_players)
        live = self.live_players
        if len(live) <= 1:
            self.hand_result = True
            self.closed = True
            self.all_in_lock = False
            self.pending_responders.clear()
            self._refresh_player_pending_flags()
            return
        if len(self.eligible_players) <= 1 and all(
            self.players[name].street_contribution >= self.current_target
            for name in self.eligible_players
        ):
            self.pending_responders.clear()
            self.closed = True
            self.all_in_lock = True
            self._refresh_player_pending_flags()
            return
        if self.pending_responders:
            self.closed = False
            self.all_in_lock = False
            return
        self.closed = True
        self.all_in_lock = len(self.eligible_players) <= 1

    def _refresh_player_pending_flags(self) -> None:
        for name, player in self.players.items():
            player.has_pending_response = name in self.pending_responders

    def next_actor(self) -> str | None:
        if not self.pending_responders:
            return None
        if self._last_actor not in self.action_order:
            if self.first_actor in self.pending_responders:
                return self.first_actor
            for candidate in self.action_order:
                if candidate in self.pending_responders:
                    return candidate
            return None
        start = self.action_order.index(self._last_actor)
        for offset in range(1, len(self.action_order) + 1):
            candidate = self.action_order[(start + offset) % len(self.action_order)]
            if candidate in self.pending_responders:
                return candidate
        return None

    def _finalize_result(
        self, result: ActionValidation, actor: str | None
    ) -> ActionValidation:
        if actor in self.players:
            result.contribution_after = int(self.players[actor].street_contribution)
        result.target_after = int(self.current_target)
        result.pending_after = tuple(sorted(self.pending_responders))
        result.next_actor = self.next_actor()
        result.aggression_depth = int(self.aggression_depth)
        result.betting_round_closed = bool(self.closed)
        result.all_in_lock = bool(self.all_in_lock)
        result.hand_result = bool(self.hand_result)
        return result

    def public(self) -> dict[str, Any]:
        return {
            "street": self.street,
            "current_target": int(self.current_target),
            "current_aggressor": self.current_aggressor,
            "last_full_raise_size": self.last_full_raise_size,
            "pending_responders": sorted(self.pending_responders),
            "next_actor": self.next_actor(),
            "first_actor": self.first_actor,
            "reopen_blocked": sorted(self.reopen_blocked),
            "aggression_depth": int(self.aggression_depth),
            "preflop_n_bet": (
                int(self.aggression_depth + 1)
                if self.street == "preflop" and self.aggression_depth > 0
                else None
            ),
            "closed": bool(self.closed),
            "all_in_lock": bool(self.all_in_lock),
            "hand_result": bool(self.hand_result),
            "players": {
                name: player.public() for name, player in self.players.items()
            },
        }


__all__ = [
    "BETTING_STREETS",
    "BettingRound",
    "ContributionLedger",
    "LedgerEntry",
    "PlayerState",
]

"""Continuous chip accounting for assembled PokerDom hands and reconstruction.

The engine consumes the existing canonical event stream and the existing
formal betting validator.  It never reparses chat or mutates an assembled
hand.  Reconstruction may ask it to evaluate a cloned, rules-legal hypothesis;
the engine only returns pass/reject diagnostics and never promotes the action.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.poker.canonical_hand_start import get_canonical_hand_start_state

from app.poker.pot_reconciliation import (
    PotReconciliationStatus,
    reconcile_pot_mapping,
)
from app.poker.primary_ledger_projection import (
    aggregate_ante_pool,
    project_primary_ledger_events,
)

from .models import (
    ALL_IN_TYPES,
    FORCED_BET_TYPES,
    PAYOUT_TYPES,
    SemanticType,
    ValidationStatus,
    canonical_semantic_type,
)
from .validator import (
    ShadowPokerValidator,
    _canonical_events,
    _participants,
    _starting_stacks,
)


MATH_LAYER_NAME = "pokerdom_continuous_chip_accounting_shadow"
MATH_LAYER_VERSION = "1.0.0"
STREETS = ("preflop", "flop", "turn", "river")


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_stage6_effective_reconstruction_stack_view(
    canonical_stacks: Mapping[str, Any],
    carry_projection: Mapping[str, Any] | None = None,
    *,
    active_players: Iterable[str] = (),
    fresh_current_hand_stacks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate locked Stage-5 history from Stage-6 stack authority.

    The canonical mapping remains untouched.  A fresh current-hand value wins,
    a player-scoped blocked carry becomes unknown, and every other retained
    canonical value is eligible only because the Stage-6 projection did not
    quarantine it.
    """

    projection = dict(carry_projection or {})
    canonical = {
        str(actor): _safe_int(value)
        for actor, value in dict(canonical_stacks or {}).items()
        if str(actor or "").strip()
    }
    explicit_fresh = {
        str(actor): _safe_int(value)
        for actor, value in dict(fresh_current_hand_stacks or {}).items()
        if str(actor or "").strip() and _safe_int(value) is not None
    }
    fresh_players = {
        str(actor)
        for actor in projection.get("fresh_current_hand_players") or []
        if str(actor or "").strip()
    } | set(explicit_fresh)
    blocked_players = {
        str(actor)
        for actor in projection.get("blocked_players") or []
        if str(actor or "").strip()
    } - fresh_players
    proven_carries = {
        str(actor): _safe_int(value)
        for actor, value in dict(
            projection.get("stage6_selected_stacks") or {}
        ).items()
        if str(actor or "").strip() and _safe_int(value) is not None
    }
    actors = sorted(
        set(canonical)
        | {str(actor) for actor in active_players if str(actor or "").strip()}
        | fresh_players
        | blocked_players
    )
    effective: dict[str, int | None] = {}
    decisions: list[dict[str, Any]] = []
    for actor in actors:
        historical = canonical.get(actor)
        if actor in explicit_fresh:
            selected = explicit_fresh[actor]
            source = "fresh_trusted_current_hand_stack"
            decision = "FRESH_TRUSTED_CURRENT_HAND_STACK"
        elif actor in fresh_players:
            selected = historical
            source = "fresh_trusted_current_hand_canonical_stack"
            decision = (
                "FRESH_TRUSTED_CURRENT_HAND_STACK"
                if selected is not None
                else "FRESH_CURRENT_HAND_STACK_UNAVAILABLE"
            )
        elif actor in blocked_players:
            selected = None
            source = "unknown_blocked_previous_hand_carry"
            decision = "MATH_UNCLOSED_PREVIOUS_HAND_CARRY_BLOCKED"
        else:
            selected = historical
            if actor in proven_carries and selected is not None:
                source = "mathematically_closed_previous_hand_carry"
                decision = "MATHEMATICALLY_CLOSED_PREVIOUS_HAND_CARRY"
            else:
                source = (
                    "canonical_current_hand_stack"
                    if selected is not None
                    else "unknown"
                )
                decision = (
                    "CANONICAL_CURRENT_HAND_STACK"
                    if selected is not None
                    else "STACK_AUTHORITY_UNKNOWN"
                )
        effective[actor] = selected
        decisions.append(
            {
                "actor": actor,
                "historical_canonical_stack": historical,
                "effective_reconstruction_stack": selected,
                "source": source,
                "decision": decision,
            }
        )
    return {
        "priority": "fresh_trusted_current_hand_stack>mathematically_closed_previous_hand_carry>unknown",
        "canonical_historical_stacks": canonical,
        "effective_reconstruction_stacks": effective,
        "fresh_current_hand_players": sorted(fresh_players),
        "blocked_players": sorted(blocked_players),
        "decisions": decisions,
        "canonical_start_rewritten": False,
    }


def _actor(event: Mapping[str, Any]) -> str | None:
    value = str(event.get("actor") or event.get("actor_raw") or "").strip()
    return value or None


def _source_ref(event: Mapping[str, Any], fallback: int) -> Any:
    source = event.get("source") or {}
    if isinstance(source, Mapping):
        return source.get("event_index", fallback)
    return fallback


class MathStatus(str, Enum):
    MATH_CLOSED = "MATH_CLOSED"
    MATH_WEAK = "MATH_WEAK"
    MATH_CONTRADICTED = "MATH_CONTRADICTED"
    MATH_UNRESOLVED = "MATH_UNRESOLVED"


_MATH_PRIORITY = {
    MathStatus.MATH_CLOSED: 0,
    MathStatus.MATH_WEAK: 1,
    MathStatus.MATH_UNRESOLVED: 2,
    MathStatus.MATH_CONTRADICTED: 3,
}


def _worst_math_status(*statuses: MathStatus) -> MathStatus:
    return max(statuses or (MathStatus.MATH_CLOSED,), key=lambda row: _MATH_PRIORITY[row])


@dataclass
class PlayerChipState:
    actor: str
    seat_id: int | None
    occupant_id: str
    starting_stack: int | None
    starting_stack_source: str
    current_stack: int | None = None
    ante_contribution: int = 0
    small_blind_contribution: int = 0
    big_blind_contribution: int = 0
    street_contributions: dict[str, int] = field(
        default_factory=lambda: {street: 0 for street in STREETS}
    )
    returned_chips: int = 0
    payouts_received: int = 0
    explicit_external_chip_changes: int = 0
    folded: bool = False
    all_in: bool = False
    mathematically_all_in: bool = False
    active: bool = True
    evidence: list[str] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current_stack = self.starting_stack

    @property
    def gross_contribution(self) -> int:
        return int(self.ante_contribution + sum(self.street_contributions.values()))

    @property
    def effective_contribution(self) -> int:
        return int(self.gross_contribution - self.returned_chips)

    @property
    def effective_betting_contribution(self) -> int:
        """Net street commitment, excluding the separately tracked ante."""
        return int(sum(self.street_contributions.values()) - self.returned_chips)

    def contribute(
        self,
        amount: int,
        *,
        street: str,
        kind: str,
        event_ref: Any,
    ) -> tuple[int | None, int | None]:
        value = max(0, int(amount))
        before = self.current_stack
        if kind == "ante":
            self.ante_contribution += value
        else:
            street_key = street if street in STREETS else "preflop"
            self.street_contributions[street_key] += value
            if kind == "small_blind":
                self.small_blind_contribution += value
            elif kind == "big_blind":
                self.big_blind_contribution += value
        if before is not None:
            self.current_stack = int(before - value)
            if self.current_stack < 0:
                self.contradictions.append(
                    {
                        "code": "contribution_exceeds_known_stack",
                        "event_ref": event_ref,
                        "required": value,
                        "stack_before": before,
                        "shortfall": abs(self.current_stack),
                    }
                )
            if self.current_stack == 0:
                self.mathematically_all_in = True
                self.all_in = True
                self.evidence.append(f"mathematical_stack_exhaustion:{event_ref}")
        return before, self.current_stack

    def return_chips(self, amount: int, *, event_ref: Any) -> tuple[int | None, int | None]:
        value = max(0, int(amount))
        before = self.current_stack
        self.returned_chips += value
        if self.returned_chips > self.gross_contribution:
            self.contradictions.append(
                {
                    "code": "returns_exceed_gross_contribution",
                    "event_ref": event_ref,
                    "gross_contribution": self.gross_contribution,
                    "returned": self.returned_chips,
                }
            )
        if before is not None:
            self.current_stack = int(before + value)
        return before, self.current_stack

    def receive_payout(self, amount: int) -> tuple[int | None, int | None]:
        value = max(0, int(amount))
        before = self.current_stack
        self.payouts_received += value
        if before is not None:
            self.current_stack = int(before + value)
        return before, self.current_stack

    def external_change(self, amount: int) -> tuple[int | None, int | None]:
        value = int(amount)
        before = self.current_stack
        self.explicit_external_chip_changes += value
        if before is not None:
            self.current_stack = int(before + value)
        return before, self.current_stack

    def public(self) -> dict[str, Any]:
        equation_value = None
        if self.starting_stack is not None:
            equation_value = int(
                self.starting_stack
                - self.gross_contribution
                + self.returned_chips
                + self.payouts_received
                + self.explicit_external_chip_changes
            )
        return {
            "actor": self.actor,
            "seat_id": self.seat_id,
            "occupant_id": self.occupant_id,
            "starting_stack": self.starting_stack,
            "starting_stack_source": self.starting_stack_source,
            "current_stack": self.current_stack,
            "predicted_ending_stack": self.current_stack,
            "ante_contribution": int(self.ante_contribution),
            "small_blind_contribution": int(self.small_blind_contribution),
            "big_blind_contribution": int(self.big_blind_contribution),
            "preflop_contribution": int(self.street_contributions["preflop"]),
            "flop_contribution": int(self.street_contributions["flop"]),
            "turn_contribution": int(self.street_contributions["turn"]),
            "river_contribution": int(self.street_contributions["river"]),
            "total_hand_contribution": int(self.gross_contribution),
            "returned_chips": int(self.returned_chips),
            "effective_betting_contribution": int(self.effective_betting_contribution),
            "effective_contribution": int(self.effective_contribution),
            "payouts_received": int(self.payouts_received),
            "explicit_external_chip_changes": int(self.explicit_external_chip_changes),
            "folded": bool(self.folded),
            "all_in": bool(self.all_in),
            "mathematically_all_in": bool(self.mathematically_all_in),
            "active": bool(self.active),
            "stack_equation": {
                "formula": "starting-gross_contributions+returns+payouts+external_changes",
                "calculated": equation_value,
                "matches_current": (
                    equation_value == self.current_stack if equation_value is not None else None
                ),
            },
            "confidence": (
                ValidationStatus.CONTRADICTED.value
                if self.contradictions
                else ValidationStatus.UNRESOLVED.value
                if self.unresolved or self.current_stack is None
                else ValidationStatus.SUPPORTED.value
            ),
            "evidence": list(self.evidence),
            "contradictions": list(self.contradictions),
            "unresolved": list(self.unresolved),
        }


@dataclass(frozen=True)
class CarryState:
    seat_id: int
    actor: str
    occupant_id: str
    stack: int | None
    source_hand_id: str
    trusted: bool
    block_reason: str | None = None


@dataclass
class CheckpointRequest:
    request_id: str
    hand_id: str
    completed_hand_ordinal: int
    reasons: tuple[str, ...]
    interval_start_hand_id: str | None
    status: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "hand_id": self.hand_id,
            "completed_hand_ordinal": int(self.completed_hand_ordinal),
            "reasons": list(self.reasons),
            "interval_start_hand_id": self.interval_start_hand_id,
            "status": self.status,
            "payload": deepcopy(self.payload),
        }


class CheckpointPolicy:
    """Deduplicated, budget-aware checkpoint request and verification ledger."""

    def __init__(self, interval: int = 25) -> None:
        self.interval = max(1, int(interval))
        self.completed_hands = 0
        self.requests: dict[str, CheckpointRequest] = {}
        self._request_by_hand: dict[str, str] = {}
        self._completed_hand_ids: set[str] = set()
        self.results: list[dict[str, Any]] = []
        self.last_successful: dict[str, Any] | None = None
        self.verified_intervals: list[dict[str, Any]] = []

    def on_hand_completed(
        self,
        *,
        hand_id: str,
        predicted_stacks: Mapping[int, int],
        occupant_map: Mapping[int, str],
        reasons: Iterable[str] = (),
        budget_available: bool = True,
    ) -> CheckpointRequest | None:
        if str(hand_id) in self._completed_hand_ids:
            request_id = self._request_by_hand.get(str(hand_id))
            return self.requests.get(request_id) if request_id else None
        self._completed_hand_ids.add(str(hand_id))
        self.completed_hands += 1
        trigger_reasons = {str(reason) for reason in reasons if str(reason).strip()}
        if self.completed_hands % self.interval == 0:
            trigger_reasons.add(f"scheduled_interval_{self.interval}")
        if not trigger_reasons:
            return None
        identity = json.dumps(
            [hand_id, self.completed_hands, sorted(trigger_reasons)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        request_id = "mathcp_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
        status = "REQUESTED" if budget_available else "SUPPRESSED_BUDGET"
        request = CheckpointRequest(
            request_id=request_id,
            hand_id=str(hand_id),
            completed_hand_ordinal=int(self.completed_hands),
            reasons=tuple(sorted(trigger_reasons)),
            interval_start_hand_id=(
                str(self.last_successful.get("hand_id")) if self.last_successful else None
            ),
            status=status,
            payload={
                "seat_to_occupant": {int(k): str(v) for k, v in occupant_map.items()},
                "predicted_stacks": {int(k): int(v) for k, v in predicted_stacks.items()},
                "requested_fields": [
                    "nick_to_seat_mapping",
                    "current_stacks",
                    "seated_player_count",
                    "blinds_ante",
                    "tournament_context",
                ],
                "provider_invoked": False,
            },
        )
        self.requests[request_id] = request
        self._request_by_hand[str(hand_id)] = request_id
        return request

    def record_result(
        self,
        request_id: str,
        *,
        observed_stacks: Mapping[int, int],
        observed_occupants: Mapping[int, str],
        success: bool = True,
    ) -> dict[str, Any]:
        request = self.requests[str(request_id)]
        predicted = dict(request.payload.get("predicted_stacks") or {})
        expected_occupants = dict(request.payload.get("seat_to_occupant") or {})
        mismatches: list[dict[str, Any]] = []
        for seat, expected in predicted.items():
            observed = _safe_int(observed_stacks.get(int(seat)))
            expected_occupant = str(expected_occupants.get(int(seat)) or "")
            observed_occupant = str(observed_occupants.get(int(seat)) or "")
            if observed is None or observed_occupant != expected_occupant:
                mismatches.append(
                    {
                        "seat_id": int(seat),
                        "code": "checkpoint_occupant_or_stack_missing",
                        "expected_occupant": expected_occupant,
                        "observed_occupant": observed_occupant or None,
                        "predicted": int(expected),
                        "observed": observed,
                    }
                )
            elif observed != int(expected):
                mismatches.append(
                    {
                        "seat_id": int(seat),
                        "code": "checkpoint_stack_mismatch",
                        "predicted": int(expected),
                        "observed": int(observed),
                        "checkpoint_mismatch": int(observed - int(expected)),
                    }
                )
        verified = bool(success and not mismatches)
        result = {
            "request_id": request.request_id,
            "hand_id": request.hand_id,
            "success": bool(success),
            "status": "CHECKPOINT_MATCHED" if verified else "CHECKPOINT_MISMATCH",
            "mismatches": mismatches,
            "math_state_overwritten": False,
            "problem_interval": {
                "from": request.interval_start_hand_id,
                "to": request.hand_id,
            },
        }
        if verified and self.last_successful is not None:
            interval = {
                "status": "CHECKPOINT_VERIFIED",
                "from_hand_id": self.last_successful["hand_id"],
                "from_completed_hand_ordinal": self.last_successful["completed_hand_ordinal"],
                "to_hand_id": request.hand_id,
                "to_completed_hand_ordinal": request.completed_hand_ordinal,
            }
            self.verified_intervals.append(interval)
            result["verified_interval"] = interval
        if verified:
            self.last_successful = {
                "hand_id": request.hand_id,
                "completed_hand_ordinal": request.completed_hand_ordinal,
                "observed_stacks": {int(k): int(v) for k, v in observed_stacks.items()},
                "observed_occupants": {int(k): str(v) for k, v in observed_occupants.items()},
            }
        self.results.append(result)
        return result

    def public(self) -> dict[str, Any]:
        return {
            "interval": int(self.interval),
            "completed_hands": int(self.completed_hands),
            "requests": [request.to_dict() for request in self.requests.values()],
            "results": deepcopy(self.results),
            "verified_intervals": deepcopy(self.verified_intervals),
        }


class AmountInferenceEngine:
    """Small deterministic solver for independent amount estimates."""

    @staticmethod
    def raise_to_from_stack_delta(
        *, stack_before: int, stack_after: int, existing_street_contribution: int
    ) -> int:
        return int(existing_street_contribution + (stack_before - stack_after))

    @staticmethod
    def call_from_target(*, current_target: int, existing_street_contribution: int) -> int:
        return int(current_target - existing_street_contribution)

    @staticmethod
    def strict_total_domain(
        *,
        existing_street_contribution: int,
        sizing_total: int | None = None,
        contribution_after: int | None = None,
        stack_before: int | None = None,
        stack_after: int | None = None,
        stack_delta: int | None = None,
        stack_confirmed: bool = False,
        uncalled_return_after: int | None = None,
        ledger_contribution_after: int | None = None,
        pot_contribution_after: int | None = None,
        downstream_call_target: int | None = None,
        final_contribution_after: int | None = None,
        next_hand_contribution_after: int | None = None,
        candidate_totals: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Intersect exact chip equations in one canonical street-total domain.

        This is the strict production-facing companion to :meth:`infer`.
        ``infer`` intentionally retains its historical shadow diagnostics and
        majority reporting.  Reconstruction cannot use a majority: every
        reliable equation is mandatory, candidate domains are intersected,
        and disagreement produces a contradiction without selecting a value.

        All values returned here are *street totals*.  Call/bet increments and
        raise-to semantics remain the responsibility of the authoritative
        :class:`BettingRound` that transactionally probes the candidate.
        """

        existing = max(0, int(existing_street_contribution))
        constraints: list[dict[str, Any]] = []
        contradictions: list[dict[str, Any]] = []

        def exact(source: str, value: int | None, *, equation: str) -> None:
            parsed = _safe_int(value)
            if parsed is None:
                return
            row = {
                "source": str(source),
                "street_total": int(parsed),
                "equation": str(equation),
                "mandatory": True,
            }
            constraints.append(row)
            if int(parsed) <= existing:
                contradictions.append(
                    {
                        "code": "NON_PROGRESSING_STREET_TOTAL",
                        **row,
                        "existing_street_contribution": existing,
                    }
                )

        exact("direct_sizing", sizing_total, equation="observed_street_total")
        exact(
            "contribution_after",
            contribution_after,
            equation="observed_actor_street_contribution_after",
        )
        exact(
            "ledger_contribution",
            ledger_contribution_after,
            equation="ledger_actor_street_contribution_after",
        )
        exact(
            "pot_conservation",
            pot_contribution_after,
            equation="pot_delta_minus_other_known_commitments",
        )
        exact(
            "downstream_call",
            downstream_call_target,
            equation="later_call_increment+later_actor_contribution_before",
        )
        exact(
            "final_contribution",
            final_contribution_after,
            equation="known_terminal_actor_contribution",
        )
        exact(
            "next_hand_stack",
            next_hand_contribution_after,
            equation="starting_stack-ending_stack+returns-payouts",
        )

        if stack_confirmed:
            before = _safe_int(stack_before)
            after = _safe_int(stack_after)
            delta = _safe_int(stack_delta)
            returned = max(0, int(_safe_int(uncalled_return_after) or 0))
            if before is not None and after is not None:
                observed_delta = int(after - before)
                if delta is not None and int(delta) != observed_delta:
                    contradictions.append(
                        {
                            "code": "CONFLICTING_STACK_DELTA_OBSERVATIONS",
                            "stack_before": int(before),
                            "stack_after": int(after),
                            "reported_stack_delta": int(delta),
                            "calculated_stack_delta": observed_delta,
                        }
                    )
                delta = observed_delta
            if delta is not None:
                committed = int(-delta + returned)
                if committed > 0:
                    exact(
                        "stack_delta",
                        existing + committed,
                        equation=(
                            "existing_contribution-stack_delta+uncalled_return"
                        ),
                    )
                elif committed < 0:
                    contradictions.append(
                        {
                            "code": "STACK_DELTA_DOES_NOT_PROVE_POSITIVE_COMMITMENT",
                            "stack_delta": int(delta),
                            "uncalled_return_after": returned,
                            "committed": committed,
                        }
                    )

        exact_values = {
            int(row["street_total"])
            for row in constraints
            if int(row["street_total"]) > existing
        }
        if len(exact_values) > 1:
            contradictions.append(
                {
                    "code": "MANDATORY_CHIP_EQUATIONS_DISAGREE",
                    "values": sorted(exact_values),
                    "constraints": [dict(row) for row in constraints],
                }
            )

        domain = {
            int(value)
            for value in candidate_totals
            if _safe_int(value) is not None and int(value) > existing
        }
        candidate_domain_before = sorted(domain)
        if len(exact_values) == 1:
            exact_value = next(iter(exact_values))
            if domain and exact_value not in domain:
                contradictions.append(
                    {
                        "code": "EXACT_EQUATION_OUTSIDE_CANDIDATE_DOMAIN",
                        "exact_value": exact_value,
                        "candidate_domain": candidate_domain_before,
                    }
                )
                domain.clear()
            else:
                domain = {exact_value}

        if contradictions:
            status = ValidationStatus.CONTRADICTED
            selected = None
        elif len(domain) == 1:
            status = ValidationStatus.SUPPORTED
            selected = next(iter(domain))
        elif len(exact_values) == 1:
            status = ValidationStatus.SUPPORTED
            selected = next(iter(exact_values))
            domain = {selected}
        else:
            status = ValidationStatus.UNRESOLVED
            selected = None

        return {
            "status": status.value,
            "selected_total": selected,
            "surviving_totals": sorted(domain),
            "candidate_domain_before": candidate_domain_before,
            "constraints": constraints,
            "contradictions": contradictions,
            "unique_solution": bool(
                status is ValidationStatus.SUPPORTED and selected is not None
            ),
            "partial_knowledge": {
                "existing_street_contribution": existing,
                "candidate_totals": sorted(domain),
                "minimum_total": min(domain) if domain else None,
                "maximum_total": max(domain) if domain else None,
            },
            "selection_policy": "INTERSECTION_UNIQUE_ONLY_NO_SCORING",
        }

    def infer(
        self,
        *,
        semantic_type: SemanticType | str,
        raw_ocr_amount: int | None = None,
        stack_before: int | None = None,
        stack_after: int | None = None,
        existing_street_contribution: int = 0,
        current_target: int | None = None,
        pot_or_contribution_delta: int | None = None,
        next_call_equation: int | None = None,
        later_uncalled_return: int | None = None,
        final_pot_equation: int | None = None,
        next_hand_stack_equation: int | None = None,
        extra_estimates: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        try:
            semantic = semantic_type if isinstance(semantic_type, SemanticType) else SemanticType(str(semantic_type))
        except ValueError:
            semantic = SemanticType.UNKNOWN
        estimates: list[dict[str, Any]] = []

        def add(source: str, value: int | None) -> None:
            parsed = _safe_int(value)
            if parsed is not None and parsed >= 0:
                estimates.append({"source": source, "value": int(parsed)})

        add("raw_ocr_amount", raw_ocr_amount)
        if stack_before is not None and stack_after is not None:
            additional = int(stack_before - stack_after)
            if semantic in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}:
                add("stack_delta", existing_street_contribution + additional)
            else:
                add("stack_delta", additional)
        if semantic in {SemanticType.CALL, SemanticType.CALL_ALL_IN} and current_target is not None:
            add("call_target_equation", current_target - existing_street_contribution)
        add("pot_or_contribution_delta", pot_or_contribution_delta)
        add("next_call_equation", next_call_equation)
        add("later_uncalled_return", later_uncalled_return)
        add("final_pot_accounting", final_pot_equation)
        add("next_hand_stack", next_hand_stack_equation)
        for source, value in dict(extra_estimates or {}).items():
            add(str(source), value)

        grouped: dict[int, list[str]] = defaultdict(list)
        for estimate in estimates:
            grouped[int(estimate["value"])].append(str(estimate["source"]))
        candidates = [
            {"value": value, "sources": sources, "independent_support": len(sources)}
            for value, sources in sorted(grouped.items(), key=lambda row: (-len(row[1]), row[0]))
        ]
        selected: int | None = None
        status = ValidationStatus.UNRESOLVED
        reason = "no_independent_estimate"
        if len(candidates) == 1:
            selected = int(candidates[0]["value"])
            status = (
                ValidationStatus.SUPPORTED
                if candidates[0]["independent_support"] >= 2
                else ValidationStatus.WEAK
            )
            reason = "independent_estimates_agree" if status is ValidationStatus.SUPPORTED else "single_estimate_only"
        elif candidates:
            best = candidates[0]
            runner_up = candidates[1]
            if int(best["independent_support"]) >= 2 and int(best["independent_support"]) > int(runner_up["independent_support"]):
                selected = int(best["value"])
                status = ValidationStatus.CONTRADICTED
                reason = "majority_math_evidence_contradicts_other_amounts"
            else:
                reason = "independent_estimates_disagree_without_unique_solution"
        raw_contradicted = bool(
            raw_ocr_amount is not None and selected is not None and int(raw_ocr_amount) != selected
        )
        return {
            "semantic_type": semantic.value,
            "status": status.value,
            "selected_candidate": selected,
            "reason": reason,
            "estimates": estimates,
            "candidates": candidates,
            "raw_ocr_contradicted": raw_contradicted,
            "production_amount_changed": False,
        }


@dataclass(frozen=True)
class KnownChipEvent:
    """One trusted monetary event between a hypothesis and an anchor."""

    event_id: str
    event_type: str
    actor: str | None
    amount: int | None
    amount_kind: str = "INCREMENTAL"
    contribution_before: int | None = None
    stack_delta: int | None = None
    pot_delta: int | None = None
    trusted: bool = True
    source: str = "trusted_downstream_event"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "KnownChipEvent":
        return cls(
            event_id=str(value.get("event_id") or value.get("primary_event_id") or ""),
            event_type=str(value.get("event_type") or value.get("semantic_type") or "UNKNOWN"),
            actor=(str(value.get("actor") or "").strip() or None),
            amount=_safe_int(value.get("amount")),
            amount_kind=str(value.get("amount_kind") or "INCREMENTAL").upper(),
            contribution_before=_safe_int(value.get("contribution_before")),
            stack_delta=_safe_int(value.get("stack_delta")),
            pot_delta=_safe_int(value.get("pot_delta")),
            trusted=bool(value.get("trusted", True)),
            source=str(value.get("source") or "trusted_downstream_event"),
        )

    def public(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "actor": self.actor,
            "amount": self.amount,
            "amount_kind": self.amount_kind,
            "contribution_before": self.contribution_before,
            "stack_delta": self.stack_delta,
            "pot_delta": self.pot_delta,
            "trusted": self.trusted,
            "source": self.source,
        }


@dataclass(frozen=True)
class TrustedChipAnchor:
    """A downstream absolute stack or pot observation with a trust contract."""

    anchor_id: str
    kind: str
    value: int
    actor: str | None = None
    seat: int | None = None
    phase: str = "FUTURE_STACK"
    source: str = "trusted_chip_observation"
    trusted: bool = True
    confidence: float = 1.0
    timing_proven: bool = True
    identity_continuity_proven: bool = True
    complete_accounting: bool = True
    unknown_intervening_event: bool = False
    intervening_events: tuple[KnownChipEvent, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TrustedChipAnchor":
        return cls(
            anchor_id=str(value.get("anchor_id") or ""),
            kind=str(value.get("kind") or "STACK").upper(),
            value=int(_safe_int(value.get("value")) or 0),
            actor=(str(value.get("actor") or "").strip() or None),
            seat=_safe_int(value.get("seat")),
            phase=str(value.get("phase") or "FUTURE_STACK").upper(),
            source=str(value.get("source") or "trusted_chip_observation"),
            trusted=bool(value.get("trusted", True)),
            confidence=float(value.get("confidence", 1.0) or 0.0),
            timing_proven=bool(value.get("timing_proven", True)),
            identity_continuity_proven=bool(
                value.get("identity_continuity_proven", True)
            ),
            complete_accounting=bool(value.get("complete_accounting", True)),
            unknown_intervening_event=bool(
                value.get("unknown_intervening_event", False)
            ),
            intervening_events=tuple(
                row
                if isinstance(row, KnownChipEvent)
                else KnownChipEvent.from_mapping(row)
                for row in value.get("intervening_events") or ()
                if isinstance(row, (KnownChipEvent, Mapping))
            ),
        )

    def public(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "kind": self.kind,
            "value": int(self.value),
            "actor": self.actor,
            "seat": self.seat,
            "phase": self.phase,
            "source": self.source,
            "trusted": self.trusted,
            "confidence": round(float(self.confidence), 6),
            "timing_proven": self.timing_proven,
            "identity_continuity_proven": self.identity_continuity_proven,
            "complete_accounting": self.complete_accounting,
            "unknown_intervening_event": self.unknown_intervening_event,
            "intervening_events": [row.public() for row in self.intervening_events],
        }


@dataclass(frozen=True)
class HypothesisChipConstraints:
    """Player-scoped hard/soft chip anchors for one reconstruction slot."""

    hand_id: str
    street: str
    actor: str
    seat: int | None = None
    epoch_id: str | None = None
    canonical_start_stack: int | None = None
    anchors: tuple[TrustedChipAnchor, ...] = ()
    allow_amount_derivation: bool = True
    single_missing_action: bool = True
    source: str = "continuous_chip_accounting"

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any]
    ) -> "HypothesisChipConstraints":
        return cls(
            hand_id=str(value.get("hand_id") or ""),
            street=str(value.get("street") or "preflop").lower(),
            actor=str(value.get("actor") or ""),
            seat=_safe_int(value.get("seat")),
            epoch_id=(str(value.get("epoch_id") or "").strip() or None),
            canonical_start_stack=_safe_int(value.get("canonical_start_stack")),
            anchors=tuple(
                row
                if isinstance(row, TrustedChipAnchor)
                else TrustedChipAnchor.from_mapping(row)
                for row in value.get("anchors") or ()
                if isinstance(row, (TrustedChipAnchor, Mapping))
            ),
            allow_amount_derivation=bool(
                value.get("allow_amount_derivation", True)
            ),
            single_missing_action=bool(value.get("single_missing_action", True)),
            source=str(value.get("source") or "continuous_chip_accounting"),
        )

    def public(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "epoch_id": self.epoch_id,
            "street": self.street,
            "actor": self.actor,
            "seat": self.seat,
            "canonical_start_stack": self.canonical_start_stack,
            "anchors": [row.public() for row in self.anchors],
            "allow_amount_derivation": self.allow_amount_derivation,
            "single_missing_action": self.single_missing_action,
            "source": self.source,
        }


class ContinuousChipAccountingEngine:
    """Stateful shadow engine that carries verified stacks across hands."""

    def __init__(
        self,
        *,
        checkpoint_interval: int = 25,
        enforce_action_order: bool = False,
        checkpoint_hook: Callable[[Mapping[str, Any]], Mapping[str, Any] | None] | None = None,
        enable_checkpoint_hook: bool = False,
    ) -> None:
        self.validator = ShadowPokerValidator(enforce_action_order=enforce_action_order)
        self.checkpoint_policy = CheckpointPolicy(interval=checkpoint_interval)
        self.amount_inference = AmountInferenceEngine()
        self._carry_by_seat: dict[int, CarryState] = {}
        self._hypotheses: dict[str, dict[str, Any]] = {}
        self.hand_reports: list[dict[str, Any]] = []
        self.checkpoint_hook = checkpoint_hook
        self.enable_checkpoint_hook = bool(enable_checkpoint_hook)

    @staticmethod
    def _event_deltas(event: KnownChipEvent) -> tuple[int | None, int | None]:
        """Return (stack delta, pot delta) without changing any ledger."""

        if event.stack_delta is not None or event.pot_delta is not None:
            return event.stack_delta, event.pot_delta
        raw_event_type = str(event.event_type or "").strip()
        normalized_event_type = (
            raw_event_type.upper().replace("-", "_").replace(" ", "_")
        )
        try:
            semantic = SemanticType(normalized_event_type)
        except ValueError:
            semantic = canonical_semantic_type(raw_event_type)

        # Passive actions are fully known monetary no-ops even when production
        # correctly omits an amount field.
        if semantic in {SemanticType.CHECK, SemanticType.FOLD}:
            return 0, 0
        amount = event.amount
        if amount is None:
            return None, None
        incremental = int(amount)
        if event.amount_kind == "TOTAL":
            if event.contribution_before is None:
                return None, None
            incremental -= int(event.contribution_before)
        if incremental < 0:
            return None, None
        debit_semantics = FORCED_BET_TYPES | {
            SemanticType.CALL,
            SemanticType.CALL_ALL_IN,
            SemanticType.BET,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO,
            SemanticType.RAISE_TO_ALL_IN,
            SemanticType.ALL_IN,
        }
        compatibility_debits = {"CONTRIBUTION", "KNOWN_DEBIT"}
        compatibility_returns = {"RETURN"}
        compatibility_payouts = {
            "PAYOUT", "WINS_MAIN_POT", "WINS_SIDE_POT", "WINNER",
            "COLLECTED_POT",
        }
        if semantic in debit_semantics or normalized_event_type in compatibility_debits:
            return -incremental, incremental
        if (
            semantic is SemanticType.UNCALLED_RETURN
            or semantic in PAYOUT_TYPES
            or normalized_event_type in compatibility_returns
            or normalized_event_type in compatibility_payouts
        ):
            return incremental, -incremental
        if normalized_event_type == "EXTERNAL_CREDIT":
            return incremental, 0
        if normalized_event_type == "EXTERNAL_DEBIT":
            return -incremental, 0
        return None, None

    @classmethod
    def _anchor_projection(
        cls,
        anchor: TrustedChipAnchor,
        *,
        actor: str,
        immediate_stack: int | None,
        immediate_pot: int | None,
        minimum_confidence: float = 0.75,
    ) -> dict[str, Any]:
        unsafe: list[str] = []
        if not anchor.anchor_id:
            unsafe.append("MATH_CONSTRAINT_UNSAFE")
        if not anchor.trusted or float(anchor.confidence) < float(minimum_confidence):
            unsafe.append("MATH_CONSTRAINT_UNSAFE")
        if not anchor.timing_proven or not anchor.complete_accounting:
            unsafe.append("MATH_CONSTRAINT_UNSAFE")
        if anchor.unknown_intervening_event:
            unsafe.append("MATH_UNKNOWN_INTERVENING_EVENT")
        if anchor.kind == "STACK" and anchor.actor not in {None, actor}:
            unsafe.append("MATH_IDENTITY_CONTINUITY_UNPROVEN")
        if "NEXT_HAND" in anchor.phase and not anchor.identity_continuity_proven:
            unsafe.append("MATH_IDENTITY_CONTINUITY_UNPROVEN")
        if anchor.kind not in {"STACK", "POT"}:
            unsafe.append("MATH_CONSTRAINT_UNSAFE")

        unique_events: dict[str, KnownChipEvent] = {}
        duplicate_ids: list[str] = []
        event_rows: list[dict[str, Any]] = []
        for event in anchor.intervening_events:
            if not event.trusted or not event.event_id:
                unsafe.append("MATH_CONSTRAINT_UNSAFE")
                continue
            previous = unique_events.get(event.event_id)
            if previous is not None:
                duplicate_ids.append(event.event_id)
                if previous.public() != event.public():
                    unsafe.append("MATH_CONSTRAINT_UNSAFE")
                continue
            unique_events[event.event_id] = event

        stack_delta = 0
        pot_delta = 0
        for event in unique_events.values():
            event_stack_delta, event_pot_delta = cls._event_deltas(event)
            if event_stack_delta is None or event_pot_delta is None:
                unsafe.append("MATH_UNKNOWN_INTERVENING_EVENT")
                continue
            if (
                anchor.kind == "STACK"
                and event.actor is None
                and int(event_stack_delta) != 0
            ):
                unsafe.append("MATH_CONSTRAINT_UNSAFE")
            elif event.actor == actor:
                stack_delta += int(event_stack_delta)
            pot_delta += int(event_pot_delta)
            event_rows.append(
                {
                    **event.public(),
                    "applied_stack_delta": (
                        int(event_stack_delta)
                        if event.actor == actor
                        else 0
                    ),
                    "applied_pot_delta": int(event_pot_delta),
                }
            )

        unsafe = list(dict.fromkeys(unsafe))
        base = immediate_stack if anchor.kind == "STACK" else immediate_pot
        predicted = (
            None
            if base is None
            else int(base + (stack_delta if anchor.kind == "STACK" else pot_delta))
        )
        difference = None if predicted is None else int(predicted - int(anchor.value))
        if unsafe or predicted is None:
            status = ValidationStatus.UNRESOLVED
            reason_codes = unsafe or ["MATH_CONSTRAINT_UNSAFE"]
        elif difference == 0:
            status = ValidationStatus.SUPPORTED
            reason_codes = [
                "MATH_FUTURE_STACK_MATCH"
                if anchor.kind == "STACK" and "FUTURE" in anchor.phase
                else "MATH_STACK_MATCH"
                if anchor.kind == "STACK"
                else "MATH_POT_MATCH"
            ]
        else:
            status = ValidationStatus.CONTRADICTED
            reason_codes = [
                "MATH_FUTURE_STACK_MISMATCH"
                if anchor.kind == "STACK" and "FUTURE" in anchor.phase
                else "MATH_STACK_MISMATCH"
                if anchor.kind == "STACK"
                else "MATH_POT_MISMATCH"
            ]
        return {
            "anchor": anchor.public(),
            "status": status.value,
            "reason_codes": reason_codes,
            "base_value": base,
            "known_intervening_chip_events": event_rows,
            "duplicate_event_ids_ignored": sorted(set(duplicate_ids)),
            "applied_stack_delta": int(stack_delta),
            "applied_pot_delta": int(pot_delta),
            "predicted_anchor_value": predicted,
            "trusted_anchor_value": int(anchor.value),
            "difference": difference,
            "math_state_overwritten": False,
        }

    def derive_candidate_increments(
        self,
        *,
        state_before: Mapping[str, Any],
        constraints: HypothesisChipConstraints | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Derive only the exact debit already implied by safe legal anchors."""

        normalized = (
            constraints
            if isinstance(constraints, HypothesisChipConstraints)
            else HypothesisChipConstraints.from_mapping(constraints)
        )
        if not normalized.allow_amount_derivation or not normalized.single_missing_action:
            return {
                "status": ValidationStatus.UNRESOLVED.value,
                "candidate_increments": [],
                "reason_codes": ["MATH_CONSTRAINT_UNSAFE"],
                "anchor_projections": [],
            }
        players = dict(state_before.get("players") or {})
        player = dict(players.get(normalized.actor) or {})
        stack_before = _safe_int(player.get("stack_remaining"))
        pot_before = sum(
            int(_safe_int(row.get("total_hand_contribution")) or 0)
            for row in players.values()
            if isinstance(row, Mapping)
        )
        required: list[int] = []
        projections: list[dict[str, Any]] = []
        for anchor in normalized.anchors:
            projection = self._anchor_projection(
                anchor,
                actor=normalized.actor,
                immediate_stack=stack_before,
                immediate_pot=pot_before,
            )
            projections.append(projection)
            if projection["status"] == ValidationStatus.UNRESOLVED.value:
                continue
            if anchor.kind == "STACK" and stack_before is not None:
                required.append(
                    int(
                        stack_before
                        + int(projection["applied_stack_delta"])
                        - int(anchor.value)
                    )
                )
            elif anchor.kind == "POT":
                required.append(
                    int(
                        int(anchor.value)
                        - pot_before
                        - int(projection["applied_pot_delta"])
                    )
                )
        non_negative = {value for value in required if value >= 0}
        if required and len(non_negative) == 1 and len(non_negative) == len(set(required)):
            status = ValidationStatus.SUPPORTED
            reasons = ["MATH_EXACT_INCREMENT_FROM_TRUSTED_ANCHOR"]
        elif required:
            status = ValidationStatus.CONTRADICTED
            reasons = ["MATH_ZERO_SURVIVORS"]
            non_negative.clear()
        else:
            status = ValidationStatus.UNRESOLVED
            reasons = ["MATH_CONSTRAINT_UNSAFE"]
        return {
            "status": status.value,
            "candidate_increments": sorted(non_negative),
            "reason_codes": reasons,
            "stack_before": stack_before,
            "pot_before": pot_before,
            "anchor_projections": projections,
        }

    def evaluate_hypothesis_path(
        self,
        *,
        state_before: Mapping[str, Any],
        state_after: Mapping[str, Any],
        hypothesis_path: Sequence[Mapping[str, Any]],
        constraints: HypothesisChipConstraints | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Evaluate one fully cloned legal path against trusted anchors."""

        normalized = (
            constraints
            if isinstance(constraints, HypothesisChipConstraints)
            else HypothesisChipConstraints.from_mapping(constraints)
        )
        before_players = dict(state_before.get("players") or {})
        after_players = dict(state_after.get("players") or {})
        before_player = dict(before_players.get(normalized.actor) or {})
        after_player = dict(after_players.get(normalized.actor) or {})
        stack_before = _safe_int(before_player.get("stack_remaining"))
        stack_after = _safe_int(after_player.get("stack_remaining"))
        contribution_before = _safe_int(before_player.get("street_contribution"))
        contribution_after = _safe_int(after_player.get("street_contribution"))
        actor_candidate = next(
            (
                dict(row)
                for row in hypothesis_path
                if str(row.get("actor") or "") == normalized.actor
            ),
            None,
        )
        if actor_candidate is not None:
            # Stack anchors are defined relative to the evaluated missing
            # action.  Later accepted actions/returns/payouts are represented
            # by stable intervening events, so using the terminal path stack
            # here would apply them a second time.
            stack_before = _safe_int(actor_candidate.get("stack_before"))
            stack_after = _safe_int(actor_candidate.get("stack_after"))
            contribution_before = _safe_int(
                actor_candidate.get("contribution_before")
            )
            contribution_after = _safe_int(
                actor_candidate.get("contribution_after")
            )
        pot_after = sum(
            int(_safe_int(row.get("total_hand_contribution")) or 0)
            for row in after_players.values()
            if isinstance(row, Mapping)
        )
        anchor_results = [
            self._anchor_projection(
                anchor,
                actor=normalized.actor,
                immediate_stack=stack_after,
                immediate_pot=pot_after,
            )
            for anchor in normalized.anchors
        ]
        hard = [
            row
            for row in anchor_results
            if row["status"] != ValidationStatus.UNRESOLVED.value
        ]
        if any(
            row["status"] == ValidationStatus.CONTRADICTED.value for row in hard
        ):
            status = ValidationStatus.CONTRADICTED
        elif hard:
            status = ValidationStatus.SUPPORTED
        else:
            status = ValidationStatus.UNRESOLVED
        reasons = list(
            dict.fromkeys(
                code
                for row in anchor_results
                for code in row.get("reason_codes") or []
            )
        )
        return {
            "hand": normalized.hand_id,
            "epoch": normalized.epoch_id,
            "street": normalized.street,
            "expected_actor": normalized.actor,
            "seat": normalized.seat,
            "candidate_path": [dict(row) for row in hypothesis_path],
            "canonical_start_stack": normalized.canonical_start_stack,
            "stack_before": stack_before,
            "contribution_before": contribution_before,
            "contribution_after": contribution_after,
            "predicted_stack_immediately_after": stack_after,
            "predicted_pot_immediately_after": int(pot_after),
            "anchor_results": anchor_results,
            "candidate_math_status": status.value,
            "reason_codes": reasons,
            "relevant_deltas": {
                "candidate_stack_delta": (
                    None
                    if stack_before is None or stack_after is None
                    else int(stack_after - stack_before)
                ),
                "candidate_contribution_delta": (
                    None
                    if contribution_before is None or contribution_after is None
                    else int(contribution_after - contribution_before)
                ),
            },
            "math_state_overwritten": False,
        }

    @staticmethod
    def compare_stack_observation(
        *,
        actor: str,
        predicted: int | None,
        observed: int | None,
        phase: str,
        source: str = "production_stack_observation",
    ) -> dict[str, Any]:
        if predicted is None or observed is None:
            return {
                "actor": actor,
                "phase": phase,
                "source": source,
                "predicted": predicted,
                "observed": observed,
                "difference": None,
                "status": ValidationStatus.UNRESOLVED.value,
                "math_state_overwritten": False,
            }
        difference = int(observed - predicted)
        return {
            "actor": actor,
            "phase": phase,
            "source": source,
            "predicted": int(predicted),
            "observed": int(observed),
            "difference": difference,
            "status": (
                ValidationStatus.SUPPORTED.value
                if difference == 0
                else ValidationStatus.CONTRADICTED.value
            ),
            "math_state_overwritten": False,
        }

    def register_stack_hypotheses(
        self,
        *,
        hypothesis_id: str,
        source_hand_id: str,
        seat_id: int,
        occupant_id: str,
        ending_stacks: Mapping[str, int],
    ) -> dict[str, Any]:
        record = {
            "hypothesis_id": str(hypothesis_id),
            "source_hand_id": str(source_hand_id),
            "seat_id": int(seat_id),
            "occupant_id": str(occupant_id),
            "candidates": {
                str(name): {"ending_stack": int(value), "supporting_hands": []}
                for name, value in ending_stacks.items()
            },
            "selected": None,
            "status": ValidationStatus.UNRESOLVED.value,
        }
        self._hypotheses[str(hypothesis_id)] = record
        return deepcopy(record)

    def observe_future_stack(
        self,
        *,
        hypothesis_id: str,
        hand_id: str,
        seat_id: int,
        occupant_id: str,
        observed_stack: int,
    ) -> dict[str, Any]:
        record = self._hypotheses[str(hypothesis_id)]
        if int(seat_id) != int(record["seat_id"]) or str(occupant_id) != str(record["occupant_id"]):
            return {
                **deepcopy(record),
                "observation_accepted": False,
                "reason": "occupant_continuity_not_proven",
            }
        matched: list[str] = []
        for name, candidate in record["candidates"].items():
            if int(candidate["ending_stack"]) == int(observed_stack):
                candidate["supporting_hands"].append(str(hand_id))
                matched.append(str(name))
        if len(matched) == 1:
            record["selected"] = matched[0]
            record["status"] = ValidationStatus.SUPPORTED.value
        elif not matched:
            record["status"] = ValidationStatus.CONTRADICTED.value
        return {**deepcopy(record), "observation_accepted": True, "matched": matched}

    def analyze_hand(
        self,
        hand: Mapping[str, Any],
        *,
        stack_observations: Mapping[Any, int] | None = None,
        ending_stack_observations: Mapping[Any, int] | None = None,
        occupant_ids: Mapping[Any, str] | None = None,
        uncertain_players: Sequence[str] = (),
        completed: bool = True,
        budget_available: bool = True,
    ) -> dict[str, Any]:
        original = deepcopy(dict(hand))
        canonical_start = get_canonical_hand_start_state(original)
        canonical_start_locked = bool(
            isinstance(original.get("canonical_hand_start_state"), Mapping)
            and original.get("canonical_hand_start_state", {}).get("fingerprint")
        )
        hand_id = str(original.get("hand_id") or f"shadow_hand_{len(self.hand_reports) + 1}")
        initialization = deepcopy(dict(original.get("first_hand_initialization") or {}))
        if initialization and not bool(initialization.get("terminal_before_assembly")):
            raise RuntimeError(
                "first-hand mathematical state cannot initialize before snapshot resolution is terminal"
            )
        initialization_timeline = list(initialization.get("timeline") or [])
        primary_projection = project_primary_ledger_events(original)
        events = list(primary_projection["events"])
        ante_pool = aggregate_ante_pool(original, events)
        unattributed_ante = int(ante_pool["ante_unattributed_chips"])
        players = _participants(original, events)
        seat_map = self._seat_map(original, players)
        player_to_seat = {actor: seat for seat, actor in seat_map.items()}
        observed_starts = _starting_stacks(original)
        explicit_start_observations = self._observations_by_actor(
            stack_observations or {}, seat_map
        )
        observed_starts.update(explicit_start_observations)
        stage6_carry_projection = dict(
            original.get("stage6_previous_hand_carry_projection") or {}
        )
        stage6_stack_view = build_stage6_effective_reconstruction_stack_view(
            observed_starts,
            stage6_carry_projection,
            active_players=players,
            fresh_current_hand_stacks=explicit_start_observations,
        )
        carry_quarantine_players = set(stage6_stack_view["blocked_players"])
        stage6_stack_decisions = {
            str(row["actor"]): dict(row)
            for row in stage6_stack_view["decisions"]
        }
        occupant_map = {
            seat: self._occupant_id(seat, actor, occupant_ids or {})
            for seat, actor in seat_map.items()
        }
        diagnostics: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []
        carry_decisions: list[dict[str, Any]] = []
        math_starts: dict[str, int | None] = {}

        for actor in players:
            seat = player_to_seat.get(actor)
            occupant = occupant_map.get(seat, f"actor:{actor}") if seat is not None else f"actor:{actor}"
            observed = _safe_int(observed_starts.get(actor))
            carry = self._carry_by_seat.get(seat) if seat is not None else None
            selected = (
                stage6_stack_view["effective_reconstruction_stacks"].get(actor)
                if canonical_start_locked
                else observed
            )
            source = "production_observation" if observed is not None else "unknown"
            decision = "fresh_seed"
            if canonical_start_locked:
                stack_decision = stage6_stack_decisions.get(actor, {})
                source = str(stack_decision.get("source") or "unknown")
                decision = str(
                    stack_decision.get("decision")
                    or "STACK_AUTHORITY_UNKNOWN"
                ).lower()
                if (
                    carry is not None
                    and carry.trusted
                    and carry.occupant_id == occupant
                    and selected is not None
                ):
                    comparison = self.compare_stack_observation(
                        actor=actor,
                        predicted=carry.stack,
                        observed=selected,
                        phase="hand_start",
                    )
                    observations.append(comparison)
                    if comparison["status"] == ValidationStatus.CONTRADICTED.value:
                        comparison_context = {
                            key: value
                            for key, value in comparison.items()
                            if key != "status"
                        }
                        diagnostics.append(
                            self._diagnostic(
                                ValidationStatus.CONTRADICTED,
                                "stack_observation_mismatch",
                                "Canonical start disagrees with the retained mathematical carry; carry was not applied.",
                                observation_status=comparison["status"],
                                **comparison_context,
                            )
                        )
            elif carry is not None and carry.occupant_id != occupant:
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.WEAK,
                        "occupant_changed_blocks_carry_forward",
                        "Seat occupant changed; the previous stack cannot seed the new player.",
                        seat_id=seat,
                        previous_occupant=carry.occupant_id,
                        current_occupant=occupant,
                    )
                )
                decision = "blocked_changed_occupant"
            elif carry is not None and not carry.trusted:
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.WEAK,
                        "unresolved_previous_hand_blocks_trusted_carry",
                        "Previous ending stack is retained as evidence but not used as a trusted seed.",
                        seat_id=seat,
                        source_hand_id=carry.source_hand_id,
                    )
                )
                decision = "blocked_untrusted_previous_hand"
            elif carry is not None and carry.trusted:
                selected = carry.stack
                source = "math_carry_forward"
                decision = "trusted_carry_forward"
                if observed is not None:
                    comparison = self.compare_stack_observation(
                        actor=actor,
                        predicted=carry.stack,
                        observed=observed,
                        phase="hand_start",
                    )
                    observations.append(comparison)
                    if comparison["status"] == ValidationStatus.CONTRADICTED.value:
                        comparison_context = {
                            key: value
                            for key, value in comparison.items()
                            if key != "status"
                        }
                        diagnostics.append(
                            self._diagnostic(
                                ValidationStatus.CONTRADICTED,
                                "stack_observation_mismatch",
                                "External stack observation disagrees with the carried mathematical stack.",
                                observation_status=comparison["status"],
                                **comparison_context,
                            )
                        )
            math_starts[actor] = selected
            carry_decisions.append(
                {
                    "seat_id": seat,
                    "actor": actor,
                    "occupant_id": occupant,
                    "decision": decision,
                    "selected_starting_stack": selected,
                    "source": source,
                    "production_observed_stack": observed,
                }
            )

        for actor in sorted(carry_quarantine_players):
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.UNRESOLVED,
                    "math_unclosed_previous_hand_carry_blocked",
                    "The locked Stage-5 value is retained for provenance but excluded from Stage-6 chip math.",
                    actor=actor,
                    source_hand_id=stage6_carry_projection.get("source_hand_id"),
                    canonical_start_rewritten=False,
                )
            )

        validation_input = deepcopy(original)
        validation_input["hh_like_canonical_order"] = [
            {"event": deepcopy(event)} for event in events
        ]
        validation_input["starting_stacks"] = {
            actor: value for actor, value in math_starts.items() if value is not None
        }
        formal = self.validator.validate_hand(validation_input)
        states: dict[str, PlayerChipState] = {}
        player_scoped_uncertainty = {
            str(actor) for actor in uncertain_players if str(actor) in players
        } | carry_quarantine_players
        for actor in players:
            seat = player_to_seat.get(actor)
            decision = next(row for row in carry_decisions if row["actor"] == actor)
            states[actor] = PlayerChipState(
                actor=actor,
                seat_id=seat,
                occupant_id=(occupant_map.get(seat, f"actor:{actor}") if seat is not None else f"actor:{actor}"),
                starting_stack=math_starts.get(actor),
                starting_stack_source=str(decision["source"]),
            )
            if math_starts.get(actor) is None:
                states[actor].unresolved.append({"code": "starting_stack_unknown"})
            if actor in player_scoped_uncertainty:
                states[actor].unresolved.append(
                    {"code": "unresolved_reconstruction_action"}
                )
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.UNRESOLVED,
                        "player_scoped_reconstruction_uncertainty",
                        "An unresolved reconstructed action quarantines only this player's calculated carry.",
                        actor=actor,
                    )
                )

        if initialization:
            initialization_timeline.append({
                "sequence": 7,
                "event": "MATH_STATE_INITIALIZED",
                "hand_id": hand_id,
                "starting_stacks": {
                    actor: value for actor, value in math_starts.items() if value is not None
                },
                "snapshot_status": initialization.get("snapshot_status"),
            })

        event_math: list[dict[str, Any]] = []
        payout_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        supply_injections = 0
        supply_removed = 0
        current_street = "preflop"
        formal_rows = list(formal.get("events") or [])
        for position, row in enumerate(formal_rows):
            canonical = dict(row.get("canonical_event") or {})
            try:
                semantic = SemanticType(str(canonical.get("semantic_type") or "UNKNOWN"))
            except ValueError:
                semantic = SemanticType.UNKNOWN
            actor = str(canonical.get("actor") or "").strip() or None
            amount = _safe_int(canonical.get("amount"))
            street_before_event = current_street
            street_transition = semantic in {
                SemanticType.FLOP,
                SemanticType.TURN,
                SemanticType.RIVER,
            }
            if street_transition:
                current_street = semantic.value.lower()
            street = str(canonical.get("street") or current_street).lower()
            if street not in STREETS:
                street = current_street
            event_ref = row.get("event_ref", position)
            item: dict[str, Any] = {
                "event_position": int(position),
                "event_ref": event_ref,
                "source_frame_index": row.get("source_frame_index"),
                "semantic_type": semantic.value,
                "actor": actor,
                "amount": amount,
                "street": street,
                "formal_status": row.get("status"),
                "applied_delta": 0,
                "stack_before": None,
                "stack_after": None,
                "mathematically_all_in": False,
                "hypothetical": None,
                "betting_round_closed": False,
                "round_close_street": None,
                "pot_math_expected_chips": None,
                "primary_event_id": canonical.get("primary_event_id"),
                "projection_status": canonical.get("projection_status"),
            }
            state = states.get(actor or "")
            if semantic in FORCED_BET_TYPES and state is not None and amount is not None:
                kind = {
                    SemanticType.ANTE: "ante",
                    SemanticType.SMALL_BLIND: "small_blind",
                    SemanticType.BIG_BLIND: "big_blind",
                }[semantic]
                before, after = state.contribute(amount, street="preflop", kind=kind, event_ref=event_ref)
                item.update(applied_delta=-amount, stack_before=before, stack_after=after)
            elif semantic in {
                SemanticType.CALL,
                SemanticType.CALL_ALL_IN,
                SemanticType.BET,
                SemanticType.BET_ALL_IN,
                SemanticType.RAISE_TO,
                SemanticType.RAISE_TO_ALL_IN,
                SemanticType.ALL_IN,
            } and state is not None and not (
                bool(canonical.get("primary"))
                and str(row.get("status")) in {
                    ValidationStatus.CONTRADICTED.value,
                    ValidationStatus.UNRESOLVED.value,
                }
            ):
                action = dict(row.get("action_validation") or {})
                before_contribution = int(action.get("contribution_before") or 0)
                after_contribution = int(action.get("contribution_after") or 0)
                delta = max(0, after_contribution - before_contribution)
                if delta > 0:
                    before, after = state.contribute(delta, street=street, kind="action", event_ref=event_ref)
                    item.update(applied_delta=-delta, stack_before=before, stack_after=after)
                else:
                    item["stack_before"] = state.current_stack
                    item["stack_after"] = state.current_stack
                resolved_text = str(action.get("resolved_semantic_type") or semantic.value)
                try:
                    resolved = SemanticType(resolved_text)
                except ValueError:
                    resolved = semantic
                if resolved in ALL_IN_TYPES:
                    state.all_in = True
                item["mathematically_all_in"] = bool(state.mathematically_all_in)
                if semantic in {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN} and amount is not None and delta == 0:
                    hypothetical_delta = max(0, int(amount) - before_contribution)
                    possible = bool(
                        state.active
                        and not state.folded
                        and (state.current_stack is None or state.current_stack >= hypothetical_delta)
                    )
                    item["hypothetical"] = {
                        "raise_to": int(amount),
                        "contribution_before": before_contribution,
                        "additional_chips": hypothetical_delta,
                        "stack_before": state.current_stack,
                        "stack_after_if_applied": (
                            state.current_stack - hypothetical_delta if state.current_stack is not None else None
                        ),
                        "pot_increase_if_applied": hypothetical_delta,
                        "mathematically_possible": possible,
                        "blocked_by_folded_state": bool(state.folded),
                        "insufficient_stack": bool(
                            state.current_stack is not None and state.current_stack < hypothetical_delta
                        ),
                    }
                if str(row.get("status")) == ValidationStatus.CONTRADICTED.value:
                    if state is not None:
                        state.unresolved.append(
                            {
                                "code": "formal_action_math_contradiction",
                                "event_ref": event_ref,
                            }
                        )
                    diagnostics.append(
                        self._diagnostic(
                            ValidationStatus.CONTRADICTED,
                            "formal_action_math_contradiction",
                            "The canonical action cannot be accepted as trusted chip movement.",
                            event_ref=event_ref,
                            actor=actor,
                            contradictions=deepcopy(row.get("contradictions") or []),
                            hypothetical=deepcopy(item.get("hypothetical")),
                        )
                    )
                elif str(row.get("status")) == ValidationStatus.UNRESOLVED.value:
                    if state is not None:
                        state.unresolved.append(
                            {
                                "code": "formal_action_amount_or_state_unresolved",
                                "event_ref": event_ref,
                            }
                        )
                    diagnostics.append(
                        self._diagnostic(
                            ValidationStatus.UNRESOLVED,
                            "formal_action_amount_or_state_unresolved",
                            "Action contribution is only a mathematical candidate.",
                            event_ref=event_ref,
                            actor=actor,
                        )
                    )
            elif (
                semantic is SemanticType.FOLD
                and state is not None
                and not (
                    bool(canonical.get("primary"))
                    and str(row.get("status")) in {
                        ValidationStatus.CONTRADICTED.value,
                        ValidationStatus.UNRESOLVED.value,
                    }
                )
            ):
                state.folded = True
            elif semantic is SemanticType.UNCALLED_RETURN and state is not None and amount is not None:
                before, after = state.return_chips(amount, event_ref=event_ref)
                item.update(applied_delta=amount, stack_before=before, stack_after=after)
                validation = dict(row.get("return_validation") or {})
                if validation and not bool(validation.get("supported")):
                    diagnostics.append(
                        self._diagnostic(
                            ValidationStatus.CONTRADICTED,
                            "uncalled_return_mismatch",
                            "Return is not equal to the unmatched street contribution.",
                            event_ref=event_ref,
                            **validation,
                        )
                    )
            elif semantic in PAYOUT_TYPES and state is not None and amount is not None:
                before, after = state.receive_payout(amount)
                item.update(applied_delta=amount, stack_before=before, stack_after=after)
                pot_id = "main" if semantic is SemanticType.MAIN_POT_PAYOUT else "side_1"
                payout_rows[pot_id].append({"actor": actor, "amount": amount, "event_ref": event_ref})
            elif semantic is SemanticType.REBUY and state is not None and amount is not None:
                before, after = state.external_change(amount)
                supply_injections += amount
                item.update(applied_delta=amount, stack_before=before, stack_after=after)
                item["boundary_event"] = "external_chip_injection"
            elif semantic is SemanticType.PLAYER_JOINS_TABLE and actor and amount is not None:
                if state is None:
                    seat = player_to_seat.get(actor)
                    state = PlayerChipState(
                        actor=actor,
                        seat_id=seat,
                        occupant_id=(occupant_map.get(seat, f"actor:{actor}") if seat is not None else f"actor:{actor}"),
                        starting_stack=0,
                        starting_stack_source="join_event_fresh_seed",
                    )
                    state.external_change(amount)
                    states[actor] = state
                    supply_injections += amount
                item.update(stack_before=0, stack_after=state.current_stack, applied_delta=amount)
                item["boundary_event"] = "tracked_supply_join"
            elif semantic is SemanticType.PLAYER_LEAVES_TABLE and state is not None:
                if state.current_stack is not None:
                    supply_removed += state.current_stack
                state.active = False
                item.update(stack_before=state.current_stack, stack_after=None)
                item["boundary_event"] = "tracked_supply_leave"
            action_validation = dict(row.get("action_validation") or {})
            betting_before = dict(row.get("betting_before") or {})
            betting_after = dict(row.get("betting_after") or {})
            action_closed_transition = bool(
                betting_after.get("closed")
                and not betting_before.get("closed")
            )
            settlement_event = bool(
                semantic is SemanticType.UNCALLED_RETURN
                or semantic in PAYOUT_TYPES
                or semantic is SemanticType.HAND_FINISHED
            )
            round_closed = bool(
                street_transition
                or action_closed_transition
                or settlement_event
            )
            item["betting_round_closed"] = round_closed
            item["round_close_street"] = (
                street_before_event if street_transition else street
            ) if round_closed else None
            item["pot_math_expected_chips"] = int(
                unattributed_ante
                + sum(player.effective_contribution for player in states.values())
            )
            event_math.append(item)

        if initialization:
            first_applied = next(
                (row for row in event_math if int(row.get("applied_delta") or 0) != 0),
                None,
            )
            initialization_timeline.append({
                "sequence": 8,
                "event": "FIRST_MATH_EVENT_APPLIED",
                "applied": first_applied is not None,
                "event_ref": (first_applied or {}).get("event_ref"),
                "source_frame_index": (first_applied or {}).get("source_frame_index"),
                "semantic_type": (first_applied or {}).get("semantic_type"),
                "actor": (first_applied or {}).get("actor"),
                "amount": (first_applied or {}).get("amount"),
                "applied_delta": (first_applied or {}).get("applied_delta"),
            })

        # Seat-state changes are reused when they were not present in canonical order.
        canonical_refs = {
            (str(item.get("semantic_type")), str(item.get("actor")), item.get("event_ref"))
            for item in event_math
        }
        for offset, event in enumerate(original.get("seat_state_changes") or []):
            event_type = str(event.get("event_type") or "")
            alias = {
                "player_joined": SemanticType.PLAYER_JOINS_TABLE,
                "player_back_in": SemanticType.PLAYER_JOINS_TABLE,
                "player_left": SemanticType.PLAYER_LEAVES_TABLE,
                "player_leaves_table": SemanticType.PLAYER_LEAVES_TABLE,
            }.get(event_type)
            if alias is None:
                continue
            ref = _source_ref(event, 10**6 + offset)
            actor = _actor(event)
            key = (alias.value, str(actor), ref)
            if key in canonical_refs or not actor:
                continue
            amount = _safe_int(event.get("amount") or event.get("stack"))
            state = states.get(actor)
            if alias is SemanticType.PLAYER_LEAVES_TABLE and state is not None:
                if state.current_stack is not None:
                    supply_removed += state.current_stack
                state.active = False
            elif alias is SemanticType.PLAYER_JOINS_TABLE and amount is not None and state is None:
                seat = player_to_seat.get(actor)
                states[actor] = PlayerChipState(
                    actor=actor,
                    seat_id=seat,
                    occupant_id=f"actor:{actor}",
                    starting_stack=0,
                    starting_stack_source="seat_state_join_fresh_seed",
                )
                states[actor].external_change(amount)
                supply_injections += amount

        for state in states.values():
            diagnostics.extend(
                self._diagnostic(
                    ValidationStatus.CONTRADICTED,
                    row["code"],
                    "Player stack equation is impossible for the known seed.",
                    actor=state.actor,
                    **{key: value for key, value in row.items() if key != "code"},
                )
                for row in state.contradictions
            )

        gross = int(
            unattributed_ante
            + sum(state.gross_contribution for state in states.values())
        )
        returns = int(sum(state.returned_chips for state in states.values()))
        net_pot = int(
            unattributed_ante
            + sum(state.effective_contribution for state in states.values())
        )
        payouts = int(sum(state.payouts_received for state in states.values()))
        outstanding = int(net_pot - payouts)
        if outstanding < 0:
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.WEAK,
                    "payouts_exceed_incomplete_contribution_ledger",
                    "Observed payouts exceed the retained contribution stream; missing actions remain unresolved and no chips are invented.",
                    net_pot=net_pot,
                    payouts=payouts,
                    excess=abs(outstanding),
                )
            )
        elif completed and payouts > 0 and payouts != net_pot:
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.WEAK,
                    "incomplete_settlement_or_return_stream",
                    "Observed payouts do not close the retained contribution stream; a missing payout or uncalled return remains unresolved.",
                    net_pot=net_pot,
                    payouts=payouts,
                    outstanding_pot=outstanding,
                )
            )

        initial_known = [state.starting_stack for state in states.values()]
        active_current = [state.current_stack for state in states.values() if state.active]
        conservation_checkable = bool(
            unattributed_ante == 0
            and
            initial_known and all(value is not None for value in initial_known)
            and all(value is not None for value in active_current)
        )
        expected_supply = (
            int(sum(int(value) for value in initial_known if value is not None) + supply_injections - supply_removed)
            if conservation_checkable else None
        )
        actual_supply = (
            int(sum(int(value) for value in active_current if value is not None) + outstanding)
            if conservation_checkable else None
        )
        conservation_matches = (
            expected_supply == actual_supply if conservation_checkable else None
        )
        if conservation_checkable and not conservation_matches:
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.CONTRADICTED,
                    "chip_conservation_contradiction",
                    "Tracked stacks plus outstanding pots do not equal the boundary-adjusted supply.",
                    expected_supply=expected_supply,
                    actual_supply=actual_supply,
                    difference=int(actual_supply - expected_supply),
                )
            )

        if completed and payouts == 0 and net_pot > 0 and bool((original.get("lifecycle") or {}).get("hand_closed")):
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.WEAK,
                    "completed_hand_payout_not_observed",
                    "The hand closed with an outstanding pot and no observed payout.",
                    outstanding_pot=outstanding,
                )
            )

        ending_observed = self._observations_by_actor(ending_stack_observations or {}, seat_map)
        for actor, observed in ending_observed.items():
            state = states.get(actor)
            comparison = self.compare_stack_observation(
                actor=actor,
                predicted=state.current_stack if state else None,
                observed=_safe_int(observed),
                phase="hand_end",
            )
            observations.append(comparison)
            if comparison["status"] == ValidationStatus.CONTRADICTED.value:
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.CONTRADICTED,
                        "ending_stack_observation_mismatch",
                        "External ending stack does not match continuous accounting.",
                        **comparison,
                    )
                )

        pots = self._pot_slices(
            states,
            payout_rows,
            unattributed_ante_chips=unattributed_ante,
        )
        pots_by_id = {str(pot.get("pot_id")): pot for pot in pots}
        for pot_id, rows in payout_rows.items():
            if pot_id not in pots_by_id:
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.CONTRADICTED,
                        "payout_for_unknown_pot",
                        "Observed payout references a pot not supported by contributions.",
                        pot_id=pot_id,
                        payouts=[dict(row) for row in rows],
                    )
                )
        if completed and payouts > 0 and payouts == net_pot:
            for pot in pots:
                pot_id = str(pot.get("pot_id") or "")
                observed_total = sum(
                    int(row.get("amount") or 0)
                    for row in payout_rows.get(pot_id, ())
                )
                expected_total = int(pot.get("amount") or 0)
                if observed_total != expected_total:
                    diagnostics.append(
                        self._diagnostic(
                            ValidationStatus.CONTRADICTED,
                            "pot_payout_amount_mismatch",
                            "Completed-hand payout does not equal the exact eligible pot.",
                            pot_id=pot_id,
                            expected=expected_total,
                            observed=observed_total,
                        )
                    )
                eligible = set(pot.get("eligible_players") or [])
                for payout in payout_rows.get(pot_id, ()):
                    recipient = str(payout.get("actor") or "")
                    if recipient and recipient not in eligible:
                        diagnostics.append(
                            self._diagnostic(
                                ValidationStatus.CONTRADICTED,
                                "ineligible_pot_recipient",
                                "Payout recipient is not eligible for this pot.",
                                pot_id=pot_id,
                                actor=recipient,
                                eligible_players=sorted(eligible),
                            )
                        )

        pot_observation_rows = list(original.get("pot_observations") or [])
        if not pot_observation_rows:
            pot_observation_rows = list(
                ((original.get("table_anchor_signals") or {}).get("pot_observations") or [])
            )
        pot_round_checkpoints = [
            {
                "event_position": row.get("event_position"),
                "source_frame_index": row.get("source_frame_index"),
                "street": row.get("round_close_street"),
                "pot_math_expected_chips": row.get("pot_math_expected_chips"),
            }
            for row in event_math
            if bool(row.get("betting_round_closed"))
            and str(row.get("round_close_street") or "") in STREETS
        ]
        pot_reconciliations: list[dict[str, Any]] = []
        for observation in pot_observation_rows:
            if not isinstance(observation, Mapping):
                continue
            observed_street = str(observation.get("street") or "").strip().lower()
            if observed_street not in STREETS:
                observed_street = "preflop"
            observed_frame = _safe_int(observation.get("source_frame_index"))
            candidates = [
                row
                for row in pot_round_checkpoints
                if str(row.get("street") or "") == observed_street
            ]
            if observed_frame is not None:
                before_or_at = [
                    row
                    for row in candidates
                    if _safe_int(row.get("source_frame_index")) is not None
                    and int(_safe_int(row.get("source_frame_index")) or 0)
                    <= int(observed_frame)
                ]
                # Never compare an early visual observation with a future
                # round-close checkpoint from the same street.
                candidates = before_or_at
            checkpoint = candidates[-1] if candidates else None
            expected_math = (
                _safe_int(checkpoint.get("pot_math_expected_chips"))
                if checkpoint is not None
                else None
            )
            if expected_math is None:
                street_events = [
                    row
                    for row in event_math
                    if str(row.get("street") or "") == observed_street
                    and (
                        observed_frame is None
                        or _safe_int(row.get("source_frame_index")) is not None
                        and int(_safe_int(row.get("source_frame_index")) or 0)
                        <= int(observed_frame)
                    )
                ]
                if street_events:
                    expected_math = _safe_int(
                        street_events[-1].get("pot_math_expected_chips")
                    )
            reconciled = reconcile_pot_mapping(
                observation,
                pot_math_expected_chips=expected_math,
                betting_round_closed=bool(
                    observation.get("betting_round_closed")
                    and checkpoint is not None
                ),
                hand_id=hand_id,
                street=observed_street,
            )
            reconciled["source_frame_index"] = observed_frame
            reconciled["merge_frame_pos"] = _safe_int(
                observation.get("merge_frame_pos")
            )
            pot_reconciliations.append(reconciled)
            contribution_conflict = bool(
                reconciled.get("pot_reconciliation_status")
                == PotReconciliationStatus.CONTRADICTED.value
                and any(
                    str(row.get("code")) == "POT_CONTRIBUTION_CONFLICT"
                    for row in reconciled.get("diagnostics") or []
                )
            )
            if contribution_conflict:
                comparison_is_closed = bool(
                    reconciled.get("betting_round_closed")
                    and not reconciled.get("comparison_deferred")
                )
                difference = _safe_int(reconciled.get("difference_chips"))
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.WEAK,
                        (
                            "POT_BELOW_LEDGER_MISSING_RETURN_UNRESOLVED"
                            if comparison_is_closed
                            and difference is not None
                            and difference < 0
                            else "POT_EXCEEDS_INCOMPLETE_CONTRIBUTION_LEDGER"
                            if comparison_is_closed
                            else "OPEN_ROUND_POT_COMPARISON_DEFERRED"
                        ),
                        (
                            "Closed visual pot is below the retained contribution ledger; a missing uncalled return remains unresolved."
                            if comparison_is_closed
                            and difference is not None
                            and difference < 0
                            else "Closed visual pot exceeds the retained contribution ledger; missing actions remain unresolved."
                            if comparison_is_closed
                            else "Open-round pot observation cannot contradict an incomplete contribution ledger; comparison remains diagnostic."
                        ),
                        expected_math=reconciled.get("pot_math_expected_chips"),
                        top_observed=reconciled.get("pot_top_observed_chips"),
                        center_observed=reconciled.get("pot_center_observed_chips"),
                        difference=reconciled.get("difference_chips"),
                        street=observed_street,
                        source_frame_index=observed_frame,
                        comparison_deferred=not comparison_is_closed,
                        ledger_overwritten=False,
                        invented_actions=False,
                    )
                )
        math_status = self._status_from_diagnostics(diagnostics, states)
        blocking_statuses = {
            ValidationStatus.WEAK.value,
            ValidationStatus.UNRESOLVED.value,
            ValidationStatus.CONTRADICTED.value,
        }
        player_diagnostic_blockers = {
            str((row.get("context") or {}).get("actor") or "")
            for row in diagnostics
            if str(row.get("status") or "") in blocking_statuses
            and str((row.get("context") or {}).get("actor") or "") in states
        }
        global_carry_blockers = [
            row
            for row in diagnostics
            if str(row.get("status") or "") in blocking_statuses
            and str(row.get("code") or "") == "chip_conservation_contradiction"
        ]
        carry_output: list[dict[str, Any]] = []
        for state in states.values():
            if state.seat_id is None or not state.active:
                continue
            player_trusted = bool(
                state.current_stack is not None
                and not state.contradictions
                and not state.unresolved
                and state.actor not in player_diagnostic_blockers
                and not global_carry_blockers
            )
            carry = CarryState(
                seat_id=state.seat_id,
                actor=state.actor,
                occupant_id=state.occupant_id,
                stack=state.current_stack,
                source_hand_id=hand_id,
                trusted=player_trusted,
                block_reason=(
                    None
                    if player_trusted
                    else "MATH_UNCLOSED_PREVIOUS_HAND_CARRY_BLOCKED"
                    if state.unresolved
                    else math_status.value
                ),
            )
            self._carry_by_seat[state.seat_id] = carry
            carry_output.append(
                {
                    "seat_id": state.seat_id,
                    "actor": state.actor,
                    "occupant_id": state.occupant_id,
                    "predicted_next_starting_stack": state.current_stack,
                    "trusted": carry.trusted,
                    "block_reason": carry.block_reason,
                }
            )
        trusted_carry = bool(
            carry_output and all(bool(row.get("trusted")) for row in carry_output)
        )

        checkpoint_reasons = self._checkpoint_reasons(diagnostics, carry_decisions)
        predicted_by_seat = {
            int(state.seat_id): int(state.current_stack)
            for state in states.values()
            if state.seat_id is not None and state.active and state.current_stack is not None
        }
        checkpoint_request = None
        if completed:
            request = self.checkpoint_policy.on_hand_completed(
                hand_id=hand_id,
                predicted_stacks=predicted_by_seat,
                occupant_map={
                    int(state.seat_id): state.occupant_id
                    for state in states.values()
                    if state.seat_id is not None and state.active
                },
                reasons=checkpoint_reasons,
                budget_available=budget_available,
            )
            checkpoint_request = request.to_dict() if request else None
            if (
                request is not None
                and request.status == "REQUESTED"
                and self.enable_checkpoint_hook
                and self.checkpoint_hook is not None
            ):
                # The hook is opt-in.  The default shadow path never performs I/O.
                hook_result = self.checkpoint_hook(deepcopy(request.payload))
                checkpoint_request["hook_result"] = deepcopy(hook_result)
                checkpoint_request["payload"]["provider_invoked"] = True

        latest_pot_reconciliation = (
            pot_reconciliations[-1]
            if pot_reconciliations
            else reconcile_pot_mapping(
                {},
                pot_math_expected_chips=net_pot,
                betting_round_closed=bool(completed),
                hand_id=hand_id,
                street=current_street,
            )
        )
        projection_table = deepcopy(primary_projection.get("projection_table") or [])
        math_by_primary_id = {
            str(row.get("primary_event_id")): row
            for row in event_math
            if str(row.get("primary_event_id") or "")
        }
        running_before = unattributed_ante
        for event_row in event_math:
            event_row["ledger_before"] = running_before
            running_before = int(event_row.get("pot_math_expected_chips") or running_before)
            event_row["ledger_after"] = running_before
            canonical = next(
                (
                    dict(formal_row.get("canonical_event") or {})
                    for formal_row in formal_rows
                    if formal_row.get("event_ref") == event_row.get("event_ref")
                ),
                {},
            )
            event_row["primary_event_id"] = canonical.get("primary_event_id")
        math_by_primary_id = {
            str(row.get("primary_event_id")): row
            for row in event_math
            if str(row.get("primary_event_id") or "")
        }
        for row in projection_table:
            applied = math_by_primary_id.get(str(row.get("primary_event_id") or ""))
            if applied is not None:
                row["ledger_before"] = applied.get("ledger_before")
                row["ledger_after"] = applied.get("ledger_after")
                if str(applied.get("formal_status")) in {
                    ValidationStatus.CONTRADICTED.value,
                    ValidationStatus.UNRESOLVED.value,
                }:
                    row["projection_status"] = (
                        "REJECTED_CONTRADICTED"
                        if str(applied.get("formal_status")) == ValidationStatus.CONTRADICTED.value
                        else "REJECTED_UNRESOLVED"
                    )
        report = {
            "layer": MATH_LAYER_NAME,
            "version": MATH_LAYER_VERSION,
            "mode": "shadow_diagnostic",
            "authority": False,
            "production_mutation": False,
            "production_stack_reads_disabled": False,
            "gpt_api_calls": 0,
            "hand_id": hand_id,
            "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
            "stage6_effective_reconstruction_stack_view": deepcopy(
                stage6_stack_view
            ),
            "math_start_state": {
                "seat_to_player": deepcopy(canonical_start.get("seat_to_player") or {}),
                "starting_stacks_pre_forced": deepcopy(
                    canonical_start.get("starting_stacks_pre_forced") or {}
                ),
                "monetary_calculation_stacks": deepcopy(math_starts),
                "forced_bets": deepcopy(canonical_start.get("forced_bets") or []),
                "ante": deepcopy(canonical_start.get("ante") or {}),
                "small_blind": deepcopy(canonical_start.get("small_blind") or {}),
                "big_blind": deepcopy(canonical_start.get("big_blind") or {}),
                "active_players": list(canonical_start.get("active_players") or []),
                "button_seat": canonical_start.get("button_seat"),
                "positions": deepcopy(canonical_start.get("positions") or {}),
            },
            "first_hand_initialization": (
                {**initialization, "timeline": initialization_timeline}
                if initialization else None
            ),
            "math_status": math_status.value,
            "pot_math_expected_chips": latest_pot_reconciliation.get(
                "pot_math_expected_chips"
            ),
            "pot_top_observed_chips": latest_pot_reconciliation.get(
                "pot_top_observed_chips"
            ),
            "pot_top_confidence": latest_pot_reconciliation.get(
                "pot_top_confidence", 0.0
            ),
            "pot_center_observed_chips": latest_pot_reconciliation.get(
                "pot_center_observed_chips"
            ),
            "pot_center_confidence": latest_pot_reconciliation.get(
                "pot_center_confidence", 0.0
            ),
            "pot_reconciliation_status": latest_pot_reconciliation.get(
                "pot_reconciliation_status"
            ),
            "pot_evidence_source": latest_pot_reconciliation.get(
                "pot_evidence_source"
            ),
            "pot_reconciliations": pot_reconciliations,
            "pot_round_checkpoints": pot_round_checkpoints,
            "starting_stack_decisions": carry_decisions,
            "players": {actor: state.public() for actor, state in sorted(states.items())},
            "events": event_math,
            "ledger_event_source": primary_projection.get("authoritative_source"),
            "primary_action_projection": projection_table,
            "settlement_projection": deepcopy(
                primary_projection.get("settlement_projection") or []
            ),
            "ante_pool": ante_pool,
            "accounting": {
                "gross_contributions": gross,
                "total_returns": returns,
                "net_pot": net_pot,
                "payout_total": payouts,
                "outstanding_pot": outstanding,
                "payout_matches_net_pot": bool(payouts == 0 or payouts == net_pot),
                "payouts": {key: list(value) for key, value in sorted(payout_rows.items())},
                "pots": pots,
            },
            "chip_conservation": {
                "checkable": conservation_checkable,
                "known_initial_supply": (
                    sum(int(value) for value in initial_known if value is not None)
                    if conservation_checkable else None
                ),
                "external_injections": int(supply_injections),
                "tracked_supply_removed": int(supply_removed),
                "expected_tracked_supply": expected_supply,
                "active_stacks_plus_outstanding_pots": actual_supply,
                "matches": conservation_matches,
                "boundary_events_are_legal_supply_changes": True,
            },
            "stack_observations": observations,
            "diagnostics": diagnostics,
            "carry_forward": {
                "safe": bool(trusted_carry),
                "players": carry_output,
            },
            "checkpoint_request": checkpoint_request,
            "formal_validation_summary": {
                "overall_status": formal.get("overall_status"),
                "status_counts": deepcopy(formal.get("status_counts") or {}),
                "raw_evidence_preserved": bool(formal.get("raw_evidence_preserved", False)),
            },
            "raw_canonical_production_unchanged": original == dict(hand),
        }
        self.hand_reports.append(report)
        return report

    @staticmethod
    def _diagnostic(
        status: ValidationStatus,
        code: str,
        message: str,
        **context: Any,
    ) -> dict[str, Any]:
        return {
            "status": status.value,
            "code": str(code),
            "message": str(message),
            "context": context,
        }

    @staticmethod
    def _seat_map(hand: Mapping[str, Any], players: Sequence[str]) -> dict[int, str]:
        result: dict[int, str] = {}
        raw = hand.get("seat_map") or {}
        if isinstance(raw, Mapping):
            for seat, actor in raw.items():
                parsed = _safe_int(seat)
                name = str(actor or "").strip()
                if parsed is not None and name:
                    result[int(parsed)] = name
        occupied = set(result.values())
        next_seat = max(result.keys(), default=0) + 1
        for actor in players:
            if actor not in occupied:
                result[next_seat] = actor
                next_seat += 1
        return result

    @staticmethod
    def _occupant_id(seat: int, actor: str, occupant_ids: Mapping[Any, str]) -> str:
        explicit = occupant_ids.get(seat, occupant_ids.get(str(seat), occupant_ids.get(actor)))
        return str(explicit).strip() if explicit is not None and str(explicit).strip() else f"seat:{seat}:nick:{actor}"

    @staticmethod
    def _observations_by_actor(
        observations: Mapping[Any, int], seat_map: Mapping[int, str]
    ) -> dict[str, int | None]:
        result: dict[str, int | None] = {}
        for key, value in observations.items():
            seat = _safe_int(key)
            actor = seat_map.get(seat) if seat is not None else str(key)
            if actor:
                result[str(actor)] = _safe_int(value)
        return result

    @staticmethod
    def _pot_slices(
        states: Mapping[str, PlayerChipState],
        payouts: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        unattributed_ante_chips: int = 0,
    ) -> list[dict[str, Any]]:
        contributions = {
            actor: state.effective_contribution
            for actor, state in states.items()
            if state.effective_contribution > 0
        }
        levels = sorted(set(contributions.values()))
        previous = 0
        raw_layers: list[dict[str, Any]] = []
        for level in levels:
            contributors = sorted(actor for actor, value in contributions.items() if value >= level)
            amount = int((level - previous) * len(contributors))
            if amount <= 0:
                previous = level
                continue
            raw_layers.append(
                {
                    "cap": int(level),
                    "amount": amount,
                    "contributors": contributors,
                    "eligible_players": [
                        actor for actor in contributors if not states[actor].folded
                    ],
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
        ante_chips = max(0, int(unattributed_ante_chips or 0))
        if ante_chips:
            if not merged_layers:
                contributors = sorted(states)
                merged_layers.append({
                    "cap": 0,
                    "amount": ante_chips,
                    "contributors": contributors,
                    "eligible_players": [
                        actor for actor in contributors if not states[actor].folded
                    ],
                })
            else:
                merged_layers[0]["amount"] = int(
                    merged_layers[0].get("amount") or 0
                ) + ante_chips
        pots: list[dict[str, Any]] = []
        for index, layer in enumerate(merged_layers):
            pot_id = "main" if index == 0 else f"side_{index}"
            pots.append(
                {
                    **layer,
                    "pot_id": pot_id,
                    "payouts": [dict(row) for row in payouts.get(pot_id, ())],
                }
            )
        return pots

    @staticmethod
    def _status_from_diagnostics(
        diagnostics: Sequence[Mapping[str, Any]],
        states: Mapping[str, PlayerChipState],
    ) -> MathStatus:
        status = MathStatus.MATH_CLOSED
        for diagnostic in diagnostics:
            value = str(diagnostic.get("status"))
            if value == ValidationStatus.CONTRADICTED.value:
                status = _worst_math_status(status, MathStatus.MATH_CONTRADICTED)
            elif value == ValidationStatus.UNRESOLVED.value:
                status = _worst_math_status(status, MathStatus.MATH_UNRESOLVED)
            elif value == ValidationStatus.WEAK.value:
                status = _worst_math_status(status, MathStatus.MATH_WEAK)
        if any(state.current_stack is None for state in states.values()):
            status = _worst_math_status(status, MathStatus.MATH_WEAK)
        return status

    @staticmethod
    def _checkpoint_reasons(
        diagnostics: Sequence[Mapping[str, Any]],
        carry_decisions: Sequence[Mapping[str, Any]],
    ) -> list[str]:
        reasons: set[str] = set()
        code_to_reason = {
            "chip_conservation_contradiction": "chip_conservation_contradiction",
            "payouts_exceed_net_pot": "pot_accounting_contradiction",
            "stack_observation_mismatch": "strong_ocr_math_conflict",
            "ending_stack_observation_mismatch": "unexplained_stack_delta",
            "formal_action_amount_or_state_unresolved": "unresolved_previous_hand",
            "occupant_changed_blocks_carry_forward": "new_or_changed_occupant",
        }
        for diagnostic in diagnostics:
            code = str(diagnostic.get("code") or "")
            if code in code_to_reason:
                reasons.add(code_to_reason[code])
            elif str(diagnostic.get("status")) == ValidationStatus.CONTRADICTED.value:
                reasons.add("math_contradiction")
            elif str(diagnostic.get("status")) == ValidationStatus.UNRESOLVED.value:
                reasons.add("unresolved_previous_hand")
        if any(row.get("decision") == "blocked_changed_occupant" for row in carry_decisions):
            reasons.add("new_or_changed_occupant")
        return sorted(reasons)

    def public(self) -> dict[str, Any]:
        return {
            "layer": MATH_LAYER_NAME,
            "version": MATH_LAYER_VERSION,
            "mode": "shadow_diagnostic",
            "hands": deepcopy(self.hand_reports),
            "checkpoint_policy": self.checkpoint_policy.public(),
            "hypotheses": deepcopy(self._hypotheses),
            "production_mutation": False,
            "gpt_api_calls": 0,
        }


__all__ = [
    "AmountInferenceEngine",
    "CheckpointPolicy",
    "CheckpointRequest",
    "ContinuousChipAccountingEngine",
    "HypothesisChipConstraints",
    "KnownChipEvent",
    "MATH_LAYER_NAME",
    "MATH_LAYER_VERSION",
    "MathStatus",
    "PlayerChipState",
    "TrustedChipAnchor",
    "build_stage6_effective_reconstruction_stack_view",
]

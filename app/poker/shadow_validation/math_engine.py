"""Continuous, shadow-only chip accounting for assembled PokerDom hands.

The engine consumes the existing canonical event stream and the existing
formal betting validator.  It never reparses chat, mutates an assembled hand,
or promotes a mathematical candidate into a production event.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence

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
        completed: bool = True,
        budget_available: bool = True,
    ) -> dict[str, Any]:
        original = deepcopy(dict(hand))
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
        observed_starts.update(self._observations_by_actor(stack_observations or {}, seat_map))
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
            selected = observed
            source = "production_observation" if observed is not None else "unknown"
            decision = "fresh_seed"
            if carry is not None and carry.occupant_id != occupant:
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

        validation_input = deepcopy(original)
        validation_input["hh_like_canonical_order"] = [
            {"event": deepcopy(event)} for event in events
        ]
        validation_input["starting_stacks"] = {
            actor: value for actor, value in math_starts.items() if value is not None
        }
        formal = self.validator.validate_hand(validation_input)
        states: dict[str, PlayerChipState] = {}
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
                    ValidationStatus.CONTRADICTED,
                    "payouts_exceed_net_pot",
                    "Observed payouts create chips beyond effective contributions.",
                    net_pot=net_pot,
                    payouts=payouts,
                    excess=abs(outstanding),
                )
            )
        elif completed and payouts > 0 and payouts != net_pot:
            diagnostics.append(
                self._diagnostic(
                    ValidationStatus.CONTRADICTED,
                    "pot_accounting_contradiction",
                    "Completed-hand payouts do not equal effective contributions.",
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

        pots = self._pot_slices(states, payout_rows)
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
        if completed and payouts > 0:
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
                if before_or_at:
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
            if (
                reconciled.get("pot_reconciliation_status")
                == PotReconciliationStatus.CONTRADICTED.value
                and any(
                    str(row.get("code")) == "POT_CONTRIBUTION_CONFLICT"
                    for row in reconciled.get("diagnostics") or []
                )
            ):
                diagnostics.append(
                    self._diagnostic(
                        ValidationStatus.CONTRADICTED,
                        "POT_CONTRIBUTION_CONFLICT",
                        "Closed-round visual pot disagrees with the contribution ledger; the ledger was not rewritten.",
                        expected_math=reconciled.get("pot_math_expected_chips"),
                        top_observed=reconciled.get("pot_top_observed_chips"),
                        center_observed=reconciled.get("pot_center_observed_chips"),
                        difference=reconciled.get("difference_chips"),
                        street=observed_street,
                        source_frame_index=observed_frame,
                        ledger_overwritten=False,
                        invented_actions=False,
                    )
                )
        math_status = self._status_from_diagnostics(diagnostics, states)
        trusted_carry = math_status is MathStatus.MATH_CLOSED
        carry_output: list[dict[str, Any]] = []
        for state in states.values():
            if state.seat_id is None or not state.active:
                continue
            carry = CarryState(
                seat_id=state.seat_id,
                actor=state.actor,
                occupant_id=state.occupant_id,
                stack=state.current_stack,
                source_hand_id=hand_id,
                trusted=bool(trusted_carry and state.current_stack is not None),
                block_reason=None if trusted_carry else math_status.value,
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
    "MATH_LAYER_NAME",
    "MATH_LAYER_VERSION",
    "MathStatus",
    "PlayerChipState",
]

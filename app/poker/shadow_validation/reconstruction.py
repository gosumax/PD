"""Consequence-based recovery of missing voluntary betting actions.

This resolver operates over :class:`BettingRound`; it is not a second poker
engine. Every candidate is applied to a cloned formal betting state and
survives only when direct evidence and the downstream consequence agree.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

from .betting import BettingRound
from .math_engine import (
    AmountInferenceEngine,
    ContinuousChipAccountingEngine,
    HypothesisChipConstraints,
)
from .models import ActionValidation, SemanticType, ValidationStatus


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


class ActionResolutionStatus(str, Enum):
    DIRECT_VISUAL = "DIRECT_VISUAL"
    DIRECT_PRIMARY = "DIRECT_PRIMARY"
    DERIVED_RULES = "DERIVED_RULES"
    DERIVED_MATH = "DERIVED_MATH"
    DERIVED_MULTI_EVIDENCE = "DERIVED_MULTI_EVIDENCE"
    UNRESOLVED = "UNRESOLVED"
    CONTRADICTED = "CONTRADICTED"
    REJECTED_ILLEGAL = "REJECTED_ILLEGAL"


class ActionResolutionReason(str, Enum):
    DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE = (
        "DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE"
    )
    DERIVED_FOLD_FROM_UNCHANGED_STACK_AND_UNCONTESTED_END = (
        "DERIVED_FOLD_FROM_UNCHANGED_STACK_AND_UNCONTESTED_END"
    )
    DERIVED_FOLD_FROM_UNCALLED_RETURN_AND_UNCONTESTED_END = (
        "DERIVED_FOLD_FROM_UNCALLED_RETURN_AND_UNCONTESTED_END"
    )
    DERIVED_CHECK_FROM_UNCHANGED_STACK_AND_STREET_CLOSE = (
        "DERIVED_CHECK_FROM_UNCHANGED_STACK_AND_STREET_CLOSE"
    )
    DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED = (
        "DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED"
    )
    DERIVED_AUTO_FOLD_SITOUT_FACING_BET = (
        "DERIVED_AUTO_FOLD_SITOUT_FACING_BET"
    )
    DERIVED_ALL_IN_FROM_ZERO_REMAINING_STACK = (
        "DERIVED_ALL_IN_FROM_ZERO_REMAINING_STACK"
    )
    DERIVED_ACTION_FROM_CONTRIBUTION_AND_DOWNSTREAM_CONSEQUENCE = (
        "DERIVED_ACTION_FROM_CONTRIBUTION_AND_DOWNSTREAM_CONSEQUENCE"
    )
    REJECTED_RAISE_MISSING_REQUIRED_RESPONSE = (
        "REJECTED_RAISE_MISSING_REQUIRED_RESPONSE"
    )
    REJECTED_FOLD_CONTRADICTS_STREET_APPEARANCE = (
        "REJECTED_FOLD_CONTRADICTS_STREET_APPEARANCE"
    )
    REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION = (
        "REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION"
    )
    REJECTED_UNCALLED_RETURN_MISMATCH = "REJECTED_UNCALLED_RETURN_MISMATCH"
    REJECTED_ACTION_CONTRADICTS_STACK = "REJECTED_ACTION_CONTRADICTS_STACK"
    REJECTED_ACTION_CONTRADICTS_CONTRIBUTION = (
        "REJECTED_ACTION_CONTRADICTS_CONTRIBUTION"
    )
    REJECTED_ACTION_ILLEGAL = "REJECTED_ACTION_ILLEGAL"
    UNRESOLVED_INSUFFICIENT_EVIDENCE = "UNRESOLVED_INSUFFICIENT_EVIDENCE"
    UNRESOLVED_MULTIPLE_LEGAL_HYPOTHESES = (
        "UNRESOLVED_MULTIPLE_LEGAL_HYPOTHESES"
    )
    DERIVED_MAXIMAL_COMMON_LEGAL_PREFIX = (
        "DERIVED_MAXIMAL_COMMON_LEGAL_PREFIX"
    )
    CONTRADICTED_NO_LEGAL_HYPOTHESIS = "CONTRADICTED_NO_LEGAL_HYPOTHESIS"
    MATH_UNIQUE_SURVIVOR = "MATH_UNIQUE_SURVIVOR"
    MATH_MULTIPLE_SURVIVORS = "MATH_MULTIPLE_SURVIVORS"
    MATH_ZERO_SURVIVORS = "MATH_ZERO_SURVIVORS"


class DownstreamConsequence(str, Enum):
    NEXT_STREET = "NEXT_STREET"
    UNCONTESTED_HAND_END = "UNCONTESTED_HAND_END"


class ReconstructionStopReason(str, Enum):
    NO_PROGRESS = "NO_PROGRESS"
    ROUND_CLOSED = "ROUND_CLOSED"
    HAND_CLOSED = "HAND_CLOSED"
    ITERATION_LIMIT = "ITERATION_LIMIT"


@dataclass(frozen=True)
class ActionEvidence:
    actor: str
    seat: int | None = None
    semantic_type: SemanticType | None = None
    semantic_confirmed: bool = False
    stack_before: int | None = None
    stack_after: int | None = None
    stack_delta: int | None = None
    stack_confirmed: bool = False
    contribution_after: int | None = None
    sizing_total: int | None = None
    candidate_totals: tuple[int, ...] = ()
    ledger_contribution_after: int | None = None
    pot_contribution_after: int | None = None
    downstream_call_target: int | None = None
    final_contribution_after: int | None = None
    next_hand_contribution_after: int | None = None
    uncalled_return_after: int | None = None
    sizing_confidence: float = 0.0
    action_roi_changed: bool = False
    visual_all_in: bool = False
    source_frame_index: int | None = None
    merge_frame_pos: int | None = None
    evidence: tuple[str, ...] = ()
    seat_state: str = "ACTIVE"
    seat_status_confirmed: bool = False
    seat_status_confidence: float = 0.0
    seat_status_source_frames: tuple[int, ...] = ()

    @classmethod
    def from_mapping(cls, actor: str, value: Mapping[str, Any]) -> "ActionEvidence":
        def integer(key: str) -> int | None:
            raw = value.get(key)
            if raw is None or isinstance(raw, bool):
                return None
            try:
                return int(round(float(raw)))
            except (TypeError, ValueError):
                return None

        semantic_raw = str(
            value.get("semantic_type")
            or value.get("semantic_action")
            or ""
        ).upper()
        try:
            semantic = SemanticType(semantic_raw) if semantic_raw else None
        except ValueError:
            semantic = None

        return cls(
            actor=str(actor),
            seat=integer("seat"),
            semantic_type=semantic,
            semantic_confirmed=bool(value.get("semantic_confirmed")),
            stack_before=integer("stack_before"),
            stack_after=integer("stack_after"),
            stack_delta=integer("stack_delta"),
            stack_confirmed=bool(value.get("stack_confirmed")),
            contribution_after=integer("contribution_after"),
            sizing_total=integer("sizing_total"),
            candidate_totals=tuple(
                int(item)
                for item in value.get("candidate_totals") or ()
                if isinstance(item, (int, float)) and not isinstance(item, bool)
            ),
            ledger_contribution_after=integer("ledger_contribution_after"),
            pot_contribution_after=integer("pot_contribution_after"),
            downstream_call_target=integer("downstream_call_target"),
            final_contribution_after=integer("final_contribution_after"),
            next_hand_contribution_after=integer(
                "next_hand_contribution_after"
            ),
            uncalled_return_after=integer("uncalled_return_after"),
            sizing_confidence=float(value.get("sizing_confidence") or 0.0),
            action_roi_changed=bool(value.get("action_roi_changed")),
            visual_all_in=bool(value.get("visual_all_in")),
            source_frame_index=integer("source_frame_index"),
            merge_frame_pos=integer("merge_frame_pos"),
            evidence=tuple(str(item) for item in value.get("evidence") or ()),
            seat_state=str(value.get("seat_state") or "ACTIVE").upper(),
            seat_status_confirmed=bool(value.get("seat_status_confirmed")),
            seat_status_confidence=float(
                value.get("seat_status_confidence") or 0.0
            ),
            seat_status_source_frames=tuple(
                int(item)
                for item in value.get("seat_status_source_frames") or ()
                if isinstance(item, (int, float)) and not isinstance(item, bool)
            ),
        )

    @property
    def has_independent_evidence(self) -> bool:
        return bool(
            self.stack_confirmed
            or (self.semantic_confirmed and self.semantic_type is not None)
            or self.contribution_after is not None
            or self.sizing_total is not None
            or bool(self.candidate_totals)
            or self.ledger_contribution_after is not None
            or self.pot_contribution_after is not None
            or self.downstream_call_target is not None
            or self.final_contribution_after is not None
            or self.next_hand_contribution_after is not None
            or self.visual_all_in
            or self.seat_status_confirmed
        )

    def public(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "seat": self.seat,
            "semantic_type": (
                self.semantic_type.value
                if self.semantic_type is not None
                else None
            ),
            "semantic_confirmed": self.semantic_confirmed,
            "stack_before": self.stack_before,
            "stack_after": self.stack_after,
            "stack_delta": self.stack_delta,
            "stack_confirmed": self.stack_confirmed,
            "contribution_after": self.contribution_after,
            "sizing_total": self.sizing_total,
            "candidate_totals": list(self.candidate_totals),
            "ledger_contribution_after": self.ledger_contribution_after,
            "pot_contribution_after": self.pot_contribution_after,
            "downstream_call_target": self.downstream_call_target,
            "final_contribution_after": self.final_contribution_after,
            "next_hand_contribution_after": (
                self.next_hand_contribution_after
            ),
            "uncalled_return_after": self.uncalled_return_after,
            "sizing_confidence": round(float(self.sizing_confidence), 6),
            "action_roi_changed": self.action_roi_changed,
            "visual_all_in": self.visual_all_in,
            "source_frame_index": self.source_frame_index,
            "merge_frame_pos": self.merge_frame_pos,
            "evidence": list(self.evidence),
            "seat_state": self.seat_state,
            "seat_status_confirmed": self.seat_status_confirmed,
            "seat_status_confidence": round(
                float(self.seat_status_confidence), 6
            ),
            "seat_status_source_frames": list(self.seat_status_source_frames),
        }


@dataclass(frozen=True)
class ActionHypothesis:
    actor: str
    seat: int | None
    semantic_type: SemanticType
    amount_for_model: int | None
    incremental_amount: int
    contribution_before: int
    contribution_after: int
    current_bet_before: int
    owed_before: int
    stack_before: int | None
    stack_after: int | None
    evidence: tuple[str, ...] = ()
    automatic: bool = False
    seat_state: str | None = None
    reason_code: str | None = None

    @property
    def all_in(self) -> bool:
        return self.semantic_type in {
            SemanticType.CALL_ALL_IN,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO_ALL_IN,
        }

    def public(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "seat": self.seat,
            "semantic_action": self.semantic_type.value,
            "amount_for_model": self.amount_for_model,
            "incremental_amount": self.incremental_amount,
            "contribution_before": self.contribution_before,
            "contribution_after": self.contribution_after,
            "current_bet_before": self.current_bet_before,
            "owed_before": self.owed_before,
            "stack_before": self.stack_before,
            "stack_after": self.stack_after,
            "all_in": self.all_in,
            "evidence": list(self.evidence),
            "automatic": bool(self.automatic),
            "seat_state": self.seat_state,
            "reason": self.reason_code,
        }


@dataclass
class ActionResolution:
    status: ActionResolutionStatus
    consequence: DownstreamConsequence
    expected_actor: str | None
    candidate_actions_before: list[dict[str, Any]] = field(default_factory=list)
    rejected_candidates: list[dict[str, Any]] = field(default_factory=list)
    surviving_sequences: list[list[dict[str, Any]]] = field(default_factory=list)
    resolved_sequence: list[ActionHypothesis] = field(default_factory=list)
    reason_codes: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    math_candidate_audits: list[dict[str, Any]] = field(default_factory=list)
    search_truncated: bool = False

    def public(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "consequence": self.consequence.value,
            "expected_actor": self.expected_actor,
            "candidate_actions_before": list(self.candidate_actions_before),
            "rejected_candidates": list(self.rejected_candidates),
            "surviving_sequences": list(self.surviving_sequences),
            "surviving_candidate": (
                self.resolved_sequence[0].public()
                if self.resolved_sequence
                else None
            ),
            "resolved_sequence": [row.public() for row in self.resolved_sequence],
            "reason_codes": list(self.reason_codes),
            "evidence": list(self.evidence),
            "math_candidate_audits": list(self.math_candidate_audits),
            "search_truncated": self.search_truncated,
        }


@dataclass
class MandatoryMissingActionSlot:
    """One action the formal betting state requires but the source omitted.

    This is deliberately a reconstruction/audit object around ``BettingRound``;
    it does not implement poker rules of its own.
    """

    hand_id: str
    street: str
    actor: str
    seat: int | None
    action_order_index: int
    source_gap_boundaries: dict[str, Any]
    previous_canonical_action: dict[str, Any] | None
    next_observed_event: dict[str, Any] | None
    amount_to_call: int
    current_bet: int
    actor_contribution: int
    actor_remaining_stack: int | None
    last_full_raise: int | None
    reopening_state: dict[str, Any]
    pending_responders_before: list[str]
    state_before_slot: dict[str, Any]
    source_action: dict[str, Any] | None
    actor_order_authority: str
    actor_known_at_slot_creation: bool
    expected_actor_reason: str | None
    legal_action_hypotheses: list[dict[str, Any]]
    excluded_action_classes: list[dict[str, Any]]
    evidence: list[dict[str, Any]] = field(default_factory=list)
    final_resolution: dict[str, Any] | None = None
    provenance: str = ActionResolutionStatus.UNRESOLVED.value
    confidence: float = 0.0
    rejection_reasons: list[dict[str, Any]] = field(default_factory=list)
    blocker: bool = True
    seat_status: str | None = None
    automatic: bool = False
    fixpoint_iteration: int | None = None
    state_checkpoint_fingerprint: str | None = None
    partial_knowledge: dict[str, Any] = field(default_factory=dict)
    missing_evidence_requirements: list[dict[str, Any]] = field(
        default_factory=list
    )

    def public(self) -> dict[str, Any]:
        return {
            "slot_type": "MANDATORY_MISSING_ACTION",
            "hand_id": self.hand_id,
            "street": self.street,
            "actor": self.actor,
            "seat": self.seat,
            "action_order_index": int(self.action_order_index),
            "source_gap_boundaries": dict(self.source_gap_boundaries),
            "previous_canonical_action": (
                dict(self.previous_canonical_action)
                if self.previous_canonical_action is not None
                else None
            ),
            "next_observed_event": (
                dict(self.next_observed_event)
                if self.next_observed_event is not None
                else None
            ),
            "amount_to_call": int(self.amount_to_call),
            "facing_amount": int(self.amount_to_call),
            "current_bet": int(self.current_bet),
            "current_target": int(self.current_bet),
            "actor_contribution": int(self.actor_contribution),
            "actor_remaining_stack": self.actor_remaining_stack,
            "last_full_raise": self.last_full_raise,
            "reopening_state": dict(self.reopening_state),
            "pending_responders_before": list(self.pending_responders_before),
            "state_before_slot": dict(self.state_before_slot),
            "source_action": (
                dict(self.source_action)
                if self.source_action is not None
                else None
            ),
            "actor_order_authority": self.actor_order_authority,
            "actor_known_at_slot_creation": bool(
                self.actor_known_at_slot_creation
            ),
            "expected_actor_reason": self.expected_actor_reason,
            "legal_action_hypotheses": list(self.legal_action_hypotheses),
            "excluded_action_classes": list(self.excluded_action_classes),
            "legal_generation_contract": {
                "state_source": "state_before_slot",
                "rules_authority": "BettingRound",
                "evidence_independent": True,
                "evidence_filter": "ConsequenceActionResolver._candidates",
                "fold_when_nothing_owed_policy": (
                    "ALLOWED_BY_AUTHORITATIVE_BETTING_MODEL"
                ),
            },
            "legal_hypothesis_diagnostic": {
                "hand_id": self.hand_id,
                "street": self.street,
                "expected_actor": self.actor,
                "seat": self.seat,
                "actor_contribution": int(self.actor_contribution),
                "current_target": int(self.current_bet),
                "amount_owed": int(self.amount_to_call),
                "stack_remaining": self.actor_remaining_stack,
                "last_full_raise": self.last_full_raise,
                "reopening_blocked": bool(
                    self.reopening_state.get("reopen_blocked")
                ),
                "pending_responders": list(self.pending_responders_before),
                "legal_action_classes": [
                    str(row.get("semantic_action"))
                    for row in self.legal_action_hypotheses
                ],
                "legal_sizing_domains": list(self.legal_action_hypotheses),
                "excluded_action_classes": list(self.excluded_action_classes),
            },
            "evidence": list(self.evidence),
            "final_resolution": (
                dict(self.final_resolution)
                if self.final_resolution is not None
                else None
            ),
            "provenance": self.provenance,
            "confidence": round(float(self.confidence), 6),
            "rejection_reasons": list(self.rejection_reasons),
            "blocker": bool(self.blocker),
            "seat_status": self.seat_status,
            "expected_actor": self.actor,
            "expected_actor_seat": self.seat,
            "resolution_status": (
                "RESOLVED"
                if self.final_resolution is not None and not self.blocker
                else self.provenance
            ),
            "automatic": bool(self.automatic),
            "fixpoint_iteration": self.fixpoint_iteration,
            "state_checkpoint_fingerprint": self.state_checkpoint_fingerprint,
            "partial_knowledge": dict(self.partial_knowledge),
            "missing_evidence_requirements": [
                dict(row) for row in self.missing_evidence_requirements
            ],
        }


@dataclass
class BettingRoundCompletion:
    status: ActionResolutionStatus
    consequence: DownstreamConsequence
    slots: list[MandatoryMissingActionSlot]
    resolved_sequence: list[ActionHypothesis]
    pending_responders_after: list[str]
    round_closed: bool
    transition_allowed: bool
    resolution: ActionResolution
    iteration_trace: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ReconstructionStopReason.NO_PROGRESS.value
    iteration_limit: int = 0
    applied_validations: list[ActionValidation] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "consequence": self.consequence.value,
            "slots": [slot.public() for slot in self.slots],
            "resolved_sequence": [row.public() for row in self.resolved_sequence],
            "pending_responders_after": list(self.pending_responders_after),
            "round_closed": bool(self.round_closed),
            "transition_allowed": bool(self.transition_allowed),
            "resolution": self.resolution.public(),
            "iteration_trace": [dict(row) for row in self.iteration_trace],
            "stop_reason": self.stop_reason,
            "iteration_limit": int(self.iteration_limit),
        }


@dataclass
class LocalEvidenceBettingRoundCompletion:
    """Stage 6 completions plus the bounded Stage 7 recovery trace."""

    completions: list[BettingRoundCompletion]
    local_recovery_results: list[dict[str, Any]]
    evidence_by_actor: dict[str, ActionEvidence]

    @property
    def final_completion(self) -> BettingRoundCompletion:
        return self.completions[-1]

    @property
    def resolved_sequence(self) -> list[ActionHypothesis]:
        return [
            row
            for completion in self.completions
            for row in completion.resolved_sequence
        ]

    @property
    def slots(self) -> list[MandatoryMissingActionSlot]:
        # A later local-evidence retry replaces the earlier unresolved view of
        # the same mandatory slot while preserving every other committed slot.
        ordered: dict[
            tuple[str, str, str, int | None, int], MandatoryMissingActionSlot
        ] = {}
        for completion in self.completions:
            for slot in completion.slots:
                key = (
                    slot.hand_id,
                    slot.street,
                    slot.actor,
                    slot.seat,
                    int(slot.action_order_index),
                )
                ordered[key] = slot
        return list(ordered.values())

    @property
    def iteration_trace(self) -> list[dict[str, Any]]:
        return [
            trace
            for completion in self.completions
            for trace in completion.iteration_trace
        ]

    @property
    def resolution(self) -> ActionResolution:
        return self.final_completion.resolution

    @property
    def status(self) -> ActionResolutionStatus:
        return self.final_completion.status

    @property
    def consequence(self) -> DownstreamConsequence:
        return self.final_completion.consequence

    @property
    def round_closed(self) -> bool:
        return self.final_completion.round_closed

    @property
    def transition_allowed(self) -> bool:
        return self.final_completion.transition_allowed

    @property
    def pending_responders_after(self) -> list[str]:
        return self.final_completion.pending_responders_after

    @property
    def stop_reason(self) -> str:
        return self.final_completion.stop_reason

    @property
    def applied_validations(self) -> list[ActionValidation]:
        return [
            validation
            for completion in self.completions
            for validation in completion.applied_validations
        ]

    def public(self) -> dict[str, Any]:
        return {
            "completions": [row.public() for row in self.completions],
            "local_recovery_results": list(self.local_recovery_results),
            "evidence_by_actor": {
                actor: evidence.public()
                for actor, evidence in sorted(self.evidence_by_actor.items())
            },
            "resolved_sequence": [
                row.public() for row in self.resolved_sequence
            ],
            "final_completion": self.final_completion.public(),
            "slots": [slot.public() for slot in self.slots],
            "iteration_trace": list(self.iteration_trace),
        }


def _reason_for(
    hypothesis: ActionHypothesis,
    consequence: DownstreamConsequence,
    *,
    required_uncalled_return_actor: str | None = None,
) -> str:
    if hypothesis.reason_code:
        return hypothesis.reason_code
    if hypothesis.all_in:
        return ActionResolutionReason.DERIVED_ALL_IN_FROM_ZERO_REMAINING_STACK.value
    if (
        hypothesis.semantic_type is SemanticType.CALL
        and consequence is DownstreamConsequence.NEXT_STREET
    ):
        return ActionResolutionReason.DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE.value
    if (
        hypothesis.semantic_type is SemanticType.FOLD
        and consequence is DownstreamConsequence.UNCONTESTED_HAND_END
    ):
        if required_uncalled_return_actor:
            return (
                ActionResolutionReason.
                DERIVED_FOLD_FROM_UNCALLED_RETURN_AND_UNCONTESTED_END.value
            )
        return ActionResolutionReason.DERIVED_FOLD_FROM_UNCHANGED_STACK_AND_UNCONTESTED_END.value
    if (
        hypothesis.semantic_type is SemanticType.CHECK
        and consequence is DownstreamConsequence.NEXT_STREET
    ):
        return ActionResolutionReason.DERIVED_CHECK_FROM_UNCHANGED_STACK_AND_STREET_CLOSE.value
    return ActionResolutionReason.DERIVED_ACTION_FROM_CONTRIBUTION_AND_DOWNSTREAM_CONSEQUENCE.value


class ConsequenceActionResolver:
    """Enumerate legal missing-action sequences and filter by later facts."""

    def __init__(
        self,
        *,
        max_solutions: int = 64,
        chip_accounting: ContinuousChipAccountingEngine | None = None,
    ) -> None:
        self.max_solutions = max(1, int(max_solutions))
        self.amount_inference = AmountInferenceEngine()
        self.chip_accounting = chip_accounting or ContinuousChipAccountingEngine()

    @staticmethod
    def _all_in_modes(
        evidence: ActionEvidence,
        *,
        incremental: int,
        tracked_stack: int | None,
    ) -> tuple[bool, ...]:
        if evidence.visual_all_in or evidence.stack_after == 0:
            return (True,)
        if evidence.stack_after is not None and evidence.stack_after > 0:
            return (False,)
        cap = (
            evidence.stack_before
            if evidence.stack_before is not None
            else tracked_stack
        )
        if cap is not None:
            return (incremental == cap,)
        return (False, True)

    @staticmethod
    def _with_downstream_call_targets(
        model: BettingRound,
        actor: str,
        evidence: ActionEvidence | None,
        evidence_by_actor: Mapping[str, ActionEvidence],
    ) -> ActionEvidence | None:
        """Project proven later calls backward into finite target candidates.

        A later CALL does not by itself prove which earlier actor established
        the target.  It only contributes an exact candidate target to the
        currently expected aggressive slot.  Recursive BettingRound replay
        still has to prove actor order, the aggression, the later call, and
        round closure as one transaction.
        """

        if actor not in model.players:
            return evidence
        if (
            evidence is not None
            and evidence.semantic_confirmed
            and evidence.semantic_type
            not in {
                SemanticType.BET,
                SemanticType.BET_ALL_IN,
                SemanticType.RAISE_TO,
                SemanticType.RAISE_TO_ALL_IN,
            }
        ):
            return evidence

        targets: set[int] = set()
        for later_actor, later in evidence_by_actor.items():
            if later_actor == actor or later_actor not in model.players:
                continue
            if (
                not later.semantic_confirmed
                or later.semantic_type
                not in {SemanticType.CALL, SemanticType.CALL_ALL_IN}
            ):
                continue
            later_contribution = int(
                model.players[later_actor].street_contribution
            )
            target = later.contribution_after
            if target is None:
                target = later.sizing_total
            if (
                target is None
                and later.stack_confirmed
                and later.stack_delta is not None
            ):
                target = later_contribution + int(
                    -later.stack_delta + (later.uncalled_return_after or 0)
                )
            if target is None:
                target = later.downstream_call_target
            if target is not None and int(target) > int(model.current_target):
                targets.add(int(target))
        if not targets:
            return evidence

        current = evidence or ActionEvidence(actor=actor)
        return replace(
            current,
            candidate_totals=tuple(
                sorted(set(current.candidate_totals) | targets)
            ),
            evidence=tuple(
                dict.fromkeys(
                    current.evidence
                    + (
                        "downstream_proven_call",
                        "backward_call_target_equation",
                    )
                )
            ),
        )

    def _math_seeded_candidates(
        self,
        model: BettingRound,
        actor: str,
        evidence: ActionEvidence | None,
        constraints: HypothesisChipConstraints,
    ) -> tuple[list[ActionHypothesis], dict[str, Any]]:
        """Materialize finite values selected from the complete legal domain.

        Range actions are materialized only when a safe absolute anchor implies
        one exact incremental debit and the value lies inside the range already
        published by ``legal_hypothesis_report``.  No size is sampled or scored.
        """

        derivation = self.chip_accounting.derive_candidate_increments(
            state_before=model.public(),
            constraints=constraints,
        )
        if derivation["status"] != ValidationStatus.SUPPORTED.value:
            return [], {
                "audit_type": "MATH_CANDIDATE_DOMAIN",
                "constraints": constraints.public(),
                **derivation,
            }
        player = model.players.get(actor)
        if player is None:
            return [], derivation
        contribution = int(player.street_contribution)
        target = int(model.current_target)
        owed = max(0, target - contribution)
        stack_before = player.stack_remaining
        legal = BettingRoundReconstructionEngine.legal_hypotheses(model, actor)
        candidates: list[ActionHypothesis] = []

        def within(value: int, *, minimum: Any, maximum: Any) -> bool:
            lower = int(minimum) if isinstance(minimum, (int, float)) else None
            upper = int(maximum) if isinstance(maximum, (int, float)) else None
            return bool(
                (lower is None or value >= lower)
                and (upper is None or value <= upper)
            )

        exact_evidence_totals = {
            int(value)
            for value in (
                evidence.sizing_total if evidence else None,
                evidence.contribution_after if evidence else None,
                evidence.ledger_contribution_after if evidence else None,
                evidence.pot_contribution_after if evidence else None,
                evidence.downstream_call_target if evidence else None,
                evidence.final_contribution_after if evidence else None,
                evidence.next_hand_contribution_after if evidence else None,
            )
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if evidence is not None:
            exact_evidence_totals.update(int(value) for value in evidence.candidate_totals)

        for incremental in derivation["candidate_increments"]:
            incremental = int(incremental)
            final_total = int(contribution + incremental)
            for row in legal:
                try:
                    semantic = SemanticType(str(row.get("semantic_action") or ""))
                except ValueError:
                    continue
                if (
                    evidence is not None
                    and evidence.semantic_confirmed
                    and evidence.semantic_type is not None
                    and evidence.semantic_type is not semantic
                ):
                    continue
                amount_for_model: int | None
                if semantic in {SemanticType.FOLD, SemanticType.CHECK}:
                    if incremental != 0:
                        continue
                    amount_for_model = None
                elif semantic in {SemanticType.CALL, SemanticType.CALL_ALL_IN}:
                    if _safe_int(row.get("amount")) != incremental or owed <= 0:
                        continue
                    amount_for_model = incremental
                elif semantic in {SemanticType.BET, SemanticType.BET_ALL_IN}:
                    exact = _safe_int(row.get("amount"))
                    if exact is not None and exact != incremental:
                        continue
                    if exact is None and not within(
                        incremental,
                        minimum=row.get("minimum_amount"),
                        maximum=row.get("maximum_amount"),
                    ):
                        continue
                    amount_for_model = incremental
                elif semantic in {
                    SemanticType.RAISE_TO,
                    SemanticType.RAISE_TO_ALL_IN,
                }:
                    exact = _safe_int(row.get("amount"))
                    if exact is not None and exact != final_total:
                        continue
                    if exact is None and not within(
                        final_total,
                        minimum=row.get("minimum_raise_to"),
                        maximum=row.get("maximum_raise_to"),
                    ):
                        continue
                    amount_for_model = final_total
                else:
                    continue
                if exact_evidence_totals and final_total not in exact_evidence_totals:
                    continue
                is_all_in = semantic in {
                    SemanticType.CALL_ALL_IN,
                    SemanticType.BET_ALL_IN,
                    SemanticType.RAISE_TO_ALL_IN,
                }
                if stack_before is not None:
                    if incremental > int(stack_before):
                        continue
                    if is_all_in and incremental != int(stack_before):
                        continue
                    if not is_all_in and incremental >= int(stack_before):
                        continue
                candidates.append(
                    ActionHypothesis(
                        actor=actor,
                        seat=constraints.seat or (evidence.seat if evidence else None),
                        semantic_type=semantic,
                        amount_for_model=amount_for_model,
                        incremental_amount=incremental,
                        contribution_before=contribution,
                        contribution_after=final_total,
                        current_bet_before=target,
                        owed_before=owed,
                        stack_before=stack_before,
                        stack_after=(
                            None
                            if stack_before is None
                            else int(stack_before - incremental)
                        ),
                        evidence=(
                            "expected_actor",
                            "complete_legal_hypothesis_set",
                            "continuous_chip_accounting_constraint",
                            "exact_anchor_implied_increment",
                        ),
                    )
                )
        return candidates, {
            "audit_type": "MATH_CANDIDATE_DOMAIN",
            "constraints": constraints.public(),
            **derivation,
            "legal_hypotheses_before_math": legal,
            "materialized_candidates": [row.public() for row in candidates],
        }

    def _candidate_pool(
        self,
        model: BettingRound,
        actor: str,
        evidence: ActionEvidence | None,
        *,
        consequence: DownstreamConsequence,
        must_remain_live: frozenset[str],
        required_uncalled_return_actor: str | None,
        chip_constraints: Sequence[HypothesisChipConstraints],
    ) -> tuple[list[ActionHypothesis], list[dict[str, Any]], list[dict[str, Any]]]:
        candidates, rejected = self._candidates(
            model,
            actor,
            evidence,
            consequence=consequence,
            must_remain_live=must_remain_live,
            required_uncalled_return_actor=required_uncalled_return_actor,
        )
        audits: list[dict[str, Any]] = []
        for constraint in chip_constraints:
            if constraint.actor != actor or constraint.street != model.street:
                continue
            seeded, audit = self._math_seeded_candidates(
                model, actor, evidence, constraint
            )
            candidates.extend(seeded)
            audits.append(audit)
        unique: dict[tuple[Any, ...], ActionHypothesis] = {}
        for candidate in candidates:
            signature = (
                candidate.actor,
                candidate.semantic_type.value,
                candidate.amount_for_model,
            )
            unique.setdefault(signature, candidate)
        return list(unique.values()), rejected, audits

    def _candidates(
        self,
        model: BettingRound,
        actor: str,
        evidence: ActionEvidence | None,
        *,
        consequence: DownstreamConsequence,
        must_remain_live: frozenset[str],
        required_uncalled_return_actor: str | None,
    ) -> tuple[list[ActionHypothesis], list[dict[str, Any]]]:
        if actor not in model.players:
            return [], []
        player = model.players[actor]
        contribution = int(player.street_contribution)
        target = int(model.current_target)
        owed = max(0, target - contribution)
        rejected: list[dict[str, Any]] = []

        def semantic_is_allowed(semantic: SemanticType) -> bool:
            if (
                evidence is None
                or not evidence.semantic_confirmed
                or evidence.semantic_type is None
                or evidence.semantic_type is semantic
            ):
                return True
            rejected.append(
                {
                    "actor": actor,
                    "candidate": semantic.value,
                    "reason_code": "DIRECT_SEMANTIC_CONTRADICTION",
                    "details": {
                        "direct_semantic": evidence.semantic_type.value,
                        "candidate_semantic": semantic.value,
                        "direct_preserved": True,
                    },
                }
            )
            return False

        if (
            evidence is not None
            and evidence.seat_status_confirmed
            and str(evidence.seat_state).upper() == "SITOUT"
        ):
            semantic = SemanticType.CHECK if owed == 0 else SemanticType.FOLD
            if not semantic_is_allowed(semantic):
                return [], rejected
            reason = (
                ActionResolutionReason.DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED
                if owed == 0
                else ActionResolutionReason.DERIVED_AUTO_FOLD_SITOUT_FACING_BET
            )
            return [
                ActionHypothesis(
                    actor=actor,
                    seat=evidence.seat,
                    semantic_type=semantic,
                    amount_for_model=None,
                    incremental_amount=0,
                    contribution_before=contribution,
                    contribution_after=contribution,
                    current_bet_before=target,
                    owed_before=owed,
                    stack_before=evidence.stack_before,
                    stack_after=evidence.stack_after,
                    evidence=tuple(
                        dict.fromkeys(
                            evidence.evidence
                            + (
                                "expected_actor",
                                "sitout_visual_confirmed",
                                "automatic_pokerdom_action",
                            )
                        )
                    ),
                    automatic=True,
                    seat_state="SITOUT",
                    reason_code=reason.value,
                )
            ], rejected

        # A known stack that cannot cover the call and later showdown
        # participation together identify a short all-in call.  There is no
        # legal raise alternative because every remaining chip is required by
        # the call itself.
        if evidence is None and actor in must_remain_live:
            stack = player.stack_remaining
            if owed > 0 and stack is not None and 0 < int(stack) <= owed:
                return [
                    ActionHypothesis(
                        actor=actor,
                        seat=None,
                        semantic_type=SemanticType.CALL_ALL_IN,
                        amount_for_model=int(stack),
                        incremental_amount=int(stack),
                        contribution_before=contribution,
                        contribution_after=contribution + int(stack),
                        current_bet_before=target,
                        owed_before=owed,
                        stack_before=int(stack),
                        stack_after=0,
                        evidence=(
                            "expected_actor",
                            "known_stack_cap",
                            "showdown_participation",
                            "next_street_requires_round_close",
                        ),
                    )
                ], rejected

        # An exact uncalled return to the existing aggressor plus an
        # uncontested win can prove a zero-contribution fold even when the
        # action overlay itself never appeared.  The terminal matcher below
        # still verifies the aggressor and exact unmatched amount.
        if (
            evidence is None
            and consequence is DownstreamConsequence.UNCONTESTED_HAND_END
            and required_uncalled_return_actor == model.current_aggressor
            and actor not in must_remain_live
        ):
            return [
                ActionHypothesis(
                    actor=actor,
                    seat=None,
                    semantic_type=SemanticType.FOLD,
                    amount_for_model=None,
                    incremental_amount=0,
                    contribution_before=contribution,
                    contribution_after=contribution,
                    current_bet_before=target,
                    owed_before=owed,
                    stack_before=player.stack_remaining,
                    stack_after=player.stack_remaining,
                    evidence=(
                        "expected_actor",
                        "uncalled_return_to_current_aggressor",
                        "uncontested_winner",
                    ),
                )
            ], rejected

        if evidence is None:
            return [], rejected

        stack_increment: int | None = None
        if evidence.stack_confirmed and evidence.stack_delta is not None:
            returned = max(0, int(evidence.uncalled_return_after or 0))
            committed = int(-evidence.stack_delta + returned)
            if committed < 0:
                rejected.append(
                    {
                        "actor": actor,
                        "candidate": "MONETARY_ACTION",
                        "reason_code": ActionResolutionReason.REJECTED_ACTION_CONTRADICTS_STACK.value,
                        "details": {
                            "stack_delta": evidence.stack_delta,
                            "uncalled_return_after": returned,
                            "expected": "non_negative_committed_amount",
                        },
                    }
                )
                return [], rejected
            stack_increment = committed

        math_domain = self.amount_inference.strict_total_domain(
            existing_street_contribution=contribution,
            sizing_total=evidence.sizing_total,
            contribution_after=evidence.contribution_after,
            stack_before=evidence.stack_before,
            stack_after=evidence.stack_after,
            stack_delta=evidence.stack_delta,
            stack_confirmed=evidence.stack_confirmed,
            uncalled_return_after=evidence.uncalled_return_after,
            ledger_contribution_after=evidence.ledger_contribution_after,
            pot_contribution_after=evidence.pot_contribution_after,
            downstream_call_target=evidence.downstream_call_target,
            final_contribution_after=evidence.final_contribution_after,
            next_hand_contribution_after=(
                evidence.next_hand_contribution_after
            ),
            candidate_totals=evidence.candidate_totals,
        )
        if math_domain["status"] == ValidationStatus.CONTRADICTED.value:
            rejected.append(
                {
                    "actor": actor,
                    "candidate": "MONETARY_ACTION",
                    "reason_code": (
                        ActionResolutionReason.
                        REJECTED_ACTION_CONTRADICTS_CONTRIBUTION.value
                    ),
                    "details": {
                        "constraint_policy": math_domain["selection_policy"],
                        "constraints": list(math_domain["constraints"]),
                        "contradictions": list(
                            math_domain["contradictions"]
                        ),
                        "direct_preserved": bool(
                            evidence.sizing_total is not None
                            or evidence.semantic_confirmed
                        ),
                    },
                }
            )
            return [], rejected
        distinct_totals = {
            int(value) for value in math_domain["surviving_totals"]
        }
        math_sources = tuple(
            "constraint:" + str(row.get("source") or "unknown")
            for row in math_domain["constraints"]
        )

        common_evidence = tuple(
            dict.fromkeys(
                evidence.evidence
                + (("expected_actor",) if model.next_actor() == actor else ())
                + (("stack_observation",) if evidence.stack_confirmed else ())
                + (("action_bet_roi",) if evidence.sizing_total is not None else ())
                + math_sources
                + ("unique_constraint_intersection",)
            )
        )
        if (
            not distinct_totals
            and evidence.semantic_confirmed
            and evidence.semantic_type in {SemanticType.FOLD, SemanticType.CHECK}
        ):
            semantic = evidence.semantic_type
            if semantic is SemanticType.FOLD and actor in must_remain_live:
                rejected.append(
                    {
                        "actor": actor,
                        "candidate": semantic.value,
                        "reason_code": (
                            ActionResolutionReason.
                            REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
                        ),
                        "details": {
                            "showdown_participant": actor,
                            "direct_preserved": True,
                        },
                    }
                )
                return [], rejected
            return [
                ActionHypothesis(
                    actor=actor,
                    seat=evidence.seat,
                    semantic_type=semantic,
                    amount_for_model=None,
                    incremental_amount=0,
                    contribution_before=contribution,
                    contribution_after=contribution,
                    current_bet_before=target,
                    owed_before=owed,
                    stack_before=evidence.stack_before,
                    stack_after=evidence.stack_after,
                    evidence=common_evidence + ("direct_semantic",),
                )
            ], rejected
        if (
            not distinct_totals
            and evidence.semantic_confirmed
            and evidence.semantic_type is SemanticType.CALL
            and owed > 0
        ):
            distinct_totals.add(target)
        elif (
            not distinct_totals
            and evidence.semantic_confirmed
            and evidence.semantic_type is SemanticType.CALL_ALL_IN
            and owed > 0
        ):
            known_stack = (
                evidence.stack_before
                if evidence.stack_before is not None
                else player.stack_remaining
            )
            if known_stack is not None and 0 < int(known_stack) <= owed:
                distinct_totals.add(contribution + int(known_stack))
        if stack_increment == 0 and not distinct_totals:
            candidates = []
            if actor not in must_remain_live:
                fold = ActionHypothesis(
                    actor,
                    evidence.seat,
                    SemanticType.FOLD,
                    None,
                    0,
                    contribution,
                    contribution,
                    target,
                    owed,
                    evidence.stack_before,
                    evidence.stack_after,
                    common_evidence + ("unchanged_stack",),
                )
                if semantic_is_allowed(SemanticType.FOLD):
                    candidates.append(fold)
            else:
                rejected.append(
                    {
                        "actor": actor,
                        "candidate": SemanticType.FOLD.value,
                        "reason_code": (
                            ActionResolutionReason.
                            REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
                        ),
                        "details": {"showdown_participant": actor},
                    }
                )
            if owed == 0:
                check = ActionHypothesis(
                        actor,
                        evidence.seat,
                        SemanticType.CHECK,
                        None,
                        0,
                        contribution,
                        contribution,
                        target,
                        owed,
                        evidence.stack_before,
                        evidence.stack_after,
                        common_evidence + ("unchanged_stack", "nothing_owed"),
                    )
                if semantic_is_allowed(SemanticType.CHECK):
                    candidates.append(check)
            return candidates, rejected
        if not distinct_totals and actor in must_remain_live:
            stack = player.stack_remaining
            if owed > 0 and stack is not None and 0 < int(stack) <= owed:
                if not semantic_is_allowed(SemanticType.CALL_ALL_IN):
                    return [], rejected
                return [
                    ActionHypothesis(
                        actor=actor,
                        seat=evidence.seat,
                        semantic_type=SemanticType.CALL_ALL_IN,
                        amount_for_model=int(stack),
                        incremental_amount=int(stack),
                        contribution_before=contribution,
                        contribution_after=contribution + int(stack),
                        current_bet_before=target,
                        owed_before=owed,
                        stack_before=int(stack),
                        stack_after=0,
                        evidence=common_evidence
                        + (
                            "known_stack_cap",
                            "showdown_participation",
                            "next_street_requires_round_close",
                        ),
                    )
                ], rejected
        if not distinct_totals:
            return [], rejected

        cap = (
            evidence.stack_before
            if evidence.stack_before is not None
            else player.stack_remaining
        )
        candidates: list[ActionHypothesis] = []
        for final_total in sorted(distinct_totals):
            incremental = int(final_total - contribution)
            if incremental <= 0:
                continue
            if stack_increment is not None and incremental != stack_increment:
                rejected.append(
                    {
                        "actor": actor,
                        "candidate": "MONETARY_ACTION",
                        "reason_code": ActionResolutionReason.REJECTED_ACTION_CONTRADICTS_STACK.value,
                        "details": {
                            "street_total": final_total,
                            "stack_increment": stack_increment,
                            "contribution_increment": incremental,
                        },
                    }
                )
                continue
            if cap is not None and incremental > cap:
                rejected.append(
                    {
                        "actor": actor,
                        "candidate": "MONETARY_ACTION",
                        "reason_code": ActionResolutionReason.REJECTED_ACTION_CONTRADICTS_STACK.value,
                        "details": {
                            "street_total": final_total,
                            "incremental": incremental,
                            "available_stack": cap,
                        },
                    }
                )
                continue
            for all_in in self._all_in_modes(
                evidence,
                incremental=incremental,
                tracked_stack=player.stack_remaining,
            ):
                semantic: SemanticType | None = None
                amount_for_model: int | None = None
                if target == 0:
                    semantic = (
                        SemanticType.BET_ALL_IN if all_in else SemanticType.BET
                    )
                    amount_for_model = incremental
                elif final_total < target:
                    if all_in:
                        semantic = SemanticType.CALL_ALL_IN
                        amount_for_model = incremental
                elif final_total == target:
                    if owed > 0:
                        semantic = (
                            SemanticType.CALL_ALL_IN
                            if all_in
                            else SemanticType.CALL
                        )
                        amount_for_model = incremental
                else:
                    semantic = (
                        SemanticType.RAISE_TO_ALL_IN
                        if all_in
                        else SemanticType.RAISE_TO
                    )
                    amount_for_model = final_total
                if semantic is None:
                    rejected.append(
                        {
                            "actor": actor,
                            "candidate": "CALL",
                            "reason_code": ActionResolutionReason.REJECTED_ACTION_CONTRADICTS_CONTRIBUTION.value,
                            "details": {
                                "final_total": final_total,
                                "current_bet": target,
                                "all_in": all_in,
                            },
                        }
                    )
                    continue
                if not semantic_is_allowed(semantic):
                    continue
                candidates.append(
                    ActionHypothesis(
                        actor=actor,
                        seat=evidence.seat,
                        semantic_type=semantic,
                        amount_for_model=amount_for_model,
                        incremental_amount=incremental,
                        contribution_before=contribution,
                        contribution_after=final_total,
                        current_bet_before=target,
                        owed_before=owed,
                        stack_before=(
                            evidence.stack_before
                            if evidence.stack_before is not None
                            else player.stack_remaining
                        ),
                        stack_after=(
                            0
                            if all_in
                            else evidence.stack_after
                            if evidence.stack_after is not None
                            else int(cap - incremental)
                            if cap is not None
                            else None
                        ),
                        evidence=common_evidence
                        + (("zero_remaining_stack",) if all_in else ()),
                    )
                )
        return candidates, rejected

    @staticmethod
    def _terminal_matches(
        model: BettingRound,
        consequence: DownstreamConsequence,
        winner_actor: str | None,
        *,
        must_remain_live: frozenset[str],
        required_uncalled_return_actor: str | None,
        required_uncalled_return_amount: int | None,
    ) -> bool:
        if not must_remain_live <= model.live_players:
            return False
        if consequence is DownstreamConsequence.NEXT_STREET:
            return bool(
                model.closed
                and not model.hand_result
                and not model.pending_responders
            )
        live = set(model.live_players)
        terminal = bool(
            model.closed
            and model.hand_result
            and (winner_actor is None or live == {winner_actor})
        )
        if not terminal:
            return False
        if required_uncalled_return_actor is not None:
            actor = str(required_uncalled_return_actor)
            if actor not in model.players or model.current_aggressor != actor:
                return False
            actor_value = int(model.players[actor].street_contribution)
            max_other = max(
                (
                    int(state.street_contribution)
                    for name, state in model.players.items()
                    if name != actor
                ),
                default=0,
            )
            unmatched = max(0, actor_value - max_other)
            if (
                required_uncalled_return_amount is not None
                and unmatched != int(required_uncalled_return_amount)
            ):
                return False
        return True

    def resolve(
        self,
        model: BettingRound,
        *,
        evidence_by_actor: Mapping[str, ActionEvidence | Mapping[str, Any]],
        consequence: DownstreamConsequence,
        chip_constraints: Sequence[
            HypothesisChipConstraints | Mapping[str, Any]
        ] = (),
        winner_actor: str | None = None,
        must_remain_live: Sequence[str] = (),
        required_uncalled_return_actor: str | None = None,
        required_uncalled_return_amount: int | None = None,
    ) -> ActionResolution:
        normalized = {
            str(actor): (
                value
                if isinstance(value, ActionEvidence)
                else ActionEvidence.from_mapping(str(actor), value)
            )
            for actor, value in evidence_by_actor.items()
        }
        normalized_chip_constraints = tuple(
            row
            if isinstance(row, HypothesisChipConstraints)
            else HypothesisChipConstraints.from_mapping(row)
            for row in chip_constraints
            if isinstance(row, (HypothesisChipConstraints, Mapping))
        )
        initial_state_public = model.public()
        initial_actor = model.next_actor()
        live_required = frozenset(
            str(actor) for actor in must_remain_live if str(actor) in model.players
        )
        initial_evidence = self._with_downstream_call_targets(
            model,
            str(initial_actor or ""),
            normalized.get(str(initial_actor or "")),
            normalized,
        )
        initial_candidates, initial_rejections, initial_math_audits = (
            self._candidate_pool(
            model,
            str(initial_actor or ""),
            initial_evidence,
            consequence=consequence,
            must_remain_live=live_required,
            required_uncalled_return_actor=required_uncalled_return_actor,
            chip_constraints=normalized_chip_constraints,
        ))
        solutions: list[list[ActionHypothesis]] = []
        incomplete_paths: list[list[ActionHypothesis]] = []
        unresolved_candidate_paths: list[list[ActionHypothesis]] = []
        rejected: list[dict[str, Any]] = list(initial_rejections)
        math_candidate_audits: list[dict[str, Any]] = list(initial_math_audits)
        truncated = False

        def walk(
            state: BettingRound,
            path: list[ActionHypothesis],
            seen_states: frozenset[tuple[Any, ...]],
        ) -> None:
            nonlocal truncated
            if len(solutions) >= self.max_solutions:
                truncated = True
                return
            if state.closed:
                math_rejected = False
                path_public = [row.public() for row in path]
                for constraint in normalized_chip_constraints:
                    if constraint.street != model.street:
                        continue
                    audit = self.chip_accounting.evaluate_hypothesis_path(
                        state_before=initial_state_public,
                        state_after=state.public(),
                        hypothesis_path=path_public,
                        constraints=constraint,
                    )
                    math_candidate_audits.append(audit)
                    if (
                        audit["candidate_math_status"]
                        == ValidationStatus.CONTRADICTED.value
                    ):
                        math_rejected = True
                        first = path[0] if path else None
                        rejected.append(
                            {
                                "actor": constraint.actor,
                                "candidate": (
                                    first.semantic_type.value
                                    if first is not None
                                    else "HYPOTHESIS_PATH"
                                ),
                                "reason_code": next(
                                    (
                                        code
                                        for code in audit.get("reason_codes") or []
                                        if code.endswith("MISMATCH")
                                    ),
                                    "MATH_ZERO_SURVIVORS",
                                ),
                                "details": audit,
                            }
                        )
                if math_rejected:
                    return
                if self._terminal_matches(
                    state,
                    consequence,
                    winner_actor,
                    must_remain_live=live_required,
                    required_uncalled_return_actor=required_uncalled_return_actor,
                    required_uncalled_return_amount=required_uncalled_return_amount,
                ):
                    solutions.append(list(path))
                elif path:
                    last = path[-1]
                    reason = (
                        ActionResolutionReason.REJECTED_FOLD_CONTRADICTS_STREET_APPEARANCE.value
                        if consequence is DownstreamConsequence.NEXT_STREET
                        and last.semantic_type is SemanticType.FOLD
                        else ActionResolutionReason.REJECTED_ACTION_ILLEGAL.value
                    )
                    rejected.append(
                        {
                            "actor": last.actor,
                            "candidate": last.semantic_type.value,
                            "reason_code": reason,
                            "details": {
                                "downstream_consequence": consequence.value
                            },
                        }
                    )
                return
            actor = state.next_actor()
            if actor is None:
                return
            signature = (
                state.street,
                actor,
                int(state.current_target),
                tuple(sorted(state.pending_responders)),
                tuple(
                    (
                        name,
                        int(player.street_contribution),
                        bool(player.folded),
                        bool(player.all_in),
                    )
                    for name, player in sorted(state.players.items())
                ),
            )
            if signature in seen_states or len(path) > len(state.players) * 6 + 8:
                return
            actor_evidence = self._with_downstream_call_targets(
                state,
                actor,
                normalized.get(actor),
                normalized,
            )
            candidates, local_rejected, local_math_audits = self._candidate_pool(
                state,
                actor,
                actor_evidence,
                consequence=consequence,
                must_remain_live=live_required,
                required_uncalled_return_actor=required_uncalled_return_actor,
                chip_constraints=normalized_chip_constraints,
            )
            rejected.extend(local_rejected)
            math_candidate_audits.extend(local_math_audits)
            if not candidates:
                # The already-applied path is still useful evidence.  A later
                # responder without a unique hypothesis must not erase an
                # independently evidenced, rules-legal prefix.
                if path:
                    incomplete_paths.append(list(path))
                if path and path[-1].semantic_type in {
                    SemanticType.BET,
                    SemanticType.BET_ALL_IN,
                    SemanticType.RAISE_TO,
                    SemanticType.RAISE_TO_ALL_IN,
                }:
                    rejected.append(
                        {
                            "actor": path[-1].actor,
                            "candidate": path[-1].semantic_type.value,
                            "reason_code": ActionResolutionReason.REJECTED_RAISE_MISSING_REQUIRED_RESPONSE.value,
                            "details": {"required_response_actor": actor},
                        }
                    )
                return
            for candidate in candidates:
                if (
                    candidate.semantic_type is SemanticType.FOLD
                    and actor in live_required
                ):
                    rejected.append(
                        {
                            "actor": actor,
                            "candidate": candidate.semantic_type.value,
                            "reason_code": (
                                ActionResolutionReason.
                                REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
                            ),
                            "details": {"showdown_participant": actor},
                        }
                    )
                    continue
                branch = deepcopy(state)
                if candidate.stack_before is not None:
                    branch.players[actor].stack_remaining = int(
                        candidate.stack_before
                    )
                applied = branch.apply(
                    candidate.semantic_type,
                    actor,
                    candidate.amount_for_model,
                )
                if applied.status is not ValidationStatus.SUPPORTED:
                    if applied.status is ValidationStatus.UNRESOLVED:
                        unresolved_candidate_paths.append(
                            path + [candidate]
                        )
                    rejected.append(
                        {
                            "actor": actor,
                            "candidate": candidate.semantic_type.value,
                            "reason_code": (
                                ActionResolutionReason.REJECTED_ACTION_ILLEGAL.value
                                if applied.status is ValidationStatus.CONTRADICTED
                                else ActionResolutionReason.
                                UNRESOLVED_INSUFFICIENT_EVIDENCE.value
                            ),
                            "details": {
                                "validation_status": applied.status.value,
                                "contradictions": list(applied.contradictions),
                                "unresolved": list(applied.unresolved),
                            },
                        }
                    )
                    continue
                if candidate.stack_after is not None:
                    actual_after = branch.players[actor].stack_remaining
                    if (
                        actual_after is not None
                        and int(actual_after) != int(candidate.stack_after)
                    ):
                        rejected.append(
                            {
                                "actor": actor,
                                "candidate": candidate.semantic_type.value,
                                "reason_code": ActionResolutionReason.REJECTED_ACTION_CONTRADICTS_STACK.value,
                                "details": {
                                    "expected_stack_after": candidate.stack_after,
                                    "simulated_stack_after": actual_after,
                                },
                            }
                        )
                        continue
                walk(
                    branch,
                    path + [candidate],
                    seen_states | {signature},
                )

        walk(deepcopy(model), [], frozenset())
        unique: dict[
            tuple[tuple[str, str, int | None], ...],
            list[ActionHypothesis],
        ] = {}
        for solution in solutions:
            signature = tuple(
                (row.actor, row.semantic_type.value, row.amount_for_model)
                for row in solution
            )
            unique.setdefault(signature, solution)
        solutions = list(unique.values())
        incomplete_unique: dict[
            tuple[tuple[str, str, int | None], ...],
            list[ActionHypothesis],
        ] = {}
        for path in incomplete_paths:
            signature = tuple(
                (row.actor, row.semantic_type.value, row.amount_for_model)
                for row in path
            )
            incomplete_unique.setdefault(signature, path)
        incomplete_paths = list(incomplete_unique.values())
        evidence = [row.public() for row in normalized.values()]
        if (
            initial_evidence is not None
            and str(initial_actor or "") not in normalized
        ):
            evidence.append(initial_evidence.public())
        initial_public = [row.public() for row in initial_candidates]
        public_solutions = [
            [row.public() for row in solution] for solution in solutions
        ]
        has_initial_evidence = bool(
            initial_actor
            and initial_evidence
            and initial_evidence.has_independent_evidence
        )
        has_hard_math = any(
            str(
                row.get("candidate_math_status")
                or row.get("status")
                or ""
            )
            in {
                ValidationStatus.SUPPORTED.value,
                ValidationStatus.CONTRADICTED.value,
            }
            for row in math_candidate_audits
        )
        if (
            len(solutions) == 1
            and not unresolved_candidate_paths
            and not truncated
        ):
            resolved = solutions[0]
            unique_reasons = [
                _reason_for(
                    row,
                    consequence,
                    required_uncalled_return_actor=(
                        required_uncalled_return_actor
                    ),
                )
                for row in resolved
            ]
            if has_hard_math:
                unique_reasons.append(
                    ActionResolutionReason.MATH_UNIQUE_SURVIVOR.value
                )
            return ActionResolution(
                status=(
                    ActionResolutionStatus.DERIVED_MATH
                    if has_hard_math and not has_initial_evidence
                    else ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
                ),
                consequence=consequence,
                expected_actor=initial_actor,
                candidate_actions_before=initial_public,
                rejected_candidates=rejected,
                surviving_sequences=public_solutions,
                resolved_sequence=resolved,
                reason_codes=list(dict.fromkeys(unique_reasons)),
                evidence=evidence,
                math_candidate_audits=math_candidate_audits,
            )
        viable_paths = list(solutions) + list(incomplete_paths)
        if solutions:
            # A rules-UNRESOLVED semantic (most commonly ordinary vs all-in
            # with unknown stack exhaustion) is a genuine alternative.  It
            # may block uniqueness but can never itself be committed.
            viable_paths.extend(unresolved_candidate_paths)
        common_prefix: list[ActionHypothesis] = []
        if viable_paths and not truncated:
            for rows in zip(*viable_paths):
                signatures = {
                    (row.actor, row.semantic_type.value, row.amount_for_model)
                    for row in rows
                }
                if len(signatures) != 1:
                    break
                common_prefix.append(rows[0])
        # An aggressive observation alone is not a commit boundary: its
        # required response is part of the same proof obligation.  Once at
        # least one later response has been independently established, that
        # response is the safe transactional boundary and an even later
        # ambiguous actor must not roll the prefix back.
        if common_prefix and common_prefix[-1].semantic_type in {
            SemanticType.BET,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO,
            SemanticType.RAISE_TO_ALL_IN,
        }:
            common_prefix = []
        if common_prefix:
            return ActionResolution(
                status=ActionResolutionStatus.UNRESOLVED,
                consequence=consequence,
                expected_actor=initial_actor,
                candidate_actions_before=initial_public,
                rejected_candidates=rejected,
                surviving_sequences=[
                    [row.public() for row in path]
                    for path in viable_paths
                ],
                resolved_sequence=common_prefix,
                reason_codes=[
                    ActionResolutionReason.DERIVED_MAXIMAL_COMMON_LEGAL_PREFIX.value,
                    ActionResolutionReason.UNRESOLVED_INSUFFICIENT_EVIDENCE.value,
                ],
                evidence=evidence,
                math_candidate_audits=math_candidate_audits,
            )
        if solutions or truncated:
            status = ActionResolutionStatus.UNRESOLVED
            reason = (
                ActionResolutionReason.MATH_MULTIPLE_SURVIVORS
                if has_hard_math and len(solutions) > 1
                else ActionResolutionReason.UNRESOLVED_MULTIPLE_LEGAL_HYPOTHESES
            )
        elif has_hard_math or (has_initial_evidence and rejected):
            status = ActionResolutionStatus.CONTRADICTED
            reason = (
                ActionResolutionReason.MATH_ZERO_SURVIVORS
                if has_hard_math
                else ActionResolutionReason.CONTRADICTED_NO_LEGAL_HYPOTHESIS
            )
        else:
            status = ActionResolutionStatus.UNRESOLVED
            reason = ActionResolutionReason.UNRESOLVED_INSUFFICIENT_EVIDENCE
        return ActionResolution(
            status=status,
            consequence=consequence,
            expected_actor=initial_actor,
            candidate_actions_before=initial_public,
            rejected_candidates=rejected,
            surviving_sequences=public_solutions,
            reason_codes=[reason.value],
            evidence=evidence,
            math_candidate_audits=math_candidate_audits,
            search_truncated=truncated,
        )


class BettingRoundReconstructionEngine:
    """Materialize and resolve mandatory gaps until the round closes.

    ``BettingRound`` remains the sole rules/math authority.  This coordinator
    creates an explicit slot for every expected actor, asks the existing
    consequence resolver for a legal sequence, applies each surviving action
    to a cloned round, and stops on the first honest blocker.
    """

    def __init__(
        self,
        *,
        resolver: ConsequenceActionResolver | None = None,
        max_iterations: int = 64,
    ) -> None:
        self.resolver = resolver or ConsequenceActionResolver()
        self.max_iterations = max(1, int(max_iterations))

    @staticmethod
    def _slot_signature(slot: MandatoryMissingActionSlot | None) -> dict[str, Any] | None:
        if slot is None:
            return None
        return {
            "street": slot.street,
            "actor": slot.actor,
            "seat": slot.seat,
            "action_order_index": int(slot.action_order_index),
            "amount_to_call": int(slot.amount_to_call),
            "current_bet": int(slot.current_bet),
            "actor_contribution": int(slot.actor_contribution),
            "actor_remaining_stack": slot.actor_remaining_stack,
            "last_full_raise": slot.last_full_raise,
            "pending_responders_before": list(slot.pending_responders_before),
            "legal_action_hypotheses": list(slot.legal_action_hypotheses),
        }

    @staticmethod
    def _state_projection(model: BettingRound) -> dict[str, Any]:
        public = model.public()
        players = dict(public.get("players") or {})
        return {
            "street": public.get("street"),
            "current_target": public.get("current_target"),
            "current_aggressor": public.get("current_aggressor"),
            "last_full_raise_size": public.get("last_full_raise_size"),
            "pending_responders": list(public.get("pending_responders") or []),
            "expected_actor": public.get("next_actor"),
            "reopen_blocked": list(public.get("reopen_blocked") or []),
            "closed": bool(public.get("closed")),
            "all_in_lock": bool(public.get("all_in_lock")),
            "hand_result": bool(public.get("hand_result")),
            "players": {
                str(actor): {
                    "street_contribution": row.get("street_contribution"),
                    "total_hand_contribution": row.get(
                        "total_hand_contribution"
                    ),
                    "stack_remaining": row.get("stack_remaining"),
                    "folded": bool(row.get("folded")),
                    "all_in": bool(row.get("all_in")),
                    "can_act": bool(row.get("can_act")),
                    "has_pending_response": bool(
                        row.get("has_pending_response")
                    ),
                }
                for actor, row in sorted(players.items())
                if isinstance(row, Mapping)
            },
        }

    @classmethod
    def deterministic_fingerprint(
        cls,
        model: BettingRound,
        *,
        accepted_actions: Sequence[ActionHypothesis] = (),
        unresolved_slots: Sequence[MandatoryMissingActionSlot] = (),
    ) -> str:
        payload = {
            "state": cls._state_projection(model),
            "canonical_accepted_actions": [
                {
                    "actor": row.actor,
                    "semantic_action": row.semantic_type.value,
                    "amount_for_model": row.amount_for_model,
                    "contribution_after": int(row.contribution_after),
                }
                for row in accepted_actions
            ],
            "mandatory_unresolved_slots": [
                cls._slot_signature(row) for row in unresolved_slots
            ],
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _missing_evidence_requirements(
        slot: MandatoryMissingActionSlot,
        evidence: ActionEvidence | Mapping[str, Any] | None,
        resolution: ActionResolution | None = None,
    ) -> list[dict[str, Any]]:
        normalized = (
            evidence
            if isinstance(evidence, ActionEvidence)
            else ActionEvidence.from_mapping(slot.actor, evidence)
            if isinstance(evidence, Mapping)
            else None
        )
        hypotheses = list(slot.legal_action_hypotheses)
        semantics = {
            str(row.get("semantic_action") or "") for row in hypotheses
        }
        requirements: list[dict[str, Any]] = []

        def add(fact: str, reason: str, *, evidence_kind: str) -> None:
            if any(row.get("fact") == fact for row in requirements):
                return
            requirements.append(
                {
                    "fact": fact,
                    "evidence_kind": evidence_kind,
                    "actor": slot.actor,
                    "seat": slot.seat,
                    "reason": reason,
                    "recovery_chain": [
                        "current_frame",
                        "math_rules_state_downstream",
                        "same_hand_same_street_local_frames",
                        "local_evidence_exhausted",
                        "ready_for_api_fallback",
                        "UNKNOWN_OR_UNRESOLVED",
                    ],
                }
            )

        all_in_classes = {
            SemanticType.CALL_ALL_IN.value,
            SemanticType.BET_ALL_IN.value,
            SemanticType.RAISE_TO_ALL_IN.value,
        }
        ordinary_chip_classes = {
            SemanticType.CALL.value,
            SemanticType.BET.value,
            SemanticType.RAISE_TO.value,
        }
        if (
            slot.actor_remaining_stack is None
            and semantics & all_in_classes
            and semantics & ordinary_chip_classes
        ):
            add(
                "stack",
                "Known remaining stack is required to distinguish ordinary and all-in semantics.",
                evidence_kind="numeric",
            )
        has_exact_numeric = bool(
            normalized is not None
            and (
                normalized.contribution_after is not None
                or normalized.sizing_total is not None
                or bool(normalized.candidate_totals)
                or normalized.ledger_contribution_after is not None
                or normalized.pot_contribution_after is not None
                or normalized.downstream_call_target is not None
                or normalized.final_contribution_after is not None
                or normalized.next_hand_contribution_after is not None
                or (
                    normalized.stack_confirmed
                    and normalized.stack_delta is not None
                )
            )
        )
        if semantics & (ordinary_chip_classes | all_in_classes) and not has_exact_numeric:
            add(
                "sizing",
                (
                    "Action type is known but no exact increment/street-total/raise-to "
                    "survives every chip and rules constraint."
                    if normalized is not None
                    and normalized.semantic_confirmed
                    and normalized.semantic_type is not None
                    else "No actor-bound stack delta, contribution, pot/ledger equation, or downstream action selects an exact monetary hypothesis."
                ),
                evidence_kind="numeric",
            )
        if not slot.actor_known_at_slot_creation:
            add(
                "actor",
                "Expected actor identity is not bound to the authoritative roster at this gap.",
                evidence_kind="text_or_identity",
            )
        if len(hypotheses) > 1 and not has_exact_numeric:
            add(
                "numeric_or_text_evidence",
                "Multiple legal semantic or sizing domains remain after math, Rules, actor order, and downstream constraints.",
                evidence_kind="numeric_or_text",
            )
        if resolution is not None:
            first_candidates = {
                (
                    str(sequence[0].get("semantic_action") or ""),
                    sequence[0].get("amount_for_model"),
                )
                for sequence in resolution.surviving_sequences
                if sequence
            }
            surviving_amounts = sorted(
                {
                    int(amount)
                    for _, amount in first_candidates
                    if isinstance(amount, (int, float))
                    and not isinstance(amount, bool)
                }
            )
            surviving_semantics = sorted(
                semantic for semantic, _ in first_candidates if semantic
            )
            if len(surviving_amounts) > 1:
                add(
                    "distinguish_legal_sizing",
                    "Two or more legal exact sizes remain: "
                    + ", ".join(str(value) for value in surviving_amounts)
                    + ".",
                    evidence_kind="numeric",
                )
            if (
                set(surviving_semantics) & all_in_classes
                and set(surviving_semantics) & ordinary_chip_classes
            ):
                add(
                    "all_in_state",
                    "The same chip total remains legal with ordinary and all-in semantics; reliable stack-after or all-in evidence is required.",
                    evidence_kind="numeric_or_visual_state",
                )
            rejection_payload = json.dumps(
                resolution.rejected_candidates,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            if (
                "MANDATORY_CHIP_EQUATIONS_DISAGREE" in rejection_payload
                or "CONFLICTING_STACK_DELTA_OBSERVATIONS" in rejection_payload
            ):
                add(
                    "conflicting_numeric_evidence",
                    "Reliable stack/contribution/pot/ledger equations disagree; the contradiction must be resolved without overwriting DIRECT provenance.",
                    evidence_kind="contradiction_resolution",
                )
            if "DIRECT_SEMANTIC_CONTRADICTION" in rejection_payload:
                add(
                    "direct_rules_contradiction",
                    "Reliable DIRECT action semantics conflict with the legal mathematical state and were preserved as a contradiction.",
                    evidence_kind="contradiction_resolution",
                )
            if (
                resolution.status is ActionResolutionStatus.UNRESOLVED
                and not resolution.surviving_sequences
            ):
                add(
                    "downstream_disambiguation",
                    "Available downstream state does not provide an exact actor-bound equation for this slot.",
                    evidence_kind="structural_or_numeric",
                )
        if resolution is not None and resolution.search_truncated:
            add(
                "downstream_constraint",
                "Hypothesis search was truncated before uniqueness could be proven.",
                evidence_kind="structural",
            )
        return requirements

    @staticmethod
    def legal_hypothesis_report(
        model: BettingRound,
        actor: str,
    ) -> dict[str, Any]:
        """Describe every action class allowed by the state before a slot.

        This is deliberately independent of OCR and downstream consequences.
        Unknown stack caps widen the semantic domain and mark chip-consuming
        classes ``LEGALITY_UNRESOLVED``; they never manufacture an exact size.
        Exact known all-in caps are excluded from ordinary BET/RAISE ranges so
        one physical action has one canonical semantic representation.
        """

        action_order = (
            SemanticType.FOLD,
            SemanticType.CHECK,
            SemanticType.CALL,
            SemanticType.BET,
            SemanticType.RAISE_TO,
            SemanticType.CALL_ALL_IN,
            SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO_ALL_IN,
        )
        rows: list[dict[str, Any]] = []
        excluded_by_action: dict[str, dict[str, Any]] = {}

        def add(
            semantic_type: SemanticType,
            *,
            legality: str = "LEGAL",
            sizing_status: str,
            reason_code: str,
            **sizing: Any,
        ) -> None:
            rows.append(
                {
                    "semantic_action": semantic_type.value,
                    "legality": legality,
                    "sizing_status": sizing_status,
                    "reason_code": reason_code,
                    **sizing,
                }
            )

        def exclude(
            semantic_type: SemanticType,
            reason_code: str,
            reason: str,
            **details: Any,
        ) -> None:
            excluded_by_action.setdefault(
                semantic_type.value,
                {
                    "semantic_action": semantic_type.value,
                    "reason_code": reason_code,
                    "reason": reason,
                    **details,
                },
            )

        invalid_reason: tuple[str, str] | None = None
        if actor not in model.players:
            invalid_reason = (
                "ACTOR_NOT_IN_FROZEN_ROSTER",
                "Actor is not present in the authoritative betting roster.",
            )
        elif actor not in model.eligible_players:
            player = model.players[actor]
            invalid_reason = (
                "ACTOR_NOT_ELIGIBLE",
                "Folded, all-in, or otherwise inactive players cannot act.",
            )
            if player.folded:
                invalid_reason = (
                    "ACTOR_ALREADY_FOLDED",
                    "A folded player cannot receive another voluntary action.",
                )
            elif player.all_in or not player.can_act:
                invalid_reason = (
                    "ACTOR_ALREADY_ALL_IN",
                    "An all-in player remains live but cannot act again.",
                )
        elif model.closed:
            invalid_reason = (
                "BETTING_ROUND_CLOSED",
                "A closed betting round has no voluntary responder.",
            )
        elif actor not in model.pending_responders:
            invalid_reason = (
                "ACTOR_HAS_NO_PENDING_RESPONSE",
                "Actor has already answered the current response cycle.",
            )
        if invalid_reason is not None:
            for semantic_type in action_order:
                exclude(semantic_type, invalid_reason[0], invalid_reason[1])
            return {
                "legal_action_hypotheses": [],
                "excluded_action_classes": [
                    excluded_by_action[action.value] for action in action_order
                ],
            }

        player = model.players[actor]
        contribution = int(player.street_contribution)
        current = int(model.current_target)
        owed = max(0, current - contribution)
        stack = (
            None
            if player.stack_remaining is None
            else max(0, int(player.stack_remaining))
        )
        cap_total = None if stack is None else contribution + stack

        add(
            SemanticType.FOLD,
            sizing_status="NOT_APPLICABLE",
            reason_code=(
                "MODEL_POLICY_FOLD_ALLOWED_WITH_NOTHING_OWED"
                if owed == 0
                else "FOLD_CLOSES_PENDING_RESPONSE"
            ),
            amount=None,
            amount_kind="ZERO_CONTRIBUTION",
        )
        if owed == 0:
            add(
                SemanticType.CHECK,
                sizing_status="NOT_APPLICABLE",
                reason_code="CHECK_AVAILABLE_NOTHING_OWED",
                amount=None,
                amount_kind="ZERO_CONTRIBUTION",
            )
            exclude(
                SemanticType.CALL,
                "CALL_WITH_NOTHING_OWED",
                "CALL requires a positive amount owed.",
            )
            exclude(
                SemanticType.CALL_ALL_IN,
                "CALL_ALL_IN_WITH_NOTHING_OWED",
                "CALL_ALL_IN requires a positive amount owed.",
            )
        else:
            exclude(
                SemanticType.CHECK,
                "CHECK_FACING_TARGET",
                "CHECK is unavailable while chips are owed.",
                amount_owed=owed,
            )
            if stack is None:
                add(
                    SemanticType.CALL,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="EXACT_IF_STACK_COVERS_CALL_WITH_CHIPS_BEHIND",
                    reason_code="UNKNOWN_STACK_CALL_OR_ALL_IN_CLASSIFICATION",
                    amount=owed,
                    amount_kind="INCREMENTAL_EXACT_IF_COVERED",
                )
                add(
                    SemanticType.CALL_ALL_IN,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="DOMAIN",
                    reason_code="UNKNOWN_STACK_CALL_OR_ALL_IN_CLASSIFICATION",
                    amount=None,
                    minimum_amount=1,
                    maximum_amount=owed,
                    amount_kind="INCREMENTAL_ALL_IN_DOMAIN",
                    short_call_possible=True,
                    exact_call_possible=True,
                )
            elif stack <= 0:
                exclude(
                    SemanticType.CALL,
                    "NO_CHIPS_AVAILABLE_FOR_CALL",
                    "Known remaining stack is zero.",
                )
                exclude(
                    SemanticType.CALL_ALL_IN,
                    "NO_CHIPS_AVAILABLE_FOR_CALL",
                    "Known remaining stack is zero.",
                )
            elif stack < owed:
                exclude(
                    SemanticType.CALL,
                    "KNOWN_STACK_CANNOT_COVER_CALL",
                    "Ordinary CALL cannot exceed the known remaining stack.",
                    stack_remaining=stack,
                    amount_owed=owed,
                )
                add(
                    SemanticType.CALL_ALL_IN,
                    sizing_status="EXACT",
                    reason_code="KNOWN_STACK_SHORT_ALL_IN_CALL",
                    amount=stack,
                    amount_kind="INCREMENTAL_SHORT_ALL_IN",
                )
            elif stack == owed:
                exclude(
                    SemanticType.CALL,
                    "EXACT_CALL_CANONICALIZED_AS_ALL_IN",
                    "A call exhausting the known stack has one CALL_ALL_IN representation.",
                    amount_owed=owed,
                )
                add(
                    SemanticType.CALL_ALL_IN,
                    sizing_status="EXACT",
                    reason_code="KNOWN_STACK_EXACT_ALL_IN_CALL",
                    amount=stack,
                    amount_kind="INCREMENTAL_ALL_IN",
                )
            else:
                add(
                    SemanticType.CALL,
                    sizing_status="EXACT",
                    reason_code="KNOWN_STACK_COVERS_CALL_WITH_CHIPS_BEHIND",
                    amount=owed,
                    amount_kind="INCREMENTAL",
                )
                exclude(
                    SemanticType.CALL_ALL_IN,
                    "KNOWN_STACK_EXCEEDS_CALL",
                    "The known stack leaves chips behind after calling.",
                    stack_remaining=stack,
                    amount_owed=owed,
                )

        if current == 0:
            exclude(
                SemanticType.RAISE_TO,
                "RAISE_REQUIRES_OPEN_TARGET",
                "RAISE_TO requires an existing bet or blind target.",
            )
            exclude(
                SemanticType.RAISE_TO_ALL_IN,
                "RAISE_REQUIRES_OPEN_TARGET",
                "RAISE_TO_ALL_IN requires an existing bet or blind target.",
            )
            minimum = max(1, int(model.minimum_open_size or 1))
            if stack is None:
                add(
                    SemanticType.BET,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="RANGE_UNKNOWN_CAP",
                    reason_code="UNKNOWN_STACK_OPEN_BET_DOMAIN",
                    minimum_amount=minimum,
                    maximum_amount=None,
                    amount_kind="INCREMENTAL_RANGE_UNKNOWN_CAP",
                    excludes_all_in_cap=True,
                )
                add(
                    SemanticType.BET_ALL_IN,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="DOMAIN",
                    reason_code="UNKNOWN_STACK_ALL_IN_BET_DOMAIN",
                    amount=None,
                    minimum_amount=1,
                    maximum_amount=None,
                    amount_kind="INCREMENTAL_ALL_IN_DOMAIN",
                    short_bet_possible=True,
                    full_bet_possible=True,
                )
            elif stack <= 0:
                exclude(
                    SemanticType.BET,
                    "NO_CHIPS_AVAILABLE_FOR_BET",
                    "Known remaining stack is zero.",
                )
                exclude(
                    SemanticType.BET_ALL_IN,
                    "NO_CHIPS_AVAILABLE_FOR_BET",
                    "Known remaining stack is zero.",
                )
            else:
                if stack > minimum:
                    add(
                        SemanticType.BET,
                        sizing_status="RANGE",
                        reason_code="KNOWN_STACK_NON_ALL_IN_BET_RANGE",
                        minimum_amount=minimum,
                        maximum_amount=stack - 1,
                        amount_kind="INCREMENTAL_RANGE",
                        excludes_all_in_cap=True,
                    )
                else:
                    exclude(
                        SemanticType.BET,
                        "NO_NON_ALL_IN_BET_SIZE",
                        "The known stack has no legal ordinary bet size below its all-in cap.",
                        minimum_amount=minimum,
                        stack_remaining=stack,
                    )
                add(
                    SemanticType.BET_ALL_IN,
                    sizing_status="EXACT",
                    reason_code="KNOWN_STACK_ALL_IN_BET",
                    amount=stack,
                    amount_kind="INCREMENTAL_ALL_IN",
                    short_bet=bool(stack < minimum),
                )
        else:
            exclude(
                SemanticType.BET,
                "BET_UNAVAILABLE_AFTER_OPEN_TARGET",
                "An open target requires CALL or RAISE_TO semantics.",
                current_target=current,
            )
            exclude(
                SemanticType.BET_ALL_IN,
                "BET_UNAVAILABLE_AFTER_OPEN_TARGET",
                "An open target requires CALL_ALL_IN or RAISE_TO_ALL_IN semantics.",
                current_target=current,
            )
            minimum_raise = int(
                model.last_full_raise_size
                or model.minimum_open_size
                or current
                or 1
            )
            minimum_to = current + minimum_raise
            if actor in model.reopen_blocked:
                for semantic_type in (
                    SemanticType.RAISE_TO,
                    SemanticType.RAISE_TO_ALL_IN,
                ):
                    exclude(
                        semantic_type,
                        "SHORT_ALL_IN_DID_NOT_REOPEN_RAISE",
                        "Actor already acted after the last full raise and may only fold or call.",
                        minimum_full_raise_to=minimum_to,
                    )
            elif stack is None:
                add(
                    SemanticType.RAISE_TO,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="RANGE_UNKNOWN_CAP",
                    reason_code="UNKNOWN_STACK_NON_ALL_IN_RAISE_DOMAIN",
                    minimum_raise_to=minimum_to,
                    maximum_raise_to=None,
                    amount_kind="TOTAL_CONTRIBUTION_RANGE_UNKNOWN_CAP",
                    excludes_all_in_cap=True,
                )
                add(
                    SemanticType.RAISE_TO_ALL_IN,
                    legality="LEGALITY_UNRESOLVED",
                    sizing_status="DOMAIN",
                    reason_code="UNKNOWN_STACK_ALL_IN_RAISE_DOMAIN",
                    amount=None,
                    minimum_raise_to=current + 1,
                    minimum_full_raise_to=minimum_to,
                    maximum_raise_to=None,
                    amount_kind="TOTAL_CONTRIBUTION_ALL_IN_DOMAIN",
                    short_raise_possible=True,
                    full_raise_possible=True,
                )
            else:
                if cap_total is not None and cap_total > minimum_to:
                    add(
                        SemanticType.RAISE_TO,
                        sizing_status="RANGE",
                        reason_code="KNOWN_STACK_NON_ALL_IN_RAISE_RANGE",
                        minimum_raise_to=minimum_to,
                        maximum_raise_to=cap_total - 1,
                        amount_kind="TOTAL_CONTRIBUTION_RANGE",
                        excludes_all_in_cap=True,
                    )
                else:
                    exclude(
                        SemanticType.RAISE_TO,
                        "NO_NON_ALL_IN_FULL_RAISE_SIZE",
                        "The known cap has no full ordinary raise size below all-in.",
                        minimum_full_raise_to=minimum_to,
                        maximum_total_contribution=cap_total,
                    )
                if cap_total is not None and cap_total > current:
                    add(
                        SemanticType.RAISE_TO_ALL_IN,
                        sizing_status="EXACT",
                        reason_code="KNOWN_STACK_ALL_IN_RAISE",
                        amount=cap_total,
                        amount_kind="TOTAL_CONTRIBUTION_ALL_IN",
                        short_raise=bool(cap_total < minimum_to),
                        full_raise=bool(cap_total >= minimum_to),
                    )
                else:
                    exclude(
                        SemanticType.RAISE_TO_ALL_IN,
                        "KNOWN_STACK_CANNOT_RAISE_ABOVE_TARGET",
                        "The known total contribution cap does not exceed the current target.",
                        current_target=current,
                        maximum_total_contribution=cap_total,
                    )

        present = {str(row["semantic_action"]) for row in rows}
        for semantic_type in action_order:
            if semantic_type.value not in present and semantic_type.value not in excluded_by_action:
                exclude(
                    semantic_type,
                    "ACTION_CLASS_NOT_AVAILABLE_IN_STATE",
                    "Action class is unavailable in the authoritative state before this slot.",
                )
        return {
            "legal_action_hypotheses": rows,
            "excluded_action_classes": [
                excluded_by_action[action.value]
                for action in action_order
                if action.value in excluded_by_action
            ],
        }

    @staticmethod
    def legal_hypotheses(model: BettingRound, actor: str) -> list[dict[str, Any]]:
        return list(
            BettingRoundReconstructionEngine.legal_hypothesis_report(
                model,
                actor,
            )["legal_action_hypotheses"]
        )

    def materialize_slot(
        self,
        model: BettingRound,
        *,
        hand_id: str,
        seat_by_actor: Mapping[str, int],
        action_order_index: int,
        source_gap_boundaries: Mapping[str, Any] | None = None,
        previous_canonical_action: Mapping[str, Any] | None = None,
        next_observed_event: Mapping[str, Any] | None = None,
        evidence: ActionEvidence | Mapping[str, Any] | None = None,
    ) -> MandatoryMissingActionSlot | None:
        actor_state = model.expected_actor_snapshot()
        actor = actor_state.get("expected_actor")
        if actor is None or actor not in model.players:
            return None
        actor_state["expected_actor_seat"] = seat_by_actor.get(str(actor))
        player = model.players[actor]
        evidence_public: list[dict[str, Any]] = []
        if isinstance(evidence, ActionEvidence):
            evidence_public.append(evidence.public())
        elif isinstance(evidence, Mapping):
            evidence_public.append(dict(evidence))
        evidence_state = (
            evidence.seat_state
            if isinstance(evidence, ActionEvidence)
            else str((evidence or {}).get("seat_state") or "")
            if isinstance(evidence, Mapping)
            else ""
        )
        evidence_confirmed = (
            evidence.seat_status_confirmed
            if isinstance(evidence, ActionEvidence)
            else bool((evidence or {}).get("seat_status_confirmed"))
            if isinstance(evidence, Mapping)
            else False
        )
        partial_semantic: str | None = None
        partial_candidate_totals: list[int] = []
        partial_all_in: bool | None = None
        if isinstance(evidence, ActionEvidence):
            if evidence.semantic_confirmed and evidence.semantic_type is not None:
                partial_semantic = evidence.semantic_type.value
            partial_candidate_totals = list(evidence.candidate_totals)
            if evidence.visual_all_in or evidence.stack_after == 0:
                partial_all_in = True
            elif evidence.stack_after is not None and evidence.stack_after > 0:
                partial_all_in = False
        elif isinstance(evidence, Mapping):
            if bool(evidence.get("semantic_confirmed")):
                partial_semantic = str(
                    evidence.get("semantic_action")
                    or evidence.get("semantic_type")
                    or ""
                ).upper() or None
            partial_candidate_totals = [
                int(value)
                for value in evidence.get("candidate_totals") or []
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            ]
            stack_after = evidence.get("stack_after")
            if bool(evidence.get("visual_all_in")) or stack_after == 0:
                partial_all_in = True
            elif isinstance(stack_after, (int, float)) and stack_after > 0:
                partial_all_in = False
        legal_report = self.legal_hypothesis_report(model, str(actor))
        slot = MandatoryMissingActionSlot(
            hand_id=str(hand_id),
            street=str(model.street),
            actor=str(actor),
            seat=seat_by_actor.get(str(actor)),
            action_order_index=int(action_order_index),
            source_gap_boundaries=dict(source_gap_boundaries or {}),
            previous_canonical_action=(
                dict(previous_canonical_action)
                if previous_canonical_action is not None
                else None
            ),
            next_observed_event=(
                dict(next_observed_event)
                if next_observed_event is not None
                else None
            ),
            amount_to_call=max(
                0, int(model.current_target - player.street_contribution)
            ),
            current_bet=int(model.current_target),
            actor_contribution=int(player.street_contribution),
            actor_remaining_stack=player.stack_remaining,
            last_full_raise=model.last_full_raise_size,
            reopening_state={
                "raise_reopened": actor not in model.reopen_blocked,
                "reopen_blocked": actor in model.reopen_blocked,
                "blocked_actors": sorted(model.reopen_blocked),
            },
            pending_responders_before=list(
                actor_state.get("pending_responders") or []
            ),
            state_before_slot=dict(actor_state),
            source_action=(
                dict(previous_canonical_action)
                if previous_canonical_action is not None
                else None
            ),
            actor_order_authority=str(
                actor_state.get("actor_order_authority")
                or "BettingRound.next_actor/current_reconstruction_state"
            ),
            actor_known_at_slot_creation=True,
            expected_actor_reason=str(
                actor_state.get("expected_actor_reason") or ""
            )
            or None,
            legal_action_hypotheses=list(
                legal_report["legal_action_hypotheses"]
            ),
            excluded_action_classes=list(
                legal_report["excluded_action_classes"]
            ),
            evidence=evidence_public,
            seat_status=(
                str(evidence_state).upper()
                if evidence_confirmed and evidence_state
                else None
            ),
            partial_knowledge={
                "semantic_action": partial_semantic,
                "amount_to_call": max(
                    0, int(model.current_target - player.street_contribution)
                ),
                "current_target": int(model.current_target),
                "street_contribution_before": int(
                    player.street_contribution
                ),
                "candidate_street_totals": partial_candidate_totals,
                "all_in": partial_all_in,
            },
        )
        slot.state_checkpoint_fingerprint = self.deterministic_fingerprint(
            model,
            unresolved_slots=[slot],
        )
        slot.missing_evidence_requirements = self._missing_evidence_requirements(
            slot,
            evidence,
        )
        return slot

    def complete(
        self,
        model: BettingRound,
        *,
        hand_id: str,
        seat_by_actor: Mapping[str, int],
        evidence_by_actor: Mapping[str, ActionEvidence | Mapping[str, Any]],
        consequence: DownstreamConsequence,
        chip_constraints: Sequence[
            HypothesisChipConstraints | Mapping[str, Any]
        ] = (),
        source_gap_boundaries: Mapping[str, Any] | None = None,
        previous_canonical_action: Mapping[str, Any] | None = None,
        next_observed_event: Mapping[str, Any] | None = None,
        action_order_start: int = 0,
        winner_actor: str | None = None,
        must_remain_live: Sequence[str] = (),
        required_uncalled_return_actor: str | None = None,
        required_uncalled_return_amount: int | None = None,
    ) -> BettingRoundCompletion:
        # ``model`` is the authoritative BettingRound supplied by the caller.
        # A candidate is still probed on a clone, but every SUPPORTED result is
        # committed immediately before the next slot is generated.  No list of
        # hypotheses survives a state transition.
        working = model
        slots: list[MandatoryMissingActionSlot] = []
        iteration_trace: list[dict[str, Any]] = []
        applied_validations: list[ActionValidation] = []
        previous = (
            dict(previous_canonical_action)
            if previous_canonical_action is not None
            else None
        )
        applied_prefix: list[ActionHypothesis] = []
        aggregate = ActionResolution(
            status=ActionResolutionStatus.UNRESOLVED,
            consequence=consequence,
            expected_actor=working.next_actor(),
        )
        stop_reason = ReconstructionStopReason.NO_PROGRESS.value

        def extend_unique(target: list[Any], values: Sequence[Any]) -> None:
            seen = {
                json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
                for row in target
            }
            for row in values:
                signature = json.dumps(
                    row, ensure_ascii=False, sort_keys=True, default=str
                )
                if signature not in seen:
                    target.append(deepcopy(row))
                    seen.add(signature)

        for iteration_index in range(1, self.max_iterations + 1):
            if working.closed or working.next_actor() is None:
                stop_reason = (
                    ReconstructionStopReason.HAND_CLOSED.value
                    if working.hand_result
                    else ReconstructionStopReason.ROUND_CLOSED.value
                )
                break

            expected = str(working.next_actor())
            slot = self.materialize_slot(
                working,
                hand_id=hand_id,
                seat_by_actor=seat_by_actor,
                action_order_index=action_order_start + len(applied_prefix),
                source_gap_boundaries=source_gap_boundaries,
                previous_canonical_action=previous,
                next_observed_event=next_observed_event,
                evidence=evidence_by_actor.get(expected),
            )
            if slot is None:
                stop_reason = ReconstructionStopReason.NO_PROGRESS.value
                break
            slot.fixpoint_iteration = int(iteration_index)
            fingerprint_before = self.deterministic_fingerprint(
                working,
                accepted_actions=applied_prefix,
                unresolved_slots=[slot],
            )
            slot.state_checkpoint_fingerprint = fingerprint_before
            state_before = self._state_projection(working)

            local = self.resolver.resolve(
                working,
                evidence_by_actor=evidence_by_actor,
                chip_constraints=chip_constraints,
                consequence=consequence,
                winner_actor=winner_actor,
                must_remain_live=must_remain_live,
                required_uncalled_return_actor=required_uncalled_return_actor,
                required_uncalled_return_amount=required_uncalled_return_amount,
            )
            if not aggregate.candidate_actions_before:
                aggregate.candidate_actions_before = list(
                    local.candidate_actions_before
                )
            aggregate.search_truncated = bool(
                aggregate.search_truncated or local.search_truncated
            )
            extend_unique(aggregate.rejected_candidates, local.rejected_candidates)
            extend_unique(aggregate.evidence, local.evidence)
            extend_unique(
                aggregate.math_candidate_audits,
                local.math_candidate_audits,
            )
            aggregate.reason_codes = list(
                dict.fromkeys(aggregate.reason_codes + local.reason_codes)
            )
            aggregate.surviving_sequences = list(local.surviving_sequences)

            constraints_applied: list[dict[str, Any]] = [
                {
                    "constraint": "LEGAL_HYPOTHESIS_REPORT",
                    "authority": "BettingRound",
                },
                {
                    "constraint": "DOWNSTREAM_CONSEQUENCE",
                    "value": consequence.value,
                },
            ]
            if must_remain_live:
                constraints_applied.append(
                    {
                        "constraint": "PLAYER_SURVIVAL",
                        "actors": sorted(str(row) for row in must_remain_live),
                    }
                )
            if winner_actor is not None:
                constraints_applied.append(
                    {"constraint": "WINNER", "actor": str(winner_actor)}
                )
            if required_uncalled_return_actor is not None:
                constraints_applied.append(
                    {
                        "constraint": "UNCALLED_RETURN",
                        "actor": str(required_uncalled_return_actor),
                        "amount": required_uncalled_return_amount,
                    }
                )
            for evidence_row in local.evidence:
                constraints_applied.append(
                    {"constraint": "ACTOR_BOUND_EVIDENCE", "value": evidence_row}
                )
            for math_constraint in chip_constraints:
                public_constraint = (
                    math_constraint.public()
                    if isinstance(math_constraint, HypothesisChipConstraints)
                    else dict(math_constraint)
                    if isinstance(math_constraint, Mapping)
                    else None
                )
                if public_constraint is not None:
                    constraints_applied.append(
                        {
                            "constraint": "CONTINUOUS_CHIP_ACCOUNTING",
                            "value": public_constraint,
                        }
                    )

            surviving_hypotheses: list[dict[str, Any]] = []
            first_by_signature: dict[tuple[Any, ...], dict[str, Any]] = {}
            for sequence in local.surviving_sequences:
                if not sequence:
                    continue
                first = dict(sequence[0])
                signature = (
                    first.get("actor"),
                    first.get("semantic_action"),
                    first.get("amount_for_model"),
                )
                first_by_signature.setdefault(signature, first)
            surviving_hypotheses.extend(first_by_signature.values())
            hypothesis = (
                local.resolved_sequence[0]
                if local.resolved_sequence
                else None
            )
            if hypothesis is not None and not surviving_hypotheses:
                surviving_hypotheses.append(hypothesis.public())

            trace: dict[str, Any] = {
                "iteration_index": int(iteration_index),
                "state_before": state_before,
                "mandatory_slot_before": slot.public(),
                "legal_hypotheses_before": list(
                    slot.legal_action_hypotheses
                ),
                "constraints_applied": constraints_applied,
                "rejected_hypotheses": list(local.rejected_candidates),
                "math_candidate_audits": list(local.math_candidate_audits),
                "surviving_hypotheses": surviving_hypotheses,
                "derived_action": None,
                "apply_status": None,
                "state_after": state_before,
                "expected_actor_after": expected,
                "pending_responders_after": list(
                    state_before.get("pending_responders") or []
                ),
                "new_slot_after": slot.public(),
                "fingerprint_before": fingerprint_before,
                "fingerprint_after": fingerprint_before,
                "progress_made": False,
                "stop_reason": None,
            }

            allowed_semantics = {
                str(row.get("semantic_action") or "")
                for row in slot.legal_action_hypotheses
            }
            if (
                hypothesis is not None
                and (
                    hypothesis.actor != expected
                    or hypothesis.semantic_type.value not in allowed_semantics
                )
            ):
                rejection = {
                    "actor": hypothesis.actor,
                    "candidate": hypothesis.semantic_type.value,
                    "reason_code": ActionResolutionReason.CONTRADICTED_NO_LEGAL_HYPOTHESIS.value,
                    "details": {
                        "expected_actor": expected,
                        "legal_semantics": sorted(allowed_semantics),
                    },
                }
                aggregate.rejected_candidates.append(rejection)
                local.rejected_candidates.append(rejection)
                local.status = ActionResolutionStatus.CONTRADICTED
                hypothesis = None

            if hypothesis is None:
                slot.provenance = local.status.value
                slot.rejection_reasons = list(local.rejected_candidates)
                slot.missing_evidence_requirements = (
                    self._missing_evidence_requirements(
                        slot,
                        evidence_by_actor.get(expected),
                        local,
                    )
                )
                slots.append(slot)
                aggregate.status = local.status
                aggregate.expected_actor = expected
                stop_reason = ReconstructionStopReason.NO_PROGRESS.value
                trace["rejected_hypotheses"] = list(
                    local.rejected_candidates
                )
                trace["new_slot_after"] = slot.public()
                trace["stop_reason"] = stop_reason
                iteration_trace.append(trace)
                break

            candidate_working = deepcopy(working)
            if hypothesis.stack_before is not None:
                candidate_working.players[
                    hypothesis.actor
                ].stack_remaining = int(hypothesis.stack_before)
            applied = candidate_working.apply(
                hypothesis.semantic_type,
                hypothesis.actor,
                hypothesis.amount_for_model,
            )
            trace["derived_action"] = hypothesis.public()
            trace["apply_status"] = applied.status.value
            if applied.status is not ValidationStatus.SUPPORTED:
                unresolved = applied.status is ValidationStatus.UNRESOLVED
                rejection = {
                    "actor": hypothesis.actor,
                    "candidate": hypothesis.semantic_type.value,
                    "reason_code": (
                        ActionResolutionReason.UNRESOLVED_INSUFFICIENT_EVIDENCE.value
                        if unresolved
                        else ActionResolutionReason.REJECTED_ACTION_ILLEGAL.value
                    ),
                    "details": {
                        "validation_status": applied.status.value,
                        "contradictions": list(applied.contradictions),
                        "unresolved": list(applied.unresolved),
                    },
                }
                slot.provenance = (
                    ActionResolutionStatus.UNRESOLVED.value
                    if unresolved
                    else ActionResolutionStatus.CONTRADICTED.value
                )
                slot.rejection_reasons = [rejection]
                slot.missing_evidence_requirements = (
                    self._missing_evidence_requirements(
                        slot,
                        evidence_by_actor.get(expected),
                        local,
                    )
                )
                slots.append(slot)
                aggregate.status = (
                    ActionResolutionStatus.UNRESOLVED
                    if unresolved
                    else ActionResolutionStatus.CONTRADICTED
                )
                aggregate.rejected_candidates.append(rejection)
                aggregate.reason_codes = list(
                    dict.fromkeys(
                        aggregate.reason_codes + [str(rejection["reason_code"])]
                    )
                )
                aggregate.expected_actor = expected
                stop_reason = ReconstructionStopReason.NO_PROGRESS.value
                trace["rejected_hypotheses"] = list(
                    trace["rejected_hypotheses"]
                ) + [rejection]
                trace["new_slot_after"] = slot.public()
                trace["stop_reason"] = stop_reason
                iteration_trace.append(trace)
                break

            # Commit exactly one newly proven action to the same authoritative
            # round, then discard every remaining hypothesis from ``local``.
            working.__dict__.clear()
            working.__dict__.update(candidate_working.__dict__)
            slot.final_resolution = hypothesis.public()
            slot.provenance = "DERIVED_MISSING_SLOT"
            slot.automatic = bool(hypothesis.automatic)
            slot.seat_status = hypothesis.seat_state or slot.seat_status
            slot.confidence = min(
                0.99,
                0.82 + 0.03 * len(set(hypothesis.evidence)),
            )
            slot.rejection_reasons = [
                dict(row)
                for row in local.rejected_candidates
                if str(row.get("actor") or "") == hypothesis.actor
            ]
            slot.blocker = False
            slot.missing_evidence_requirements = []
            slots.append(slot)
            applied_prefix.append(hypothesis)
            applied_validations.append(applied)
            aggregate.resolved_sequence = list(applied_prefix)
            previous = hypothesis.public()

            new_slot = None
            if not working.closed and working.next_actor() is not None:
                next_actor = str(working.next_actor())
                new_slot = self.materialize_slot(
                    working,
                    hand_id=hand_id,
                    seat_by_actor=seat_by_actor,
                    action_order_index=action_order_start + len(applied_prefix),
                    source_gap_boundaries=source_gap_boundaries,
                    previous_canonical_action=previous,
                    next_observed_event=next_observed_event,
                    evidence=evidence_by_actor.get(next_actor),
                )
                if new_slot is not None:
                    new_slot.fixpoint_iteration = int(iteration_index + 1)
            fingerprint_after = self.deterministic_fingerprint(
                working,
                accepted_actions=applied_prefix,
                unresolved_slots=[new_slot] if new_slot is not None else [],
            )
            progress_made = fingerprint_after != fingerprint_before
            trace.update(
                {
                    "state_after": self._state_projection(working),
                    "expected_actor_after": working.next_actor(),
                    "pending_responders_after": sorted(
                        working.pending_responders & working.eligible_players
                    ),
                    "new_slot_after": (
                        new_slot.public() if new_slot is not None else None
                    ),
                    "fingerprint_after": fingerprint_after,
                    "progress_made": bool(progress_made),
                }
            )
            if not progress_made:
                stop_reason = ReconstructionStopReason.NO_PROGRESS.value
                trace["stop_reason"] = stop_reason
                aggregate.status = ActionResolutionStatus.UNRESOLVED
                iteration_trace.append(trace)
                break
            if working.closed or working.next_actor() is None:
                stop_reason = (
                    ReconstructionStopReason.HAND_CLOSED.value
                    if working.hand_result
                    else ReconstructionStopReason.ROUND_CLOSED.value
                )
                trace["stop_reason"] = stop_reason
                aggregate.status = ActionResolutionStatus.DERIVED_MULTI_EVIDENCE
                aggregate.expected_actor = None
                iteration_trace.append(trace)
                break
            if iteration_index == self.max_iterations:
                stop_reason = ReconstructionStopReason.ITERATION_LIMIT.value
                trace["stop_reason"] = stop_reason
                aggregate.status = ActionResolutionStatus.UNRESOLVED
                aggregate.expected_actor = working.next_actor()
                if new_slot is not None:
                    new_slot.provenance = ActionResolutionStatus.UNRESOLVED.value
                    new_slot.rejection_reasons = [
                        {
                            "reason_code": "FIXPOINT_ITERATION_LIMIT_REACHED",
                            "details": {
                                "iteration_limit": self.max_iterations
                            },
                        }
                    ]
                    new_slot.missing_evidence_requirements.append(
                        {
                            "fact": "fixpoint_capacity",
                            "evidence_kind": "diagnostic",
                            "actor": new_slot.actor,
                            "seat": new_slot.seat,
                            "reason": "Hard reconstruction iteration limit was reached before closure.",
                            "recovery_chain": ["diagnostic_error"],
                        }
                    )
                    slots.append(new_slot)
                iteration_trace.append(trace)
                break
            trace["stop_reason"] = None
            iteration_trace.append(trace)

        aggregate.resolved_sequence = list(applied_prefix)
        if not working.closed:
            aggregate.expected_actor = working.next_actor()
        completed = bool(
            working.closed
            and not working.pending_responders
            and slots
            and not any(slot.blocker for slot in slots)
            and stop_reason
            in {
                ReconstructionStopReason.ROUND_CLOSED.value,
                ReconstructionStopReason.HAND_CLOSED.value,
            }
        )
        return BettingRoundCompletion(
            status=aggregate.status,
            consequence=consequence,
            slots=slots,
            resolved_sequence=list(applied_prefix),
            pending_responders_after=sorted(
                working.pending_responders & working.eligible_players
            ),
            round_closed=bool(completed),
            transition_allowed=bool(completed),
            resolution=aggregate,
            iteration_trace=iteration_trace,
            stop_reason=stop_reason,
            iteration_limit=self.max_iterations,
            applied_validations=applied_validations,
        )

    def complete_with_local_evidence(
        self,
        model: BettingRound,
        *,
        hand_id: str,
        seat_by_actor: Mapping[str, int],
        evidence_by_actor: Mapping[
            str, ActionEvidence | Mapping[str, Any]
        ],
        consequence: DownstreamConsequence,
        local_observations: Sequence[Any],
        chip_constraints: Sequence[
            HypothesisChipConstraints | Mapping[str, Any]
        ] = (),
        hand_epoch_id: str | None = None,
        hand_start_frame: int | None = None,
        hand_end_frame: int | None = None,
        street_boundary_safe: bool = True,
        source_gap_boundaries: Mapping[str, Any] | None = None,
        previous_canonical_action: Mapping[str, Any] | None = None,
        next_observed_event: Mapping[str, Any] | None = None,
        action_order_start: int = 0,
        winner_actor: str | None = None,
        must_remain_live: Sequence[str] = (),
        required_uncalled_return_actor: str | None = None,
        required_uncalled_return_amount: int | None = None,
        minimum_local_confidence: float = 0.75,
        maximum_local_frames: int = 64,
        nearest_frame_distance: int = 40,
    ) -> LocalEvidenceBettingRoundCompletion:
        """Retry an unresolved slot with scoped visual observations.

        The local layer only selects evidence.  Every selected set is projected
        into :class:`ActionEvidence` and sent back through the existing
        :class:`ConsequenceActionResolver`.  A successful trial is then applied
        once by :meth:`complete` to the authoritative ``BettingRound``.
        """

        from .local_evidence import (
            LocalEvidenceRecoveryEngine,
            LocalRecoveryRequest,
            Stage6LocalDecision,
            project_action_evidence,
        )

        normalized_evidence: dict[str, ActionEvidence] = {
            str(actor): (
                value
                if isinstance(value, ActionEvidence)
                else ActionEvidence.from_mapping(str(actor), value)
            )
            for actor, value in evidence_by_actor.items()
        }
        complete_kwargs = {
            "hand_id": hand_id,
            "seat_by_actor": seat_by_actor,
            "consequence": consequence,
            "chip_constraints": chip_constraints,
            "source_gap_boundaries": source_gap_boundaries,
            "previous_canonical_action": previous_canonical_action,
            "next_observed_event": next_observed_event,
            "action_order_start": action_order_start,
            "winner_actor": winner_actor,
            "must_remain_live": must_remain_live,
            "required_uncalled_return_actor": required_uncalled_return_actor,
            "required_uncalled_return_amount": required_uncalled_return_amount,
        }
        completions = [
            self.complete(
                model,
                evidence_by_actor=normalized_evidence,
                **complete_kwargs,
            )
        ]
        recovery_results: list[dict[str, Any]] = []
        recovery_engine = LocalEvidenceRecoveryEngine()

        for _ in range(self.max_iterations):
            current = completions[-1]
            blockers = [slot for slot in current.slots if slot.blocker]
            if not blockers or model.closed or model.next_actor() is None:
                break
            slot = blockers[-1]
            actor = str(slot.actor)
            base_evidence = normalized_evidence.get(
                actor, ActionEvidence(actor=actor, seat=slot.seat)
            )
            gap = dict(slot.source_gap_boundaries or {})
            before_boundary = gap.get("before_source_frame_index")
            after_boundary = gap.get("after_source_frame_index")
            anchor_candidates = [
                base_evidence.source_frame_index,
                before_boundary,
                after_boundary,
                hand_start_frame,
            ]
            anchor = next(
                (
                    int(value)
                    for value in anchor_candidates
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ),
                0,
            )
            missing_facts = tuple(
                str(row.get("fact") or "")
                for row in slot.missing_evidence_requirements
                if row.get("fact")
            )
            wants_stack = any("stack" in fact for fact in missing_facts)
            wants_action = any(
                token in fact
                for fact in missing_facts
                for token in ("sizing", "numeric", "all_in", "actor")
            )
            roi_types: list[str] = []
            if wants_action or not missing_facts:
                roi_types.extend(["action_label", "action_sizing"])
            if wants_stack or wants_action or not missing_facts:
                roi_types.extend(["stack_before", "stack_after"])
            if any("contribution" in fact for fact in missing_facts):
                roi_types.append("contribution_after")
            roi_types = list(dict.fromkeys(roi_types))

            if not roi_types:
                state_fingerprint = self.deterministic_fingerprint(model)
                recovery_results.append(
                    {
                        "status": ActionResolutionStatus.UNRESOLVED.value,
                        "classification": (
                            "LOCAL_RECOVERY_SKIPPED_NO_TARGETABLE_ROI"
                        ),
                        "diagnostic_code": (
                            "LOCAL_RECOVERY_SKIPPED_NO_TARGETABLE_ROI"
                        ),
                        "hand_id": str(hand_id),
                        "hand_epoch_id": str(hand_epoch_id or hand_id),
                        "street": str(slot.street),
                        "actor": actor,
                        "seat": slot.seat,
                        "action_order_index": int(slot.action_order_index),
                        "missing_evidence_requirements": [
                            dict(row)
                            for row in slot.missing_evidence_requirements
                        ],
                        "missing_requirements": list(missing_facts),
                        "roi_types": [],
                        "reason": (
                            "Missing evidence requirements do not map to a "
                            "targetable same-street visual ROI."
                        ),
                        "local_recovery_attempted": False,
                        "local_recovery_request_created": False,
                        "authoritative_betting_state_mutated": False,
                        "authoritative_state_fingerprint_before": (
                            state_fingerprint
                        ),
                        "authoritative_state_fingerprint_after": (
                            self.deterministic_fingerprint(model)
                        ),
                        "frames_inspected": [],
                        "roi_reads": 0,
                        "ocr_calls": 0,
                        "api_calls": 0,
                        "cross_street_visual_leakage": 0,
                    }
                )
                break

            request = LocalRecoveryRequest(
                hand_id=str(hand_id),
                hand_epoch_id=str(hand_epoch_id or hand_id),
                street=str(slot.street),
                actor=actor,
                seat=slot.seat,
                action_order_index=int(slot.action_order_index),
                anchor_frame_index=anchor,
                roi_types=tuple(roi_types),
                hand_start_frame=hand_start_frame,
                hand_end_frame=hand_end_frame,
                event_window_start=(
                    int(after_boundary)
                    if isinstance(after_boundary, (int, float))
                    and not isinstance(after_boundary, bool)
                    else hand_start_frame
                ),
                event_window_end=(
                    int(before_boundary)
                    if isinstance(before_boundary, (int, float))
                    and not isinstance(before_boundary, bool)
                    else hand_end_frame
                ),
                nearest_frame_distance=nearest_frame_distance,
                maximum_frames=maximum_local_frames,
                minimum_confidence=minimum_local_confidence,
                boundary_safe=street_boundary_safe,
                missing_requirements=missing_facts,
            )

            projected_holder: dict[str, ActionEvidence] = {}

            def stage6_resolve(observations: tuple[Any, ...]) -> Stage6LocalDecision:
                projected = project_action_evidence(
                    actor, base_evidence, observations
                )
                projected_holder["evidence"] = projected
                trial_evidence = dict(normalized_evidence)
                trial_evidence[actor] = projected
                trial_kwargs = dict(complete_kwargs)
                trial_kwargs.update(
                    {
                        "source_gap_boundaries": slot.source_gap_boundaries,
                        "previous_canonical_action": slot.previous_canonical_action,
                        "next_observed_event": slot.next_observed_event,
                        "action_order_start": int(slot.action_order_index),
                    }
                )
                trial = self.complete(
                    deepcopy(model),
                    evidence_by_actor=trial_evidence,
                    **trial_kwargs,
                )
                target_identity = {
                    "hand_id": str(slot.hand_id),
                    "street": str(slot.street),
                    "actor": str(slot.actor),
                    "seat": slot.seat,
                    "action_order_index": int(slot.action_order_index),
                }

                def matches_target(value: Mapping[str, Any]) -> bool:
                    return {
                        "hand_id": str(value.get("hand_id") or ""),
                        "street": str(value.get("street") or ""),
                        "actor": str(value.get("actor") or ""),
                        "seat": value.get("seat"),
                        "action_order_index": value.get("action_order_index"),
                    } == target_identity

                target_slot = next(
                    (
                        candidate
                        for candidate in trial.slots
                        if matches_target(candidate.public())
                    ),
                    None,
                )
                target_trace = next(
                    (
                        row
                        for row in trial.iteration_trace
                        if matches_target(
                            dict(row.get("mandatory_slot_before") or {})
                        )
                    ),
                    None,
                )
                semantic_candidates = [
                    dict(row)
                    for row in list(
                        (target_trace or {}).get("surviving_hypotheses") or []
                    )
                    if isinstance(row, Mapping)
                ]
                candidate_signatures = {
                    (
                        str(row.get("semantic_action") or ""),
                        row.get("amount_for_model"),
                    )
                    for row in semantic_candidates
                }
                target_public = target_slot.public() if target_slot else None
                target_closed = bool(
                    target_public
                    and not target_public.get("blocker", True)
                    and target_public.get("final_resolution")
                )
                apply_status = str(
                    (target_trace or {}).get("apply_status") or ""
                ).upper() or None
                common_prefix = (
                    ActionResolutionReason.DERIVED_MAXIMAL_COMMON_LEGAL_PREFIX.value
                    in trial.resolution.reason_codes
                )
                target_unresolved_after = bool(
                    target_public is None
                    or target_public.get("blocker", True)
                    or not target_public.get("final_resolution")
                )
                unique_target = bool(
                    target_closed
                    and apply_status == ValidationStatus.SUPPORTED.value
                    and len(candidate_signatures) == 1
                    and not target_unresolved_after
                )
                return Stage6LocalDecision(
                    status=trial.status.value,
                    unique_supported=unique_target,
                    surviving_hypotheses=len(candidate_signatures),
                    domain_changed=bool(observations),
                    target_resolution={
                        "identity": target_identity,
                        "target_slot_after": target_public,
                        "semantic_candidates": semantic_candidates,
                        "apply_status": apply_status,
                        "target_unresolved_after": target_unresolved_after,
                        "resolver_common_prefix": common_prefix,
                        "partial_common_prefix_only": bool(
                            common_prefix and not target_closed
                        ),
                    },
                    payload={
                        "expected_actor": trial.resolution.expected_actor,
                        "resolved_sequence": [
                            row.public() for row in trial.resolved_sequence
                        ],
                        "reason_codes": list(trial.resolution.reason_codes),
                        "rejected_candidates": list(
                            trial.resolution.rejected_candidates
                        ),
                        "trial_stop_reason": trial.stop_reason,
                    },
                )

            recovery = recovery_engine.recover(
                request,
                local_observations,
                stage6_resolve=stage6_resolve,
            )
            recovery_results.append(recovery.public())
            if recovery.status.value != "SUCCESS":
                break
            projected = projected_holder.get("evidence")
            if projected is None:
                break
            normalized_evidence[actor] = projected
            before_fingerprint = self.deterministic_fingerprint(model)
            retry_kwargs = dict(complete_kwargs)
            prior_resolved = [
                row
                for prior_completion in completions
                for row in prior_completion.resolved_sequence
            ]
            retry_kwargs["action_order_start"] = (
                int(action_order_start) + len(prior_resolved)
            )
            if prior_resolved:
                retry_kwargs["previous_canonical_action"] = (
                    prior_resolved[-1].public()
                )
            next_completion = self.complete(
                model,
                evidence_by_actor=normalized_evidence,
                **retry_kwargs,
            )
            completions.append(next_completion)
            after_fingerprint = self.deterministic_fingerprint(model)
            if after_fingerprint == before_fingerprint:
                break

        return LocalEvidenceBettingRoundCompletion(
            completions=completions,
            local_recovery_results=recovery_results,
            evidence_by_actor=normalized_evidence,
        )


__all__ = [
    "ActionEvidence",
    "ActionHypothesis",
    "ActionResolution",
    "ActionResolutionReason",
    "ActionResolutionStatus",
    "BettingRoundCompletion",
    "BettingRoundReconstructionEngine",
    "ConsequenceActionResolver",
    "DownstreamConsequence",
    "MandatoryMissingActionSlot",
    "LocalEvidenceBettingRoundCompletion",
    "ReconstructionStopReason",
]

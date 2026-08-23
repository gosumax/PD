"""Bounded same-hand/same-street visual evidence recovery.

This module does not infer poker actions.  It selects already available,
actor-bound visual observations inside one authoritative hand epoch and one
physical street, then asks the existing Stage 6 resolver whether the enlarged
evidence set proves one semantic candidate.

Visual recovery is deliberately stricter than downstream reasoning: later
streets may constrain :mod:`reconstruction` logically, but an observation from
another street can never be inspected or projected here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence


BETTING_STREETS = {"preflop", "flop", "turn", "river"}


class LocalRecoveryStatus(str, Enum):
    SUCCESS = "SUCCESS"
    LOCAL_EVIDENCE_EXHAUSTED = "LOCAL_EVIDENCE_EXHAUSTED"
    CONTRADICTION = "CONTRADICTION"
    BOUNDARY_UNSAFE = "BOUNDARY_UNSAFE"


class LocalRecoveryPass(str, Enum):
    NEAREST_FRAMES = "NEAREST_FRAMES"
    EVENT_WINDOW = "EVENT_WINDOW"
    SAME_STREET_EXTENDED = "SAME_STREET_EXTENDED"


class LocalVisibility(str, Enum):
    VISIBLE = "VISIBLE"
    TEMPORARILY_OCCLUDED = "TEMPORARILY_OCCLUDED"
    UNREADABLE = "UNREADABLE"
    ABSENT = "ABSENT"


class TemporalRelation(str, Enum):
    BEFORE_ACTION = "BEFORE_ACTION"
    DURING_ACTION = "DURING_ACTION"
    AFTER_ACTION = "AFTER_ACTION"
    EVENT_VISIBLE = "EVENT_VISIBLE"
    UNKNOWN = "UNKNOWN"


class LocalFactKind(str, Enum):
    ACTION_SEMANTIC = "ACTION_SEMANTIC"
    SIZING_TOTAL = "SIZING_TOTAL"
    CONTRIBUTION_AFTER = "CONTRIBUTION_AFTER"
    STACK_BEFORE = "STACK_BEFORE"
    STACK_AFTER = "STACK_AFTER"
    ALL_IN_STATE = "ALL_IN_STATE"


_TEMPORAL_BINDING: dict[LocalFactKind, frozenset[TemporalRelation]] = {
    LocalFactKind.ACTION_SEMANTIC: frozenset(
        {TemporalRelation.DURING_ACTION, TemporalRelation.EVENT_VISIBLE}
    ),
    LocalFactKind.SIZING_TOTAL: frozenset(
        {TemporalRelation.DURING_ACTION, TemporalRelation.EVENT_VISIBLE}
    ),
    LocalFactKind.CONTRIBUTION_AFTER: frozenset(
        {TemporalRelation.AFTER_ACTION}
    ),
    LocalFactKind.STACK_BEFORE: frozenset({TemporalRelation.BEFORE_ACTION}),
    LocalFactKind.STACK_AFTER: frozenset({TemporalRelation.AFTER_ACTION}),
    LocalFactKind.ALL_IN_STATE: frozenset(
        {TemporalRelation.DURING_ACTION, TemporalRelation.AFTER_ACTION}
    ),
}


def _street(value: Any) -> str:
    return str(value or "").strip().lower()


def _stable_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


@dataclass(frozen=True)
class LocalFrameObservation:
    """One cached or targeted ROI observation with explicit scope."""

    hand_id: str
    street: str
    frame_index: int
    roi_type: str
    fact_kind: LocalFactKind
    actor: str | None = None
    seat: int | None = None
    hand_epoch_id: str | None = None
    physical_street: str | None = None
    raw_value: str = ""
    normalized_value: int | str | bool | None = None
    confidence: float = 0.0
    visibility: LocalVisibility = LocalVisibility.VISIBLE
    occluded: bool = False
    temporal_relation: TemporalRelation = TemporalRelation.UNKNOWN
    hand_identity_confirmed: bool = False
    street_identity_confirmed: bool = False
    transition_ambiguous: bool = False
    ocr_performed: bool = False
    source_roi: str | None = None
    source_rect: tuple[int, int, int, int] | None = None
    source: str = "cached_frame_observation"

    @property
    def fingerprint(self) -> str:
        payload = {
            "hand_id": self.hand_id,
            "hand_epoch_id": self.hand_epoch_id,
            "street": _street(self.street),
            "physical_street": _street(self.physical_street),
            "frame_index": int(self.frame_index),
            "actor": self.actor,
            "seat": self.seat,
            "roi_type": self.roi_type,
            "fact_kind": self.fact_kind.value,
            "raw_value": self.raw_value,
            "normalized_value": self.normalized_value,
            "temporal_relation": self.temporal_relation.value,
            "source": self.source,
        }
        return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()

    def public(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "hand_epoch_id": self.hand_epoch_id,
            "street": _street(self.street),
            "physical_street": _street(self.physical_street) or None,
            "actor": self.actor,
            "seat": self.seat,
            "frame_index": int(self.frame_index),
            "roi_type": self.roi_type,
            "fact_kind": self.fact_kind.value,
            "raw_value": self.raw_value,
            "normalized_value": self.normalized_value,
            "confidence": round(float(self.confidence), 6),
            "visibility": self.visibility.value,
            "occluded": bool(self.occluded),
            "temporal_relation": self.temporal_relation.value,
            "hand_identity_confirmed": bool(self.hand_identity_confirmed),
            "street_identity_confirmed": bool(self.street_identity_confirmed),
            "transition_ambiguous": bool(self.transition_ambiguous),
            "ocr_performed": bool(self.ocr_performed),
            "source_roi": self.source_roi,
            "source_rect": list(self.source_rect) if self.source_rect else None,
            "source": self.source,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class LocalRecoveryRequest:
    hand_id: str
    street: str
    actor: str
    seat: int | None
    anchor_frame_index: int
    roi_types: tuple[str, ...]
    action_order_index: int = 0
    hand_epoch_id: str | None = None
    hand_start_frame: int | None = None
    hand_end_frame: int | None = None
    event_window_start: int | None = None
    event_window_end: int | None = None
    nearest_frame_distance: int = 40
    maximum_frames: int = 64
    minimum_confidence: float = 0.75
    boundary_safe: bool = True
    missing_requirements: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _street(self.street) not in BETTING_STREETS:
            raise ValueError(f"Unsupported betting street: {self.street!r}")
        if not str(self.hand_id).strip():
            raise ValueError("An authoritative hand_id is required")
        if not self.roi_types:
            raise ValueError("At least one targeted ROI type is required")
        if int(self.maximum_frames) <= 0:
            raise ValueError("maximum_frames must be positive")

    def public(self) -> dict[str, Any]:
        return {
            "hand_id": self.hand_id,
            "hand_epoch_id": self.hand_epoch_id,
            "street": _street(self.street),
            "actor": self.actor,
            "seat": self.seat,
            "action_order_index": int(self.action_order_index),
            "anchor_frame_index": int(self.anchor_frame_index),
            "roi_types": list(self.roi_types),
            "hand_frame_interval": [self.hand_start_frame, self.hand_end_frame],
            "event_window": [self.event_window_start, self.event_window_end],
            "nearest_frame_distance": int(self.nearest_frame_distance),
            "maximum_frames": int(self.maximum_frames),
            "minimum_confidence": round(float(self.minimum_confidence), 6),
            "boundary_safe": bool(self.boundary_safe),
            "missing_requirements": list(self.missing_requirements),
        }


@dataclass(frozen=True)
class Stage6LocalDecision:
    """Outcome returned by the existing Stage 6 resolution callback."""

    status: str
    unique_supported: bool
    surviving_hypotheses: int = 0
    domain_changed: bool = False
    target_resolution: Mapping[str, Any] | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "unique_supported": bool(self.unique_supported),
            "surviving_hypotheses": int(self.surviving_hypotheses),
            "domain_changed": bool(self.domain_changed),
            "target_resolution": (
                dict(self.target_resolution)
                if self.target_resolution is not None
                else None
            ),
            "payload": dict(self.payload),
        }


@dataclass
class LocalRecoveryResult:
    status: LocalRecoveryStatus
    request: LocalRecoveryRequest
    classification: str
    candidate_frames: list[int] = field(default_factory=list)
    frames_inspected: list[int] = field(default_factory=list)
    observations_used: list[LocalFrameObservation] = field(default_factory=list)
    rejected_observations: list[dict[str, Any]] = field(default_factory=list)
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    stage6_attempts: list[dict[str, Any]] = field(default_factory=list)
    passes_completed: list[str] = field(default_factory=list)
    exhaustion_reason: str | None = None
    roi_reads: int = 0
    ocr_calls: int = 0
    full_frame_parses: int = 0
    full_video_reruns: int = 0
    cross_street_visual_leakage: int = 0
    final_stage6_decision: Stage6LocalDecision | None = None

    def public(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "classification": self.classification,
            "request": self.request.public(),
            "candidate_frames": list(self.candidate_frames),
            "frames_inspected": list(self.frames_inspected),
            "observations_used": [row.public() for row in self.observations_used],
            "rejected_observations": list(self.rejected_observations),
            "contradictions": list(self.contradictions),
            "stage6_attempts": list(self.stage6_attempts),
            "passes_completed": list(self.passes_completed),
            "exhaustion_reason": self.exhaustion_reason,
            "cost": {
                "frames_inspected": len(set(self.frames_inspected)),
                "roi_reads": int(self.roi_reads),
                "ocr_calls": int(self.ocr_calls),
                "full_frame_parses": int(self.full_frame_parses),
                "full_video_reruns": int(self.full_video_reruns),
            },
            "cross_street_visual_leakage": int(
                self.cross_street_visual_leakage
            ),
            "final_stage6_decision": (
                self.final_stage6_decision.public()
                if self.final_stage6_decision is not None
                else None
            ),
        }


Stage6Resolver = Callable[
    [tuple[LocalFrameObservation, ...]], Stage6LocalDecision
]


class LocalEvidenceRecoveryEngine:
    """Search cached observations in three bounded, fail-closed passes."""

    @staticmethod
    def _scope_rejection(
        request: LocalRecoveryRequest,
        observation: LocalFrameObservation,
    ) -> str | None:
        if not observation.hand_identity_confirmed:
            return "HAND_IDENTITY_UNCONFIRMED"
        if str(observation.hand_id) != str(request.hand_id):
            return "CROSS_HAND_FORBIDDEN"
        if request.hand_epoch_id is not None and str(
            observation.hand_epoch_id or ""
        ) != str(request.hand_epoch_id):
            return "CROSS_HAND_EPOCH_FORBIDDEN"
        frame_index = int(observation.frame_index)
        if (
            request.hand_start_frame is not None
            and frame_index < int(request.hand_start_frame)
        ):
            return "BEFORE_AUTHORITATIVE_HAND_BOUNDARY"
        if (
            request.hand_end_frame is not None
            and frame_index >= int(request.hand_end_frame)
        ):
            return "AT_OR_AFTER_NEXT_HAND_BOUNDARY"
        if not observation.street_identity_confirmed:
            return "STREET_IDENTITY_UNCONFIRMED"
        if observation.transition_ambiguous:
            return "AMBIGUOUS_STREET_BOUNDARY"
        target_street = _street(request.street)
        if _street(observation.street) != target_street:
            return "CROSS_STREET_LOGICAL_FORBIDDEN"
        if not _street(observation.physical_street):
            return "PHYSICAL_STREET_UNCONFIRMED"
        if _street(observation.physical_street) != target_street:
            return "CROSS_STREET_PHYSICAL_FORBIDDEN"
        if str(observation.actor or "") != str(request.actor):
            return "WRONG_ACTOR"
        if (
            request.seat is not None
            and (
                observation.seat is None
                or int(observation.seat) != int(request.seat)
            )
        ):
            return "WRONG_SEAT"
        if str(observation.roi_type) not in set(request.roi_types):
            return "UNTARGETED_ROI"
        allowed_temporal = _TEMPORAL_BINDING[observation.fact_kind]
        if observation.temporal_relation not in allowed_temporal:
            return "WRONG_TEMPORAL_SIDE_OF_ACTION"
        return None

    @staticmethod
    def _target_resolution_rejections(
        request: LocalRecoveryRequest,
        decision: Stage6LocalDecision,
    ) -> list[str]:
        """Return every reason the callback proof cannot close this target."""

        reasons: list[str] = []
        if not decision.unique_supported:
            reasons.append("STAGE6_TARGET_NOT_UNIQUE_SUPPORTED")
        proof = dict(decision.target_resolution or {})
        if not proof:
            reasons.append("TARGET_RESOLUTION_PROOF_MISSING")
            return reasons
        identity = dict(proof.get("identity") or {})
        expected_identity = {
            "hand_id": str(request.hand_id),
            "street": _street(request.street),
            "actor": str(request.actor),
            "seat": request.seat,
            "action_order_index": int(request.action_order_index),
        }
        actual_identity = {
            "hand_id": str(identity.get("hand_id") or ""),
            "street": _street(identity.get("street")),
            "actor": str(identity.get("actor") or ""),
            "seat": identity.get("seat"),
            "action_order_index": identity.get("action_order_index"),
        }
        if actual_identity != expected_identity:
            reasons.append("TARGET_STRUCTURAL_IDENTITY_MISMATCH")

        target_slot = dict(proof.get("target_slot_after") or {})
        if not target_slot:
            reasons.append("TARGET_SLOT_AFTER_MISSING")
        if bool(target_slot.get("blocker", True)):
            reasons.append("TARGET_SLOT_REMAINS_BLOCKER")
        final_resolution = dict(target_slot.get("final_resolution") or {})
        if not final_resolution:
            reasons.append("TARGET_FINAL_RESOLUTION_MISSING")

        candidates = [
            dict(row)
            for row in list(proof.get("semantic_candidates") or [])
            if isinstance(row, Mapping)
        ]
        candidate_signatures = {
            (
                str(row.get("semantic_action") or row.get("semantic_type") or ""),
                row.get("amount_for_model", row.get("amount")),
            )
            for row in candidates
        }
        if len(candidate_signatures) != 1:
            reasons.append("TARGET_SEMANTIC_NOT_UNIQUE")
        semantic = str(
            final_resolution.get("semantic_action")
            or final_resolution.get("semantic_type")
            or ""
        ).upper()
        candidate_semantics = {row[0].upper() for row in candidate_signatures}
        if semantic and candidate_semantics and semantic not in candidate_semantics:
            reasons.append("TARGET_FINAL_SEMANTIC_MISMATCH")
        monetary = semantic in {
            "CALL",
            "CALL_ALL_IN",
            "BET",
            "BET_ALL_IN",
            "RAISE_TO",
            "RAISE_TO_ALL_IN",
        }
        if monetary:
            amounts = {row[1] for row in candidate_signatures if row[1] is not None}
            final_amount = final_resolution.get(
                "amount_for_model", final_resolution.get("amount")
            )
            if len(amounts) != 1 or final_amount not in amounts:
                reasons.append("TARGET_AMOUNT_NOT_UNIQUE")
        if str(proof.get("apply_status") or "").upper() != "SUPPORTED":
            reasons.append("TARGET_APPLY_NOT_SUPPORTED")
        if bool(proof.get("target_unresolved_after", True)):
            reasons.append("TARGET_STILL_UNRESOLVED_AFTER_TRIAL")
        if bool(proof.get("partial_common_prefix_only", False)):
            reasons.append("PARTIAL_COMMON_PREFIX_ONLY")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _pass_for(
        request: LocalRecoveryRequest,
        frame_index: int,
    ) -> LocalRecoveryPass:
        distance = abs(int(frame_index) - int(request.anchor_frame_index))
        if distance <= int(request.nearest_frame_distance):
            return LocalRecoveryPass.NEAREST_FRAMES
        start = request.event_window_start
        end = request.event_window_end
        if (
            (start is None or int(frame_index) >= int(start))
            and (end is None or int(frame_index) <= int(end))
            and (start is not None or end is not None)
        ):
            return LocalRecoveryPass.EVENT_WINDOW
        return LocalRecoveryPass.SAME_STREET_EXTENDED

    @staticmethod
    def _conflicts(
        observations: Sequence[LocalFrameObservation],
    ) -> list[dict[str, Any]]:
        domains: dict[tuple[str, str], dict[str, list[int]]] = {}
        for row in observations:
            if row.normalized_value is None:
                continue
            key = (row.fact_kind.value, row.temporal_relation.value)
            value = _stable_json(row.normalized_value)
            domains.setdefault(key, {}).setdefault(value, []).append(
                int(row.frame_index)
            )
        conflicts: list[dict[str, Any]] = []
        for (fact_kind, temporal), values in domains.items():
            if len(values) <= 1:
                continue
            conflicts.append(
                {
                    "code": "CONFLICTING_SAME_STREET_OBSERVATIONS",
                    "fact_kind": fact_kind,
                    "temporal_relation": temporal,
                    "values": [
                        {"value": json.loads(value), "frames": frames}
                        for value, frames in sorted(values.items())
                    ],
                    "selection_policy": "NO_MAJORITY_NO_SCORING",
                }
            )
        return conflicts

    def recover(
        self,
        request: LocalRecoveryRequest,
        observations: Iterable[LocalFrameObservation],
        *,
        stage6_resolve: Stage6Resolver,
    ) -> LocalRecoveryResult:
        result = LocalRecoveryResult(
            status=LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED,
            request=request,
            classification="D_NO_USABLE_SAME_STREET_EVIDENCE",
        )
        if not request.boundary_safe:
            result.status = LocalRecoveryStatus.BOUNDARY_UNSAFE
            result.classification = "F_UNSAFE_STREET_BOUNDARY"
            result.exhaustion_reason = "TARGET_STREET_BOUNDARY_UNSAFE"
            return result

        grouped: dict[LocalRecoveryPass, list[LocalFrameObservation]] = {
            pass_name: [] for pass_name in LocalRecoveryPass
        }
        boundary_rejections = 0
        for observation in observations:
            reason = self._scope_rejection(request, observation)
            if reason is not None:
                if reason in {
                    "STREET_IDENTITY_UNCONFIRMED",
                    "AMBIGUOUS_STREET_BOUNDARY",
                    "PHYSICAL_STREET_UNCONFIRMED",
                    "CROSS_STREET_PHYSICAL_FORBIDDEN",
                }:
                    boundary_rejections += 1
                result.rejected_observations.append(
                    {
                        "frame_index": int(observation.frame_index),
                        "roi_type": observation.roi_type,
                        "reason": reason,
                    }
                )
                continue
            grouped[self._pass_for(request, observation.frame_index)].append(
                observation
            )

        for rows in grouped.values():
            rows.sort(
                key=lambda row: (
                    abs(
                        int(row.frame_index)
                        - int(request.anchor_frame_index)
                    ),
                    int(row.frame_index),
                    row.roi_type,
                    row.fingerprint,
                )
            )

        used_by_fingerprint: dict[str, LocalFrameObservation] = {}
        inspected_frames: set[int] = set()
        for pass_name in LocalRecoveryPass:
            result.passes_completed.append(pass_name.value)
            for observation in grouped[pass_name]:
                frame_index = int(observation.frame_index)
                if (
                    frame_index not in inspected_frames
                    and len(inspected_frames) >= int(request.maximum_frames)
                ):
                    result.exhaustion_reason = "BOUNDED_FRAME_LIMIT_REACHED"
                    break
                inspected_frames.add(frame_index)
                result.frames_inspected.append(frame_index)
                result.roi_reads += 1
                result.ocr_calls += int(bool(observation.ocr_performed))
                if observation.occluded or observation.visibility is not LocalVisibility.VISIBLE:
                    result.rejected_observations.append(
                        {
                            "frame_index": frame_index,
                            "roi_type": observation.roi_type,
                            "reason": (
                                "TEMPORARILY_OCCLUDED"
                                if observation.occluded
                                or observation.visibility
                                is LocalVisibility.TEMPORARILY_OCCLUDED
                                else observation.visibility.value
                            ),
                        }
                    )
                    continue
                if observation.normalized_value is None:
                    result.rejected_observations.append(
                        {
                            "frame_index": frame_index,
                            "roi_type": observation.roi_type,
                            "reason": "NO_NORMALIZED_VALUE",
                        }
                    )
                    continue
                if float(observation.confidence) < float(
                    request.minimum_confidence
                ):
                    result.rejected_observations.append(
                        {
                            "frame_index": frame_index,
                            "roi_type": observation.roi_type,
                            "reason": "LOW_CONFIDENCE",
                            "confidence": float(observation.confidence),
                        }
                    )
                    continue
                used_by_fingerprint.setdefault(
                    observation.fingerprint, observation
                )

            result.candidate_frames = sorted(
                {
                    int(row.frame_index)
                    for rows in grouped.values()
                    for row in rows
                }
            )
            accepted = tuple(used_by_fingerprint.values())
            if accepted:
                decision = stage6_resolve(accepted)
                result.final_stage6_decision = decision
                target_rejections = self._target_resolution_rejections(
                    request, decision
                )
                result.stage6_attempts.append(
                    {
                        "pass": pass_name.value,
                        "observation_fingerprints": [
                            row.fingerprint for row in accepted
                        ],
                        "decision": decision.public(),
                        "target_acceptance": {
                            "accepted": not target_rejections,
                            "rejection_reasons": target_rejections,
                        },
                    }
                )
                if not target_rejections:
                    result.status = LocalRecoveryStatus.SUCCESS
                    result.classification = (
                        "A_RESOLVED_FROM_NEIGHBOR_FRAME"
                        if pass_name is LocalRecoveryPass.NEAREST_FRAMES
                        else "B_RESOLVED_FROM_OTHER_SAME_STREET_FRAME"
                    )
                    result.observations_used = list(accepted)
                    result.contradictions = self._conflicts(accepted)
                    result.exhaustion_reason = None
                    return result
            if result.exhaustion_reason == "BOUNDED_FRAME_LIMIT_REACHED":
                break

        result.observations_used = list(used_by_fingerprint.values())
        result.contradictions = self._conflicts(result.observations_used)
        if result.contradictions:
            result.status = LocalRecoveryStatus.CONTRADICTION
            result.classification = "E_CONTRADICTORY_LOCAL_EVIDENCE"
            result.exhaustion_reason = (
                "CONFLICTING_LOCAL_OBSERVATIONS_NOT_DISAMBIGUATED_BY_STAGE6"
            )
        elif result.observations_used:
            result.status = LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
            result.classification = "C_NEW_EVIDENCE_BUT_STILL_AMBIGUOUS"
            result.exhaustion_reason = (
                result.exhaustion_reason
                or "STAGE6_REMAINED_NON_UNIQUE_AFTER_ALL_LOCAL_PASSES"
            )
        elif boundary_rejections and not any(grouped.values()):
            result.status = LocalRecoveryStatus.BOUNDARY_UNSAFE
            result.classification = "F_UNSAFE_STREET_BOUNDARY"
            result.exhaustion_reason = "ONLY_UNSAFE_BOUNDARY_FRAMES_AVAILABLE"
        else:
            result.status = LocalRecoveryStatus.LOCAL_EVIDENCE_EXHAUSTED
            result.classification = "D_NO_USABLE_SAME_STREET_EVIDENCE"
            result.exhaustion_reason = (
                result.exhaustion_reason
                or "NO_VISIBLE_HIGH_CONFIDENCE_TARGETED_SAME_STREET_OBSERVATION"
            )
        return result


def project_action_evidence(
    actor: str,
    base: Any,
    observations: Sequence[LocalFrameObservation],
) -> Any:
    """Project local observations into the existing ``ActionEvidence`` type.

    Conflicting observations remain a finite candidate domain; no majority or
    confidence winner is selected here.  Stack equations become trusted only
    when temporally bound before *and* after values are both unique.
    """

    # Local import prevents a module cycle: reconstruction owns poker facts;
    # this module only supplies scoped visual evidence.
    from .reconstruction import ActionEvidence
    from .models import SemanticType

    normalized = (
        base
        if isinstance(base, ActionEvidence)
        else ActionEvidence.from_mapping(actor, base)
        if isinstance(base, Mapping)
        else ActionEvidence(actor=actor)
    )
    totals = {
        int(row.normalized_value)
        for row in observations
        if row.fact_kind is LocalFactKind.SIZING_TOTAL
        and isinstance(row.normalized_value, (int, float))
        and not isinstance(row.normalized_value, bool)
    }
    contributions = {
        int(row.normalized_value)
        for row in observations
        if row.fact_kind is LocalFactKind.CONTRIBUTION_AFTER
        and isinstance(row.normalized_value, (int, float))
        and not isinstance(row.normalized_value, bool)
    }
    stack_before_values = {
        int(row.normalized_value)
        for row in observations
        if row.fact_kind is LocalFactKind.STACK_BEFORE
        and isinstance(row.normalized_value, (int, float))
        and not isinstance(row.normalized_value, bool)
    }
    stack_after_values = {
        int(row.normalized_value)
        for row in observations
        if row.fact_kind is LocalFactKind.STACK_AFTER
        and isinstance(row.normalized_value, (int, float))
        and not isinstance(row.normalized_value, bool)
    }
    semantics: set[SemanticType] = set()
    for row in observations:
        if row.fact_kind is not LocalFactKind.ACTION_SEMANTIC:
            continue
        raw = str(row.normalized_value or "").strip().upper()
        try:
            semantics.add(SemanticType(raw))
        except ValueError:
            continue
    all_in_values = {
        bool(row.normalized_value)
        for row in observations
        if row.fact_kind is LocalFactKind.ALL_IN_STATE
        and isinstance(row.normalized_value, bool)
    }

    stack_pair_unique = (
        len(stack_before_values) == 1 and len(stack_after_values) == 1
    )
    stack_before = (
        next(iter(stack_before_values))
        if len(stack_before_values) == 1
        else normalized.stack_before
    )
    stack_after = (
        next(iter(stack_after_values))
        if len(stack_after_values) == 1
        else normalized.stack_after
    )
    stack_delta = (
        int(stack_after - stack_before)
        if stack_pair_unique
        else normalized.stack_delta
    )
    evidence_tags = list(normalized.evidence)
    for tag in (
        "local_same_hand_same_street",
        "local_temporal_binding",
        *(f"local_observation:{row.fingerprint}" for row in observations),
    ):
        if tag not in evidence_tags:
            evidence_tags.append(tag)

    return replace(
        normalized,
        semantic_type=(
            next(iter(semantics))
            if len(semantics) == 1
            else normalized.semantic_type
        ),
        semantic_confirmed=(
            True if len(semantics) == 1 else normalized.semantic_confirmed
        ),
        stack_before=stack_before,
        stack_after=stack_after,
        stack_delta=stack_delta,
        stack_confirmed=(
            True if stack_pair_unique else normalized.stack_confirmed
        ),
        contribution_after=(
            next(iter(contributions))
            if len(contributions) == 1
            else normalized.contribution_after
        ),
        sizing_total=(
            next(iter(totals))
            if len(totals) == 1
            else normalized.sizing_total
        ),
        candidate_totals=(
            tuple(sorted(totals)) if totals else normalized.candidate_totals
        ),
        visual_all_in=(
            True if all_in_values == {True} else normalized.visual_all_in
        ),
        sizing_confidence=max(
            [normalized.sizing_confidence]
            + [
                float(row.confidence)
                for row in observations
                if row.fact_kind is LocalFactKind.SIZING_TOTAL
            ]
        ),
        source_frame_index=(
            min(
                observations,
                key=lambda row: int(row.frame_index),
            ).frame_index
            if observations
            else normalized.source_frame_index
        ),
        evidence=tuple(evidence_tags),
    )


__all__ = [
    "BETTING_STREETS",
    "LocalEvidenceRecoveryEngine",
    "LocalFactKind",
    "LocalFrameObservation",
    "LocalRecoveryPass",
    "LocalRecoveryRequest",
    "LocalRecoveryResult",
    "LocalRecoveryStatus",
    "LocalVisibility",
    "Stage6LocalDecision",
    "TemporalRelation",
    "project_action_evidence",
]

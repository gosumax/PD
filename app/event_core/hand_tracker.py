"""Table-local shadow hand identity tracker over message occurrences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.inference.models import InferenceEventStatus

from .hand_epoch import (
    BoundaryConfidence,
    HandBoundaryEvidence,
    HandBoundaryReason,
    HandEpoch,
    HandEpochBoundary,
    HandEpochStatus,
    HandOccurrenceMembership,
    HandTrackingSnapshot,
    MembershipRelationship,
    unique_in_order,
)
from .identity import TableIdentity
from .message import MessageOccurrence, OccurrenceStatus


EXPLICIT_HAND_START_EVENT_TYPES = frozenset({"hand_start", "new_hand", "start_hand"})
FORCED_BET_EVENT_TYPES = frozenset({"posts_ante", "posts_small_blind", "posts_big_blind"})
RESULT_EVENT_TYPES = frozenset(
    {
        "collected_main_pot",
        "collected_side_pot",
        "collected_main_pot_with_hand",
        "winner",
        "wins",
    }
)
SHOWDOWN_EVENT_TYPES = frozenset({"shows", "shows_hand", "doesnt_show_hand"})
SOFT_CLOSE_EVENT_TYPES = frozenset({"uncalled_bet_returned"})
ACTION_EVENT_TYPES = frozenset(
    {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
)
STREET_EVENT_TYPES = frozenset(
    {"street_flop", "street_turn", "street_river", "flop", "turn", "river", "board"}
)
NON_HAND_PROGRESS_EVENT_TYPES = frozenset(
    {
        "unmatched",
        "unknown",
        "player_joined",
        "player_left",
        "player_sit_out",
        "player_back_in",
        "player_time_bank",
        "blinds_set",
        "ante_set",
        "blind_level_up",
    }
)


class HandEvidence(BaseModel):
    """Existing normalized semantic signal attached to one visual occurrence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurrence: MessageOccurrence
    event_type: Annotated[str, Field(strict=True, min_length=1)]
    actor: Annotated[str, Field(strict=True, min_length=1)] | None = None
    confidence: BoundaryConfidence = InferenceEventStatus.CONFIRMED
    board_reset: bool = False
    pot_reset: bool = False
    strong_table_anchor: bool = False
    chronological_discontinuity: bool = False

    @field_validator("event_type")
    @classmethod
    def _normalize_event_type(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("event_type must not be blank")
        return value.strip().lower()

    @field_validator("actor")
    @classmethod
    def _actor_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("actor must not be blank")
        return value.strip() if value is not None else None

    @classmethod
    def from_event(
        cls,
        occurrence: MessageOccurrence,
        event: Mapping[str, Any] | BaseModel,
        *,
        confidence: BoundaryConfidence | None = None,
        board_reset: bool = False,
        pot_reset: bool = False,
        strong_table_anchor: bool = False,
        chronological_discontinuity: bool = False,
    ) -> "HandEvidence":
        """Adapt an already parsed event without reparsing OCR inside the tracker."""

        if isinstance(event, BaseModel):
            payload = event.model_dump(mode="python")
        else:
            payload = dict(event)
        event_type = str(payload.get("event_type") or "unknown")
        actor = str(
            payload.get("nick_resolved")
            or payload.get("player_name")
            or payload.get("actor")
            or ""
        ).strip() or None
        resolved_confidence = confidence
        if resolved_confidence is None:
            score = payload.get("parse_confidence", payload.get("confidence"))
            try:
                numeric_score = float(score) if score is not None else None
            except (TypeError, ValueError):
                numeric_score = None
            if numeric_score is None or numeric_score >= 0.85:
                resolved_confidence = InferenceEventStatus.CONFIRMED
            elif numeric_score >= 0.65:
                resolved_confidence = InferenceEventStatus.DERIVED
            else:
                resolved_confidence = InferenceEventStatus.AMBIGUOUS
        return cls(
            occurrence=occurrence,
            event_type=event_type,
            actor=actor,
            confidence=resolved_confidence,
            board_reset=board_reset,
            pot_reset=pot_reset,
            strong_table_anchor=strong_table_anchor,
            chronological_discontinuity=chronological_discontinuity,
        )


@dataclass
class _TableTrackerState:
    table_identity: TableIdentity
    epochs: list[HandEpoch] = field(default_factory=list)
    epoch_index_by_id: dict[str, int] = field(default_factory=dict)
    memberships: list[HandOccurrenceMembership] = field(default_factory=list)
    membership_by_occurrence: dict[str, HandOccurrenceMembership] = field(default_factory=dict)
    epoch_index_by_source_observation: dict[str, int] = field(default_factory=dict)
    pending_boundary: list[HandEvidence] = field(default_factory=list)
    current_evidence: list[HandEvidence] = field(default_factory=list)
    last_input_frame: int | None = None
    current_last_occurrence: MessageOccurrence | None = None
    seen_forced_types: set[str] = field(default_factory=set)
    seen_forced_actors: set[str] = field(default_factory=set)
    has_progress: bool = False
    has_soft_close: bool = False


class HandTracker:
    """Stateful shadow tracker with strictly isolated state per TableIdentity.

    Boundary candidates are evaluated incrementally.  A forced-bet seen after
    hand progress is held until another structural signal confirms the split;
    this prevents a lone replayed blind/ante from becoming a brittle trigger.
    """

    def __init__(
        self,
        table_identity: TableIdentity | None = None,
        *,
        table_identities: Sequence[TableIdentity] = (),
    ) -> None:
        self._states: dict[str, _TableTrackerState] = {}
        if table_identity is not None:
            self.register_table(table_identity)
        for table in table_identities:
            self.register_table(table)

    def register_table(self, table_identity: TableIdentity) -> None:
        if not isinstance(table_identity, TableIdentity):
            raise TypeError("table_identity must be a TableIdentity")
        existing = self._states.get(table_identity.table_id)
        if existing is not None and existing.table_identity != table_identity:
            raise ValueError("table_id is already registered with different metadata")
        self._states.setdefault(
            table_identity.table_id,
            _TableTrackerState(table_identity=table_identity),
        )

    def observe(
        self,
        evidence: HandEvidence,
        *,
        table_identity: TableIdentity | None = None,
    ) -> HandEpoch | None:
        """Consume one chronological signal; ``None`` means boundary is pending."""

        if not isinstance(evidence, HandEvidence):
            raise TypeError("evidence must be a HandEvidence")
        occurrence = evidence.occurrence
        if table_identity is not None:
            self.register_table(table_identity)
        if occurrence.table_id is None:
            raise ValueError("hand tracking requires table-scoped occurrences")
        state = self._states.get(occurrence.table_id)
        if state is None:
            raise ValueError("occurrence table is not registered")
        self._validate_stream_ownership(state, occurrence)

        existing = state.membership_by_occurrence.get(occurrence.message_occurrence_id)
        if existing is not None:
            return self._epoch_by_id(state, existing.epoch_id)

        overlapping_epoch_indices = {
            state.epoch_index_by_source_observation[ref]
            for ref in occurrence.source_observation_refs
            if ref in state.epoch_index_by_source_observation
        }
        if len(overlapping_epoch_indices) > 1:
            raise ValueError("one occurrence overlaps evidence assigned to multiple epochs")
        if overlapping_epoch_indices:
            epoch_index = next(iter(overlapping_epoch_indices))
            state.last_input_frame = max(
                int(state.last_input_frame or 0),
                occurrence.last_absolute_frame_index,
            )
            return self._attach(
                state,
                epoch_index,
                evidence,
                relationship=MembershipRelationship.OVERLAP_DUPLICATE,
                advance_state=False,
            )

        if occurrence.status is OccurrenceStatus.REPLAY_CANDIDATE:
            target = state.membership_by_occurrence.get(str(occurrence.replay_candidate_of or ""))
            if target is not None:
                epoch_index = self._epoch_index_by_id(state, target.epoch_id)
                if self._honor_replay_candidate(state, evidence, epoch_index):
                    state.last_input_frame = max(
                        int(state.last_input_frame or 0),
                        occurrence.last_absolute_frame_index,
                    )
                    return self._attach(
                        state,
                        epoch_index,
                        evidence,
                        relationship=MembershipRelationship.REPLAY,
                        advance_state=False,
                    )

        if (
            state.last_input_frame is not None
            and occurrence.first_absolute_frame_index < state.last_input_frame
        ):
            raise ValueError(
                "new hand evidence must be ordered by absolute source frame; "
                "only recognized overlap copies may arrive behind the cursor"
            )
        state.last_input_frame = max(
            int(state.last_input_frame or 0),
            occurrence.last_absolute_frame_index,
        )

        if not state.epochs:
            epoch_index = self._open_initial_epoch(state, evidence)
            return self._attach_current(state, epoch_index, evidence)

        if state.pending_boundary:
            return self._resolve_pending_boundary(state, evidence)
        return self._observe_without_pending(state, evidence)

    def track(
        self,
        evidence_stream: Iterable[HandEvidence],
        *,
        finalize_pending: bool = True,
    ) -> tuple[HandEpoch, ...]:
        """Consume a stream and return the deterministic all-table epoch view."""

        touched: set[str] = set()
        for evidence in evidence_stream:
            if evidence.occurrence.table_id is not None:
                touched.add(evidence.occurrence.table_id)
            self.observe(evidence)
        if finalize_pending:
            for table_id in touched:
                state = self._states.get(table_id)
                if state is not None:
                    self._flush_pending_at_stream_end(state)
        return self.epochs()

    def epochs(self, table_id: str | None = None) -> tuple[HandEpoch, ...]:
        if table_id is not None:
            state = self._states.get(table_id)
            return tuple(state.epochs) if state is not None else ()
        return tuple(epoch for state in self._states.values() for epoch in state.epochs)

    def snapshot(self, table_id: str | None = None) -> HandTrackingSnapshot:
        states = (
            [self._states[table_id]]
            if table_id is not None and table_id in self._states
            else ([] if table_id is not None else list(self._states.values()))
        )
        return HandTrackingSnapshot(
            epochs=tuple(epoch for state in states for epoch in state.epochs),
            occurrence_membership=tuple(
                membership for state in states for membership in state.memberships
            ),
            pending_occurrence_refs=tuple(
                evidence.occurrence.message_occurrence_id
                for state in states
                for evidence in state.pending_boundary
            ),
        )

    def debug_payload(self, table_id: str | None = None) -> dict[str, Any]:
        """Compact in-memory diagnostics; callers choose whether to persist it."""

        return self.snapshot(table_id).model_dump(mode="json")

    def _observe_without_pending(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
    ) -> HandEpoch | None:
        current = state.epochs[-1]
        event_type = evidence.event_type

        if current.status is HandEpochStatus.CLOSED:
            if self._is_closed_hand_tail(event_type):
                return self._attach_current(state, len(state.epochs) - 1, evidence)
            if event_type in NON_HAND_PROGRESS_EVENT_TYPES:
                return self._attach_current(state, len(state.epochs) - 1, evidence)
            return self._split_immediately(
                state,
                evidence,
                reasons=(
                    HandBoundaryReason.PREVIOUS_HAND_CLOSED,
                    *(
                        (HandBoundaryReason.FORCED_BET_CYCLE,)
                        if event_type in FORCED_BET_EVENT_TYPES
                        else ()
                    ),
                ),
                confidence=(
                    InferenceEventStatus.CONFIRMED
                    if event_type in EXPLICIT_HAND_START_EVENT_TYPES
                    or event_type in FORCED_BET_EVENT_TYPES
                    else InferenceEventStatus.DERIVED
                ),
            )

        if event_type in EXPLICIT_HAND_START_EVENT_TYPES:
            if not state.has_progress and len(current.occurrence_refs) <= 1:
                epoch = self._attach_current(state, len(state.epochs) - 1, evidence)
                self._strengthen_start(
                    state,
                    reasons=(HandBoundaryReason.EXPLICIT_HAND_START,),
                    confidence=InferenceEventStatus.CONFIRMED,
                    evidence_rows=(evidence,),
                    partial=False,
                )
                return state.epochs[-1] if epoch is not None else None
            return self._split_immediately(
                state,
                evidence,
                reasons=(HandBoundaryReason.EXPLICIT_HAND_START,),
                confidence=InferenceEventStatus.CONFIRMED,
            )

        reset_reasons = self._reset_reasons(evidence)
        if reset_reasons and state.has_progress:
            return self._split_immediately(
                state,
                evidence,
                reasons=reset_reasons,
                confidence=evidence.confidence,
            )

        if event_type in FORCED_BET_EVENT_TYPES and state.has_progress:
            state.pending_boundary.append(evidence)
            return None

        return self._attach_current(state, len(state.epochs) - 1, evidence)

    def _resolve_pending_boundary(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
    ) -> HandEpoch | None:
        event_type = evidence.event_type
        if event_type in FORCED_BET_EVENT_TYPES:
            state.pending_boundary.append(evidence)
            if self._forced_cycle_is_structural(state.pending_boundary):
                return self._split_pending(
                    state,
                    reasons=(HandBoundaryReason.FORCED_BET_CYCLE,),
                    confidence=InferenceEventStatus.DERIVED,
                )
            return None

        if event_type in EXPLICIT_HAND_START_EVENT_TYPES:
            state.pending_boundary.append(evidence)
            return self._split_pending(
                state,
                reasons=(
                    HandBoundaryReason.FORCED_BET_CYCLE,
                    HandBoundaryReason.EXPLICIT_HAND_START,
                ),
                confidence=InferenceEventStatus.CONFIRMED,
            )

        reset_reasons = self._reset_reasons(evidence)
        if reset_reasons:
            state.pending_boundary.append(evidence)
            return self._split_pending(
                state,
                reasons=(HandBoundaryReason.FORCED_BET_CYCLE, *reset_reasons),
                confidence=evidence.confidence,
            )

        if self._is_progress(event_type):
            if self._pending_supports_boundary(state.pending_boundary, evidence):
                state.pending_boundary.append(evidence)
                confidence = (
                    InferenceEventStatus.DERIVED
                    if any(
                        row.event_type in {"posts_small_blind", "posts_big_blind"}
                        for row in state.pending_boundary
                    )
                    else InferenceEventStatus.AMBIGUOUS
                )
                return self._split_pending(
                    state,
                    reasons=(HandBoundaryReason.INCOMPLETE_FORCED_BET_PREFIX,),
                    confidence=confidence,
                )
            self._flush_pending_into_current(state)
            return self._observe_without_pending(state, evidence)

        if event_type in RESULT_EVENT_TYPES or event_type in SHOWDOWN_EVENT_TYPES:
            self._flush_pending_into_current(state)
            return self._observe_without_pending(state, evidence)

        # Preserve chronology while waiting for a second structural signal.
        state.pending_boundary.append(evidence)
        return None

    def _split_immediately(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
        *,
        reasons: Sequence[HandBoundaryReason],
        confidence: BoundaryConfidence,
    ) -> HandEpoch:
        self._close_current_for_next_epoch(state, evidence, confidence=confidence)
        epoch_index = self._open_epoch(
            state,
            first=evidence,
            evidence_rows=(evidence,),
            reasons=tuple(reasons),
            confidence=confidence,
            partial=False,
        )
        return self._attach_current(state, epoch_index, evidence)

    def _split_pending(
        self,
        state: _TableTrackerState,
        *,
        reasons: Sequence[HandBoundaryReason],
        confidence: BoundaryConfidence,
    ) -> HandEpoch:
        rows = tuple(state.pending_boundary)
        if not rows:
            raise RuntimeError("pending boundary cannot be empty")
        state.pending_boundary.clear()
        self._close_current_for_next_epoch(state, rows[0], confidence=confidence)
        epoch_index = self._open_epoch(
            state,
            first=rows[0],
            evidence_rows=rows,
            reasons=tuple(reasons),
            confidence=confidence,
            partial=HandBoundaryReason.INCOMPLETE_FORCED_BET_PREFIX in reasons,
        )
        epoch: HandEpoch | None = None
        for row in rows:
            epoch = self._attach_current(state, epoch_index, row)
        if epoch is None:
            raise RuntimeError("pending boundary did not produce an epoch")
        return epoch

    def _flush_pending_into_current(self, state: _TableTrackerState) -> None:
        rows = tuple(state.pending_boundary)
        state.pending_boundary.clear()
        epoch_index = len(state.epochs) - 1
        for row in rows:
            self._attach_current(state, epoch_index, row)

    def _flush_pending_at_stream_end(self, state: _TableTrackerState) -> None:
        if not state.pending_boundary:
            return
        if all(
            row.occurrence.status is OccurrenceStatus.REPLAY_CANDIDATE
            for row in state.pending_boundary
        ):
            self._flush_pending_into_current(state)
            return
        if state.has_progress:
            self._split_pending(
                state,
                reasons=(HandBoundaryReason.INCOMPLETE_FORCED_BET_PREFIX,),
                confidence=InferenceEventStatus.AMBIGUOUS,
            )
        else:
            self._flush_pending_into_current(state)

    def _open_initial_epoch(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
    ) -> int:
        if evidence.event_type in EXPLICIT_HAND_START_EVENT_TYPES:
            reasons = (HandBoundaryReason.EXPLICIT_HAND_START,)
            confidence = InferenceEventStatus.CONFIRMED
            partial = False
        elif self._reset_reasons(evidence):
            reasons = self._reset_reasons(evidence)
            confidence = evidence.confidence
            partial = False
        else:
            reasons = (HandBoundaryReason.PARTIAL_STREAM_START,)
            confidence = InferenceEventStatus.AMBIGUOUS
            partial = True
        return self._open_epoch(
            state,
            first=evidence,
            evidence_rows=(evidence,),
            reasons=reasons,
            confidence=confidence,
            partial=partial,
        )

    def _open_epoch(
        self,
        state: _TableTrackerState,
        *,
        first: HandEvidence,
        evidence_rows: Sequence[HandEvidence],
        reasons: Sequence[HandBoundaryReason],
        confidence: BoundaryConfidence,
        partial: bool,
    ) -> int:
        self._reset_current_state(state)
        occurrence = first.occurrence
        epoch = HandEpoch(
            table_identity=state.table_identity,
            sequence_ordinal=len(state.epochs),
            start_boundary=self._start_boundary(occurrence, partial=partial),
            status=HandEpochStatus.OPEN,
            confidence=confidence,
            start_evidence=tuple(
                self._boundary_evidence(reason, confidence, evidence_rows)
                for reason in reasons
            ),
        )
        state.epochs.append(epoch)
        epoch_index = len(state.epochs) - 1
        state.epoch_index_by_id[epoch.epoch_id] = epoch_index
        return epoch_index

    def _attach_current(
        self,
        state: _TableTrackerState,
        epoch_index: int,
        evidence: HandEvidence,
    ) -> HandEpoch:
        epoch = self._attach(
            state,
            epoch_index,
            evidence,
            relationship=MembershipRelationship.DIRECT,
            advance_state=True,
        )
        if evidence.event_type in RESULT_EVENT_TYPES:
            self._close_current_on_result(state, evidence)
            return state.epochs[epoch_index]
        return epoch

    def _attach(
        self,
        state: _TableTrackerState,
        epoch_index: int,
        evidence: HandEvidence,
        *,
        relationship: MembershipRelationship,
        advance_state: bool,
    ) -> HandEpoch:
        occurrence = evidence.occurrence
        epoch = state.epochs[epoch_index]
        occurrence_refs = unique_in_order(
            (*epoch.occurrence_refs, occurrence.message_occurrence_id)
        )
        source_refs = unique_in_order(
            (*epoch.source_observation_refs, *occurrence.source_observation_refs)
        )
        update: dict[str, Any] = {
            "occurrence_refs": occurrence_refs,
            "source_observation_refs": source_refs,
        }
        if (
            advance_state
            and epoch.status is HandEpochStatus.CLOSED
            and self._is_closed_hand_tail(evidence.event_type)
        ):
            update["end_boundary"] = self._end_boundary(occurrence)
        epoch = epoch.model_copy(update=update)
        state.epochs[epoch_index] = epoch

        membership = HandOccurrenceMembership(
            occurrence_ref=occurrence.message_occurrence_id,
            epoch_id=epoch.epoch_id,
            table_id=state.table_identity.table_id,
            event_type=evidence.event_type,
            relationship=relationship,
        )
        state.memberships.append(membership)
        state.membership_by_occurrence[occurrence.message_occurrence_id] = membership
        for ref in occurrence.source_observation_refs:
            state.epoch_index_by_source_observation[ref] = epoch_index

        if advance_state and epoch_index == len(state.epochs) - 1:
            state.current_last_occurrence = occurrence
            state.current_evidence.append(evidence)
            self._advance_semantic_state(state, evidence)
            self._maybe_strengthen_partial_forced_start(state)
        return state.epochs[epoch_index]

    def _advance_semantic_state(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
    ) -> None:
        event_type = evidence.event_type
        if event_type in FORCED_BET_EVENT_TYPES:
            state.seen_forced_types.add(event_type)
            if evidence.actor:
                state.seen_forced_actors.add(evidence.actor.casefold())
        elif self._is_progress(event_type):
            state.has_progress = True
        if event_type in SOFT_CLOSE_EVENT_TYPES:
            state.has_soft_close = True

    def _maybe_strengthen_partial_forced_start(self, state: _TableTrackerState) -> None:
        epoch = state.epochs[-1]
        if not epoch.start_boundary.partial or state.has_progress:
            return
        if not self._forced_state_is_structural(state):
            return
        rows = tuple(
            row
            for row in state.current_evidence
            if row.event_type in FORCED_BET_EVENT_TYPES
        )
        if not rows:
            return
        self._strengthen_start(
            state,
            reasons=(HandBoundaryReason.FORCED_BET_CYCLE,),
            confidence=InferenceEventStatus.DERIVED,
            evidence_rows=rows,
            partial=False,
        )

    def _strengthen_start(
        self,
        state: _TableTrackerState,
        *,
        reasons: Sequence[HandBoundaryReason],
        confidence: BoundaryConfidence,
        evidence_rows: Sequence[HandEvidence],
        partial: bool,
    ) -> None:
        epoch = state.epochs[-1]
        start = epoch.start_boundary.model_copy(update={"partial": partial})
        state.epochs[-1] = epoch.model_copy(
            update={
                "start_boundary": start,
                "confidence": confidence,
                "start_evidence": tuple(
                    self._boundary_evidence(reason, confidence, evidence_rows)
                    for reason in reasons
                ),
            }
        )

    def _close_current_on_result(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
    ) -> None:
        epoch = state.epochs[-1]
        end_evidence = self._boundary_evidence(
            HandBoundaryReason.EXPLICIT_RESULT,
            evidence.confidence,
            (evidence,),
        )
        state.epochs[-1] = epoch.model_copy(
            update={
                "end_boundary": self._end_boundary(evidence.occurrence),
                "status": HandEpochStatus.CLOSED,
                "end_evidence": (*epoch.end_evidence, end_evidence),
            }
        )

    def _close_current_for_next_epoch(
        self,
        state: _TableTrackerState,
        trigger: HandEvidence,
        *,
        confidence: BoundaryConfidence,
    ) -> None:
        epoch = state.epochs[-1]
        if epoch.status is HandEpochStatus.CLOSED:
            return
        last_occurrence = state.current_last_occurrence or trigger.occurrence
        end_evidence = self._boundary_evidence(
            HandBoundaryReason.NEXT_HAND_START,
            confidence,
            (trigger,),
        )
        state.epochs[-1] = epoch.model_copy(
            update={
                "end_boundary": self._end_boundary(last_occurrence),
                "status": HandEpochStatus.CLOSED,
                "end_evidence": (*epoch.end_evidence, end_evidence),
            }
        )

    def _forced_state_is_structural(self, state: _TableTrackerState) -> bool:
        types = state.seen_forced_types
        return bool(
            {"posts_small_blind", "posts_big_blind"}.issubset(types)
            or ("posts_ante" in types and bool(types & {"posts_small_blind", "posts_big_blind"}))
            or len(state.seen_forced_actors) >= 2
        )

    def _forced_cycle_is_structural(self, rows: Sequence[HandEvidence]) -> bool:
        forced = [row for row in rows if row.event_type in FORCED_BET_EVENT_TYPES]
        types = {row.event_type for row in forced}
        ante_actors = {
            row.actor.casefold()
            for row in forced
            if row.event_type == "posts_ante" and row.actor
        }
        return bool(
            {"posts_small_blind", "posts_big_blind"}.issubset(types)
            or ("posts_ante" in types and bool(types & {"posts_small_blind", "posts_big_blind"}))
            or len(ante_actors) >= 2
        )

    def _pending_supports_boundary(
        self,
        rows: Sequence[HandEvidence],
        following: HandEvidence,
    ) -> bool:
        forced = [row for row in rows if row.event_type in FORCED_BET_EVENT_TYPES]
        if not forced:
            return False
        if self._forced_cycle_is_structural(forced):
            return True
        if any(
            row.event_type in {"posts_small_blind", "posts_big_blind"}
            for row in forced
        ):
            return True
        return bool(following.chronological_discontinuity or len(forced) >= 1)

    def _honor_replay_candidate(
        self,
        state: _TableTrackerState,
        evidence: HandEvidence,
        target_epoch_index: int,
    ) -> bool:
        """Treat replay as evidence, not an unconditional cross-hand verdict."""

        event_type = evidence.event_type
        if target_epoch_index == len(state.epochs) - 1:
            current = state.epochs[-1]
            if (
                event_type in FORCED_BET_EVENT_TYPES | EXPLICIT_HAND_START_EVENT_TYPES
                and (current.status is HandEpochStatus.CLOSED or state.has_progress)
            ):
                return False
            return True
        if event_type in FORCED_BET_EVENT_TYPES or event_type in EXPLICIT_HAND_START_EVENT_TYPES:
            return False
        if event_type in ACTION_EVENT_TYPES or event_type in STREET_EVENT_TYPES:
            return not state.seen_forced_types and not state.has_progress
        if self._is_closed_hand_tail(event_type):
            return not state.has_progress
        return event_type in NON_HAND_PROGRESS_EVENT_TYPES

    @staticmethod
    def _is_progress(event_type: str) -> bool:
        return bool(
            event_type in ACTION_EVENT_TYPES
            or event_type in STREET_EVENT_TYPES
            or event_type in SHOWDOWN_EVENT_TYPES
            or event_type == "hole_cards_dealt"
        )

    @staticmethod
    def _is_closed_hand_tail(event_type: str) -> bool:
        return bool(
            event_type in RESULT_EVENT_TYPES
            or event_type in SHOWDOWN_EVENT_TYPES
            or event_type in SOFT_CLOSE_EVENT_TYPES
        )

    @staticmethod
    def _reset_reasons(evidence: HandEvidence) -> tuple[HandBoundaryReason, ...]:
        if not evidence.strong_table_anchor:
            return ()
        reasons: list[HandBoundaryReason] = [HandBoundaryReason.STRONG_TABLE_ANCHOR]
        if evidence.board_reset:
            reasons.append(HandBoundaryReason.BOARD_RESET)
        if evidence.pot_reset:
            reasons.append(HandBoundaryReason.POT_RESET)
        if evidence.chronological_discontinuity:
            reasons.append(HandBoundaryReason.CHRONOLOGICAL_DISCONTINUITY)
        return tuple(reasons)

    @staticmethod
    def _start_boundary(
        occurrence: MessageOccurrence,
        *,
        partial: bool,
    ) -> HandEpochBoundary:
        if occurrence.table_id is None:
            raise ValueError("hand epoch boundary requires table identity")
        return HandEpochBoundary(
            source_id=occurrence.source_id,
            table_id=occurrence.table_id,
            frame_id=occurrence.first_frame_id,
            absolute_frame_index=occurrence.first_absolute_frame_index,
            video_time_ms=occurrence.first_video_time_ms,
            occurrence_ref=occurrence.message_occurrence_id,
            partial=partial,
        )

    @staticmethod
    def _end_boundary(occurrence: MessageOccurrence) -> HandEpochBoundary:
        if occurrence.table_id is None:
            raise ValueError("hand epoch boundary requires table identity")
        return HandEpochBoundary(
            source_id=occurrence.source_id,
            table_id=occurrence.table_id,
            frame_id=occurrence.last_frame_id,
            absolute_frame_index=occurrence.last_absolute_frame_index,
            video_time_ms=occurrence.last_video_time_ms,
            occurrence_ref=occurrence.message_occurrence_id,
            partial=False,
        )

    @staticmethod
    def _boundary_evidence(
        reason: HandBoundaryReason,
        confidence: BoundaryConfidence,
        rows: Sequence[HandEvidence],
    ) -> HandBoundaryEvidence:
        return HandBoundaryEvidence(
            reason=reason,
            confidence=confidence,
            occurrence_refs=unique_in_order(
                [row.occurrence.message_occurrence_id for row in rows]
            ),
            source_observation_refs=unique_in_order(
                [
                    ref
                    for row in rows
                    for ref in row.occurrence.source_observation_refs
                ]
            ),
        )

    @staticmethod
    def _validate_stream_ownership(
        state: _TableTrackerState,
        occurrence: MessageOccurrence,
    ) -> None:
        if occurrence.source_id != state.table_identity.source_id:
            raise ValueError("occurrence source does not match table identity")
        if occurrence.table_id != state.table_identity.table_id:
            raise ValueError("occurrence belongs to another table")

    @staticmethod
    def _reset_current_state(state: _TableTrackerState) -> None:
        state.current_last_occurrence = None
        state.current_evidence.clear()
        state.seen_forced_types.clear()
        state.seen_forced_actors.clear()
        state.has_progress = False
        state.has_soft_close = False

    @staticmethod
    def _epoch_index_by_id(state: _TableTrackerState, epoch_id: str) -> int:
        try:
            return state.epoch_index_by_id[epoch_id]
        except KeyError:
            raise KeyError(epoch_id) from None

    def _epoch_by_id(self, state: _TableTrackerState, epoch_id: str) -> HandEpoch:
        return state.epochs[self._epoch_index_by_id(state, epoch_id)]

__all__ = [
    "ACTION_EVENT_TYPES",
    "EXPLICIT_HAND_START_EVENT_TYPES",
    "FORCED_BET_EVENT_TYPES",
    "HandEvidence",
    "HandTracker",
    "RESULT_EVENT_TYPES",
    "SHOWDOWN_EVENT_TYPES",
]

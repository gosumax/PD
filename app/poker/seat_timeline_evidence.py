"""Temporal PokerDom seat-overlay evidence and transactional admission helpers.

The module is deliberately additive.  It describes directly visible seat
nameplate actions, reconciles them with the existing PRIMARY stream, and asks
the existing :class:`BettingRound` authority to validate any APPLY candidate.
It never infers FOLD and never writes a visual stack into authoritative state.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import hashlib
import json
import os
from typing import Any, Iterable, Mapping, Sequence

from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus


VOLUNTARY_SEAT_ACTIONS = frozenset({"CALL", "CHECK", "RAISE", "BET", "ALL_IN"})
SEAT_TIMELINE_SOURCE = "SEAT_TIMELINE_VISUAL"
SEAT_TIMELINE_MODE_ENV = "SEAT_TIMELINE_DIRECT_EVIDENCE_MODE"


class SeatTimelineMode(str, Enum):
    OFF = "off"
    SHADOW = "shadow"
    APPLY = "apply"

    @classmethod
    def from_value(cls, value: Any) -> "SeatTimelineMode":
        normalized = str(value or "off").strip().lower()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                f"{SEAT_TIMELINE_MODE_ENV} must be off, shadow, or apply; "
                f"got {value!r}"
            ) from exc

    @classmethod
    def from_env(cls) -> "SeatTimelineMode":
        return cls.from_value(os.getenv(SEAT_TIMELINE_MODE_ENV, "off"))


class SeatTimelineVisualState(str, Enum):
    IDENTITY_STACK = "IDENTITY_STACK"
    ACTION_OVERLAY = "ACTION_OVERLAY"
    TEMPORARILY_OCCLUDED = "TEMPORARILY_OCCLUDED"
    EMPTY_INACTIVE = "EMPTY_INACTIVE"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"


def _action(value: Any) -> str | None:
    normalized = str(value or "").strip().upper().replace("-", "_")
    aliases = {
        "CALLS": "CALL",
        "CHECKS": "CHECK",
        "RAISE_TO": "RAISE",
        "RAISES": "RAISE",
        "BETS": "BET",
        "ALLIN": "ALL_IN",
        "CALL_ALL_IN": "ALL_IN",
        "BET_ALL_IN": "ALL_IN",
        "RAISE_TO_ALL_IN": "ALL_IN",
    }
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in VOLUNTARY_SEAT_ACTIONS else None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _same_identity(left: Any, right: Any) -> bool:
    return bool(
        str(left or "").strip()
        and str(left or "").strip().casefold() == str(right or "").strip().casefold()
    )


def _stable_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _scoped_occurrence_id(candidate: "SeatTimelineEvidence") -> str:
    return "seat-timeline:" + _stable_id(
        {
            "hand_epoch_id": candidate.hand_epoch_id,
            "seat": int(candidate.seat),
            "action": _action(candidate.action),
            "frame_start": int(candidate.frame_start),
            "frame_end": int(candidate.frame_end),
        }
    )


@dataclass(frozen=True)
class SeatTimelineFrameObservation:
    frame_index: int
    timestamp_sec: float | None
    seat: int
    state: SeatTimelineVisualState
    identity: str | None = None
    identity_trusted: bool = False
    stack: int | None = None
    stack_trusted: bool = False
    action: str | None = None
    raw_action: str = ""
    action_confidence: float = 0.0
    visual_confidence: float = 0.0
    hand_id: str | None = None
    hand_epoch_id: str | None = None
    street: str | None = None
    physical_street: str | None = None
    crop_ref: str | None = None
    recognition_evidence: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SeatTimelineEvidence:
    occurrence_id: str
    hand_id: str | None
    hand_epoch_id: str | None
    street: str | None
    physical_street: str | None
    frame_start: int
    frame_end: int
    representative_frame: int
    timestamp_sec: float | None
    seat: int
    player: str | None
    action: str | None
    raw_action: str = ""
    action_confidence: float = 0.0
    visual_confidence: float = 0.0
    identity_evidence_type: str = "UNRESOLVED"
    actor_status: str = "UNRESOLVED"
    before_identity: str | None = None
    after_identity: str | None = None
    before_identity_trusted: bool = False
    after_identity_trusted: bool = False
    stack_before: int | None = None
    stack_after: int | None = None
    stack_before_trusted: bool = False
    stack_after_trusted: bool = False
    stack_delta: int | None = None
    stack_validation: str = "UNAVAILABLE"
    boundary_safe: bool = False
    transition_ambiguous: bool = False
    overlay_frames: int = 1
    before_frame: int | None = None
    after_frame: int | None = None
    before_crop_ref: str | None = None
    action_crop_ref: str | None = None
    after_crop_ref: str | None = None
    recognition_evidence: dict[str, Any] = field(default_factory=dict)
    source: str = SEAT_TIMELINE_SOURCE
    provenance_status: str = "DIRECT_VISUAL"
    disposition: str = "UNASSESSED"
    rejection_reasons: list[str] = field(default_factory=list)
    existing_event_id: str | None = None

    def __post_init__(self) -> None:
        self.action = _action(self.action)
        if (
            self.stack_delta is None
            and self.stack_before_trusted
            and self.stack_after_trusted
            and self.stack_before is not None
            and self.stack_after is not None
        ):
            self.stack_delta = int(self.stack_before) - int(self.stack_after)

    @property
    def acceptance_eligible(self) -> bool:
        return bool(
            self.action in VOLUNTARY_SEAT_ACTIONS
            and self.actor_status == "RESOLVED"
            and str(self.player or "").strip()
            and self.boundary_safe
            and not self.transition_ambiguous
            and float(self.action_confidence) >= 0.75
            and self.disposition not in {"CONFLICT", "REJECTED", "UNRESOLVED"}
        )

    def public(self) -> dict[str, Any]:
        data = asdict(self)
        data["acceptance_eligible"] = self.acceptance_eligible
        return data

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SeatTimelineEvidence":
        """Rehydrate a public artifact without trusting computed fields."""

        fields = cls.__dataclass_fields__
        payload = {
            str(key): item
            for key, item in dict(value or {}).items()
            if str(key) in fields
        }
        return cls(**payload)


@dataclass
class SeatTimelineReconciliation:
    mode: SeatTimelineMode
    final_actions: list[dict[str, Any]]
    candidates: list[SeatTimelineEvidence]
    accepted_candidates: list[SeatTimelineEvidence]
    metrics: dict[str, Any]

    def public(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "final_actions": list(self.final_actions),
            "candidates": [candidate.public() for candidate in self.candidates],
            "accepted_candidates": [
                candidate.public() for candidate in self.accepted_candidates
            ],
            "metrics": dict(self.metrics),
        }


@dataclass
class _ActiveOccurrence:
    before: SeatTimelineFrameObservation | None
    first: SeatTimelineFrameObservation
    last: SeatTimelineFrameObservation
    representative: SeatTimelineFrameObservation
    overlay_frames: int = 1


class TemporalSeatTimeline:
    """Deduplicate continuous seat overlays without inventing absent actions."""

    def __init__(self, *, max_overlay_gap_frames: int = 10) -> None:
        self.max_overlay_gap_frames = max(0, int(max_overlay_gap_frames))
        self._last_clean: dict[int, SeatTimelineFrameObservation] = {}
        self._active: dict[int, _ActiveOccurrence] = {}
        self._events: list[SeatTimelineEvidence] = []

    @staticmethod
    def _scope(observation: SeatTimelineFrameObservation | None) -> tuple[str, str]:
        if observation is None:
            return "", ""
        return (
            str(observation.hand_epoch_id or observation.hand_id or ""),
            str(observation.physical_street or observation.street or "").lower(),
        )

    def _finalize(
        self,
        seat: int,
        after: SeatTimelineFrameObservation | None,
    ) -> None:
        active = self._active.pop(int(seat), None)
        if active is None:
            return
        before = active.before
        overlay = active.representative
        before_actor = (
            str(before.identity).strip()
            if before is not None and before.identity_trusted and before.identity
            else None
        )
        after_actor = (
            str(after.identity).strip()
            if after is not None and after.identity_trusted and after.identity
            else None
        )
        if before_actor and after_actor and _same_identity(before_actor, after_actor):
            player = before_actor
            identity_type = "SAME_IDENTITY_ACTION_SANDWICH"
            actor_status = "RESOLVED"
        elif before_actor and after_actor:
            player = None
            identity_type = "IDENTITY_CONFLICT"
            actor_status = "CONFLICT"
        elif before_actor or after_actor:
            player = before_actor or after_actor
            identity_type = "ONE_SIDED_IDENTITY"
            actor_status = "UNRESOLVED"
        else:
            player = None
            identity_type = "UNRESOLVED"
            actor_status = "UNRESOLVED"

        scopes = [
            scope
            for scope in (
                self._scope(before),
                self._scope(overlay),
                self._scope(after),
            )
            if any(scope)
        ]
        hand_scopes = {scope[0] for scope in scopes if scope[0]}
        street_scopes = {scope[1] for scope in scopes if scope[1]}
        rejection_reasons: list[str] = []
        if len(hand_scopes) > 1:
            rejection_reasons.append("CROSS_HAND")
        if len(street_scopes) > 1:
            rejection_reasons.append("CROSS_STREET")
        boundary_safe = not rejection_reasons and bool(hand_scopes) and bool(street_scopes)
        hand_id = str(overlay.hand_id or "") or (next(iter(hand_scopes)) if len(hand_scopes) == 1 else None)
        epoch_id = str(overlay.hand_epoch_id or "") or hand_id
        street = str(overlay.street or "").lower() or (
            next(iter(street_scopes)) if len(street_scopes) == 1 else None
        )
        physical_street = str(overlay.physical_street or "").lower() or street
        stack_before = before.stack if before is not None and before.stack_trusted else None
        stack_after = after.stack if after is not None and after.stack_trusted else None
        occurrence_id = "seat-timeline:" + _stable_id(
            {
                "hand": epoch_id,
                "street": street,
                "seat": int(seat),
                "action": overlay.action,
                "start": active.first.frame_index,
                "end": active.last.frame_index,
            }
        )
        event = SeatTimelineEvidence(
            occurrence_id=occurrence_id,
            hand_id=hand_id,
            hand_epoch_id=epoch_id,
            street=street,
            physical_street=physical_street,
            frame_start=int(active.first.frame_index),
            frame_end=int(active.last.frame_index),
            representative_frame=int(overlay.frame_index),
            timestamp_sec=overlay.timestamp_sec,
            seat=int(seat),
            player=player,
            action=overlay.action,
            raw_action=overlay.raw_action,
            action_confidence=float(overlay.action_confidence),
            visual_confidence=float(overlay.visual_confidence),
            identity_evidence_type=identity_type,
            actor_status=actor_status,
            before_identity=before_actor,
            after_identity=after_actor,
            before_identity_trusted=bool(before_actor),
            after_identity_trusted=bool(after_actor),
            stack_before=_safe_int(stack_before),
            stack_after=_safe_int(stack_after),
            stack_before_trusted=stack_before is not None,
            stack_after_trusted=stack_after is not None,
            boundary_safe=boundary_safe,
            overlay_frames=int(active.overlay_frames),
            before_frame=(int(before.frame_index) if before is not None else None),
            after_frame=(int(after.frame_index) if after is not None else None),
            before_crop_ref=(before.crop_ref if before is not None else None),
            action_crop_ref=overlay.crop_ref,
            after_crop_ref=(after.crop_ref if after is not None else None),
            recognition_evidence=dict(overlay.recognition_evidence),
            rejection_reasons=rejection_reasons,
        )
        if actor_status == "CONFLICT":
            event.rejection_reasons.append("IDENTITY_CONFLICT")
        elif actor_status == "UNRESOLVED":
            event.rejection_reasons.append("ACTOR_UNRESOLVED")
        self._events.append(event)

    def observe(self, observation: SeatTimelineFrameObservation) -> None:
        seat = int(observation.seat)
        action = _action(observation.action)
        if (
            observation.state is SeatTimelineVisualState.ACTION_OVERLAY
            and action is not None
        ):
            normalized = replace(observation, action=action)
            active = self._active.get(seat)
            if active is not None:
                same_action = _action(active.first.action) == action
                same_scope = self._scope(active.first) == self._scope(normalized)
                within_gap = (
                    int(normalized.frame_index) - int(active.last.frame_index)
                    <= self.max_overlay_gap_frames + 1
                )
                if same_action and same_scope and within_gap:
                    active.last = normalized
                    active.overlay_frames += 1
                    if (
                        float(normalized.action_confidence),
                        float(normalized.visual_confidence),
                    ) > (
                        float(active.representative.action_confidence),
                        float(active.representative.visual_confidence),
                    ):
                        active.representative = normalized
                    return
                self._finalize(seat, None)
            self._active[seat] = _ActiveOccurrence(
                before=self._last_clean.get(seat),
                first=normalized,
                last=normalized,
                representative=normalized,
            )
            return

        if observation.state is SeatTimelineVisualState.IDENTITY_STACK:
            if seat in self._active:
                self._finalize(seat, observation)
            self._last_clean[seat] = observation
            return

        active = self._active.get(seat)
        if (
            active is not None
            and int(observation.frame_index) - int(active.last.frame_index)
            > self.max_overlay_gap_frames
        ):
            self._finalize(seat, None)
        # EMPTY/UNKNOWN/OCCLUDED never create a FOLD or any other action.

    def finish(self) -> list[SeatTimelineEvidence]:
        for seat in sorted(list(self._active)):
            self._finalize(seat, None)
        return sorted(
            list(self._events),
            key=lambda event: (
                int(event.representative_frame),
                int(event.seat),
                str(event.occurrence_id),
            ),
        )


def bind_candidate_scope(
    candidate: SeatTimelineEvidence,
    *,
    hand_id: str,
    hand_epoch_id: str,
    street: str,
    physical_street: str,
    stable_identity: str | None,
    boundary_safe: bool,
) -> SeatTimelineEvidence:
    """Bind only current-hand/current-street identity; never borrow future state."""

    bound = deepcopy(candidate)
    bound.hand_id = str(hand_id)
    bound.hand_epoch_id = str(hand_epoch_id)
    bound.street = str(street).lower()
    bound.physical_street = str(physical_street).lower()
    bound.boundary_safe = bool(
        boundary_safe
        and bound.street == bound.physical_street
        and str(hand_id).strip()
        and str(hand_epoch_id).strip()
    )
    if not bound.boundary_safe:
        bound.rejection_reasons.append("BOUNDARY_UNSAFE")

    stable = str(stable_identity or "").strip() or None
    observed = [
        value
        for value, trusted in (
            (bound.before_identity, bound.before_identity_trusted),
            (bound.after_identity, bound.after_identity_trusted),
        )
        if trusted and str(value or "").strip()
    ]
    if bound.actor_status == "CONFLICT":
        return bound
    if bound.player and stable and not _same_identity(bound.player, stable):
        bound.player = None
        bound.actor_status = "CONFLICT"
        bound.identity_evidence_type = "IDENTITY_CONFLICT"
        bound.rejection_reasons.append("STABLE_IDENTITY_CONFLICT")
        return bound
    if bound.actor_status != "RESOLVED" and stable:
        if observed and any(not _same_identity(value, stable) for value in observed):
            bound.player = None
            bound.actor_status = "CONFLICT"
            bound.identity_evidence_type = "IDENTITY_CONFLICT"
            bound.rejection_reasons.append("STABLE_IDENTITY_CONFLICT")
            return bound
        bound.player = stable
        bound.actor_status = "RESOLVED"
        bound.identity_evidence_type = "STABLE_SAME_HAND_SEAT_IDENTITY"
        bound.rejection_reasons = [
            reason for reason in bound.rejection_reasons if reason != "ACTOR_UNRESOLVED"
        ]
    return bound


def _frame_index(frame: Any) -> int | None:
    parser_meta = getattr(frame, "parser_meta", None)
    return _safe_int(getattr(parser_meta, "frame_index", None))


def _frame_physical_street(frame: Any) -> str | None:
    table_context = getattr(frame, "table_context", None)
    value = str(
        getattr(table_context, "physical_board_street", None)
        or getattr(table_context, "street", None)
        or ""
    ).strip().lower()
    return value if value in {"preflop", "flop", "turn", "river"} else None


def _stable_local_epoch_roster(frames: Sequence[Any]) -> dict[int, str]:
    """Accept only one repeated non-empty local identity per epoch seat."""

    observations: dict[int, list[str]] = {}
    for frame in frames:
        for raw_seat in list(getattr(frame, "seats", None) or []):
            if not bool(getattr(raw_seat, "seat_active", False)):
                continue
            seat = _safe_int(getattr(raw_seat, "seat_no", None))
            nick = str(getattr(raw_seat, "nick", None) or "").strip()
            if seat is not None and nick:
                observations.setdefault(int(seat), []).append(nick)
    roster: dict[int, str] = {}
    for seat, names in observations.items():
        normalized = {name.casefold(): name for name in names}
        if len(names) >= 2 and len(normalized) == 1:
            roster[int(seat)] = names[0]
    return roster


def _preferred_epoch_roster(preferred: Mapping[str, Any]) -> dict[int, str]:
    roster: dict[int, str] = {}
    for field_name in ("roster", "authoritative_roster"):
        for raw_seat, raw_player in dict(preferred.get(field_name) or {}).items():
            seat = _safe_int(raw_seat)
            player = str(raw_player or "").strip()
            if seat is not None and player:
                roster[int(seat)] = player
    for raw_seat, raw_identity in dict(
        preferred.get("identity_by_seat") or {}
    ).items():
        seat = _safe_int(raw_seat)
        detail = (
            dict(raw_identity)
            if isinstance(raw_identity, Mapping)
            else {"actor": raw_identity, "status": "RESOLVED"}
        )
        actor = str(detail.get("actor") or "").strip()
        if (
            seat is not None
            and actor
            and str(detail.get("status") or "RESOLVED").upper() == "RESOLVED"
        ):
            roster[int(seat)] = actor
    for raw_seat, raw_provenance in dict(preferred.get("provenance") or {}).items():
        seat = _safe_int(raw_seat)
        if seat is None:
            continue
        effective = dict(dict(raw_provenance or {}).get("effective") or {})
        if effective.get("occupied") is False:
            roster.pop(int(seat), None)
            continue
        player = str(effective.get("nickname") or "").strip()
        if player:
            roster[int(seat)] = player
    return roster


def scope_seat_timeline_candidates(
    candidates: Iterable[SeatTimelineEvidence | Mapping[str, Any]],
    *,
    frame_results: Sequence[Any],
    authoritative_epochs: Sequence[Mapping[str, Any]],
    epoch_production_values: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[SeatTimelineEvidence], dict[str, Any]]:
    """Bind raw occurrences to one current hand and physical street.

    The full before/action/after interval must belong to one authoritative
    epoch. Street binding requires matching production samples on both sides
    of the occurrence, so transition-adjacent evidence fails closed.
    """

    raw_candidates = list(candidates)
    epoch_rows: list[tuple[str, int, int | None, str]] = []
    for raw_epoch in authoritative_epochs:
        epoch = dict(raw_epoch or {})
        epoch_id = str(epoch.get("epoch_id") or "").strip()
        start = _safe_int(
            dict(epoch.get("start_boundary") or {}).get("absolute_frame_index")
        )
        end = _safe_int(
            dict(epoch.get("end_boundary") or {}).get("absolute_frame_index")
        )
        hand_id = str(epoch.get("hand_id") or epoch_id).strip() or epoch_id
        if epoch_id and start is not None:
            epoch_rows.append((epoch_id, int(start), end, hand_id))

    def epoch_for_frame(
        frame_index: int | None,
    ) -> tuple[str, int, int | None, str] | None:
        if frame_index is None:
            return None
        matches = [
            row
            for row in epoch_rows
            if int(frame_index) >= row[1]
            and (row[2] is None or int(frame_index) < int(row[2]))
        ]
        return matches[0] if len(matches) == 1 else None

    frames_by_epoch: dict[str, list[Any]] = {row[0]: [] for row in epoch_rows}
    for frame in frame_results:
        row = epoch_for_frame(_frame_index(frame))
        if row is not None:
            frames_by_epoch.setdefault(row[0], []).append(frame)
    for rows in frames_by_epoch.values():
        rows.sort(key=lambda frame: int(_frame_index(frame) or -1))

    scoped: list[SeatTimelineEvidence] = []
    reason_counts: dict[str, int] = {}
    values = dict(epoch_production_values or {})
    for raw_candidate in raw_candidates:
        candidate = (
            deepcopy(raw_candidate)
            if isinstance(raw_candidate, SeatTimelineEvidence)
            else SeatTimelineEvidence.from_mapping(raw_candidate)
        )
        boundary_frames = [
            candidate.before_frame,
            candidate.frame_start,
            candidate.representative_frame,
            candidate.frame_end,
            candidate.after_frame,
        ]
        memberships = [
            epoch_for_frame(frame) for frame in boundary_frames if frame is not None
        ]
        unique_epochs = {row[0] for row in memberships if row is not None}
        fully_owned = bool(memberships) and all(row is not None for row in memberships)
        if not fully_owned or len(unique_epochs) != 1:
            candidate.boundary_safe = False
            candidate.rejection_reasons.append(
                "CROSS_OR_UNRESOLVED_HAND_BOUNDARY"
            )
            reason_counts["CROSS_OR_UNRESOLVED_HAND_BOUNDARY"] = (
                reason_counts.get("CROSS_OR_UNRESOLVED_HAND_BOUNDARY", 0) + 1
            )
            scoped.append(candidate)
            continue

        epoch_id = next(iter(unique_epochs))
        epoch_row = next(row for row in epoch_rows if row[0] == epoch_id)
        epoch_frames = frames_by_epoch.get(epoch_id, [])
        left_candidates = [
            frame
            for frame in epoch_frames
            if (_frame_index(frame) or -1) <= int(candidate.frame_start)
        ]
        right_candidates = [
            frame
            for frame in epoch_frames
            if (_frame_index(frame) or 10**18) >= int(candidate.frame_end)
        ]
        left = left_candidates[-1] if left_candidates else None
        right = right_candidates[0] if right_candidates else None
        left_street = _frame_physical_street(left) if left is not None else None
        right_street = _frame_physical_street(right) if right is not None else None
        street_safe = bool(left_street and left_street == right_street)
        street = str(left_street or right_street or "").lower()

        local_roster = _stable_local_epoch_roster(epoch_frames)
        preferred_roster = _preferred_epoch_roster(
            dict(values.get(epoch_id) or {})
        )
        roster = dict(local_roster)
        roster.update(preferred_roster)
        bound = bind_candidate_scope(
            candidate,
            hand_id=epoch_row[3],
            hand_epoch_id=epoch_id,
            street=street,
            physical_street=street,
            stable_identity=roster.get(int(candidate.seat)),
            boundary_safe=street_safe,
        )
        source_occurrence_id = str(bound.occurrence_id or "")
        bound.recognition_evidence = dict(bound.recognition_evidence)
        bound.recognition_evidence.setdefault(
            "source_occurrence_id", source_occurrence_id
        )
        bound.occurrence_id = _scoped_occurrence_id(bound)
        if not street_safe:
            reason_counts["PHYSICAL_STREET_SANDWICH_UNRESOLVED"] = (
                reason_counts.get("PHYSICAL_STREET_SANDWICH_UNRESOLVED", 0) + 1
            )
            bound.rejection_reasons.append(
                "PHYSICAL_STREET_SANDWICH_UNRESOLVED"
            )
        scoped.append(bound)

    return scoped, {
        "schema_version": "seat-timeline-scope.v1",
        "input_candidates": len(raw_candidates),
        "scoped_candidates": len(scoped),
        "boundary_safe": sum(candidate.boundary_safe for candidate in scoped),
        "actor_resolved": sum(
            candidate.actor_status == "RESOLVED" for candidate in scoped
        ),
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "authoritative_epochs": len(epoch_rows),
    }


def _existing_semantic(event: Mapping[str, Any]) -> str | None:
    return _action(
        event.get("semantic_action")
        or event.get("action")
        or event.get("event_type")
    )


def _event_actor(event: Mapping[str, Any]) -> str:
    return str(event.get("actor") or event.get("player") or "").strip()


def _is_direct(event: Mapping[str, Any]) -> bool:
    tokens = " ".join(
        str(event.get(key) or "").upper()
        for key in ("provenance_status", "provenance", "status")
    )
    return "DIRECT" in tokens


def _matching_existing(
    candidate: SeatTimelineEvidence,
    existing_actions: Sequence[Mapping[str, Any]],
    *,
    source_fps: float,
) -> Mapping[str, Any] | None:
    tolerance_frames = max(1, int(round(float(source_fps) * 2.0)))
    compatible: list[tuple[int, Mapping[str, Any]]] = []
    for event in existing_actions:
        seat = _safe_int(event.get("actor_seat") or event.get("seat"))
        street = str(event.get("street") or "").lower()
        actor = _event_actor(event)
        frame = _safe_int(
            event.get("source_frame_index")
            if event.get("source_frame_index") is not None
            else event.get("event_source_frame")
        )
        if (
            seat is not None
            and int(seat) != int(candidate.seat)
            or street
            and candidate.street
            and street != str(candidate.street).lower()
            or actor
            and candidate.player
            and not _same_identity(actor, candidate.player)
        ):
            continue
        distance = (
            abs(int(frame) - int(candidate.representative_frame))
            if frame is not None
            else tolerance_frames + 1
        )
        occurrence = str(
            event.get("seat_timeline_occurrence_id")
            or event.get("action_occurrence_id")
            or event.get("occurrence_id")
            or ""
        )
        if occurrence == candidate.occurrence_id or distance <= tolerance_frames:
            compatible.append((distance, event))
    if not compatible:
        return None
    compatible.sort(key=lambda row: row[0])
    return compatible[0][1]


def _empty_metrics() -> dict[str, Any]:
    return {
        "seat_visual_occurrences_total": 0,
        "seat_visual_voluntary_total": 0,
        "seat_visual_by_action": {action: 0 for action in sorted(VOLUNTARY_SEAT_ACTIONS)},
        "actor_exact_sandwich": 0,
        "actor_stable_identity": 0,
        "actor_unresolved": 0,
        "actor_conflict": 0,
        "stack_before_after": 0,
        "stack_before_only": 0,
        "stack_after_only": 0,
        "stack_neither": 0,
        "corroborated_existing_actions": 0,
        "new_candidate_actions": 0,
        "conflicting_actions": 0,
        "rejected_candidates": 0,
        "duplicate_candidates_suppressed": 0,
        "accepted_candidates_if_apply": 0,
    }


def reconcile_seat_timeline_candidates(
    existing_actions: Sequence[Mapping[str, Any]],
    candidates: Iterable[SeatTimelineEvidence],
    *,
    mode: SeatTimelineMode | str,
    source_fps: float = 20.0,
) -> SeatTimelineReconciliation:
    """Classify candidates without mutating the authoritative action stream."""

    parsed_mode = mode if isinstance(mode, SeatTimelineMode) else SeatTimelineMode.from_value(mode)
    final_actions = [dict(action) for action in existing_actions]
    metrics = _empty_metrics()
    if parsed_mode is SeatTimelineMode.OFF:
        return SeatTimelineReconciliation(
            mode=parsed_mode,
            final_actions=final_actions,
            candidates=[],
            accepted_candidates=[],
            metrics=metrics,
        )

    evaluated: list[SeatTimelineEvidence] = []
    accepted: list[SeatTimelineEvidence] = []
    seen_occurrences: set[str] = set()
    for raw in candidates:
        candidate = deepcopy(raw)
        metrics["seat_visual_occurrences_total"] += 1
        if candidate.action in VOLUNTARY_SEAT_ACTIONS:
            metrics["seat_visual_voluntary_total"] += 1
            metrics["seat_visual_by_action"][str(candidate.action)] += 1
        if candidate.identity_evidence_type == "SAME_IDENTITY_ACTION_SANDWICH":
            metrics["actor_exact_sandwich"] += 1
        elif candidate.identity_evidence_type == "STABLE_SAME_HAND_SEAT_IDENTITY":
            metrics["actor_stable_identity"] += 1
        elif candidate.actor_status == "CONFLICT":
            metrics["actor_conflict"] += 1
        elif candidate.actor_status != "RESOLVED":
            metrics["actor_unresolved"] += 1

        stack_key = (
            "stack_before_after"
            if candidate.stack_before_trusted and candidate.stack_after_trusted
            else "stack_before_only"
            if candidate.stack_before_trusted
            else "stack_after_only"
            if candidate.stack_after_trusted
            else "stack_neither"
        )
        metrics[stack_key] += 1

        if candidate.occurrence_id in seen_occurrences:
            candidate.disposition = "DUPLICATE_SUPPRESSED"
            metrics["duplicate_candidates_suppressed"] += 1
            evaluated.append(candidate)
            continue
        seen_occurrences.add(candidate.occurrence_id)

        if not candidate.acceptance_eligible:
            candidate.disposition = (
                "CONFLICT" if candidate.actor_status == "CONFLICT" else "UNRESOLVED"
            )
            if candidate.disposition == "CONFLICT":
                metrics["conflicting_actions"] += 1
            else:
                metrics["rejected_candidates"] += 1
            evaluated.append(candidate)
            continue

        existing = _matching_existing(
            candidate,
            existing_actions,
            source_fps=source_fps,
        )
        if existing is not None:
            candidate.existing_event_id = str(
                existing.get("primary_event_id")
                or existing.get("logical_event_id")
                or existing.get("action_occurrence_id")
                or ""
            ) or None
            if _existing_semantic(existing) == candidate.action:
                candidate.disposition = "CORROBORATED"
                metrics["corroborated_existing_actions"] += 1
                metrics["duplicate_candidates_suppressed"] += 1
            elif _is_direct(existing):
                candidate.disposition = "CONFLICT"
                candidate.rejection_reasons.append("EXISTING_DIRECT_ACTION_CONFLICT")
                metrics["conflicting_actions"] += 1
            else:
                candidate.disposition = "NEW_CANDIDATE"
                metrics["new_candidate_actions"] += 1
                metrics["accepted_candidates_if_apply"] += 1
                if parsed_mode is SeatTimelineMode.APPLY:
                    accepted.append(candidate)
        else:
            candidate.disposition = "NEW_CANDIDATE"
            metrics["new_candidate_actions"] += 1
            metrics["accepted_candidates_if_apply"] += 1
            if parsed_mode is SeatTimelineMode.APPLY:
                accepted.append(candidate)
        evaluated.append(candidate)

    return SeatTimelineReconciliation(
        mode=parsed_mode,
        final_actions=final_actions,
        candidates=evaluated,
        accepted_candidates=accepted,
        metrics=metrics,
    )


def apply_seat_timeline_candidate(
    model: BettingRound,
    candidate: SeatTimelineEvidence,
) -> dict[str, Any]:
    """Validate on a clone and commit only an exact ``SUPPORTED`` action."""

    action = _action(candidate.action)
    actor = str(candidate.player or "").strip()
    result: dict[str, Any] = {
        "status": ValidationStatus.UNRESOLVED.value,
        "semantic_action": action,
        "actor": actor or None,
        "actor_seat": int(candidate.seat),
        "occurrence_id": candidate.occurrence_id,
        "source": SEAT_TIMELINE_SOURCE,
        "provenance_status": "DIRECT_VISUAL",
        "stack_validation": "UNAVAILABLE",
        "rejection_reasons": [],
    }
    if (
        action not in VOLUNTARY_SEAT_ACTIONS
        or not actor
        or not candidate.acceptance_eligible
        or actor not in model.players
    ):
        result["rejection_reasons"].append("UNRESOLVED_CANDIDATE_FIELDS")
        return result
    if model.next_actor() != actor:
        result["status"] = ValidationStatus.CONTRADICTED.value
        result["rejection_reasons"].append("EXPECTED_ACTOR_CONFLICT")
        return result

    player = model.players[actor]
    contribution = int(player.street_contribution)
    target = int(model.current_target)
    owed = max(0, target - contribution)
    visual_delta = (
        int(candidate.stack_delta)
        if candidate.stack_before_trusted
        and candidate.stack_after_trusted
        and candidate.stack_delta is not None
        else None
    )
    semantic: SemanticType
    amount_for_model: int | None
    expected_delta: int | None

    if action == "CHECK":
        semantic = SemanticType.CHECK
        amount_for_model = None
        expected_delta = 0
    elif action == "CALL":
        if owed <= 0:
            result["status"] = ValidationStatus.CONTRADICTED.value
            result["rejection_reasons"].append("ILLEGAL_CALL_WITH_NOTHING_OWED")
            return result
        semantic = SemanticType.CALL
        amount_for_model = int(owed)
        expected_delta = int(owed)
    elif action in {"BET", "RAISE"}:
        # A visual stack delta is a constraint, not exact bet sizing.  It
        # cannot distinguish previous street contribution, incremental bet,
        # raise-to, or OCR error.  Until the existing sizing/math path supplies
        # an exact amount, keep the direct label as evidence without mutating
        # BettingRound.
        result["stack_validation"] = (
            "SUPPORTED_DECREASE_CONSTRAINT"
            if visual_delta is not None and visual_delta > 0
            else "UNAVAILABLE"
        )
        result["rejection_reasons"].append(
            "AGGRESSIVE_AMOUNT_REQUIRES_EXISTING_SIZING_AUTHORITY"
        )
        return result
    else:  # ALL_IN is resolved contextually by the authoritative state.
        authoritative_remaining = player.stack_remaining
        committed = (
            int(authoritative_remaining)
            if authoritative_remaining is not None
            else int(visual_delta)
            if visual_delta is not None and visual_delta > 0
            else None
        )
        if committed is None or committed <= 0:
            result["rejection_reasons"].append("ALL_IN_AMOUNT_UNRESOLVED")
            return result
        if owed > 0 and committed <= owed:
            semantic = SemanticType.CALL_ALL_IN
            amount_for_model = int(committed)
        elif target == 0:
            semantic = SemanticType.BET_ALL_IN
            amount_for_model = int(committed)
        else:
            semantic = SemanticType.RAISE_TO_ALL_IN
            amount_for_model = int(contribution + committed)
        expected_delta = int(committed)

    if visual_delta is None:
        stack_validation = "UNAVAILABLE"
    elif int(visual_delta) == int(expected_delta or 0):
        stack_validation = (
            "SUPPORTED_ZERO_DELTA" if int(visual_delta) == 0 else "SUPPORTED_DECREASE"
        )
    else:
        # A direct action can survive bad stack OCR, but that number is not
        # written into BettingRound and cannot choose a different legal action.
        stack_validation = "CONTRADICTED_DELTA"
    result["stack_validation"] = stack_validation

    candidate_model = deepcopy(model)
    applied = candidate_model.apply(semantic, actor, amount_for_model)
    result.update(
        {
            "status": applied.status.value,
            "semantic_action": semantic.value,
            "amount_for_model": amount_for_model,
            "incremental_amount": int(expected_delta or 0),
            "poker_math": applied.to_dict(),
            "contradictions": list(applied.contradictions),
            "unresolved": list(applied.unresolved),
        }
    )
    if applied.status is not ValidationStatus.SUPPORTED:
        result["rejection_reasons"].append("BETTING_ROUND_NOT_SUPPORTED")
        return result
    model.__dict__.clear()
    model.__dict__.update(candidate_model.__dict__)
    return result


__all__ = [
    "SEAT_TIMELINE_MODE_ENV",
    "SEAT_TIMELINE_SOURCE",
    "VOLUNTARY_SEAT_ACTIONS",
    "SeatTimelineEvidence",
    "SeatTimelineFrameObservation",
    "SeatTimelineMode",
    "SeatTimelineReconciliation",
    "SeatTimelineVisualState",
    "TemporalSeatTimeline",
    "apply_seat_timeline_candidate",
    "bind_candidate_scope",
    "reconcile_seat_timeline_candidates",
    "scope_seat_timeline_candidates",
]

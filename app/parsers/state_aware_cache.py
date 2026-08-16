"""State-aware parser caches and conservative ROI change detection.

The lifetimes in this module are deliberately separate:

* ``SessionCache`` survives hand boundaries and stores stable table identity.
* ``HandCache`` is reset only by a unique production hand-start event.
* ``ROICacheEntry`` stores the previous cheap visual representation and heavy
  result for one ROI.  It is never reset by shadow HandEpoch segmentation.

The detector contains no OCR.  Shadow mode records what gating would have
done while callers continue their existing heavy reads; gated mode permits a
skip only for a confidently unchanged ROI with a resolved cached result.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
import hashlib
import json
from typing import Any, Iterable, Mapping

import cv2
import numpy as np


class SeatHandState(str, Enum):
    UNKNOWN = "unknown"
    ACTIVE = "active"
    FOLDED = "folded"
    ALL_IN = "all_in"
    EMPTY = "empty"
    SITTING_OUT = "sitting_out"


class ROIChangeState(str, Enum):
    CHANGED = "changed"
    UNCHANGED = "unchanged"
    UNCERTAIN = "uncertain"


class StateAwareMode(str, Enum):
    OFF = "off"
    SHADOW = "shadow"
    GATED = "gated"

    @classmethod
    def parse(cls, value: str | None) -> "StateAwareMode":
        normalized = str(value or "shadow").strip().lower()
        if normalized in {"gate", "gating", "on", "enabled"}:
            normalized = "gated"
        try:
            return cls(normalized)
        except ValueError:
            return cls.SHADOW


class NickIdentityDecision(str, Enum):
    """Conservative session-identity decision evaluated beside production."""

    READ = "READ"
    SAFE_REUSE = "SAFE_REUSE"
    RETRY_UNRESOLVED = "RETRY_UNRESOLVED"
    POSSIBLE_OCCUPANT_CHANGE = "POSSIBLE_OCCUPANT_CHANGE"
    TEMPORARILY_OCCLUDED = "TEMPORARILY_OCCLUDED"


@dataclass(frozen=True)
class ROIChangeDecision:
    state: ROIChangeState
    mean_delta: float = 0.0
    changed_pixel_ratio: float = 0.0
    reason: str = ""


@dataclass
class SeatHandCache:
    state: SeatHandState = SeatHandState.UNKNOWN
    nick: str | None = None
    initial_stack: float | None = None
    latest_stack: float | None = None
    stack_zone_name: str = ""
    actions: list[str] = field(default_factory=list)


@dataclass
class SeatOccupantIdentity:
    """Shadow/session identity state; deliberately independent of HandCache."""

    trusted_nick: str | None = None
    confidence: float = 0.0
    stable_hits: int = 0
    status: str = "unresolved"
    read_frames: int = 0
    last_seen_frame: int | None = None
    last_read_frame: int | None = None
    empty_hits: int = 0
    previously_empty: bool = False
    pending_nick: str | None = None
    pending_hits: int = 0
    pending_first_frame: int | None = None
    pending_first_decision: NickIdentityDecision | None = None
    pending_first_roi_state: ROIChangeState | None = None
    pending_first_hand_generation: int | None = None
    last_decision: NickIdentityDecision | None = None
    last_roi_decision: ROIChangeDecision | None = None
    # Production evidence catalog, scoped to one seat occupant resolver.  Raw
    # spellings remain observations; they are never aliases merely because
    # they were seen in the same HandEpoch.
    raw_variants: dict[str, dict[str, Any]] = field(default_factory=dict)
    identity_resolution_source: str | None = None
    replacement_reason: str | None = None


@dataclass
class SessionCache:
    seat_nicks: dict[int, str] = field(default_factory=dict)
    seat_nick_confidence: dict[int, float] = field(default_factory=dict)
    seat_identities: dict[int, SeatOccupantIdentity] = field(default_factory=dict)
    table_values: dict[str, Any] = field(default_factory=dict)

    def identity(self, seat_no: int) -> SeatOccupantIdentity:
        return self.seat_identities.setdefault(int(seat_no), SeatOccupantIdentity())


@dataclass
class HandCache:
    generation: int = 0
    hand_id: str | None = None
    boundary_trusted: bool = False
    seats: dict[int, SeatHandCache] = field(default_factory=dict)
    seen_event_keys: set[str] = field(default_factory=set)

    def seat(self, seat_no: int) -> SeatHandCache:
        return self.seats.setdefault(int(seat_no), SeatHandCache())


@dataclass
class ROICacheEntry:
    representation: np.ndarray | None = None
    cached_result: Any = None
    has_cached_result: bool = False
    result_fingerprint: str | None = None
    pending_decision: ROIChangeDecision | None = None
    last_frame_index: int | None = None


class StateAwareParserCache:
    """Own parser cache lifecycles, state gates, and validation counters."""

    _NICK_TRANSITION_MIN_HITS = 3

    _TERMINAL_EVENT_TYPES = {
        "fold": SeatHandState.FOLDED,
        "folds": SeatHandState.FOLDED,
        "all_in": SeatHandState.ALL_IN,
        "is_all_in": SeatHandState.ALL_IN,
    }
    _BOUNDARY_EVENT_TYPES = {"new_hand", "newhand", "hand_start", "start_hand"}

    def __init__(
        self,
        *,
        mode: StateAwareMode | str = StateAwareMode.SHADOW,
        unchanged_mean_delta: float = 0.004,
        changed_mean_delta: float = 0.014,
        unchanged_pixel_ratio: float = 0.002,
        changed_pixel_ratio: float = 0.050,
    ) -> None:
        self.mode = mode if isinstance(mode, StateAwareMode) else StateAwareMode.parse(mode)
        self.unchanged_mean_delta = max(0.0, float(unchanged_mean_delta))
        self.changed_mean_delta = max(self.unchanged_mean_delta, float(changed_mean_delta))
        self.unchanged_pixel_ratio = max(0.0, float(unchanged_pixel_ratio))
        self.changed_pixel_ratio = max(self.unchanged_pixel_ratio, float(changed_pixel_ratio))
        self.session = SessionCache()
        self.hand = HandCache()
        self._roi: dict[str, ROICacheEntry] = {}
        self._frame_index = 0
        self._frames_seen: set[int] = set()
        self._seen_boundary_keys: set[str] = set()
        self._change_counts: Counter[str] = Counter()
        self._change_by_entity: dict[str, Counter[str]] = defaultdict(Counter)
        self._entity_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._hand_resets = 0
        self._fold_avoided: Counter[str] = Counter()
        self._validation_examples: list[dict[str, Any]] = []
        self._nick_identity_counts: Counter[str] = Counter()
        self._nick_identity_decisions: Counter[str] = Counter()
        self._nick_identity_examples: list[dict[str, Any]] = []
        self._nick_transition_examples: list[dict[str, Any]] = []
        self.nick_identity_production_enabled = False

    @property
    def gating_enabled(self) -> bool:
        return self.mode is StateAwareMode.GATED

    def begin_frame(self, frame_index: int) -> None:
        self._frame_index = int(frame_index)
        self._frames_seen.add(self._frame_index)

    @staticmethod
    def _valid_identity_nick(nick: str | None) -> str | None:
        value = str(nick or "").strip()
        if not (4 <= len(value) <= 18):
            return None
        if not any(ch.isalpha() for ch in value):
            return None
        return value

    @staticmethod
    def _same_identity_nick(left: str | None, right: str | None) -> bool:
        left_key = "".join(ch for ch in str(left or "").casefold() if ch.isalnum())
        right_key = "".join(ch for ch in str(right or "").casefold() if ch.isalnum())
        if not left_key or not right_key:
            return False
        if left_key == right_key:
            return True
        shorter, longer = sorted((left_key, right_key), key=len)
        if len(shorter) >= 5 and shorter in longer:
            return True
        return SequenceMatcher(None, left_key, right_key, autojunk=False).ratio() >= 0.72

    @classmethod
    def _roster_identity_nick(
        cls,
        candidate: str | None,
        known_nicks: Iterable[str] | None,
    ) -> str | None:
        value = cls._valid_identity_nick(candidate)
        if value is None:
            return None
        if known_nicks is None:
            return value
        matches = [
            known
            for raw in known_nicks
            if (known := cls._valid_identity_nick(raw)) is not None
            and cls._same_identity_nick(value, known)
        ]
        if not matches:
            return None
        value_key = "".join(ch for ch in value.casefold() if ch.isalnum())
        return max(
            matches,
            key=lambda known: SequenceMatcher(
                None,
                value_key,
                "".join(ch for ch in known.casefold() if ch.isalnum()),
                autojunk=False,
            ).ratio(),
        )

    def evaluate_nick_identity(
        self,
        *,
        seat_no: int,
        roi_decision: ROIChangeDecision,
        crop_present: bool,
        temporarily_occluded: bool,
        production_new_hand: bool,
        credible_transition_signal: bool = False,
    ) -> NickIdentityDecision:
        """Evaluate a session-level nick decision without mutating parser output."""

        identity = self.session.identity(seat_no)
        trusted = self._valid_identity_nick(identity.trusted_nick)
        if temporarily_occluded:
            decision = NickIdentityDecision.TEMPORARILY_OCCLUDED
        elif identity.status == "empty":
            decision = NickIdentityDecision.READ
        elif not crop_present:
            decision = (
                NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
                if trusted
                else NickIdentityDecision.RETRY_UNRESOLVED
            )
        elif trusted is None or identity.status != "trusted":
            decision = (
                NickIdentityDecision.READ
                if identity.read_frames == 0
                else NickIdentityDecision.RETRY_UNRESOLVED
            )
        elif identity.pending_nick or identity.empty_hits:
            # One different valid OCR result is not yet a transition, but it
            # (or one empty observation) must force confirmation instead of
            # freezing the old identity.
            decision = NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
        elif (
            credible_transition_signal
            or roi_decision.state is not ROIChangeState.UNCHANGED
        ):
            decision = NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
        else:
            # UNCHANGED is necessary but not sufficient: the session identity
            # must also be trusted, occupied, present, and free of reset state.
            decision = NickIdentityDecision.SAFE_REUSE

        identity.last_decision = decision
        identity.last_roi_decision = roi_decision
        self._nick_identity_decisions[decision.value] += 1
        if decision is NickIdentityDecision.SAFE_REUSE:
            self._nick_identity_counts["nick_safe_reuses"] += 1
            if production_new_hand:
                self._nick_identity_counts["nick_hand_boundary_safe_reuses"] += 1
        elif decision is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE:
            self._nick_identity_counts["nick_possible_occupant_changes"] += 1
        elif decision is NickIdentityDecision.TEMPORARILY_OCCLUDED:
            self._nick_identity_counts["nick_temporary_occlusions"] += 1
        return decision

    def trusted_nick_for_seat(self, seat_no: int) -> str | None:
        identity = self.session.identity(seat_no)
        if identity.status != "trusted":
            return None
        return self._valid_identity_nick(identity.trusted_nick)

    def _record_nick_identity_example(self, payload: Mapping[str, Any]) -> None:
        if len(self._nick_identity_examples) >= 50:
            return
        self._nick_identity_examples.append(dict(payload))

    def _record_nick_transition_example(self, payload: Mapping[str, Any]) -> None:
        if len(self._nick_transition_examples) >= 30:
            return
        self._nick_transition_examples.append(dict(payload))

    def _confirm_empty_identity(
        self,
        *,
        seat_no: int,
        identity: SeatOccupantIdentity,
        decision: NickIdentityDecision,
        roi_decision: ROIChangeDecision,
        production_new_hand: bool,
    ) -> None:
        old_nick = identity.trusted_nick
        if old_nick is None or identity.status == "empty":
            return
        identity.trusted_nick = None
        identity.confidence = 0.0
        identity.stable_hits = 0
        identity.status = "empty"
        identity.previously_empty = True
        identity.pending_nick = None
        identity.pending_hits = 0
        if self.nick_identity_production_enabled:
            self.session.seat_nicks.pop(int(seat_no), None)
            self.session.seat_nick_confidence.pop(int(seat_no), None)
        self._nick_identity_counts["nick_true_occupant_transitions"] += 1
        if decision is NickIdentityDecision.SAFE_REUSE:
            self._nick_identity_counts["nick_transition_false_negatives"] += 1
        payload = {
                "kind": "occupied_to_empty",
                "frame_index": self._frame_index,
                "seat_no": int(seat_no),
                "cached_nick_before": old_nick,
                "baseline_nick": None,
                "candidate_decision": decision.value,
                "roi_state": roi_decision.state.value,
                "seat_state": SeatHandState.EMPTY.value,
                "hand_generation": int(self.hand.generation),
                "production_new_hand": bool(production_new_hand),
                "previously_empty": False,
                "became_occupied": False,
                "seat_disappeared": False,
                "different_valid_nick": False,
                "confidence": 0.0,
                "stable_hits": 0,
            }
        self._record_nick_identity_example(payload)
        self._record_nick_transition_example(payload)

    def observe_nick_identity(
        self,
        *,
        seat_no: int,
        decision: NickIdentityDecision,
        roi_decision: ROIChangeDecision,
        baseline_nick: str | None,
        confidence: float,
        ocr_calls: int,
        seat_active: bool,
        has_stack: bool,
        temporarily_occluded: bool,
        seat_disappeared: bool,
        production_new_hand: bool,
        known_nicks: Iterable[str] | None = None,
    ) -> None:
        """Validate the candidate against production OCR and update shadow identity."""

        seat_no = int(seat_no)
        identity = self.session.identity(seat_no)
        identity.last_seen_frame = self._frame_index
        calls = max(0, int(ocr_calls))
        if calls:
            identity.read_frames += 1
            identity.last_read_frame = self._frame_index
            self._nick_identity_counts["nick_ocr_calls"] += calls
            if decision is NickIdentityDecision.RETRY_UNRESOLVED:
                self._nick_identity_counts["nick_unresolved_retries"] += calls
            elif decision is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE:
                self._nick_identity_counts["nick_visual_change_rereads"] += calls
            if production_new_hand:
                self._nick_identity_counts["nick_hand_boundary_rereads"] += calls
            if decision is NickIdentityDecision.SAFE_REUSE:
                self._nick_identity_counts["nick_shadow_would_skip_ocr_calls"] += calls
                self._nick_identity_counts["nick_shadow_would_skip_ocr_frames"] += 1

        valid_nick = self._valid_identity_nick(baseline_nick)
        if valid_nick is not None and calls:
            variant = dict(identity.raw_variants.get(valid_nick) or {})
            variant["count"] = int(variant.get("count") or 0) + 1
            variant["first_frame"] = (
                int(variant["first_frame"])
                if variant.get("first_frame") is not None
                else int(self._frame_index)
            )
            variant["last_frame"] = int(self._frame_index)
            variant["max_confidence"] = round(
                max(float(variant.get("max_confidence") or 0.0), float(confidence)),
                4,
            )
            variant["provenance"] = "nickname_ocr"
            identity.raw_variants[valid_nick] = variant
        trusted_before = self._valid_identity_nick(identity.trusted_nick)
        different_valid_nick = bool(
            valid_nick
            and trusted_before
            and not self._same_identity_nick(valid_nick, trusted_before)
        )
        confirmed_transition = False
        transition_false_negative = False
        became_occupied = False

        explicit_empty = bool(
            not seat_active
            and not has_stack
            and valid_nick is None
            and not temporarily_occluded
            and not seat_disappeared
        )
        if explicit_empty:
            identity.empty_hits += 1
            # Two consecutive empty observations avoid turning one OCR/stack
            # miss or action overlay into a destructive identity reset.
            if identity.empty_hits >= 2:
                self._confirm_empty_identity(
                    seat_no=seat_no,
                    identity=identity,
                    decision=decision,
                    roi_decision=roi_decision,
                    production_new_hand=production_new_hand,
                )
        else:
            identity.empty_hits = 0

        confident_actual_nick = valid_nick if float(confidence) >= 0.45 else None
        roster_nick = self._roster_identity_nick(confident_actual_nick, known_nicks)
        if confident_actual_nick is not None and roster_nick is None and known_nicks is not None:
            self._nick_identity_counts["nick_uncorroborated_candidates"] += 1
            if trusted_before and not self._same_identity_nick(
                confident_actual_nick,
                trusted_before,
            ):
                if self._same_identity_nick(identity.pending_nick, confident_actual_nick):
                    identity.pending_hits += 1
                else:
                    identity.pending_nick = confident_actual_nick
                    identity.pending_hits = 1
                    identity.pending_first_frame = self._frame_index
                    identity.pending_first_decision = decision
                    identity.pending_first_roi_state = roi_decision.state
                    identity.pending_first_hand_generation = int(self.hand.generation)
        # A production temporal hint may itself be based on a single OCR read
        # plus cached frame reuse.  It is telemetry only and can never create
        # or replace a trusted session identity.
        identity_evidence_nick = roster_nick
        if identity_evidence_nick is not None:
            if trusted_before is None:
                identity.status = "unresolved"
                if self._same_identity_nick(identity.pending_nick, identity_evidence_nick):
                    identity.pending_hits += 1
                else:
                    identity.pending_nick = identity_evidence_nick
                    identity.pending_hits = 1
                if identity.pending_hits >= 2:
                    became_occupied = bool(identity.previously_empty or identity.status == "empty")
                    identity.trusted_nick = identity_evidence_nick
                    identity.confidence = float(confidence)
                    identity.stable_hits = identity.pending_hits
                    identity.status = "trusted"
                    identity.identity_resolution_source = "repeated_roster_constrained_ocr"
                    identity.replacement_reason = (
                        "confirmed_empty_to_occupied"
                        if became_occupied
                        else "initial_repeated_identity_evidence"
                    )
                    identity.pending_nick = None
                    identity.pending_hits = 0
                    self._nick_identity_counts["nick_first_resolutions"] += 1
                    if became_occupied:
                        self._nick_identity_counts["nick_true_occupant_transitions"] += 1
                        identity.previously_empty = False
            elif self._same_identity_nick(identity_evidence_nick, trusted_before):
                if decision is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE:
                    self._nick_identity_counts["nick_transition_false_positives"] += 1
                if valid_nick and valid_nick != trusted_before:
                    self._nick_identity_counts["nick_visual_noise"] += 1
                if identity.pending_nick and not self._same_identity_nick(
                    identity.pending_nick,
                    trusted_before,
                ):
                    self._nick_identity_counts["nick_visual_noise"] += 1
                identity.pending_nick = None
                identity.pending_hits = 0
                identity.pending_first_frame = None
                identity.pending_first_decision = None
                identity.pending_first_roi_state = None
                identity.pending_first_hand_generation = None
                identity.status = "trusted"
                identity.confidence = max(float(confidence), identity.confidence)
                identity.stable_hits += 1
            else:
                if self._same_identity_nick(identity.pending_nick, identity_evidence_nick):
                    identity.pending_hits += 1
                else:
                    if identity.pending_nick:
                        self._nick_identity_counts["nick_visual_noise"] += 1
                    identity.pending_nick = identity_evidence_nick
                    identity.pending_hits = 1
                    identity.pending_first_frame = self._frame_index
                    identity.pending_first_decision = decision
                    identity.pending_first_roi_state = roi_decision.state
                    identity.pending_first_hand_generation = int(self.hand.generation)
                if identity.pending_hits >= self._NICK_TRANSITION_MIN_HITS:
                    first_decision = identity.pending_first_decision or decision
                    transition_false_negative = first_decision is NickIdentityDecision.SAFE_REUSE
                    identity.trusted_nick = identity_evidence_nick
                    identity.confidence = float(confidence)
                    identity.stable_hits = identity.pending_hits
                    identity.status = "trusted"
                    identity.pending_nick = None
                    identity.pending_hits = 0
                    identity.identity_resolution_source = "repeated_roster_constrained_ocr"
                    identity.replacement_reason = "repeated_authoritative_new_occupant"
                    if self.nick_identity_production_enabled:
                        self.session.seat_nicks[seat_no] = identity_evidence_nick
                        self.session.seat_nick_confidence[seat_no] = float(confidence)
                    confirmed_transition = True
                    self._nick_identity_counts["nick_true_occupant_transitions"] += 1
                    if transition_false_negative:
                        self._nick_identity_counts["nick_transition_false_negatives"] += 1

        if (
            calls
            or decision is not NickIdentityDecision.SAFE_REUSE
            or different_valid_nick
            or confirmed_transition
            or became_occupied
        ):
            payload = {
                    "kind": (
                        "true_transition"
                        if confirmed_transition
                        else "observation"
                    ),
                    "frame_index": self._frame_index,
                    "seat_no": seat_no,
                    "cached_nick_before": trusted_before,
                    "baseline_nick": valid_nick,
                    "candidate_decision": decision.value,
                    "roi_state": roi_decision.state.value,
                    "roi_mean_delta": round(float(roi_decision.mean_delta), 7),
                    "roi_changed_pixel_ratio": round(float(roi_decision.changed_pixel_ratio), 7),
                    "seat_state": self.hand.seat(seat_no).state.value,
                    "hand_generation": int(self.hand.generation),
                    "production_new_hand": bool(production_new_hand),
                    "previously_empty": bool(identity.previously_empty),
                    "became_occupied": bool(became_occupied),
                    "seat_disappeared": bool(seat_disappeared),
                    "different_valid_nick": bool(different_valid_nick),
                    "confidence": round(float(confidence), 4),
                    "stable_hits": int(identity.stable_hits),
                    "temporarily_occluded": bool(temporarily_occluded),
                    "ocr_calls": calls,
                    "transition_false_negative": bool(transition_false_negative),
                }
            self._record_nick_identity_example(payload)
            if confirmed_transition or became_occupied:
                self._record_nick_transition_example(payload)

    @staticmethod
    def _representation(crop: np.ndarray | None) -> np.ndarray | None:
        if crop is None or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if gray.size == 0:
            return None
        # A small blurred grayscale representation suppresses codec ringing and
        # single-pixel noise while retaining text strokes and colored overlays.
        small = cv2.resize(gray, (64, 24), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        return small.astype(np.uint8)

    def evaluate_roi(
        self,
        *,
        key: str,
        entity: str,
        crop: np.ndarray | None,
    ) -> ROIChangeDecision:
        entry = self._roi.setdefault(str(key), ROICacheEntry())
        current = self._representation(crop)
        previous = entry.representation
        if current is None:
            decision = ROIChangeDecision(ROIChangeState.UNCERTAIN, reason="empty_roi")
        elif previous is None or previous.shape != current.shape:
            decision = ROIChangeDecision(ROIChangeState.UNCERTAIN, reason="no_baseline")
        else:
            delta = cv2.absdiff(previous, current)
            mean_delta = float(np.mean(delta) / 255.0)
            changed_ratio = float(np.mean(delta >= 12))
            if (
                mean_delta <= self.unchanged_mean_delta
                and changed_ratio <= self.unchanged_pixel_ratio
            ):
                state = ROIChangeState.UNCHANGED
                reason = "below_noise_floor"
            elif (
                mean_delta >= self.changed_mean_delta
                or changed_ratio >= self.changed_pixel_ratio
            ):
                state = ROIChangeState.CHANGED
                reason = "visual_change"
            else:
                state = ROIChangeState.UNCERTAIN
                reason = "between_thresholds"
            decision = ROIChangeDecision(
                state,
                mean_delta=mean_delta,
                changed_pixel_ratio=changed_ratio,
                reason=reason,
            )

        entry.representation = current
        entry.pending_decision = decision
        entry.last_frame_index = self._frame_index
        self._change_counts[decision.state.value] += 1
        self._change_by_entity[str(entity)][decision.state.value] += 1
        if decision.state is ROIChangeState.UNCHANGED and entry.has_cached_result:
            self._change_counts["would_skip"] += 1
            self._change_by_entity[str(entity)]["would_skip"] += 1
        self._entity_counts[str(entity)]["possible_reads"] += 1
        return decision

    def should_skip_unchanged(self, *, key: str, decision: ROIChangeDecision) -> bool:
        entry = self._roi.get(str(key))
        return bool(
            self.gating_enabled
            and decision.state is ROIChangeState.UNCHANGED
            and entry is not None
            and entry.has_cached_result
        )

    def cached_result(self, key: str, default: Any = None) -> Any:
        entry = self._roi.get(str(key))
        if entry is None or not entry.has_cached_result:
            return default
        return entry.cached_result

    @staticmethod
    def _fingerprint(value: Any) -> str:
        try:
            payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            payload = repr(value)
        return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()

    def record_heavy_result(
        self,
        *,
        key: str,
        entity: str,
        value: Any,
        cacheable: bool = True,
    ) -> None:
        entry = self._roi.setdefault(str(key), ROICacheEntry())
        fingerprint = self._fingerprint(value)
        decision = entry.pending_decision
        if entry.result_fingerprint is not None and decision is not None:
            result_changed = fingerprint != entry.result_fingerprint
            if decision.state is ROIChangeState.UNCHANGED and result_changed:
                if entry.has_cached_result:
                    self._change_counts["false_negatives"] += 1
                    self._change_by_entity[str(entity)]["false_negatives"] += 1
                    if len(self._validation_examples) < 30:
                        self._validation_examples.append(
                            {
                                "kind": "false_negative",
                                "entity": str(entity),
                                "key": str(key),
                                "frame_index": self._frame_index,
                                "mean_delta": round(float(decision.mean_delta), 7),
                                "changed_pixel_ratio": round(
                                    float(decision.changed_pixel_ratio),
                                    7,
                                ),
                                "previous": repr(entry.cached_result)[:500],
                                "current": repr(value)[:500],
                            }
                        )
                else:
                    self._change_counts["non_skippable_changes"] += 1
                    self._change_by_entity[str(entity)]["non_skippable_changes"] += 1
            elif (
                decision.state is ROIChangeState.UNCHANGED
                and entry.has_cached_result
                and not result_changed
            ):
                self._change_counts["validated_safe_skips"] += 1
                self._change_by_entity[str(entity)]["validated_safe_skips"] += 1
            elif decision.state is ROIChangeState.CHANGED and not result_changed:
                self._change_counts["false_positives"] += 1
                self._change_by_entity[str(entity)]["false_positives"] += 1
            self._change_counts["validated"] += 1
            self._change_by_entity[str(entity)]["validated"] += 1
        entry.cached_result = value
        entry.has_cached_result = bool(cacheable)
        entry.result_fingerprint = fingerprint

    def record_actual_read(self, entity: str, count: int = 1) -> None:
        self._entity_counts[str(entity)]["actual_reads"] += max(0, int(count))

    def record_skip(self, entity: str, *, reason: str, count: int = 1) -> None:
        amount = max(0, int(count))
        bucket = "skipped_by_state" if reason == "state" else "skipped_by_roi_unchanged"
        self._entity_counts[str(entity)][bucket] += amount
        self._entity_counts[str(entity)]["cache_reuse"] += amount

    def record_shadow_skip(self, entity: str, count: int = 1) -> None:
        self._entity_counts[str(entity)]["shadow_would_skip"] += max(0, int(count))

    def record_cache_reuse(self, entity: str, count: int = 1) -> None:
        self._entity_counts[str(entity)]["cache_reuse"] += max(0, int(count))

    def mark_possible(self, entity: str, count: int = 1) -> None:
        self._entity_counts[str(entity)]["possible_reads"] += max(0, int(count))

    @staticmethod
    def _event_key(event: Mapping[str, Any]) -> str:
        payload = {
            "event_type": str(event.get("event_type") or "").strip().lower(),
            "line_hash": str(event.get("line_hash") or ""),
            "hand_id": str(event.get("hand_id") or ""),
            "normalized_line": str(event.get("normalized_line") or ""),
            "actor": str(
                event.get("nick_resolved")
                or event.get("nick_raw")
                or event.get("actor")
                or ""
            ),
        }
        return StateAwareParserCache._fingerprint(payload)

    def observe_events(self, events: Iterable[Mapping[str, Any]]) -> bool:
        rows = [event for event in events if isinstance(event, Mapping)]
        new_boundary: Mapping[str, Any] | None = None
        new_boundary_index: int | None = None
        unseen_boundaries: list[tuple[int, str, Mapping[str, Any]]] = []
        for index, event in enumerate(rows):
            event_type = str(event.get("event_type") or "").strip().lower()
            if event_type not in self._BOUNDARY_EVENT_TYPES:
                continue
            key = self._event_key(event)
            if key not in self._seen_boundary_keys:
                unseen_boundaries.append((index, key, event))

        # A reconstructed chat snapshot may contain several historical hand
        # starts on every frame.  Remember all of them at once and advance to
        # only the newest unseen boundary; comparing with merely the previous
        # key would alternate between old starts and reset the hand forever.
        if unseen_boundaries:
            self._seen_boundary_keys.update(key for _, key, _ in unseen_boundaries)
            new_boundary_index, _, new_boundary = unseen_boundaries[-1]

        hand_changed = new_boundary is not None
        if new_boundary is not None:
            self.hand = HandCache(
                generation=self.hand.generation + 1,
                hand_id=str(new_boundary.get("hand_id") or "").strip() or None,
                boundary_trusted=True,
            )
            self._invalidate_hand_roi_results()
            self._hand_resets += 1

        relevant_rows = rows[new_boundary_index:] if new_boundary_index is not None else rows
        for event in relevant_rows:
            event_key = self._event_key(event)
            if event_key in self.hand.seen_event_keys:
                continue
            self.hand.seen_event_keys.add(event_key)
            event_type = str(event.get("event_type") or "").strip().lower()
            actor = str(
                event.get("nick_resolved")
                or event.get("nick_raw")
                or event.get("actor")
                or ""
            ).strip()
            seat_no = self.seat_for_actor(actor)
            if seat_no is None:
                continue
            seat = self.hand.seat(seat_no)
            if event_type in self._TERMINAL_EVENT_TYPES:
                seat.state = self._TERMINAL_EVENT_TYPES[event_type]
                if event_type in {"fold", "folds"}:
                    seat.actions.append("fold")
                else:
                    seat.actions.append("all_in")
            elif event_type in {"player_sit_out", "sit_out"}:
                seat.state = SeatHandState.SITTING_OUT
            elif event_type in {"player_back_in", "player_joined"}:
                seat.state = SeatHandState.ACTIVE
        return hand_changed

    def _invalidate_hand_roi_results(self) -> None:
        """Drop semantic results whose lifetime cannot cross a hand boundary."""
        for key, entry in self._roi.items():
            seat_hand_value = key.startswith("seat:") and key.endswith(
                (":stack", ":action", ":sizing")
            )
            if not seat_hand_value and key not in {
                "chat:main",
                "chat:forced_blind_rescue",
                "table:pot",
            }:
                continue
            # Keep the cheap visual representation.  The next identical ROI is
            # still classified correctly, but cannot skip until the new hand
            # has produced its own resolved semantic value.
            entry.cached_result = None
            entry.has_cached_result = False
            entry.result_fingerprint = None
            entry.pending_decision = None

    @staticmethod
    def _actor_key(value: str) -> str:
        return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())

    def seat_for_actor(self, actor: str) -> int | None:
        key = self._actor_key(actor)
        if not key:
            return None
        exact = [seat_no for seat_no, nick in self.session.seat_nicks.items() if self._actor_key(nick) == key]
        return exact[0] if len(exact) == 1 else None

    def remember_seat(
        self,
        *,
        seat_no: int,
        nick: str | None,
        nick_confidence: float,
        stack_value: float | None,
        stack_zone_name: str,
        seat_active: bool,
        action_type: str | None = None,
    ) -> None:
        seat_no = int(seat_no)
        seat = self.hand.seat(seat_no)
        if nick:
            nick_value = str(nick).strip()
            if nick_value:
                resolved_nick = (
                    self.trusted_nick_for_seat(seat_no)
                    if self.nick_identity_production_enabled
                    else nick_value
                )
                if resolved_nick:
                    self.session.seat_nicks[seat_no] = resolved_nick
                    self.session.seat_nick_confidence[seat_no] = max(
                        float(nick_confidence),
                        float(self.session.seat_nick_confidence.get(seat_no, 0.0)),
                    )
                    seat.nick = resolved_nick
        if stack_value is not None:
            value = float(stack_value)
            if seat.initial_stack is None:
                seat.initial_stack = value
            seat.latest_stack = value
            seat.stack_zone_name = str(stack_zone_name or seat.stack_zone_name)
        if seat.state not in {SeatHandState.FOLDED, SeatHandState.ALL_IN, SeatHandState.SITTING_OUT}:
            if seat_active:
                seat.state = SeatHandState.ACTIVE
            elif not nick and stack_value is None:
                seat.state = SeatHandState.EMPTY
        if action_type:
            action = str(action_type).strip().lower()
            if action and action not in seat.actions:
                seat.actions.append(action)
            if action == "fold":
                seat.state = SeatHandState.FOLDED
            elif action == "all_in":
                seat.state = SeatHandState.ALL_IN
            elif action in {"sit_out", "sitting_out"}:
                seat.state = SeatHandState.SITTING_OUT

    def terminal_state(self, seat_no: int) -> SeatHandState | None:
        if not self.hand.boundary_trusted:
            return None
        state = self.hand.seat(int(seat_no)).state
        if state in {SeatHandState.FOLDED, SeatHandState.ALL_IN}:
            return state
        return None

    def cached_seat(self, seat_no: int) -> SeatHandCache:
        seat_no = int(seat_no)
        seat = self.hand.seat(seat_no)
        if seat.nick is None:
            seat.nick = self.session.seat_nicks.get(seat_no)
        return seat

    def record_fold_avoided(self, entity: str, count: int = 1) -> None:
        amount = max(0, int(count))
        self._fold_avoided[str(entity)] += amount
        self.record_skip(str(entity), reason="state", count=amount)

    def stats(self) -> dict[str, Any]:
        entity_names = sorted(self._entity_counts)
        entity_payload = {
            name: {
                key: int(self._entity_counts[name].get(key, 0))
                for key in (
                    "possible_reads",
                    "actual_reads",
                    "skipped_by_state",
                    "skipped_by_roi_unchanged",
                    "cache_reuse",
                    "shadow_would_skip",
                )
            }
            for name in entity_names
        }
        return {
            "mode": self.mode.value,
            "frames": len(self._frames_seen),
            "hand_generation": int(self.hand.generation),
            "hand_resets": int(self._hand_resets),
            "hand_boundary_trusted": bool(self.hand.boundary_trusted),
            "seat_states": {
                str(seat_no): seat.state.value
                for seat_no, seat in sorted(self.hand.seats.items())
            },
            "session_seat_nicks": {
                str(seat_no): nick for seat_no, nick in sorted(self.session.seat_nicks.items())
            },
            "nick_identity_validator": {
                "shadow_only": not bool(self.nick_identity_production_enabled),
                "decisions": {
                    decision.value: int(self._nick_identity_decisions.get(decision.value, 0))
                    for decision in NickIdentityDecision
                },
                **{
                    key: int(self._nick_identity_counts.get(key, 0))
                    for key in (
                        "nick_ocr_calls",
                        "nick_first_resolutions",
                        "nick_unresolved_retries",
                        "nick_safe_reuses",
                        "nick_visual_change_rereads",
                        "nick_possible_occupant_changes",
                        "nick_true_occupant_transitions",
                        "nick_transition_false_negatives",
                        "nick_transition_false_positives",
                        "nick_temporary_occlusions",
                        "nick_visual_noise",
                        "nick_hand_boundary_rereads",
                        "nick_hand_boundary_safe_reuses",
                        "nick_uncorroborated_candidates",
                        "nick_shadow_would_skip_ocr_calls",
                        "nick_shadow_would_skip_ocr_frames",
                    )
                },
                "seats": {
                    str(seat_no): {
                        "trusted_nick": identity.trusted_nick,
                        "confidence": round(float(identity.confidence), 4),
                        "stable_hits": int(identity.stable_hits),
                        "status": identity.status,
                        "read_frames": int(identity.read_frames),
                        "last_seen_frame": identity.last_seen_frame,
                        "last_read_frame": identity.last_read_frame,
                        "previously_empty": bool(identity.previously_empty),
                        "pending_nick": identity.pending_nick,
                        "pending_hits": int(identity.pending_hits),
                        "raw_variants": {
                            str(variant): dict(evidence)
                            for variant, evidence in sorted(identity.raw_variants.items())
                        },
                        "identity_resolution_source": identity.identity_resolution_source,
                        "replacement_reason": identity.replacement_reason,
                    }
                    for seat_no, identity in sorted(self.session.seat_identities.items())
                },
                "examples": list(self._nick_identity_examples),
                "transition_examples": list(self._nick_transition_examples),
            },
            "entities": entity_payload,
            "fold_gating_avoided": dict(sorted(self._fold_avoided.items())),
            "change_detector": {
                "changed": int(self._change_counts.get("changed", 0)),
                "unchanged": int(self._change_counts.get("unchanged", 0)),
                "uncertain": int(self._change_counts.get("uncertain", 0)),
                "validated": int(self._change_counts.get("validated", 0)),
                "would_skip": int(self._change_counts.get("would_skip", 0)),
                "validated_safe_skips": int(self._change_counts.get("validated_safe_skips", 0)),
                "false_negatives": int(self._change_counts.get("false_negatives", 0)),
                "false_positives": int(self._change_counts.get("false_positives", 0)),
                "non_skippable_changes": int(self._change_counts.get("non_skippable_changes", 0)),
                "by_entity": {
                    entity: dict(sorted(counter.items()))
                    for entity, counter in sorted(self._change_by_entity.items())
                },
                "validation_examples": list(self._validation_examples),
            },
            "thresholds": {
                "unchanged_mean_delta": self.unchanged_mean_delta,
                "changed_mean_delta": self.changed_mean_delta,
                "unchanged_pixel_ratio": self.unchanged_pixel_ratio,
                "changed_pixel_ratio": self.changed_pixel_ratio,
            },
        }

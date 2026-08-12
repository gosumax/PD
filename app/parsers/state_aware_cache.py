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
class SessionCache:
    seat_nicks: dict[int, str] = field(default_factory=dict)
    seat_nick_confidence: dict[int, float] = field(default_factory=dict)
    table_values: dict[str, Any] = field(default_factory=dict)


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

    @property
    def gating_enabled(self) -> bool:
        return self.mode is StateAwareMode.GATED

    def begin_frame(self, frame_index: int) -> None:
        self._frame_index = int(frame_index)
        self._frames_seen.add(self._frame_index)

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
                self.session.seat_nicks[seat_no] = nick_value
                self.session.seat_nick_confidence[seat_no] = max(
                    float(nick_confidence),
                    float(self.session.seat_nick_confidence.get(seat_no, 0.0)),
                )
                seat.nick = nick_value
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

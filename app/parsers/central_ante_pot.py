"""Stage-aware reader for the calibrated central ANTE/POT rectangle.

The PokerDom client reuses one physical table area.  It is ANTE evidence while
forced bets are initialized and becomes total-POT evidence afterwards.  This
module owns that semantic switch so one crop can never be emitted as both.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Iterable, Mapping

import cv2
import numpy as np

from app.parsers.ante import (
    ANTE_UNAVAILABLE,
    AnteReader,
    AnteReading,
    ante_fingerprint,
)


class CentralROISemantic(str, Enum):
    ANTE = "ANTE"
    POT = "POT"


CENTRAL_READ_DEFERRED = "DEFERRED_UNTIL_POT_CHECKPOINT"

_FORCED_EVENT_TYPES = {
    "posts_ante",
    "posts_small_blind",
    "posts_big_blind",
}
_BETTING_ACTION_TYPES = {
    "fold",
    "folds",
    "call",
    "calls",
    "check",
    "checks",
    "bet",
    "bets",
    "raise",
    "raises",
    "raises_to",
    "all_in",
    "is_all_in",
    "calls_all_in",
    "raises_to_all_in",
}
_SETTLEMENT_EVENT_TYPES = {
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
    "winner",
    "wins",
    "hand_finished",
    "hand_closed",
}
_STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


@dataclass(frozen=True)
class CentralROIReading:
    semantic_mode: CentralROISemantic
    status: str
    parsed_chips: int | None
    confidence: float
    raw_text: str
    frame_index: int
    timestamp_sec: float | None
    roi_changed: bool | None
    visual_delta: float | None
    ocr_performed: bool
    checkpoint_due: bool
    reason: str | None = None

    @classmethod
    def from_numeric(
        cls,
        reading: AnteReading,
        *,
        semantic_mode: CentralROISemantic,
        checkpoint_due: bool,
    ) -> "CentralROIReading":
        return cls(
            semantic_mode=semantic_mode,
            status=reading.status,
            parsed_chips=reading.amount,
            confidence=float(reading.confidence),
            raw_text=str(reading.raw_ocr or ""),
            frame_index=int(reading.frame_index),
            timestamp_sec=reading.timestamp_sec,
            roi_changed=reading.roi_changed,
            visual_delta=reading.visual_delta,
            ocr_performed=bool(reading.ocr_performed),
            checkpoint_due=bool(checkpoint_due),
            reason=reading.reason,
        )


class StageAwareCentralROIReader:
    """Own the ANTE -> POT lifecycle and event-driven numeric OCR cache."""

    def __init__(
        self,
        *,
        min_ocr_confidence: float = 0.55,
        change_threshold: float = 0.015,
    ) -> None:
        self.change_threshold = max(0.0, float(change_threshold))
        self._numeric = AnteReader(
            min_ocr_confidence=min_ocr_confidence,
            change_threshold=change_threshold,
        )
        self.mode = CentralROISemantic.ANTE
        self._forced_seen: set[str] = set()
        self._event_keys_seen: set[str] = set()
        self._last_street = "preflop"
        self._pot_gate_fingerprint: np.ndarray | None = None
        self._pot_change_pending = False
        self._last_pot_reading: CentralROIReading | None = None
        self.reset_count = 0
        self.mode_switch_count = 0

    def start_new_hand(self) -> None:
        """Reset semantic state before observing any pixels from the new hand."""

        self.mode = CentralROISemantic.ANTE
        self._forced_seen.clear()
        self._event_keys_seen.clear()
        self._last_street = "preflop"
        self._pot_gate_fingerprint = None
        self._pot_change_pending = False
        self._last_pot_reading = None
        self._numeric.reset()
        self.reset_count += 1

    def complete_initialization(self) -> bool:
        """Switch the same geometry to POT and invalidate all ANTE cache state."""

        if self.mode is CentralROISemantic.POT:
            return False
        self.mode = CentralROISemantic.POT
        self._numeric.reset()
        self._pot_gate_fingerprint = None
        self._pot_change_pending = False
        self._last_pot_reading = None
        self.mode_switch_count += 1
        return True

    @staticmethod
    def _event_key(event: Mapping[str, Any], index: int) -> str:
        explicit = str(
            event.get("occurrence_id")
            or event.get("action_occurrence_id")
            or event.get("chip_occurrence_id")
            or event.get("line_hash")
            or ""
        ).strip()
        if explicit:
            return explicit
        payload = {
            "i": int(index),
            "type": str(event.get("event_type") or "").strip().lower(),
            "actor": str(
                event.get("nick_resolved")
                or event.get("nick_raw")
                or event.get("actor")
                or ""
            ).strip(),
            "amount": event.get("amount"),
            "raw": str(event.get("normalized_line") or event.get("raw_line") or ""),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha1(encoded.encode("utf-8")).hexdigest()

    def update_phase(
        self,
        *,
        events: Iterable[Mapping[str, Any]] = (),
        street: str = "preflop",
        new_hand_boundary: bool = False,
        betting_round_closed: bool = False,
        initialization_complete: bool = False,
    ) -> dict[str, Any]:
        """Advance semantic state and identify a useful POT OCR checkpoint."""

        if new_hand_boundary:
            self.start_new_hand()

        previous_street = self._last_street
        normalized_street = str(street or "preflop").strip().lower()
        if normalized_street not in _STREETS:
            normalized_street = self._last_street
        street_advanced = _STREETS.get(normalized_street, 0) > _STREETS.get(
            self._last_street, 0
        )
        settlement_seen = False
        action_after_forced = False

        for index, event in enumerate(events or ()):
            if not isinstance(event, Mapping):
                continue
            key = self._event_key(event, index)
            if key in self._event_keys_seen:
                continue
            self._event_keys_seen.add(key)
            event_type = str(event.get("event_type") or "").strip().lower()
            if event_type in _FORCED_EVENT_TYPES:
                self._forced_seen.add(event_type)
                continue
            if event_type in _SETTLEMENT_EVENT_TYPES:
                settlement_seen = True
            if (
                event_type in _BETTING_ACTION_TYPES
                and "posts_big_blind" in self._forced_seen
            ):
                action_after_forced = True

        if (
            initialization_complete
            or normalized_street != "preflop"
            or action_after_forced
        ):
            self.complete_initialization()

        self._last_street = normalized_street
        checkpoint_due = bool(
            self.mode is CentralROISemantic.POT
            and (street_advanced or betting_round_closed or settlement_seen)
        )
        return {
            "semantic_mode": self.mode.value,
            "new_hand_reset": bool(new_hand_boundary),
            "forced_bet_types_seen": sorted(self._forced_seen),
            "initialization_complete": self.mode is CentralROISemantic.POT,
            "street": normalized_street,
            "street_advanced": bool(street_advanced),
            "betting_round_closed": bool(betting_round_closed),
            "settlement_seen": bool(settlement_seen),
            "checkpoint_due": checkpoint_due,
            "checkpoint_street": (
                previous_street if street_advanced else normalized_street
            ),
        }

    @staticmethod
    def _fingerprint_delta(
        previous: np.ndarray | None,
        current: np.ndarray | None,
    ) -> float | None:
        if previous is None or current is None or previous.shape != current.shape:
            return None
        return float(np.mean(cv2.absdiff(previous, current))) / 255.0

    def observe(
        self,
        raw_roi: np.ndarray | None,
        *,
        frame_index: int,
        timestamp_sec: float | None = None,
        checkpoint_due: bool = False,
        ocr: Callable[[np.ndarray], tuple[str, float]],
    ) -> CentralROIReading:
        """Observe the ROI, using cheap change detection before POT OCR."""

        if self.mode is CentralROISemantic.ANTE:
            reading = self._numeric.observe(
                raw_roi,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                ocr=ocr,
            )
            return CentralROIReading.from_numeric(
                reading,
                semantic_mode=self.mode,
                checkpoint_due=False,
            )

        fingerprint = ante_fingerprint(raw_roi)
        delta = self._fingerprint_delta(self._pot_gate_fingerprint, fingerprint)
        changed = None if delta is None else delta >= self.change_threshold
        self._pot_gate_fingerprint = fingerprint
        if changed is True:
            self._pot_change_pending = True

        if fingerprint is None:
            return CentralROIReading(
                semantic_mode=self.mode,
                status=ANTE_UNAVAILABLE,
                parsed_chips=None,
                confidence=0.0,
                raw_text="",
                frame_index=int(frame_index),
                timestamp_sec=timestamp_sec,
                roi_changed=None,
                visual_delta=None,
                ocr_performed=False,
                checkpoint_due=bool(checkpoint_due),
                reason="roi_unavailable",
            )

        if (
            changed is False
            and not self._pot_change_pending
            and self._last_pot_reading is not None
        ):
            return replace(
                self._last_pot_reading,
                frame_index=int(frame_index),
                timestamp_sec=timestamp_sec,
                roi_changed=False,
                visual_delta=delta,
                ocr_performed=False,
                checkpoint_due=bool(checkpoint_due),
                reason="unchanged_cached_pot",
            )

        if not checkpoint_due:
            return CentralROIReading(
                semantic_mode=self.mode,
                status=CENTRAL_READ_DEFERRED,
                parsed_chips=None,
                confidence=0.0,
                raw_text="",
                frame_index=int(frame_index),
                timestamp_sec=timestamp_sec,
                roi_changed=changed,
                visual_delta=delta,
                ocr_performed=False,
                checkpoint_due=False,
                reason="pot_ocr_event_gate_closed",
            )

        reading = self._numeric.observe(
            raw_roi,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            ocr=ocr,
        )
        result = CentralROIReading.from_numeric(
            reading,
            semantic_mode=self.mode,
            checkpoint_due=True,
        )
        self._pot_change_pending = False
        if result.parsed_chips is not None:
            self._last_pot_reading = result
        return result


__all__ = [
    "CENTRAL_READ_DEFERRED",
    "CentralROIReading",
    "CentralROISemantic",
    "StageAwareCentralROIReader",
]

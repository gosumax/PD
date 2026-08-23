"""Local PokerDom SITOUT recognition with temporal confirmation.

The client renders ``ВНЕ ИГРЫ`` in the normal stack/status rectangle.  A raw
template hit is deliberately not a seat-state decision: sampled video can
contain a transient overlay or one bad crop.  :class:`SitoutTemporalConsensus`
turns repeated, seat-specific observations into the durable state consumed by
the poker reconstruction layer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_SITOUT_REFERENCE_DIR = Path("config/visual_references/pokerdom/sitout")


@dataclass(frozen=True)
class SitoutMatch:
    detected: bool
    available: bool
    confidence: float
    threshold: float
    reference_path: str | None
    references_loaded: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "available": self.available,
            "confidence": round(float(self.confidence), 4),
            "threshold": round(float(self.threshold), 4),
            "reference_path": self.reference_path,
            "references_loaded": self.references_loaded,
            "reason": self.reason,
            "recognition_method": "normalized_template_match",
            "status_token": "ВНЕ ИГРЫ",
            "api_calls": 0,
        }


class SeatState(str, Enum):
    EMPTY = "EMPTY"
    ACTIVE = "ACTIVE"
    SITOUT = "SITOUT"
    FOLDED = "FOLDED"
    ALL_IN = "ALL_IN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SitoutConsensusResult:
    seat: int
    seat_state: SeatState
    status_candidate: str
    confirmed: bool
    confidence: float
    source_frames: tuple[int, ...]
    recognition_method: str
    observations_required: int
    consecutive_matches: int
    consecutive_active_observations: int
    raw_evidence: tuple[dict[str, Any], ...]
    transition: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "seat": int(self.seat),
            "seat_state": self.seat_state.value,
            "status_candidate": self.status_candidate,
            "confirmed": bool(self.confirmed),
            "confidence": round(float(self.confidence), 4),
            "source_frames": list(self.source_frames),
            "recognition_method": self.recognition_method,
            "observations_required": int(self.observations_required),
            "consecutive_matches": int(self.consecutive_matches),
            "consecutive_active_observations": int(
                self.consecutive_active_observations
            ),
            "raw_evidence": [dict(row) for row in self.raw_evidence],
            "transition": self.transition,
            "api_calls": 0,
        }


@dataclass
class _SeatConsensus:
    state: SeatState = SeatState.ACTIVE
    positive_streak: int = 0
    active_streak: int = 0
    observations: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=12)
    )


class SitoutTemporalConsensus:
    """Seat-specific hysteresis around raw SITOUT template observations."""

    def __init__(
        self,
        *,
        confirmation_observations: int = 3,
        active_confirmation_observations: int = 3,
        release_confidence: float = 0.65,
    ) -> None:
        self.confirmation_observations = max(2, int(confirmation_observations))
        self.active_confirmation_observations = max(
            2, int(active_confirmation_observations)
        )
        self.release_confidence = max(0.0, min(1.0, float(release_confidence)))
        self._seats: dict[int, _SeatConsensus] = {}

    def reset(self) -> None:
        self._seats.clear()

    def observe(
        self,
        *,
        seat: int,
        frame_index: int,
        match: SitoutMatch,
        active_evidence: bool = False,
    ) -> SitoutConsensusResult:
        seat_no = int(seat)
        state = self._seats.setdefault(seat_no, _SeatConsensus())
        raw = {
            "source_frame_index": int(frame_index),
            "matched": bool(match.detected),
            "available": bool(match.available),
            "confidence": round(float(match.confidence), 4),
            "threshold": round(float(match.threshold), 4),
            "reference_path": match.reference_path,
            "reason": match.reason,
            "opposite_state_evidence": bool(active_evidence),
        }
        # Parsing can revisit a frame during diagnostics.  It must not count as
        # a second independent temporal observation.
        repeated_frame = bool(
            state.observations
            and int(state.observations[-1]["source_frame_index"])
            == int(frame_index)
        )
        if repeated_frame:
            state.observations[-1] = raw
        else:
            state.observations.append(raw)

        transition: str | None = None
        if repeated_frame:
            pass
        elif match.detected and match.available:
            state.positive_streak += 1
            state.active_streak = 0
            if (
                state.state is not SeatState.SITOUT
                and state.positive_streak >= self.confirmation_observations
            ):
                state.state = SeatState.SITOUT
                transition = "ACTIVE_TO_SITOUT_CONFIRMED"
        else:
            state.positive_streak = 0
            # Absence of the overlay is not evidence that the player returned:
            # PokerDom replaces the status rectangle during normal hand/table
            # transitions.  Releasing SITOUT therefore requires repeated
            # *positive* evidence for the opposite state (for example, a
            # stable numeric stack or an actor-bound poker action) in addition
            # to a strong template non-match.
            strong_active = bool(
                active_evidence
                and (
                    not match.available
                    or float(match.confidence) < self.release_confidence
                )
            )
            state.active_streak = state.active_streak + 1 if strong_active else 0
            if (
                state.state is SeatState.SITOUT
                and state.active_streak >= self.active_confirmation_observations
            ):
                state.state = SeatState.ACTIVE
                transition = "SITOUT_TO_ACTIVE_CONFIRMED"

        confirmed = state.state is SeatState.SITOUT
        if confirmed:
            status_candidate = "SITOUT_CONFIRMED"
        elif state.positive_streak:
            status_candidate = "SITOUT_UNRESOLVED"
        else:
            status_candidate = "ACTIVE"
        positive = [row for row in state.observations if row["matched"]]
        if confirmed or state.positive_streak:
            relevant_positive = positive[-self.confirmation_observations :]
            confidence = sum(
                float(row["confidence"]) for row in relevant_positive
            ) / max(1, len(relevant_positive))
        else:
            relevant_active = list(state.observations)[
                -self.active_confirmation_observations :
            ]
            confidence = sum(
                max(0.0, 1.0 - float(row["confidence"]))
                for row in relevant_active
            ) / max(1, len(relevant_active))
        source_rows = (
            positive[-self.confirmation_observations :]
            if confirmed
            else list(state.observations)[-max(
                self.confirmation_observations,
                self.active_confirmation_observations,
            ) :]
        )
        return SitoutConsensusResult(
            seat=seat_no,
            seat_state=state.state,
            status_candidate=status_candidate,
            confirmed=confirmed,
            confidence=confidence,
            source_frames=tuple(
                int(row["source_frame_index"]) for row in source_rows
            ),
            recognition_method="normalized_template_match+temporal_consensus",
            observations_required=(
                self.confirmation_observations
                if state.state is not SeatState.SITOUT
                else self.active_confirmation_observations
            ),
            consecutive_matches=state.positive_streak,
            consecutive_active_observations=state.active_streak,
            raw_evidence=tuple(dict(row) for row in state.observations),
            transition=transition,
        )


class SitoutTemplateMatcher:
    def __init__(self, reference_dir: str | Path = DEFAULT_SITOUT_REFERENCE_DIR, threshold: float = 0.80) -> None:
        self.reference_dir = Path(reference_dir)
        self.threshold = max(0.0, min(1.0, float(threshold)))
        self._references: list[tuple[Path, np.ndarray]] | None = None

    def _load(self) -> list[tuple[Path, np.ndarray]]:
        if self._references is not None:
            return self._references
        rows: list[tuple[Path, np.ndarray]] = []
        if self.reference_dir.is_dir():
            for path in sorted(self.reference_dir.iterdir()):
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is not None and image.size:
                    rows.append((path, image))
        self._references = rows
        return rows

    @staticmethod
    def _normalized(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return cv2.equalizeHist(resized)

    def match(self, crop: np.ndarray | None) -> SitoutMatch:
        references = self._load()
        if crop is None or not crop.size:
            return SitoutMatch(False, bool(references), 0.0, self.threshold, None, len(references), "empty_crop")
        if not references:
            return SitoutMatch(False, False, 0.0, self.threshold, None, 0, "references_unavailable")
        size = (192, 40)
        target = self._normalized(crop, size)
        best_score = -1.0
        best_path: Path | None = None
        for path, reference in references:
            ref = self._normalized(reference, size)
            score = float(cv2.matchTemplate(target, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > best_score:
                best_score, best_path = score, path
        detected = best_score >= self.threshold
        return SitoutMatch(
            detected, True, max(0.0, best_score), self.threshold,
            str(best_path) if best_path else None, len(references),
            "sitout_overlay" if detected else "below_threshold",
        )


__all__ = [
    "DEFAULT_SITOUT_REFERENCE_DIR",
    "SeatState",
    "SitoutConsensusResult",
    "SitoutMatch",
    "SitoutTemplateMatcher",
    "SitoutTemporalConsensus",
]

"""Cheap visual gating and conservative OCR stabilization for PokerDom hand IDs."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

import cv2
import numpy as np


_DIGIT_RUN = re.compile(r"\d+")


def normalize_hand_number(raw_text: str, *, min_digits: int = 8, max_digits: int = 16) -> str | None:
    """Return one explicitly observed digit run; never repair or invent digits."""

    runs = _DIGIT_RUN.findall(str(raw_text or ""))
    candidates = [run for run in runs if min_digits <= len(run) <= max_digits]
    if len(candidates) != 1:
        return None
    # Additional substantial digit runs make the crop grammatically ambiguous.
    if any(run != candidates[0] and len(run) >= 2 for run in runs):
        return None
    return candidates[0]


def preprocess_hand_number_roi(raw_roi: np.ndarray, *, scale: int = 4) -> np.ndarray:
    """Rotate the calibrated vertical label and enhance its digit strokes."""

    if raw_roi is None or raw_roi.size == 0:
        return np.empty((0, 0), dtype=np.uint8)
    rotated = cv2.rotate(raw_roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY) if rotated.ndim == 3 else rotated.copy()
    if scale > 1:
        gray = cv2.resize(
            gray,
            (max(1, gray.shape[1] * scale), max(1, gray.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4)).apply(gray)


def hand_number_fingerprint(raw_roi: np.ndarray) -> np.ndarray | None:
    """Build a tiny illumination-normalized image used only for cheap comparison."""

    if raw_roi is None or raw_roi.size == 0:
        return None
    rotated = cv2.rotate(raw_roi, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY) if rotated.ndim == 3 else rotated
    tiny = cv2.resize(gray, (64, 16), interpolation=cv2.INTER_AREA)
    return cv2.normalize(tiny, None, 0, 255, cv2.NORM_MINMAX)


def fingerprint_delta(before: np.ndarray | None, after: np.ndarray | None) -> float | None:
    if before is None or after is None or before.shape != after.shape:
        return None
    return float(np.mean(cv2.absdiff(before, after))) / 255.0


@dataclass(frozen=True)
class HandNumberReading:
    frame_index: int
    raw_ocr: str
    normalized_ocr: str | None
    stable_hand_number: str | None
    roi_changed: bool | None
    visual_delta: float | None
    ocr_performed: bool
    boundary_emitted: bool
    boundary_frame_index: int | None
    previous_hand_number: str | None
    candidate_hand_number: str | None
    candidate_hits: int
    unresolved: bool


class HandNumberStabilizer:
    """Confirm IDs across neighboring observations while retaining the last stable ID."""

    def __init__(self, *, confirmation_observations: int = 2, visual_change_threshold: float = 0.01) -> None:
        self.confirmation_observations = max(2, int(confirmation_observations))
        self.visual_change_threshold = max(0.0, float(visual_change_threshold))
        self.stable_hand_number: str | None = None
        self._stable_fingerprint: np.ndarray | None = None
        self._last_fingerprint: np.ndarray | None = None
        self._candidate: str | None = None
        self._candidate_hits = 0
        self._candidate_first_frame: int | None = None

    def reset(self) -> None:
        self.stable_hand_number = None
        self._stable_fingerprint = None
        self._last_fingerprint = None
        self._candidate = None
        self._candidate_hits = 0
        self._candidate_first_frame = None

    def observe(
        self,
        raw_roi: np.ndarray | None,
        *,
        frame_index: int,
        ocr: Callable[[np.ndarray], tuple[str, float]],
    ) -> HandNumberReading:
        fingerprint = hand_number_fingerprint(raw_roi) if raw_roi is not None else None
        delta = fingerprint_delta(self._last_fingerprint, fingerprint)
        roi_changed = None if delta is None else delta >= self.visual_change_threshold
        self._last_fingerprint = fingerprint

        # Pending candidates are deliberately reread even if pixels are unchanged:
        # visual persistence alone must not confirm a one-frame OCR digit error.
        should_ocr = bool(
            fingerprint is not None
            and (
                self.stable_hand_number is None
                or self._candidate is not None
                or roi_changed is True
            )
        )
        raw_text = ""
        normalized = None
        if should_ocr:
            processed = preprocess_hand_number_roi(raw_roi)
            raw_text, _confidence = ocr(processed)
            normalized = normalize_hand_number(raw_text)

        previous = self.stable_hand_number
        emitted = False
        boundary_frame = None
        if normalized is not None:
            if normalized == self.stable_hand_number:
                self._candidate = None
                self._candidate_hits = 0
                self._candidate_first_frame = None
                self._stable_fingerprint = fingerprint
            else:
                if normalized == self._candidate:
                    self._candidate_hits += 1
                else:
                    self._candidate = normalized
                    self._candidate_hits = 1
                    self._candidate_first_frame = int(frame_index)
                if self._candidate_hits >= self.confirmation_observations:
                    boundary_frame = self._candidate_first_frame
                    self.stable_hand_number = normalized
                    self._stable_fingerprint = fingerprint
                    emitted = previous is not None and previous != normalized
                    self._candidate = None
                    self._candidate_hits = 0
                    self._candidate_first_frame = None
        elif fingerprint is None:
            # Unavailable/occluded ROI never clears authoritative local identity.
            pass

        return HandNumberReading(
            frame_index=int(frame_index),
            raw_ocr=str(raw_text or ""),
            normalized_ocr=normalized,
            stable_hand_number=self.stable_hand_number,
            roi_changed=roi_changed,
            visual_delta=delta,
            ocr_performed=should_ocr,
            boundary_emitted=emitted,
            boundary_frame_index=boundary_frame,
            previous_hand_number=previous,
            candidate_hand_number=self._candidate,
            candidate_hits=self._candidate_hits,
            unresolved=self.stable_hand_number is None,
        )


__all__ = [
    "HandNumberReading",
    "HandNumberStabilizer",
    "fingerprint_delta",
    "hand_number_fingerprint",
    "normalize_hand_number",
    "preprocess_hand_number_roi",
]

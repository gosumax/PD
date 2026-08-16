"""Conservative, local-only reader for the manually calibrated ANTE ROI."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Callable

import cv2
import numpy as np


ANTE_VISIBLE = "VISIBLE"
ANTE_UNREADABLE = "UNREADABLE"
ANTE_ABSENT = "ABSENT"
ANTE_UNAVAILABLE = "UNAVAILABLE"


def preprocess_ante_roi(raw_roi: np.ndarray, *, scale: int = 4) -> np.ndarray:
    """Enlarge and normalize the small table label without inspecting the full frame."""

    if raw_roi is None or raw_roi.size == 0:
        return np.empty((0, 0), dtype=np.uint8)
    gray = cv2.cvtColor(raw_roi, cv2.COLOR_BGR2GRAY) if raw_roi.ndim == 3 else raw_roi.copy()
    if scale > 1:
        gray = cv2.resize(
            gray,
            (max(1, gray.shape[1] * scale), max(1, gray.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def ante_fingerprint(raw_roi: np.ndarray | None) -> np.ndarray | None:
    if raw_roi is None or raw_roi.size == 0:
        return None
    gray = cv2.cvtColor(raw_roi, cv2.COLOR_BGR2GRAY) if raw_roi.ndim == 3 else raw_roi
    tiny = cv2.resize(gray, (48, 16), interpolation=cv2.INTER_AREA)
    return cv2.normalize(tiny, None, 0, 255, cv2.NORM_MINMAX)


def _visual_signal(raw_roi: np.ndarray) -> tuple[bool, float]:
    gray = cv2.cvtColor(raw_roi, cv2.COLOR_BGR2GRAY) if raw_roi.ndim == 3 else raw_roi
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    # A flat crop cannot contain readable label glyphs. This deliberately errs toward
    # UNREADABLE for noisy crops rather than inventing an amount.
    return contrast >= 12.0, min(1.0, contrast / 80.0)


def normalize_chip_amount(raw_text: str) -> int | None:
    """Parse one absolute integer chip amount without BB normalization.

    PokerDom separates thousands with spaces (and some OCR routes emit commas).
    Neither separator is a decimal marker in the recorded-video parser path.
    """

    text = str(raw_text or "").strip()
    if not text:
        return None
    candidates = re.findall(r"(?<!\d)(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?!\d)", text)
    if len(candidates) != 1:
        return None
    amount = int(re.sub(r"[ ,]", "", candidates[0]))
    return amount if amount > 0 else None


# Backward-compatible name for callers that use this reader specifically for
# initialization.  The normalization itself is deliberately denomination-free.
normalize_ante_amount = normalize_chip_amount


@dataclass(frozen=True)
class AnteReading:
    status: str
    visible: bool | None
    amount: int | None
    confidence: float
    raw_ocr: str
    frame_index: int
    timestamp_sec: float | None
    roi_changed: bool | None
    visual_delta: float | None
    ocr_performed: bool
    reason: str | None = None


class AnteReader:
    """Targeted ANTE reader with a cheap pixel-change gate and no API capability."""

    def __init__(self, *, min_ocr_confidence: float = 0.55, change_threshold: float = 0.015) -> None:
        self.min_ocr_confidence = float(min_ocr_confidence)
        self.change_threshold = max(0.0, float(change_threshold))
        self._fingerprint: np.ndarray | None = None
        self._last_resolved: AnteReading | None = None

    def reset(self) -> None:
        self._fingerprint = None
        self._last_resolved = None

    def observe(
        self,
        raw_roi: np.ndarray | None,
        *,
        frame_index: int,
        timestamp_sec: float | None = None,
        ocr: Callable[[np.ndarray], tuple[str, float]],
    ) -> AnteReading:
        fingerprint = ante_fingerprint(raw_roi)
        if fingerprint is None:
            self._fingerprint = None
            self._last_resolved = None
            return AnteReading(
                ANTE_UNAVAILABLE, None, None, 0.0, "", int(frame_index),
                timestamp_sec, None, None, False, "roi_unavailable",
            )

        delta = None
        if self._fingerprint is not None and self._fingerprint.shape == fingerprint.shape:
            delta = float(np.mean(cv2.absdiff(self._fingerprint, fingerprint))) / 255.0
        changed = None if delta is None else delta >= self.change_threshold
        self._fingerprint = fingerprint

        if changed is False and self._last_resolved is not None:
            return replace(
                self._last_resolved,
                frame_index=int(frame_index),
                timestamp_sec=timestamp_sec,
                roi_changed=False,
                visual_delta=delta,
                ocr_performed=False,
            )

        has_signal, signal_confidence = _visual_signal(raw_roi)
        if not has_signal:
            reading = AnteReading(
                ANTE_ABSENT, False, None, signal_confidence, "", int(frame_index),
                timestamp_sec, changed, delta, False, "no_visual_signal",
            )
            self._last_resolved = reading
            return reading

        processed = preprocess_ante_roi(raw_roi)
        raw_text, ocr_confidence = ocr(processed)
        amount = normalize_chip_amount(raw_text)
        confidence = max(0.0, min(1.0, float(ocr_confidence)))
        if amount is None or confidence < self.min_ocr_confidence:
            reading = AnteReading(
                ANTE_UNREADABLE, None, None, confidence, str(raw_text or ""),
                int(frame_index), timestamp_sec, changed, delta, True,
                "ambiguous_or_low_confidence_ocr",
            )
        else:
            reading = AnteReading(
                ANTE_VISIBLE, True, amount, confidence, str(raw_text or ""),
                int(frame_index), timestamp_sec, changed, delta, True, None,
            )
        self._last_resolved = reading
        return reading


__all__ = [
    "ANTE_ABSENT", "ANTE_UNAVAILABLE", "ANTE_UNREADABLE", "ANTE_VISIBLE",
    "AnteReader", "AnteReading", "ante_fingerprint", "normalize_ante_amount",
    "normalize_chip_amount",
    "preprocess_ante_roi",
]

"""Local detector interface for non-betting tournament/table overlays.

The detector is intentionally ROI-bound.  It never scans seat action boxes and
never publishes its OCR as a betting amount.  Until the optional ROIs are
manually calibrated it produces only explicit UNAVAILABLE diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Callable, Mapping

import cv2
import numpy as np

from app.models.frame_record import TableVisualEventObservation


TABLE_VISUAL_EVENT_ROIS = (
    "tournament_bounty_popup",
    "tournament_elimination_popup",
    "tournament_notification",
)

EVENT_TYPE_BY_ROI = {
    "tournament_bounty_popup": "KNOCKOUT_BOUNTY_REWARD",
    "tournament_elimination_popup": "TOURNAMENT_ELIMINATION",
    "tournament_notification": "TOURNAMENT_NOTIFICATION",
}

_KEYWORD_RE = re.compile(
    r"(?:bounty|knockout|reward|eliminat|выбил|награ|баунти|нокаут|покидает)",
    re.IGNORECASE,
)


def _fingerprint(crop: np.ndarray | None) -> np.ndarray | None:
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (64, 24), interpolation=cv2.INTER_AREA)


def _numeric_value(text: str) -> int | None:
    matches = re.findall(r"(?<!\d)(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?!\d)", text)
    if len(matches) != 1:
        return None
    value = int(re.sub(r"[ ,]", "", matches[0]))
    return value if value > 0 else None


@dataclass(frozen=True)
class TableVisualEventDetection:
    observations: tuple[TableVisualEventObservation, ...]
    debug: dict[str, object]


class TableVisualEventDetector:
    """Detect calibrated non-betting overlays with change-gated local OCR."""

    def __init__(self, *, change_threshold: float = 0.018) -> None:
        self.change_threshold = max(0.0, float(change_threshold))
        self._fingerprints: dict[str, np.ndarray] = {}
        self._active_signatures: dict[str, str] = {}

    def reset(self) -> None:
        self._fingerprints.clear()
        self._active_signatures.clear()

    def observe(
        self,
        crops: Mapping[str, np.ndarray | None],
        *,
        frame_index: int,
        timestamp_sec: float | None = None,
        source_rects: Mapping[str, tuple[int, int, int, int] | None] | None = None,
        ocr: Callable[[np.ndarray], tuple[str, float]],
    ) -> TableVisualEventDetection:
        observations: list[TableVisualEventObservation] = []
        debug_rows: dict[str, object] = {}
        rects = source_rects or {}

        for roi_name in TABLE_VISUAL_EVENT_ROIS:
            crop = crops.get(roi_name)
            fp = _fingerprint(crop)
            if fp is None:
                self._fingerprints.pop(roi_name, None)
                self._active_signatures.pop(roi_name, None)
                debug_rows[roi_name] = {
                    "status": "UNAVAILABLE",
                    "reason": "roi_not_calibrated_or_crop_empty",
                }
                continue

            previous = self._fingerprints.get(roi_name)
            delta = (
                None
                if previous is None or previous.shape != fp.shape
                else float(np.mean(cv2.absdiff(previous, fp))) / 255.0
            )
            changed = delta is None or delta >= self.change_threshold
            self._fingerprints[roi_name] = fp
            if not changed:
                debug_rows[roi_name] = {
                    "status": "UNCHANGED",
                    "visual_delta": delta,
                    "ocr_performed": False,
                }
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
            if contrast < 12.0:
                self._active_signatures.pop(roi_name, None)
                debug_rows[roi_name] = {
                    "status": "ABSENT",
                    "visual_delta": delta,
                    "contrast": contrast,
                    "ocr_performed": False,
                }
                continue

            processed = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            text, confidence = ocr(processed)
            raw_text = str(text or "").strip()
            amount = _numeric_value(raw_text)
            semantic_signal = bool(_KEYWORD_RE.search(raw_text))
            # A calibrated, event-specific ROI plus a changed numeric reward is
            # sufficient for bounty popups.  Other generic notifications need
            # a semantic word so ordinary table numbers cannot be promoted.
            accepted = bool(
                float(confidence) >= 0.50
                and (
                    semantic_signal
                    or (roi_name == "tournament_bounty_popup" and amount is not None)
                )
            )
            signature = hashlib.sha1(
                f"{roi_name}|{raw_text}|{amount}".encode("utf-8")
            ).hexdigest()[:12]
            is_new = self._active_signatures.get(roi_name) != signature
            debug_rows[roi_name] = {
                "status": "NON_BETTING_EVENT" if accepted else "UNRESOLVED",
                "visual_delta": delta,
                "contrast": contrast,
                "ocr_performed": True,
                "raw_text": raw_text,
                "ocr_confidence": float(confidence),
                "numeric_value": amount,
                "semantic_signal": semantic_signal,
                "accepted": accepted,
            }
            if not accepted:
                self._active_signatures.pop(roi_name, None)
                continue

            self._active_signatures[roi_name] = signature
            if not is_new:
                continue
            rect = rects.get(roi_name)
            observations.append(
                TableVisualEventObservation(
                    event_type=EVENT_TYPE_BY_ROI[roi_name],
                    frame_index=int(frame_index),
                    timestamp_sec=timestamp_sec,
                    confidence=float(confidence),
                    raw_text=raw_text,
                    numeric_value=amount,
                    source_roi=roi_name,
                    source_rect=list(rect) if rect is not None else None,
                    occurrence_id=f"table-event:{roi_name}:{signature}",
                    is_new_occurrence=True,
                    excludes_betting_sizing=True,
                    # Rewards/payouts may change stacks, so stack deltas on the
                    # same visual interval are quarantined as action evidence.
                    excludes_stack_reconstruction=True,
                    visual_features={"visual_delta": delta, "contrast": contrast},
                )
            )

        return TableVisualEventDetection(tuple(observations), debug_rows)


__all__ = [
    "EVENT_TYPE_BY_ROI",
    "TABLE_VISUAL_EVENT_ROIS",
    "TableVisualEventDetection",
    "TableVisualEventDetector",
]

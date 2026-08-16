"""PokerDom showdown/result overlay detection.

The visual gate is deliberately independent from OCR.  OCR is only used to
interpret a region after the stable client overlay geometry/colors have been
observed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import re
from typing import Any, Dict, Optional

import cv2
import numpy as np


class ShowdownOverlayState(str, Enum):
    NONE = "NONE"
    SHOWING = "SHOWING"
    RESULT_OVERLAY = "RESULT_OVERLAY"
    WINNER = "WINNER"
    SPLIT_RESULT = "SPLIT_RESULT"
    UNKNOWN_SHOWDOWN_OVERLAY = "UNKNOWN_SHOWDOWN_OVERLAY"


@dataclass(frozen=True)
class OverlayVisualFeatures:
    active: bool = False
    status_green_active: bool = False
    status_yellow_active: bool = False
    info_gray_active: bool = False
    info_yellow_active: bool = False
    status_green_ratio: float = 0.0
    status_yellow_ratio: float = 0.0
    status_green_rows: int = 0
    status_yellow_rows: int = 0
    info_pale_ratio: float = 0.0
    info_yellow_ratio: float = 0.0
    info_pale_rows: int = 0
    info_yellow_rows: int = 0
    confidence: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShowdownOverlayReading:
    state: ShowdownOverlayState
    normalized_status: str
    raw_status_ocr: str
    raw_info_bar_ocr: str
    normalized_info_bar: str
    hand_class: Optional[str]
    displayed_hand_description: Optional[str]
    equity_percent: Optional[int]
    split_marker: bool
    winner_marker: bool
    showing_marker: bool
    overlay_visual_confidence: float
    status_ocr_confidence: float
    info_ocr_confidence: float
    visual_features: OverlayVisualFeatures


def _mask_stats(mask: np.ndarray, *, row_threshold: float = 0.15) -> tuple[float, int]:
    if mask is None or mask.size == 0:
        return 0.0, 0
    ratio = float(np.mean(mask))
    rows = int(np.sum(np.mean(mask, axis=1) >= float(row_threshold)))
    return ratio, rows


def _normalize_text(text: str) -> str:
    value = str(text or "").lower().replace("ё", "е")
    value = re.sub(r"[|_]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _extract_equity(text: str) -> Optional[int]:
    matches = re.findall(r"(?<!\d)(\d{1,3})\s*%", str(text or ""))
    for raw in reversed(matches):
        value = int(raw)
        if 0 <= value <= 100:
            return value
    return None


_HAND_CLASS_PATTERNS = (
    ("ROYAL_FLUSH", r"\b(?:royal\s+flush|роял(?:ь)?[- ]?флеш)\b"),
    ("STRAIGHT_FLUSH", r"\b(?:straight\s+flush|стрит[- ]?флеш)\b"),
    ("FOUR_OF_A_KIND", r"\b(?:four\s+of\s+a\s+kind|quads?|каре)\b"),
    (
        "FULL_HOUSE",
        # The Latin forms cover ordinary transliteration and the stable
        # eng-model glyph reading of Cyrillic PokerDom text.
        r"\b(?:full?[- ]?h[ao]us(?:e)?|фулл?[- ]?хаус|[a-z]?ynn[- ]?xay[ce])\b",
    ),
    ("FLUSH", r"\b(?:flush|флеш)\b"),
    ("STRAIGHT", r"\b(?:straight|стрит)\b"),
    ("THREE_OF_A_KIND", r"\b(?:three\s+of\s+a\s+kind|trips?|set|сет|тройка|t[pr]o[iy]+ka)\b"),
    (
        "TWO_PAIR",
        r"\b(?:two\s+pairs?|две\s+пары|dve\s+par[yi]|[fd]lee?\s+nap[eyi])\b",
    ),
    ("ONE_PAIR", r"\b(?:one\s+pair|пара)\b"),
    ("HIGH_CARD", r"\b(?:high\s+card|старшая\s+карта)\b"),
)


def _extract_hand_class(text: str) -> Optional[str]:
    normalized = _normalize_text(text)
    for hand_class, pattern in _HAND_CLASS_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            return hand_class
    return None


def normalize_displayed_hand_class(text: str) -> Optional[str]:
    """Public normalization helper for reports and downstream enrichment."""

    return _extract_hand_class(text)


def _displayed_description(text: str) -> Optional[str]:
    value = re.sub(r"\s+", " ", str(text or "")).strip(" ,;|_")
    if not value:
        return None
    value = re.sub(r"\s*\d{1,3}\s*%.*$", "", value).strip(" ,;|_")
    return value or None


class ShowdownOverlayDetector:
    """Cheap HSV/shape gate followed by optional OCR interpretation."""

    def inspect(
        self,
        status_crop: Optional[np.ndarray],
        info_crop: Optional[np.ndarray],
    ) -> OverlayVisualFeatures:
        sg_ratio = sy_ratio = ip_ratio = iy_ratio = 0.0
        sg_rows = sy_rows = ip_rows = iy_rows = 0

        if status_crop is not None and status_crop.size:
            hsv = cv2.cvtColor(status_crop, cv2.COLOR_BGR2HSV)
            hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            # The table felt and inactive-seat text share the same hue but are
            # substantially darker than the client overlay glyphs.
            green = (hue >= 35) & (hue <= 100) & (sat >= 80) & (val >= 120)
            yellow = (hue >= 10) & (hue <= 45) & (sat >= 80) & (val >= 120)
            sg_ratio, sg_rows = _mask_stats(green)
            sy_ratio, sy_rows = _mask_stats(yellow)

        if info_crop is not None and info_crop.size:
            hsv = cv2.cvtColor(info_crop, cv2.COLOR_BGR2HSV)
            hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            pale = (sat < 90) & (val > 100)
            yellow = (hue >= 10) & (hue <= 45) & (sat >= 80) & (val >= 70)
            ip_ratio, ip_rows = _mask_stats(pale, row_threshold=0.30)
            iy_ratio, iy_rows = _mask_stats(yellow, row_threshold=0.30)

        status_height = int(status_crop.shape[0]) if status_crop is not None and status_crop.size else 0
        info_height = int(info_crop.shape[0]) if info_crop is not None and info_crop.size else 0
        status_green = bool(
            0.075 <= sg_ratio <= 0.38
            and sg_rows >= max(5, int(round(status_height * 0.16)))
        )
        status_yellow = bool(
            0.070 <= sy_ratio <= 0.38
            and sy_rows >= max(5, int(round(status_height * 0.16)))
        )
        info_gray = bool(
            ip_ratio >= 0.48
            and ip_rows >= max(8, int(round(info_height * 0.45)))
        )
        info_yellow = bool(
            iy_ratio >= 0.28
            and iy_rows >= max(8, int(round(info_height * 0.45)))
        )
        active = bool(status_green or status_yellow or info_gray or info_yellow)

        scores = [
            min(1.0, sg_ratio / 0.14) if status_green else 0.0,
            min(1.0, sy_ratio / 0.10) if status_yellow else 0.0,
            min(1.0, ip_ratio / 0.60) if info_gray else 0.0,
            min(1.0, iy_ratio / 0.70) if info_yellow else 0.0,
        ]
        confidence = round(max(scores, default=0.0), 4) if active else 0.0
        return OverlayVisualFeatures(
            active=active,
            status_green_active=status_green,
            status_yellow_active=status_yellow,
            info_gray_active=info_gray,
            info_yellow_active=info_yellow,
            status_green_ratio=round(sg_ratio, 4),
            status_yellow_ratio=round(sy_ratio, 4),
            status_green_rows=sg_rows,
            status_yellow_rows=sy_rows,
            info_pale_ratio=round(ip_ratio, 4),
            info_yellow_ratio=round(iy_ratio, 4),
            info_pale_rows=ip_rows,
            info_yellow_rows=iy_rows,
            confidence=confidence,
        )

    def interpret(
        self,
        features: OverlayVisualFeatures,
        *,
        raw_status_ocr: str = "",
        status_ocr_confidence: float = 0.0,
        raw_info_bar_ocr: str = "",
        info_ocr_confidence: float = 0.0,
        status_context_supported: bool = False,
    ) -> ShowdownOverlayReading:
        status_text = _normalize_text(raw_status_ocr)
        info_text = _normalize_text(raw_info_bar_ocr)
        combined = f"{status_text} {info_text}".strip()

        showing_word = bool(re.search(r"\b(?:показывает|показал|shows?|showing)\b", combined))
        winner_word = bool(re.search(r"\b(?:выигрывает|выиграл|wins?|winner)\b", combined))
        split_word = bool(
            re.search(r"\b(?:дележ|делит|поровну|split|chop)\b", combined)
        )
        equity = _extract_equity(raw_info_bar_ocr)

        # PokerDom's yellow split bar contains a trailing textual marker after
        # the displayed percent.  This structural fallback does not depend on
        # a particular percentage or OCR spelling and is still gated by the
        # visual client overlay.
        percent_suffix = bool(
            re.search(r"\d{1,3}\s*%\s*[,;:\-]?\s*[A-Za-zА-Яа-яЁё]{3,}", raw_info_bar_ocr or "")
        )
        split_marker = bool(
            features.info_yellow_active and (split_word or percent_suffix)
        )

        ambiguous_status_color = bool(
            features.status_green_active and features.status_yellow_active
        )
        showing_marker = bool(
            features.active
            and showing_word
            or (
                features.status_green_active
                and not ambiguous_status_color
                and bool(status_context_supported)
            )
        )
        winner_marker = bool(
            features.active
            and winner_word
            or (
                features.status_yellow_active
                and not ambiguous_status_color
                and (
                    bool(status_context_supported)
                    or features.info_gray_active
                    or features.info_yellow_active
                )
            )
        )
        normalized_status = ""
        if winner_marker:
            normalized_status = "WINNER"
        elif showing_marker:
            normalized_status = "SHOWING"
        elif features.info_gray_active or features.info_yellow_active:
            normalized_status = "RESULT_OVERLAY"

        if not features.active:
            state = ShowdownOverlayState.NONE
        elif split_marker:
            state = ShowdownOverlayState.SPLIT_RESULT
        elif winner_marker:
            state = ShowdownOverlayState.WINNER
        elif showing_marker:
            state = ShowdownOverlayState.SHOWING
        elif features.info_gray_active or features.info_yellow_active:
            state = ShowdownOverlayState.RESULT_OVERLAY
        elif features.active and bool(status_context_supported):
            state = ShowdownOverlayState.UNKNOWN_SHOWDOWN_OVERLAY
        else:
            # A lone colored status is also used for ordinary PokerDom action
            # labels.  It is a cheap OCR candidate, not an authoritative
            # showdown overlay, unless same-frame table context or an actual
            # showdown word supports it.
            state = ShowdownOverlayState.NONE

        return ShowdownOverlayReading(
            state=state,
            normalized_status=normalized_status or state.value,
            raw_status_ocr=str(raw_status_ocr or "").strip(),
            raw_info_bar_ocr=str(raw_info_bar_ocr or "").strip(),
            normalized_info_bar=info_text,
            hand_class=_extract_hand_class(raw_info_bar_ocr),
            displayed_hand_description=_displayed_description(raw_info_bar_ocr),
            equity_percent=equity,
            split_marker=split_marker,
            winner_marker=winner_marker,
            showing_marker=showing_marker,
            overlay_visual_confidence=float(features.confidence),
            status_ocr_confidence=float(status_ocr_confidence or 0.0),
            info_ocr_confidence=float(info_ocr_confidence or 0.0),
            visual_features=features,
        )


class ShowdownOccurrenceTracker:
    """Assign one identity to repeated sampled frames of one logical state."""

    def __init__(self) -> None:
        self._active: Dict[int, Dict[str, Any]] = {}

    def reset(self) -> None:
        self._active.clear()

    def observe(
        self,
        seat_no: int,
        state: ShowdownOverlayState,
        frame_index: int,
    ) -> Optional[Dict[str, Any]]:
        seat_no = int(seat_no)
        frame_index = int(frame_index)
        if state is ShowdownOverlayState.NONE:
            self._active.pop(seat_no, None)
            return None

        current = self._active.get(seat_no)
        is_new = not current or str(current.get("state")) != state.value
        if is_new:
            digest = hashlib.sha1(
                f"showdown|seat={seat_no}|state={state.value}|first={frame_index}".encode("utf-8")
            ).hexdigest()[:16]
            current = {
                "occurrence_id": f"showdown:{digest}",
                "state": state.value,
                "first_frame_index": frame_index,
                "last_frame_index": frame_index,
                "stable_frames": 1,
            }
            self._active[seat_no] = current
        else:
            current["last_frame_index"] = frame_index
            current["stable_frames"] = int(current.get("stable_frames", 1)) + 1
        return {**current, "is_new_occurrence": bool(is_new)}


__all__ = [
    "OverlayVisualFeatures",
    "ShowdownOccurrenceTracker",
    "ShowdownOverlayDetector",
    "ShowdownOverlayReading",
    "ShowdownOverlayState",
    "normalize_displayed_hand_class",
]

"""Deterministic local template matching for PokerDom's hidden-stack SITOUT overlay."""

from __future__ import annotations

from dataclasses import dataclass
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
            "api_calls": 0,
        }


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


__all__ = ["DEFAULT_SITOUT_REFERENCE_DIR", "SitoutMatch", "SitoutTemplateMatcher"]

"""Controlled writer for optional frame-parser debug artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2


def ensure_debug_dirs(debug_dir: str | Path) -> Path:
    """Create and return an explicitly requested debug output directory."""
    if not str(debug_dir).strip():
        raise ValueError("debug_dir must be an explicit non-empty path")

    path = Path(debug_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


class DebugWriter:
    """Write artifacts for a parser session when debug mode is enabled."""

    def __init__(self, output_dir: str | Path):
        if not str(output_dir).strip():
            raise ValueError("output_dir must be an explicit non-empty path")

        self.output_dir = Path(output_dir)
        self.image_hash: str | None = None
        self.session_dir: str | None = None
        self.crops_dir: str | None = None
        self.ocr_dir: str | None = None
        self._session_path: Path | None = None
        self._crops_path: Path | None = None
        self._ocr_path: Path | None = None

    def init_session(self, image_hash: str) -> None:
        """Create the directory structure for one explicitly started session."""
        safe_hash = self._artifact_name(image_hash)
        self.image_hash = safe_hash

        ensure_debug_dirs(self.output_dir)
        self._session_path = self.output_dir / safe_hash
        self._crops_path = self._session_path / "crops"
        self._ocr_path = self._session_path / "ocr"
        self._crops_path.mkdir(parents=True, exist_ok=True)
        self._ocr_path.mkdir(parents=True, exist_ok=True)

        self.session_dir = str(self._session_path)
        self.crops_dir = str(self._crops_path)
        self.ocr_dir = str(self._ocr_path)

    def save_crop(self, image: Any, name: str) -> str:
        """Save one ROI crop in the current session."""
        self._require_session()
        path = self._crops_path / f"{self._artifact_name(name)}.png"
        self._write_image(path, image)
        return str(path)

    def save_raw_ocr(self, text: str, name: str, confidence: float) -> str:
        """Save raw OCR text and its confidence for one ROI."""
        self._require_session()
        path = self._ocr_path / f"{self._artifact_name(name)}_raw.txt"
        path.write_text(
            f"confidence: {float(confidence):.4f}\n{text or ''}\n",
            encoding="utf-8",
        )
        return str(path)

    def save_debug_image(
        self,
        image: Any,
        rois: Sequence[Mapping[str, Any]],
    ) -> str:
        """Save a copy of the frame with ROI overlays."""
        self._require_session()
        annotated = image.copy()

        for roi in rois:
            x = int(roi.get("x", 0))
            y = int(roi.get("y", 0))
            width = int(roi.get("w", 0))
            height = int(roi.get("h", 0))
            color = tuple(int(value) for value in roi.get("color", (0, 255, 0)))
            label = str(roi.get("name", "roi"))

            cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
            cv2.putText(
                annotated,
                label,
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

        path = self.output_dir / f"{self.image_hash}_debug.png"
        self._write_image(path, annotated)
        return str(path)

    def save_result_json(self, result: Mapping[str, Any]) -> str:
        """Save the parser result for the current session."""
        self._require_session()
        path = self.output_dir / f"{self.image_hash}_result.json"
        with path.open("w", encoding="utf-8") as output:
            json.dump(result, output, indent=2, ensure_ascii=False, default=str)
        return str(path)

    def _require_session(self) -> None:
        if (
            self.image_hash is None
            or self._session_path is None
            or self._crops_path is None
            or self._ocr_path is None
        ):
            raise RuntimeError("init_session() must be called before writing debug artifacts")

    @staticmethod
    def _artifact_name(value: str) -> str:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
        if not safe_name:
            raise ValueError("artifact name must contain at least one safe character")
        return safe_name

    @staticmethod
    def _write_image(path: Path, image: Any) -> None:
        if image is None or not cv2.imwrite(str(path), image):
            raise OSError(f"failed to write debug image: {path}")

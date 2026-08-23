"""Production temporal scanner for PokerDom seat nameplate overlays.

Every source frame receives only a cheap color/glyph-state check.  OCR runs
when a continuous overlay occurrence is finalized and on its immediate clean
identity/stack neighbours.  The scanner reads the union of the configured
``nick`` and ``stack`` rectangles; it has no smoke, hand, player, frame, or
amount constants.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
import hashlib
import re
import time
from typing import Any, Mapping

import cv2
import numpy as np

from app.poker.seat_timeline_evidence import (
    SeatTimelineEvidence,
    SeatTimelineFrameObservation,
    SeatTimelineVisualState,
    TemporalSeatTimeline,
    VOLUNTARY_SEAT_ACTIONS,
)
from app.roi.manual_table_roi import load_manual_table_roi


@dataclass(frozen=True)
class ActionRecognition:
    action: str | None
    normalized_label: str | None
    raw_text: str
    confidence: float
    method: str
    best_score: float
    margin: float
    excluded_from_voluntary_stream: bool = False

    def public(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SeatGeometry:
    seat: int
    union: tuple[int, int, int, int]
    nick_rel: tuple[int, int, int, int]
    stack_rel: tuple[int, int, int, int]


@dataclass(frozen=True)
class SeatVisualAnalysis:
    state: SeatTimelineVisualState
    confidence: float
    ink_count: int
    nick_white_count: int
    stack_yellow_count: int
    action_color_count: int
    text_bbox: tuple[int, int, int, int] | None


_VOLUNTARY_LEXEMES: dict[str, tuple[str, ...]] = {
    "CALL": ("УРАВНИВАЕТ", "YPABHMBAET", "URAVNIVAET", "CALL"),
    "CHECK": ("ЧЕК", "4EK", "CHEK", "CHECK"),
    "RAISE": ("ПОВЫШАЕТ", "NOBBILUAET", "NOBЫШАЕТ", "POVYSHAET", "RAISE"),
    "BET": ("СТАВИТ", "CTABUT", "STAVIT", "BET"),
    "ALL_IN": ("ВАБАНК", "BABAHK", "VABANK", "ALLIN"),
}

_DIAGNOSTIC_LEXEMES: dict[str, tuple[str, ...]] = {
    "FOLD": ("FOLD", "СБРОС", "СБРАСЫВАЕТ"),
    "ANTE": ("АНТЕ", "AHTE", "ANTE"),
    "SMALL_BLIND": ("МБ", "MB", "SMALLBLIND"),
    "BIG_BLIND": ("ББ", "BB", "BIGBLIND"),
    "SHOWS": ("ПОКАЗЫВАЕТ", "NOKA3ЫBAET", "SHOWS"),
    "WINS": ("ВЫИГРЫВАЕТ", "BЫUГPЫBAET", "WINS"),
    "TIME": ("ВРЕМЯ", "BPEMЯ", "TIME"),
}


def _normalize_glyph_text(value: Any) -> str:
    text = str(value or "").strip().upper().replace("Ё", "Е")
    text = text.replace("Ь", "B").replace("Ъ", "B")
    return re.sub(r"[^A-ZА-Я0-9]", "", text)


def _best_vocabulary_match(
    normalized: str,
    vocabulary: Mapping[str, tuple[str, ...]],
) -> tuple[str | None, float, float]:
    scores: list[tuple[float, str]] = []
    for label, lexemes in vocabulary.items():
        score = max(
            (
                SequenceMatcher(
                    a=normalized,
                    b=_normalize_glyph_text(lexeme),
                ).ratio()
                for lexeme in lexemes
                if _normalize_glyph_text(lexeme)
            ),
            default=0.0,
        )
        scores.append((float(score), label))
    scores.sort(reverse=True)
    if not scores:
        return None, 0.0, 0.0
    best_score, best_label = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else 0.0
    return best_label, best_score, float(best_score - runner_up)


def normalize_pokerdom_action_ocr(
    text: Any,
    *,
    ocr_confidence: float = 1.0,
) -> ActionRecognition:
    """Normalize only the generic PokerDom vocabulary; FOLD stays diagnostic."""

    raw = str(text or "").strip()
    normalized = _normalize_glyph_text(raw)
    if not normalized:
        return ActionRecognition(None, None, raw, 0.0, "empty", 0.0, 0.0)

    voluntary, voluntary_score, voluntary_margin = _best_vocabulary_match(
        normalized, _VOLUNTARY_LEXEMES
    )
    excluded, excluded_score, excluded_margin = _best_vocabulary_match(
        normalized, _DIAGNOSTIC_LEXEMES
    )
    short_exact = any(
        normalized == _normalize_glyph_text(lexeme)
        for lexemes in _VOLUNTARY_LEXEMES.values()
        for lexeme in lexemes
    )
    accepted = bool(
        voluntary
        and (
            short_exact
            or (
                voluntary_score >= 0.68
                and voluntary_margin >= 0.06
                and len(normalized) >= 3
            )
        )
        and voluntary_score >= excluded_score + 0.02
    )
    if accepted:
        confidence = max(
            0.0,
            min(
                1.0,
                0.65 * float(voluntary_score)
                + 0.20 * max(0.0, min(1.0, float(ocr_confidence)))
                + 0.15 * max(0.0, min(1.0, float(voluntary_margin) * 4.0)),
            ),
        )
        return ActionRecognition(
            voluntary,
            voluntary,
            raw,
            round(confidence, 4),
            "generic_pokerdom_vocabulary_ocr",
            round(voluntary_score, 4),
            round(voluntary_margin, 4),
        )

    if excluded and excluded_score >= 0.72 and excluded_margin >= 0.05:
        return ActionRecognition(
            None,
            excluded,
            raw,
            round(min(1.0, excluded_score), 4),
            "diagnostic_non_voluntary_vocabulary",
            round(excluded_score, 4),
            round(excluded_margin, 4),
            excluded_from_voluntary_stream=True,
        )
    return ActionRecognition(
        None,
        None,
        raw,
        0.0,
        "fail_closed_unknown",
        round(max(voluntary_score, excluded_score), 4),
        round(max(voluntary_margin, excluded_margin), 4),
    )


def _crop(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = rect
    return image[int(y1) : int(y2), int(x1) : int(x2)]


def _component_feature(mask: np.ndarray) -> tuple[tuple[int, int, int, int] | None, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, int, int, int]] = []
    kept = 0
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if area < 2 or height < 2 or width < 1:
            continue
        if width > mask.shape[1] * 0.8 and height < 4:
            continue
        boxes.append((x, y, x + width, y + height))
        kept += int(np.count_nonzero(labels == index))
    if not boxes:
        return None, 0
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ), kept


def analyze_seat_crop(crop: np.ndarray, geometry: SeatGeometry) -> SeatVisualAnalysis:
    if crop is None or crop.size == 0:
        return SeatVisualAnalysis(
            SeatTimelineVisualState.UNKNOWN, 0.0, 0, 0, 0, 0, None
        )
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hue, saturation, value = cv2.split(hsv)
    height, width = gray.shape
    nx1, ny1, nx2, ny2 = geometry.nick_rel
    sx1, sy1, sx2, sy2 = geometry.stack_rel
    nick_slice = np.s_[
        max(2, ny1 + 2) : max(3, ny2 - 2),
        max(3, nx1 + 3) : max(4, nx2 - 3),
    ]
    stack_slice = np.s_[
        max(2, sy1 + 1) : max(3, sy2 - 2),
        max(3, sx1 + 3) : max(4, sx2 - 3),
    ]
    white = (saturation < 70) & (value > 125)
    yellow = (
        (hue >= 12) & (hue <= 42) & (saturation > 45) & (value > 90)
    )
    saturated = (saturation > 45) & (value > 38)
    bright_neutral = (saturation <= 45) & (value > 100)
    nick_white = int(np.count_nonzero(white[nick_slice]))
    stack_yellow = int(np.count_nonzero(yellow[stack_slice]))

    pad_x = max(5, int(round(width * 0.04)))
    inner_y1 = max(4, int(round(height * 0.08)))
    inner_y2 = max(inner_y1 + 1, int(round(height * 0.82)))
    ink = (saturated | bright_neutral).astype(np.uint8) * 255
    ink[:inner_y1, :] = 0
    ink[inner_y2:, :] = 0
    ink[:, :pad_x] = 0
    ink[:, width - pad_x :] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    bbox, ink_count = _component_feature(ink)
    action_color_count = int(
        np.count_nonzero(saturated[inner_y1:inner_y2, pad_x : width - pad_x])
    )
    identity_score = min(
        1.0,
        (stack_yellow / 60.0) * 0.65 + (nick_white / 45.0) * 0.35,
    )
    action_score = min(
        1.0,
        (action_color_count / 65.0) * 0.7 + (ink_count / 120.0) * 0.3,
    )
    if stack_yellow >= 18 and (nick_white >= 8 or stack_yellow >= 35):
        state = SeatTimelineVisualState.IDENTITY_STACK
        confidence = max(0.55, identity_score)
    elif bbox is not None and ink_count >= 10 and action_color_count >= 6:
        x1, y1, x2, y2 = bbox
        if y2 - y1 <= max(36, int(height * 0.55)) and x2 - x1 >= 7:
            state = SeatTimelineVisualState.ACTION_OVERLAY
            confidence = max(0.5, action_score)
        else:
            state = SeatTimelineVisualState.AMBIGUOUS
            confidence = 0.35
    elif ink_count <= 5:
        state = SeatTimelineVisualState.UNKNOWN
        confidence = 0.4
    else:
        state = SeatTimelineVisualState.TEMPORARILY_OCCLUDED
        confidence = 0.35
    return SeatVisualAnalysis(
        state=state,
        confidence=round(float(confidence), 4),
        ink_count=int(ink_count),
        nick_white_count=nick_white,
        stack_yellow_count=stack_yellow,
        action_color_count=action_color_count,
        text_bbox=bbox,
    )


def _load_geometries(path: str | Path) -> dict[int, SeatGeometry]:
    config = load_manual_table_roi(path)
    out: dict[int, SeatGeometry] = {}
    seats = config.get("seats") if isinstance(config.get("seats"), Mapping) else {}
    for raw_seat, raw_slot in seats.items():
        try:
            seat = int(raw_seat)
        except (TypeError, ValueError):
            match = re.search(r"(\d+)$", str(raw_seat))
            if not match:
                continue
            seat = int(match.group(1))
        slot = dict(raw_slot or {})
        nick = slot.get("nick")
        stack = slot.get("stack")
        if not (
            isinstance(nick, tuple)
            and len(nick) == 4
            and isinstance(stack, tuple)
            and len(stack) == 4
        ):
            continue
        x1 = min(int(nick[0]), int(stack[0]))
        y1 = min(int(nick[1]), int(stack[1]))
        x2 = max(int(nick[2]), int(stack[2]))
        y2 = max(int(nick[3]), int(stack[3]))
        out[seat] = SeatGeometry(
            seat=seat,
            union=(x1, y1, x2, y2),
            nick_rel=(
                int(nick[0]) - x1,
                int(nick[1]) - y1,
                int(nick[2]) - x1,
                int(nick[3]) - y1,
            ),
            stack_rel=(
                int(stack[0]) - x1,
                int(stack[1]) - y1,
                int(stack[2]) - x1,
                int(stack[3]) - y1,
            ),
        )
    if not out:
        raise ValueError(f"No production nick+stack seat ROI pairs in {path}")
    return out


def _sanitize_identity(value: Any) -> str | None:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", str(value or "").strip())
    return cleaned if 3 <= len(cleaned) <= 28 and re.search(r"[A-Za-z]", cleaned) else None


def _sanitize_stack(value: Any) -> int | None:
    digits = "".join(re.findall(r"\d", str(value or "")))
    if not digits:
        return None
    parsed = int(digits)
    return parsed if 0 <= parsed <= 100_000_000 else None


def _write_image(path: Path, image: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError(f"Could not encode Seat Timeline crop: {path}")
    encoded.tofile(str(path))
    return str(path.resolve())


def _analysis_public(analysis: SeatVisualAnalysis) -> dict[str, Any]:
    payload = asdict(analysis)
    payload["state"] = analysis.state.value
    return payload


class SeatTimelineVideoExtractor:
    """One-pass cheap frame scanner with occurrence-triggered local OCR."""

    def __init__(
        self,
        ocr_engine: Any,
        *,
        roi_path: str | Path,
        output_dir: str | Path | None = None,
        max_overlay_gap_frames: int = 10,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.roi_path = Path(roi_path)
        self.output_dir = Path(output_dir).resolve() if output_dir else None
        self.max_overlay_gap_frames = max(0, int(max_overlay_gap_frames))
        self.geometries = _load_geometries(self.roi_path)
        self._ocr_calls = 0
        self._state_cache: dict[tuple[int, int], dict[str, Any]] = {}

    def _ocr_read(self, crop: np.ndarray, *, mode: str, entity: str, frame: int) -> Any:
        setter = getattr(self.ocr_engine, "set_profile_context", None)
        clearer = getattr(self.ocr_engine, "clear_profile_context", None)
        if callable(setter):
            setter(entity=entity, frame_index=int(frame))
        try:
            self._ocr_calls += 1
            return self.ocr_engine.read_text(crop, mode=mode)
        finally:
            if callable(clearer):
                clearer()

    def _recognize_action(
        self,
        crop: np.ndarray,
        *,
        seat: int,
        frame: int,
    ) -> ActionRecognition:
        readings: list[ActionRecognition] = []
        for scale in (1.0, 3.0):
            sample = (
                crop
                if scale == 1.0
                else cv2.resize(
                    crop,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                )
            )
            raw = self._ocr_read(
                sample,
                mode="text",
                entity=f"seat_timeline_action_s{seat}_x{scale:g}",
                frame=frame,
            )
            readings.append(
                normalize_pokerdom_action_ocr(
                    raw.text or raw.raw_text,
                    ocr_confidence=float(raw.confidence or 0.0),
                )
            )
        readings.sort(
            key=lambda item: (
                item.action is not None,
                item.confidence,
                item.best_score,
                item.margin,
            ),
            reverse=True,
        )
        return readings[0]

    def _ocr_identity_stack(
        self,
        crop: np.ndarray,
        *,
        geometry: SeatGeometry,
        frame: int,
    ) -> dict[str, Any]:
        key = (int(frame), int(geometry.seat))
        if key in self._state_cache:
            return dict(self._state_cache[key])
        analysis = analyze_seat_crop(crop, geometry)
        nick_crop = _crop(crop, geometry.nick_rel)
        stack_crop = _crop(crop, geometry.stack_rel)
        nick_raw = self._ocr_read(
            nick_crop,
            mode="text",
            entity=f"seat_timeline_identity_s{geometry.seat}",
            frame=frame,
        )
        stack_primary_raw = self._ocr_read(
            stack_crop,
            mode="numeric",
            entity=f"seat_timeline_stack_s{geometry.seat}",
            frame=frame,
        )
        scaled_stack = cv2.resize(
            stack_crop,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC,
        )
        stack_scaled_raw = self._ocr_read(
            scaled_stack,
            mode="numeric",
            entity=f"seat_timeline_stack_scaled_s{geometry.seat}",
            frame=frame,
        )
        identity = _sanitize_identity(nick_raw.text or nick_raw.raw_text)
        stack_primary = _sanitize_stack(
            stack_primary_raw.text or stack_primary_raw.raw_text
        )
        stack_scaled = _sanitize_stack(
            stack_scaled_raw.text or stack_scaled_raw.raw_text
        )
        consensus = bool(
            stack_primary is not None
            and stack_scaled is not None
            and stack_primary == stack_scaled
        )
        high_conf_single: int | None = None
        if stack_primary is not None and float(stack_primary_raw.confidence or 0.0) >= 0.55:
            high_conf_single = stack_primary
        elif stack_scaled is not None and float(stack_scaled_raw.confidence or 0.0) >= 0.55:
            high_conf_single = stack_scaled
        visual_identity = bool(
            analysis.nick_white_count >= 8 and analysis.stack_yellow_count >= 18
        )
        stack_value = stack_primary if consensus else high_conf_single
        result = {
            "identity_raw": nick_raw.raw_text or nick_raw.text or None,
            "identity": identity,
            "identity_confidence": round(float(nick_raw.confidence or 0.0), 4),
            "identity_trusted": bool(
                visual_identity
                and identity
                and float(nick_raw.confidence or 0.0) >= 0.45
            ),
            "stack_raw": stack_primary_raw.raw_text or stack_primary_raw.text or None,
            "stack_scaled_raw": stack_scaled_raw.raw_text or stack_scaled_raw.text or None,
            "stack": stack_value,
            "stack_confidence": round(
                max(
                    float(stack_primary_raw.confidence or 0.0),
                    float(stack_scaled_raw.confidence or 0.0),
                ),
                4,
            ),
            "stack_trusted": bool(visual_identity and stack_value is not None),
            "stack_trust_basis": (
                "two_preprocess_numeric_consensus"
                if consensus
                else "single_high_confidence_numeric"
                if high_conf_single is not None
                else None
            ),
            "visual_identity_confirmed": visual_identity,
            "visual_metrics": _analysis_public(analysis),
        }
        self._state_cache[key] = dict(result)
        return result

    def extract(
        self,
        video_path: str | Path,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        video = Path(video_path)
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open Seat Timeline video: {video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0.0 or total_frames <= 0:
            capture.release()
            raise RuntimeError("Seat Timeline video metadata is unavailable")
        start_frame = max(0, int(round(float(start_sec) * fps)))
        end_frame = (
            min(total_frames, int(round(float(end_sec) * fps)))
            if end_sec is not None
            else total_frames
        )
        if start_frame >= end_frame:
            capture.release()
            raise ValueError("Seat Timeline source range is empty")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        last_clean: dict[int, tuple[int, np.ndarray]] = {}
        active: dict[int, dict[str, Any]] = {}
        pending: dict[int, dict[str, Any]] = {}
        occurrences: list[dict[str, Any]] = []
        state_changes: list[dict[str, Any]] = []
        last_state: dict[int, SeatTimelineVisualState] = {}
        state_counts: Counter[str] = Counter()
        decoded_frames = 0
        seat_rois_analyzed = 0
        overlay_frames = 0

        def finalize_raw(seat: int, after: tuple[int, np.ndarray] | None) -> None:
            current = active.pop(int(seat), None)
            if current is None:
                return
            current["after"] = after
            current["duration_frames"] = (
                int(current["end_frame"]) - int(current["start_frame"]) + 1
            )
            occurrences.append(current)
            if after is None:
                pending[int(seat)] = current

        frame_index = start_frame - 1
        try:
            while frame_index + 1 < end_frame:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                decoded_frames += 1
                for seat, geometry in sorted(self.geometries.items()):
                    seat_crop = _crop(frame, geometry.union)
                    analysis = analyze_seat_crop(seat_crop, geometry)
                    seat_rois_analyzed += 1
                    state_counts[analysis.state.value] += 1
                    if last_state.get(seat) is not analysis.state:
                        state_changes.append(
                            {
                                "frame_index": int(frame_index),
                                "timestamp_sec": round(frame_index / fps, 6),
                                "seat": int(seat),
                                "state": analysis.state.value,
                                "previous_state": (
                                    last_state[seat].value if seat in last_state else None
                                ),
                                "confidence": float(analysis.confidence),
                            }
                        )
                        last_state[seat] = analysis.state

                    if analysis.state is SeatTimelineVisualState.IDENTITY_STACK:
                        clean = (int(frame_index), seat_crop.copy())
                        last_clean[seat] = clean
                        if seat in active:
                            finalize_raw(seat, clean)
                            pending.pop(seat, None)
                        elif seat in pending:
                            pending[seat]["after"] = clean
                            pending.pop(seat, None)
                        continue

                    if analysis.state is SeatTimelineVisualState.ACTION_OVERLAY:
                        overlay_frames += 1
                        current = active.get(seat)
                        score = int(analysis.action_color_count + analysis.ink_count)
                        if current is None:
                            if seat in pending:
                                pending.pop(seat, None)
                            active[seat] = {
                                "seat": int(seat),
                                "start_frame": int(frame_index),
                                "end_frame": int(frame_index),
                                "representative_frame": int(frame_index),
                                "representative_score": score,
                                "representative_crop": seat_crop.copy(),
                                "visual_confidence": float(analysis.confidence),
                                "visual_metrics": _analysis_public(analysis),
                                "overlay_frames": 1,
                                "gap_frames": 0,
                                "before": last_clean.get(seat),
                                "after": None,
                            }
                        else:
                            current["end_frame"] = int(frame_index)
                            current["overlay_frames"] += 1
                            current["gap_frames"] = 0
                            if score > int(current["representative_score"]):
                                current["representative_score"] = score
                                current["representative_frame"] = int(frame_index)
                                current["representative_crop"] = seat_crop.copy()
                                current["visual_confidence"] = float(analysis.confidence)
                                current["visual_metrics"] = _analysis_public(analysis)
                        continue

                    if seat in active:
                        active[seat]["gap_frames"] += 1
                        if int(active[seat]["gap_frames"]) > self.max_overlay_gap_frames:
                            finalize_raw(seat, None)
        finally:
            capture.release()
        for seat in sorted(list(active)):
            finalize_raw(seat, None)

        candidates: list[SeatTimelineEvidence] = []
        public_occurrences: list[dict[str, Any]] = []
        for index, occurrence in enumerate(occurrences, start=1):
            seat = int(occurrence["seat"])
            geometry = self.geometries[seat]
            rep_frame = int(occurrence["representative_frame"])
            rep_crop = occurrence["representative_crop"]
            recognition = self._recognize_action(
                rep_crop,
                seat=seat,
                frame=rep_frame,
            )
            before_pair = occurrence.get("before")
            after_pair = occurrence.get("after")
            before_state = (
                self._ocr_identity_stack(
                    before_pair[1],
                    geometry=geometry,
                    frame=int(before_pair[0]),
                )
                if before_pair is not None
                else {}
            )
            after_state = (
                self._ocr_identity_stack(
                    after_pair[1],
                    geometry=geometry,
                    frame=int(after_pair[0]),
                )
                if after_pair is not None
                else {}
            )
            occurrence_key = hashlib.sha256(
                (
                    f"{seat}:{recognition.action or recognition.normalized_label or 'UNKNOWN'}:"
                    f"{occurrence['start_frame']}:{occurrence['end_frame']}"
                ).encode("utf-8")
            ).hexdigest()[:20]
            crop_refs = {"before": None, "action": None, "after": None}
            if self.output_dir is not None:
                crop_root = self.output_dir / "crops"
                stem = f"seat_timeline_s{seat}_f{int(occurrence['start_frame']):08d}_{occurrence_key}"
                if before_pair is not None:
                    crop_refs["before"] = _write_image(
                        crop_root / f"{stem}_before.jpg", before_pair[1]
                    )
                crop_refs["action"] = _write_image(
                    crop_root / f"{stem}_action.jpg", rep_crop
                )
                if after_pair is not None:
                    crop_refs["after"] = _write_image(
                        crop_root / f"{stem}_after.jpg", after_pair[1]
                    )

            timeline = TemporalSeatTimeline(
                max_overlay_gap_frames=self.max_overlay_gap_frames
            )
            if before_pair is not None:
                timeline.observe(
                    SeatTimelineFrameObservation(
                        frame_index=int(before_pair[0]),
                        timestamp_sec=int(before_pair[0]) / fps,
                        seat=seat,
                        state=SeatTimelineVisualState.IDENTITY_STACK,
                        identity=before_state.get("identity"),
                        identity_trusted=bool(before_state.get("identity_trusted")),
                        stack=_sanitize_stack(before_state.get("stack")),
                        stack_trusted=bool(before_state.get("stack_trusted")),
                        crop_ref=crop_refs["before"],
                    )
                )
            timeline.observe(
                SeatTimelineFrameObservation(
                    frame_index=int(occurrence["start_frame"]),
                    timestamp_sec=int(occurrence["start_frame"]) / fps,
                    seat=seat,
                    state=SeatTimelineVisualState.ACTION_OVERLAY,
                    action=recognition.action,
                    raw_action=recognition.raw_text,
                    action_confidence=float(recognition.confidence),
                    visual_confidence=float(occurrence["visual_confidence"]),
                    crop_ref=crop_refs["action"],
                    recognition_evidence={
                        **recognition.public(),
                        "visual_metrics": occurrence["visual_metrics"],
                    },
                )
            )
            # Extend the occurrence identity without repeating OCR.
            if recognition.action is not None:
                timeline.observe(
                    SeatTimelineFrameObservation(
                        frame_index=int(occurrence["end_frame"]),
                        timestamp_sec=int(occurrence["end_frame"]) / fps,
                        seat=seat,
                        state=SeatTimelineVisualState.ACTION_OVERLAY,
                        action=recognition.action,
                        raw_action=recognition.raw_text,
                        action_confidence=float(recognition.confidence),
                        visual_confidence=float(occurrence["visual_confidence"]),
                        crop_ref=crop_refs["action"],
                        recognition_evidence=recognition.public(),
                    )
                )
            if after_pair is not None:
                timeline.observe(
                    SeatTimelineFrameObservation(
                        frame_index=int(after_pair[0]),
                        timestamp_sec=int(after_pair[0]) / fps,
                        seat=seat,
                        state=SeatTimelineVisualState.IDENTITY_STACK,
                        identity=after_state.get("identity"),
                        identity_trusted=bool(after_state.get("identity_trusted")),
                        stack=_sanitize_stack(after_state.get("stack")),
                        stack_trusted=bool(after_state.get("stack_trusted")),
                        crop_ref=crop_refs["after"],
                    )
                )
            occurrence_candidates = timeline.finish()
            if occurrence_candidates:
                candidate = occurrence_candidates[0]
                candidate.occurrence_id = f"seat-timeline:{occurrence_key}"
                candidate.overlay_frames = int(occurrence["overlay_frames"])
                candidates.append(candidate)
            public_occurrences.append(
                {
                    "occurrence_id": f"seat-timeline:{occurrence_key}",
                    "seat": seat,
                    "frame_start": int(occurrence["start_frame"]),
                    "frame_end": int(occurrence["end_frame"]),
                    "representative_frame": rep_frame,
                    "timestamp_sec": round(rep_frame / fps, 6),
                    "duration_frames": int(occurrence["duration_frames"]),
                    "overlay_frames": int(occurrence["overlay_frames"]),
                    "recognition": recognition.public(),
                    "before": before_state,
                    "after": after_state,
                    "crop_refs": crop_refs,
                }
            )

        elapsed = time.perf_counter() - started
        action_counts = Counter(
            candidate.action for candidate in candidates if candidate.action
        )
        return {
            "schema_version": "seat-timeline-extraction.v1",
            "source": {
                "video_path": str(video.resolve()),
                "video_size_bytes": int(video.stat().st_size),
                "fps": fps,
                "frame_count": total_frames,
                "width": width,
                "height": height,
                "range_frames": [start_frame, end_frame],
                "roi_path": str(self.roi_path.resolve()),
            },
            "visual_occurrences": public_occurrences,
            "candidates": [candidate.public() for candidate in candidates],
            "state_changes": state_changes,
            "metrics": {
                "frames_decoded": decoded_frames,
                "frames_refined": len(occurrences),
                "seat_rois_analyzed": seat_rois_analyzed,
                "overlay_frames": overlay_frames,
                "visual_occurrences": len(occurrences),
                "voluntary_visual_events": len(candidates),
                "by_action": {
                    action: int(action_counts.get(action, 0))
                    for action in sorted(VOLUNTARY_SEAT_ACTIONS)
                },
                "state_counts": dict(sorted(state_counts.items())),
                "state_changes": len(state_changes),
                "ocr_calls": int(self._ocr_calls),
                "detection_time_sec": round(elapsed, 6),
            },
        }


__all__ = [
    "ActionRecognition",
    "SeatGeometry",
    "SeatTimelineVideoExtractor",
    "SeatVisualAnalysis",
    "analyze_seat_crop",
    "normalize_pokerdom_action_ocr",
]

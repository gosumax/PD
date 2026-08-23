"""Deterministic PokerDom card-asset matching and temporal card evidence.

Cards are read from pixels only. The matcher exposes its best and second-best
scores; :class:`VisualCardState` promotes a logical card only after bounded
temporal agreement. Deck legality is intentionally not used to select a card.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


RANKS = "A23456789TJQK"
SUITS = "cdhs"
ASSET_SOURCE = "visual_card_asset_match"
PRESENCE_SOURCE = "visual_board_card_presence"
UNKNOWN_CARD = "??"
DEFAULT_DECK_ASSETS = Path(
    "reference_assets/pokerdom_client/raw/commonTG/data/images/cards/deck/move"
)
BOARD_SLOT_NAMES = ("FLOP_1", "FLOP_2", "FLOP_3", "TURN", "RIVER")


@dataclass(frozen=True)
class CardMatch:
    card: str
    confidence: float
    source: str = ASSET_SOURCE
    second_best_margin: float = 1.0
    rank_score: float = 1.0
    rank_margin: float = 1.0
    suit_score: float = 1.0
    suit_margin: float = 1.0
    authoritative: bool = True
    method: str = "pokerdom_asset_rank_plus_asset_palette_suit"
    rejection_reason: Optional[str] = None
    best_alternative: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def split_card_pair(crop: np.ndarray, count: int) -> List[np.ndarray]:
    """Split a manually selected parent ROI into fixed equal-width slots."""
    if crop is None or crop.size == 0 or count <= 0:
        return []
    width = crop.shape[1]
    return [
        crop[:, round(i * width / count):round((i + 1) * width / count)]
        for i in range(count)
    ]


def split_shown_card_pair(crop: np.ndarray) -> List[np.ndarray]:
    """Split overlapping PokerDom shown cards inside a padded seat ROI.

    Shown cards overlap by roughly a quarter of a card and their manual parent
    ROI also includes a right-side all-in/result badge.  Equal-width splitting
    therefore cuts the second rank glyph in half.  Locate the two upper rank
    glyphs, derive their face starts, and return two bounded overlapping crops.
    The routine only establishes geometry; rank/suit truth still comes from
    the asset matcher.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return []
    height, width = crop.shape[:2]
    if height < 20 or width < 40:
        return split_card_pair(crop, 2)
    top = crop[:max(12, round(height * 0.62)), :, :3]
    blue, green, red = cv2.split(top)
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    maximum = np.maximum(np.maximum(blue, green), red)
    minimum = np.minimum(np.minimum(blue, green), red)
    # Losing cards and cards under the result overlay are intentionally dimmed
    # by the client; their neutral rank glyphs remain separable but often fall
    # below 170 luminance.
    white = ((gray > 125) & ((maximum - minimum) < 85)).astype(np.uint8)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    components: List[Tuple[int, int, int, int, int]] = []
    for idx in range(1, count):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        component_width = int(stats[idx, cv2.CC_STAT_WIDTH])
        component_height = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if (
            y <= round(height * 0.22)
            and component_height >= max(12, round(height * 0.28))
            and area >= 18
            and component_width <= round(width * 0.25)
        ):
            components.append((x, y, component_width, component_height, area))
    components.sort()
    groups: List[List[Tuple[int, int, int, int, int]]] = []
    for component in components:
        if not groups:
            groups.append([component])
            continue
        previous = groups[-1][-1]
        previous_right = previous[0] + previous[2]
        close = component[0] - previous_right <= max(4, round(height * 0.07))
        aligned = abs(component[1] - previous[1]) <= max(4, round(height * 0.08))
        if close and aligned:
            groups[-1].append(component)
        else:
            groups.append([component])
    if len(groups) < 2:
        return split_card_pair(crop, 2)
    # Badges can contain large white text.  The two actual card ranks are the
    # leftmost upper glyph groups with card-like height.
    groups = groups[:2]
    glyph_x = [min(component[0] for component in group) for group in groups]
    glyph_height = [max(component[3] for component in group) for group in groups]
    starts = [
        max(0, int(x - max(3, round(glyph_h * 0.16))))
        for x, glyph_h in zip(glyph_x, glyph_height)
    ]
    separation = starts[1] - starts[0]
    if separation < max(18, round(width * 0.18)):
        return split_card_pair(crop, 2)
    face_width = max(round(separation * 1.35), round(height * 0.68))
    return [
        crop[:, start:min(width, start + face_width)]
        for start in starts
    ]


def crop_signature(crop: np.ndarray) -> bytes:
    if crop is None or crop.size == 0:
        return b""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).tobytes()


@dataclass(frozen=True)
class _GlyphTemplate:
    mask: np.ndarray
    components: int
    holes: int
    aspect: float


class PokerDomCardMatcher:
    """Read rank glyphs and suit-colored card faces from local client assets.

    Client sprites contain one-pixel atlas separator lines. Treating the raw
    alpha cell as the glyph made those lines dominate every old template.
    Templates are cleaned and topology-normalized before matching.
    """

    def __init__(
        self,
        asset_dir: str | Path = DEFAULT_DECK_ASSETS,
        threshold: float = 0.50,
        margin_threshold: float = 0.025,
        suit_threshold: float = 0.50,
        suit_margin_threshold: float = 0.12,
    ):
        self.asset_dir = Path(asset_dir)
        self.threshold = float(threshold)
        self.margin_threshold = float(margin_threshold)
        self.suit_threshold = float(suit_threshold)
        self.suit_margin_threshold = float(suit_margin_threshold)
        self._rank_templates = self._load_rank_templates()
        self._suit_hues = self._load_suit_palette()

    @staticmethod
    def _opaque_cells(
        image: np.ndarray, rows: int, cols: int
    ) -> Iterable[Tuple[int, int, np.ndarray]]:
        h, w = image.shape[:2]
        for row in range(rows):
            for col in range(cols):
                y1, y2 = round(row * h / rows), round((row + 1) * h / rows)
                x1, x2 = round(col * w / cols), round((col + 1) * w / cols)
                cell = image[y1:y2, x1:x2]
                if cell.size:
                    yield row, col, cell

    @staticmethod
    def _clean_atlas_mask(cell: np.ndarray) -> np.ndarray:
        if cell.ndim == 3 and cell.shape[2] == 4:
            mask = (cell[:, :, 3] > 24).astype(np.uint8)
        else:
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
            mask = (gray > 24).astype(np.uint8)
        for row in range(mask.shape[0]):
            if float(np.mean(mask[row] > 0)) > 0.90:
                mask[row] = 0
        for col in range(mask.shape[1]):
            if float(np.mean(mask[:, col] > 0)) > 0.90:
                mask[:, col] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        out = np.zeros_like(mask)
        if count <= 1:
            return out
        largest = max(int(stats[idx, cv2.CC_STAT_AREA]) for idx in range(1, count))
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= max(2, round(largest * 0.06)):
                out[labels == idx] = 255
        return out

    @staticmethod
    def _glyph_features(mask: np.ndarray) -> Tuple[int, int, float]:
        binary = (mask > 0).astype(np.uint8)
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        components = 0
        if count > 1:
            largest = max(int(stats[idx, cv2.CC_STAT_AREA]) for idx in range(1, count))
            components = sum(
                int(stats[idx, cv2.CC_STAT_AREA]) >= max(2, round(largest * 0.06))
                for idx in range(1, count)
            )
        _contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        holes = 0 if hierarchy is None else sum(1 for row in hierarchy[0] if row[3] >= 0)
        ys, xs = np.where(binary)
        aspect = (
            float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)
            if len(xs)
            else 0.0
        )
        return int(components), int(holes), float(aspect)

    @classmethod
    def _normalize_glyph(cls, mask: np.ndarray) -> _GlyphTemplate:
        features = cls._glyph_features(mask)
        ys, xs = np.where(mask > 0)
        canvas = np.zeros((48, 48), np.uint8)
        if not len(xs):
            return _GlyphTemplate(canvas, *features)
        glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        height, width = glyph.shape[:2]
        scale = min(40.0 / max(1, width), 40.0 / max(1, height))
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        resized = cv2.resize(glyph, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        x1 = (48 - new_width) // 2
        y1 = (48 - new_height) // 2
        canvas[y1:y1 + new_height, x1:x1 + new_width] = resized
        return _GlyphTemplate(canvas, *features)

    def _load_rank_templates(self) -> Dict[str, List[_GlyphTemplate]]:
        image = cv2.imread(str(self.asset_dir / "kind_4normal.png"), cv2.IMREAD_UNCHANGED)
        if image is None:
            return {}
        out: Dict[str, List[_GlyphTemplate]] = {rank: [] for rank in RANKS}
        for _row, col, cell in self._opaque_cells(image, 9, 13):
            normalized = self._normalize_glyph(self._clean_atlas_mask(cell))
            if np.count_nonzero(normalized.mask):
                out[RANKS[col]].append(normalized)
        return out

    def _load_suit_palette(self) -> Dict[str, float]:
        """Load PokerDom c/d/h hue anchors from the asset's color rows."""
        image = cv2.imread(str(self.asset_dir / "kind_4normal.png"), cv2.IMREAD_UNCHANGED)
        if image is None:
            return {"c": 60.0, "d": 105.0, "h": 0.0}
        out: Dict[str, float] = {}
        for row, suit in enumerate(("c", "d", "h")):
            y1, y2 = round(row * image.shape[0] / 9), round((row + 1) * image.shape[0] / 9)
            band = image[y1:y2]
            bgr = band[:, :, :3]
            alpha = band[:, :, 3] > 24 if band.shape[2] == 4 else np.ones(band.shape[:2], bool)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            colored = alpha & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 35)
            if np.any(colored):
                out[suit] = float(np.median(hsv[:, :, 0][colored]))
        return out or {"c": 60.0, "d": 105.0, "h": 0.0}

    @staticmethod
    def _candidate_rank_glyph(
        card_crop: np.ndarray,
        *,
        height_fraction: float = 0.40,
        luminance_threshold: int = 170,
    ) -> Optional[_GlyphTemplate]:
        height, width = card_crop.shape[:2]
        roi = card_crop[
            2:max(10, round(height * float(height_fraction))),
            2:max(12, round(width * 0.62)),
        ]
        if roi.size == 0 or roi.ndim != 3:
            return None
        blue, green, red = cv2.split(roi[:, :, :3])
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        maximum = np.maximum(np.maximum(blue, green), red)
        minimum = np.minimum(np.minimum(blue, green), red)
        white = (
            (gray > int(luminance_threshold)) & ((maximum - minimum) < 85)
        ).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
        selected = np.zeros_like(white)
        for idx in range(1, count):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            component_height = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if (
                # Seat-card ROIs can start exactly on the clipped top edge of
                # a rank glyph.  Height/area/x constraints are sufficient;
                # rejecting y=0 loses otherwise clear showdown evidence.
                component_height >= round(roi.shape[0] * 0.45)
                and y <= round(roi.shape[0] * 0.40)
                and x < round(roi.shape[1] * 0.65)
                and int(stats[idx, cv2.CC_STAT_WIDTH]) <= round(roi.shape[1] * 0.75)
                and area >= 20
            ):
                selected[labels == idx] = 255
        if not np.count_nonzero(selected):
            return None
        return PokerDomCardMatcher._normalize_glyph(selected)

    @staticmethod
    def _mask_score(candidate: _GlyphTemplate, template: _GlyphTemplate) -> float:
        best = -1.0
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                shifted = np.roll(np.roll(template.mask, dx, axis=1), dy, axis=0)
                candidate_on = candidate.mask > 0
                shifted_on = shifted > 0
                intersection = int(np.count_nonzero(candidate_on & shifted_on))
                union = int(np.count_nonzero(candidate_on | shifted_on))
                iou = float(intersection) / float(max(1, union))
                corr = max(
                    0.0,
                    float(cv2.matchTemplate(candidate.mask, shifted, cv2.TM_CCOEFF_NORMED)[0, 0]),
                )
                best = max(best, 0.65 * iou + 0.35 * corr)
        component_penalty = 0.18 * abs(candidate.components - template.components)
        hole_penalty = 0.14 * abs(candidate.holes - template.holes)
        aspect_penalty = min(
            0.12,
            0.12 * abs(candidate.aspect - template.aspect) / max(0.25, candidate.aspect, template.aspect),
        )
        return float(best - component_penalty - hole_penalty - aspect_penalty)

    def _rank_scores(self, card_crop: np.ndarray) -> List[Tuple[str, float]]:
        # Board faces and large shown-card faces use different rank scale.
        # Evaluate both bounded upper-left windows and let asset similarity,
        # not a source-specific hard-coded rank, select the better geometry.
        candidates = [
            candidate
            for candidate in (
                self._candidate_rank_glyph(
                    card_crop,
                    height_fraction=0.40,
                    luminance_threshold=170,
                ),
                self._candidate_rank_glyph(
                    card_crop,
                    height_fraction=0.62,
                    luminance_threshold=125,
                ),
            )
            if candidate is not None
        ]
        if not candidates:
            return []
        scores = [
            (
                rank,
                max(
                    self._mask_score(candidate, template)
                    for candidate in candidates
                    for template in templates
                ),
            )
            for rank, templates in self._rank_templates.items()
            if templates
        ]
        return sorted(scores, key=lambda row: (-row[1], row[0]))

    @staticmethod
    def _hue_distance(left: float, right: float) -> float:
        direct = abs(float(left) - float(right))
        return min(direct, 180.0 - direct)

    def _suit_scores(self, card_crop: np.ndarray) -> List[Tuple[str, float]]:
        if card_crop is None or card_crop.size == 0 or card_crop.ndim != 3:
            return []
        height, width = card_crop.shape[:2]
        roi = card_crop[5:max(10, round(height * 0.82)), 4:max(12, round(width * 0.88))]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2GRAY)
        valid = (hsv[:, :, 2] > 35) & (gray < 230)
        if not np.any(valid):
            return []
        saturated = valid & (hsv[:, :, 1] > 45)
        saturated_ratio = float(np.mean(saturated[valid]))
        median_saturation = float(np.median(hsv[:, :, 1][valid]))
        median_hue = float(np.median(hsv[:, :, 0][saturated])) if np.any(saturated) else 0.0
        scores: Dict[str, float] = {
            "s": max(0.0, min(1.0, 1.15 - saturated_ratio * 1.40 - median_saturation / 500.0))
        }
        chroma = min(1.0, max(saturated_ratio * 1.60, median_saturation / 100.0))
        defaults = {"c": 60.0, "d": 105.0, "h": 0.0}
        for suit in ("c", "d", "h"):
            target = float(self._suit_hues.get(suit, defaults[suit]))
            hue_score = max(0.0, 1.0 - self._hue_distance(median_hue, target) / 60.0)
            scores[suit] = hue_score * chroma
        return sorted(scores.items(), key=lambda row: (-row[1], row[0]))

    @staticmethod
    def _confidence(score: float, margin: float, threshold: float, margin_threshold: float) -> float:
        score_quality = max(0.0, min(1.0, (score - threshold + 0.30) / 0.45))
        margin_quality = max(0.0, min(1.0, margin / max(0.001, margin_threshold * 3.0)))
        return float(round(0.55 + 0.30 * score_quality + 0.15 * margin_quality, 4))

    def match(self, card_crop: np.ndarray) -> Optional[CardMatch]:
        if card_crop is None or card_crop.size == 0 or not self._rank_templates:
            return None
        rank_scores = self._rank_scores(card_crop)
        suit_scores = self._suit_scores(card_crop)
        if not rank_scores or not suit_scores:
            return None
        rank, rank_score = rank_scores[0]
        second_rank, second_rank_score = rank_scores[1] if len(rank_scores) > 1 else ("", -1.0)
        suit, suit_score = suit_scores[0]
        second_suit, second_suit_score = suit_scores[1] if len(suit_scores) > 1 else ("", -1.0)
        rank_margin = float(rank_score - second_rank_score)
        suit_margin = float(suit_score - second_suit_score)
        accepted = bool(
            rank_score >= self.threshold
            and rank_margin >= self.margin_threshold
            and suit_score >= self.suit_threshold
            and suit_margin >= self.suit_margin_threshold
        )
        confidence = min(
            self._confidence(rank_score, rank_margin, self.threshold, self.margin_threshold),
            self._confidence(suit_score, suit_margin, self.suit_threshold, self.suit_margin_threshold),
        )
        rejection_reasons = []
        if rank_score < self.threshold:
            rejection_reasons.append("rank_score_below_threshold")
        if rank_margin < self.margin_threshold:
            rejection_reasons.append("rank_margin_below_threshold")
        if suit_score < self.suit_threshold:
            rejection_reasons.append("suit_score_below_threshold")
        if suit_margin < self.suit_margin_threshold:
            rejection_reasons.append("suit_margin_below_threshold")
        return CardMatch(
            card=f"{rank}{suit}",
            confidence=round(confidence, 4),
            second_best_margin=round(min(rank_margin, suit_margin), 4),
            rank_score=round(float(rank_score), 4),
            rank_margin=round(rank_margin, 4),
            suit_score=round(float(suit_score), 4),
            suit_margin=round(suit_margin, 4),
            authoritative=accepted,
            rejection_reason="+".join(rejection_reasons) or None,
            best_alternative=f"{second_rank or rank}{second_suit or suit}",
        )


@dataclass
class VisualCardState:
    """Monotonic physical presence plus temporal visual card consensus."""

    matcher: Callable[[np.ndarray], Optional[CardMatch]]
    presence_confirm_frames: int = 2
    recognition_confirm_frames: int = 2
    flop_present: bool = False
    turn_present: bool = False
    river_present: bool = False
    flop: List[CardMatch] = field(default_factory=list)
    turn: Optional[CardMatch] = None
    river: Optional[CardMatch] = None
    shown: Dict[int, Tuple[CardMatch, CardMatch]] = field(default_factory=dict)
    signatures: Dict[str, bytes] = field(default_factory=dict)
    presence_signatures: Dict[str, bytes] = field(default_factory=dict)
    presence_cache: Dict[str, bool] = field(default_factory=dict)
    presence_hits: Dict[str, int] = field(default_factory=lambda: {"flop": 0, "turn": 0, "river": 0})
    presence_scores: Dict[str, List[float]] = field(default_factory=dict)
    presence_stats: Dict[str, int] = field(
        default_factory=lambda: {
            "roi_checks": 0,
            "detector_calls": 0,
            "cache_hits": 0,
            "exact_matcher_calls": 0,
            "exact_match_cache_hits": 0,
        }
    )
    transition_count: Dict[str, int] = field(default_factory=lambda: {"flop": 0, "turn": 0, "river": 0})
    match_cache: Dict[bytes, Optional[CardMatch]] = field(default_factory=dict)
    slot_votes: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    slot_ambiguous: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    slot_seen_observations: Dict[str, set[str]] = field(default_factory=dict)
    locked_slots: Dict[str, CardMatch] = field(default_factory=dict)
    shown_seats_seen: set[int] = field(default_factory=set)
    observation_ordinal: int = 0
    last_board_observations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_shown_observations: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)

    def reset(self) -> None:
        self.flop_present = False
        self.turn_present = False
        self.river_present = False
        self.flop.clear()
        self.turn = None
        self.river = None
        self.shown.clear()
        self.signatures.clear()
        self.presence_signatures.clear()
        self.presence_cache.clear()
        self.presence_scores.clear()
        self.presence_hits = {"flop": 0, "turn": 0, "river": 0}
        self.presence_stats = {
            "roi_checks": 0,
            "detector_calls": 0,
            "cache_hits": 0,
            "exact_matcher_calls": 0,
            "exact_match_cache_hits": 0,
        }
        self.transition_count = {"flop": 0, "turn": 0, "river": 0}
        self.match_cache.clear()
        self.slot_votes.clear()
        self.slot_ambiguous.clear()
        self.slot_seen_observations.clear()
        self.locked_slots.clear()
        self.shown_seats_seen.clear()
        self.observation_ordinal = 0
        self.last_board_observations.clear()
        self.last_shown_observations.clear()

    @staticmethod
    def _slot_presence(slot: np.ndarray) -> Tuple[bool, float]:
        if slot is None or slot.size == 0:
            return False, 0.0
        gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY) if slot.ndim == 3 else slot
        hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV) if slot.ndim == 3 else None
        # Result overlays dim losing black-suit cards into the 150-169 range;
        # retain contrast/edge and neutral-color gates so red table felt does
        # not become a false card.
        bright_ratio = float(np.mean(gray > 150))
        neutral_bright_ratio = (
            float(np.mean((gray > 150) & (hsv[:, :, 1] < 70))) if hsv is not None else bright_ratio
        )
        contrast = float(np.std(gray))
        edge_ratio = float(np.mean(cv2.Canny(gray, 60, 140) > 0))
        present = bool(
            bright_ratio >= 0.08
            and neutral_bright_ratio >= 0.07
            and contrast >= 40.0
            and edge_ratio >= 0.04
        )
        score = min(
            1.0,
            bright_ratio / 0.08,
            neutral_bright_ratio / 0.07,
            contrast / 40.0,
            edge_ratio / 0.04,
        )
        return present, round(float(score), 4)

    def _presence(self, key: str, crop: Optional[np.ndarray], count: int) -> bool:
        self.presence_stats["roi_checks"] += 1
        if crop is None or crop.size == 0:
            self.presence_scores[key] = []
            return False
        signature = crop_signature(crop)
        if self.presence_signatures.get(key) == signature:
            self.presence_stats["cache_hits"] += 1
            return bool(self.presence_cache.get(key, False))
        self.presence_signatures[key] = signature
        self.presence_stats["detector_calls"] += 1
        observations = [self._slot_presence(slot) for slot in split_card_pair(crop, count)]
        self.presence_scores[key] = [score for _present, score in observations]
        present = bool(len(observations) == count and all(value for value, _score in observations))
        self.presence_cache[key] = present
        return present

    def _confirm_presence(self, street: str, observed: bool, prerequisite: bool = True) -> None:
        attr = f"{street}_present"
        if getattr(self, attr):
            return
        self.presence_hits[street] = self.presence_hits.get(street, 0) + 1 if observed else 0
        # All-in runouts can reveal flop/turn/river together for the only two
        # sampled result frames.  Accumulate each physical slot's evidence in
        # parallel, but promote only in legal adjacency order.
        if prerequisite and self.presence_hits[street] >= max(1, int(self.presence_confirm_frames)):
            setattr(self, attr, True)
            self.transition_count[street] += 1

    def _observation_id(self, frame_index: Optional[int]) -> str:
        return f"frame:{int(frame_index)}" if frame_index is not None else f"observation:{self.observation_ordinal}"

    def _match_slot(self, key: str, slot: np.ndarray) -> Optional[CardMatch]:
        signature = hashlib.blake2b(
            key.encode("utf-8") + slot.tobytes(), digest_size=16
        ).digest()
        if signature in self.match_cache:
            self.presence_stats["exact_match_cache_hits"] += 1
            return self.match_cache[signature]
        self.presence_stats["exact_matcher_calls"] += 1
        match = self.matcher(slot)
        self.match_cache[signature] = match
        return match

    def _record_slot(self, key: str, slot: np.ndarray, *, frame_index: Optional[int]) -> Dict[str, Any]:
        # Recognition is intentionally bounded. Once two independent frames
        # have locked a slot, reuse that authoritative visual consensus rather
        # than re-running thousands of template comparisons for every later
        # board frame.
        match = self.locked_slots.get(key) or self._match_slot(key, slot)
        observation_id = self._observation_id(frame_index)
        row = {
            "slot": key,
            "frame_index": frame_index,
            "observation_id": observation_id,
            "match": match.as_dict() if match is not None else None,
        }
        if observation_id in self.slot_seen_observations.setdefault(key, set()):
            return row
        self.slot_seen_observations[key].add(observation_id)
        target = self.slot_votes if match is not None and match.authoritative else self.slot_ambiguous
        target.setdefault(key, []).append(row)
        if key not in self.locked_slots:
            votes = Counter(
                str(item["match"]["card"])
                for item in self.slot_votes.get(key, [])
                if isinstance(item.get("match"), dict)
            )
            ordered = votes.most_common()
            if ordered:
                best_card, support = ordered[0]
                second_support = ordered[1][1] if len(ordered) > 1 else 0
                representatives = [
                    CardMatch(**item["match"])
                    for item in self.slot_votes.get(key, [])
                    if item.get("match", {}).get("card") == best_card
                ]
                strongest = max(
                    representatives,
                    key=lambda value: (value.confidence, value.second_best_margin),
                )
                required_support = (
                    1
                    if strongest.confidence >= 0.90
                    and strongest.second_best_margin >= 0.20
                    else max(1, int(self.recognition_confirm_frames))
                )
                if support >= required_support and support > second_support:
                    self.locked_slots[key] = max(
                        representatives,
                        key=lambda value: (value.confidence, value.second_best_margin),
                    )
        if key not in self.locked_slots:
            # A slightly low absolute asset score can occur under PokerDom's
            # dimmed result overlay even when rank margin, suit evidence and
            # repeated independent frames all agree.  This bounded temporal
            # rescue is deliberately narrow; ambiguous margins and any suit
            # rejection remain UNKNOWN.
            ambiguous_votes = Counter(
                str(item["match"]["card"])
                for item in self.slot_ambiguous.get(key, [])
                if isinstance(item.get("match"), dict)
            )
            ambiguous_ordered = ambiguous_votes.most_common()
            if ambiguous_ordered:
                best_card, support = ambiguous_ordered[0]
                second_support = ambiguous_ordered[1][1] if len(ambiguous_ordered) > 1 else 0
                representatives = [
                    CardMatch(**item["match"])
                    for item in self.slot_ambiguous.get(key, [])
                    if isinstance(item.get("match"), dict)
                    and item["match"].get("card") == best_card
                ]
                strongest = max(
                    representatives,
                    key=lambda value: (value.confidence, value.second_best_margin),
                )
                reasons = set(str(strongest.rejection_reason or "").split("+")) - {""}
                two_frame_high_quality = bool(
                    support >= 2
                    and strongest.rank_score >= 0.45
                    and strongest.rank_margin >= 0.05
                    and strongest.confidence >= 0.86
                )
                three_frame_consensus = bool(
                    support >= 3
                    and strongest.rank_score >= 0.44
                    and strongest.rank_margin >= 0.04
                    and strongest.confidence >= 0.84
                )
                if (
                    support > second_support
                    and reasons == {"rank_score_below_threshold"}
                    and (two_frame_high_quality or three_frame_consensus)
                ):
                    payload = strongest.as_dict()
                    payload.update({
                        "authoritative": True,
                        "method": f"{strongest.method}+bounded_temporal_rescue",
                        "rejection_reason": None,
                    })
                    self.locked_slots[key] = CardMatch(**payload)
        return row

    def _refresh_board_compatibility(self) -> None:
        flop = [self.locked_slots.get(name) for name in BOARD_SLOT_NAMES[:3]]
        self.flop = [value for value in flop if value is not None] if all(flop) else []
        self.turn = self.locked_slots.get("TURN")
        self.river = self.locked_slots.get("RIVER")

    def observe_board(
        self,
        flop_crop: Optional[np.ndarray] = None,
        turn_crop: Optional[np.ndarray] = None,
        river_crop: Optional[np.ndarray] = None,
        *,
        frame_index: Optional[int] = None,
    ) -> None:
        self.observation_ordinal += 1
        flop_observed = self._presence("flop", flop_crop, 3)
        turn_observed = self._presence("turn", turn_crop, 1)
        river_observed = self._presence("river", river_crop, 1)
        self._confirm_presence("flop", flop_observed)
        self._confirm_presence("turn", turn_observed, prerequisite=self.flop_present)
        self._confirm_presence("river", river_observed, prerequisite=self.turn_present)
        current: Dict[str, Dict[str, Any]] = {}
        if (self.flop_present or flop_observed) and flop_crop is not None:
            for key, slot in zip(BOARD_SLOT_NAMES[:3], split_card_pair(flop_crop, 3)):
                current[key] = self._record_slot(key, slot, frame_index=frame_index)
        # Collect fixed-slot identity votes in parallel during an all-in
        # runout.  Physical street promotion above still enforces adjacency.
        if (self.turn_present or turn_observed) and turn_crop is not None:
            slots = split_card_pair(turn_crop, 1)
            if slots:
                current["TURN"] = self._record_slot("TURN", slots[0], frame_index=frame_index)
        if (self.river_present or river_observed) and river_crop is not None:
            slots = split_card_pair(river_crop, 1)
            if slots:
                current["RIVER"] = self._record_slot("RIVER", slots[0], frame_index=frame_index)
        self.last_board_observations = current
        self._refresh_board_compatibility()

    def observe_shown(
        self,
        seat_no: int,
        crop: Optional[np.ndarray],
        *,
        frame_index: Optional[int] = None,
    ) -> bool:
        self.observation_ordinal += 1
        if crop is None or crop.size == 0:
            self.last_shown_observations[int(seat_no)] = []
            return False
        current: List[Dict[str, Any]] = []
        for index, slot in enumerate(split_shown_card_pair(crop), start=1):
            key = f"SHOWN:{int(seat_no)}:{index}"
            current.append(self._record_slot(key, slot, frame_index=frame_index))
        self.last_shown_observations[int(seat_no)] = current
        first = self.locked_slots.get(f"SHOWN:{int(seat_no)}:1")
        second = self.locked_slots.get(f"SHOWN:{int(seat_no)}:2")
        if first is None or second is None:
            return False
        already_known = int(seat_no) in self.shown
        self.shown[int(seat_no)] = (first, second)
        self.shown_seats_seen.add(int(seat_no))
        return not already_known

    @property
    def street(self) -> str:
        return "river" if self.river_present else "turn" if self.turn_present else "flop" if self.flop_present else "preflop"

    def _presence_for_slot(self, key: str) -> bool:
        if key.startswith("FLOP"):
            return self.flop_present
        if key == "TURN":
            return self.turn_present
        if key == "RIVER":
            return self.river_present
        return bool(self.slot_votes.get(key) or self.slot_ambiguous.get(key))

    def slot_record(self, key: str) -> Dict[str, Any]:
        match = self.locked_slots.get(key)
        votes = list(self.slot_votes.get(key) or [])
        ambiguous = list(self.slot_ambiguous.get(key) or [])
        matching_votes = [
            row for row in votes if match is not None and row.get("match", {}).get("card") == match.card
        ]
        frames = sorted(
            {
                int(row["frame_index"])
                for row in matching_votes
                if row.get("frame_index") is not None
            }
        )
        candidates = Counter(
            str(row.get("match", {}).get("card"))
            for row in votes
            if isinstance(row.get("match"), dict)
        )
        best_pending = max(
            (row.get("match") for row in votes if isinstance(row.get("match"), dict)),
            key=lambda row: (
                float(row.get("confidence") or 0.0),
                float(row.get("second_best_margin") or 0.0),
            ),
            default=None,
        )
        best_ambiguous = max(
            (row.get("match") for row in ambiguous if isinstance(row.get("match"), dict)),
            key=lambda row: (
                float(row.get("confidence") or 0.0),
                float(row.get("second_best_margin") or 0.0),
            ),
            default=None,
        )
        return {
            "slot": key,
            "presence_state": "PRESENT" if self._presence_for_slot(key) else "ABSENT",
            "card": match.card if match is not None else UNKNOWN_CARD,
            "recognized_candidate": (
                match.card
                if match is not None
                else (best_pending or best_ambiguous or {}).get("card")
            ),
            "authoritative": bool(match is not None),
            "status": "AUTHORITATIVE" if match is not None else "UNKNOWN",
            "confidence": float(match.confidence) if match is not None else float((best_pending or best_ambiguous or {}).get("confidence") or 0.0),
            "second_best_margin": float(match.second_best_margin) if match is not None else float((best_pending or best_ambiguous or {}).get("second_best_margin") or 0.0),
            "temporal_support": int(len(matching_votes)),
            "source_frames": frames,
            "recognition_method": match.method if match is not None else str((best_pending or best_ambiguous or {}).get("method") or "pokerdom_asset_match_unresolved"),
            "source": ASSET_SOURCE,
            "candidate_votes": dict(sorted(candidates.items())),
            "ambiguous_observations": int(len(ambiguous)),
            "best_match": match.as_dict() if match is not None else (best_pending or best_ambiguous),
        }

    def board_slot_records(self) -> Dict[str, Dict[str, Any]]:
        return {key: self.slot_record(key) for key in BOARD_SLOT_NAMES}

    def shown_slot_records(self, seat_no: int) -> List[Dict[str, Any]]:
        return [
            self.slot_record(f"SHOWN:{int(seat_no)}:1"),
            self.slot_record(f"SHOWN:{int(seat_no)}:2"),
        ]

    @property
    def board(self) -> List[str]:
        records = self.board_slot_records()
        return [
            str(records[key]["card"])
            for key in BOARD_SLOT_NAMES
            if records[key]["authoritative"]
        ]

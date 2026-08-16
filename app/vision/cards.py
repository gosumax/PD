"""Deterministic PokerDom card-asset matching and per-hand visual card state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


RANKS = "A23456789TJQK"
SUITS = "cdhs"
ASSET_SOURCE = "visual_card_asset_match"
PRESENCE_SOURCE = "visual_board_card_presence"
DEFAULT_DECK_ASSETS = Path(
    "reference_assets/pokerdom_client/raw/commonTG/data/images/cards/deck/move"
)


@dataclass(frozen=True)
class CardMatch:
    card: str
    confidence: float
    source: str = ASSET_SOURCE


def split_card_pair(crop: np.ndarray, count: int) -> List[np.ndarray]:
    """Split a manually selected parent ROI into fixed equal-width card slots."""
    if crop is None or crop.size == 0 or count <= 0:
        return []
    width = crop.shape[1]
    return [crop[:, round(i * width / count):round((i + 1) * width / count)] for i in range(count)]


def crop_signature(crop: np.ndarray) -> bytes:
    if crop is None or crop.size == 0:
        return b""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).tobytes()


class PokerDomCardMatcher:
    """Match rank and suit corner glyphs against the shipped PokerDom sprites."""

    def __init__(self, asset_dir: str | Path = DEFAULT_DECK_ASSETS, threshold: float = 0.72):
        self.asset_dir = Path(asset_dir)
        self.threshold = float(threshold)
        self._rank_templates = self._load_rank_templates()
        self._suit_templates = self._load_suit_templates()

    @staticmethod
    def _opaque_cells(image: np.ndarray, rows: int, cols: int) -> Iterable[Tuple[int, int, np.ndarray]]:
        h, w = image.shape[:2]
        for row in range(rows):
            for col in range(cols):
                y1, y2 = round(row * h / rows), round((row + 1) * h / rows)
                x1, x2 = round(col * w / cols), round((col + 1) * w / cols)
                cell = image[y1:y2, x1:x2]
                if cell.size:
                    yield row, col, cell

    @staticmethod
    def _mask(cell: np.ndarray) -> np.ndarray:
        if cell.ndim == 3 and cell.shape[2] == 4:
            mask = cell[:, :, 3]
        else:
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
            mask = gray
        ys, xs = np.where(mask > 24)
        if not len(xs):
            return np.zeros((16, 16), np.uint8)
        glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return cv2.resize(glyph, (16, 20), interpolation=cv2.INTER_AREA)

    def _load_rank_templates(self) -> Dict[str, List[np.ndarray]]:
        image = cv2.imread(str(self.asset_dir / "kind_4normal.png"), cv2.IMREAD_UNCHANGED)
        if image is None:
            return {}
        out: Dict[str, List[np.ndarray]] = {rank: [] for rank in RANKS}
        for _row, col, cell in self._opaque_cells(image, 9, 13):
            out[RANKS[col]].append(self._mask(cell))
        return out

    def _load_suit_templates(self) -> Dict[str, List[np.ndarray]]:
        image = cv2.imread(str(self.asset_dir / "suit_4normal.png"), cv2.IMREAD_UNCHANGED)
        if image is None:
            return {}
        out: Dict[str, List[np.ndarray]] = {suit: [] for suit in SUITS}
        # The client sprite repeats clubs/diamonds/hearts/spades in color variants.
        for row, _col, cell in self._opaque_cells(image, 18, 1):
            out[SUITS[row % 4]].append(self._mask(cell))
        return out

    @staticmethod
    def _best_glyph_score(gray: np.ndarray, templates: Dict[str, List[np.ndarray]]) -> Tuple[str, float]:
        best_label, best_score = "", -1.0
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        for label, variants in templates.items():
            for template in variants:
                for candidate in (binary, cv2.bitwise_not(binary)):
                    resized = cv2.resize(candidate, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
                    score = float(cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)[0, 0])
                    if score > best_score:
                        best_label, best_score = label, score
        return best_label, best_score

    def match(self, card_crop: np.ndarray) -> Optional[CardMatch]:
        if card_crop is None or card_crop.size == 0 or not self._rank_templates or not self._suit_templates:
            return None
        gray = cv2.cvtColor(card_crop, cv2.COLOR_BGR2GRAY) if card_crop.ndim == 3 else card_crop
        # Rank and suit live in the upper-left corner of every face-up client card.
        corner = gray[: max(8, int(gray.shape[0] * .55)), : max(8, int(gray.shape[1] * .48))]
        mid = max(4, corner.shape[0] // 2)
        rank, rank_score = self._best_glyph_score(corner[:mid], self._rank_templates)
        suit, suit_score = self._best_glyph_score(corner[mid:], self._suit_templates)
        confidence = min(rank_score, suit_score)
        if not rank or not suit or confidence < self.threshold:
            return None
        return CardMatch(f"{rank}{suit}", round(confidence, 4))


@dataclass
class VisualCardState:
    """Monotonic board and duplicate-suppressed shown cards for one parser/table."""

    matcher: Callable[[np.ndarray], Optional[CardMatch]]
    presence_confirm_frames: int = 2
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
    presence_stats: Dict[str, int] = field(default_factory=lambda: {
        "roi_checks": 0,
        "detector_calls": 0,
        "cache_hits": 0,
        "exact_matcher_calls": 0,
    })
    transition_count: Dict[str, int] = field(default_factory=lambda: {"flop": 0, "turn": 0, "river": 0})

    def reset(self) -> None:
        self.flop_present = False; self.turn_present = False; self.river_present = False
        self.flop.clear(); self.turn = None; self.river = None
        self.shown.clear(); self.signatures.clear(); self.presence_signatures.clear()
        self.presence_cache.clear(); self.presence_scores.clear()
        self.presence_hits = {"flop": 0, "turn": 0, "river": 0}
        self.presence_stats = {"roi_checks": 0, "detector_calls": 0, "cache_hits": 0, "exact_matcher_calls": 0}
        self.transition_count = {"flop": 0, "turn": 0, "river": 0}

    def _matches(self, key: str, crop: Optional[np.ndarray], count: int) -> Optional[List[CardMatch]]:
        if crop is None or crop.size == 0:
            return None
        signature = crop_signature(crop)
        if self.signatures.get(key) == signature:
            return None
        self.signatures[key] = signature
        slots = split_card_pair(crop, count)
        if key.startswith("board_exact:"):
            self.presence_stats["exact_matcher_calls"] += len(slots)
        matches = [self.matcher(slot) for slot in slots]
        return [m for m in matches if m is not None] if all(m is not None for m in matches) else []

    @staticmethod
    def _slot_presence(slot: np.ndarray) -> Tuple[bool, float]:
        """Detect a large face-up card without reading its rank or suit."""
        if slot is None or slot.size == 0:
            return False, 0.0
        gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY) if slot.ndim == 3 else slot
        hsv = cv2.cvtColor(slot, cv2.COLOR_BGR2HSV) if slot.ndim == 3 else None
        bright_ratio = float(np.mean(gray > 170))
        neutral_bright_ratio = float(np.mean((gray > 150) & (hsv[:, :, 1] < 70))) if hsv is not None else bright_ratio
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
        if not prerequisite:
            self.presence_hits[street] = 0
            return
        self.presence_hits[street] = self.presence_hits.get(street, 0) + 1 if observed else 0
        if self.presence_hits[street] >= max(1, int(self.presence_confirm_frames)):
            setattr(self, attr, True)
            self.transition_count[street] += 1

    def observe_board(self, flop_crop=None, turn_crop=None, river_crop=None) -> None:
        flop_observed = self._presence("flop", flop_crop, 3)
        turn_observed = self._presence("turn", turn_crop, 1)
        river_observed = self._presence("river", river_crop, 1)
        self._confirm_presence("flop", flop_observed)
        self._confirm_presence("turn", turn_observed, prerequisite=self.flop_present)
        self._confirm_presence("river", river_observed, prerequisite=self.turn_present)

        # Exact identities are optional enrichment and never gate street state.
        if self.flop_present and not self.flop:
            found = self._matches("board_exact:flop", flop_crop, 3)
            if found and len(found) == 3 and len({m.card for m in found}) == 3:
                self.flop = found
        if self.turn_present and self.turn is None:
            found = self._matches("board_exact:turn", turn_crop, 1)
            if found and found[0].card not in {m.card for m in self.flop}:
                self.turn = found[0]
        if self.river_present and self.river is None:
            found = self._matches("board_exact:river", river_crop, 1)
            known = {m.card for m in self.flop} | ({self.turn.card} if self.turn else set())
            if found and found[0].card not in known:
                self.river = found[0]

    def observe_shown(self, seat_no: int, crop: Optional[np.ndarray]) -> bool:
        if seat_no in self.shown:
            return False
        found = self._matches(f"shown:{seat_no}", crop, 2)
        if found and len(found) == 2 and found[0].card != found[1].card:
            self.shown[int(seat_no)] = (found[0], found[1])
            return True
        return False

    @property
    def street(self) -> str:
        return "river" if self.river_present else "turn" if self.turn_present else "flop" if self.flop_present else "preflop"

    @property
    def board(self) -> List[str]:
        return [m.card for m in self.flop] + ([self.turn.card] if self.turn else []) + ([self.river.card] if self.river else [])

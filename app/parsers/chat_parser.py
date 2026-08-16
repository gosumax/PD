
"""Chat parser and normalization foundation for PokerDom chat-path.

This module provides:
- Snapshot normalization and line extraction from manual ROI `chat.chat_log`
- Template-based parsing for russian chat events with OCR-noise tolerance
- Structured canonical english event objects for future HH export layer
- Line-level dedup/change tracking support for read-on-change pipeline
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.models.hand_record import ChatEvent, HandAction, Street
from app.poker.forced_blinds import contamination_matches, is_valid_blind_value


_AMOUNT_PATTERN = r"(?P<amount>\d[\d\s.,]*)"
_CARD_TOKEN_RE = re.compile(r"(10|[2-9TJQKA])\s*([shdc♠♥♦♣])", re.IGNORECASE)
_LINE_SPLIT_HINT_RE = re.compile(r"\s+\|\s+")
_TIMESTAMP_ANCHOR_RE = re.compile(r"(?:\[\d{1,2}[:°В°]\d{2}\]|(?<!\d)\d{1,2}[:°В°]\d{2}\])", re.IGNORECASE)
_TIMESTAMP_LINE_START_RE = re.compile(r"^\s*\[?\d{1,2}[:°В°]\d{2}\]?\s*", re.IGNORECASE)
_LEADING_TIMESTAMP_PREFIX_RE = re.compile(r"^(?:\[?\d{1,2}[:°В°]\d{2}\]\s*[@©]?\s*)+", re.IGNORECASE)
_EVENT_BOUNDARY_RE = re.compile(
    r"(?<=[\]\,\)])\s+(?=(?:[#\[]?\d+\s*)?(?:[^\s,:;]{2,24}\s+)?"
    r"(?:став|cta|sta|crasu|ра[з3]да|razda|начина|nachin|ha[uyimn]|уравн|conac|copac|call|ypas|повыш|raise|nob|nop[bp]|"
    r"сбрас|fold|чек|check|[qgaper]ena|олл|all|выигр|bbik|win|показ|show|не\s+показ|рук|ruka|pyk|hand|ante|анте|блайнд|blind))",
    re.IGNORECASE,
)
_EVENT_ANCHOR_HINT_RE = re.compile(
    r"(?:став|cta|crasu|ante|блайнд|blind|уравн|call|ypas|повыш|raise|nop[bp]|сбрас|fold|чек|check|[qgaper]ena|олл|all|"
    r"выигр|win|показ|show|разда|начина|рук|ruka|hand|join|leave|вне\s+игр|back\s+in|time\s+bank)",
    re.IGNORECASE,
)

_LINE_CLASS_ACTION = "action_candidate"
_LINE_CLASS_STREET = "street_marker_candidate"
_LINE_CLASS_WINNER = "winner_or_return_candidate"
_LINE_CLASS_SYSTEM = "system_noise"
_LINE_CLASS_PLAYER_CHAT = "player_chat"
_LINE_CLASS_BOARD = "board_or_cards_candidate"
_LINE_CLASS_UNKNOWN = "unknown_noise"
_LINE_CLASSES = (
    _LINE_CLASS_ACTION,
    _LINE_CLASS_STREET,
    _LINE_CLASS_WINNER,
    _LINE_CLASS_SYSTEM,
    _LINE_CLASS_PLAYER_CHAT,
    _LINE_CLASS_BOARD,
    _LINE_CLASS_UNKNOWN,
)


def _line_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _safe_int(val: Any) -> Optional[int]:
    try:
        if val is None:
            return None
        return int(val)
    except Exception:
        return None


def _to_street(value: Optional[str]) -> Optional[Street]:
    if not value:
        return None
    v = str(value).strip().lower()
    if v == "preflop":
        return Street.PREFLOP
    if v == "flop":
        return Street.FLOP
    if v == "turn":
        return Street.TURN
    if v == "river":
        return Street.RIVER
    if v == "showdown":
        return Street.SHOWDOWN
    return None


@dataclass(frozen=True)
class PatternSpec:
    name: str
    event_type: str
    regex: re.Pattern[str]
    confidence: float
    canonical_action: str
    street: Optional[str] = None
    allow_unknown_nick: bool = False
    pot_type: Optional[str] = None
    status_flag: Optional[str] = None
    expects_amount: bool = False
    expects_nick: bool = False
    expects_cards: bool = False


class ChatParser:
    """Template-based parser for PokerDom chat snapshots."""

    # Token mapping is pure for the immutable vocabulary initialized below.
    # Sharing the exact raw-token result also covers short-lived shadow parsers.
    _token_similarity_cache: OrderedDict[str, Optional[str]] = OrderedDict()
    _token_similarity_profile_calls = 0
    _token_similarity_profile_hits = 0
    _token_similarity_profile_misses = 0
    _token_similarity_profile_total_ms = 0.0
    _token_similarity_profile_seen: set[str] = set()

    def __init__(self) -> None:
        self.enable_token_similarity_cache = os.getenv("ENABLE_TOKEN_SIMILARITY_CACHE", "1").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self.enable_chat_performance_profile = os.getenv("ENABLE_CHAT_PERF_PROFILE", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        try:
            self.token_similarity_cache_max_entries = max(
                1,
                int(os.getenv("TOKEN_SIMILARITY_CACHE_MAX_ENTRIES", "8192")),
            )
        except ValueError:
            self.token_similarity_cache_max_entries = 8192
        self.current_street: str = "preflop"
        self.current_hand_id: Optional[str] = None
        self._line_seen_counts: Dict[str, int] = {}
        self._line_last_seen_frame: Dict[str, int] = {}
        self._last_snapshot_lines: List[str] = []
        self._line_event_cache: Dict[str, Dict[str, Any]] = {}
        self._patterns: List[PatternSpec] = self._build_patterns()
        self._keyword_hints: Tuple[str, ...] = (
            "рук",
            "ruka",
            "став",
            "stav",
            "crasu",
            "блайнд",
            "blind",
            "ante",
            "уравн",
            "call",
            "ypas",
            "повыш",
            "raise",
            "nopp",
            "сбрас",
            "fold",
            "чек",
            "check",
            "gena",
            "выигр",
            "vyigr",
            "bbik",
            "показ",
            "show",
            "флоп",
            "flop",
            "терн",
            "turn",
            "ривер",
            "river",
            "стол",
            "table",
        )
        self._mojibake_map: Dict[str, str] = {
            "вЂ": "'",
            "вЂ™": "'",
            "вЂњ": '"',
            "вЂќ": '"',
            "вЂ”": "-",
            "вЂ“": "-",
            "Р‚": "",
            "Р°": "а",
            "Рµ": "е",
            "С‘": "ё",
            "СЂ": "р",
            "Сѓ": "у",
            "С…": "х",
            "СЃ": "с",
            "С‚": "т",
            "С‹": "ы",
        }
        self._confusable_latin_map = str.maketrans(
            {
                "а": "a",
                "в": "b",
                "с": "c",
                "е": "e",
                "н": "h",
                "к": "k",
                "м": "m",
                "о": "o",
                "р": "p",
                "т": "t",
                "у": "y",
                "х": "x",
                "л": "l",
                "д": "d",
                "г": "g",
                "з": "3",
                "и": "u",
                "й": "u",
                "п": "n",
                "я": "r",
                "ч": "4",
                "ш": "w",
                "щ": "w",
                "ж": "x",
                "б": "6",
                "ё": "e",
            }
        )
        self._nick_visual_map: Dict[str, str] = {
            "0": "o",
            "1": "l",
            "2": "z",
            "3": "e",
            "4": "a",
            "5": "s",
            "6": "b",
            "7": "t",
            "8": "b",
            "9": "g",
        }
        self._token_keyword_variants: Dict[str, Tuple[str, ...]] = {
            "ставит": ("ставит", "stavit", "ctabht", "ctabut", "ctabmt", "ctabit", "cta6it", "icraait"),
            "анте": (
                "анте",
                "ante",
                "aite",
                "ahte",
                "aire",
                "ane",
                "avte",
                "anre",
                "anret",
                "aute",
                "jante",
                "janze",
                "janre",
                "jantes",
                "antes",
                "antey",
                "javte",
            ),
            "малый": ("малый", "small", "maly", "manbl", "maibi", "manbili", "manbiii"),
            "большой": ("большой", "big", "bolsh", "gonb", "sonbw", "bonb", "6onb", "6onbwoii", "6onbuioii"),
            "блайнд": ("блайнд", "blind", "blain", "bnait", "bnaind", "6nait", "6naiing", "6naiina"),
            "сбрасывает": (
                "сбрасывает",
                "сбрасы",
                "fold",
                "sbras",
                "cbpac",
                "c6pac",
                "cepac",
                "cépac",
            ),
            "уравнивает": ("уравнивает", "уравн", "call", "conac", "copac", "copacere", "meypas", "meypash"),
            "повышает": (
                "повышает",
                "повыш",
                "raise",
                "nob",
                "nobiw",
                "noblw",
                "nosbiiaer",
                "nosbiwaet",
                "nosbiwaer",
                "nosbiwaert",
                "noebiwaet",
                "noebiwaer",
            ),
            "чек": ("чек", "check", "chek", "4ek"),
            "выигрывает": (
                "выигрывает",
                "выигр",
                "win",
                "vyigr",
                "bbik",
                "bukf",
                "bbikf",
                "bbikfp",
                "bbikfphibaet",
                "ebimrppibaet",
                "ebmrpeibaet",
                "eoirpeibaet",
                "eorpeibaet",
                "eburpbieaert",
                "eburpbieaet",
                "sbinrppipaer",
                "sbinrppisaet",
                "spinrppibaet",
                "spinrppisaet",
            ),
            "показывает": (
                "показывает",
                "показ",
                "show",
                "noka3",
                "nokasbivaert",
                "nokasbi",
                "nokaabigaer",
            ),
            "раздается": ("раздается", "раздаются", "razda", "deal"),
            "карты": ("карты", "karty", "cards", "kaptbl", "kaptor", "kaptoi"),
            "начинается": ("начинается", "nachina", "start"),
            "новая": ("новая", "novaya", "new"),
            "рука": ("рука", "ruka", "hand"),
            "присоединяется": ("присоединяется", "prisoed", "join"),
            "покидает": ("покидает", "pokida", "leave"),
            "вне": ("вне", "vne", "out"),
            "игры": ("игры", "igry", "igre", "igr", "game"),
            "снова": ("снова", "snova", "back"),
            "использует": ("использует", "ispolz", "uses"),
            "резерв": ("резерв", "reserv", "time"),
            "времени": ("времени", "vrem"),
            "олл-ин": ("оллин", "олл", "allin", "all"),
            "получает": ("получает", "poluch", "returned", "nonyyaer", "nonyyaet", "nonyuaer", "nonyuaet"),
            "обратно": ("обратно", "obrat", "return", "o6patho", "o6patno", "obpatho", "obpatno"),
            "неуравненную": (
                "неуравненную",
                "neuravn",
                "uncalled",
                "heypabhehhyto",
                "heypabhehhyio",
                "heypabhehhyt0",
            ),
            "ставку": ("ставку", "stavk"),
            "главного": ("главного", "glavn", "main", "fnabhoro", "tnashoro", "tnasnoro", "rnavhoro"),
            "побочного": ("побочного", "poboch", "side"),
            "банка": ("банка", "bank", "pot", "6ahka", "6anka", "bahka"),
            "комбинацией": ("комбинацией", "kombin", "with"),
            "флоп": ("флоп", "flop"),
            "терн": ("терн", "turn", "tern"),
            "ривер": ("ривер", "river"),
            "до": ("до", "to", "do", "ao", "a0"),
            "из": ("из", "from", "us", "u3"),
        }
        self._unmatched_hint_groups: Dict[str, Tuple[str, ...]] = {
            "street_showdown_result": (
                "флоп",
                "flop",
                "терн",
                "turn",
                "ривер",
                "river",
                "выигр",
                "win",
                "показ",
                "show",
                "банк",
                "pot",
            ),
            "join_leave_status": (
                "присоед",
                "join",
                "покида",
                "leave",
                "вне игр",
                "sit out",
                "снова в игр",
                "back in",
                "резерв времен",
                "time bank",
                "стол",
                "table",
            ),
            "action_or_forced": (
                "став",
                "stav",
                "блайнд",
                "blind",
                "ante",
                "уравн",
                "call",
                "повыш",
                "raise",
                "сбрас",
                "fold",
                "чек",
                "check",
                "олл",
                "all",
                "неуравн",
                "uncalled",
            ),
        }
        self._line_class_poker_semantic_re = re.compile(
            r"(?:"
            r"став|cta|stav|crasu|блайнд|blind|анте|ante|уравн|call|ypas|повыш|raise|nop[bp]|сбрас|fold|чек|check|[qgaper]ena\w*\s+[vuy4]e[xk]|"
            r"олл|all[-\s]?in|показ|show|не\s+показ|выигр|win|bbik|банк|pot|неуравн|uncalled|"
            r"флоп|flop|терн|turn|ривер|river|разда|pas|onon|tepu|pueep|рук|hand|"
            r"уров|level\s+up|blinds?\s*\d|ante\s*[:\-]?\s*\d"
            r")",
            re.IGNORECASE,
        )
        self._line_class_street_marker_re = re.compile(
            r"(?:\*{2,}\s*(?:flop|turn|river)\s*\*{2,}|разда\w+\s+(?:флоп|т[её]рн|ривер)|"
            r"pas[a-zа-я0-9]{0,8}\s+(?:onon|tep\w*|tepu\w*|pue\w*|riv\w*|флоп|терн|ривер))",
            re.IGNORECASE,
        )
        self._line_class_winner_or_return_re = re.compile(
            r"(?:выигр\w*|vyigr\w*|bbik\w*|win\w*|collected|s?bi[nm]rpp\w*|s?pi[nm]rpp\w*|"
            r"uncalled\s+bet\s+returned|неуравн\w+\s+(?:ставк\w+|bet)|получ\w+\s+(?:обрат\w+|bet)|"
            r"(?:из|from)\s+(?:главн\w+|main\s+pot|побоч\w+|side\s+pot)|банк\w*|pot\b)",
            re.IGNORECASE,
        )
        self._line_class_strong_winner_or_return_re = re.compile(
            r"(?:выигр\w*|vyigr\w*|bbik\w*|win\w*|collected|s?bi[nm]rpp\w*|s?pi[nm]rpp\w*|"
            r"uncalled\s+bet\s+returned|неуравн\w+\s+(?:ставк\w+|bet)|получ\w+\s+(?:обрат\w+|bet)|"
            r"(?:из|from)\s+(?:главн\w+|main\s+pot|побоч\w+|side\s+pot))",
            re.IGNORECASE,
        )
        self._line_class_uncalled_re = re.compile(
            r"(?:uncalled\s+bet\s+returned|неуравн\w+\s+(?:ставк\w+|bet)|получ\w+\s+(?:обрат\w+|bet))",
            re.IGNORECASE,
        )
        self._line_class_action_re = re.compile(
            r"(?:став|cta|stav|crasu|блайнд|blind|анте|ante|уравн|call|ypas|повыш|raise|nop[bp]|сбрас|fold|чек|check|[qgaper]ena\w*\s+[vuy4]e[xk]|"
            r"олл|all[-\s]?in|показ|show|не\s+показ|нов\w+\s+рук\w+|new\s+hand|"
            r"уров\w+\s+повыш\w*|level\s+up|blinds?\s*\d|ante\s*[:\-]?\s*\d)",
            re.IGNORECASE,
        )
        self._line_class_board_cards_re = re.compile(
            r"(?:board|борд|доск\w+|cards?\s+on\s+board|карты?\s+на\s+стол\w*|show\s+cards?)",
            re.IGNORECASE,
        )
        self._line_class_system_reconnect_re = re.compile(
            r"(?:reconnect\w*|connection\s+(?:lost|restored)|восстанавл\w+\s+связ\w*|"
            r"восстанов\w+\s+соедин\w*|переподключ\w*|соединен\w+\s+потер\w*|disconnected)",
            re.IGNORECASE,
        )
        self._line_class_system_waiting_re = re.compile(
            r"(?:please\s+wait|waiting|wait\s+for|ожида\w+|подожд\w+)",
            re.IGNORECASE,
        )
        self._line_class_system_seat_status_re = re.compile(
            r"(?:joins?\s+(?:the\s+)?table|join\w*\s+table|leaves?\s+(?:the\s+)?table|leave\w*\s+table|"
            r"sit\s*out|out\s+of\s+game|back\s+in|returned\s+to\s+game|time\s+bank|"
            r"присоед\w+|покида\w+|вне\s+игр\w*|снова\s+в\s+игр\w*|резерв\w+\s+времен\w*|место|seat\s+\d+)",
            re.IGNORECASE,
        )
        self._line_class_chat_hint_re = re.compile(
            r"(?:\bgg\b|\bgl\b|\bnh\b|лол|ахах|haha|nice\s+hand|good\s+luck|удач\w+|привет|hello|hi\b)",
            re.IGNORECASE,
        )

    def reset_temporal_state(self, clear_history: bool = False) -> None:
        """Reset temporal state used by dedup/change tracking."""
        self.current_street = "preflop"
        self.current_hand_id = None
        self._last_snapshot_lines = []
        self._line_event_cache = {}
        if clear_history:
            self._line_seen_counts = {}
            self._line_last_seen_frame = {}

    def export_temporal_state(self) -> Dict[str, Any]:
        """Export mutable parser state for safe what-if evaluations."""
        return {
            "current_street": str(self.current_street),
            "current_hand_id": self.current_hand_id,
            "line_seen_counts": dict(self._line_seen_counts),
            "line_last_seen_frame": dict(self._line_last_seen_frame),
            "last_snapshot_lines": list(self._last_snapshot_lines),
            "line_event_cache": dict(self._line_event_cache),
        }

    def restore_temporal_state(self, state: Optional[Dict[str, Any]]) -> None:
        """Restore mutable parser state previously returned by export_temporal_state."""
        if not isinstance(state, dict):
            return
        self.current_street = str(state.get("current_street") or "preflop")
        self.current_hand_id = state.get("current_hand_id")
        self._line_seen_counts = dict(state.get("line_seen_counts") or {})
        self._line_last_seen_frame = dict(state.get("line_last_seen_frame") or {})
        self._last_snapshot_lines = list(state.get("last_snapshot_lines") or [])
        self._line_event_cache = dict(state.get("line_event_cache") or {})

    def process_snapshot(
        self,
        raw_snapshot: str,
        *,
        frame_index: int,
        known_nicks_map: Optional[Dict[int, str]] = None,
    ) -> Dict[str, Any]:
        """Normalize snapshot, parse lines and return canonical event layer."""
        ts_total_start = time.perf_counter()
        known_nicks = self._prepare_known_nicks(known_nicks_map)

        ts_norm_start = time.perf_counter()
        raw_snapshot = self._normalize_snapshot_input(raw_snapshot or "")
        normalized_snapshot = self._normalize_snapshot_text(raw_snapshot)
        normalization_ms = (time.perf_counter() - ts_norm_start) * 1000.0

        ts_diff_start = time.perf_counter()
        line_rows = self._extract_lines(raw_snapshot, normalized_snapshot, known_nicks=known_nicks)
        normalized_lines = [row["normalized_line"] for row in line_rows]

        curr_set = set(normalized_lines)
        prev_set = set(self._last_snapshot_lines)
        disappeared_lines = [ln for ln in self._last_snapshot_lines if ln not in curr_set]
        line_diff_ms = (time.perf_counter() - ts_diff_start) * 1000.0

        new_lines: List[str] = []
        first_seen_lines: List[str] = []
        duplicate_lines: List[str] = []
        noise_lines: List[str] = []
        unmatched_lines: List[str] = []
        unmatched_details: List[Dict[str, str]] = []
        matched_lines: List[str] = []
        matched_events_new: List[Dict[str, Any]] = []
        all_events: List[Dict[str, Any]] = []
        line_classification: List[Dict[str, Any]] = []
        skipped_line_rows: List[Dict[str, Any]] = []
        line_classification_counts = self._init_line_classification_counter()
        duplicate_lines_skipped_count = 0

        matched_by_pattern: Dict[str, int] = {}
        nick_matched_known = 0
        nick_unresolved = 0
        amount_extracted = 0
        street_extracted = 0
        roster_event_count = 0
        win_event_count = 0
        unmatched_reason_counts: Dict[str, int] = {}
        line_event_cache_hits = 0
        pattern_matching_ms = 0.0

        matched_examples: List[Dict[str, str]] = []
        unmatched_examples: List[Dict[str, str]] = []
        normalized_examples: List[Dict[str, str]] = []
        unresolved_nick_examples: List[Dict[str, str]] = []
        bad_ocr_examples: List[Dict[str, str]] = []
        nick_match_examples: List[Dict[str, str]] = []
        unmatched_detailed_examples: List[Dict[str, str]] = []
        unmatched_rows: List[Dict[str, str]] = []
        forced_bet_context = self._init_forced_bet_parse_context()
        emitted_street_hint_keys: set[Tuple[str, str]] = set()

        for idx, row in enumerate(line_rows):
            raw_line = row["raw_line"]
            normalized_line = row["normalized_line"]
            if not normalized_line:
                continue

            seen_before = int(self._line_seen_counts.get(normalized_line, 0)) > 0
            seen_in_prev = normalized_line in prev_set
            if not seen_in_prev:
                new_lines.append(normalized_line)
            if seen_before:
                duplicate_lines.append(normalized_line)
            else:
                first_seen_lines.append(normalized_line)

            line_class_row = self._classify_line_pre_mapping(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            line_class = str(line_class_row.get("line_class") or _LINE_CLASS_UNKNOWN)
            line_class_reason = str(line_class_row.get("line_class_reason") or "")
            line_class_confidence = float(line_class_row.get("line_class_confidence") or 0.0)
            line_noise_subtype = line_class_row.get("noise_subtype")
            line_classification_counts["lines_total"] = int(line_classification_counts.get("lines_total", 0) or 0) + 1
            class_count_key = f"{line_class}_count"
            if class_count_key in line_classification_counts:
                line_classification_counts[class_count_key] = int(line_classification_counts.get(class_count_key, 0) or 0) + 1
            skip_from_event_mapping = self._should_skip_preclassified_line(
                line_class=line_class,
                confidence=line_class_confidence,
            )
            if skip_from_event_mapping:
                line_classification_counts["skipped_lines_count"] = int(line_classification_counts.get("skipped_lines_count", 0) or 0) + 1

            line_classification_row = {
                "raw_line": raw_line,
                "normalized_line": normalized_line,
                "line_class": line_class,
                "line_class_reason": line_class_reason,
                "line_class_confidence": round(float(line_class_confidence), 4),
                "noise_subtype": line_noise_subtype,
                "skipped_from_event_mapping": bool(skip_from_event_mapping),
                "line_index": int(idx),
            }

            if skip_from_event_mapping:
                noise_lines.append(normalized_line)
                line_classification.append(dict(line_classification_row))
                skipped_line_rows.append(dict(line_classification_row))
                if len(normalized_examples) < 20:
                    normalized_examples.append({"raw_line": raw_line, "normalized_line": normalized_line})
                self._line_seen_counts[normalized_line] = int(self._line_seen_counts.get(normalized_line, 0)) + 1
                self._line_last_seen_frame[normalized_line] = int(frame_index)
                continue

            cached = self._line_event_cache.get(normalized_line)
            if cached is not None and seen_before:
                line_event_cache_hits += 1
                parsed_candidate = dict(cached)
                parsed_candidate["raw_line"] = raw_line
                parsed_candidate["normalized_line"] = normalized_line
            else:
                ts_match_start = time.perf_counter()
                parsed_candidate = self._parse_line(
                    raw_line=raw_line,
                    normalized_line=normalized_line,
                    known_nicks=known_nicks,
                )
                pattern_matching_ms += (time.perf_counter() - ts_match_start) * 1000.0
                self._line_event_cache[normalized_line] = dict(parsed_candidate)
            parsed = self._apply_forced_bet_context(
                parsed=parsed_candidate,
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
                parse_context=forced_bet_context,
            )
            self._update_forced_bet_parse_context(
                forced_bet_context,
                parsed,
                parsed_candidate=parsed_candidate,
            )
            line_hash = _line_hash(normalized_line)
            parsed["line_index"] = int(idx)
            parsed["line_hash"] = line_hash
            parsed["is_new_line"] = not seen_before
            parsed["is_duplicate_line"] = bool(seen_before)
            parsed["line_class"] = line_class
            parsed["line_class_reason"] = line_class_reason
            parsed["line_class_confidence"] = round(float(line_class_confidence), 4)
            parsed["skipped_from_event_mapping"] = False
            if line_noise_subtype:
                parsed["noise_subtype"] = line_noise_subtype
            all_events.append(parsed)

            event_type = str(parsed.get("event_type", "unmatched"))
            pattern_name = str(parsed.get("pattern_name", "") or "")
            unmatched_reason = str(parsed.get("unmatched_reason", "") or "")
            probable_intent = str(parsed.get("probable_intent", "") or "")
            nick_raw = str(parsed.get("nick_raw", "") or "")
            nick_resolved = str(parsed.get("nick_resolved", "") or "")
            amount_val = _safe_int(parsed.get("amount"))
            street_val = str(parsed.get("street", "") or "")

            if parsed.get("event_type") != "unmatched":
                matched_lines.append(normalized_line)
                if pattern_name:
                    matched_by_pattern[pattern_name] = int(matched_by_pattern.get(pattern_name, 0)) + 1
                if amount_val is not None:
                    amount_extracted += 1
                if street_val:
                    street_extracted += 1
                if event_type in {
                    "player_joined",
                    "player_left",
                    "player_sit_out",
                    "player_back_in",
                    "player_time_bank",
                }:
                    roster_event_count += 1
                if event_type in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
                    win_event_count += 1

                if nick_raw and known_nicks:
                    if nick_resolved:
                        nick_matched_known += 1
                        if len(nick_match_examples) < 20:
                            nick_match_examples.append(
                                {
                                    "raw_line": raw_line,
                                    "normalized_line": normalized_line,
                                    "nick_raw": nick_raw,
                                    "nick_resolved": nick_resolved,
                                    "match_mode": "fuzzy_or_inferred" if nick_resolved != nick_raw else "exact_or_direct",
                                }
                            )
                    elif not bool(parsed.get("allow_unknown_nick", False)):
                        nick_unresolved += 1
                        if len(unresolved_nick_examples) < 20:
                            unresolved_nick_examples.append(
                                {"raw_line": raw_line, "normalized_line": normalized_line, "nick_raw": nick_raw}
                            )

                if not seen_before:
                    matched_events_new.append(parsed)
                else:
                    duplicate_lines_skipped_count += 1

                if len(matched_examples) < 20:
                    matched_examples.append(
                        {
                            "raw_line": raw_line,
                            "normalized_line": normalized_line,
                            "pattern_name": pattern_name,
                            "event_type": event_type,
                        }
                    )
            else:
                unmatched_lines.append(normalized_line)
                unmatched_details.append(
                    {
                        "raw_line": raw_line,
                        "normalized_line": normalized_line,
                        "unmatched_reason": unmatched_reason,
                        "probable_intent": probable_intent,
                    }
                )
                if len(unmatched_examples) < 20:
                    unmatched_examples.append(
                        {
                            "raw_line": raw_line,
                            "normalized_line": normalized_line,
                            "unmatched_reason": unmatched_reason,
                            "probable_intent": probable_intent,
                        }
                    )
                unmatched_reason_counts[unmatched_reason] = int(unmatched_reason_counts.get(unmatched_reason, 0) or 0) + 1
                unmatched_rows.append(
                    {
                        "raw_line": raw_line,
                        "normalized_line": normalized_line,
                        "unmatched_reason": unmatched_reason,
                        "probable_intent": probable_intent,
                    }
                )
                if len(unmatched_detailed_examples) < 30:
                    unmatched_detailed_examples.append(
                        {
                            "raw_line": raw_line,
                            "normalized_line": normalized_line,
                            "unmatched_reason": unmatched_reason,
                            "probable_intent": probable_intent,
                        }
                    )
                if unmatched_reason.startswith("ocr_noise"):
                    noise_lines.append(normalized_line)
                    if len(bad_ocr_examples) < 20:
                        bad_ocr_examples.append(
                            {
                                "raw_line": raw_line,
                                "normalized_line": normalized_line,
                                "reason": unmatched_reason,
                            }
                        )

            hint_events = self._build_street_marker_hint_events(
                raw_line=raw_line,
                normalized_line=normalized_line,
                line_index=int(idx),
                line_hash=line_hash,
                seen_before=bool(seen_before),
                emitted_street_hint_keys=emitted_street_hint_keys,
            )
            hint_event_types: List[str] = []
            for hint_event in hint_events:
                hint_event["line_class"] = line_class
                hint_event["line_class_reason"] = line_class_reason
                hint_event["line_class_confidence"] = round(float(line_class_confidence), 4)
                hint_event["skipped_from_event_mapping"] = False
                if line_noise_subtype:
                    hint_event["noise_subtype"] = line_noise_subtype
                all_events.append(dict(hint_event))
                matched_lines.append(normalized_line)
                hint_event_types.append(str(hint_event.get("event_type") or ""))
                hint_pattern = str(hint_event.get("pattern_name") or "")
                if hint_pattern:
                    matched_by_pattern[hint_pattern] = int(matched_by_pattern.get(hint_pattern, 0) or 0) + 1
                if str(hint_event.get("street") or "").strip():
                    street_extracted += 1
                if not seen_before:
                    matched_events_new.append(dict(hint_event))
                else:
                    duplicate_lines_skipped_count += 1
                if len(matched_examples) < 20:
                    matched_examples.append(
                        {
                            "raw_line": raw_line,
                            "normalized_line": normalized_line,
                            "pattern_name": str(hint_event.get("pattern_name") or ""),
                            "event_type": str(hint_event.get("event_type") or ""),
                        }
                    )

            line_classification_row["parsed_event_type"] = event_type
            line_classification_row["hint_event_types"] = hint_event_types
            line_classification.append(dict(line_classification_row))

            if len(normalized_examples) < 20:
                normalized_examples.append({"raw_line": raw_line, "normalized_line": normalized_line})

            self._line_seen_counts[normalized_line] = int(self._line_seen_counts.get(normalized_line, 0)) + 1
            self._line_last_seen_frame[normalized_line] = int(frame_index)

        self._last_snapshot_lines = list(normalized_lines)

        matched_count = len(matched_lines)
        unmatched_count = len(unmatched_lines)
        total_unique_lines = len(normalized_lines)
        parse_quality_score = (matched_count * 2) + amount_extracted + nick_matched_known - len(noise_lines)
        ocr_noise_unmatched = sum(
            int(cnt or 0)
            for reason, cnt in unmatched_reason_counts.items()
            if str(reason).startswith("ocr_noise")
        )
        needs_targeted_retry = bool(
            total_unique_lines > 0
            and len(new_lines) > 0
            and (
                (matched_count == 0 and ocr_noise_unmatched >= max(1, total_unique_lines // 2))
                or (
                    matched_count < max(1, total_unique_lines // 4)
                    and unmatched_count >= max(2, matched_count * 2)
                    and ocr_noise_unmatched >= max(1, unmatched_count // 2)
                )
            )
        )

        hand_id = self.current_hand_id
        for ev in matched_events_new:
            if ev.get("event_type") in {"hand_start", "new_hand"} and ev.get("hand_id"):
                hand_id = str(ev.get("hand_id"))
                break

        players_from_events: List[str] = []
        for ev in matched_events_new:
            actor = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if actor and actor not in players_from_events:
                players_from_events.append(actor)

        total_ms = (time.perf_counter() - ts_total_start) * 1000.0
        extraction_ms = max(0.0, total_ms - normalization_ms - line_diff_ms - pattern_matching_ms)

        return {
            "raw_snapshot": raw_snapshot,
            "normalized_snapshot": normalized_snapshot,
            "line_list": normalized_lines,
            "new_lines": new_lines,
            "first_seen_lines": first_seen_lines,
            "duplicate_lines": duplicate_lines,
            "disappeared_lines": disappeared_lines,
            "noise_lines": noise_lines,
            "unmatched_lines": unmatched_lines,
            "unmatched_details": unmatched_details,
            "matched_lines": matched_lines,
            "events": matched_events_new,
            "all_events": all_events,
            "line_classification": line_classification,
            "skipped_line_rows": skipped_line_rows,
            "players_from_events": players_from_events,
            "hand_id": hand_id,
            "unmatched_rows": unmatched_rows,
            "metrics": {
                "line_count": total_unique_lines,
                "lines_total": int(line_classification_counts.get("lines_total", total_unique_lines) or total_unique_lines),
                "new_lines_count": len(new_lines),
                "first_seen_lines_count": len(first_seen_lines),
                "duplicate_lines_count": len(duplicate_lines),
                "duplicate_lines_skipped_count": int(duplicate_lines_skipped_count),
                "pattern_matched_count": int(matched_count),
                "pattern_unmatched_count": int(unmatched_count),
                "matched_by_pattern_name": matched_by_pattern,
                "line_classification_counts": dict(line_classification_counts),
                "action_candidate_count": int(line_classification_counts.get(f"{_LINE_CLASS_ACTION}_count", 0) or 0),
                "street_marker_candidate_count": int(line_classification_counts.get(f"{_LINE_CLASS_STREET}_count", 0) or 0),
                "winner_or_return_candidate_count": int(line_classification_counts.get(f"{_LINE_CLASS_WINNER}_count", 0) or 0),
                "system_noise_count": int(line_classification_counts.get(f"{_LINE_CLASS_SYSTEM}_count", 0) or 0),
                "player_chat_count": int(line_classification_counts.get(f"{_LINE_CLASS_PLAYER_CHAT}_count", 0) or 0),
                "board_or_cards_candidate_count": int(line_classification_counts.get(f"{_LINE_CLASS_BOARD}_count", 0) or 0),
                "unknown_noise_count": int(line_classification_counts.get(f"{_LINE_CLASS_UNKNOWN}_count", 0) or 0),
                "skipped_lines_count": int(line_classification_counts.get("skipped_lines_count", 0) or 0),
                "nick_matched_known_count": int(nick_matched_known),
                "nick_unresolved_count": int(nick_unresolved),
                "amount_extracted_count": int(amount_extracted),
                "street_extracted_count": int(street_extracted),
                "roster_event_count": int(roster_event_count),
                "win_event_count": int(win_event_count),
                "parse_quality_score": int(parse_quality_score),
                "needs_targeted_retry": bool(needs_targeted_retry),
                "line_preclassification_mode": "phase1_soft_gate_skip_system_and_player_chat",
                "unmatched_reason_counts": unmatched_reason_counts,
                "line_event_cache_hits": int(line_event_cache_hits),
                "timings_ms": {
                    "normalization": round(float(normalization_ms), 3),
                    "line_diffing": round(float(line_diff_ms), 3),
                    "pattern_matching": round(float(pattern_matching_ms), 3),
                    "extraction": round(float(extraction_ms), 3),
                    "total": round(float(total_ms), 3),
                },
            },
            "examples": {
                "matched": matched_examples,
                "unmatched": unmatched_examples,
                "unmatched_detailed": unmatched_detailed_examples,
                "normalized_vs_raw": normalized_examples,
                "unresolved_nick": unresolved_nick_examples,
                "nick_matched_known": nick_match_examples,
                "bad_ocr": bad_ocr_examples,
                "line_classification_filtered": skipped_line_rows[:40],
            },
        }

    def _build_street_marker_hint_events(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        line_index: int,
        line_hash: str,
        seen_before: bool,
        emitted_street_hint_keys: set[Tuple[str, str]],
    ) -> List[Dict[str, Any]]:
        if seen_before:
            return []

        hint_sequence = self._detect_street_marker_hint_sequence(normalized_line)
        if not hint_sequence:
            return []

        out: List[Dict[str, Any]] = []
        current_rank = self._street_rank(str(self.current_street or "preflop"))
        for event_type, street, canonical_action, pattern_name, confidence in hint_sequence:
            target_rank = self._street_rank(street)
            if target_rank <= 0:
                continue
            # A chat snapshot may start with the tail of the previous hand.  In
            # that case ``current_street`` can still be turn/river when the
            # first flop marker of the next hand becomes visible.  Do not drop
            # that observation here: HandAssembler owns hand-scoped street
            # progression and rejects genuinely stale/backward markers.
            key = (str(event_type), str(line_hash))
            if key in emitted_street_hint_keys:
                continue
            emitted_street_hint_keys.add(key)
            out.append(
                {
                    "event_type": str(event_type),
                    "pattern_name": str(pattern_name),
                    "raw_line": raw_line,
                    "normalized_line": normalized_line,
                    "nick_raw": None,
                    "nick_resolved": None,
                    "amount": None,
                    "hand_id": self.current_hand_id,
                    "street": str(street),
                    "cards": [],
                    "hand_name": None,
                    "blind_small": None,
                    "blind_big": None,
                    "ante": None,
                    "pot_type": None,
                    "status_flag": None,
                    "parse_confidence": round(float(confidence), 4),
                    "canonical_action": str(canonical_action),
                    "unmatched_reason": None,
                    "probable_intent": str(canonical_action),
                    "allow_unknown_nick": True,
                    "line_index": int(line_index),
                    "line_hash": str(line_hash),
                    "is_new_line": True,
                    "is_duplicate_line": False,
                    "street_hint_source": "ocr_pasga_progression",
                }
            )
            self.current_street = str(street)
            current_rank = target_rank
        return out

    def _detect_street_marker_hint_sequence(
        self,
        normalized_line: str,
    ) -> List[Tuple[str, str, str, str, float]]:
        line = str(normalized_line or "").strip()
        if not line:
            return []

        token_rows: List[Tuple[int, str]] = []
        for match in re.finditer(r"[A-Za-zА-Яа-яЁёÉéÈèÊêÀàÁáÍíÓóÚúÜüÇç]+", line, flags=re.IGNORECASE):
            token = str(match.group(0) or "").strip()
            if not token:
                continue
            token_plain = unicodedata.normalize("NFKD", token)
            token_plain = "".join(ch for ch in token_plain if not unicodedata.combining(ch))
            token_norm = self._normalize_token_similarity_key(token_plain)
            if not token_norm:
                continue
            token_rows.append((int(match.start()), token_norm))
        if not token_rows:
            return []

        dealer_positions = [
            idx
            for idx, (_, token_norm) in enumerate(token_rows)
            if self._is_street_dealer_hint_token(token_norm)
        ]
        if not dealer_positions:
            return []

        out: List[Tuple[str, str, str, str, float]] = []
        seen_event_types: set[str] = set()
        proximity_window = 8
        for idx, (_, token_norm) in enumerate(token_rows):
            match_row: Optional[Tuple[str, str, str, str, float]] = None
            if self._is_street_flop_hint_token(token_norm):
                match_row = ("street_flop", "flop", "*** FLOP ***", "street_flop_ocr_hint_pasga_onon", 0.78)
            elif self._is_street_turn_hint_token(token_norm):
                match_row = ("street_turn", "turn", "*** TURN ***", "street_turn_ocr_hint_pasga_tepu", 0.78)
            elif self._is_street_river_hint_token(token_norm):
                match_row = ("street_river", "river", "*** RIVER ***", "street_river_ocr_hint_pasga_river", 0.78)
            if match_row is None:
                continue
            event_type = match_row[0]
            if event_type in seen_event_types:
                continue
            has_anchor_nearby = any(
                dealer_idx <= idx and (idx - dealer_idx) <= proximity_window
                for dealer_idx in dealer_positions
            )
            if not has_anchor_nearby:
                continue
            out.append(match_row)
            seen_event_types.add(event_type)
        return out

    def _is_street_dealer_hint_token(self, token_norm: str) -> bool:
        token = str(token_norm or "").strip().lower()
        if len(token) < 4:
            return False
        if token.startswith(("pasa", "pasn", "pasp", "pasq", "paap", "pas")):
            return True
        return False

    def _is_street_flop_hint_token(self, token_norm: str) -> bool:
        token = str(token_norm or "").strip().lower()
        if not token:
            return False
        if token.startswith("onon"):
            return True
        if token in {"onon", "onan", "non"}:
            return True
        return False

    def _is_street_turn_hint_token(self, token_norm: str) -> bool:
        token = str(token_norm or "").strip().lower()
        if not token:
            return False
        return token.startswith("tep")

    def _is_street_river_hint_token(self, token_norm: str) -> bool:
        token = str(token_norm or "").strip().lower()
        if not token:
            return False
        if token.startswith("riv"):
            return True
        if token.startswith("pube"):
            return True
        if token.startswith("pue") and len(token) <= 6:
            return True
        return False

    def _street_rank(self, street: str) -> int:
        mapping = {
            "preflop": 0,
            "flop": 1,
            "turn": 2,
            "river": 3,
            "showdown": 4,
        }
        return int(mapping.get(str(street or "").strip().lower(), 0))

    def _init_line_classification_counter(self) -> Dict[str, int]:
        out: Dict[str, int] = {f"{line_class}_count": 0 for line_class in _LINE_CLASSES}
        out["lines_total"] = 0
        out["skipped_lines_count"] = 0
        return out

    def _classify_line_pre_mapping(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        line = str(normalized_line or "").strip()
        low = line.lower()
        raw_low = re.sub(r"\s+", " ", str(raw_line or "").lower()).strip()
        if not line:
            return {
                "line_class": _LINE_CLASS_UNKNOWN,
                "line_class_reason": "empty_line",
                "line_class_confidence": 1.0,
                "noise_subtype": "empty_line",
            }

        # Narrow PokerDom service-row OCR family: "Ожидаем, пока <player>
        # делает ребай...".  The damaged verb can resemble a show action, so
        # classify this before action/winner mapping instead of manufacturing a
        # post-hand player event.
        if re.search(
            r"(?:okngaem|oxugaem|ozkugaem|ожидаем).*"
            r"(?:noka|noxa|пока).*"
            r"(?:peoai|ре?баи|rebuy)",
            f"{raw_low} {low}",
            flags=re.IGNORECASE,
        ):
            return {
                "line_class": _LINE_CLASS_SYSTEM,
                "line_class_reason": "waiting_for_rebuy_ocr_family",
                "line_class_confidence": 0.98,
                "noise_subtype": "waiting_state",
            }

        cards = self._parse_cards(line)
        cards_count = len(cards)
        has_cards = cards_count >= 2
        has_bracketed_card_hint = bool(
            cards_count >= 1
            and re.search(r"[\[\(].*(?:10|[2-9TJQKA])\s*[shdc♠♥♦♣].*[\]\)]", line, flags=re.IGNORECASE)
        )
        has_amount = self._parse_amount_from_tail(line) is not None
        letter_count = sum(1 for ch in line if ch.isalpha())
        digit_count = sum(1 for ch in line if ch.isdigit())
        token_words = re.findall(r"[A-Za-zА-Яа-яЁё]{2,}", line, flags=re.IGNORECASE)
        has_poker_semantic = bool(self._line_class_poker_semantic_re.search(low))

        hint_sequence = self._detect_street_marker_hint_sequence(line)
        if hint_sequence:
            return {
                "line_class": _LINE_CLASS_STREET,
                "line_class_reason": "street_hint_pasga_progression_detected",
                "line_class_confidence": 0.96,
                "noise_subtype": None,
            }
        if self._line_class_street_marker_re.search(low):
            conf = 0.9 + (0.04 if has_cards else 0.0)
            return {
                "line_class": _LINE_CLASS_STREET,
                "line_class_reason": "street_marker_keyword_detected",
                "line_class_confidence": round(min(1.0, conf), 4),
                "noise_subtype": None,
            }

        # A PokerDom all-in suffix can contain "банка" after an explicit
        # raise/call verb.  Generic pot vocabulary is decoration in that case;
        # only a strong payout/return phrase may outrank independently visible
        # action syntax.
        strong_winner_or_return = bool(
            self._line_class_strong_winner_or_return_re.search(low)
        )
        action_candidate = bool(self._line_class_action_re.search(low))
        if self._line_class_winner_or_return_re.search(low) and (
            strong_winner_or_return or not action_candidate
        ):
            subtype = "winner_collection"
            conf = 0.9
            if self._line_class_uncalled_re.search(low):
                subtype = "uncalled_return"
                conf = 0.94
            elif has_amount:
                conf += 0.04
            return {
                "line_class": _LINE_CLASS_WINNER,
                "line_class_reason": "winner_or_return_tokens_detected",
                "line_class_confidence": round(min(1.0, conf), 4),
                "noise_subtype": subtype,
            }

        if action_candidate:
            conf = 0.82
            if has_amount:
                conf += 0.06
            if re.search(r"(?:сбрас|fold|чек|check|уравн|call|повыш|raise|блайнд|blind|анте|ante)", low):
                conf += 0.04
            return {
                "line_class": _LINE_CLASS_ACTION,
                "line_class_reason": "poker_action_tokens_detected",
                "line_class_confidence": round(min(0.98, conf), 4),
                "noise_subtype": None,
            }

        if has_cards or has_bracketed_card_hint or self._line_class_board_cards_re.search(low):
            conf = 0.82 + (0.08 if has_cards or has_bracketed_card_hint else 0.0)
            return {
                "line_class": _LINE_CLASS_BOARD,
                "line_class_reason": "board_or_cards_tokens_detected",
                "line_class_confidence": round(min(1.0, conf), 4),
                "noise_subtype": "cards_or_board",
            }

        if self._line_class_system_reconnect_re.search(low):
            return {
                "line_class": _LINE_CLASS_SYSTEM,
                "line_class_reason": "reconnect_or_connection_state_phrase",
                "line_class_confidence": 0.98,
                "noise_subtype": "reconnect_state",
            }
        if self._line_class_system_waiting_re.search(low):
            return {
                "line_class": _LINE_CLASS_SYSTEM,
                "line_class_reason": "waiting_state_phrase",
                "line_class_confidence": 0.95,
                "noise_subtype": "waiting_state",
            }
        if self._line_class_system_seat_status_re.search(low):
            return {
                "line_class": _LINE_CLASS_SYSTEM,
                "line_class_reason": "seat_or_service_status_phrase",
                "line_class_confidence": 0.9,
                "noise_subtype": "seat_status",
            }

        is_chat_like = (
            len(token_words) >= 3
            and not has_amount
            and not has_cards
            and not has_poker_semantic
            and letter_count >= max(8, digit_count * 3)
        )
        if is_chat_like:
            chat_conf = 0.88
            if self._line_class_chat_hint_re.search(low):
                chat_conf += 0.06
            if len(token_words) >= 5:
                chat_conf += 0.04
            return {
                "line_class": _LINE_CLASS_PLAYER_CHAT,
                "line_class_reason": "human_text_without_poker_structure",
                "line_class_confidence": round(min(0.98, chat_conf), 4),
                "noise_subtype": "free_text_chat",
            }

        unmatched_reason = self._classify_unmatched_reason(line, known_nicks=known_nicks)
        unknown_conf = 0.62
        if str(unmatched_reason).startswith("ocr_noise"):
            unknown_conf = 0.94
        elif unmatched_reason in {"line_split_merge_issue", "weak_normalization"}:
            unknown_conf = 0.78
        return {
            "line_class": _LINE_CLASS_UNKNOWN,
            "line_class_reason": str(unmatched_reason),
            "line_class_confidence": float(round(unknown_conf, 4)),
            "noise_subtype": "ocr_or_unmapped_noise",
        }

    def _should_skip_preclassified_line(self, *, line_class: str, confidence: float) -> bool:
        cls = str(line_class or "").strip().lower()
        conf = float(confidence or 0.0)
        if cls == _LINE_CLASS_SYSTEM:
            return conf >= 0.86
        if cls == _LINE_CLASS_PLAYER_CHAT:
            return conf >= 0.9
        return False

    def parse_chat_text(self, raw_text: str) -> List[ChatEvent]:
        """Backward-compatible parser API: parse one snapshot into ChatEvent models."""
        normalized_snapshot = self._normalize_snapshot_text(self._normalize_snapshot_input(raw_text or ""))
        line_rows = self._extract_lines(raw_text or "", normalized_snapshot)
        events: List[ChatEvent] = []
        known_nicks: Dict[str, str] = {}
        for idx, row in enumerate(line_rows):
            ev = self._parse_line(
                raw_line=row["raw_line"],
                normalized_line=row["normalized_line"],
                known_nicks=known_nicks,
            )
            ev["line_index"] = idx
            events.append(self._to_chat_event(ev))
        return events

    def parse_action_occurrences(
        self,
        messages: Iterable[str],
        *,
        known_nicks_map: Optional[Dict[int, str]] = None,
        occurrence_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Parse already-deduplicated visual messages as action occurrences.

        Unlike ``process_snapshot``, this entrypoint has no text-history dedup:
        the reconstruction layer has already established occurrence identity.
        """

        ids = list(occurrence_ids or [])
        known_nicks = self._prepare_known_nicks(known_nicks_map)
        action_types = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
        events: List[Dict[str, Any]] = []
        for line_index, raw_message in enumerate(messages):
            raw_line = str(raw_message or "").strip()
            normalized_line = self._normalize_line(raw_line)
            if not normalized_line:
                continue
            classification = self._classify_line_pre_mapping(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            if self._should_skip_preclassified_line(
                line_class=str(classification.get("line_class") or _LINE_CLASS_UNKNOWN),
                confidence=float(classification.get("line_class_confidence") or 0.0),
            ):
                continue
            parsed = self._parse_line(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            if str(parsed.get("event_type") or "").strip().lower() not in action_types:
                continue
            if known_nicks and not str(parsed.get("nick_resolved") or "").strip():
                # An observed action must attach to the supplied frozen/known
                # roster, never to betting-order exclusion after nickname OCR
                # failed.  Leave it unresolved instead of inventing a seat.
                continue
            resolved_actor = str(parsed.get("nick_resolved") or "").strip()
            matching_seats = [
                int(seat)
                for seat, nickname in dict(known_nicks_map or {}).items()
                if str(nickname or "").strip() == resolved_actor
            ]
            if len(matching_seats) == 1:
                parsed["actor_seat"] = int(matching_seats[0])
                parsed["actor_seat_source"] = "ACTION_OCCURRENCE_KNOWN_ROSTER"
            parsed.update(
                {
                    "line_index": int(line_index),
                    "line_hash": _line_hash(normalized_line),
                    "is_new_line": True,
                    "is_duplicate_line": False,
                    "line_class": str(
                        classification.get("line_class") or _LINE_CLASS_ACTION
                    ),
                    "line_class_reason": str(
                        classification.get("line_class_reason") or ""
                    ),
                    "line_class_confidence": round(
                        float(classification.get("line_class_confidence") or 0.0), 4
                    ),
                    "skipped_from_event_mapping": False,
                    "occurrence_parse": True,
                    "occurrence_id": (
                        str(ids[line_index] or "") if line_index < len(ids) else ""
                    )
                    or None,
                    "action_occurrence_id": (
                        str(ids[line_index] or "") if line_index < len(ids) else ""
                    )
                    or None,
                }
            )
            events.append(parsed)
        return events

    def parse_chip_occurrences(
        self,
        messages: Iterable[str],
        *,
        known_nicks_map: Optional[Dict[int, str]] = None,
        occurrence_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Parse first-seen physical rows that directly move chips.

        Structured reconstruction owns visual identity here.  This keeps an OCR
        spelling upgrade of one forced-bet, return, or payout row from emitting
        a second canonical chip event while preserving distinct split-pot rows.
        """

        ids = list(occurrence_ids or [])
        known_nicks = self._prepare_known_nicks(known_nicks_map)
        chip_types = {
            "posts_ante",
            "posts_small_blind",
            "posts_big_blind",
            "uncalled_bet_returned",
            "collected_main_pot",
            "collected_side_pot",
            "collected_main_pot_with_hand",
        }
        events: List[Dict[str, Any]] = []
        for line_index, raw_message in enumerate(messages):
            raw_line = str(raw_message or "").strip()
            normalized_line = self._normalize_line(raw_line)
            if not normalized_line:
                continue
            classification = self._classify_line_pre_mapping(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            if self._should_skip_preclassified_line(
                line_class=str(
                    classification.get("line_class") or _LINE_CLASS_UNKNOWN
                ),
                confidence=float(
                    classification.get("line_class_confidence") or 0.0
                ),
            ):
                continue
            parsed = self._parse_line(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            if str(parsed.get("event_type") or "").strip().lower() == "ante_set":
                # Recover the explicit physical row independently of a noisy
                # per-frame seat map. This reparses observed text; it never
                # infers an ante from occupied-seat count.
                explicit_actor_parse = self._parse_line(
                    raw_line=raw_line,
                    normalized_line=normalized_line,
                    known_nicks={},
                )
                if (
                    str(explicit_actor_parse.get("event_type") or "").strip().lower()
                    == "posts_ante"
                    and str(explicit_actor_parse.get("nick_raw") or "").strip()
                    and int(_safe_int(explicit_actor_parse.get("amount")) or 0) > 0
                ):
                    parsed = explicit_actor_parse
                    if known_nicks:
                        parsed["nick_resolved"] = self._resolve_known_nick(
                            str(parsed.get("nick_raw") or ""), known_nicks
                        )
            # Some Latin OCR spellings of "ставит анте" are
            # normalized as the table-level ``ante_set`` phrase before the
            # more specific post pattern gets a chance to match.  An explicit
            # actor plus a positive ante amount makes this a physical chip row,
            # not a level announcement.
            if (
                str(parsed.get("event_type") or "").strip().lower()
                == "ante_set"
                and str(parsed.get("nick_raw") or "").strip()
                and _safe_int(parsed.get("ante")) is not None
                and int(_safe_int(parsed.get("ante")) or 0) > 0
            ):
                parsed.update(
                    {
                        "event_type": "posts_ante",
                        "pattern_name": "posts_ante_from_actor_ante_set",
                        "amount": int(_safe_int(parsed.get("ante")) or 0),
                        "ante": None,
                        "street": "preflop",
                        "canonical_action": "posts ante",
                        "probable_intent": "posts ante",
                    }
                )
            if str(parsed.get("event_type") or "").strip().lower() not in chip_types:
                continue
            resolved_actor = str(parsed.get("nick_resolved") or "").strip()
            matching_seats = [
                int(seat)
                for seat, nickname in dict(known_nicks_map or {}).items()
                if str(nickname or "").strip() == resolved_actor
            ]
            if len(matching_seats) == 1:
                parsed["actor_seat"] = int(matching_seats[0])
                parsed["actor_seat_source"] = "ACTION_OCCURRENCE_KNOWN_ROSTER"
            occurrence_id = (
                str(ids[line_index] or "") if line_index < len(ids) else ""
            )
            parsed.update(
                {
                    "line_index": int(line_index),
                    "line_hash": _line_hash(normalized_line),
                    "is_new_line": True,
                    "is_duplicate_line": False,
                    "line_class": str(
                        classification.get("line_class") or _LINE_CLASS_ACTION
                    ),
                    "line_class_reason": str(
                        classification.get("line_class_reason") or ""
                    ),
                    "line_class_confidence": round(
                        float(
                            classification.get("line_class_confidence") or 0.0
                        ),
                        4,
                    ),
                    "skipped_from_event_mapping": False,
                    "occurrence_parse": True,
                    "occurrence_id": occurrence_id or None,
                    "chip_occurrence_id": occurrence_id or None,
                }
            )
            events.append(parsed)
        return events

    def parse_street_occurrences(
        self,
        messages: Iterable[str],
        *,
        occurrence_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Parse first-seen reconstructed street-row occurrences."""

        ids = list(occurrence_ids or [])
        events: List[Dict[str, Any]] = []
        for line_index, raw_message in enumerate(messages):
            raw_line = str(raw_message or "").strip()
            normalized_line = self._normalize_line(raw_line)
            if not normalized_line:
                continue
            line_hash = _line_hash(normalized_line)
            hint_events = self._build_street_marker_hint_events(
                raw_line=raw_line,
                normalized_line=normalized_line,
                line_index=int(line_index),
                line_hash=line_hash,
                seen_before=False,
                emitted_street_hint_keys=set(),
            )
            occurrence_id = str(ids[line_index] or "") if line_index < len(ids) else ""
            for event in hint_events:
                event["street_occurrence_id"] = occurrence_id or None
                event["occurrence_parse"] = True
                events.append(event)
        return events

    def advance_occurrence_context(
        self,
        message: str,
        *,
        known_nicks_map: Optional[Dict[int, str]] = None,
    ) -> None:
        """Advance parser street state from one chronological occurrence.

        The full chat viewport contains old rows and must not own current
        occurrence chronology.  This state-only pass lets a newly observed
        forced-bet row reset to preflop before later action/street rows.
        """

        raw_line = str(message or "").strip()
        normalized_line = self._normalize_line(raw_line)
        if not normalized_line:
            return
        parsed = self._parse_line(
            raw_line=raw_line,
            normalized_line=normalized_line,
            known_nicks=self._prepare_known_nicks(known_nicks_map),
        )
        if str(parsed.get("event_type") or "") in {
            "posts_ante",
            "posts_small_blind",
            "posts_big_blind",
            "blinds_set",
            "ante_set",
            "hand_start",
        }:
            self.current_street = "preflop"

    def extract_hand_id(self, events: Iterable[Any]) -> Optional[str]:
        for event in events:
            event_type, hand_id = self._event_attr(event, "event_type"), self._event_attr(event, "hand_id")
            if str(event_type).strip().lower() in {"hand_start", "new_hand"} and hand_id:
                return str(hand_id)
        return None

    def extract_board_cards(self, events: Iterable[Any]) -> List[str]:
        cards: List[str] = []
        for event in events:
            val = self._event_attr(event, "cards")
            if isinstance(val, list):
                for card in val:
                    card_norm = self._normalize_card(str(card))
                    if card_norm:
                        cards.append(card_norm)
        return cards[:5]

    def extract_players(self, events: Iterable[Any]) -> List[str]:
        out: List[str] = []
        for event in events:
            for key in ("nick_resolved", "nick_raw", "player_name"):
                val = str(self._event_attr(event, key) or "").strip()
                if val and val not in out:
                    out.append(val)
                    break
        return out

    def events_to_actions(self, events: Iterable[Any]) -> List[HandAction]:
        action_types = {
            "folds",
            "calls",
            "raises_to",
            "checks",
            "bets",
            "posts_small_blind",
            "posts_big_blind",
            "posts_ante",
            "is_all_in",
            "uncalled_bet_returned",
        }
        actions: List[HandAction] = []
        order = 0
        for event in events:
            event_type = str(self._event_attr(event, "event_type") or "").strip().lower()
            if event_type not in action_types:
                continue
            actor = str(
                self._event_attr(event, "nick_resolved")
                or self._event_attr(event, "nick_raw")
                or self._event_attr(event, "player_name")
                or ""
            ).strip()
            if not actor:
                continue
            amount = _safe_int(self._event_attr(event, "amount"))
            street_raw = str(self._event_attr(event, "street") or "").strip().lower()
            street = _to_street(street_raw) or Street.PREFLOP
            raw_text = str(self._event_attr(event, "raw_line") or self._event_attr(event, "raw_text") or "")
            conf = float(self._event_attr(event, "parse_confidence") or self._event_attr(event, "confidence") or 0.0)
            actions.append(
                HandAction(
                    street=street,
                    actor=actor,
                    action_type=event_type,
                    amount=amount,
                    raw_text=raw_text,
                    confidence=conf,
                    order=order,
                )
            )
            order += 1
        return actions

    def _build_patterns(self) -> List[PatternSpec]:
        flags = re.IGNORECASE
        f_stavit = r"(?:став\w*|cta[bв6]\w*|stav\w*|crasu\w*|cras[mn]\w*|crapu\w*|craeu\w*|ctasu\w*|ctas[mn]\w*|ctaen\w*)"
        f_stavit_ante_root = r"(?:став|cta[bв6]|stav|crasu|cras[mn]|crapu|craeu|ctasu|ctas[mn]|ctaen|erasu|crapr|crasi|crasv|crasur)"
        f_stavit_ante = rf"(?:{f_stavit_ante_root}\w*)"
        f_ante_root = r"(?:анте|ante|aite|ahte|aire|ane|avte|anre|anret|aute|jante|janze|janre|jantes?|antes|antey|javte)"
        f_ante = rf"(?:{f_ante_root}\w*)"
        f_amount_tail = r"(?P<amount>\d{2,}[\d.,]*(?:\s\d{3})*)"
        f_small = r"(?:мал\w*|small|maly\w*|maibi\w*)"
        f_big = r"(?:больш\w*|big|bol\w*|bonb\w*|gonb\w*|sonb\w*|6onb\w*)"
        f_blind = r"(?:блайнд\w*|blind\w*|blain\w*|bnai\w*|nara\w*|gaia\w*|6nai\w*|6naw\w*|[bб6]n[ai][a-zа-я0-9]{2,})"
        f_call = r"(?:(?<!не)уравн\w*|call\w*|conac\w*|copac\w*|ypas\w*)"
        f_raise = r"(?:повыш\w*|raise\w*|nob\w*|nobl\w*|nosb\w*|nost\w*|nop[bp]\w*|noeb\w*)"
        f_fold = r"(?:сбрас\w*|fold\w*|sbras\w*|c6pac\w*)"
        f_check = r"(?:чек\w*|check\w*|chek\w*|4ek\w*)"
        f_check_ocr = r"(?:[qgaper]ena\w*\s+[vuy4]e[xk]\w*)"
        f_allin = r"(?:олл[-\s]?ин|all[-\s]?in|ва[-\s]?банк|va[-\s]?bank|allin)"
        f_show = r"(?:показ\w*|show\w*|noka3\w*|pokaz\w*)"
        f_win = r"(?:выигр\w*|vyigr\w*|bbik\w*|bbi[kк]\w*|win\w*|s?b?bi[nmu]?r[pb]{2}\w*|spi[nm]?r[pb]{2}\w*)"
        f_main = r"(?:главн\w*(?:\s+банк\w*)?|main\s+pot)"
        f_side = r"(?:побоч\w*(?:\s+банк\w*)?|side\s+pot|банк\w*\s*#\s*\d+)"
        nick = r"(?P<nick>[^\s,:;|]{2,32})"

        patterns = [
            PatternSpec(
                name="hand_start",
                event_type="hand_start",
                regex=re.compile(
                    r"(?:начина\w*\s+нов\w*\s+рук\w*|nachin\w+\s+nov\w+\s+ruk\w+|new\s+hand)\s*#?\s*(?P<hand_id>\d{3,})",
                    flags,
                ),
                confidence=0.95,
                canonical_action="new hand starts",
            ),
            PatternSpec(
                name="deal_hole_cards",
                event_type="hole_cards_dealt",
                regex=re.compile(r"(?:разда[её][тт]?[сc][яa]?\s+карт\w*|раздают\w*\s+карт\w*|razda\w+\s+kart\w*)", flags),
                confidence=0.92,
                canonical_action="hole cards dealt",
                street="preflop",
            ),
            PatternSpec(
                name="deal_flop",
                event_type="street_flop",
                regex=re.compile(r"(?:разда\w+\s+флоп\w*|razda\w+\s+flop|\*{2,}\s*flop\s*\*{2,})", flags),
                confidence=0.94,
                canonical_action="*** FLOP ***",
                street="flop",
            ),
            PatternSpec(
                name="deal_turn",
                event_type="street_turn",
                regex=re.compile(r"(?:разда\w+\s+т[её]рн\w*|razda\w+\s+turn|razda\w+\s+tern|\*{2,}\s*turn\s*\*{2,})", flags),
                confidence=0.94,
                canonical_action="*** TURN ***",
                street="turn",
            ),
            PatternSpec(
                name="deal_river",
                event_type="street_river",
                regex=re.compile(r"(?:разда\w+\s+ривер\w*|razda\w+\s+river|\*{2,}\s*river\s*\*{2,})", flags),
                confidence=0.94,
                canonical_action="*** RIVER ***",
                street="river",
            ),
            PatternSpec(
                name="level_up",
                event_type="blind_level_up",
                regex=re.compile(r"(?:уров\w+\s+повыш\w*|level\s+up|level\s+raised|блайнд\w*\s+повыш\w*)", flags),
                confidence=0.88,
                canonical_action="blind level up",
            ),
            PatternSpec(
                name="player_joined",
                event_type="player_joined",
                regex=re.compile(rf"^{nick}\s+(?:присоед\w+\s+(?:к|k)\s+(?:стол\w*|stol\w*)|prisoed\w+\s+k\s+stol\w*|joins?\s+(?:the\s+)?table|join\w*\s+table)", flags),
                confidence=0.9,
                canonical_action="joins table",
                allow_unknown_nick=True,
                status_flag="join",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_left",
                event_type="player_left",
                regex=re.compile(rf"^{nick}\s+(?:покида\w+\s+(?:стол\w*|stol\w*)|pokida\w+\s+stol\w*|leaves?\s+(?:the\s+)?table|leave\w*\s+table)", flags),
                confidence=0.9,
                canonical_action="leaves table",
                allow_unknown_nick=True,
                status_flag="leave",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_sit_out",
                event_type="player_sit_out",
                regex=re.compile(rf"^{nick}\s+(?:вне\s+игр\w*|vne\s+igr\w*|sit\s*out|out\s+of\s+game)", flags),
                confidence=0.87,
                canonical_action="sits out",
                allow_unknown_nick=True,
                status_flag="sit_out",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_back_in",
                event_type="player_back_in",
                regex=re.compile(rf"^{nick}\s+(?:снова\s+(?:в|v)\s+(?:игр\w*|igr\w*)|snova\s+v\s+igr\w*|back\s+in|returns?\s+to\s+game)", flags),
                confidence=0.87,
                canonical_action="back in game",
                allow_unknown_nick=True,
                status_flag="back_in",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_time_bank",
                event_type="player_time_bank",
                regex=re.compile(rf"^{nick}\s+(?:использ\w*\s+резерв\w*\s+(?:времен\w*|банк\w*)|time\s+bank|reserv\w+\s+vremen\w*|uses?\s+time\s+bank)", flags),
                confidence=0.84,
                canonical_action="uses time bank",
                allow_unknown_nick=True,
                status_flag="time_bank",
                expects_nick=True,
            ),
            PatternSpec(
                name="posts_ante",
                event_type="posts_ante",
                regex=re.compile(
                    rf"^{nick}\s+(?:{f_stavit_ante}\s+{f_ante}|{f_stavit_ante_root}\w*{f_ante_root}\w*)\s*(?:1\s+)?{f_amount_tail}\b",
                    flags,
                ),
                confidence=0.88,
                canonical_action="posts ante",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_small_blind",
                event_type="posts_small_blind",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{f_small}\s+{f_blind}\s+{_AMOUNT_PATTERN}\b", flags),
                confidence=0.9,
                canonical_action="posts small blind",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_big_blind",
                event_type="posts_big_blind",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{f_big}\s+{f_blind}\s+{_AMOUNT_PATTERN}\b", flags),
                confidence=0.9,
                canonical_action="posts big blind",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_small_blind_no_nick",
                event_type="posts_small_blind",
                regex=re.compile(rf"(?:{f_stavit}\s+{f_small}\s+{f_blind}\s+{_AMOUNT_PATTERN}\b)", flags),
                confidence=0.72,
                canonical_action="posts small blind",
                street="preflop",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_big_blind_no_nick",
                event_type="posts_big_blind",
                regex=re.compile(rf"(?:{f_stavit}\s+{f_big}\s+{f_blind}\s+{_AMOUNT_PATTERN}\b)", flags),
                confidence=0.72,
                canonical_action="posts big blind",
                street="preflop",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_ante_no_nick",
                event_type="posts_ante",
                regex=re.compile(
                    rf"(?:{f_stavit_ante}\s+{f_ante}|{f_stavit_ante_root}\w*{f_ante_root}\w*)\s*(?:1\s+)?{f_amount_tail}\b",
                    flags,
                ),
                confidence=0.7,
                canonical_action="posts ante",
                street="preflop",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="uncalled_bet_returned",
                event_type="uncalled_bet_returned",
                regex=re.compile(rf"^{nick}\s+(?:получ\w+\s+обрат\w+\s*['\"|:;,.\-]*\s*неуравн\w+\s+ставк\w+|uncalled\s+bet\s+returned)\s+{_AMOUNT_PATTERN}\b", flags),
                confidence=0.9,
                canonical_action="uncalled bet returned",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_bets_all_in_glued_ocr",
                event_type="bets",
                regex=re.compile(
                    rf"^{nick}\s+(?:crasu|cta[bв6]|stav)[A-Za-zА-Яа-яЁё]*?(?P<amount>\d{{3,}})[A-Za-zА-Яа-яЁё]*\s+(?:ва[-\s]?банк\w*|банк\w*|bank\w*)",
                    flags,
                ),
                confidence=0.86,
                canonical_action="bets",
                status_flag="all_in",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_all_in",
                event_type="is_all_in",
                regex=re.compile(rf"^{nick}\s+(?:ид\w+\s+)?{f_allin}(?:\s+{_AMOUNT_PATTERN}\b)?", flags),
                confidence=0.86,
                canonical_action="is all-in",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_raises_to_glued_ocr",
                event_type="raises_to",
                regex=re.compile(
                    rf"^{nick}\s+nop[bp][A-Za-zА-Яа-яЁё]*?(?:g0|go|do|to|po|ro|ao|a0)(?P<amount>\d{{3,}})\b",
                    flags,
                ),
                confidence=0.84,
                canonical_action="raises to",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_raises_to",
                event_type="raises_to",
                regex=re.compile(rf"^{nick}\s+{f_raise}\s+(?:до|to|do|ao|a0|po|go|ro|no|70)\s+{_AMOUNT_PATTERN}\b", flags),
                confidence=0.89,
                canonical_action="raises to",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_calls",
                event_type="calls",
                regex=re.compile(rf"^{nick}\s+{f_call}(?:\s+{_AMOUNT_PATTERN}\b)?", flags),
                confidence=0.84,
                canonical_action="calls",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_checks",
                event_type="checks",
                regex=re.compile(rf"^{nick}\s+(?:дела\w+\s+{f_check}|{f_check}|{f_check_ocr}|checks?)", flags),
                confidence=0.87,
                canonical_action="checks",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_bets",
                event_type="bets",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{_AMOUNT_PATTERN}\b", flags),
                confidence=0.84,
                canonical_action="bets",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_raises_to_no_nick",
                event_type="raises_to",
                regex=re.compile(rf"(?:{f_raise}\s+(?:до|to|do|ao|a0|po|go|ro|no|70)\s+{_AMOUNT_PATTERN}\b)", flags),
                confidence=0.66,
                canonical_action="raises to",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_calls_no_nick",
                event_type="calls",
                regex=re.compile(rf"(?:{f_call}(?:\s+{_AMOUNT_PATTERN}\b)?)", flags),
                confidence=0.62,
                canonical_action="calls",
                allow_unknown_nick=True,
            ),
            PatternSpec(
                name="player_folds_no_nick",
                event_type="folds",
                regex=re.compile(rf"(?:{f_fold})", flags),
                confidence=0.6,
                canonical_action="folds",
                allow_unknown_nick=True,
            ),
            PatternSpec(
                name="player_checks_no_nick",
                event_type="checks",
                regex=re.compile(rf"(?:{f_check}|{f_check_ocr}|checks?)", flags),
                confidence=0.6,
                canonical_action="checks",
                allow_unknown_nick=True,
            ),
            PatternSpec(
                name="player_bets_no_nick",
                event_type="bets",
                regex=re.compile(rf"(?:{f_stavit}\s+{_AMOUNT_PATTERN}\b)", flags),
                confidence=0.62,
                canonical_action="bets",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_folds",
                event_type="folds",
                regex=re.compile(rf"^{nick}\s+{f_fold}", flags),
                confidence=0.9,
                canonical_action="folds",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_doesnt_show",
                event_type="doesnt_show_hand",
                regex=re.compile(rf"^{nick}\s+(?:(?:не|ne)\s+{f_show}\w*\s+карт\w*|doesn'?t\s+show)", flags),
                confidence=0.87,
                canonical_action="doesn't show hand",
                street="showdown",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_show_payload",
                event_type="shows",
                regex=re.compile(rf"^{nick}\s+{f_show}\w*\s+(?P<show_payload>.+)$", flags),
                confidence=0.82,
                canonical_action="shows",
                street="showdown",
                expects_nick=True,
                expects_cards=True,
            ),
            PatternSpec(
                name="player_doesnt_show_no_nick",
                event_type="doesnt_show_hand",
                regex=re.compile(rf"(?:не\s+{f_show}\w*\s+карт\w*|doesn'?t\s+show)", flags),
                confidence=0.66,
                canonical_action="doesn't show hand",
                street="showdown",
                allow_unknown_nick=True,
            ),
            PatternSpec(
                name="player_show_payload_no_nick",
                event_type="shows",
                regex=re.compile(rf"(?:{f_show}\w*\s+(?P<show_payload>.+)$)", flags),
                confidence=0.68,
                canonical_action="shows",
                street="showdown",
                allow_unknown_nick=True,
                expects_cards=True,
            ),
            PatternSpec(
                name="collected_main_with_hand",
                event_type="collected_main_pot_with_hand",
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from)\s+{f_main}\s+(?:с\s+комбинац\w+\s+|with\s+)(?P<hand_name>.+)$", flags),
                confidence=0.9,
                canonical_action="collected from main pot",
                street="showdown",
                pot_type="main",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_main",
                event_type="collected_main_pot",
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from)\s+{f_main}", flags),
                confidence=0.9,
                canonical_action="collected from main pot",
                street="showdown",
                pot_type="main",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_side",
                event_type="collected_side_pot",
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from|n3)\s+{f_side}", flags),
                confidence=0.9,
                canonical_action="collected from side pot",
                street="showdown",
                pot_type="side",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_side_with_hand",
                event_type="collected_side_pot",
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from|n3)\s+{f_side}\s+(?:с\s+комбинац\w+\s+|with\s+)(?P<hand_name>.+)$", flags),
                confidence=0.88,
                canonical_action="collected from side pot",
                street="showdown",
                pot_type="side",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_main_no_nick",
                event_type="collected_main_pot",
                regex=re.compile(rf"(?:{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from)\s+{f_main})", flags),
                confidence=0.72,
                canonical_action="collected from main pot",
                street="showdown",
                pot_type="main",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_side_no_nick",
                event_type="collected_side_pot",
                regex=re.compile(rf"(?:{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from|n3)\s+{f_side})", flags),
                confidence=0.72,
                canonical_action="collected from side pot",
                street="showdown",
                pot_type="side",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_generic",
                event_type="collected_main_pot",
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.78,
                canonical_action="collected from main pot",
                street="showdown",
                pot_type="main",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="collected_generic_no_nick",
                event_type="collected_main_pot",
                regex=re.compile(rf"(?:{f_win}\s+{_AMOUNT_PATTERN})", flags),
                confidence=0.64,
                canonical_action="collected from main pot",
                street="showdown",
                pot_type="main",
                allow_unknown_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="blinds_set",
                event_type="blinds_set",
                regex=re.compile(r"(?:ставк\w*|блайнд\w*|blind\w*)\s*(?P<sb>\d[\d\s.,]*)\s*/\s*(?P<bb>\d[\d\s.,]*)", flags),
                confidence=0.9,
                canonical_action="blinds set",
            ),
            PatternSpec(
                name="ante_set",
                event_type="ante_set",
                regex=re.compile(rf"(?:\bante\b|анте|aite|aire|ane)\s*[:\-]?\s*(?P<ante>\d[\d\s.,]*)\b", flags),
                confidence=0.86,
                canonical_action="ante set",
            ),
        ]
        return patterns

    def _parse_line(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Dict[str, str],
    ) -> Dict[str, Any]:
        for spec in self._patterns:
            match = spec.regex.search(normalized_line)
            if not match:
                continue
            if spec.event_type == "hole_cards_dealt":
                # Service line for this stage: keep as non-canonical noise.
                continue
            gd = match.groupdict()

            amount = self._parse_amount(gd.get("amount"))
            normalized_amount_candidate = amount
            raw_amount_candidate = None
            amount_resolution_source = "normalized_pattern"
            if spec.event_type == "uncalled_bet_returned":
                # The OCR token normalizer can legitimately repair
                # ``CcTaBky1`` to ``ставку`` while swallowing the glued
                # leading group of ``1 596``.  Recover only the explicit final
                # numeric grouping from the same raw settlement observation.
                # This never invents a return or derives one from pot math.
                raw_tail_amount = self._parse_amount_from_tail(raw_line)
                if raw_tail_amount is not None and raw_tail_amount > 0:
                    raw_amount_candidate = int(raw_tail_amount)
                    if amount != raw_tail_amount:
                        amount = int(raw_tail_amount)
                        amount_resolution_source = "raw_settlement_tail_grouping"
            hand_id = gd.get("hand_id")
            blind_small = self._parse_amount(gd.get("sb"))
            blind_big = self._parse_amount(gd.get("bb"))
            ante = self._parse_amount(gd.get("ante"))
            hand_name = self._clean_inline_text(gd.get("hand_name"))
            show_payload = self._clean_inline_text(gd.get("show_payload"))

            nick_raw = self._clean_nick(gd.get("nick"))
            nick_resolved = None
            has_explicit_actor = bool(nick_raw)
            if not has_explicit_actor and spec.event_type == "posts_ante":
                inferred_local_actor = self._infer_posts_ante_actor_from_context(
                    normalized_line=normalized_line,
                    match_start=int(match.start()),
                    known_nicks=known_nicks,
                )
                if inferred_local_actor:
                    nick_raw = inferred_local_actor
                    nick_resolved = inferred_local_actor
                    has_explicit_actor = True
            if nick_raw:
                if nick_resolved is None:
                    nick_resolved = self._resolve_known_nick(nick_raw, known_nicks)
                if nick_resolved is None and (spec.allow_unknown_nick or not known_nicks):
                    nick_resolved = nick_raw
            if known_nicks and nick_resolved is None:
                # Normalization repairs poker verbs, but it can also turn a
                # perfectly readable nickname into a generic poker word
                # (for example ``kapt...`` -> ``карты``).  Prefer an
                # exact actor token from the retained source row before any
                # fuzzy search in normalized text.
                inferred_known = None
                if spec.event_type not in {
                    "posts_small_blind",
                    "posts_big_blind",
                }:
                    inferred_known = self._find_exact_known_nick_in_raw_line(
                        raw_line, known_nicks
                    )
                if inferred_known is None:
                    inferred_known = self._find_known_nick_in_line(
                        normalized_line, known_nicks
                    )
                if inferred_known:
                    nick_resolved = inferred_known
                    if not nick_raw:
                        nick_raw = inferred_known

            street = spec.street or self.current_street
            if spec.event_type == "hand_start":
                self.current_hand_id = str(hand_id or self.current_hand_id or "")
                street = "preflop"
                self.current_street = "preflop"
            elif spec.event_type == "hole_cards_dealt":
                self.current_street = "preflop"
            elif spec.event_type == "street_flop":
                self.current_street = "flop"
            elif spec.event_type == "street_turn":
                self.current_street = "turn"
            elif spec.event_type == "street_river":
                self.current_street = "river"
            elif spec.event_type in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand", "doesnt_show_hand", "shows"}:
                street = "showdown"

            cards = self._parse_cards(show_payload or normalized_line) if spec.expects_cards else []
            if cards and spec.event_type == "shows":
                event_type = "shows_hand"
            else:
                event_type = spec.event_type

            if event_type == "shows_hand" and not hand_name and show_payload:
                payload_wo_cards = self._strip_cards_from_text(show_payload)
                hand_name = payload_wo_cards or hand_name

            if event_type == "posts_ante":
                has_stavit_like = self._has_stavit_like_token(normalized_line)
                has_ante_like = self._has_ante_like_token(normalized_line)
                if not (has_explicit_actor and amount is not None and has_stavit_like and has_ante_like):
                    continue

            unresolved_nick = bool(spec.expects_nick and nick_raw and nick_resolved is None and known_nicks and not spec.allow_unknown_nick)
            confidence = float(spec.confidence)
            if spec.expects_amount and amount is not None:
                confidence += 0.04
            if spec.expects_amount and amount is None:
                confidence -= 0.16
            if unresolved_nick:
                confidence -= 0.2
            confidence = max(0.0, min(1.0, confidence))

            return {
                "event_type": event_type,
                "pattern_name": spec.name,
                "raw_line": raw_line,
                "normalized_line": normalized_line,
                "nick_raw": nick_raw,
                "nick_resolved": nick_resolved,
                "amount": amount,
                "normalized_amount_candidate": normalized_amount_candidate,
                "raw_amount_candidate": raw_amount_candidate,
                "amount_resolution_source": amount_resolution_source,
                "hand_id": str(hand_id) if hand_id else (self.current_hand_id or None),
                "street": street,
                "cards": cards,
                "hand_name": hand_name,
                "blind_small": blind_small,
                "blind_big": blind_big,
                "ante": ante,
                "pot_type": spec.pot_type,
                "status_flag": (
                    "all_in"
                    if event_type
                    in {"calls", "raises_to", "bets", "is_all_in"}
                    and self._has_all_in_signal(raw_line, normalized_line)
                    else spec.status_flag
                ),
                "parse_confidence": round(confidence, 4),
                "canonical_action": spec.canonical_action,
                "unmatched_reason": None,
                "probable_intent": spec.canonical_action,
                "allow_unknown_nick": bool(spec.allow_unknown_nick),
            }

        return self._build_unmatched_event(raw_line=raw_line, normalized_line=normalized_line, known_nicks=known_nicks)

    def _build_unmatched_event(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        unmatched_reason = self._classify_unmatched_reason(normalized_line, known_nicks=known_nicks)
        probable_intent = self._infer_probable_intent(normalized_line)
        return {
            "event_type": "unmatched",
            "pattern_name": "unmatched",
            "raw_line": raw_line,
            "normalized_line": normalized_line,
            "nick_raw": None,
            "nick_resolved": None,
            "amount": None,
            "hand_id": self.current_hand_id,
            "street": self.current_street,
            "cards": [],
            "hand_name": None,
            "blind_small": None,
            "blind_big": None,
            "ante": None,
            "pot_type": None,
            "status_flag": None,
            "parse_confidence": 0.0,
            "canonical_action": "",
            "unmatched_reason": unmatched_reason,
            "probable_intent": probable_intent,
            "allow_unknown_nick": False,
        }

    def _init_forced_bet_parse_context(self) -> Dict[str, Any]:
        postflop_street = str(self.current_street or "").strip().lower()
        if postflop_street not in {"flop", "turn", "river"}:
            postflop_street = None
        return {
            "ante_run_length": 0,
            "after_ante_phase": False,
            "expected_forced_bet": None,
            "small_blind_seen": False,
            "big_blind_seen": False,
            "preflop_window_active": False,
            "preflop_action_seen": False,
            "postflop_state_active": bool(postflop_street),
            "postflop_street": postflop_street,
            "postflop_bet_open": False,
            "postflop_current_highest_bet": None,
            "postflop_all_in_actors": set(),
            "postflop_all_in_seen_on_street": False,
            "postflop_pending_all_in_resolution": False,
            "postflop_hand_closed": False,
        }

    def _update_forced_bet_parse_context(
        self,
        context: Dict[str, Any],
        parsed: Dict[str, Any],
        *,
        parsed_candidate: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(context, dict):
            return
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if not event_type:
            self._update_narrow_postflop_call_context(
                context=context,
                parsed=parsed,
                parsed_candidate=parsed_candidate,
            )
            return
        if event_type == "posts_ante":
            if bool(context.get("preflop_window_active")):
                # Next ante cycle signals previous hand already closed.
                context["preflop_window_active"] = False
                context["preflop_action_seen"] = False
                context["small_blind_seen"] = False
                context["big_blind_seen"] = False
                context["expected_forced_bet"] = "posts_small_blind"
            context["ante_run_length"] = int(context.get("ante_run_length", 0) or 0) + 1
            if (
                int(context.get("ante_run_length", 0) or 0) >= 2
                and not bool(context.get("small_blind_seen"))
                and not bool(context.get("big_blind_seen"))
            ):
                context["after_ante_phase"] = True
                if not context.get("expected_forced_bet"):
                    context["expected_forced_bet"] = "posts_small_blind"
            self._update_narrow_postflop_call_context(
                context=context,
                parsed=parsed,
                parsed_candidate=parsed_candidate,
            )
            return

        if event_type in {"posts_small_blind", "posts_big_blind"}:
            context["after_ante_phase"] = True
            if event_type == "posts_small_blind":
                context["small_blind_seen"] = True
                context["expected_forced_bet"] = "posts_big_blind"
            else:
                context["big_blind_seen"] = True
                if bool(context.get("small_blind_seen")):
                    context["expected_forced_bet"] = None
                    context["after_ante_phase"] = False
                    context["preflop_window_active"] = True
                    context["preflop_action_seen"] = False
            context["ante_run_length"] = 0
            self._update_narrow_postflop_call_context(
                context=context,
                parsed=parsed,
                parsed_candidate=parsed_candidate,
            )
            return

        if event_type in {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"} and bool(context.get("preflop_window_active")):
            context["preflop_action_seen"] = True

        if event_type in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
            context["preflop_window_active"] = False
            context["preflop_action_seen"] = False

        if event_type not in {"unmatched", "ignore"}:
            context["ante_run_length"] = 0

        if event_type in {"hand_start", "new_hand", "hole_cards_dealt", "street_flop", "street_turn", "street_river"}:
            context["after_ante_phase"] = False
            context["expected_forced_bet"] = None
            context["preflop_window_active"] = False
            context["preflop_action_seen"] = False
            if event_type in {"hand_start", "new_hand"}:
                context["small_blind_seen"] = False
                context["big_blind_seen"] = False

        self._update_narrow_postflop_call_context(
            context=context,
            parsed=parsed,
            parsed_candidate=parsed_candidate,
        )

    def _apply_forced_bet_context(
        self,
        *,
        parsed: Dict[str, Any],
        raw_line: str,
        normalized_line: str,
        known_nicks: Dict[str, str],
        parse_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        out = dict(parsed or {})
        event_type = str(out.get("event_type") or "").strip().lower()
        if not event_type:
            return out

        if event_type == "unmatched":
            repaired = self._try_parse_contextual_blind_event(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
                parse_context=parse_context,
            )
            if repaired:
                return repaired
            return out

        if event_type == "hole_cards_dealt":
            return self._build_unmatched_event(raw_line=raw_line, normalized_line=normalized_line, known_nicks=known_nicks)

        if event_type == "ante_set":
            repaired = self._try_repair_ante_set_as_posts_ante(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
                parse_context=parse_context,
                parsed_ante=_safe_int(out.get("ante")),
                parsed_has_actor=bool(str(out.get("nick_resolved") or out.get("nick_raw") or "").strip()),
            )
            if repaired:
                return repaired
            return out

        action_types = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
        result_types = {"uncalled_bet_returned", "collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}
        allow_narrow_postflop_check = self._allow_narrow_postflop_check(parsed=out)
        allow_narrow_postflop_bet = self._allow_narrow_postflop_bet(parsed=out, parse_context=parse_context)
        allow_narrow_postflop_call = self._allow_narrow_postflop_call(parsed=out, parse_context=parse_context)
        allow_narrow_postflop_raise_to = self._allow_narrow_postflop_raise_to(parsed=out, parse_context=parse_context)
        allow_narrow_postflop_all_in = self._allow_narrow_postflop_all_in(parsed=out, parse_context=parse_context)
        if (
            event_type in action_types | result_types
            and not bool(parse_context.get("preflop_window_active"))
            and not (
                allow_narrow_postflop_check
                or allow_narrow_postflop_bet
                or allow_narrow_postflop_call
                or allow_narrow_postflop_raise_to
                or allow_narrow_postflop_all_in
            )
        ):
            return self._build_unmatched_event(raw_line=raw_line, normalized_line=normalized_line, known_nicks=known_nicks)

        if event_type not in {"posts_small_blind", "posts_big_blind"}:
            return out

        actor = str(out.get("nick_resolved") or out.get("nick_raw") or "").strip()
        amount = _safe_int(out.get("amount"))
        has_blind_like = self._has_blind_like_token(normalized_line)
        has_stavit_like = self._has_stavit_like_token(normalized_line)
        if not actor or amount is None:
            repaired = self._try_parse_contextual_blind_event(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
                parse_context=parse_context,
            )
            if repaired:
                return repaired
            return self._build_unmatched_event(raw_line=raw_line, normalized_line=normalized_line, known_nicks=known_nicks)
        if not has_blind_like and not has_stavit_like:
            repaired = self._try_parse_contextual_blind_event(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
                parse_context=parse_context,
            )
            if repaired:
                return repaired
            return self._build_unmatched_event(raw_line=raw_line, normalized_line=normalized_line, known_nicks=known_nicks)

        expected = str(parse_context.get("expected_forced_bet") or "").strip().lower()
        confidence = float(out.get("parse_confidence") or 0.0)
        if expected and expected == event_type:
            confidence += 0.06
        elif expected and expected != event_type:
            confidence -= 0.08
        out["parse_confidence"] = round(max(0.0, min(1.0, confidence)), 4)
        self._attach_split_blind_rejection(
            out,
            raw_line=raw_line,
            normalized_line=normalized_line,
            known_nicks=known_nicks,
        )
        return out

    def _attach_split_blind_rejection(
        self,
        event: Dict[str, Any],
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Dict[str, str],
    ) -> None:
        """Record the discarded nickname-tail candidate from a repaired wrap."""

        if "|" not in str(raw_line or ""):
            return
        actor = str(event.get("nick_resolved") or event.get("nick_raw") or "").strip()
        accepted = _safe_int(event.get("amount"))
        left = self._normalize_line(str(raw_line).split("|", 1)[0])
        rejected = self._parse_amount_from_tail(left)
        if not actor or rejected is None or rejected == accepted:
            return
        matches = contamination_matches(rejected, [actor, *known_nicks.values()])
        if not matches:
            return
        event["blind_defensive_evidence"] = {
            "raw_candidate": int(rejected),
            "candidate_source": "split_left_contextual_tail",
            "candidate_normalized_line": left,
            "candidate_confidence_before_guard": 0.78,
            "valid_blind_level": is_valid_blind_value(rejected),
            "contamination_match": matches[0],
            "state": "rejected",
            "reason": "cross_roi_contamination_suspected",
            "accepted_amount": accepted,
            "accepted_source": "reconstructed_full_chat_line",
            "source_roi": "chat.chat_log",
            "api_calls": 0,
        }

    def _allow_narrow_postflop_check(self, *, parsed: Dict[str, Any]) -> bool:
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if event_type != "checks":
            return False
        street = str((parsed or {}).get("street") or self.current_street or "").strip().lower()
        if street not in {"flop", "turn", "river"}:
            return False
        actor = str((parsed or {}).get("nick_resolved") or (parsed or {}).get("nick_raw") or "").strip()
        if not actor:
            return False
        return True

    def _allow_narrow_postflop_bet(self, *, parsed: Dict[str, Any], parse_context: Dict[str, Any]) -> bool:
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if event_type != "bets":
            return False
        actor = str((parsed or {}).get("nick_resolved") or (parsed or {}).get("nick_raw") or "").strip()
        if not actor:
            return False
        amount = _safe_int((parsed or {}).get("amount"))
        if amount is None:
            return False
        if not isinstance(parse_context, dict):
            return False
        if bool(parse_context.get("postflop_hand_closed")):
            return False
        if not bool(parse_context.get("postflop_state_active")):
            return False
        street = str(
            (parsed or {}).get("street")
            or parse_context.get("postflop_street")
            or self.current_street
            or ""
        ).strip().lower()
        if street not in {"flop", "turn", "river"}:
            return False
        tracked_street = str(parse_context.get("postflop_street") or "").strip().lower()
        if tracked_street and street != tracked_street:
            return False
        if bool(parse_context.get("postflop_bet_open")):
            return False
        return True

    def _allow_narrow_postflop_call(self, *, parsed: Dict[str, Any], parse_context: Dict[str, Any]) -> bool:
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if event_type != "calls":
            return False
        actor = str((parsed or {}).get("nick_resolved") or (parsed or {}).get("nick_raw") or "").strip()
        if not actor:
            return False
        if not isinstance(parse_context, dict):
            return False
        if bool(parse_context.get("postflop_hand_closed")):
            return False
        if not bool(parse_context.get("postflop_state_active")):
            return False
        street = str(
            (parsed or {}).get("street")
            or parse_context.get("postflop_street")
            or self.current_street
            or ""
        ).strip().lower()
        if street not in {"flop", "turn", "river"}:
            return False
        tracked_street = str(parse_context.get("postflop_street") or "").strip().lower()
        if tracked_street and street != tracked_street:
            return False
        if not bool(parse_context.get("postflop_bet_open")):
            return False
        return True

    def _allow_narrow_postflop_raise_to(self, *, parsed: Dict[str, Any], parse_context: Dict[str, Any]) -> bool:
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if event_type != "raises_to":
            return False
        actor = str((parsed or {}).get("nick_resolved") or (parsed or {}).get("nick_raw") or "").strip()
        if not actor:
            return False
        amount = _safe_int((parsed or {}).get("amount"))
        if amount is None:
            return False
        if not isinstance(parse_context, dict):
            return False
        if bool(parse_context.get("postflop_hand_closed")):
            return False
        if not bool(parse_context.get("postflop_state_active")):
            return False
        street = str(
            (parsed or {}).get("street")
            or parse_context.get("postflop_street")
            or self.current_street
            or ""
        ).strip().lower()
        if street not in {"flop", "turn", "river"}:
            return False
        tracked_street = str(parse_context.get("postflop_street") or "").strip().lower()
        if tracked_street and street != tracked_street:
            return False
        if not bool(parse_context.get("postflop_bet_open")):
            return False
        tracked_highest = _safe_int(parse_context.get("postflop_current_highest_bet"))
        if tracked_highest is not None and int(amount) <= int(tracked_highest):
            return False
        return True

    def _allow_narrow_postflop_all_in(self, *, parsed: Dict[str, Any], parse_context: Dict[str, Any]) -> bool:
        event_type = str((parsed or {}).get("event_type") or "").strip().lower()
        if event_type != "is_all_in":
            return False
        actor = str((parsed or {}).get("nick_resolved") or (parsed or {}).get("nick_raw") or "").strip()
        if not actor:
            return False
        amount = _safe_int((parsed or {}).get("amount"))
        if amount is None:
            return False
        if not isinstance(parse_context, dict):
            return False
        if bool(parse_context.get("postflop_hand_closed")):
            return False
        if not bool(parse_context.get("postflop_state_active")):
            return False
        street = str(
            (parsed or {}).get("street")
            or parse_context.get("postflop_street")
            or self.current_street
            or ""
        ).strip().lower()
        if street not in {"flop", "turn", "river"}:
            return False
        tracked_street = str(parse_context.get("postflop_street") or "").strip().lower()
        if tracked_street and street != tracked_street:
            return False
        all_in_actors = parse_context.get("postflop_all_in_actors")
        if isinstance(all_in_actors, set) and actor in all_in_actors:
            return False
        if int(amount) <= 0:
            return False
        return True

    def _reset_narrow_postflop_call_context(self, context: Dict[str, Any]) -> None:
        if not isinstance(context, dict):
            return
        context["postflop_state_active"] = False
        context["postflop_street"] = None
        context["postflop_bet_open"] = False
        context["postflop_current_highest_bet"] = None
        context["postflop_all_in_actors"] = set()
        context["postflop_all_in_seen_on_street"] = False
        context["postflop_pending_all_in_resolution"] = False
        context["postflop_hand_closed"] = False

    def _update_narrow_postflop_call_context(
        self,
        *,
        context: Dict[str, Any],
        parsed: Dict[str, Any],
        parsed_candidate: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(context, dict):
            return
        observed = parsed_candidate if isinstance(parsed_candidate, dict) else (parsed or {})
        observed_event_type = str((observed or {}).get("event_type") or "").strip().lower()
        observed_street = str((observed or {}).get("street") or "").strip().lower()
        observed_actor = str((observed or {}).get("nick_resolved") or (observed or {}).get("nick_raw") or "").strip()

        if observed_event_type in {"hand_start", "new_hand", "posts_ante"}:
            self._reset_narrow_postflop_call_context(context)
            return

        if observed_event_type in {
            "collected_main_pot",
            "collected_side_pot",
            "collected_main_pot_with_hand",
            "wins_main_pot",
            "wins_side_pot",
        }:
            context["postflop_hand_closed"] = True
            context["postflop_bet_open"] = False
            context["postflop_current_highest_bet"] = None
            context["postflop_pending_all_in_resolution"] = False
            context["postflop_state_active"] = False
            context["postflop_street"] = None
            return

        if observed_event_type in {"street_flop", "street_turn", "street_river"}:
            street_map = {
                "street_flop": "flop",
                "street_turn": "turn",
                "street_river": "river",
            }
            context["postflop_state_active"] = True
            context["postflop_street"] = street_map.get(observed_event_type)
            context["postflop_bet_open"] = False
            context["postflop_current_highest_bet"] = None
            context["postflop_all_in_actors"] = set()
            context["postflop_all_in_seen_on_street"] = False
            context["postflop_pending_all_in_resolution"] = False
            context["postflop_hand_closed"] = False
            return

        if not bool(context.get("postflop_state_active")):
            return
        active_street = str(context.get("postflop_street") or "").strip().lower()
        if active_street not in {"flop", "turn", "river"}:
            self._reset_narrow_postflop_call_context(context)
            return

        if observed_street and observed_street in {"flop", "turn", "river"} and observed_street != active_street:
            return

        observed_amount = _safe_int((observed or {}).get("amount"))
        if observed_event_type in {"bets", "raises_to"} and observed_actor and observed_amount is not None:
            context["postflop_bet_open"] = True
            current_highest = _safe_int(context.get("postflop_current_highest_bet"))
            if current_highest is None or int(observed_amount) > int(current_highest):
                context["postflop_current_highest_bet"] = int(observed_amount)
            return

        if observed_event_type == "is_all_in" and observed_actor and observed_amount is not None:
            all_in_actors = context.get("postflop_all_in_actors")
            if not isinstance(all_in_actors, set):
                all_in_actors = set()
                context["postflop_all_in_actors"] = all_in_actors
            all_in_actors.add(observed_actor)
            context["postflop_all_in_seen_on_street"] = True
            context["postflop_pending_all_in_resolution"] = True
            current_highest = _safe_int(context.get("postflop_current_highest_bet"))
            if current_highest is None or int(observed_amount) > int(current_highest):
                context["postflop_current_highest_bet"] = int(observed_amount)
            context["postflop_bet_open"] = True
            return

        if observed_event_type == "uncalled_bet_returned":
            context["postflop_bet_open"] = False
            context["postflop_current_highest_bet"] = None
            context["postflop_pending_all_in_resolution"] = False

    def _try_repair_ante_set_as_posts_ante(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Dict[str, str],
        parse_context: Dict[str, Any],
        parsed_ante: Optional[int] = None,
        parsed_has_actor: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(parse_context, dict):
            return None
        # Keep repair narrow: only during initial forced-bet block before blinds/actions.
        if bool(parse_context.get("small_blind_seen")) or bool(parse_context.get("big_blind_seen")):
            return None
        if bool(parse_context.get("preflop_window_active")) or bool(parse_context.get("preflop_action_seen")):
            return None

        line = str(normalized_line or "").strip()
        if not line:
            return None
        if not (self._has_stavit_like_token(line) and self._has_ante_like_token(line)):
            return None

        ante_post_re = re.compile(
            r"(?:[@©®]\s*)?(?P<nick>[A-Za-zА-Яа-я0-9_.!'*%-]{2,32})\s+"
            r"(?:(?:став\w*|cta[bв6]\w*|stav\w*|crasu\w*|crapu\w*|craeu\w*|ctasu\w*|erasu\w*|crapr\w*|crasi\w*|crasv\w*|crasur\w*)\s+"
            r"(?:анте\w*|ante\w*|aite\w*|ahte\w*|aire\w*|ane\w*|avte\w*|anre\w*|anret\w*|aute\w*|jante\w*|janze\w*|janre\w*|jantes?\w*|antes\w*|antey\w*|javte\w*)"
            r"|(?:став|cta[bв6]|stav|crasu|crapu|craeu|ctasu|erasu|crapr|crasi|crasv|crasur)\w*(?:анте|ante|aite|ahte|aire|ane|avte|anre|anret|aute|jante|janze|janre|jantes?|antes|antey|javte)\w*)"
            r"\s*(?:1\s+)?(?P<amount>\d{2,}[\d.,]*(?:\s\d{3})*)\b",
            re.IGNORECASE,
        )
        for match in ante_post_re.finditer(line):
            nick_raw = self._clean_nick(match.group("nick"))
            numeric_nick_raw: Optional[str] = None
            numeric_nick_resolved: Optional[str] = None
            should_try_numeric = (not bool(parsed_has_actor)) and int(parse_context.get("ante_run_length", 0) or 0) >= 1
            if not nick_raw and should_try_numeric:
                numeric_nick_raw, numeric_nick_resolved = self._resolve_numeric_actor_for_forced_ante(
                    nick_token=match.group("nick"),
                    known_nicks=known_nicks,
                )
                if numeric_nick_raw:
                    nick_raw = numeric_nick_raw
            if not nick_raw or self._looks_like_action_token(nick_raw):
                continue
            amount = int(parsed_ante) if parsed_ante is not None else self._parse_amount(match.group("amount"))
            if amount is None:
                continue

            is_numeric_actor = bool(re.fullmatch(r"\d+", nick_raw))
            if is_numeric_actor:
                if not known_nicks:
                    continue
                nick_resolved = numeric_nick_resolved or self._resolve_known_nick(nick_raw, known_nicks)
                if nick_resolved is None:
                    continue
            else:
                nick_resolved = self._resolve_known_nick(nick_raw, known_nicks) if known_nicks else nick_raw
                if nick_resolved is None and (not known_nicks):
                    nick_resolved = nick_raw

            confidence = 0.74
            if nick_resolved:
                confidence += 0.04
            if bool(parse_context.get("after_ante_phase")):
                confidence += 0.02
            confidence = max(0.0, min(0.92, confidence))

            return {
                "event_type": "posts_ante",
                "pattern_name": "posts_ante_from_ante_set",
                "raw_line": raw_line,
                "normalized_line": normalized_line,
                "nick_raw": nick_raw,
                "nick_resolved": nick_resolved,
                "amount": int(amount),
                "hand_id": self.current_hand_id,
                "street": "preflop",
                "cards": [],
                "hand_name": None,
                "blind_small": None,
                "blind_big": None,
                "ante": None,
                "pot_type": None,
                "status_flag": None,
                "parse_confidence": round(confidence, 4),
                "canonical_action": "posts ante",
                "unmatched_reason": None,
                "probable_intent": "posts ante",
                "allow_unknown_nick": bool(not known_nicks),
            }
        return None

    def _resolve_numeric_actor_for_forced_ante(
        self,
        *,
        nick_token: Optional[str],
        known_nicks: Dict[str, str],
    ) -> Tuple[Optional[str], Optional[str]]:
        # Keep this gate strict and local: numeric-only actors are accepted
        # only for forced ante repair and only when they resolve to known nicks.
        if not known_nicks:
            return None, None
        token = str(nick_token or "").strip()
        if not token:
            return None, None
        token = re.sub(r"^[\s@©®>\|=\-\.\)\(\[\]]+", "", token)
        token = token.strip(" ,.:;|[]()'\"")
        if not re.fullmatch(r"\d{4,16}", token):
            return None, None
        resolved = self._resolve_known_nick(token, known_nicks)
        if not resolved:
            # Fallback for seat OCR drift like "mee22041992.": compare digit tails only.
            for known_name in known_nicks.values():
                name_str = str(known_name or "").strip()
                if not name_str:
                    continue
                digits = "".join(re.findall(r"\d+", name_str))
                if len(digits) >= 4 and digits == token:
                    resolved = name_str
                    break
        if not resolved:
            return None, None
        return token, resolved

    def _try_parse_contextual_blind_event(
        self,
        *,
        raw_line: str,
        normalized_line: str,
        known_nicks: Dict[str, str],
        parse_context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not bool(parse_context.get("after_ante_phase")):
            return None
        line = str(normalized_line or "").strip()
        if not line:
            return None
        if self._has_ante_like_token(line):
            return None

        amount = self._parse_amount_from_tail(line)
        if amount is None:
            return None

        has_blind_like = self._has_blind_like_token(line)
        has_stavit_like = self._has_stavit_like_token(line)
        has_small_like = self._has_small_blind_like_token(line)
        has_big_like = self._has_big_blind_like_token(line)
        expected = str(parse_context.get("expected_forced_bet") or "").strip().lower()

        event_type: Optional[str] = None
        if has_small_like:
            event_type = "posts_small_blind"
        elif has_big_like:
            event_type = "posts_big_blind"
        elif expected in {"posts_small_blind", "posts_big_blind"} and (has_blind_like or has_stavit_like):
            event_type = expected
        elif expected in {"posts_small_blind", "posts_big_blind"} and int(parse_context.get("ante_run_length", 0) or 0) >= 6:
            # Soft fallback: after a full ante block, actor+amount-only line may be a split blind tail.
            event_type = expected
        if event_type not in {"posts_small_blind", "posts_big_blind"}:
            return None

        nick_raw: Optional[str] = None
        nick_resolved: Optional[str] = None
        first_token = re.split(r"\s+", line, maxsplit=1)[0]
        first_token = self._clean_nick(first_token)
        if first_token and not self._looks_like_action_token(first_token):
            nick_raw = first_token
            nick_resolved = self._resolve_known_nick(first_token, known_nicks) or first_token
        if not nick_resolved and known_nicks:
            inferred = self._find_known_nick_in_line(line, known_nicks)
            if inferred:
                nick_resolved = inferred
                if not nick_raw:
                    nick_raw = inferred
        if not nick_resolved and not nick_raw:
            return None

        contamination = contamination_matches(amount, [nick_resolved, nick_raw, *known_nicks.values()])
        independent_amount = bool(
            self._has_blind_like_token(line)
            and re.search(rf"(?:блайнд\w*|blind\w*|6nai\w*)\D{{0,8}}{re.escape(str(amount))}\s*$", line, re.IGNORECASE)
        )
        if not is_valid_blind_value(amount) or (contamination and not independent_amount):
            rejected = self._build_unmatched_event(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            rejected["unmatched_reason"] = (
                "invalid_blind_level" if not is_valid_blind_value(amount)
                else "cross_roi_contamination_suspected"
            )
            rejected["probable_intent"] = "forced_blind_candidate_rejected"
            rejected["blind_defensive_evidence"] = {
                "raw_candidate": int(amount),
                "candidate_source": "contextual_tail",
                "candidate_confidence_before_guard": 0.78,
                "valid_blind_level": is_valid_blind_value(amount),
                "contamination_matches": contamination,
                "state": "rejected",
                "reason": rejected["unmatched_reason"],
                "source_roi": "chat.chat_log",
                "api_calls": 0,
            }
            return rejected

        confidence = 0.58
        if has_blind_like:
            confidence += 0.08
        if has_stavit_like:
            confidence += 0.05
        if has_small_like or has_big_like:
            confidence += 0.07
        if expected and event_type == expected:
            confidence += 0.08
        confidence = max(0.0, min(0.92, confidence))

        canonical_action = "posts small blind" if event_type == "posts_small_blind" else "posts big blind"
        return {
            "event_type": event_type,
            "pattern_name": f"{event_type}_contextual",
            "raw_line": raw_line,
            "normalized_line": normalized_line,
            "nick_raw": nick_raw,
            "nick_resolved": nick_resolved,
            "amount": int(amount),
            "hand_id": self.current_hand_id,
            "street": "preflop",
            "cards": [],
            "hand_name": None,
            "blind_small": None,
            "blind_big": None,
            "ante": None,
            "pot_type": None,
            "status_flag": None,
            "parse_confidence": round(confidence, 4),
            "canonical_action": canonical_action,
            "unmatched_reason": None,
            "probable_intent": canonical_action,
            "allow_unknown_nick": bool(not known_nicks),
        }

    def _extract_lines(
        self,
        raw_snapshot: str,
        normalized_snapshot: str,
        *,
        known_nicks: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, str]]:
        raw_source = raw_snapshot.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in raw_source:
            raw_source = _LINE_SPLIT_HINT_RE.sub("\n", raw_source)
        raw_lines = self._reconstruct_dealer_messages(raw_source)
        if not raw_lines:
            raw_lines = [ln.strip() for ln in raw_source.split("\n") if str(ln or "").strip()]
        if not raw_lines:
            raw_lines = [ln.strip() for ln in normalized_snapshot.split("\n") if str(ln or "").strip()]
        out: List[Dict[str, str]] = []
        seen: set[str] = set()
        for raw_line in raw_lines:
            normalized_line = self._normalize_line(raw_line)
            timestamp_candidates = self._split_timestamp_anchored_line(normalized_line)
            if not timestamp_candidates:
                timestamp_candidates = [normalized_line]
            for ts_cand in timestamp_candidates:
                candidates = self._split_merged_line(ts_cand)
                if not candidates:
                    candidates = [ts_cand]
                candidates = self._repair_split_blind_candidates(candidates, known_nicks=known_nicks)
                candidates = self._repair_split_ante_glue_candidates(candidates, known_nicks=known_nicks)
                for cand in candidates:
                    clean_line = self._normalize_line(cand)
                    if not clean_line:
                        continue
                    if self._drop_split_fragment(clean_line):
                        continue
                    if clean_line in seen:
                        continue
                    seen.add(clean_line)
                    out.append({"raw_line": raw_line.strip() or clean_line, "normalized_line": clean_line})
        return out

    def _repair_split_blind_candidates(
        self,
        candidates: List[str],
        *,
        known_nicks: Optional[Dict[str, str]],
    ) -> List[str]:
        """Rejoin a visual-line wrap before parsing numeric tails.

        Without this, ``nick314917 ... small | blind 150`` is split and the
        contextual fallback mistakes the nickname suffix for the amount.
        """

        items = [str(value or "").strip() for value in candidates if str(value or "").strip()]
        if len(items) < 2:
            return items
        output: List[str] = []
        index = 0
        while index < len(items):
            left = self._normalize_line(items[index])
            right = self._normalize_line(items[index + 1]) if index + 1 < len(items) else ""
            amount = self._parse_amount_from_tail(right)
            left_kind = (
                "small" if self._has_small_blind_like_token(left)
                else "big" if self._has_big_blind_like_token(left)
                else ""
            )
            actor = self._find_known_nick_in_line(left, known_nicks or {}) if known_nicks else None
            if (
                right
                and amount is not None
                and actor
                and left_kind
                and self._has_stavit_like_token(left)
                and self._has_blind_like_token(right)
            ):
                joined = self._normalize_line(f"{left} {right}")
                output.append(joined)
                index += 2
                continue
            output.append(items[index])
            index += 1
        return output

    def _reconstruct_dealer_messages(self, raw_source: str) -> List[str]:
        visual_lines = [str(ln or "").strip() for ln in str(raw_source or "").split("\n")]
        visual_lines = [ln for ln in visual_lines if ln]
        if not visual_lines:
            return []

        merged: List[str] = []
        for line in visual_lines:
            if self._line_starts_with_timestamp(line):
                merged.append(line)
                continue
            if merged:
                merged[-1] = f"{merged[-1]} {line}".strip()
            else:
                merged.append(line)
        return merged

    def _line_starts_with_timestamp(self, line: str) -> bool:
        return bool(_TIMESTAMP_LINE_START_RE.match(str(line or "").strip()))

    def _repair_split_ante_glue_candidates(
        self,
        candidates: List[str],
        *,
        known_nicks: Optional[Dict[str, str]],
    ) -> List[str]:
        items = [str(x or "").strip() for x in list(candidates or []) if str(x or "").strip()]
        if len(items) < 2 or not known_nicks:
            return items
        repaired: List[str] = []
        for idx in range(len(items) - 1):
            left = items[idx]
            right = items[idx + 1]
            rejoined = self._try_repair_split_ante_glue(left, right, known_nicks=known_nicks)
            if rejoined:
                repaired.append(rejoined)
        if not repaired:
            return items
        out = list(items)
        for line in repaired:
            if line not in out:
                out.append(line)
        return out

    def _try_repair_split_ante_glue(
        self,
        left_fragment: str,
        right_fragment: str,
        *,
        known_nicks: Dict[str, str],
    ) -> Optional[str]:
        left = self._normalize_line(left_fragment)
        right = self._normalize_line(right_fragment)
        if not left or not right:
            return None

        left_core = re.sub(r"^(?:\[?\d{1,2}[:°]\d{2}\]\s*)+", "", left, flags=re.IGNORECASE)
        left_core = re.sub(r"^[@©?]+", "", left_core, flags=re.IGNORECASE).strip()
        left_tokens = re.findall(r"[A-Za-zА-Яа-я0-9_.!'*%-]+", left_core, flags=re.IGNORECASE)
        if len(left_tokens) != 1:
            return None
        left_core = left_tokens[0]
        if len(left_core) < 8 or len(left_core) > 48:
            return None

        if _TIMESTAMP_ANCHOR_RE.search(right):
            return None
        if re.search(r"[A-Za-zА-Яа-я]{2,}", right, flags=re.IGNORECASE):
            return None

        amount_tail = re.sub(r"^[^\d]+", "", right)
        amount_tail = re.sub(r"[^\d\s.,]+$", "", amount_tail)
        amount_tail = re.sub(r"\s+", " ", amount_tail).strip()
        amount_match = re.fullmatch(r"(?:(?:1)\s+)?(?P<amt>\d{2,}(?:[\s.,]\d{3})*)", amount_tail)
        if not amount_match:
            return None
        amount_int = self._parse_amount(amount_match.group("amt"))
        if amount_int is None or amount_int < 10:
            return None

        left_low = left_core.lower()
        action_roots = ("став", "cta", "stav", "crasu", "crapu", "craeu", "ctasu", "erasu", "crapr", "crasi", "crasv", "crasur")
        action_start = -1
        for root in action_roots:
            pos = left_low.find(root)
            if pos >= 2 and (action_start < 0 or pos < action_start):
                action_start = pos
        if action_start < 2:
            return None
        nick_glued = self._clean_nick(left_core[:action_start])
        action_glued = str(left_core[action_start:] or "").strip()
        if not nick_glued or not action_glued:
            return None
        if not (self._has_stavit_like_token(action_glued) and self._has_ante_like_token(action_glued)):
            return None

        resolved_actor = self._resolve_known_nick(nick_glued, known_nicks)
        if not resolved_actor:
            resolved_actor = self._resolve_known_nick_for_ante_repair(nick_glued, known_nicks)
        if not resolved_actor:
            return None

        repaired = self._normalize_line(f"{resolved_actor} {action_glued} {amount_tail}")
        if not repaired:
            return None
        if _TIMESTAMP_ANCHOR_RE.search(repaired):
            return None
        if not (self._has_stavit_like_token(repaired) and self._has_ante_like_token(repaired)):
            return None
        if self._parse_amount(repaired) is None:
            return None

        posts_ante_pattern = next((p for p in self._patterns if p.name == "posts_ante"), None)
        if posts_ante_pattern is None:
            return None
        if not posts_ante_pattern.regex.search(repaired):
            return None
        return repaired

    def _resolve_known_nick_for_ante_repair(self, nick_glued: str, known_nicks: Dict[str, str]) -> Optional[str]:
        nick_key = self._normalize_nick_key(nick_glued)
        if not nick_key:
            return None
        # Keep fallback narrow: only for the ckanchik-family OCR drift seen in merged ante lines.
        if "kanchik" not in nick_key:
            return None
        best_name: Optional[str] = None
        best_score = 0.0
        for known_key, known_name in known_nicks.items():
            k = str(known_key or "")
            if not k or "kanchik" not in k:
                continue
            score = SequenceMatcher(a=nick_key, b=k).ratio()
            if "kanchik" in nick_key and "kanchik" in k:
                score += 0.15
            if score > best_score:
                best_score = score
                best_name = known_name
        if best_name and best_score >= 0.62:
            return best_name
        return None

    def _split_timestamp_anchored_line(self, line: str) -> List[str]:
        text = str(line or "").strip()
        if not text:
            return []
        anchors = list(_TIMESTAMP_ANCHOR_RE.finditer(text))
        # Keep existing single-line behavior when there is no strong evidence of merge.
        if len(anchors) < 2:
            return [text]
        split_points: List[int] = []
        for match in anchors:
            start = int(match.start())
            window = text[start : min(len(text), start + 96)]
            if _EVENT_ANCHOR_HINT_RE.search(window):
                split_points.append(start)
        if len(split_points) < 2:
            return [text]
        out: List[str] = []
        first_start = int(split_points[0])
        if first_start > 0:
            prefix = text[:first_start].strip(" ,;|")
            if prefix:
                out.append(prefix)
        for idx, start in enumerate(split_points):
            end = int(split_points[idx + 1]) if idx + 1 < len(split_points) else len(text)
            part = text[start:end].strip(" ,;|")
            if part:
                out.append(part)
        return out or [text]

    def _normalize_snapshot_input(self, text: str) -> str:
        out = str(text or "")
        for bad, good in self._mojibake_map.items():
            out = out.replace(bad, good)
        out = out.replace("\u00a0", " ")
        return out

    def _normalize_snapshot_text(self, text: str) -> str:
        text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in text:
            text = _LINE_SPLIT_HINT_RE.sub("\n", text)
        lines = [self._normalize_line(line) for line in text.split("\n")]
        return "\n".join([ln for ln in lines if ln])

    def _normalize_line(self, line: str) -> str:
        line = str(line or "").strip()
        if not line:
            return ""
        for bad, good in self._mojibake_map.items():
            line = line.replace(bad, good)
        line = re.sub(r"[`´’‘]+", "'", line)
        line = re.sub(r"[“”]+", '"', line)
        line = re.sub(r"[•·…]+", " ", line)
        line = re.sub(r"[{}<>]+", " ", line)
        line = re.sub(r"[_]{2,}", " ", line)
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"^[=\>\|\-]+\s*", "", line)
        line = re.sub(r"^\d+\]\s*", "", line)
        line = re.sub(r"^\d+\)\s*", "", line)
        line = _LEADING_TIMESTAMP_PREFIX_RE.sub("", line)
        line = self._normalize_ocr_tokens(line)
        line = re.sub(r"\s+(?=[,.;:)\]])", "", line)
        line = re.sub(r"(?<=[(\[])\s+", "", line)
        line = re.sub(r"(?<=\d)\s*[,.:]\s*(?=\d{3}\b)", " ", line)
        line = re.sub(r"(?<=\d)\s{2,}(?=\d)", " ", line)
        line = re.sub(r"\s+", " ", line)
        line = line.strip(" \t|")
        return line

    def _normalize_ocr_tokens(self, line: str) -> str:
        out = str(line or "")
        if not out:
            return ""
        lower = out.lower()
        for canonical, variants in self._token_keyword_variants.items():
            for variant in variants:
                token = str(variant or "").strip().lower()
                if not token or token == canonical:
                    continue
                if token in lower:
                    out = re.sub(rf"\b{re.escape(variant)}\w*\b", canonical, out, flags=re.IGNORECASE)
                    lower = out.lower()
        chunks = re.findall(r"\s+|[^\s]+", out)
        for idx, chunk in enumerate(chunks):
            if not chunk or chunk.isspace():
                continue
            mapped = self._map_token_by_similarity(chunk)
            if mapped:
                chunks[idx] = mapped
        out = "".join(chunks)
        return out

    def _map_token_by_similarity(self, token: str) -> Optional[str]:
        started = time.perf_counter() if self.enable_chat_performance_profile else 0.0
        cache_key = str(token or "")
        cache = type(self)._token_similarity_cache
        cache_hit = bool(self.enable_token_similarity_cache and cache_key in cache)
        if cache_hit:
            result = cache[cache_key]
            cache.move_to_end(cache_key)
        else:
            result = self._map_token_by_similarity_uncached(token)
            if self.enable_token_similarity_cache:
                cache[cache_key] = result
                cache.move_to_end(cache_key)
                while len(cache) > self.token_similarity_cache_max_entries:
                    cache.popitem(last=False)
        if self.enable_chat_performance_profile:
            cls = type(self)
            cls._token_similarity_profile_calls += 1
            cls._token_similarity_profile_hits += int(cache_hit)
            cls._token_similarity_profile_misses += int(not cache_hit)
            cls._token_similarity_profile_total_ms += (time.perf_counter() - started) * 1000.0
            cls._token_similarity_profile_seen.add(cache_key)
        return result

    def _map_token_by_similarity_uncached(self, token: str) -> Optional[str]:
        core = re.sub(r"^[^A-Za-zА-Яа-я0-9]+|[^A-Za-zА-Яа-я0-9]+$", "", str(token or ""))
        if not core:
            return None
        if re.fullmatch(r"\d[\d\s.,]*", core):
            return None
        if len(core) < 3:
            return None
        if re.search(r"[_@#]", core):
            return None
        norm = self._normalize_token_similarity_key(core)
        if not norm:
            return None
        best_word: Optional[str] = None
        best_score = 0.0
        for canonical, variants in self._token_keyword_variants.items():
            for variant in variants:
                variant_norm = self._normalize_token_similarity_key(variant)
                if not variant_norm:
                    continue
                score = SequenceMatcher(a=norm, b=variant_norm).ratio()
                if norm.startswith(variant_norm[: max(2, len(variant_norm) // 2)]):
                    score += 0.05
                if score > best_score:
                    best_score = score
                    best_word = canonical
        threshold = 0.86 if len(norm) <= 4 else 0.76
        if best_word and best_score >= threshold:
            return best_word
        return None

    @classmethod
    def get_token_similarity_performance_stats(cls) -> Dict[str, Any]:
        calls = int(cls._token_similarity_profile_calls)
        hits = int(cls._token_similarity_profile_hits)
        return {
            "calls": calls,
            "cache_enabled": bool(
                os.getenv("ENABLE_TOKEN_SIMILARITY_CACHE", "1").strip().lower()
                in {"1", "true", "yes", "on"}
            ),
            "cache_entries": len(cls._token_similarity_cache),
            "cache_hits": hits,
            "cache_misses": int(cls._token_similarity_profile_misses),
            "cache_hit_ratio": round(hits / calls, 6) if calls else 0.0,
            "unique_raw_tokens": len(cls._token_similarity_profile_seen),
            "repeated_raw_token_calls": max(0, calls - len(cls._token_similarity_profile_seen)),
            "total_ms": round(float(cls._token_similarity_profile_total_ms), 3),
            "mean_ms": round(float(cls._token_similarity_profile_total_ms) / calls, 6) if calls else 0.0,
        }

    @classmethod
    def reset_token_similarity_performance_stats(cls) -> None:
        cls._token_similarity_cache.clear()
        cls._token_similarity_profile_calls = 0
        cls._token_similarity_profile_hits = 0
        cls._token_similarity_profile_misses = 0
        cls._token_similarity_profile_total_ms = 0.0
        cls._token_similarity_profile_seen.clear()

    def _normalize_token_similarity_key(self, token: str) -> str:
        out = str(token or "").lower().replace("ё", "е")
        out = out.translate(self._confusable_latin_map)
        out = out.replace("0", "o").replace("1", "i").replace("7", "t")
        out = out.replace("5", "s").replace("6", "b").replace("8", "b")
        out = re.sub(r"[^a-z0-9]+", "", out)
        return out

    def _split_merged_line(self, line: str) -> List[str]:
        text = str(line or "").strip()
        if not text:
            return []
        parts = [text]
        splitters = (
            r"\s*(?:\|\||\||¦|;)\s*",
            r",\s+(?=(?:[^\s,:;]{2,24}\s+)?(?:став|cta|ра[з3]да|начина|уравн|call|повыш|raise|сбрас|fold|чек|check|выигр|win|показ|show|ante|анте|блайнд|blind|присоед|покида|вне\s+игр|снова\s+в\s+игр|резерв))",
            _EVENT_BOUNDARY_RE.pattern,
        )
        for splitter in splitters:
            next_parts: List[str] = []
            for part in parts:
                chunks = re.split(splitter, part, flags=re.IGNORECASE)
                for one in chunks:
                    one_clean = str(one or "").strip(" ,;|")
                    if one_clean:
                        next_parts.append(one_clean)
            parts = next_parts or parts
        out: List[str] = []
        for part in parts:
            compact = re.sub(r"\s+", " ", str(part or "")).strip(" ,;|")
            if compact:
                out.append(compact)
        return out

    def _drop_split_fragment(self, line: str) -> bool:
        text = str(line or "").strip().lower()
        if not text:
            return True
        # Dealer street rows are often only "Pas... Onon/Tepu/Pusep" while the
        # card continuation is temporarily unreadable.  Preserve the row so
        # the street hint layer, not this generic noise filter, decides it.
        if self._detect_street_marker_hint_sequence(line):
            return False
        # Keep service/chat candidates for pre-classification phase;
        # they are filtered safely before event mapping.
        if (
            self._line_class_system_reconnect_re.search(text)
            or self._line_class_system_waiting_re.search(text)
            or self._line_class_system_seat_status_re.search(text)
            or self._line_class_chat_hint_re.search(text)
        ):
            return False
        ts_mentions = re.findall(
            r"(?:\[\d{1,2}[:°]\d{2}\]\s*[@©]\s*[a-zа-я0-9_*.'!%-]{2,32})",
            text,
            flags=re.IGNORECASE,
        )
        if (
            len(ts_mentions) >= 2
            and not _EVENT_ANCHOR_HINT_RE.search(text)
            and not self._has_stavit_like_token(text)
            and not self._has_ante_like_token(text)
        ):
            # Repeated timestamp+nick chunks without action anchors are usually
            # OCR carry-over tails and add parser noise.
            return True
        if re.fullmatch(r"(?:\[\d{1,2}[:°]\d{2}\]|(?:\d{1,2}[:°]\d{2}\]))\s*[@©]?\s*[a-zа-я0-9_*.'!%-]{2,32}", text):
            return True
        if _TIMESTAMP_ANCHOR_RE.search(text) and not _EVENT_ANCHOR_HINT_RE.search(text):
            if not re.search(r"\d[\d\s.,]*", text):
                return True
        if not _EVENT_ANCHOR_HINT_RE.search(text) and not re.search(r"\d[\d\s.,]*", text):
            return True
        if re.fullmatch(r"[\[\]\(\)\-_=+.,:;|]+", text):
            return True
        has_keyword = any(h in text for h in self._keyword_hints)
        has_amount = bool(re.search(r"\d[\d\s.,]*", text))
        tokens = [tok for tok in re.findall(r"[a-zа-я0-9_]+", text, flags=re.IGNORECASE) if tok]
        letters = sum(1 for ch in text if ch.isalpha())
        digits = sum(1 for ch in text if ch.isdigit())
        if len(text) <= 3 and not has_amount:
            return True
        if not has_keyword and not has_amount and len(tokens) <= 3:
            return True
        if not has_keyword and has_amount and len(tokens) <= 3:
            return True
        if not has_keyword and len(tokens) <= 2:
            return True
        if digits > 0 and letters == 0 and len(text) <= 6:
            return True
        return False

    def _prepare_known_nicks(self, known_nicks_map: Optional[Dict[int, str]]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        if not isinstance(known_nicks_map, dict):
            return out
        for _seat, nick in known_nicks_map.items():
            nick_str = str(nick or "").strip()
            if not nick_str:
                continue
            key = self._normalize_nick_key(nick_str)
            if key:
                out[key] = nick_str
        return out

    def _clean_nick(self, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        nick = str(value).strip()
        if not nick:
            return None
        nick = re.sub(r"^[\s>\|=\-\d\.\)\(\[\]]+", "", nick)
        nick = re.sub(
            r"\s+(?:став\w*|уравн\w*|повыш\w*|сбрас\w*|чек\w*|выигр\w*|показ\w*|ante|blind|call|raise|fold|check|show|win)\b.*$",
            "",
            nick,
            flags=re.IGNORECASE,
        )
        nick = nick.strip(" ,.:;|[]()'\"")
        nick = re.sub(r"\s{2,}", " ", nick)
        if len(nick.split()) > 3:
            nick = nick.split()[0]
        if self._looks_like_action_token(nick):
            return None
        return nick or None

    def _looks_like_action_token(self, token: str) -> bool:
        check = self._normalize_token_similarity_key(str(token or ""))
        if not check:
            return True
        action_roots = (
            "stav",
            "ante",
            "blind",
            "call",
            "raise",
            "fold",
            "check",
            "all",
            "show",
            "win",
            "razda",
            "ruka",
            "join",
            "leave",
            "time",
            "bank",
        )
        return any(check.startswith(root) for root in action_roots)

    def _normalize_nick_key(self, nick: str) -> str:
        out = str(nick or "").strip().lower()
        out = out.replace("ё", "е")
        visual_out_chars: List[str] = []
        for ch in out:
            visual_out_chars.append(str(self._nick_visual_map.get(ch, ch)))
        out = "".join(visual_out_chars)
        out = re.sub(r"[^a-zа-я0-9_.-]+", "", out, flags=re.IGNORECASE)
        return out

    def _resolve_known_nick(self, nick_raw: str, known_nicks: Dict[str, str]) -> Optional[str]:
        if not known_nicks:
            return None
        key = self._normalize_nick_key(nick_raw)
        if not key:
            return None
        if key in known_nicks:
            return known_nicks[key]

        best_nick: Optional[str] = None
        best_score = 0.0
        key_len = len(key)
        for known_key, known_name in known_nicks.items():
            if not known_key:
                continue
            ratio = SequenceMatcher(a=key, b=known_key).ratio()
            common_match = SequenceMatcher(a=key, b=known_key).find_longest_match()
            common_ratio = common_match.size / max(1, min(len(key), len(known_key)))
            prefix = self._shared_prefix_ratio(key, known_key)
            suffix = self._shared_suffix_ratio(key, known_key)
            len_ratio = min(key_len, len(known_key)) / max(key_len, len(known_key), 1)
            score = (ratio * 0.55) + (prefix * 0.2) + (suffix * 0.15) + (len_ratio * 0.1)
            if key in known_key or known_key in key:
                score += 0.08
            if key and known_key and key[0] != known_key[0] and prefix < 0.2:
                score -= 0.06
            if common_match.size >= 5 and common_ratio >= 0.75:
                score += 0.22
            if score > best_score:
                best_score = score
                best_nick = known_name
        if best_nick and best_score >= 0.68:
            return best_nick
        return None

    def _find_known_nick_in_line(self, line: str, known_nicks: Dict[str, str]) -> Optional[str]:
        if not known_nicks:
            return None
        line_key = self._normalize_nick_key(line)
        if not line_key:
            return None
        tokens = [self._normalize_nick_key(t) for t in re.split(r"[\s,;:|()\[\]{}]+", str(line or "")) if t]
        best_nick: Optional[str] = None
        best_score = 0.0
        for known_key, known_name in known_nicks.items():
            if not known_key or len(known_key) < 3:
                continue
            score = 0.0
            if known_key in line_key:
                score = 1.0
            else:
                for tok in tokens:
                    if not tok:
                        continue
                    tok_score = SequenceMatcher(a=tok, b=known_key).ratio()
                    common_match = SequenceMatcher(
                        a=tok, b=known_key
                    ).find_longest_match()
                    common_ratio = common_match.size / max(
                        1, min(len(tok), len(known_key))
                    )
                    if common_match.size >= 5 and common_ratio >= 0.75:
                        tok_score = max(tok_score, 0.9)
                    if tok.startswith(known_key[: max(2, len(known_key) // 2)]):
                        tok_score += 0.06
                    if tok.endswith(known_key[-max(2, len(known_key) // 2) :]):
                        tok_score += 0.06
                    if tok_score > score:
                        score = tok_score
            if score > best_score:
                best_score = score
                best_nick = known_name
        if best_nick and best_score >= 0.86:
            return best_nick
        return None

    def _explicit_raw_actor_token(self, line: str) -> Optional[str]:
        """Return only an explicitly marked raw chat actor token."""

        match = re.search(
            r"(?:^|\])\s*[@©]\s*(?P<nick>[A-Za-zА-Яа-я0-9_.!'*\-]{2,32})",
            str(line or ""),
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        token = self._clean_nick(match.group("nick"))
        return token or None

    def _find_exact_known_nick_in_raw_line(
        self, line: str, known_nicks: Dict[str, str]
    ) -> Optional[str]:
        """Resolve a marked raw actor only on a unique exact identity key."""

        token = self._explicit_raw_actor_token(line)
        key = self._normalize_nick_key(token or "")
        if not key:
            return None
        matches = {
            str(known_name)
            for known_key, known_name in known_nicks.items()
            if self._normalize_nick_key(known_key) == key
        }
        return next(iter(matches)) if len(matches) == 1 else None

    def _infer_posts_ante_actor_from_context(
        self,
        *,
        normalized_line: str,
        match_start: int,
        known_nicks: Dict[str, str],
    ) -> Optional[str]:
        if match_start <= 0:
            return None
        if not known_nicks:
            return None
        line = str(normalized_line or "")
        prefix_start = max(0, int(match_start) - 96)
        prefix = line[prefix_start:int(match_start)]
        if not prefix:
            return None

        mention_re = re.compile(r"(?:[@©]\s*)(?P<nick>[A-Za-zА-Яа-я0-9_.!'*\-]{2,32})", re.IGNORECASE)
        best_actor: Optional[str] = None
        best_end = -1
        for m in mention_re.finditer(prefix):
            nick_token = self._clean_nick(m.group("nick"))
            if not nick_token:
                continue
            if self._looks_like_action_token(nick_token):
                continue
            nick_global_end = prefix_start + int(m.end("nick"))
            tail = line[nick_global_end:int(match_start)]
            if len(tail) > 6:
                continue
            if re.search(r"\[\d{1,2}[:°]\d{2}\]", tail):
                continue
            if re.search(r"[A-Za-zА-Яа-я0-9]{2,}", tail, flags=re.IGNORECASE):
                continue
            resolved = self._resolve_known_nick(nick_token, known_nicks)
            if not resolved:
                continue
            if nick_global_end > best_end:
                best_actor = resolved
                best_end = nick_global_end
        return best_actor

    def _shared_prefix_ratio(self, left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        size = 0
        lim = min(len(left), len(right))
        while size < lim and left[size] == right[size]:
            size += 1
        return float(size / max(1, lim))

    def _shared_suffix_ratio(self, left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        size = 0
        lim = min(len(left), len(right))
        while size < lim and left[-(size + 1)] == right[-(size + 1)]:
            size += 1
        return float(size / max(1, lim))

    def _parse_amount(self, text: Optional[str]) -> Optional[int]:
        if not text:
            return None
        raw = str(text).strip()
        if not raw:
            return None
        raw = raw.replace("\u00a0", " ")
        raw = raw.replace("O", "0").replace("o", "0")
        raw = raw.replace("l", "1").replace("I", "1")
        raw = raw.replace(",", " ").replace(".", " ").replace("'", " ")
        raw = re.sub(r"[^\d\s]", " ", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        digits = re.findall(r"\d+", raw)
        if not digits:
            return None
        while len(digits) > 1 and len(digits[-1]) <= 2:
            digits = digits[:-1]
        if len(digits) > 4:
            digits = digits[:4]
        try:
            return int("".join(digits))
        except Exception:
            return None

    def _parse_amount_from_tail(self, text: Optional[str]) -> Optional[int]:
        raw = str(text or "").strip()
        if not raw:
            return None
        tail_match = re.search(r"(?P<tail>\d{1,3}(?:[\s.,]\d{3})+|\d{2,})(?!.*\d)", raw)
        if not tail_match:
            return None
        return self._parse_amount(tail_match.group("tail"))

    def _parse_cards(self, text: str) -> List[str]:
        if not text:
            return []
        cards: List[str] = []
        for rank, suit in _CARD_TOKEN_RE.findall(text):
            card = self._normalize_card(f"{rank}{suit}")
            if card and card not in cards:
                cards.append(card)
        return cards

    def _normalize_card(self, card_text: str) -> Optional[str]:
        token = str(card_text or "").strip().upper()
        if len(token) < 2:
            return None
        token = token.replace("10", "T")
        rank = token[0]
        suit_ch = token[-1]
        suit_map = {"S": "s", "H": "h", "D": "d", "C": "c", "♠": "s", "♥": "h", "♦": "d", "♣": "c"}
        suit = suit_map.get(suit_ch)
        if rank not in {"A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3", "2"}:
            return None
        if not suit:
            return None
        return f"{rank}{suit}"

    def _strip_cards_from_text(self, text: str) -> str:
        out = _CARD_TOKEN_RE.sub(" ", text or "")
        out = re.sub(r"[\[\]\(\),]+", " ", out)
        out = re.sub(r"\s+", " ", out).strip()
        return out

    def _clean_inline_text(self, text: Optional[str]) -> Optional[str]:
        if text is None:
            return None
        out = str(text).strip()
        out = re.sub(r"\s+", " ", out)
        return out or None

    def _classify_unmatched_reason(
        self,
        normalized_line: str,
        *,
        known_nicks: Optional[Dict[str, str]] = None,
    ) -> str:
        line = str(normalized_line or "").strip().lower()
        if not line:
            return "ocr_noise_too_high"
        if len(line) < 5:
            return "ocr_noise_too_high"
        letters = sum(1 for ch in line if ch.isalpha())
        digits = sum(1 for ch in line if ch.isdigit())
        symbols = max(0, len(line) - letters - digits - line.count(" "))
        density = (letters + digits) / max(1, len(line))
        if letters == 0 and digits > 0:
            return "ocr_noise_too_high"
        if density < 0.38 or symbols > max(4, len(line) // 3):
            return "ocr_noise_too_high"
        if re.search(r"(.)\1{5,}", line):
            return "ocr_noise_too_high"

        anchor_hits = len(list(_EVENT_ANCHOR_HINT_RE.finditer(line)))
        if (len(line) > 60 and anchor_hits >= 2) or bool(re.search(r"[\)\]]\s+[^\s]", line) and anchor_hits >= 2):
            return "line_split_merge_issue"

        if any(token in line for token in self._unmatched_hint_groups.get("join_leave_status", ())):
            return "join_leave_sit_out_wording_not_covered"
        if any(token in line for token in self._unmatched_hint_groups.get("street_showdown_result", ())):
            return "street_showdown_result_wording_not_covered"

        if self._line_expects_amount(line) and self._parse_amount(line) is None:
            return "amount_not_resolved"

        known = dict(known_nicks or {})
        if known and self._line_looks_like_player_action(line) and not self._line_contains_known_nick_hint(line, known):
            return "nick_not_resolved"

        if self._line_looks_like_weak_normalization(line):
            return "weak_normalization"
        if any(h in line for h in self._keyword_hints):
            return "template_not_covered"
        return "template_not_covered"

    def _line_expects_amount(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:став|блайнд|blind|анте|ante|уравн|call|повыш|raise|выигр|win|неуравн|uncalled|олл[-\s]?ин|all[-\s]?in)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _line_looks_like_player_action(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:став|cta|уравн|call|повыш|raise|сбрас|fold|чек|check|выигр|win|показ|show|олл|all)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _has_stavit_like_token(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:став\w*|cta[bв6]\w*|stav\w*|crasu\w*|cras[mn]\w*|crapu\w*|craeu\w*|ctasu\w*|ctas[mn]\w*|ctaen\w*|erasu\w*|crapr\w*|crasi\w*|crasv\w*|crasur\w*)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _has_ante_like_token(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:анте\w*|ante\w*|aite\w*|ahte\w*|aire\w*|ane\w*|avte\w*|anre\w*|anret\w*|aute\w*|jante\w*|janze\w*|janre\w*|jantes?\w*|antes\w*|antey\w*|javte\w*)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _has_blind_like_token(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:блайнд\w*|blind\w*|blain\w*|bnai\w*|6nai\w*|6nal\w*|6naw\w*|[bб6]n[ai][a-zа-я0-9]{2,})",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _has_small_blind_like_token(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:мал\w*|small\w*|maly\w*|maibi\w*|manbl\w*|manb\w*)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _has_big_blind_like_token(self, line: str) -> bool:
        return bool(
            re.search(
                r"(?:больш\w*|big\w*|bol\w*|bonb\w*|gonb\w*|sonb\w*|6onb\w*)",
                str(line or ""),
                flags=re.IGNORECASE,
            )
        )

    def _line_contains_known_nick_hint(self, line: str, known_nicks: Dict[str, str]) -> bool:
        line_key = self._normalize_nick_key(line)
        if not line_key:
            return False
        for known_key in known_nicks.keys():
            if not known_key:
                continue
            if known_key in line_key:
                return True
            if line_key.startswith(known_key[: max(2, len(known_key) // 2)]):
                return True
            if line_key.endswith(known_key[-max(2, len(known_key) // 2) :]):
                return True
        return False

    def _line_looks_like_weak_normalization(self, line: str) -> bool:
        low = str(line or "").lower()
        return bool(
            re.search(
                r"(?:cta[bв6]|bbik|nob|6nait|gonb|sonb|bonb|c6pac|conac|copac|noka3|kkkepo|mepas|"
                r"craput|crasut|crasu|crapr|erasu|ctasu|ctasut|crasur)",
                low,
                flags=re.IGNORECASE,
            )
        )

    @staticmethod
    def _has_all_in_signal(*values: str) -> bool:
        blob = " ".join(str(value or "") for value in values).lower()
        return bool(
            re.search(
                r"(?:олл[-\s]?ин|all[-\s]?in|allin|ва[-\s]?банк|"
                r"va[-\s]?bank|ba[-\s]?6ahk)",
                blob,
                flags=re.IGNORECASE,
            )
        )

    def _infer_probable_intent(self, normalized_line: str) -> str:
        line = str(normalized_line or "").strip().lower()
        if not line:
            return "unknown"
        if re.search(r"(?:начина\w+|new hand|рук\w+\s*#\d+)", line):
            return "new hand starts"
        if re.search(r"(?:разда\w+\s+карт|hole cards)", line):
            return "hole cards dealt"
        if re.search(r"(?:флоп|flop)", line):
            return "*** FLOP ***"
        if re.search(r"(?:т[её]рн|turn|tern)", line):
            return "*** TURN ***"
        if re.search(r"(?:ривер|river)", line):
            return "*** RIVER ***"
        if re.search(r"(?:присоед|join)", line):
            return "joins table"
        if re.search(r"(?:покида|leave)", line):
            return "leaves table"
        if re.search(r"(?:вне\s+игр|sit\s*out)", line):
            return "sits out"
        if re.search(r"(?:снова\s+в\s+игр|back\s+in)", line):
            return "back in game"
        if re.search(r"(?:резерв\s+времен|time\s+bank)", line):
            return "uses time bank"
        if re.search(r"(?:став\w+|cta[bв6]\w+|stav\w+).*(?:анте|ante)", line):
            return "posts ante"
        if re.search(r"(?:став\w+|cta[bв6]\w+|stav\w+).*(?:мал\w+|small).*(?:блайнд|blind)", line):
            return "posts small blind"
        if re.search(r"(?:став\w+|cta[bв6]\w+|stav\w+).*(?:больш\w+|big|gonb|sonb|bonb).*(?:блайнд|blind)", line):
            return "posts big blind"
        if re.search(r"(?:сбрас|fold|sbras|c6pac)", line):
            return "folds"
        if re.search(r"(?:уравн|call|conac|copac|ypas)", line):
            return "calls"
        if re.search(r"(?:повыш|raise|nob|nobl|nosb|nop[bp]|noeb).*(?:до|to|ao|a0|po|go|ro|g0|no|70)", line):
            return "raises to"
        if re.search(r"(?:чек|check|chek|4ek|[qgaper]ena\w*\s+[vuy4]e[xk])", line):
            return "checks"
        if re.search(r"(?:став\w+|cta[bв6]\w+|stav\w+)\s+\d", line):
            return "bets"
        if re.search(r"(?:олл[-\s]?ин|all[-\s]?in|allin|ва[-\s]?банк)", line):
            return "is all-in"
        if re.search(r"(?:неуравн|uncalled).*(?:ставк|bet)", line):
            return "uncalled bet returned"
        if re.search(r"(?:не\s+показ|doesn'?t\s+show)", line):
            return "doesn't show hand"
        if re.search(r"(?:показ|show)", line):
            return "shows"
        if re.search(r"(?:выигр|win|bbik).*(?:побоч|side\s+pot)", line):
            return "collected from side pot"
        if re.search(r"(?:выигр|win|bbik)", line):
            return "collected from main pot"
        if re.search(r"(?:ставк\w*|блайнд\w*|blind\w*)\s*\d[\d\s.,]*\s*/\s*\d[\d\s.,]*", line):
            return "blinds set"
        if re.search(r"(?:\bante\b|анте)\s*[:\-]?\s*\d[\d\s.,]*", line):
            return "ante set"
        return "template not yet covered"

    def _to_chat_event(self, event: Dict[str, Any]) -> ChatEvent:
        actor = str(event.get("nick_resolved") or event.get("nick_raw") or "").strip() or None
        street = _to_street(str(event.get("street") or "").lower())
        return ChatEvent(
            event_type=str(event.get("event_type") or "unmatched"),
            pattern_name=str(event.get("pattern_name") or ""),
            raw_text=str(event.get("raw_line") or ""),
            normalized_text=str(event.get("normalized_line") or ""),
            player_name=actor,
            nick_raw=event.get("nick_raw"),
            nick_resolved=event.get("nick_resolved"),
            amount=_safe_int(event.get("amount")),
            cards=list(event.get("cards") or []),
            street=street,
            hand_id=str(event.get("hand_id") or "") or None,
            hand_name=event.get("hand_name"),
            blind_small=_safe_int(event.get("blind_small")),
            blind_big=_safe_int(event.get("blind_big")),
            ante=_safe_int(event.get("ante")),
            pot_type=event.get("pot_type"),
            status_flag=event.get("status_flag"),
            combination_text=event.get("hand_name"),
            confidence=float(event.get("parse_confidence") or 0.0),
            canonical_action=event.get("canonical_action"),
            unmatched_reason=event.get("unmatched_reason"),
            line_index=int(event.get("line_index", 0) or 0),
        )

    def _event_attr(self, event: Any, name: str) -> Any:
        if isinstance(event, dict):
            return event.get(name)
        return getattr(event, name, None)


def parse_chat_amount(text: str) -> int:
    """Standalone helper for numeric extraction from chat string."""
    parser = ChatParser()
    val = parser._parse_amount(text)
    return int(val or 0)


def parse_chat_cards(text: str) -> List[str]:
    """Standalone helper for card extraction from chat string."""
    parser = ChatParser()
    return parser._parse_cards(text)

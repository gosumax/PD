
"""Chat parser and normalization foundation for PokerDom chat-path.

This module provides:
- Snapshot normalization and line extraction from manual ROI `chat.chat_log`
- Template-based parsing for russian chat events with OCR-noise tolerance
- Structured canonical english event objects for future HH export layer
- Line-level dedup/change tracking support for read-on-change pipeline
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.models.hand_record import ChatEvent, HandAction, Street


_AMOUNT_PATTERN = r"(?P<amount>\d[\d\s.,]*)"
_CARD_TOKEN_RE = re.compile(r"(10|[2-9TJQKA])\s*([shdc♠♥♦♣])", re.IGNORECASE)
_LINE_SPLIT_HINT_RE = re.compile(r"\s+\|\s+")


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

    def __init__(self) -> None:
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

    def reset_temporal_state(self, clear_history: bool = False) -> None:
        """Reset temporal state used by dedup/change tracking."""
        self.current_street = "preflop"
        self.current_hand_id = None
        self._last_snapshot_lines = []
        self._line_event_cache = {}
        if clear_history:
            self._line_seen_counts = {}
            self._line_last_seen_frame = {}

    def process_snapshot(
        self,
        raw_snapshot: str,
        *,
        frame_index: int,
        known_nicks_map: Optional[Dict[int, str]] = None,
    ) -> Dict[str, Any]:
        """Normalize snapshot, parse lines and return canonical event layer."""
        known_nicks = self._prepare_known_nicks(known_nicks_map)
        raw_snapshot = self._normalize_snapshot_input(raw_snapshot or "")
        normalized_snapshot = self._normalize_snapshot_text(raw_snapshot)
        line_rows = self._extract_lines(raw_snapshot, normalized_snapshot)
        normalized_lines = [row["normalized_line"] for row in line_rows]

        curr_set = set(normalized_lines)
        disappeared_lines = [ln for ln in self._last_snapshot_lines if ln not in curr_set]

        new_lines: List[str] = []
        duplicate_lines: List[str] = []
        noise_lines: List[str] = []
        unmatched_lines: List[str] = []
        matched_lines: List[str] = []
        matched_events_new: List[Dict[str, Any]] = []
        all_events: List[Dict[str, Any]] = []
        duplicate_lines_skipped_count = 0

        matched_by_pattern: Dict[str, int] = {}
        nick_matched_known = 0
        nick_unresolved = 0
        amount_extracted = 0
        street_extracted = 0
        roster_event_count = 0
        win_event_count = 0

        matched_examples: List[Dict[str, str]] = []
        unmatched_examples: List[Dict[str, str]] = []
        normalized_examples: List[Dict[str, str]] = []
        unresolved_nick_examples: List[Dict[str, str]] = []
        bad_ocr_examples: List[Dict[str, str]] = []

        for idx, row in enumerate(line_rows):
            raw_line = row["raw_line"]
            normalized_line = row["normalized_line"]
            if not normalized_line:
                continue

            seen_before = int(self._line_seen_counts.get(normalized_line, 0)) > 0
            if seen_before:
                duplicate_lines.append(normalized_line)
            else:
                new_lines.append(normalized_line)

            parsed = self._parse_line(
                raw_line=raw_line,
                normalized_line=normalized_line,
                known_nicks=known_nicks,
            )
            parsed["line_index"] = int(idx)
            parsed["line_hash"] = _line_hash(normalized_line)
            parsed["is_new_line"] = not seen_before
            parsed["is_duplicate_line"] = bool(seen_before)
            all_events.append(parsed)

            event_type = str(parsed.get("event_type", "unmatched"))
            pattern_name = str(parsed.get("pattern_name", "") or "")
            unmatched_reason = str(parsed.get("unmatched_reason", "") or "")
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
                if len(unmatched_examples) < 20:
                    unmatched_examples.append(
                        {
                            "raw_line": raw_line,
                            "normalized_line": normalized_line,
                            "unmatched_reason": unmatched_reason,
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

            if len(normalized_examples) < 20:
                normalized_examples.append({"raw_line": raw_line, "normalized_line": normalized_line})

            self._line_seen_counts[normalized_line] = int(self._line_seen_counts.get(normalized_line, 0)) + 1
            self._line_last_seen_frame[normalized_line] = int(frame_index)

        self._last_snapshot_lines = list(normalized_lines)

        matched_count = len(matched_lines)
        unmatched_count = len(unmatched_lines)
        total_unique_lines = len(normalized_lines)
        parse_quality_score = (matched_count * 2) + amount_extracted + nick_matched_known - len(noise_lines)
        needs_targeted_retry = bool(
            total_unique_lines > 0
            and (
                (matched_count == 0 and len(noise_lines) >= max(1, total_unique_lines // 2))
                or (matched_count < max(1, total_unique_lines // 3) and unmatched_count >= matched_count)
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

        return {
            "raw_snapshot": raw_snapshot,
            "normalized_snapshot": normalized_snapshot,
            "line_list": normalized_lines,
            "new_lines": new_lines,
            "duplicate_lines": duplicate_lines,
            "disappeared_lines": disappeared_lines,
            "noise_lines": noise_lines,
            "unmatched_lines": unmatched_lines,
            "matched_lines": matched_lines,
            "events": matched_events_new,
            "all_events": all_events,
            "players_from_events": players_from_events,
            "hand_id": hand_id,
            "metrics": {
                "line_count": total_unique_lines,
                "new_lines_count": len(new_lines),
                "duplicate_lines_count": len(duplicate_lines),
                "duplicate_lines_skipped_count": int(duplicate_lines_skipped_count),
                "pattern_matched_count": int(matched_count),
                "pattern_unmatched_count": int(unmatched_count),
                "matched_by_pattern_name": matched_by_pattern,
                "nick_matched_known_count": int(nick_matched_known),
                "nick_unresolved_count": int(nick_unresolved),
                "amount_extracted_count": int(amount_extracted),
                "street_extracted_count": int(street_extracted),
                "roster_event_count": int(roster_event_count),
                "win_event_count": int(win_event_count),
                "parse_quality_score": int(parse_quality_score),
                "needs_targeted_retry": bool(needs_targeted_retry),
            },
            "examples": {
                "matched": matched_examples,
                "unmatched": unmatched_examples,
                "normalized_vs_raw": normalized_examples,
                "unresolved_nick": unresolved_nick_examples,
                "bad_ocr": bad_ocr_examples,
            },
        }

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
        f_stavit = r"(?:став\w*|ctab\w*|stav\w*)"
        f_ante = r"(?:анте|ante)"
        f_small = r"(?:мал\w*|small|maly\w*)"
        f_big = r"(?:больш\w*|big|bol\w*|bonb\w*)"
        f_blind = r"(?:блайнд\w*|blind\w*|blain\w*|bnai\w*)"
        f_call = r"(?:уравн\w*|call\w*)"
        f_raise = r"(?:повыш\w*|raise\w*|nob\w*)"
        f_fold = r"(?:сбрас\w*|fold\w*|sbras\w*)"
        f_check = r"(?:чек\w*|check\w*)"
        f_allin = r"(?:олл[-\s]?ин|all[-\s]?in|ва[-\s]?банк|va[-\s]?bank)"
        f_show = r"(?:показ\w*|show\w*)"
        f_win = r"(?:выигр\w*|vyigr\w*|bbik\w*|win\w*)"
        f_main = r"(?:главн\w*\s+банк\w*|main\s+pot)"
        f_side = r"(?:побоч\w*\s+банк\w*|side\s+pot)"
        nick = r"(?P<nick>.+?)"

        patterns = [
            PatternSpec(
                name="hand_start",
                event_type="hand_start",
                regex=re.compile(
                    r"(?:начина\w*\s+нов\w*\s+рук\w*|nachin\w+\s+nov\w+\s+ruk\w+)\s*#?\s*(?P<hand_id>\d{3,})",
                    flags,
                ),
                confidence=0.95,
                canonical_action="new hand starts",
            ),
            PatternSpec(
                name="deal_hole_cards",
                event_type="hole_cards_dealt",
                regex=re.compile(r"(?:разда\w+\s+карт\w*|razda\w+\s+kart\w*)", flags),
                confidence=0.92,
                canonical_action="hole cards dealt",
                street="preflop",
            ),
            PatternSpec(
                name="deal_flop",
                event_type="street_flop",
                regex=re.compile(r"(?:разда\w+\s+флоп\w*|razda\w+\s+flop)", flags),
                confidence=0.94,
                canonical_action="*** FLOP ***",
                street="flop",
            ),
            PatternSpec(
                name="deal_turn",
                event_type="street_turn",
                regex=re.compile(r"(?:разда\w+\s+т[её]рн\w*|razda\w+\s+turn|razda\w+\s+tern)", flags),
                confidence=0.94,
                canonical_action="*** TURN ***",
                street="turn",
            ),
            PatternSpec(
                name="deal_river",
                event_type="street_river",
                regex=re.compile(r"(?:разда\w+\s+ривер\w*|razda\w+\s+river)", flags),
                confidence=0.94,
                canonical_action="*** RIVER ***",
                street="river",
            ),
            PatternSpec(
                name="level_up",
                event_type="blind_level_up",
                regex=re.compile(r"(?:уров\w+\s+повыш\w*|level\s+up|level\s+raised)", flags),
                confidence=0.88,
                canonical_action="blind level up",
            ),
            PatternSpec(
                name="blinds_set",
                event_type="blinds_set",
                regex=re.compile(r"(?:ставк\w*|blinds?)\s*(?P<sb>\d[\d\s.,]*)\s*/\s*(?P<bb>\d[\d\s.,]*)", flags),
                confidence=0.9,
                canonical_action="blinds set",
            ),
            PatternSpec(
                name="ante_set",
                event_type="ante_set",
                regex=re.compile(rf"(?:\bante\b|анте)\s*[:\-]?\s*(?P<ante>\d[\d\s.,]*)", flags),
                confidence=0.86,
                canonical_action="ante set",
            ),
            PatternSpec(
                name="player_joined",
                event_type="player_joined",
                regex=re.compile(rf"^{nick}\s+(?:присоед\w+\s+к\s+стол\w*|prisoed\w+\s+k\s+stol\w*|joins?\s+(?:the\s+)?table)", flags),
                confidence=0.9,
                canonical_action="joins table",
                allow_unknown_nick=True,
                status_flag="join",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_left",
                event_type="player_left",
                regex=re.compile(rf"^{nick}\s+(?:покида\w+\s+стол\w*|pokida\w+\s+stol\w*|leaves?\s+(?:the\s+)?table)", flags),
                confidence=0.9,
                canonical_action="leaves table",
                allow_unknown_nick=True,
                status_flag="leave",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_sit_out",
                event_type="player_sit_out",
                regex=re.compile(rf"^{nick}\s+(?:вне\s+игр\w*|vne\s+igr\w*|sit\s*out)", flags),
                confidence=0.87,
                canonical_action="sits out",
                allow_unknown_nick=True,
                status_flag="sit_out",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_back_in",
                event_type="player_back_in",
                regex=re.compile(rf"^{nick}\s+(?:снова\s+в\s+игр\w*|snova\s+v\s+igr\w*|back\s+in)", flags),
                confidence=0.87,
                canonical_action="back in game",
                allow_unknown_nick=True,
                status_flag="back_in",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_time_bank",
                event_type="player_time_bank",
                regex=re.compile(rf"^{nick}\s+(?:использ\w+\s+резерв\w+\s+времен\w*|time\s+bank|reserv\w+\s+vremen\w*)", flags),
                confidence=0.84,
                canonical_action="uses time bank",
                allow_unknown_nick=True,
                status_flag="time_bank",
                expects_nick=True,
            ),
            PatternSpec(
                name="posts_ante",
                event_type="posts_ante",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{f_ante}\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.88,
                canonical_action="posts ante",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_small_blind",
                event_type="posts_small_blind",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{f_small}\s+{f_blind}\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.9,
                canonical_action="posts small blind",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="posts_big_blind",
                event_type="posts_big_blind",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{f_big}\s+{f_blind}\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.9,
                canonical_action="posts big blind",
                street="preflop",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="uncalled_bet_returned",
                event_type="uncalled_bet_returned",
                regex=re.compile(rf"^{nick}\s+(?:получ\w+\s+обрат\w+\s+неуравн\w+\s+ставк\w+|uncalled\s+bet\s+returned)\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.9,
                canonical_action="uncalled bet returned",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_all_in",
                event_type="is_all_in",
                regex=re.compile(rf"^{nick}\s+(?:ид\w+\s+)?{f_allin}(?:\s+{_AMOUNT_PATTERN})?", flags),
                confidence=0.86,
                canonical_action="is all-in",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_raises_to",
                event_type="raises_to",
                regex=re.compile(rf"^{nick}\s+{f_raise}\s+(?:до|to|ao|a0)\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.89,
                canonical_action="raises to",
                expects_nick=True,
                expects_amount=True,
            ),
            PatternSpec(
                name="player_calls",
                event_type="calls",
                regex=re.compile(rf"^{nick}\s+{f_call}(?:\s+{_AMOUNT_PATTERN})?", flags),
                confidence=0.84,
                canonical_action="calls",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_checks",
                event_type="checks",
                regex=re.compile(rf"^{nick}\s+(?:дела\w+\s+{f_check}|{f_check})", flags),
                confidence=0.87,
                canonical_action="checks",
                expects_nick=True,
            ),
            PatternSpec(
                name="player_bets",
                event_type="bets",
                regex=re.compile(rf"^{nick}\s+{f_stavit}\s+{_AMOUNT_PATTERN}", flags),
                confidence=0.84,
                canonical_action="bets",
                expects_nick=True,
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
                regex=re.compile(rf"^{nick}\s+(?:не\s+{f_show}\w*\s+карт\w*|doesn'?t\s+show)", flags),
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
                regex=re.compile(rf"^{nick}\s+{f_win}\s+{_AMOUNT_PATTERN}\s+(?:из|from)\s+{f_side}", flags),
                confidence=0.9,
                canonical_action="collected from side pot",
                street="showdown",
                pot_type="side",
                expects_nick=True,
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
            gd = match.groupdict()

            amount = self._parse_amount(gd.get("amount"))
            hand_id = gd.get("hand_id")
            blind_small = self._parse_amount(gd.get("sb"))
            blind_big = self._parse_amount(gd.get("bb"))
            ante = self._parse_amount(gd.get("ante"))
            hand_name = self._clean_inline_text(gd.get("hand_name"))
            show_payload = self._clean_inline_text(gd.get("show_payload"))

            nick_raw = self._clean_nick(gd.get("nick"))
            nick_resolved = None
            if nick_raw:
                nick_resolved = self._resolve_known_nick(nick_raw, known_nicks)
                if nick_resolved is None and (spec.allow_unknown_nick or not known_nicks):
                    nick_resolved = nick_raw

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
                "hand_id": str(hand_id) if hand_id else (self.current_hand_id or None),
                "street": street,
                "cards": cards,
                "hand_name": hand_name,
                "blind_small": blind_small,
                "blind_big": blind_big,
                "ante": ante,
                "pot_type": spec.pot_type,
                "status_flag": spec.status_flag,
                "parse_confidence": round(confidence, 4),
                "canonical_action": spec.canonical_action,
                "unmatched_reason": None,
                "allow_unknown_nick": bool(spec.allow_unknown_nick),
            }

        unmatched_reason = self._classify_unmatched_reason(normalized_line)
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
            "allow_unknown_nick": False,
        }

    def _extract_lines(self, raw_snapshot: str, normalized_snapshot: str) -> List[Dict[str, str]]:
        raw_source = raw_snapshot.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in raw_source:
            raw_source = _LINE_SPLIT_HINT_RE.sub("\n", raw_source)
        raw_lines = [ln.strip() for ln in raw_source.split("\n")]
        norm_lines = [ln.strip() for ln in normalized_snapshot.split("\n")]
        out: List[Dict[str, str]] = []
        seen: set[str] = set()
        max_len = max(len(raw_lines), len(norm_lines))
        for i in range(max_len):
            raw_line = raw_lines[i] if i < len(raw_lines) else ""
            normalized_line = norm_lines[i] if i < len(norm_lines) else self._normalize_line(raw_line)
            normalized_line = self._normalize_line(normalized_line)
            if not normalized_line:
                continue
            if normalized_line in seen:
                continue
            seen.add(normalized_line)
            out.append({"raw_line": raw_line.strip() or normalized_line, "normalized_line": normalized_line})
        return out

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
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"^[=\>\|\-]+\s*", "", line)
        line = re.sub(r"^\d+\]\s*", "", line)
        line = re.sub(r"^\d+\)\s*", "", line)
        line = line.strip(" \t|")
        return line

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
        nick = nick.strip(" ,.:;|[]()'\"")
        nick = re.sub(r"\s{2,}", " ", nick)
        if len(nick.split()) > 3:
            nick = nick.split()[0]
        return nick or None

    def _normalize_nick_key(self, nick: str) -> str:
        out = str(nick or "").strip().lower()
        out = out.replace("ё", "е")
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
        for known_key, known_name in known_nicks.items():
            if not known_key:
                continue
            score = SequenceMatcher(a=key, b=known_key).ratio()
            if key in known_key or known_key in key:
                score += 0.1
            if score > best_score:
                best_score = score
                best_nick = known_name
        if best_nick and best_score >= 0.76:
            return best_nick
        return None

    def _parse_amount(self, text: Optional[str]) -> Optional[int]:
        if not text:
            return None
        raw = str(text).strip()
        if not raw:
            return None
        raw = raw.replace(",", " ").replace(".", " ")
        digits = re.findall(r"\d+", raw)
        if not digits:
            return None
        try:
            return int("".join(digits))
        except Exception:
            return None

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

    def _classify_unmatched_reason(self, normalized_line: str) -> str:
        line = str(normalized_line or "").strip().lower()
        if not line:
            return "ocr_noise_empty"
        if len(line) < 5:
            return "ocr_noise_too_short"
        letters = sum(1 for ch in line if ch.isalpha())
        digits = sum(1 for ch in line if ch.isdigit())
        symbols = max(0, len(line) - letters - digits - line.count(" "))
        density = (letters + digits) / max(1, len(line))
        if letters == 0 and digits > 0:
            return "ocr_noise_numbers_only"
        if density < 0.38 or symbols > max(4, len(line) // 3):
            return "ocr_noise_low_signal"
        if re.search(r"(.)\1{5,}", line):
            return "ocr_noise_repeated_chars"
        if not any(h in line for h in self._keyword_hints):
            return "template_not_covered"
        return "template_not_covered"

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

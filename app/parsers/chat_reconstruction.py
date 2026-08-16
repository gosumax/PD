"""Structured chat reconstruction from manually segmented chat blocks."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import hashlib
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import unicodedata

from app.roi.chat_blocks import ChatBlock


_TIMESTAMP_START_RE = re.compile(r"^\s*\[?\d{1,3}[:°В°]\d{2}\]?\s*", re.IGNORECASE)
_TIMESTAMP_ANY_RE = re.compile(r"\[?\d{1,3}[:°В°]\d{2}\]?", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\d+")
_OCCURRENCE_AMOUNT_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])(?P<amount>\d(?:[\d.,]*\d)?(?:\s+\d{3})*)"
)
_OCCURRENCE_ACTOR_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]{2,32}")
_OCCURRENCE_ACTOR_VISUAL_MAP = str.maketrans(
    {"0": "o", "1": "l", "2": "z", "3": "e", "4": "a", "5": "s", "6": "b", "7": "t", "8": "b", "9": "g"}
)
_OCCURRENCE_ACTION_TOKEN_RE = re.compile(
    r"(?P<fold>сбрас\w*|fold\w*|sbras\w*|c[6beé]pac\w*)"
    r"|(?P<call>(?<!не)уравн\w*|call\w*|conac\w*|copac\w*|ypas\w*)"
    r"|(?P<raise>nop[bp][A-Za-zА-Яа-яЁё]*?(?:g0|go|do|to|po|ro|ao|a0)(?=\d)|"
    r"повыш\w*|raise\w*|nob\w*|nobl\w*|nos[bp]\w*|nost\w*|nop[bp]\w*|noeb\w*)"
    r"|(?P<check>чек\w*|check\w*|chek\w*|4ek\w*|[qgaper]ena\w*\s+[vuy4]e[xk]\w*)"
    r"|(?P<all_in>олл[-\s]?ин|all[-\s]?in|allin|ва[-\s]?банк)"
    r"|(?P<forced_bet>crasu[A-Za-zА-Яа-яЁё]*?(?=\d)|став\w*|cta[bв6]\w*|stav\w*|crasu\w*|crapu\w*|craeu\w*|crae[mn]t\w*|ctasu\w*)",
    re.IGNORECASE,
)
_HAND_BOUNDARY_RE = re.compile(
    r"(?:начин\w*|nachin\w*|ha[uyimn]\w*)\s+"
    r"(?:нов\w*|nov\w*|ho[pb]\w*)\s+"
    r"(?:рук\w*|ruk\w*|pyk\w*)\s*#?\s*(?P<hand_id>\d{3,})",
    re.IGNORECASE,
)
_OCCURRENCE_RESULT_TOKEN_RE = re.compile(
    r"(?P<winner>выигр\w*|win\w*|s?b?bi[nmu]?r[pb]{2}\w*|spi[nm]?r[pb]{2}\w*)"
    r"|(?P<return>получ\w*|nony[uy]a\w*)",
    re.IGNORECASE,
)
_FORCED_BET_PREFIX_TS_RE = re.compile(r"^\s*(?P<ts>\[?\d{1,3}[:°В°]\d{2}\]?)\s*", re.IGNORECASE)
_FORCED_BET_PREFIX_LINE_RE = re.compile(
    r"^\s*\[?\d{1,3}[:°В°]\d{2}\]?\s*@\s*[^\s]{1,32}\s+"
    r"(?:ctasut|crasut|cta[5s]ut|ctaeut|ctasnt|ctaent|craeut|craput|crasur)\S*\s+"
    r"(?:ante|ate|axte|aute)\S*\s+\d[\d\s.,]*\b",
    re.IGNORECASE,
)
_FORCED_BET_BLIND_LINE_RE = re.compile(
    r"(?:manb|мал[ыi]й\s+блайнд|small\s+blind|6onb|больш[оo]й\s+блайнд|big\s+blind)",
    re.IGNORECASE,
)
_FORCED_BET_OCR_TOKEN_FIXES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # Keep replacements narrow and forced-bet specific to avoid global parser drift.
    (re.compile(r"\bctaeut\s+ate\b", re.IGNORECASE), "ctasut ante"),
    (re.compile(r"\baxte\b", re.IGNORECASE), "ante"),
    (re.compile(r"\baute\b", re.IGNORECASE), "ante"),
    (re.compile(r"\bctasnt\b", re.IGNORECASE), "ctasut"),
    (re.compile(r"\bctaent\b", re.IGNORECASE), "ctasut"),
)


@dataclass
class _BlockSnapshot:
    lines: List[str]
    block_keys: List[str]
    raw_lines: List[str]
    source_frame_index: int


class ChatBlockReconstructor:
    """Maintains frame-to-frame chat stream using block-aware incremental scans."""

    def __init__(
        self,
        *,
        stable_match_threshold: float = 0.94,
        message_match_threshold: float = 0.97,
        min_bottom_scan_blocks: int = 3,
    ) -> None:
        self._stable_match_threshold = float(stable_match_threshold)
        self._message_match_threshold = max(float(message_match_threshold), float(stable_match_threshold))
        self._min_bottom_scan_blocks = max(1, int(min_bottom_scan_blocks))
        self._baseline_done = False
        self._blocks: Dict[str, _BlockSnapshot] = {}
        self._last_messages: List[str] = []
        self._last_message_keys: List[str] = []
        self._last_occurrence_ids: List[str] = []
        self._occurrence_first_frames: Dict[str, int] = {}
        self._strong_action_occurrence_ids: set[str] = set()
        self._last_reconstruction_evidence: List[Dict[str, Any]] = []
        self._last_processed_frame_index: Optional[int] = None
        self._active_visual_hand_id: Optional[str] = None
        self._active_visual_street_anchor: Optional[Tuple[str, str]] = None
        self._visible_records: Dict[Tuple[str, Tuple[Tuple[str, int, int], ...]], Dict[str, Any]] = {}
        self._visibility_gaps: Dict[Tuple[str, Tuple[Tuple[str, int, int], ...]], Dict[str, Any]] = {}

    def reset(self) -> None:
        self._baseline_done = False
        self._blocks = {}
        self._last_messages = []
        self._last_message_keys = []
        self._last_occurrence_ids = []
        self._occurrence_first_frames = {}
        self._strong_action_occurrence_ids = set()
        self._last_reconstruction_evidence = []
        self._last_processed_frame_index = None
        self._active_visual_hand_id = None
        self._active_visual_street_anchor = None
        self._visible_records = {}
        self._visibility_gaps = {}

    def process_frame(
        self,
        *,
        frame_index: int,
        blocks: Iterable[ChatBlock],
        read_block_lines: Callable[[ChatBlock], List[str]],
    ) -> Dict[str, object]:
        ordered_blocks = sorted(list(blocks), key=lambda b: (int(b.order_index), int(b.y1), str(b.block_id)))
        if not ordered_blocks:
            return {
                "frame_index": int(frame_index),
                "scan_mode": "no_blocks",
                "scanned_blocks": [],
                "changed_blocks": [],
                "scan_stopped_on_block": None,
                "minimum_bottom_blocks_scanned": 0,
                "scan_trace": [],
                "ordered_block_lines": [],
                "ordered_visual_lines": [],
                "ordered_source_lines": [],
                "reconstructed_messages": [],
                "reconstructed_message_occurrence_ids": [],
                "reconstructed_message_occurrence_first_frame_indices": [],
                "reconstructed_message_evidence": [],
                "reconstructed_message_keys": [],
                "new_messages": [],
                "new_message_occurrence_ids": [],
                "new_message_occurrence_first_frame_indices": [],
                "dropped_as_seen_messages": [],
                "overlap_count": 0,
                "continuation_stitches": [],
                "dedup_dropped_messages": [],
                "visibility_gaps": [],
            }

        scan_mode = "baseline_full_scan" if not self._baseline_done else "incremental_bottom_up"
        scanned_ids: List[str] = []
        changed_ids: List[str] = []
        scan_stopped_on: Optional[str] = None
        scan_trace: List[Dict[str, object]] = []
        current_raw_lines_by_block: Dict[str, List[str]] = {}
        current_lines_by_block: Dict[str, List[str]] = {}
        scanned_count = 0
        minimum_bottom_blocks_scanned = min(len(ordered_blocks), int(self._min_bottom_scan_blocks))

        if not self._baseline_done:
            scan_plan = ordered_blocks
        else:
            scan_plan = list(reversed(ordered_blocks))

        for block in scan_plan:
            raw_lines = [
                str(line)
                for line in list(read_block_lines(block) or [])
                if str(line or "").strip()
            ]
            lines = self._normalize_block_lines(raw_lines)
            current_raw_lines_by_block[str(block.block_id)] = list(raw_lines)
            current_lines_by_block[str(block.block_id)] = list(lines)
            block_keys = [self._block_key(line) for line in lines if line]
            prev = self._blocks.get(block.block_id)
            changed = self._is_block_changed(prev.block_keys if prev else None, block_keys)

            scanned_count += 1
            stop_eligible = bool(self._baseline_done and scanned_count >= minimum_bottom_blocks_scanned)
            scanned_ids.append(str(block.block_id))
            scan_trace.append(
                {
                    "block_id": str(block.block_id),
                    "order_index": int(block.order_index),
                    "changed": bool(changed),
                    "lines": list(lines),
                    "block_keys": list(block_keys),
                    "stop_eligible_after_block": bool(stop_eligible),
                }
            )

            if changed:
                self._blocks[block.block_id] = _BlockSnapshot(
                    lines=list(lines),
                    block_keys=list(block_keys),
                    raw_lines=list(raw_lines),
                    source_frame_index=int(frame_index),
                )
                changed_ids.append(str(block.block_id))
                continue

            # Incremental rule: stop only after scanning a minimum set of bottom blocks.
            if stop_eligible:
                scan_stopped_on = str(block.block_id)
                break

        self._baseline_done = True

        ordered_block_lines: List[Dict[str, object]] = []
        ordered_visual_lines: List[str] = []
        ordered_source_lines: List[Dict[str, object]] = []
        for block in ordered_blocks:
            snap = self._blocks.get(block.block_id)
            lines = list(snap.lines) if snap is not None else []
            raw_lines = list(snap.raw_lines) if snap is not None else []
            current_raw_lines = current_raw_lines_by_block.get(str(block.block_id))
            current_lines = current_lines_by_block.get(str(block.block_id))
            bbox = self._bbox_payload(block)
            block_source_lines: List[Dict[str, object]] = []
            for block_line_index, line in enumerate(lines):
                source_line = {
                    "source_line_index": int(len(ordered_source_lines)),
                    "source_frame_index": int(
                        frame_index
                        if current_lines is not None and block_line_index < len(current_lines)
                        else (snap.source_frame_index if snap is not None else frame_index)
                    ),
                    "block_id": str(block.block_id),
                    "block_order": int(block.order_index),
                    "block_line_index": int(block_line_index),
                    "raw_text": str(
                        current_raw_lines[block_line_index]
                        if current_raw_lines is not None
                        and block_line_index < len(current_raw_lines)
                        else (raw_lines[block_line_index] if block_line_index < len(raw_lines) else line)
                    ),
                    "normalized_line_text": str(
                        current_lines[block_line_index]
                        if current_lines is not None and block_line_index < len(current_lines)
                        else line
                    ),
                    "reconstruction_line_text": str(line),
                    "observed_in_current_frame": bool(
                        current_lines is not None and block_line_index < len(current_lines)
                    ),
                    "block_bbox": dict(bbox),
                }
                ordered_source_lines.append(source_line)
                block_source_lines.append(source_line)
            ordered_block_lines.append(
                {
                    "block_id": str(block.block_id),
                    "order_index": int(block.order_index),
                    "bbox": dict(bbox),
                    "lines": list(lines),
                    "source_lines": list(block_source_lines),
                }
            )
            ordered_visual_lines.extend(lines)

        reconstructed_messages, reconstruction_debug = self._reconstruct_messages(
            ordered_visual_lines,
            ordered_source_lines=ordered_source_lines,
        )
        reconstructed_message_evidence, visibility_gaps = self._annotate_visibility(
            frame_index=int(frame_index),
            evidence=list(reconstruction_debug.get("reconstructed_message_evidence") or []),
            scanned_block_ids=set(scanned_ids),
        )
        reconstructed_message_keys = [self._message_key(msg) for msg in reconstructed_messages]
        occurrence_matches = self._occurrence_alignment(
            self._last_messages,
            reconstructed_messages,
        )
        occurrence_matches.extend(
            self._result_occurrence_alignment(
                self._last_messages,
                reconstructed_messages,
                existing_matches=occurrence_matches,
            )
        )
        occurrence_matches = self._filter_matches_at_new_hand_boundary(
            occurrence_matches,
            current_messages=reconstructed_messages,
        )
        occurrence_matches = self._filter_matches_at_new_street_boundary(
            occurrence_matches,
            current_messages=reconstructed_messages,
        )
        occurrence_matches.sort(key=lambda row: (int(row[1]), int(row[0])))
        matched_current = {current_index for _previous_index, current_index in occurrence_matches}
        unmatched_message_indices = [
            index for index in range(len(reconstructed_messages)) if index not in matched_current
        ]
        upgraded_message_indices: List[int] = []
        for previous_index, current_index in occurrence_matches:
            if previous_index >= len(self._last_occurrence_ids):
                continue
            occurrence_id = self._last_occurrence_ids[previous_index]
            if (
                occurrence_id not in self._strong_action_occurrence_ids
                and self._is_strong_action_text(reconstructed_messages[current_index])
            ):
                upgraded_message_indices.append(int(current_index))
        new_message_indices = sorted(
            set(unmatched_message_indices) | set(upgraded_message_indices)
        )
        dropped_message_indices = sorted(matched_current)
        new_messages = [reconstructed_messages[index] for index in new_message_indices]
        dropped_as_seen_messages = [
            reconstructed_messages[index] for index in dropped_message_indices
        ]
        overlap_count = len(occurrence_matches)

        occurrence_ids: List[str | None] = [None] * len(reconstructed_messages)
        occurrence_diagnostics: List[Dict[str, Any]] = []
        stale_overlay_suppressed = 0
        for previous_index, current_index in occurrence_matches:
            occurrence_id = (
                self._last_occurrence_ids[previous_index]
                if previous_index < len(self._last_occurrence_ids)
                else self._new_occurrence_id(
                    frame_index=frame_index,
                    message_index=current_index,
                    text=reconstructed_messages[current_index],
                )
            )
            occurrence_ids[current_index] = occurrence_id
            self._occurrence_first_frames.setdefault(str(occurrence_id), int(frame_index))
            previous_action = self._action_occurrence_anchor(
                self._last_messages[previous_index]
            )
            current_action = self._action_occurrence_anchor(
                reconstructed_messages[current_index]
            )
            action_changed = bool(
                previous_action
                and current_action
                and previous_action[0] == current_action[0]
                and self._actor_anchor_eq(previous_action[1], current_action[1])
                and previous_action[2] != current_action[2]
            )
            stale_overlay_suppressed += int(action_changed)
            if previous_action or current_action:
                occurrence_diagnostics.append(
                    {
                        "code": (
                            "ACTION_STALE_OVERLAY_SUPPRESSED"
                            if action_changed
                            else "ACTION_OCCURRENCE_REUSED"
                        ),
                        "occurrence_id": occurrence_id,
                        "previous_message_index": int(previous_index),
                        "current_message_index": int(current_index),
                        "previous_text": str(self._last_messages[previous_index]),
                        "current_text": str(reconstructed_messages[current_index]),
                    }
                )
        for current_index in new_message_indices:
            if occurrence_ids[current_index] is not None:
                occurrence_diagnostics.append(
                    {
                        "code": "ACTION_OCCURRENCE_RECOGNITION_UPGRADED",
                        "occurrence_id": str(occurrence_ids[current_index]),
                        "current_message_index": int(current_index),
                        "current_text": str(reconstructed_messages[current_index]),
                    }
                )
                continue
            occurrence_id = self._new_occurrence_id(
                frame_index=frame_index,
                message_index=current_index,
                text=reconstructed_messages[current_index],
            )
            occurrence_ids[current_index] = occurrence_id
            self._occurrence_first_frames.setdefault(str(occurrence_id), int(frame_index))
            if self._action_occurrence_anchor(reconstructed_messages[current_index]):
                occurrence_diagnostics.append(
                    {
                        "code": "ACTION_NEW_OCCURRENCE",
                        "occurrence_id": occurrence_id,
                        "current_message_index": int(current_index),
                        "current_text": str(reconstructed_messages[current_index]),
                    }
                )
        for current_index, occurrence_id in enumerate(occurrence_ids):
            if occurrence_id and self._is_strong_action_text(
                reconstructed_messages[current_index]
            ):
                self._strong_action_occurrence_ids.add(str(occurrence_id))

        occurrence_first_frames = [
            int(self._occurrence_first_frames.get(str(occurrence_id), int(frame_index)))
            for occurrence_id in occurrence_ids
        ]

        out = {
            "frame_index": int(frame_index),
            "scan_mode": str(scan_mode),
            "scanned_blocks": list(scanned_ids),
            "changed_blocks": list(changed_ids),
            "scan_stopped_on_block": scan_stopped_on,
            "minimum_bottom_blocks_scanned": int(minimum_bottom_blocks_scanned),
            "scan_trace": list(scan_trace),
            "ordered_block_lines": ordered_block_lines,
            "ordered_visual_lines": list(ordered_visual_lines),
            "ordered_source_lines": list(ordered_source_lines),
            "reconstructed_messages": list(reconstructed_messages),
            "reconstructed_message_evidence": list(reconstructed_message_evidence),
            "reconstructed_message_keys": list(reconstructed_message_keys),
            "new_messages": list(new_messages),
            "new_message_indices": [int(index) for index in new_message_indices],
            "dropped_as_seen_messages": list(dropped_as_seen_messages),
            "overlap_count": int(overlap_count),
            "occurrence_match_count": int(len(occurrence_matches)),
            "occurrence_reused_count": int(len(occurrence_matches)),
            "occurrence_new_count": int(len(unmatched_message_indices)),
            "occurrence_recognition_upgrade_count": int(
                len(upgraded_message_indices)
            ),
            "stale_overlay_suppressed_count": int(stale_overlay_suppressed),
            "reconstructed_message_occurrence_ids": [str(value) for value in occurrence_ids],
            "reconstructed_message_occurrence_first_frame_indices": list(
                occurrence_first_frames
            ),
            "new_message_occurrence_ids": [
                str(occurrence_ids[index]) for index in new_message_indices
            ],
            "new_message_occurrence_first_frame_indices": [
                int(occurrence_first_frames[index]) for index in new_message_indices
            ],
            "occurrence_diagnostics": occurrence_diagnostics,
            "continuation_stitches": list(reconstruction_debug.get("continuation_stitches") or []),
            "dedup_dropped_messages": list(reconstruction_debug.get("dedup_dropped_messages") or []),
            "visibility_gaps": list(visibility_gaps),
        }

        self._last_messages = list(reconstructed_messages)
        self._last_message_keys = list(reconstructed_message_keys)
        self._last_occurrence_ids = [str(value) for value in occurrence_ids]
        return out

    def _normalize_block_lines(self, lines: List[str]) -> List[str]:
        prepared: List[str] = []
        forced_prefix_candidates_by_ts: Dict[str, int] = {}
        for raw in list(lines or []):
            line = re.sub(r"\s+", " ", str(raw or "").replace("\u00a0", " ")).strip()
            if not line:
                continue
            prepared.append(line)
            if _FORCED_BET_PREFIX_LINE_RE.search(line):
                ts = self._forced_bet_prefix_timestamp_key(line)
                if ts:
                    forced_prefix_candidates_by_ts[ts] = int(forced_prefix_candidates_by_ts.get(ts, 0) or 0) + 1

        out: List[str] = []
        forced_prefix_closed = False
        for line in prepared:
            if _FORCED_BET_BLIND_LINE_RE.search(line):
                forced_prefix_closed = True
                out.append(line)
                continue

            ts = self._forced_bet_prefix_timestamp_key(line)
            allow_forced_prefix_fix = bool(
                (not forced_prefix_closed)
                and ts
                and int(forced_prefix_candidates_by_ts.get(ts, 0) or 0) >= 2
                and _FORCED_BET_PREFIX_LINE_RE.search(line)
            )
            if allow_forced_prefix_fix:
                normalized = str(line)
                for pattern, replacement in _FORCED_BET_OCR_TOKEN_FIXES:
                    normalized = pattern.sub(replacement, normalized)
                out.append(normalized)
            else:
                out.append(line)
        return out

    def _forced_bet_prefix_timestamp_key(self, line: str) -> str:
        match = _FORCED_BET_PREFIX_TS_RE.match(str(line or ""))
        if not match:
            return ""
        return str(match.group("ts") or "").strip().lower().replace("в°", ":").replace("°", ":")

    def _block_key(self, text: str) -> str:
        line = str(text or "").strip().lower().replace("ё", "е")
        line = line.replace("в°", ":").replace("°", ":")
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"[^a-zа-я0-9:#@\[\]().,\-_/ ]+", "", line, flags=re.IGNORECASE)
        return line.strip()

    def _message_key(self, text: str) -> str:
        line = str(text or "").strip().lower().replace("ё", "е")
        line = line.replace("в°", ":").replace("°", ":")
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"[^a-zа-я0-9:#@\[\]().,\-_/ ]+", "", line, flags=re.IGNORECASE)
        return line.strip()

    def _block_eq(self, left: str, right: str) -> bool:
        a = str(left or "").strip()
        b = str(right or "").strip()
        if a == b:
            return True
        if not a or not b:
            return False
        return SequenceMatcher(a=a, b=b).ratio() >= self._stable_match_threshold

    def _message_eq(self, left: str, right: str) -> bool:
        a = str(left or "").strip()
        b = str(right or "").strip()
        if a == b:
            return True
        if not a or not b:
            return False
        if _TIMESTAMP_START_RE.match(a) and _TIMESTAMP_START_RE.match(b):
            nums_a = _NUM_TOKEN_RE.findall(a)
            nums_b = _NUM_TOKEN_RE.findall(b)
            if nums_a and nums_b and nums_a != nums_b:
                return False
        return SequenceMatcher(a=a, b=b).ratio() >= self._message_match_threshold

    def _is_block_changed(self, prev_keys: Optional[List[str]], curr_keys: List[str]) -> bool:
        if prev_keys is None:
            return True
        if list(prev_keys) == list(curr_keys):
            return False
        prev_join = " | ".join(prev_keys)
        curr_join = " | ".join(curr_keys)
        if prev_join and curr_join:
            ratio = SequenceMatcher(a=prev_join, b=curr_join).ratio()
            if ratio >= 0.985:
                return False
        if len(prev_keys) == len(curr_keys) and prev_keys:
            near_equal = 0
            for p, c in zip(prev_keys, curr_keys):
                if self._block_eq(p, c):
                    near_equal += 1
            if (near_equal / float(len(prev_keys))) >= 0.92:
                return False
        return True

    @staticmethod
    def _bbox_payload(block: ChatBlock) -> Dict[str, int | float]:
        return {
            "x1": int(block.x1),
            "y1": int(block.y1),
            "x2": int(block.x2),
            "y2": int(block.y2),
            "top": int(block.y1),
            "bottom": int(block.y2),
            "center_y": (int(block.y1) + int(block.y2)) / 2.0,
        }

    def _reconstruct_messages(
        self,
        ordered_visual_lines: List[str],
        *,
        ordered_source_lines: Optional[List[Dict[str, object]]] = None,
    ) -> Tuple[List[str], Dict[str, Any]]:
        messages: List[str] = []
        message_parts: List[List[Dict[str, Any]]] = []
        continuation_stitches: List[Dict[str, Any]] = []
        source_lines = list(ordered_source_lines or [])

        for line_idx, line in enumerate(ordered_visual_lines):
            for chunk_index, chunk in enumerate(self._split_embedded_timestamps(str(line or ""))):
                text = str(chunk or "").strip()
                if not text:
                    continue
                source_line = (
                    dict(source_lines[line_idx]) if line_idx < len(source_lines) else None
                )
                if _TIMESTAMP_START_RE.match(text):
                    messages.append(text)
                    message_parts.append(
                        (
                            [
                                self._source_part(
                                    source_line,
                                    chunk_index=chunk_index,
                                    text_part=text,
                                    role="head",
                                )
                            ]
                            if source_line is not None
                            else []
                        )
                    )
                    continue
                if messages:
                    attached_to = int(len(messages) - 1)
                    before = str(messages[-1])
                    messages[-1] = f"{messages[-1]} {text}".strip()
                    if source_line is not None:
                        message_parts[-1].append(
                            self._source_part(
                                source_line,
                                chunk_index=chunk_index,
                                text_part=text,
                                role="continuation",
                            )
                        )
                    continuation_stitches.append(
                        {
                            "line_index": int(line_idx),
                            "chunk_text": str(text),
                            "attached_to_message_index": attached_to,
                            "attached_to_message_before": before,
                            "attached_to_message_after": str(messages[-1]),
                        }
                    )
                else:
                    messages.append(text)
                    message_parts.append(
                        (
                            [
                                self._source_part(
                                    source_line,
                                    chunk_index=chunk_index,
                                    text_part=text,
                                    role="head",
                                )
                            ]
                            if source_line is not None
                            else []
                        )
                    )

        deduped: List[str] = []
        deduped_keys: List[str] = []
        deduped_parts: List[List[Dict[str, Any]]] = []
        dedup_dropped_messages: List[str] = []
        for msg, parts in zip(messages, message_parts):
            key = self._message_key(msg)
            if deduped_keys and self._message_eq(deduped_keys[-1], key):
                dedup_dropped_messages.append(str(msg))
                continue
            deduped.append(msg)
            deduped_keys.append(key)
            deduped_parts.append(parts)

        reconstructed_message_evidence = [
            self._message_lineage_payload(
                message_index=message_index,
                reconstructed_text=message,
                source_parts=parts,
            )
            for message_index, (message, parts) in enumerate(zip(deduped, deduped_parts))
            if parts
        ]

        return (
            deduped,
            {
                "continuation_stitches": continuation_stitches,
                "dedup_dropped_messages": dedup_dropped_messages,
                "reconstructed_message_evidence": reconstructed_message_evidence,
            },
        )

    def _source_part(
        self,
        source_line: Dict[str, object],
        *,
        chunk_index: int,
        text_part: str,
        role: str,
    ) -> Dict[str, Any]:
        raw_text = str(source_line.get("raw_text") or text_part)
        raw_chunks = self._split_embedded_timestamps(raw_text)
        raw_text_part = (
            str(raw_chunks[chunk_index])
            if chunk_index < len(raw_chunks)
            else raw_text
        )
        return {
            "source_line_index": int(source_line["source_line_index"]),
            "source_frame_index": int(source_line["source_frame_index"]),
            "block_id": str(source_line["block_id"]),
            "block_order": int(source_line["block_order"]),
            "block_line_index": int(source_line["block_line_index"]),
            "chunk_index": int(chunk_index),
            "role": str(role),
            "raw_text": raw_text,
            "raw_text_part": raw_text_part,
            "normalized_line_text": str(source_line.get("normalized_line_text") or text_part),
            "reconstruction_line_text": str(
                source_line.get("reconstruction_line_text") or text_part
            ),
            "text_part": str(text_part),
            "observed_in_current_frame": bool(
                source_line.get("observed_in_current_frame")
            ),
            "block_bbox": (
                dict(source_line.get("block_bbox") or {})
                if source_line.get("block_bbox")
                else None
            ),
        }

    @staticmethod
    def _message_lineage_payload(
        *,
        message_index: int,
        reconstructed_text: str,
        source_parts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        source_block_refs = list(dict.fromkeys(str(part["block_id"]) for part in source_parts))
        physical_line_indices = list(
            dict.fromkeys(int(part["source_line_index"]) for part in source_parts)
        )
        head_indices = list(
            dict.fromkeys(
                int(part["source_line_index"])
                for part in source_parts
                if part.get("role") == "head"
            )
        )
        continuation_indices = list(
            dict.fromkeys(
                int(part["source_line_index"])
                for part in source_parts
                if part.get("role") == "continuation"
            )
        )
        head_text = str(source_parts[0].get("text_part") or "") if source_parts else ""
        has_timestamp = bool(_TIMESTAMP_START_RE.match(head_text))
        if continuation_indices:
            operation = (
                "timestamp_head_with_continuations"
                if has_timestamp
                else "head_with_continuations"
            )
        else:
            operation = "timestamp_head" if has_timestamp else "single_line"

        boxes = [
            dict(part.get("block_bbox") or {})
            for part in source_parts
            if part.get("block_bbox")
        ]
        bbox: Dict[str, int | float] | None = None
        if boxes:
            x1 = min(int(box["x1"]) for box in boxes)
            y1 = min(int(box["y1"]) for box in boxes)
            x2 = max(int(box["x2"]) for box in boxes)
            y2 = max(int(box["y2"]) for box in boxes)
            bbox = {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "top": y1,
                "bottom": y2,
                "center_y": (y1 + y2) / 2.0,
            }

        normalized_text = unicodedata.normalize("NFKC", str(reconstructed_text))
        normalized_text = re.sub(r"\s+", " ", normalized_text).strip()
        return {
            "message_index": int(message_index),
            "schema_version": "message-reconstruction-evidence.v1",
            "operation": operation,
            "source_block_refs": source_block_refs,
            "ordered_source_lines": [dict(part) for part in source_parts],
            "source_line_count": int(len(physical_line_indices)),
            "head_source_line_indices": head_indices,
            "continuation_source_line_indices": continuation_indices,
            "timestamp_source_line_index": (
                int(head_indices[0]) if has_timestamp and head_indices else None
            ),
            "raw_text_parts": [
                str(part.get("raw_text_part") or part.get("raw_text") or "")
                for part in source_parts
            ],
            "reconstruction_text_parts": [
                str(part.get("text_part") or "") for part in source_parts
            ],
            "reconstructed_text": str(reconstructed_text),
            "normalized_text": normalized_text,
            "bbox": bbox,
        }

    @staticmethod
    def _evidence_signature(
        evidence: Dict[str, Any],
    ) -> Tuple[str, Tuple[Tuple[str, int, int], ...]]:
        anchor = tuple(
            (
                str(line.get("block_id") or ""),
                int(line.get("block_line_index") or 0),
                int(line.get("chunk_index") or 0),
            )
            for line in list(evidence.get("ordered_source_lines") or [])
            if isinstance(line, dict)
        )
        return (
            str(evidence.get("normalized_text") or "").casefold(),
            anchor,
        )

    def _annotate_visibility(
        self,
        *,
        frame_index: int,
        evidence: List[Dict[str, Any]],
        scanned_block_ids: set[str],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Attach only visibility facts supported by actually scanned blocks."""

        current_rows = [dict(row) for row in evidence]
        current_observed_signatures: set[
            Tuple[str, Tuple[Tuple[str, int, int], ...]]
        ] = set()
        for row in current_rows:
            source_blocks = {
                str(block_id) for block_id in list(row.get("source_block_refs") or [])
            }
            source_lines = [
                dict(line)
                for line in list(row.get("ordered_source_lines") or [])
                if isinstance(line, dict)
            ]
            if (
                source_blocks
                and source_blocks.issubset(scanned_block_ids)
                and source_lines
                and all(bool(line.get("observed_in_current_frame")) for line in source_lines)
            ):
                current_observed_signatures.add(self._evidence_signature(row))

        visibility_gaps: List[Dict[str, Any]] = []
        for signature, record in list(self._visible_records.items()):
            source_blocks = {
                str(block_id)
                for block_id in list(record.get("source_block_refs") or [])
            }
            if (
                source_blocks
                and source_blocks.issubset(scanned_block_ids)
                and signature not in current_observed_signatures
            ):
                gap = {
                    "state": "absent_after_previous_visibility",
                    "absent_frame_index": int(frame_index),
                    "last_visible_frame_index": int(record["last_visible_frame_index"]),
                    "reconstructed_text": str(record.get("reconstructed_text") or ""),
                    "source_block_refs": list(record.get("source_block_refs") or []),
                    "ordered_source_line_refs": [
                        {
                            "source_line_index": int(line.get("source_line_index") or 0),
                            "block_id": str(line.get("block_id") or ""),
                            "block_line_index": int(line.get("block_line_index") or 0),
                        }
                        for line in list(record.get("ordered_source_lines") or [])
                        if isinstance(line, dict)
                    ],
                }
                self._visibility_gaps[signature] = dict(gap)
                visibility_gaps.append(gap)
                del self._visible_records[signature]

        previous_by_signature = {
            self._evidence_signature(row): row
            for row in self._last_reconstruction_evidence
            if bool(dict(row.get("visibility") or {}).get("observed_in_current_frame"))
        }
        previous_signatures = list(previous_by_signature)
        annotated: List[Dict[str, Any]] = []

        for row in current_rows:
            signature = self._evidence_signature(row)
            text_key, anchor = signature
            observed_now = signature in current_observed_signatures
            gap = self._visibility_gaps.get(signature)
            possible_viewport_change = any(
                previous_text == text_key and previous_anchor != anchor
                for previous_text, previous_anchor in previous_signatures
            )
            if not possible_viewport_change:
                possible_viewport_change = any(
                    gap_text == text_key and gap_anchor != anchor
                    for gap_text, gap_anchor in self._visibility_gaps
                )

            if not observed_now:
                visibility = {
                    "state": "unknown",
                    "observed_in_current_frame": False,
                    "previous_frame_index": None,
                    "last_visible_frame_index": None,
                    "gap_start_frame_index": None,
                    "possible_viewport_change": None,
                }
                visibility_break_before = False
            elif gap is not None:
                visibility = {
                    "state": "reappeared_after_absence",
                    "observed_in_current_frame": True,
                    "previous_frame_index": None,
                    "last_visible_frame_index": int(gap["last_visible_frame_index"]),
                    "gap_start_frame_index": int(gap["absent_frame_index"]),
                    "possible_viewport_change": True if possible_viewport_change else None,
                }
                visibility_break_before = True
                del self._visibility_gaps[signature]
            elif signature in previous_by_signature:
                previous_frame_index = self._last_processed_frame_index
                visibility = {
                    "state": "continued_visibility",
                    "observed_in_current_frame": True,
                    "previous_frame_index": (
                        int(previous_frame_index)
                        if previous_frame_index is not None
                        else None
                    ),
                    "last_visible_frame_index": (
                        int(previous_frame_index)
                        if previous_frame_index is not None
                        else None
                    ),
                    "gap_start_frame_index": None,
                    "possible_viewport_change": None,
                }
                visibility_break_before = False
            else:
                visibility = {
                    "state": "observed_in_current_frame",
                    "observed_in_current_frame": True,
                    "previous_frame_index": None,
                    "last_visible_frame_index": None,
                    "gap_start_frame_index": None,
                    "possible_viewport_change": True if possible_viewport_change else None,
                }
                visibility_break_before = bool(possible_viewport_change)

            row["visibility"] = visibility
            row["visibility_break_before"] = bool(visibility_break_before)
            annotated.append(row)
            if observed_now:
                self._visible_records[signature] = {
                    **row,
                    "last_visible_frame_index": int(frame_index),
                }

        self._last_reconstruction_evidence = [dict(row) for row in annotated]
        self._last_processed_frame_index = int(frame_index)
        return annotated, visibility_gaps

    def _split_embedded_timestamps(self, line: str) -> List[str]:
        text = str(line or "").strip()
        if not text:
            return []
        matches = list(_TIMESTAMP_ANY_RE.finditer(text))
        if len(matches) <= 1:
            return [text]
        out: List[str] = []
        for idx, match in enumerate(matches):
            start = int(match.start())
            end = int(matches[idx + 1].start()) if idx + 1 < len(matches) else len(text)
            part = str(text[start:end]).strip()
            if part:
                out.append(part)
        if matches and int(matches[0].start()) > 0:
            prefix = str(text[: int(matches[0].start())]).strip()
            if prefix:
                out.insert(0, prefix)
        if out:
            return out
        return [text]

    def _tail_head_overlap(self, prev_keys: List[str], curr_keys: List[str]) -> int:
        if not prev_keys or not curr_keys:
            return 0
        max_len = min(len(prev_keys), len(curr_keys))
        for overlap in range(max_len, 0, -1):
            ok = True
            for idx in range(overlap):
                if not self._message_eq(prev_keys[len(prev_keys) - overlap + idx], curr_keys[idx]):
                    ok = False
                    break
            if ok:
                return int(overlap)
        return 0

    def _occurrence_alignment(
        self,
        previous_messages: List[str],
        current_messages: List[str],
    ) -> List[Tuple[int, int]]:
        """Return an ordered one-to-one visual-occurrence alignment.

        Chat history is a persistent viewport.  A full rescan may alter every OCR
        spelling and line hash, so suffix equality alone is insufficient.  The
        small (normally <= 21 row) LCS keeps still-visible rows attached to their
        prior occurrence while leaving appended rows as genuinely new evidence.
        """

        previous_count = len(previous_messages)
        current_count = len(current_messages)
        if not previous_count or not current_count:
            return []
        lengths = [
            [0] * (current_count + 1) for _ in range(previous_count + 1)
        ]
        for previous_index in range(previous_count - 1, -1, -1):
            for current_index in range(current_count - 1, -1, -1):
                if self._occurrence_eq(
                    previous_messages[previous_index],
                    current_messages[current_index],
                ):
                    lengths[previous_index][current_index] = (
                        1 + lengths[previous_index + 1][current_index + 1]
                    )
                else:
                    lengths[previous_index][current_index] = max(
                        lengths[previous_index + 1][current_index],
                        lengths[previous_index][current_index + 1],
                    )

        matches: List[Tuple[int, int]] = []
        previous_index = 0
        current_index = 0
        while previous_index < previous_count and current_index < current_count:
            if self._occurrence_eq(
                previous_messages[previous_index],
                current_messages[current_index],
            ) and lengths[previous_index][current_index] == (
                1 + lengths[previous_index + 1][current_index + 1]
            ):
                matches.append((previous_index, current_index))
                previous_index += 1
                current_index += 1
            elif lengths[previous_index + 1][current_index] >= lengths[previous_index][current_index + 1]:
                previous_index += 1
            else:
                current_index += 1
        return matches

    def _occurrence_eq(self, previous: str, current: str) -> bool:
        if self._message_eq(self._message_key(previous), self._message_key(current)):
            return True
        previous_hand = self._hand_boundary_id(previous)
        current_hand = self._hand_boundary_id(current)
        if previous_hand is not None and current_hand is not None:
            return previous_hand == current_hand
        previous_street = self._street_occurrence_anchor(previous)
        current_street = self._street_occurrence_anchor(current)
        if previous_street is not None and current_street is not None:
            return previous_street == current_street
        previous_action = self._action_occurrence_anchor(previous)
        current_action = self._action_occurrence_anchor(current)
        if previous_action is None or current_action is None:
            return False
        if previous_action[0] != current_action[0] or not self._actor_anchor_eq(
            previous_action[1], current_action[1]
        ):
            return False
        if previous_action[2] == current_action[2]:
            previous_amount = previous_action[3]
            current_amount = current_action[3]
            return not (
                previous_amount is not None
                and current_amount is not None
                and int(previous_amount) != int(current_amount)
            )
        # The evidence-backed glyph confusion is FOLD <-> CALL (c6pac/cépac
        # versus cOpac).  Keep this one ambiguity inside a still-visible row;
        # other action changes are distinct logical occurrences.
        return {previous_action[2], current_action[2]} == {"fold", "call"}

    def _filter_matches_at_new_hand_boundary(
        self,
        matches: List[Tuple[int, int]],
        *,
        current_messages: List[str],
    ) -> List[Tuple[int, int]]:
        """Never reuse a visual occurrence across an observed new-hand row."""

        boundaries = [
            (index, self._hand_boundary_id(message))
            for index, message in enumerate(current_messages)
        ]
        boundaries = [row for row in boundaries if row[1]]
        if not boundaries:
            return list(matches)

        boundary_index, hand_id = boundaries[-1]
        is_new_hand = str(hand_id) != str(self._active_visual_hand_id or "")
        self._active_visual_hand_id = str(hand_id)
        if not is_new_hand:
            return list(matches)
        self._active_visual_street_anchor = None

        # Rows above the marker can still be the previous hand's visible tail.
        # The marker and every row below it belong to a new occurrence domain.
        return [
            (previous_index, current_index)
            for previous_index, current_index in matches
            if int(current_index) < int(boundary_index)
        ]

    @staticmethod
    def _hand_boundary_id(text: str) -> Optional[str]:
        match = _HAND_BOUNDARY_RE.search(str(text or ""))
        if match is None:
            return None
        return str(match.group("hand_id") or "").strip() or None

    def _filter_matches_at_new_street_boundary(
        self,
        matches: List[Tuple[int, int]],
        *,
        current_messages: List[str],
    ) -> List[Tuple[int, int]]:
        boundaries = [
            (index, self._street_occurrence_anchor(message))
            for index, message in enumerate(current_messages)
        ]
        boundaries = [row for row in boundaries if row[1] is not None]
        if not boundaries:
            return list(matches)

        boundary_index, street_anchor = boundaries[-1]
        is_new_street = street_anchor != self._active_visual_street_anchor
        self._active_visual_street_anchor = street_anchor
        if not is_new_street:
            return list(matches)
        return [
            (previous_index, current_index)
            for previous_index, current_index in matches
            if int(current_index) < int(boundary_index)
        ]

    def _result_occurrence_alignment(
        self,
        previous_messages: List[str],
        current_messages: List[str],
        *,
        existing_matches: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Match result rows separately so they cannot perturb action LCS."""

        used_previous = {int(row[0]) for row in existing_matches}
        used_current = {int(row[1]) for row in existing_matches}
        previous_rows = [
            (index, self._result_occurrence_anchor(message))
            for index, message in enumerate(previous_messages)
            if index not in used_previous
        ]
        current_rows = [
            (index, self._result_occurrence_anchor(message))
            for index, message in enumerate(current_messages)
            if index not in used_current
        ]
        previous_rows = [row for row in previous_rows if row[1] is not None]
        current_rows = [row for row in current_rows if row[1] is not None]
        if not previous_rows or not current_rows:
            return []

        matches: List[Tuple[int, int]] = []
        previous_cursor = 0
        for current_index, current_anchor in current_rows:
            for offset in range(previous_cursor, len(previous_rows)):
                previous_index, previous_anchor = previous_rows[offset]
                if not self._result_anchor_eq(previous_anchor, current_anchor):
                    continue
                matches.append((int(previous_index), int(current_index)))
                previous_cursor = offset + 1
                break
        return matches

    @staticmethod
    def _result_anchor_eq(
        previous: Tuple[str, str, str, int | None] | None,
        current: Tuple[str, str, str, int | None] | None,
    ) -> bool:
        if previous is None or current is None:
            return False
        return bool(
            previous[0] == current[0]
            and ChatBlockReconstructor._actor_anchor_eq(previous[1], current[1])
            and previous[2] == current[2]
            and previous[3] is not None
            and current[3] is not None
            and int(previous[3]) == int(current[3])
        )

    @staticmethod
    def _street_occurrence_anchor(text: str) -> Tuple[str, str] | None:
        """Match one still-visible dealer street row across OCR/card drift."""

        value = str(text or "").strip()
        timestamp_match = _TIMESTAMP_START_RE.match(value)
        if timestamp_match is None:
            return None
        timestamp = str(timestamp_match.group(0) or "").strip(" []").replace("°", ":")
        plain = unicodedata.normalize("NFKD", value[timestamp_match.end() :])
        token = "".join(ch for ch in plain if not unicodedata.combining(ch)).casefold()
        token = re.sub(r"[^a-zа-я]+", " ", token, flags=re.IGNORECASE)
        if not re.search(r"\bpas\w*", token, flags=re.IGNORECASE):
            return None
        if re.search(r"\b(?:onon\w*|onan\w*|non)\b", token, flags=re.IGNORECASE):
            return timestamp, "flop"
        if re.search(r"\bte+p\w*", token, flags=re.IGNORECASE):
            return timestamp, "turn"
        if re.search(r"\b(?:riv\w*|pube\w*|pue\w*|puse\w*)\b", token, flags=re.IGNORECASE):
            return timestamp, "river"
        return None

    @staticmethod
    def _actor_anchor_eq(previous: str, current: str) -> bool:
        if previous == current:
            return True
        match = SequenceMatcher(a=str(previous), b=str(current)).find_longest_match()
        ratio = match.size / max(1, min(len(str(previous)), len(str(current))))
        return bool(match.size >= 5 and ratio >= 0.75)

    @staticmethod
    def _is_strong_action_text(text: str) -> bool:
        value = str(text or "")
        timestamp_match = _TIMESTAMP_START_RE.match(value)
        if timestamp_match is None:
            return False
        action_match = _OCCURRENCE_ACTION_TOKEN_RE.search(
            value[timestamp_match.end() :]
        )
        if action_match is None:
            return False
        token = str(action_match.group(0) or "").casefold()
        anchor = ChatBlockReconstructor._action_occurrence_anchor(value)
        if action_match.lastgroup == "raise":
            return bool(anchor is not None and anchor[3] is not None)
        return not (
            action_match.lastgroup == "forced_bet"
            and re.fullmatch(r"crae[mn]t\w*", token, flags=re.IGNORECASE)
        )

    @staticmethod
    def _action_occurrence_anchor(text: str) -> Tuple[str, str, str, int | None] | None:
        value = str(text or "").strip()
        timestamp_match = _TIMESTAMP_START_RE.match(value)
        if timestamp_match is None:
            return None
        timestamp = str(timestamp_match.group(0) or "").strip(" []").replace("°", ":")
        remainder = value[timestamp_match.end() :]
        action_match = _OCCURRENCE_ACTION_TOKEN_RE.search(remainder)
        if action_match is None:
            return None
        actor_tokens = _OCCURRENCE_ACTOR_TOKEN_RE.findall(
            remainder[: action_match.start()]
        )
        if not actor_tokens:
            return None
        actor = (
            str(actor_tokens[-1])
            .casefold()
            .replace("ё", "е")
            .translate(_OCCURRENCE_ACTOR_VISUAL_MAP)
        )
        action = str(action_match.lastgroup or "")
        amount_match = _OCCURRENCE_AMOUNT_RE.search(
            remainder[action_match.end() :]
        )
        amount = (
            int(re.sub(r"\D+", "", str(amount_match.group("amount"))))
            if amount_match is not None
            else None
        )
        return timestamp, actor, action, amount

    @staticmethod
    def _result_occurrence_anchor(text: str) -> Tuple[str, str, str, int | None] | None:
        value = str(text or "").strip()
        timestamp_match = _TIMESTAMP_START_RE.match(value)
        if timestamp_match is None:
            return None
        timestamp = str(timestamp_match.group(0) or "").strip(" []").replace("°", ":")
        remainder = value[timestamp_match.end() :]
        result_match = _OCCURRENCE_RESULT_TOKEN_RE.search(remainder)
        if result_match is None:
            return None
        actor_tokens = _OCCURRENCE_ACTOR_TOKEN_RE.findall(
            remainder[: result_match.start()]
        )
        if not actor_tokens:
            return None
        actor = (
            str(actor_tokens[-1])
            .casefold()
            .replace("ё", "е")
            .translate(_OCCURRENCE_ACTOR_VISUAL_MAP)
        )
        amount_match = _OCCURRENCE_AMOUNT_RE.search(
            remainder[result_match.end() :]
        )
        amount = (
            int(re.sub(r"\D+", "", str(amount_match.group("amount"))))
            if amount_match is not None
            else None
        )
        return timestamp, actor, str(result_match.lastgroup or ""), amount

    @staticmethod
    def _new_occurrence_id(*, frame_index: int, message_index: int, text: str) -> str:
        payload = f"{int(frame_index)}|{int(message_index)}|{str(text)}"
        return "actocc_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

"""Structured chat reconstruction from manually segmented chat blocks."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from app.roi.chat_blocks import ChatBlock


_TIMESTAMP_START_RE = re.compile(r"^\s*\[?\d{1,3}[:°В°]\d{2}\]?\s*", re.IGNORECASE)
_TIMESTAMP_ANY_RE = re.compile(r"\[?\d{1,3}[:°В°]\d{2}\]?", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"\d+")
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

    def reset(self) -> None:
        self._baseline_done = False
        self._blocks = {}
        self._last_messages = []
        self._last_message_keys = []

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
                "reconstructed_messages": [],
                "reconstructed_message_keys": [],
                "new_messages": [],
                "dropped_as_seen_messages": [],
                "overlap_count": 0,
                "continuation_stitches": [],
                "dedup_dropped_messages": [],
            }

        scan_mode = "baseline_full_scan" if not self._baseline_done else "incremental_bottom_up"
        scanned_ids: List[str] = []
        changed_ids: List[str] = []
        scan_stopped_on: Optional[str] = None
        scan_trace: List[Dict[str, object]] = []
        scanned_count = 0
        minimum_bottom_blocks_scanned = min(len(ordered_blocks), int(self._min_bottom_scan_blocks))

        if not self._baseline_done:
            scan_plan = ordered_blocks
        else:
            scan_plan = list(reversed(ordered_blocks))

        for block in scan_plan:
            lines = self._normalize_block_lines(read_block_lines(block))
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
                self._blocks[block.block_id] = _BlockSnapshot(lines=list(lines), block_keys=list(block_keys))
                changed_ids.append(str(block.block_id))
                continue

            # Incremental rule: stop only after scanning a minimum set of bottom blocks.
            if stop_eligible:
                scan_stopped_on = str(block.block_id)
                break

        self._baseline_done = True

        ordered_block_lines: List[Dict[str, object]] = []
        ordered_visual_lines: List[str] = []
        for block in ordered_blocks:
            snap = self._blocks.get(block.block_id)
            lines = list(snap.lines) if snap is not None else []
            ordered_block_lines.append(
                {
                    "block_id": str(block.block_id),
                    "order_index": int(block.order_index),
                    "lines": list(lines),
                }
            )
            ordered_visual_lines.extend(lines)

        reconstructed_messages, reconstruction_debug = self._reconstruct_messages(ordered_visual_lines)
        reconstructed_message_keys = [self._message_key(msg) for msg in reconstructed_messages]
        overlap_count = self._tail_head_overlap(self._last_message_keys, reconstructed_message_keys)
        new_messages = list(reconstructed_messages[overlap_count:]) if reconstructed_messages else []
        dropped_as_seen_messages = list(reconstructed_messages[:overlap_count]) if overlap_count > 0 else []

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
            "reconstructed_messages": list(reconstructed_messages),
            "reconstructed_message_keys": list(reconstructed_message_keys),
            "new_messages": list(new_messages),
            "dropped_as_seen_messages": list(dropped_as_seen_messages),
            "overlap_count": int(overlap_count),
            "continuation_stitches": list(reconstruction_debug.get("continuation_stitches") or []),
            "dedup_dropped_messages": list(reconstruction_debug.get("dedup_dropped_messages") or []),
        }

        self._last_messages = list(reconstructed_messages)
        self._last_message_keys = list(reconstructed_message_keys)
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

    def _reconstruct_messages(self, ordered_visual_lines: List[str]) -> Tuple[List[str], Dict[str, Any]]:
        messages: List[str] = []
        continuation_stitches: List[Dict[str, Any]] = []

        for line_idx, line in enumerate(ordered_visual_lines):
            for chunk in self._split_embedded_timestamps(str(line or "")):
                text = str(chunk or "").strip()
                if not text:
                    continue
                if _TIMESTAMP_START_RE.match(text):
                    messages.append(text)
                    continue
                if messages:
                    attached_to = int(len(messages) - 1)
                    before = str(messages[-1])
                    messages[-1] = f"{messages[-1]} {text}".strip()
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

        deduped: List[str] = []
        deduped_keys: List[str] = []
        dedup_dropped_messages: List[str] = []
        for msg in messages:
            key = self._message_key(msg)
            if deduped_keys and self._message_eq(deduped_keys[-1], key):
                dedup_dropped_messages.append(str(msg))
                continue
            deduped.append(msg)
            deduped_keys.append(key)

        return (
            deduped,
            {
                "continuation_stitches": continuation_stitches,
                "dedup_dropped_messages": dedup_dropped_messages,
            },
        )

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

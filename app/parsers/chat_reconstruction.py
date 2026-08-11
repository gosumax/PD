"""Structured chat reconstruction from manually segmented chat blocks."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import unicodedata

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
        self._last_reconstruction_evidence: List[Dict[str, Any]] = []
        self._last_processed_frame_index: Optional[int] = None
        self._visible_records: Dict[Tuple[str, Tuple[Tuple[str, int, int], ...]], Dict[str, Any]] = {}
        self._visibility_gaps: Dict[Tuple[str, Tuple[Tuple[str, int, int], ...]], Dict[str, Any]] = {}

    def reset(self) -> None:
        self._baseline_done = False
        self._blocks = {}
        self._last_messages = []
        self._last_message_keys = []
        self._last_reconstruction_evidence = []
        self._last_processed_frame_index = None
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
                "reconstructed_message_evidence": [],
                "reconstructed_message_keys": [],
                "new_messages": [],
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
            "ordered_source_lines": list(ordered_source_lines),
            "reconstructed_messages": list(reconstructed_messages),
            "reconstructed_message_evidence": list(reconstructed_message_evidence),
            "reconstructed_message_keys": list(reconstructed_message_keys),
            "new_messages": list(new_messages),
            "dropped_as_seen_messages": list(dropped_as_seen_messages),
            "overlap_count": int(overlap_count),
            "continuation_stitches": list(reconstruction_debug.get("continuation_stitches") or []),
            "dedup_dropped_messages": list(reconstruction_debug.get("dedup_dropped_messages") or []),
            "visibility_gaps": list(visibility_gaps),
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

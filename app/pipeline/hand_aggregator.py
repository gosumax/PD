"""Hand Aggregator - merges frame-level chat events into hand foundation."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from app.models.frame_record import FrameResult
from app.models.hand_record import (
    ChatEvent,
    HandRecord,
    ShowdownInfo,
    StackSnapshot,
    WinnerInfo,
)
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_assembler import HandAssembler
from app.inference.table_anchors import extract_table_anchor_stream


def _event_get(event: Any, key: str, default: Any = None) -> Any:
    if isinstance(event, dict):
        return event.get(key, default)
    return getattr(event, key, default)


FORCED_BET_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
RESULT_EVENT_TYPES = {
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
    "shows",
    "shows_hand",
    "doesnt_show_hand",
}
SEMANTIC_COLLAPSE_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {
    "raises_to",
    "folds",
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
}
SHOWDOWN_PREFIX_EVENT_TYPES = {"shows", "shows_hand", "doesnt_show_hand"}
HAND_OPENING_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {
    "hand_start",
    "new_hand",
    "hole_cards_dealt",
    "ante_set",
    "blinds_set",
}
LINE_CLASS_KEYS = (
    "action_candidate",
    "street_marker_candidate",
    "winner_or_return_candidate",
    "system_noise",
    "player_chat",
    "board_or_cards_candidate",
    "unknown_noise",
)


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _event_type(event: Dict[str, Any]) -> str:
    return str(event.get("event_type") or "").strip().lower()


def _normalize_semantic_actor(value: Any) -> str:
    actor = str(value or "").strip().lower().replace("ё", "е").replace("с‘", "е")
    actor = actor.translate(
        str.maketrans(
            {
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
        )
    )
    actor = re.sub(r"[^a-zа-я0-9_.-]+", "", actor, flags=re.IGNORECASE)
    return actor


def _alias_containment_score(actor_key: str, known_key: str) -> float:
    a = str(actor_key or "").strip()
    b = str(known_key or "").strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 4:
        return 0.0
    if a in b or b in a:
        coverage = float(min(len(a), len(b))) / float(max(len(a), len(b)))
        if coverage >= 0.45:
            return 0.90 + 0.09 * coverage
    return 0.0


def _actors_semantically_match(actor_key: str, known_key: str) -> bool:
    a = str(actor_key or "").strip()
    b = str(known_key or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    if _alias_containment_score(a, b) >= 0.92:
        return True
    return SequenceMatcher(a=a, b=b).ratio() >= 0.90


def _normalized_event_text(event: Dict[str, Any]) -> str:
    return str(event.get("normalized_line") or event.get("raw_line") or "").strip().lower()


class HandAggregator:
    """Aggregates multiple frame results into a stable hand record."""

    def __init__(self) -> None:
        self.chat_parser = ChatParser()
        self.hand_assembler = HandAssembler()

    def aggregate_frames(self, frame_results: List[FrameResult]) -> HandRecord:
        if not frame_results:
            return HandRecord()

        aggregate_started = time.perf_counter()
        record = HandRecord()
        record.frame_refs = [fr.parser_meta.image_path for fr in frame_results if fr.parser_meta.image_path]

        merge_started = time.perf_counter()
        canonical_events = self._merge_canonical_events(frame_results)
        merge_elapsed = time.perf_counter() - merge_started
        record.canonical_events = canonical_events
        record.chat_events = [self._to_chat_event_model(ev, idx) for idx, ev in enumerate(canonical_events)]
        record.hand_id = self._extract_hand_id(canonical_events)

        record.seat_map = self._build_seat_map(frame_results)
        record.starting_stacks = self._aggregate_stacks(frame_results, record.seat_map)
        record.players = list(record.seat_map.values())

        table_anchor_started = time.perf_counter()
        table_anchor_stream = extract_table_anchor_stream(frame_results)
        table_anchor_elapsed = time.perf_counter() - table_anchor_started

        hand_assembly_started = time.perf_counter()
        assembly_bundle = self.hand_assembler.assemble(
            canonical_events,
            seat_map=record.seat_map,
            starting_stacks=record.starting_stacks,
            room="PokerDom",
            table_anchor_stream=table_anchor_stream,
        )
        hand_assembly_elapsed = time.perf_counter() - hand_assembly_started
        record.assembled_hands = list(assembly_bundle.get("hands") or [])
        record.hand_assembly_report = dict(assembly_bundle.get("report") or {})
        line_classification_report = self._aggregate_chat_line_classification(frame_results)
        if line_classification_report:
            record.hand_assembly_report["chat_line_classification"] = line_classification_report

        runtime_timing = dict(record.hand_assembly_report.get("runtime_timing") or {})
        table_anchor_timing = dict(table_anchor_stream.get("timing") or {})
        table_anchor_runtime = {
            "timing": table_anchor_timing,
            "summary": dict(table_anchor_stream.get("summary") or {}),
            "config": dict(table_anchor_stream.get("config") or {}),
        }
        runtime_timing.update(
            {
                "aggregate_frames_total_sec": float(round(time.perf_counter() - aggregate_started, 6)),
                "merge_dedup_worker_sec": float(round(merge_elapsed, 6)),
                "table_anchor_extraction_sec": float(round(table_anchor_elapsed, 6)),
                "hand_assembly_total_sec": float(round(hand_assembly_elapsed, 6)),
                "table_anchor": table_anchor_runtime,
            }
        )
        record.hand_assembly_report["runtime_timing"] = runtime_timing

        if record.assembled_hands:
            first_hand = dict(record.assembled_hands[0])
            record.hand_timeline = first_hand
            if first_hand.get("hand_id"):
                record.hand_id = str(first_hand.get("hand_id"))
        else:
            record.hand_timeline = self._build_hand_timeline(record, canonical_events)

        record.actions = self.chat_parser.events_to_actions(canonical_events)
        record.board = self.chat_parser.extract_board_cards(canonical_events)
        record.board_from_chat = bool(record.board)
        record.showdown = self._extract_showdown(canonical_events)
        record.winners = self._extract_winners(canonical_events)
        record.confidence_summary = self._calculate_confidence(frame_results, record)
        return record

    def _aggregate_chat_line_classification(self, frame_results: Iterable[FrameResult]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "lines_total": 0,
            "action_candidate_count": 0,
            "street_marker_candidate_count": 0,
            "winner_or_return_candidate_count": 0,
            "system_noise_count": 0,
            "player_chat_count": 0,
            "board_or_cards_candidate_count": 0,
            "unknown_noise_count": 0,
            "skipped_lines_count": 0,
            "snapshots_analyzed_count": 0,
            "filtered_lines_sample": [],
        }
        filtered_sample: List[Dict[str, Any]] = []

        for frame in frame_results:
            table_context = frame.table_context
            if bool(getattr(table_context, "chat_snapshot_reused", False)):
                continue

            stats = dict(getattr(table_context, "chat_line_class_stats", {}) or {})
            rows = list(getattr(table_context, "chat_line_classification", []) or [])
            if not stats and not rows:
                continue

            out["snapshots_analyzed_count"] = int(out.get("snapshots_analyzed_count", 0) or 0) + 1
            out["lines_total"] = int(out.get("lines_total", 0) or 0) + int(stats.get("lines_total", len(rows)) or len(rows))
            out["skipped_lines_count"] = int(out.get("skipped_lines_count", 0) or 0) + int(
                getattr(table_context, "chat_skipped_lines_count", 0) or stats.get("skipped_lines_count", 0) or 0
            )

            for line_class in LINE_CLASS_KEYS:
                metric_name = f"{line_class}_count"
                out[metric_name] = int(out.get(metric_name, 0) or 0) + int(stats.get(metric_name, 0) or 0)

            for row in rows:
                if not isinstance(row, dict):
                    continue
                if not bool(row.get("skipped_from_event_mapping")):
                    continue
                if len(filtered_sample) >= 80:
                    break
                filtered_sample.append(
                    {
                        "raw_line": str(row.get("raw_line") or ""),
                        "normalized_line": str(row.get("normalized_line") or ""),
                        "line_class": str(row.get("line_class") or ""),
                        "line_class_reason": str(row.get("line_class_reason") or ""),
                        "line_class_confidence": float(row.get("line_class_confidence") or 0.0),
                        "noise_subtype": row.get("noise_subtype"),
                        "skipped_from_event_mapping": bool(row.get("skipped_from_event_mapping")),
                    }
                )

        out["filtered_lines_sample"] = filtered_sample[:80]
        return out

    def _merge_canonical_events(self, frame_results: Iterable[FrameResult]) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        last_seen_frame: Dict[tuple, int] = {}
        recent_semantic: List[Dict[str, Any]] = []
        last_action_frame_pos: Optional[int] = None
        last_result_frame_pos: Optional[int] = None

        for frame_pos, frame in enumerate(frame_results):
            events = list(frame.table_context.chat_events or [])
            for event_pos, event in enumerate(events):
                if not isinstance(event, dict):
                    continue
                line_hash = str(event.get("line_hash") or "").strip()
                if not line_hash:
                    raw_line = str(event.get("raw_line") or event.get("raw_text") or "").strip()
                    evt_type = str(event.get("event_type") or "").strip()
                    line_hash = f"{evt_type}:{raw_line}"
                fingerprint = (
                    str(event.get("hand_id") or ""),
                    str(event.get("event_type") or ""),
                    str(event.get("street") or ""),
                    line_hash,
                    str(event.get("nick_resolved") or event.get("nick_raw") or ""),
                    _event_get(event, "amount"),
                    _event_get(event, "line_index"),
                )
                prev_frame_pos = last_seen_frame.get(fingerprint)
                last_seen_frame[fingerprint] = int(frame_pos)
                # Suppress cache-reused duplicates from adjacent frames but keep
                # legitimate repeated lines when they reappear later in the stream.
                if prev_frame_pos is not None and (frame_pos - prev_frame_pos) <= 1:
                    continue
                row = dict(event)
                row["_merge_frame_pos"] = int(frame_pos)
                row["_merge_event_pos"] = int(event_pos)
                row["_source_frame_index"] = _safe_int(getattr(frame.parser_meta, "frame_index", None))
                if self._should_temporally_collapse_semantic_duplicate(
                    row=row,
                    frame_pos=int(frame_pos),
                    recent_semantic=recent_semantic,
                    last_action_frame_pos=last_action_frame_pos,
                    last_result_frame_pos=last_result_frame_pos,
                ):
                    continue
                merged.append(row)
                self._track_semantic_event(
                    row=row,
                    frame_pos=int(frame_pos),
                    recent_semantic=recent_semantic,
                )

                et = _event_type(row)
                if et in ACTION_EVENT_TYPES:
                    last_action_frame_pos = int(frame_pos)
                if et in RESULT_EVENT_TYPES:
                    last_action_frame_pos = None
                    last_result_frame_pos = int(frame_pos)

        return self._trim_leading_showdown_prefix(merged)

    def _semantic_window_for_event(self, event_type: str) -> int:
        et = str(event_type or "").strip().lower()
        if et in {"posts_ante", "posts_small_blind", "posts_big_blind"}:
            return 20
        if et == "raises_to":
            return 10
        if et in {"folds", "uncalled_bet_returned", "collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
            return 8
        return 2

    def _should_temporally_collapse_semantic_duplicate(
        self,
        *,
        row: Dict[str, Any],
        frame_pos: int,
        recent_semantic: List[Dict[str, Any]],
        last_action_frame_pos: Optional[int],
        last_result_frame_pos: Optional[int],
    ) -> bool:
        et = _event_type(row)
        if et not in SEMANTIC_COLLAPSE_EVENT_TYPES:
            return False

        actor_key = _normalize_semantic_actor(
            row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or ""
        )
        actor_raw_key = _normalize_semantic_actor(row.get("nick_raw") or "")
        amount = _safe_int(row.get("amount"))
        street = str(row.get("street") or "").strip().lower()
        pot_type = str(row.get("pot_type") or "").strip().lower()
        pattern_name = str(row.get("pattern_name") or "").strip().lower()
        text = _normalized_event_text(row)

        if et == "raises_to" and pattern_name.endswith("_no_nick") and amount is not None:
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 12:
                    break
                if str(prev.get("event_type") or "") == "raises_to" and _safe_int(prev.get("amount")) == int(amount):
                    return True

        if (
            et in FORCED_BET_EVENT_TYPES
            and pattern_name.endswith("_no_nick")
            and last_action_frame_pos is not None
            and (int(frame_pos) - int(last_action_frame_pos)) <= 12
        ):
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 20:
                    break
                if str(prev.get("event_type") or "") == et:
                    return True

        if (
            et == "posts_ante"
            and pattern_name.endswith("_no_nick")
            and last_result_frame_pos is not None
            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
        ):
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 20:
                    break
                if str(prev.get("event_type") or "") == "posts_ante":
                    return True

        if (
            et in {"posts_small_blind", "posts_big_blind"}
            and last_result_frame_pos is not None
            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
        ):
            # Post-result blind tails frequently replay stale opening lines with
            # shifted actor OCR; collapse by event+amount unless a fresh ante block
            # has already started after result.
            has_ante_after_result = any(
                str(prev.get("event_type") or "") == "posts_ante"
                and int(prev.get("frame_pos", frame_pos)) > int(last_result_frame_pos)
                for prev in recent_semantic
            )
            if not has_ante_after_result:
                for prev in reversed(recent_semantic):
                    delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                    if delta > 24:
                        break
                    if str(prev.get("event_type") or "") != et:
                        continue
                    prev_amount = _safe_int(prev.get("amount"))
                    if amount is not None and prev_amount is not None and int(amount) != int(prev_amount):
                        continue
                    return True

        window = self._semantic_window_for_event(et)
        for prev in reversed(recent_semantic):
            prev_frame = int(prev.get("frame_pos", frame_pos))
            delta = int(frame_pos - prev_frame)
            if delta > window:
                break

            prev_type = str(prev.get("event_type") or "")
            if prev_type != et:
                continue

            prev_street = str(prev.get("street") or "").strip().lower()
            if street and prev_street and street != prev_street:
                continue

            prev_pot_type = str(prev.get("pot_type") or "").strip().lower()
            if pot_type and prev_pot_type and pot_type != prev_pot_type:
                continue

            prev_actor = str(prev.get("actor_key") or "")
            prev_actor_raw = str(prev.get("actor_raw_key") or "")
            prev_amount = _safe_int(prev.get("amount"))
            prev_text = str(prev.get("text") or "")

            if et == "posts_ante":
                same_actor_key = bool(actor_key and prev_actor and actor_key == prev_actor)
                same_raw_actor_key = bool(actor_raw_key and prev_actor_raw and actor_raw_key == prev_actor_raw)
                if same_actor_key or same_raw_actor_key:
                    if amount is not None and prev_amount is not None and int(amount) != int(prev_amount):
                        if (
                            last_action_frame_pos is not None
                            and (int(frame_pos) - int(last_action_frame_pos)) <= 12
                        ):
                            return True
                        if (
                            last_result_frame_pos is not None
                            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
                        ):
                            return True
                        if delta <= 1 and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.94:
                            return True
                        continue
                    return True
                if (
                    (not actor_key or not prev_actor)
                    and amount is not None
                    and prev_amount is not None
                    and int(amount) == int(prev_amount)
                    and delta <= 1
                    and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90
                ):
                    return True
                continue

            if et in {"posts_small_blind", "posts_big_blind"}:
                if actor_key and prev_actor and actor_key == prev_actor:
                    return True
                if (
                    amount is not None
                    and prev_amount is not None
                    and int(amount) == int(prev_amount)
                    and delta <= 1
                    and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90
                ):
                    return True
                continue

            if amount is not None or prev_amount is not None:
                if amount != prev_amount:
                    continue

            if actor_key and prev_actor and _actors_semantically_match(actor_key, prev_actor):
                return True

            if (not actor_key or not prev_actor) and delta <= 1:
                if SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90:
                    return True

        return False

    def _track_semantic_event(
        self,
        *,
        row: Dict[str, Any],
        frame_pos: int,
        recent_semantic: List[Dict[str, Any]],
    ) -> None:
        et = _event_type(row)
        if et not in SEMANTIC_COLLAPSE_EVENT_TYPES:
            return
        recent_semantic.append(
            {
                "event_type": et,
                "frame_pos": int(frame_pos),
                "actor_key": _normalize_semantic_actor(
                    row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or ""
                ),
                "actor_raw_key": _normalize_semantic_actor(row.get("nick_raw") or ""),
                "amount": _safe_int(row.get("amount")),
                "street": str(row.get("street") or "").strip().lower(),
                "pot_type": str(row.get("pot_type") or "").strip().lower(),
                "text": _normalized_event_text(row),
            }
        )
        retention = 30
        recent_semantic[:] = [
            item
            for item in recent_semantic
            if int(frame_pos - int(item.get("frame_pos", frame_pos))) <= retention
        ]

    def _trim_leading_showdown_prefix(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not events:
            return []
        idx = 0
        while idx < len(events) and _event_type(events[idx]) in SHOWDOWN_PREFIX_EVENT_TYPES:
            idx += 1
        if idx <= 0 or idx >= len(events):
            return events
        next_type = _event_type(events[idx])
        if next_type in HAND_OPENING_EVENT_TYPES:
            return list(events[idx:])
        return events

    def _extract_hand_id(self, events: Iterable[Dict[str, Any]]) -> Optional[str]:
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et in {"hand_start", "new_hand"} and ev.get("hand_id"):
                return str(ev.get("hand_id"))
        return None

    def _build_seat_map(self, frame_results: Iterable[FrameResult]) -> Dict[int, str]:
        seat_votes: Dict[int, Counter[str]] = {}
        for frame in frame_results:
            for seat in frame.seats:
                if seat.seat_active and seat.nick:
                    slot = seat_votes.setdefault(int(seat.seat_no), Counter())
                    slot[str(seat.nick)] += 1
        out: Dict[int, str] = {}
        for seat_no, votes in seat_votes.items():
            if votes:
                out[int(seat_no)] = votes.most_common(1)[0][0]
        return out

    def _aggregate_stacks(self, frame_results: Iterable[FrameResult], seat_map: Dict[int, str]) -> Dict[str, int]:
        stack_votes: Dict[str, Counter[int]] = {}
        for frame in frame_results:
            for seat in frame.seats:
                if not seat.seat_active:
                    continue
                player = seat_map.get(int(seat.seat_no))
                if not player:
                    continue
                value = seat.stack_chips
                if value is None and seat.stack_bb is not None:
                    value = int(float(seat.stack_bb) * 1000)
                if value is None or value <= 0:
                    continue
                bucket = stack_votes.setdefault(player, Counter())
                bucket[int(value)] += 1
        out: Dict[str, int] = {}
        for player, votes in stack_votes.items():
            if votes:
                out[player] = int(votes.most_common(1)[0][0])
        return out

    def _extract_showdown(self, events: Iterable[Dict[str, Any]]) -> List[ShowdownInfo]:
        out: List[ShowdownInfo] = []
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"shows", "shows_hand", "doesnt_show_hand"}:
                continue
            player = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if not player:
                continue
            out.append(
                ShowdownInfo(
                    player=player,
                    shown_cards=list(ev.get("cards") or []),
                    combination_text=str(ev.get("hand_name") or "") or None,
                    confidence=float(ev.get("parse_confidence") or 0.0),
                )
            )
        return out

    def _extract_winners(self, events: Iterable[Dict[str, Any]]) -> List[WinnerInfo]:
        out: List[WinnerInfo] = []
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
                continue
            player = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if not player:
                continue
            amount = int(ev.get("amount") or 0)
            pot_type = str(ev.get("pot_type") or ("side" if "side" in et else "main"))
            out.append(WinnerInfo(player=player, amount=amount, bank_type=pot_type, raw_text=str(ev.get("raw_line") or "")))
        return out

    def _build_hand_timeline(self, record: HandRecord, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        timeline: Dict[str, Any] = {
            "hand_id": record.hand_id,
            "table_snapshot": {
                "known_players": list(record.players),
                "seat_map": dict(record.seat_map),
            },
            "starting_stacks": dict(record.starting_stacks),
            "blind_level": {"small_blind": None, "big_blind": None, "ante": None, "level": None},
            "seat_state_changes": [],
            "preflop_events": [],
            "flop_marker": None,
            "flop_events": [],
            "turn_marker": None,
            "turn_events": [],
            "river_marker": None,
            "river_events": [],
            "showdown_events": [],
            "winner_events": [],
            "uncalled_bet_returned_events": [],
        }

        for ev in events:
            event_type = str(ev.get("event_type") or "").strip().lower()
            street = str(ev.get("street") or "").strip().lower()
            amount = ev.get("amount")
            if event_type == "posts_small_blind" and amount is not None:
                timeline["blind_level"]["small_blind"] = int(amount)
            elif event_type == "posts_big_blind" and amount is not None:
                timeline["blind_level"]["big_blind"] = int(amount)
            elif event_type == "posts_ante" and amount is not None:
                timeline["blind_level"]["ante"] = int(amount)
            elif event_type in {"ante_set"} and ev.get("ante") is not None:
                timeline["blind_level"]["ante"] = int(ev.get("ante"))
            elif event_type in {"blinds_set"}:
                if ev.get("blind_small") is not None:
                    timeline["blind_level"]["small_blind"] = int(ev.get("blind_small"))
                if ev.get("blind_big") is not None:
                    timeline["blind_level"]["big_blind"] = int(ev.get("blind_big"))
            elif event_type == "blind_level_up":
                timeline["blind_level"]["level"] = "up"

            if event_type in {"player_joined", "player_left", "player_sit_out", "player_back_in", "player_time_bank"}:
                timeline["seat_state_changes"].append(dict(ev))

            if event_type == "street_flop":
                timeline["flop_marker"] = dict(ev)
            elif event_type == "street_turn":
                timeline["turn_marker"] = dict(ev)
            elif event_type == "street_river":
                timeline["river_marker"] = dict(ev)

            if street == "preflop":
                timeline["preflop_events"].append(dict(ev))
            elif street == "flop":
                timeline["flop_events"].append(dict(ev))
            elif street == "turn":
                timeline["turn_events"].append(dict(ev))
            elif street == "river":
                timeline["river_events"].append(dict(ev))
            elif street == "showdown":
                timeline["showdown_events"].append(dict(ev))

            if event_type in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
                timeline["winner_events"].append(dict(ev))
            if event_type == "uncalled_bet_returned":
                timeline["uncalled_bet_returned_events"].append(dict(ev))

        return timeline

    def _calculate_confidence(self, frame_results: List[FrameResult], record: HandRecord) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if record.canonical_events:
            conf_vals = [float(ev.get("parse_confidence") or 0.0) for ev in record.canonical_events]
            out["chat_parsing"] = round(sum(conf_vals) / max(1, len(conf_vals)), 3)
        else:
            out["chat_parsing"] = 0.0
        out["seat_mapping"] = round(min(1.0, len(record.seat_map) / 6.0), 3) if record.seat_map else 0.0
        out["stack_values"] = round(min(1.0, len(record.starting_stacks) / 6.0), 3) if record.starting_stacks else 0.0
        out["actions"] = round(min(1.0, len(record.actions) / 12.0), 3) if record.actions else 0.0
        out["overall"] = round(sum(out.values()) / max(1, len(out)), 3)
        return out

    def _to_chat_event_model(self, event: Dict[str, Any], idx: int) -> ChatEvent:
        return ChatEvent(
            event_type=str(event.get("event_type") or ""),
            pattern_name=str(event.get("pattern_name") or ""),
            raw_text=str(event.get("raw_line") or ""),
            normalized_text=str(event.get("normalized_line") or ""),
            player_name=str(event.get("nick_resolved") or event.get("nick_raw") or "") or None,
            nick_raw=event.get("nick_raw"),
            nick_resolved=event.get("nick_resolved"),
            amount=int(event.get("amount") or 0) if event.get("amount") is not None else None,
            cards=list(event.get("cards") or []),
            street=None,
            hand_id=str(event.get("hand_id") or "") or None,
            hand_name=str(event.get("hand_name") or "") or None,
            blind_small=int(event.get("blind_small")) if event.get("blind_small") is not None else None,
            blind_big=int(event.get("blind_big")) if event.get("blind_big") is not None else None,
            ante=int(event.get("ante")) if event.get("ante") is not None else None,
            pot_type=str(event.get("pot_type") or "") or None,
            status_flag=str(event.get("status_flag") or "") or None,
            combination_text=str(event.get("hand_name") or "") or None,
            confidence=float(event.get("parse_confidence") or 0.0),
            canonical_action=str(event.get("canonical_action") or "") or None,
            unmatched_reason=str(event.get("unmatched_reason") or "") or None,
            line_index=int(event.get("line_index", idx) or idx),
        )

    def get_stack_snapshots(self, frame_results: List[FrameResult]) -> List[StackSnapshot]:
        snapshots: List[StackSnapshot] = []
        for frame in frame_results:
            frame_ref = frame.parser_meta.image_path or ""
            for seat in frame.seats:
                if seat.nick and seat.seat_active:
                    snapshots.append(
                        StackSnapshot(
                            player_name=seat.nick,
                            stack_chips=seat.stack_chips,
                            stack_raw=seat.stack_chips_raw or seat.stack_bb_raw,
                            seat_no=seat.seat_no,
                            frame_ref=frame_ref,
                            confidence=seat.confidence_score,
                        )
                    )
        return snapshots


def aggregate_frame_results(frame_results: List[FrameResult]) -> HandRecord:
    aggregator = HandAggregator()
    return aggregator.aggregate_frames(frame_results)

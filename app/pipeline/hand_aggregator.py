"""Hand Aggregator - merges frame-level chat events into hand foundation."""

from __future__ import annotations

from collections import Counter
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


def _event_get(event: Any, key: str, default: Any = None) -> Any:
    if isinstance(event, dict):
        return event.get(key, default)
    return getattr(event, key, default)


class HandAggregator:
    """Aggregates multiple frame results into a stable hand record."""

    def __init__(self) -> None:
        self.chat_parser = ChatParser()

    def aggregate_frames(self, frame_results: List[FrameResult]) -> HandRecord:
        if not frame_results:
            return HandRecord()

        record = HandRecord()
        record.frame_refs = [fr.parser_meta.image_path for fr in frame_results if fr.parser_meta.image_path]

        canonical_events = self._merge_canonical_events(frame_results)
        record.canonical_events = canonical_events
        record.chat_events = [self._to_chat_event_model(ev, idx) for idx, ev in enumerate(canonical_events)]
        record.hand_id = self._extract_hand_id(canonical_events)

        record.seat_map = self._build_seat_map(frame_results)
        record.starting_stacks = self._aggregate_stacks(frame_results, record.seat_map)
        record.players = list(record.seat_map.values())

        record.actions = self.chat_parser.events_to_actions(canonical_events)
        record.board = self.chat_parser.extract_board_cards(canonical_events)
        record.board_from_chat = bool(record.board)
        record.showdown = self._extract_showdown(canonical_events)
        record.winners = self._extract_winners(canonical_events)
        record.hand_timeline = self._build_hand_timeline(record, canonical_events)
        record.confidence_summary = self._calculate_confidence(frame_results, record)
        return record

    def _merge_canonical_events(self, frame_results: Iterable[FrameResult]) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen: set[str] = set()

        for frame in frame_results:
            events = list(frame.table_context.chat_events or [])
            for event in events:
                if not isinstance(event, dict):
                    continue
                line_hash = str(event.get("line_hash") or "").strip()
                if not line_hash:
                    raw_line = str(event.get("raw_line") or event.get("raw_text") or "").strip()
                    evt_type = str(event.get("event_type") or "").strip()
                    line_hash = f"{evt_type}:{raw_line}"
                if line_hash in seen:
                    continue
                seen.add(line_hash)
                merged.append(dict(event))
        return merged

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

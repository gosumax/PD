from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser


def _call_events(analysis: dict) -> list[dict]:
    return [ev for ev in list(analysis.get("events") or []) if str(ev.get("event_type") or "") == "calls"]


def test_postflop_call_parsed_on_flop_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 200",
            "[14:35] Hero calls 200",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    calls = _call_events(analysis)

    assert len(calls) == 1
    assert str(calls[0].get("street") or "") == "flop"
    assert str(calls[0].get("nick_resolved") or calls[0].get("nick_raw") or "") == "Hero"


def test_postflop_call_parsed_on_turn_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] Villain stavit 300",
            "[14:35] Hero calls 300",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    calls = _call_events(analysis)

    assert len(calls) == 1
    assert str(calls[0].get("street") or "") == "turn"


def test_postflop_call_parsed_on_river_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] razda river",
            "[14:35] Villain stavit 400",
            "[14:35] Hero calls 400",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    calls = _call_events(analysis)

    assert len(calls) == 1
    assert str(calls[0].get("street") or "") == "river"


def test_duplicate_postflop_call_snapshot_dedup_safe() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 250",
            "[14:35] Hero calls 250",
        ]
    )

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={1: "Hero", 2: "Villain"})

    first_calls = _call_events(first)
    second_calls = _call_events(second)
    assert len(first_calls) == 1
    assert len(second_calls) == 0


def test_call_before_postflop_state_is_not_postflop_call() -> None:
    parser = ChatParser()
    snapshot = "[14:35] Hero calls 100"

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    calls = _call_events(analysis)

    assert len(calls) == 0

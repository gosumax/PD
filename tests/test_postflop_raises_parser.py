from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser


def _raise_events(analysis: dict) -> list[dict]:
    return [ev for ev in list(analysis.get("events") or []) if str(ev.get("event_type") or "") == "raises_to"]


def test_postflop_raise_to_parsed_on_flop_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 200",
            "[14:35] Hero raises to 600",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 1
    assert str(raises_to[0].get("street") or "") == "flop"
    assert str(raises_to[0].get("nick_resolved") or raises_to[0].get("nick_raw") or "") == "Hero"
    assert int(raises_to[0].get("amount") or 0) == 600


def test_postflop_raise_to_parsed_on_turn_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] Villain stavit 300",
            "[14:35] Hero raises to 900",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 1
    assert str(raises_to[0].get("street") or "") == "turn"


def test_postflop_raise_to_parsed_on_river_with_open_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] razda river",
            "[14:35] Villain stavit 400",
            "[14:35] Hero raises to 1200",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 1
    assert str(raises_to[0].get("street") or "") == "river"


def test_postflop_raise_to_without_open_bet_is_not_parsed() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero raises to 600",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 0


def test_duplicate_postflop_raise_to_snapshot_dedup_safe() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 250",
            "[14:35] Hero raises to 700",
        ]
    )

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={1: "Hero", 2: "Villain"})

    first_raises_to = _raise_events(first)
    second_raises_to = _raise_events(second)
    assert len(first_raises_to) == 1
    assert len(second_raises_to) == 0


def test_alias_drift_duplicate_raise_to_same_snapshot_no_extra_state_change() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 200",
            "[14:35] Hero raises to 600",
            "[14:35] Her0 raises to 600",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain", 3: "Her0"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 1
    assert int(raises_to[0].get("amount") or 0) == 600


def test_raise_to_before_postflop_state_is_not_postflop_raise_to() -> None:
    parser = ChatParser()
    snapshot = "[14:35] Hero raises to 400"

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    raises_to = _raise_events(analysis)

    assert len(raises_to) == 0

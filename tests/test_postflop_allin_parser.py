from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser


def _all_in_events(analysis: dict) -> list[dict]:
    return [ev for ev in list(analysis.get("events") or []) if str(ev.get("event_type") or "") == "is_all_in"]


def test_postflop_open_all_in_parsed_on_flop() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero all-in 600",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    all_ins = _all_in_events(analysis)

    assert len(all_ins) == 1
    assert str(all_ins[0].get("street") or "") == "flop"
    assert int(all_ins[0].get("amount") or 0) == 600


def test_postflop_call_all_in_parsed_on_turn() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] Villain stavit 300",
            "[14:35] Hero all-in 300",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    all_ins = _all_in_events(analysis)

    assert len(all_ins) == 1
    assert str(all_ins[0].get("street") or "") == "turn"
    assert int(all_ins[0].get("amount") or 0) == 300


def test_postflop_raise_all_in_parsed_on_river() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] razda river",
            "[14:35] Villain stavit 400",
            "[14:35] Hero all-in 1200",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    all_ins = _all_in_events(analysis)

    assert len(all_ins) == 1
    assert str(all_ins[0].get("street") or "") == "river"
    assert int(all_ins[0].get("amount") or 0) == 1200


def test_duplicate_postflop_all_in_snapshot_dedup_safe() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero all-in 700",
        ]
    )

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={1: "Hero"})

    assert len(_all_in_events(first)) == 1
    assert len(_all_in_events(second)) == 0


def test_alias_drift_duplicate_all_in_same_snapshot_no_extra_state_shift() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero all-in 700",
            "[14:35] Hero all in 700",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    all_ins = _all_in_events(analysis)

    assert len(all_ins) == 1
    assert int(all_ins[0].get("amount") or 0) == 700


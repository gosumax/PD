from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser


def _check_events(analysis: dict) -> list[dict]:
    return [ev for ev in list(analysis.get("events") or []) if str(ev.get("event_type") or "") == "checks"]


def test_postflop_check_parsed_on_flop() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero checks",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    checks = _check_events(analysis)

    assert len(checks) == 1
    assert str(checks[0].get("street") or "") == "flop"


def test_postflop_check_parsed_on_turn() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] Hero checks",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    checks = _check_events(analysis)

    assert len(checks) == 1
    assert str(checks[0].get("street") or "") == "turn"


def test_postflop_check_parsed_on_river() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] razda river",
            "[14:35] Hero checks",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    checks = _check_events(analysis)

    assert len(checks) == 1
    assert str(checks[0].get("street") or "") == "river"


def test_duplicate_postflop_check_snapshot_dedup_safe() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero checks",
        ]
    )

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={1: "Hero"})

    first_checks = _check_events(first)
    second_checks = _check_events(second)
    assert len(first_checks) == 1
    assert len(second_checks) == 0


def test_check_before_postflop_state_is_not_postflop_check() -> None:
    parser = ChatParser()
    snapshot = "[14:35] Hero checks"

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    checks = _check_events(analysis)
    postflop_streets = {"flop", "turn", "river"}

    assert not any(str(ev.get("street") or "") in postflop_streets for ev in checks)


def test_preflop_check_extraction_kept_intact() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] Hero stavit small blind 50",
            "[14:35] Villain stavit big blind 100",
            "[14:35] Villain checks",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    checks = _check_events(analysis)

    assert len(checks) == 1
    assert str(checks[0].get("street") or "") == "preflop"

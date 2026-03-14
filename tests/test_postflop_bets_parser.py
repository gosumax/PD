from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser


def _bet_events(analysis: dict) -> list[dict]:
    return [ev for ev in list(analysis.get("events") or []) if str(ev.get("event_type") or "") == "bets"]


def test_postflop_bet_parsed_on_flop() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero stavit 200",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    bets = _bet_events(analysis)

    assert len(bets) == 1
    assert str(bets[0].get("street") or "") == "flop"
    assert str(bets[0].get("nick_resolved") or bets[0].get("nick_raw") or "") == "Hero"
    assert int(bets[0].get("amount") or 0) == 200


def test_postflop_bet_parsed_on_turn() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] Hero stavit 300",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    bets = _bet_events(analysis)

    assert len(bets) == 1
    assert str(bets[0].get("street") or "") == "turn"


def test_postflop_bet_parsed_on_river() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] razda turn",
            "[14:35] razda river",
            "[14:35] Hero stavit 400",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    bets = _bet_events(analysis)

    assert len(bets) == 1
    assert str(bets[0].get("street") or "") == "river"


def test_duplicate_postflop_bet_snapshot_dedup_safe() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Hero stavit 250",
        ]
    )

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={1: "Hero"})

    first_bets = _bet_events(first)
    second_bets = _bet_events(second)
    assert len(first_bets) == 1
    assert len(second_bets) == 0


def test_bet_with_open_bet_already_true_is_not_second_postflop_bet() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] razda flop",
            "[14:35] Villain stavit 250",
            "[14:35] Hero stavit 600",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    bets = _bet_events(analysis)

    assert len(bets) == 1
    assert str(bets[0].get("nick_resolved") or bets[0].get("nick_raw") or "") == "Villain"
    assert int(bets[0].get("amount") or 0) == 250


def test_bet_before_postflop_state_is_not_postflop_bet() -> None:
    parser = ChatParser()
    snapshot = "[14:35] Hero stavit 100"

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    bets = _bet_events(analysis)

    assert len(bets) == 0


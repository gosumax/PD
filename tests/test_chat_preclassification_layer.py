from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser
from app.models.frame_record import FrameResult
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler


def _line_rows(analysis: dict) -> list[dict]:
    return list(analysis.get("line_classification") or [])


def _event_types(analysis: dict) -> list[str]:
    return [str(ev.get("event_type") or "") for ev in list(analysis.get("events") or []) if isinstance(ev, dict)]


def test_reconnect_system_message_is_system_noise_and_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] Система восстанавливает связь, please wait"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})

    rows = _line_rows(analysis)
    assert rows
    assert str(rows[0].get("line_class") or "") == "system_noise"
    assert bool(rows[0].get("skipped_from_event_mapping")) is True
    assert _event_types(analysis) == []


def test_player_chat_line_is_player_chat_and_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Hero hello everyone good luck at the table"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})

    rows = _line_rows(analysis)
    assert rows
    assert str(rows[0].get("line_class") or "") == "player_chat"
    assert bool(rows[0].get("skipped_from_event_mapping")) is True
    assert _event_types(analysis) == []


def test_valid_winner_line_is_candidate_and_not_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Hero win 1200 from main pot"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})

    row = _line_rows(analysis)[0]
    assert str(row.get("line_class") or "") == "winner_or_return_candidate"
    assert bool(row.get("skipped_from_event_mapping")) is False


def test_valid_uncalled_return_line_is_candidate_and_not_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Hero uncalled bet returned 200"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})

    row = _line_rows(analysis)[0]
    assert str(row.get("line_class") or "") == "winner_or_return_candidate"
    assert bool(row.get("skipped_from_event_mapping")) is False


def test_valid_street_marker_line_is_candidate_and_not_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Pasaaerca Onon (As Kd 7c)"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})

    row = _line_rows(analysis)[0]
    assert str(row.get("line_class") or "") == "street_marker_candidate"
    assert bool(row.get("skipped_from_event_mapping")) is False
    assert "street_flop" in _event_types(analysis)


def test_valid_action_line_is_candidate_and_not_skipped() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Hero stavit small blind 100"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})

    row = _line_rows(analysis)[0]
    assert str(row.get("line_class") or "") == "action_candidate"
    assert bool(row.get("skipped_from_event_mapping")) is False
    assert "posts_small_blind" in _event_types(analysis)


def test_ambiguous_garbage_line_falls_into_unknown_noise() -> None:
    parser = ChatParser()
    snapshot = "[14:35] xqz zzz qwe 12345 yyy"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})

    row = _line_rows(analysis)[0]
    assert str(row.get("line_class") or "") == "unknown_noise"


def test_noise_line_does_not_trigger_implicit_hand_open() -> None:
    parser = ChatParser()
    assembler = HandAssembler()
    snapshot = "[14:35] Система восстанавливает связь, reconnecting"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})

    result = assembler.assemble(list(analysis.get("events") or []), seat_map={}, starting_stacks={})
    assert list(result.get("hands") or []) == []


def test_noise_line_does_not_create_street_progression() -> None:
    parser = ChatParser()
    assembler = HandAssembler()
    snapshot = "\n".join(
        [
            "[14:35] reconnecting please wait",
            "[14:35] @ Hero stavit small blind 50",
            "[14:35] @ Villain stavit big blind 100",
        ]
    )
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero", 2: "Villain"})
    result = assembler.assemble(
        list(analysis.get("events") or []),
        seat_map={1: "Hero", 2: "Villain"},
        starting_stacks={"Hero": 1000, "Villain": 1000},
    )
    hands = list(result.get("hands") or [])

    assert len(hands) == 1
    transitions = list((hands[0].get("lifecycle") or {}).get("street_transitions") or [])
    assert all(str(row.get("to") or "") == "preflop" for row in transitions)


def test_player_chat_does_not_create_fake_action() -> None:
    parser = ChatParser()
    snapshot = "[14:35] @ Hero hello all and good luck today"
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "Hero"})
    assert _event_types(analysis) == []


def test_existing_valid_action_street_and_winner_paths_still_parse() -> None:
    parser_action = ChatParser()
    action_snapshot = "\n".join(
        [
            "[14:35] @ Hero stavit small blind 50",
            "[14:35] @ Villain stavit big blind 100",
        ]
    )
    action_analysis = parser_action.process_snapshot(
        action_snapshot,
        frame_index=1,
        known_nicks_map={1: "Hero", 2: "Villain"},
    )
    action_types = _event_types(action_analysis)
    assert "posts_small_blind" in action_types
    assert "posts_big_blind" in action_types

    parser_street = ChatParser()
    street_analysis = parser_street.process_snapshot(
        "[14:35] @ Pasaaerca Onon (As Kd 7c)",
        frame_index=1,
        known_nicks_map={},
    )
    assert "street_flop" in _event_types(street_analysis)

    parser_winner = ChatParser()
    winner_snapshot = "\n".join(
        [
            "[14:35] @ Hero stavit small blind 50",
            "[14:35] @ Villain stavit big blind 100",
            "[14:35] @ Hero win 150 from main pot",
        ]
    )
    winner_analysis = parser_winner.process_snapshot(
        winner_snapshot,
        frame_index=1,
        known_nicks_map={1: "Hero", 2: "Villain"},
    )
    winner_types = _event_types(winner_analysis)
    assert "collected_main_pot" in winner_types or "collected_main_pot_with_hand" in winner_types


def test_hand_report_contains_line_classification_aggregates() -> None:
    parser = ChatParser()
    analysis = parser.process_snapshot(
        "\n".join(
            [
                "[14:35] Система восстанавливает связь, reconnecting",
                "[14:35] @ Hero stavit small blind 50",
                "[14:35] @ Villain stavit big blind 100",
            ]
        ),
        frame_index=1,
        known_nicks_map={1: "Hero", 2: "Villain"},
    )

    frame = FrameResult()
    frame.table_context.chat_events = list(analysis.get("events") or [])
    frame.table_context.chat_line_classification = list(analysis.get("line_classification") or [])
    frame.table_context.chat_line_class_stats = dict((analysis.get("metrics") or {}).get("line_classification_counts") or {})
    frame.table_context.chat_skipped_lines_count = int((analysis.get("metrics") or {}).get("skipped_lines_count", 0) or 0)
    frame.table_context.chat_snapshot_reused = False

    aggregator = HandAggregator()
    record = aggregator.aggregate_frames([frame])
    report = dict(record.hand_assembly_report or {})
    line_stats = dict(report.get("chat_line_classification") or {})

    assert int(line_stats.get("lines_total", 0) or 0) >= 3
    assert int(line_stats.get("system_noise_count", 0) or 0) >= 1
    assert int(line_stats.get("action_candidate_count", 0) or 0) >= 2
    assert int(line_stats.get("skipped_lines_count", 0) or 0) >= 1

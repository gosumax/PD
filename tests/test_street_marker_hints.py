from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_assembler import HandAssembler


def _event(
    idx: int,
    event_type: str,
    *,
    actor: str | None = None,
    amount: int | None = None,
    street: str = "preflop",
    hand_id: str | None = None,
    street_hint_source: str | None = None,
) -> dict:
    row: dict = {
        "event_type": event_type,
        "line_hash": f"hint_{idx}_{event_type}",
        "line_index": idx,
        "street": street,
    }
    if actor is not None:
        row["nick_resolved"] = actor
    if amount is not None:
        row["amount"] = amount
    if hand_id is not None:
        row["hand_id"] = hand_id
    if street_hint_source is not None:
        row["street_hint_source"] = street_hint_source
    return row


def test_pasga_hints_emit_flop_and_turn_markers() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:35] @ A ставит анте 50",
            "[14:35] @ B ставит малый блайнд 100",
            "[14:35] @ C ставит большой блайнд 200",
            "[14:35] © Pasaaérca Onon (As Kd 7c)",
            "[14:35] © Pasnaérca Tépy (As Kd 7c Jd)",
        ]
    )
    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={1: "A", 2: "B", 3: "C"})
    events = list(analysis.get("events") or [])
    event_types = [str(ev.get("event_type") or "") for ev in events]

    assert "street_flop" in event_types
    assert "street_turn" in event_types

    hint_rows = [ev for ev in events if str(ev.get("event_type") or "") in {"street_flop", "street_turn"}]
    assert all(str(ev.get("street_hint_source") or "") == "ocr_pasga_progression" for ev in hint_rows)


def test_pasga_hints_follow_line_dedup_on_repeat_snapshot() -> None:
    parser = ChatParser()
    snapshot = "[14:35] © Pasaaérca Onon (As Kd 7c)\n[14:35] © Pasnaérca Tépy (As Kd 7c Jd)"

    first = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})
    second = parser.process_snapshot(snapshot, frame_index=2, known_nicks_map={})

    first_types = [str(ev.get("event_type") or "") for ev in list(first.get("events") or [])]
    second_types = [str(ev.get("event_type") or "") for ev in list(second.get("events") or [])]

    assert "street_flop" in first_types
    assert "street_turn" in first_types
    assert "street_flop" not in second_types
    assert "street_turn" not in second_types


def test_pasga_hints_emit_river_marker_from_pueep_variant() -> None:
    parser = ChatParser()
    snapshot = "\n".join(
        [
            "[14:34] @ Pasaaerca Onon (As Kd 7c)",
            "[14:34] @ Pasaaerca Tepu (As Kd 7c Jd)",
            "[14:34] @ Pasaaerca Pueep (As Kd 7c Jd 2h)",
        ]
    )

    analysis = parser.process_snapshot(snapshot, frame_index=1, known_nicks_map={})
    events = list(analysis.get("events") or [])
    event_types = [str(ev.get("event_type") or "") for ev in events]

    assert "street_flop" in event_types
    assert "street_turn" in event_types
    assert "street_river" in event_types

    hint_rows = [
        ev
        for ev in events
        if str(ev.get("event_type") or "") in {"street_flop", "street_turn", "street_river"}
    ]
    assert all(str(ev.get("street_hint_source") or "") == "ocr_pasga_progression" for ev in hint_rows)


def test_next_hand_flop_hint_survives_previous_river_parser_state() -> None:
    parser = ChatParser()
    previous_tail = "\n".join(
        [
            "[14:34] @ Pasaaerca Onon (As Kd 7c)",
            "[14:34] @ Pasaaerca Tepu (As Kd 7c Jd)",
            "[14:34] @ Pasaaerca Pueep (As Kd 7c Jd 2h)",
        ]
    )
    parser.process_snapshot(previous_tail, frame_index=1, known_nicks_map={})
    assert parser.current_street == "river"

    next_hand_flop = "[14:35] @ Pasaaerca Onon (2s 3d 4c)"
    analysis = parser.process_snapshot(next_hand_flop, frame_index=2, known_nicks_map={})
    events = list(analysis.get("events") or [])

    assert any(str(event.get("event_type") or "") == "street_flop" for event in events)
    assert parser.current_street == "flop"


def test_short_dealer_street_row_survives_split_fragment_filter() -> None:
    parser = ChatParser()

    analysis = parser.process_snapshot(
        "[23:06] @ Pasnaérca Onon |",
        frame_index=1100,
        known_nicks_map={},
    )

    markers = [
        event
        for event in list(analysis.get("events") or [])
        if str(event.get("event_type") or "") == "street_flop"
    ]
    assert len(markers) == 1


def test_street_occurrence_parser_preserves_reconstruction_identity() -> None:
    parser = ChatParser()

    markers = parser.parse_street_occurrences(
        ["[23:07] @ Pasnaétca Tépu |"],
        occurrence_ids=["actocc_turn_1"],
    )

    assert [str(event.get("event_type") or "") for event in markers] == ["street_turn"]
    assert markers[0].get("street_occurrence_id") == "actocc_turn_1"
    assert markers[0].get("occurrence_parse") is True


def test_new_forced_bet_occurrence_resets_stale_viewport_street_context() -> None:
    parser = ChatParser()
    parser.current_street = "river"

    parser.advance_occurrence_context(
        "[23:07] @ zwing79 ctasut Gonbwoi 6naiing, 2 500",
        known_nicks_map={1: "zwing79"},
    )

    assert parser.current_street == "preflop"


def test_ocr_hint_marker_does_not_open_implicit_hand() -> None:
    assembler = HandAssembler()
    events = [
        _event(
            1,
            "street_flop",
            street="flop",
            street_hint_source="ocr_pasga_progression",
        ),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 1
    assert hands[0].get("flop_marker") is None
    assert any(str(ev.get("event_type") or "") == "street_flop" for ev in list(result.get("orphan_events") or []))


def test_plain_street_marker_does_not_open_implicit_hand() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "street_flop", street="flop"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 1
    assert hands[0].get("flop_marker") is None
    assert any(str(ev.get("event_type") or "") == "street_flop" for ev in list(result.get("orphan_events") or []))


def test_ocr_hint_marker_attaches_to_current_hand() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="h1"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(
            4,
            "street_flop",
            street="flop",
            street_hint_source="ocr_pasga_progression",
        ),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 1
    hand = hands[0]
    marker = hand.get("flop_marker")
    assert isinstance(marker, dict)
    assert str(marker.get("event_type") or "") == "street_flop"

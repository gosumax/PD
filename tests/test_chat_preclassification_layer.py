from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.parsers.chat_parser import ChatParser
from app.models.frame_record import FrameResult, SeatInfo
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


def test_action_with_generic_pot_decoration_keeps_action_classification() -> None:
    parser = ChatParser()
    rows = parser.parse_action_occurrences(
        ["[14:35] @ Hero raises to 4 800 all-in from pot"],
        known_nicks_map={3: "Hero"},
        occurrence_ids=["decorated-action"],
    )

    assert len(rows) == 1
    assert rows[0]["event_type"] == "raises_to"
    assert rows[0]["amount"] == 4_800
    assert rows[0]["line_class"] == "action_candidate"
    assert rows[0]["status_flag"] == "all_in"


def test_strong_winner_phrase_with_pot_is_not_a_betting_action() -> None:
    parser = ChatParser()
    line = "[14:35] @ Hero collected 4 800 from main pot"
    analysis = parser.process_snapshot(
        line, frame_index=1, known_nicks_map={3: "Hero"}
    )

    row = _line_rows(analysis)[0]
    assert row["line_class"] == "winner_or_return_candidate"
    assert parser.parse_action_occurrences(
        [line], known_nicks_map={3: "Hero"}, occurrence_ids=["winner-only"]
    ) == []


def test_h3_damaged_raise_connectors_are_directly_parsed() -> None:
    parser = ChatParser()
    rows = parser.parse_action_occurrences(
        [
            "[23:06] @ easybro nosbiwaer no 7 500",
            "[23:07] @ damir6635 nosbiwaer 70 28 650",
        ],
        known_nicks_map={1: "easybro", 2: "damir6635"},
        occurrence_ids=["easy-raise", "damir-raise"],
    )

    assert [row["event_type"] for row in rows] == ["raises_to", "raises_to"]
    assert [row["amount"] for row in rows] == [7_500, 28_650]
    assert [row["action_occurrence_id"] for row in rows] == [
        "easy-raise",
        "damir-raise",
    ]


def test_h3_visible_all_in_suffix_marks_raise_and_short_call() -> None:
    parser = ChatParser()
    rows = parser.parse_action_occurrences(
        [
            "[23:07] @ linkinil nosbiwaert ao 79 592 u uaerT | Ba-6aHK",
            "[23:07] @ damir6635 ypasunbaet 33 023 u uaerT | Ba-6aHK",
        ],
        known_nicks_map={1: "linkinil", 2: "damir6635"},
        occurrence_ids=["link-all-in", "damir-all-in"],
    )

    assert [(row["event_type"], row["amount"]) for row in rows] == [
        ("raises_to", 79_592),
        ("calls", 33_023),
    ]
    assert [row["status_flag"] for row in rows] == ["all_in", "all_in"]


def test_h3_waiting_for_rebuy_ocr_row_is_system_noise() -> None:
    parser = ChatParser()
    analysis = parser.process_snapshot(
        "[23:07] @ Okngaem, noka damir6635 genaet peoaii...",
        frame_index=2600,
        known_nicks_map={1: "damir6635"},
    )

    row = _line_rows(analysis)[0]
    assert row["line_class"] == "system_noise"
    assert row["line_class_reason"] == "waiting_for_rebuy_ocr_family"
    assert bool(row["skipped_from_event_mapping"]) is True
    assert _event_types(analysis) == []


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


def _parsed_actions(text: str) -> list[tuple[str, int | None]]:
    return [
        (str(event.event_type), event.amount)
        for event in ChatParser().parse_chat_text(text)
        if str(event.event_type) != "unmatched"
    ]


def test_action_vocabulary_exact_and_safe_fold_variant() -> None:
    assert _parsed_actions("hero FOLD") == [("folds", None)]
    assert _parsed_actions("hero c6pacbisaet") == [("folds", None)]


def test_action_vocabulary_rejects_noisy_or_partial_fold_and_call() -> None:
    assert _parsed_actions("hero fzzldxx") == []
    assert _parsed_actions("hero C...") == []
    assert _parsed_actions("hero RAI... 7500") == []


def test_action_vocabulary_exact_call_and_raise_amount() -> None:
    assert _parsed_actions("hero CALL") == [("calls", None)]
    assert _parsed_actions("hero RAISE TO 7500") == [("raises_to", 7500)]
    assert _parsed_actions("hero nosbiwaer go 7 500") == [("raises_to", 7500)]


def test_action_vocabulary_does_not_invent_malformed_raise_amount() -> None:
    assert _parsed_actions("hero RAISE TO 7x5O") == []
    assert _parsed_actions("hero nosbiwaer go S OOO") == []


def test_action_actor_uses_unique_frozen_roster_substring_match() -> None:
    parser = ChatParser()
    known = parser._prepare_known_nicks({5: "igOSUMaxme", 6: "ibra05ruP"})

    assert parser._find_known_nick_in_line(
        "[23:06] @ qosumax crasut 10 258", known
    ) == "igOSUMaxme"
    assert parser._find_known_nick_in_line(
        "[23:06] @ unrelated crasut 10 258", known
    ) is None

    assert parser.parse_action_occurrences(
        ["[23:06] @ unrelated c6pacbisaet"],
        known_nicks_map={5: "igOSUMaxme", 6: "ibra05ruP"},
    ) == []

    resolved = parser.parse_action_occurrences(
        ["[23:06] @ qosumax crasut 10 258"],
        known_nicks_map={5: "igOSUMaxme", 6: "ibra05ruP"},
    )
    assert resolved[0]["nick_resolved"] == "igOSUMaxme"
    assert resolved[0]["actor_seat"] == 5


def test_real_payout_return_and_ante_ocr_variants_become_chip_occurrences() -> None:
    parser = ChatParser()
    known = {
        1: "zwing79",
        2: "easybro",
        3: "damir6635",
        5: "wargosumaxe2",
        6: "ibra0Srug",
        7: "linkinil",
        8: "bsstxt",
    }
    messages = [
        "[23:05] @ damir6635 crasnt ante 300",
        "[23:05] @ gosumax crasmt ante 300",
        "[23:05] @ veteran51 ctasut ante 300",
        "[23:05] @ bsstxt sbinrppipaer 8 650 n3 rnaBHoro banka",
        "[23:08] @ ibra05ru nonyyaet o6patHo' HeypaBHeHHyto CTaBKy 2 500",
    ]
    occurrence_ids = [f"chip-{index}" for index in range(len(messages))]

    events = parser.parse_chip_occurrences(
        messages,
        known_nicks_map=known,
        occurrence_ids=occurrence_ids,
    )

    assert [event["event_type"] for event in events] == [
        "posts_ante",
        "posts_ante",
        "posts_ante",
        "collected_main_pot",
        "uncalled_bet_returned",
    ]
    assert [event["amount"] for event in events] == [300, 300, 300, 8650, 2500]
    assert [event["chip_occurrence_id"] for event in events] == occurrence_ids
    # The live seat OCR can temporarily miss veteran51; preserve the explicit
    # physical chip row so the frozen hand roster can resolve it downstream.
    assert events[2]["nick_raw"] == "veteran51"
    assert events[2]["nick_resolved"] is None


def test_real_split_pot_rows_parse_as_two_distinct_payouts() -> None:
    parser = ChatParser()
    events = parser.parse_chip_occurrences(
        [
            "[23:07] @ easybro sbinrppisaet 189919 u3 rnaBHoro banka",
            "[23:07] @ easybro sbinrppisaet 35838 u3 6aHka #1",
        ],
        known_nicks_map={2: "easybro"},
        occurrence_ids=["main-occurrence", "side-occurrence"],
    )

    assert [(event["event_type"], event["amount"]) for event in events] == [
        ("collected_main_pot", 189919),
        ("collected_side_pot", 35838),
    ]
    assert [event["chip_occurrence_id"] for event in events] == [
        "main-occurrence",
        "side-occurrence",
    ]


def test_chip_occurrence_identity_survives_nonadjacent_aggregator_merge() -> None:
    frames = [FrameResult() for _ in range(10)]
    frames[0].table_context.chat_events = [
        {
            "event_type": "hand_start",
            "hand_id": "real-hand",
            "line_hash": "start",
            "raw_line": "new hand #real-hand",
        },
        {
            "event_type": "collected_main_pot",
            "nick_resolved": "Hero",
            "amount": 8650,
            "line_hash": "payout-ocr-a",
            "chip_occurrence_id": "physical-payout-row",
            "raw_line": "Hero sbinrppipaer 8 650",
        },
    ]
    frames[9].table_context.chat_events = [
        {
            "event_type": "collected_main_pot",
            "nick_resolved": "Hero",
            "amount": 8650,
            "line_hash": "payout-ocr-b",
            "chip_occurrence_id": "physical-payout-row",
            "raw_line": "Hero spinrppisaet 8650",
        }
    ]

    merged = HandAggregator()._merge_canonical_events(frames)
    payouts = [
        event
        for event in merged
        if event.get("event_type") == "collected_main_pot"
    ]
    assert len(payouts) == 1


def test_leading_previous_hand_result_tail_is_trimmed_before_forced_opening() -> None:
    aggregator = HandAggregator()
    events = [
        {"event_type": "shows", "nick_raw": "PreviousWinner"},
        {
            "event_type": "collected_main_pot",
            "nick_raw": "PreviousWinner",
            "amount": 46434,
        },
        {"event_type": "posts_ante", "nick_raw": "Hero", "amount": 300},
        {
            "event_type": "posts_small_blind",
            "nick_raw": "Villain",
            "amount": 1250,
        },
    ]

    trimmed = aggregator._trim_leading_showdown_prefix(events)

    assert [event["event_type"] for event in trimmed] == [
        "posts_ante",
        "posts_small_blind",
    ]


def test_h2_all_eight_observed_ante_rows_survive_noisy_live_roster() -> None:
    messages = [
        f"[23:05] @ {actor} crasmt ante 300"
        for actor in (
            "damir6635",
            "veteran51",
            "gosumax",
            "ibra05ru",
            "linkinil",
            "bsstxt",
            "zwing79",
            "easybro",
        )
    ]
    noisy_live_roster = {
        1: "zwing79",
        2: "aire",
        3: "newer",
        4: "veteran51",
        5: "1gOSuUMAaXxRe",
        6: "aa.",
        7: "linkinil",
        8: "paewe",
    }

    events = ChatParser().parse_chip_occurrences(
        messages,
        known_nicks_map=noisy_live_roster,
        occurrence_ids=[f"h2-ante-{index}" for index in range(8)],
    )

    assert len(events) == 8
    assert [event["event_type"] for event in events] == ["posts_ante"] * 8
    assert [event["amount"] for event in events] == [300] * 8
    assert [event["nick_raw"] for event in events] == [
        "damir6635",
        "veteran51",
        "gosumax",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]


def test_h2_observed_voluntary_ocr_rows_parse_to_real_amounts() -> None:
    messages = [
        "[23:06] @ damir6635 noppwaetg05000",
        "[23:06] @ gosumax ypasxneaer 5 000",
        "[23:06] @ linkinil ypasuneaer 2 500",
        "[23:06] @ linkinil genaet yex",
        "[23:06] @ qosumax crasut29192uuoeT Ba-6aHK",
    ]

    events = ChatParser().parse_action_occurrences(
        messages,
        known_nicks_map={3: "damir6635", 5: "igOSUMaxme", 7: "linkinil"},
        occurrence_ids=[f"h2-action-{index}" for index in range(len(messages))],
    )

    assert [
        (event["event_type"], event.get("amount"), event.get("nick_resolved"))
        for event in events
    ] == [
        ("raises_to", 5_000, "damir6635"),
        ("calls", 5_000, "igOSUMaxme"),
        ("calls", 2_500, "linkinil"),
        ("checks", None, "linkinil"),
        ("bets", 29_192, "igOSUMaxme"),
    ]
    assert events[-1]["status_flag"] == "all_in"


def test_semantic_ante_dedup_is_scoped_to_authoritative_epoch() -> None:
    frames = [FrameResult(), FrameResult()]
    for frame, source_frame, epoch_hand in zip(frames, (500, 560), ("h1", "h2")):
        frame.parser_meta.frame_index = source_frame
        frame.table_context.chat_events = [
            {
                "event_type": "posts_ante",
                "nick_raw": "ibra05ru",
                "amount": 300,
                "line_hash": f"{epoch_hand}-ibra-ante",
                "raw_line": "ibra05ru ctasut ante 300",
            }
        ]

    merged = HandAggregator()._merge_canonical_events(
        frames,
        authoritative_epochs=[
            {
                "epoch_id": "h1",
                "start_boundary": {"absolute_frame_index": 0},
                "end_boundary": {"absolute_frame_index": 540},
            },
            {
                "epoch_id": "h2",
                "start_boundary": {"absolute_frame_index": 540},
                "end_boundary": None,
            },
        ],
    )

    assert [event["authoritative_epoch_id"] for event in merged] == ["h1", "h2"]


def test_h2_cross_street_flop_bet_replays_yield_to_observed_turn_all_in() -> None:
    frames = [FrameResult() for _ in range(11)]
    frames[0].table_context.chat_events = [
        {
            "event_type": "bets",
            "nick_resolved": "igOSUMaxme",
            "amount": 10_258,
            "street": "flop",
            "line_hash": "flop-bet",
        }
    ]
    frames[8].table_context.chat_events = [
        {
            "event_type": "bets",
            "nick_resolved": "igOSUMaxme",
            "amount": 10_258,
            "street": "turn",
            "line_hash": "stale-flop-bet-a",
        },
        {
            "event_type": "bets",
            "nick_resolved": "igOSUMaxme",
            "amount": 29_192,
            "street": "turn",
            "status_flag": "all_in",
            "line_hash": "observed-turn-all-in",
        },
    ]
    frames[10].table_context.chat_events = [
        {
            "event_type": "bets",
            "nick_resolved": "igOSUMaxme",
            "amount": 10_258,
            "street": "turn",
            "line_hash": "stale-flop-bet-b",
        }
    ]

    merged = HandAggregator()._merge_canonical_events(frames)

    assert [
        (event["street"], event["amount"])
        for event in merged
        if event.get("event_type") == "bets"
    ] == [("flop", 10_258), ("turn", 29_192)]


def test_equal_bets_on_consecutive_streets_remain_distinct_without_conflict() -> None:
    frames = [FrameResult(), FrameResult()]
    frames[0].table_context.chat_events = [
        {
            "event_type": "bets",
            "nick_resolved": "Hero",
            "amount": 1_000,
            "street": "flop",
            "line_hash": "flop-1000",
        }
    ]
    frames[1].table_context.chat_events = [
        {
            "event_type": "bets",
            "nick_resolved": "Hero",
            "amount": 1_000,
            "street": "turn",
            "line_hash": "turn-1000",
        }
    ]

    merged = HandAggregator()._merge_canonical_events(frames)

    assert [(event["street"], event["amount"]) for event in merged] == [
        ("flop", 1_000),
        ("turn", 1_000),
    ]


def test_post_forced_first_stack_is_backed_up_only_by_observed_forced_rows() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 600
    frame.seats = [
        SeatInfo(
            seat_no=5,
            nick="igOSUMaxme",
            stack_chips=44_450,
            seat_active=True,
        )
    ]
    events = [
        {
            "event_type": "posts_ante",
            "nick_raw": "gosumax",
            "amount": 300,
            "_source_frame_index": 560,
            "authoritative_epoch_id": "h2",
            "authoritative_epoch_start_frame": 560,
            "authoritative_epoch_end_frame": 1_560,
        },
        {
            "event_type": "folds",
            "nick_raw": "bsstxt",
            "_source_frame_index": 780,
            "authoritative_epoch_id": "h2",
            "authoritative_epoch_start_frame": 560,
            "authoritative_epoch_end_frame": 1_560,
        },
    ]

    stacks = HandAggregator()._aggregate_stacks(
        [frame],
        {5: "igOSUMaxme"},
        canonical_events=events,
    )

    assert stacks == {"igOSUMaxme": 44_750}


def test_forced_stack_backup_can_use_direct_raw_actor_when_resolved_ocr_drifts() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 80
    frame.seats = [
        SeatInfo(
            seat_no=5,
            nick="igOSUMaxme",
            stack_chips=44_750,
            seat_active=True,
        )
    ]
    shared = {
        "_source_frame_index": 40,
        "authoritative_epoch_id": "h1",
        "authoritative_epoch_start_frame": 40,
        "authoritative_epoch_end_frame": 560,
        "authoritative_epoch_partial": False,
        "nick_resolved": "jgosuMaxge",
        "nick_raw": "gosumax",
    }
    events = [
        {**shared, "event_type": "posts_ante", "amount": 300},
        {**shared, "event_type": "posts_small_blind", "amount": 1_250},
    ]

    stacks = HandAggregator()._aggregate_stacks(
        [frame], {5: "igOSUMaxme"}, canonical_events=events
    )

    assert stacks == {"igOSUMaxme": 46_300}


def test_opening_pre_action_stack_beats_more_frequent_later_stack() -> None:
    frames = []
    for source_frame, stack in ((600, 44_450), (1_000, 39_450), (1_020, 39_450)):
        frame = FrameResult()
        frame.parser_meta.frame_index = source_frame
        frame.seats = [
            SeatInfo(
                seat_no=5,
                nick="igOSUMaxme",
                stack_chips=stack,
                seat_active=True,
            )
        ]
        frames.append(frame)
    events = [
        {
            "event_type": "posts_ante",
            "nick_raw": "gosumax",
            "amount": 300,
            "_source_frame_index": 560,
            "authoritative_epoch_id": "h2",
            "authoritative_epoch_start_frame": 560,
            "authoritative_epoch_end_frame": 1_560,
            "authoritative_epoch_partial": False,
        },
        {
            "event_type": "raises_to",
            "nick_raw": "damir6635",
            "amount": 5_000,
            "_source_frame_index": 900,
            "authoritative_epoch_id": "h2",
            "authoritative_epoch_start_frame": 560,
            "authoritative_epoch_end_frame": 1_560,
            "authoritative_epoch_partial": False,
        },
    ]

    stacks = HandAggregator()._aggregate_stacks(
        frames,
        {5: "igOSUMaxme"},
        canonical_events=events,
    )

    assert stacks == {"igOSUMaxme": 44_750}


def test_stack_seen_only_after_opening_action_is_not_backfilled_into_hand_start() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 1_200
    frame.seats = [
        SeatInfo(
            seat_no=3,
            nick="short_reading",
            stack_chips=7,
            seat_active=True,
        )
    ]
    events = [
        {
            "event_type": "posts_ante",
            "nick_raw": "short_reading",
            "amount": 35,
            "_source_frame_index": 100,
            "authoritative_epoch_id": "opening",
            "authoritative_epoch_start_frame": 100,
            "authoritative_epoch_end_frame": 800,
            "authoritative_epoch_partial": False,
        },
        {
            "event_type": "folds",
            "nick_raw": "other",
            "_source_frame_index": 200,
            "authoritative_epoch_id": "opening",
            "authoritative_epoch_start_frame": 100,
            "authoritative_epoch_end_frame": 800,
            "authoritative_epoch_partial": False,
        },
    ]

    aggregator = HandAggregator()
    stacks = aggregator._aggregate_stacks(
        [frame], {3: "short_reading"}, canonical_events=events
    )

    assert stacks == {}
    rejected = aggregator._stack_aggregation_diagnostics["quarantined"][
        "short_reading"
    ]
    assert rejected["candidate_value"] == 7
    assert rejected["candidate_observation_frames"] == [1_200]
    assert rejected["authoritative"] is False
    assert rejected["reason"] == "no_candidate_observation_in_opening_hand_start_window"


def test_no_observed_ante_means_no_stack_adjustment_despite_occupied_seat() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 600
    frame.seats = [
        SeatInfo(seat_no=5, nick="igOSUMaxme", stack_chips=44_450, seat_active=True)
    ]

    stacks = HandAggregator()._aggregate_stacks(
        [frame],
        {5: "igOSUMaxme"},
        canonical_events=[],
    )

    assert stacks == {"igOSUMaxme": 44_450}


def test_player_specific_opening_window_recovers_stable_veteran_carry() -> None:
    frames = []
    for source_frame, stack in (
        (40, 67_573),
        (60, 67_573),
        (80, 123_603),
        (100, 123_603),
        (120, 123_603),
    ):
        frame = FrameResult()
        frame.parser_meta.frame_index = source_frame
        frame.seats = [
            SeatInfo(
                seat_no=4,
                nick="veteran51",
                stack_chips=stack,
                seat_active=True,
            )
        ]
        frames.append(frame)
    events = [
        {
            "event_type": "posts_ante",
            "nick_raw": "veteran51",
            "amount": 300,
            "_source_frame_index": 40,
            "authoritative_epoch_id": "h1",
            "authoritative_epoch_start_frame": 40,
            "authoritative_epoch_end_frame": 560,
            "authoritative_epoch_partial": False,
        },
        {
            "event_type": "raises_to",
            "nick_raw": "easybro",
            "amount": 7_500,
            "_source_frame_index": 80,
            "authoritative_epoch_id": "h1",
            "authoritative_epoch_start_frame": 40,
            "authoritative_epoch_end_frame": 560,
            "authoritative_epoch_partial": False,
        },
    ]

    stacks = HandAggregator()._aggregate_stacks(
        frames, {4: "veteran51"}, canonical_events=events
    )

    assert stacks == {"veteran51": 123_903}


def test_late_recognition_uses_first_occurrence_frame_for_epoch_membership() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 2420
    frame.table_context.chat_events = [
        {
            "event_type": "raises_to",
            "nick_raw": "easybro",
            "amount": 7_500,
            "line_hash": "easy-7500",
            "action_occurrence_id": "occ-easy-7500",
            "occurrence_first_source_frame_index": 2280,
        }
    ]
    epochs = [
        {
            "epoch_id": "h3",
            "start_absolute_source_frame": 2200,
            "end_absolute_source_frame": 2300,
        },
        {
            "epoch_id": "h4",
            "start_absolute_source_frame": 2300,
            "end_absolute_source_frame": 2600,
        },
    ]

    merged = HandAggregator()._merge_canonical_events(
        [frame], authoritative_epochs=epochs
    )

    assert len(merged) == 1
    assert merged[0]["_source_frame_index"] == 2280
    assert merged[0]["_recognition_source_frame_index"] == 2420
    assert merged[0]["authoritative_epoch_id"] == "h3"


def test_ambiguous_late_event_without_original_provenance_is_not_backdated() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 2420
    frame.table_context.chat_events = [
        {
            "event_type": "raises_to",
            "nick_raw": "easybro",
            "amount": 7_500,
            "line_hash": "late-without-original-provenance",
            "action_occurrence_id": "late-only-occurrence",
        }
    ]
    epochs = [
        {
            "epoch_id": "h3",
            "start_absolute_source_frame": 2200,
            "end_absolute_source_frame": 2300,
        },
        {
            "epoch_id": "h4",
            "start_absolute_source_frame": 2300,
            "end_absolute_source_frame": 2600,
        },
    ]

    merged = HandAggregator()._merge_canonical_events(
        [frame], authoritative_epochs=epochs
    )

    assert len(merged) == 1
    assert merged[0]["_source_frame_index"] == 2420
    assert "_recognition_source_frame_index" not in merged[0]
    assert merged[0]["authoritative_epoch_id"] == "h4"


def test_distinct_same_actor_amount_occurrences_survive_canonical_merge() -> None:
    frames = []
    for source_frame, occurrence_id in (
        (100, "raise-first"),
        (120, None),
        (140, "raise-second"),
    ):
        frame = FrameResult()
        frame.parser_meta.frame_index = source_frame
        if occurrence_id:
            frame.table_context.chat_events = [
                {
                    "event_type": "raises_to",
                    "nick_raw": "hero",
                    "amount": 7_500,
                    "line_hash": "same-visible-row",
                    "action_occurrence_id": occurrence_id,
                }
            ]
        frames.append(frame)

    merged = HandAggregator()._merge_canonical_events(frames)

    assert [row["action_occurrence_id"] for row in merged] == [
        "raise-first",
        "raise-second",
    ]

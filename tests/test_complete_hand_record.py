from __future__ import annotations

from copy import deepcopy

from app.models.frame_record import FrameResult, ShownCardInfo, TableContext
from app.parsers.frame_parser import FrameParser
from app.pipeline.complete_hand_record import (
    _canonical_semantic,
    _event_groups,
    build_settlement_record,
    canonicalize_cross_hand_identities,
    enrich_complete_hand_records,
    validate_card_uniqueness,
)
from app.pipeline.hand_history_renderer import render_hand_history
from scripts.build_complete_hand_artifacts import _canonicalize_payload


def slot(name: str, card: str = "??", *, present: bool = True, authoritative: bool = True, frames=(10, 20)):
    return {
        "slot": name,
        "presence_state": "PRESENT" if present else "ABSENT",
        "card": card if authoritative else "??",
        "recognized_candidate": card if card != "??" else None,
        "authoritative": authoritative,
        "status": "AUTHORITATIVE" if authoritative else "UNKNOWN",
        "confidence": 0.94 if authoritative else 0.61,
        "second_best_margin": 0.18 if authoritative else 0.01,
        "temporal_support": len(frames),
        "source_frames": list(frames),
        "recognition_method": "test_visual_asset_match",
        "source": "visual_card_asset_match",
    }


def frame(index: int, hand_number: str, board_slots=None, shown=None) -> FrameResult:
    return FrameResult(
        parser_meta={"frame_index": index},
        table_context=TableContext(
            hand_number=hand_number,
            board_slots=board_slots or {},
        ),
        shown_cards=list(shown or []),
    )


def action(street: str, actor: str, semantic: str, amount=None, raise_to=None):
    return {
        "street": street,
        "actor": actor,
        "semantic_action": semantic,
        "incremental_amount": amount,
        "raise_to": raise_to,
    }


def complete_hand() -> dict:
    return {
        "authoritative_epoch_id": "epoch-complete",
        "authoritative_epoch_start_frame": 0,
        "authoritative_epoch_end_frame": 100,
        "source": "PokerDom",
        "seat_map": {1: "FullNicknameOne", 2: "FullNicknameTwo"},
        "active_players_at_hand_start": ["FullNicknameOne", "FullNicknameTwo"],
        "starting_stacks": {"FullNicknameOne": 10_000, "FullNicknameTwo": 10_000},
        "button_seat": 1,
        "forced_bets": [
            {"event_type": "posts_ante", "actor": "FullNicknameOne", "actor_resolved": True, "amount": 10},
            {"event_type": "posts_ante", "actor": "FullNicknameTwo", "actor_resolved": True, "amount": 10},
            {"event_type": "posts_small_blind", "actor": "FullNicknameOne", "actor_resolved": True, "amount": 50},
            {"event_type": "posts_big_blind", "actor": "FullNicknameTwo", "actor_resolved": True, "amount": 100},
        ],
        "primary_betting_events": [
            action("preflop", "FullNicknameOne", "RAISE_TO", 150, 200),
            action("preflop", "FullNicknameTwo", "CALL", 100),
            action("flop", "FullNicknameTwo", "CHECK"),
            action("flop", "FullNicknameOne", "BET", 300),
            action("flop", "FullNicknameTwo", "CALL", 300),
            action("turn", "FullNicknameTwo", "CHECK"),
            action("turn", "FullNicknameOne", "BET", 500),
            action("turn", "FullNicknameTwo", "CALL", 500),
            action("river", "FullNicknameTwo", "CHECK"),
            action("river", "FullNicknameOne", "CHECK"),
        ],
        "winner_events": [
            {"event_type": "collected_main_pot", "actor": "FullNicknameOne", "amount": 2_020}
        ],
        "uncalled_bet_returned_events": [],
        "lifecycle": {"hand_closed": True, "closed_by": "winner", "state": "hand_closed"},
        "unresolved_items": [],
    }


def test_partial_primary_overlay_preserves_unmatched_legacy_suffix():
    hand = {
        "preflop_events": [
            {
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "raises_to",
                "amount": 300,
                "occurrence_id": "occ-raise",
            },
            {
                "street": "preflop",
                "actor": "B",
                "actor_seat": 2,
                "event_type": "calls",
                "amount": 200,
                "occurrence_id": "occ-call",
            },
            {
                "street": "preflop",
                "actor": "C",
                "actor_seat": 3,
                "event_type": "folds",
                "occurrence_id": "occ-fold",
            },
        ],
        "primary_betting_events": [
            {
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "RAISE_TO",
                "total_street_contribution": 300,
                "occurrence_id": "occ-raise",
                "status": "SUPPORTED",
            }
        ],
    }

    rows = _event_groups(hand)["preflop"]

    assert len(rows) == 3
    assert [row["actor"] for row in rows] == ["A", "B", "C"]
    assert rows[0]["canonical_reconciliation"]["match_reason"] == (
        "SAME_SOURCE_OCCURRENCE"
    )
    assert rows[1]["canonical_reconciliation"]["selected_source"] == (
        "legacy_canonical_stream"
    )


def test_primary_occurrence_replaces_conflicting_inferred_legacy_with_provenance():
    hand = {
        "flop_events": [
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "canonical_action": "CHECK",
                "inferred": True,
                "occurrence_id": "occ-a",
            }
        ],
        "primary_betting_events": [
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "BET",
                "incremental_amount": 250,
                "occurrence_id": "occ-a",
                "status": "DERIVED",
            }
        ],
    }

    rows = _event_groups(hand)["flop"]

    assert len(rows) == 1
    assert rows[0]["semantic_action"] == "BET"
    reconciliation = rows[0]["canonical_reconciliation"]
    assert reconciliation["selected_source"] == "primary_betting_events"
    assert reconciliation["superseded_legacy_event"]["inferred"] is True


def test_accepted_primary_with_contradicting_chat_replaces_that_occurrence():
    hand = {
        "preflop_events": [
            {
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "raises_to",
                "amount": 300,
                "source": {"occurrence_id": "occ-a"},
            }
        ],
        "primary_betting_events": [
            {
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "FOLD",
                "status": "DERIVED",
                "chat_hint": {
                    "status": "CONTRADICTION",
                    "source": {"occurrence_id": "occ-a"},
                },
            }
        ],
    }

    rows = _event_groups(hand)["preflop"]

    assert len(rows) == 1
    assert rows[0]["semantic_action"] == "FOLD"
    assert rows[0]["canonical_reconciliation"] == {
        "selected_source": "primary_betting_events",
        "matched": True,
        "match_reason": "CONTRADICTED_SOURCE_OCCURRENCE",
        "superseded_legacy_event": hand["preflop_events"][0],
    }


def test_matched_occurrences_follow_rules_validated_primary_order():
    legacy = [
        {
            "street": "preflop",
            "actor": actor,
            "actor_seat": seat,
            "event_type": "folds",
            "occurrence_id": occurrence,
        }
        for actor, seat, occurrence in (
            ("A", 1, "occ-a"),
            ("C", 3, "occ-c"),
            ("B", 2, "occ-b"),
        )
    ]
    primary = [
        {
            "street": "preflop",
            "actor": actor,
            "actor_seat": seat,
            "semantic_action": "FOLD",
            "occurrence_id": occurrence,
            "status": "SUPPORTED",
        }
        for actor, seat, occurrence in (
            ("A", 1, "occ-a"),
            ("B", 2, "occ-b"),
            ("C", 3, "occ-c"),
        )
    ]

    rows = _event_groups(
        {"preflop_events": legacy, "primary_betting_events": primary}
    )["preflop"]

    assert [row["actor"] for row in rows] == ["A", "B", "C"]


def test_final_weave_direct_and_derived_same_slot_emits_one_authoritative_action():
    hand = {
        "preflop_events": [
            {
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "calls",
                "amount": 100,
                "occurrence_id": "occ-a",
            }
        ],
        "primary_betting_events": [
            {
                "primary_event_id": "primary:a",
                "street": "preflop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "CALL",
                "incremental_amount": 100,
                "occurrence_id": "occ-a",
                "status": "DERIVED",
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
            }
        ],
    }

    rows = _event_groups(hand)["preflop"]

    assert len(rows) == 1
    assert rows[0]["primary_event_id"] == "primary:a"
    assert rows[0]["canonical_reconciliation"]["matched"] is True


def test_final_weave_keeps_two_distinct_actions_by_same_actor():
    hand = {
        "flop_events": [
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "checks",
                "occurrence_id": "occ-check",
            },
            {
                "street": "flop",
                "actor": "B",
                "actor_seat": 2,
                "event_type": "bets",
                "amount": 200,
                "occurrence_id": "occ-bet",
            },
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "calls",
                "amount": 200,
                "occurrence_id": "occ-call",
            },
        ],
        "primary_betting_events": [
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "CHECK",
                "occurrence_id": "occ-check",
                "status": "SUPPORTED",
            },
            {
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "CALL",
                "incremental_amount": 200,
                "occurrence_id": "occ-call",
                "status": "SUPPORTED",
            },
        ],
    }

    rows = _event_groups(hand)["flop"]

    assert [(row.get("actor"), _canonical_semantic(row)) for row in rows] == [
        ("A", "CHECK"),
        ("B", "BET"),
        ("A", "CALL"),
    ]


def test_final_weave_preserves_canonical_primary_order():
    hand = {
        "preflop_events": [
            {"street": "preflop", "actor": "B", "event_type": "folds", "occurrence_id": "occ-b"},
            {"street": "preflop", "actor": "A", "event_type": "folds", "occurrence_id": "occ-a"},
        ],
        "primary_betting_events": [
            {"street": "preflop", "actor": "A", "semantic_action": "FOLD", "occurrence_id": "occ-a", "status": "SUPPORTED"},
            {"street": "preflop", "actor": "B", "semantic_action": "FOLD", "occurrence_id": "occ-b", "status": "SUPPORTED"},
        ],
    }

    assert [row["actor"] for row in _event_groups(hand)["preflop"]] == ["A", "B"]


def test_final_weave_known_primary_fields_do_not_degrade_to_unknown():
    hand = {
        "turn_events": [
            {
                "street": "turn",
                "actor": "",
                "actor_seat": 3,
                "event_type": "bets",
                "amount": None,
                "occurrence_id": "occ-known",
            }
        ],
        "primary_betting_events": [
            {
                "street": "turn",
                "actor": "CanonicalActor",
                "actor_seat": 3,
                "semantic_action": "BET",
                "incremental_amount": 275,
                "occurrence_id": "occ-known",
                "status": "SUPPORTED",
            }
        ],
    }

    row = _event_groups(hand)["turn"][0]

    assert row["actor"] == "CanonicalActor"
    assert row["semantic_action"] == "BET"
    assert row["incremental_amount"] == 275


def test_final_weave_preserves_inserted_iteration_tail():
    hand = {
        "river_events": [
            {"street": "river", "actor": "A", "event_type": "checks", "occurrence_id": "occ-a"}
        ],
        "primary_betting_events": [
            {"street": "river", "actor": "A", "semantic_action": "CHECK", "occurrence_id": "occ-a", "status": "SUPPORTED"},
            {
                "primary_event_id": "primary:tail",
                "street": "river",
                "actor": "B",
                "semantic_action": "CHECK",
                "status": "DERIVED",
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
                "fixpoint_iteration": 3,
            },
        ],
    }

    rows = _event_groups(hand)["river"]

    assert [row["actor"] for row in rows] == ["A", "B"]
    assert rows[1]["primary_event_id"] == "primary:tail"
    assert rows[1]["fixpoint_iteration"] == 3


def test_final_weave_is_deterministic_for_identical_input():
    hand = {
        "preflop_events": [
            {"street": "preflop", "actor": "A", "event_type": "folds", "occurrence_id": "occ-a"}
        ],
        "primary_betting_events": [
            {"street": "preflop", "actor": "A", "semantic_action": "FOLD", "occurrence_id": "occ-a", "status": "SUPPORTED"}
        ],
    }

    assert _event_groups(deepcopy(hand)) == _event_groups(deepcopy(hand))


def test_final_weave_complete_primary_timeline_cannot_form_legacy_hybrid():
    hand = {
        "preflop_events": [
            {
                "street": "preflop",
                "actor": "UnmatchedPrefix",
                "event_type": "folds",
                "occurrence_id": "occ-incompatible-prefix",
            },
            {
                "street": "preflop",
                "actor": "A",
                "event_type": "raises_to",
                "amount": 300,
                "occurrence_id": "occ-contradicted",
            },
            {
                "street": "preflop",
                "actor": "B",
                "event_type": "calls",
                "amount": 300,
                "occurrence_id": "occ-incompatible-tail",
            },
        ],
        "primary_betting_events": [
            {
                "primary_event_id": "primary:a-fold",
                "street": "preflop",
                "actor": "A",
                "semantic_action": "FOLD",
                "status": "DERIVED",
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
                "chat_hint": {
                    "status": "CONTRADICTION",
                    "source": {"occurrence_id": "occ-contradicted"},
                },
            },
            {
                "primary_event_id": "primary:b-fold",
                "street": "preflop",
                "actor": "B",
                "semantic_action": "FOLD",
                "status": "DERIVED",
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
            },
        ],
        "primary_betting_report": {
            "betting_round_completion_audit": {
                "preflop": {"round_closed": True, "remaining_blockers": []}
            }
        },
    }

    rows = _event_groups(hand)["preflop"]

    assert [row["primary_event_id"] for row in rows] == [
        "primary:a-fold",
        "primary:b-fold",
    ]
    assert all(row.get("event_type") != "raises_to" for row in rows)


def test_final_weave_removes_cross_street_copy_of_primary_occurrence():
    hand = {
        "flop_events": [],
        "turn_events": [
            {
                "street": "turn",
                "actor": "A",
                "actor_seat": 1,
                "event_type": "checks",
                "occurrence_id": "occ-flop-check",
            }
        ],
        "primary_betting_events": [
            {
                "primary_event_id": "primary:flop-check",
                "street": "flop",
                "actor": "A",
                "actor_seat": 1,
                "semantic_action": "CHECK",
                "occurrence_id": "occ-flop-check",
                "status": "SUPPORTED",
            }
        ],
    }

    groups = _event_groups(hand)

    assert [row["primary_event_id"] for row in groups["flop"]] == [
        "primary:flop-check"
    ]
    assert groups["turn"] == []


def complete_frames(*, unknown_turn: bool = False, partial_hole: bool = False):
    board = {
        "FLOP_1": slot("FLOP_1", "As"),
        "FLOP_2": slot("FLOP_2", "7d"),
        "FLOP_3": slot("FLOP_3", "2c"),
        "TURN": slot("TURN", "Kh", authoritative=not unknown_turn),
        "RIVER": slot("RIVER", "9s"),
    }
    shown_slots = [
        slot("SHOWN:1:1", "Ah", frames=(80, 90)),
        slot("SHOWN:1:2", "Kd", authoritative=not partial_hole, frames=(80, 90)),
    ]
    shown = ShownCardInfo(
        seat_no=1,
        player="RawNicknameOne",
        cards_raw="Ah Kd" if not partial_hole else "Ah ??",
        cards_parsed=[row["card"] for row in shown_slots],
        source_type="showdown",
        confidence=0.94,
        frame_index=90,
        hand_number="123456789",
        card_slots=shown_slots,
        trigger="showdown_overlay",
        authoritative=not partial_hole,
    )
    return [
        frame(10, "123456789", board),
        frame(20, "123456789", board),
        frame(90, "123456789", board, [shown]),
    ]


def enrich(hand: dict, frames):
    report = enrich_complete_hand_records([hand], frames)
    assert report["totals"]["hands"] == 1
    return hand


def test_cross_hand_identity_consensus_repairs_same_seat_ocr_only():
    hands = []
    for seat_one, seat_two, seat_three in (
        ("garrrik", ".tty", "Alice"),
        ("garrik", "filnv", "Bob"),
        ("garrik", "filnv", "Bob"),
    ):
        hands.append({
            "seat_map": {1: seat_one, 2: seat_two, 3: seat_three},
            "active_players_at_hand_start": [seat_one, seat_two, seat_three],
            "starting_stacks": {seat_one: 100, seat_two: 200, seat_three: 300},
            "primary_betting_events": [{"actor": seat_one, "semantic_action": "FOLD"}],
            "stack_state": {
                "current_stacks": {seat_one: 90, seat_two: 200},
                "actor_candidates": [seat_one, seat_two],
                "source": {"actor": seat_one},
            },
        })

    report = canonicalize_cross_hand_identities(hands)

    assert report["status"] == "CANONICALIZED"
    assert hands[0]["seat_map"] == {1: "garrik", 2: "filnv", 3: "Alice"}
    assert hands[1]["seat_map"] == {1: "garrik", 2: "filnv", 3: "Bob"}
    assert hands[0]["primary_betting_events"][0]["actor"] == "garrik"
    assert hands[0]["primary_betting_events"][0]["identity_raw_before_cross_hand_consensus"] == "garrrik"
    assert set(hands[0]["starting_stacks"]) == {"garrik", "filnv", "Alice"}
    assert hands[0]["stack_state"]["current_stacks"] == {"garrik": 90, "filnv": 200}
    assert hands[0]["stack_state"]["actor_candidates"] == ["garrik", "filnv"]
    assert hands[0]["stack_state"]["source"]["actor"] == "garrrik"


def test_validator_presentation_canonicalizes_rosters_and_player_lists_but_keeps_raw():
    payload = {
        "resolved_roster": {"1": "garrrik"},
        "pending_responders": ["garrrik", ".tty"],
        "accounting": {"garrrik": 100},
        "actor_raw": "garrrik",
        "raw_source_text": "garrrik calls",
    }

    result = _canonicalize_payload(payload, {"garrrik": "garrik", ".tty": "filnv"})

    assert result["resolved_roster"] == {"1": "garrik"}
    assert result["pending_responders"] == ["garrik", "filnv"]
    assert result["accounting"] == {"garrik": 100}
    assert result["actor_raw"] == "garrrik"
    assert result["raw_source_text"] == "garrrik calls"


def test_deterministic_end_to_end_complete_structured_record_and_hh():
    first = enrich(complete_hand(), complete_frames())
    second = enrich(complete_hand(), complete_frames())
    assert first == second
    assert first["room_hand_number"] == "123456789"
    assert first["board"]["flop"] == ["As", "7d", "2c"]
    assert first["board"]["turn"] == "Kh"
    assert first["board"]["river"] == "9s"
    assert first["shown_cards"][0]["player"] == "FullNicknameOne"
    assert first["shown_cards"][0]["cards"] == ["Ah", "Kd"]
    assert first["hand_end"]["status"] == "HAND_END_CONFIRMED"
    text = render_hand_history(first)
    assert "PokerDom Hand #123456789" in text
    assert "Seat 1: FullNicknameOne (10,000)" in text
    assert "*** FLOP *** [As 7d 2c]" in text
    assert "*** TURN *** [Kh]" in text
    assert "*** RIVER *** [9s]" in text
    assert "FullNicknameOne shows [Ah Kd]" in text
    assert "FullNick" not in text.replace("FullNicknameOne", "").replace("FullNicknameTwo", "")


def test_partial_record_keeps_unknown_turn_hole_stack_and_settlement_honest():
    hand = complete_hand()
    hand["starting_stacks"].pop("FullNicknameTwo")
    hand["winner_events"] = []
    hand["lifecycle"] = {"hand_closed": True, "closed_by": "authoritative_epoch_transition"}
    enriched = enrich(hand, complete_frames(unknown_turn=True, partial_hole=True))
    assert enriched["board"]["turn"] == "??"
    assert enriched["shown_cards"][0]["cards"] == ["Ah", "??"]
    assert next(row for row in enriched["stack_records"] if row["player"] == "FullNicknameTwo")["status"] == "UNKNOWN"
    assert enriched["hand_end"]["status"] == "HAND_END_BOUNDARY_CONFIRMED"
    text = render_hand_history(enriched)
    assert "*** TURN *** [??]" in text
    assert "Winner: UNKNOWN" in text


def test_folded_player_visual_card_noise_is_rejected():
    hand = complete_hand()
    hand["primary_betting_events"].append(action("river", "FullNicknameOne", "FOLD"))
    enriched = enrich(hand, complete_frames())
    assert enriched["shown_cards"] == []
    assert enriched["rejected_shown_card_evidence"][0]["rejection_reason"] == "folded_player_card_noise"


def test_all_in_reveal_binds_to_frozen_seat_not_raw_frame_nickname():
    hand = complete_hand()
    hand["primary_betting_events"].append(action("turn", "FullNicknameOne", "BET_ALL_IN", 9_000))
    enriched = enrich(hand, complete_frames())
    assert enriched["shown_cards"][0]["seat_no"] == 1
    assert enriched["shown_cards"][0]["player"] == "FullNicknameOne"
    assert enriched["shown_cards"][0]["raw_player_evidence"] == "RawNicknameOne"


def test_voluntary_show_is_stored_separately_from_showdown():
    frames = complete_frames()
    frames[-1].shown_cards[0].source_type = "voluntary_show"
    enriched = enrich(complete_hand(), frames)
    assert enriched["shown_cards"][0]["show_type"] == "VOLUNTARY_SHOWN_CARDS"


def test_duplicate_board_and_hole_card_is_validator_contradiction_not_alternate_guess():
    hand = complete_hand()
    frames = complete_frames()
    frames[-1].shown_cards[0].card_slots[0] = slot("SHOWN:1:1", "As", frames=(80, 90))
    frames[-1].shown_cards[0].cards_parsed[0] = "As"
    enriched = enrich(hand, frames)
    assert enriched["card_validation"]["status"] == "CARD_CONTRADICTED"
    assert enriched["board"]["flop"][0] == "??"
    assert enriched["shown_cards"][0]["cards"][0] == "??"
    assert enriched["board"]["slots"][0]["recognized_candidate"] == "As"


def test_physical_flop_does_not_rewrite_open_preflop_action_or_promote_street():
    parser = FrameParser.__new__(FrameParser)
    result = FrameResult(
        table_context=TableContext(
            street="flop",
            physical_board_street="flop",
            chat_events=[{"event_type": "calls", "street": "preflop", "betting_round_closed": False}],
        )
    )
    parser._enforce_visual_street(result)
    event = result.table_context.chat_events[0]
    assert event["street"] == "preflop"
    assert event["physical_board_street"] == "flop"
    assert event["betting_round_closed"] is False


def test_uniqueness_validator_is_idempotent():
    source = {
        "board": {
            "physical_card_count": 3,
            "slots": [slot("FLOP_1", "As"), slot("FLOP_2", "As"), slot("FLOP_3", "2c")],
        },
        "shown_cards": [],
    }
    first_hand = deepcopy(source)
    second_hand = deepcopy(source)
    first = validate_card_uniqueness(first_hand)
    second = validate_card_uniqueness(second_hand)
    assert first == second
    assert first["status"] == "CARD_CONTRADICTED"
    assert first_hand == second_hand


def test_backdated_epoch_excludes_previous_hand_card_state_until_boundary_decision():
    hand = complete_hand()
    hand["authoritative_epoch_start_frame"] = 10
    old_board = {
        "FLOP_1": slot("FLOP_1", "6s"),
        "FLOP_2": slot("FLOP_2", "6h"),
        "FLOP_3": slot("FLOP_3", "Ts"),
        "TURN": slot("TURN", "6c"),
        "RIVER": slot("RIVER", "Kc"),
    }
    new_board = {
        "FLOP_1": slot("FLOP_1", "Qc", frames=(30, 40)),
        "FLOP_2": slot("FLOP_2", "7c", frames=(30, 40)),
        "FLOP_3": slot("FLOP_3", "8s", frames=(30, 40)),
        "TURN": slot("TURN", "9c", frames=(30, 40)),
        "RIVER": slot("RIVER", "Js", frames=(30, 40)),
    }
    decision = frame(20, "222222222", {})
    decision.table_context.hand_number_boundary_emitted = True
    decision.table_context.hand_number_boundary_frame_index = 10
    frames = [
        frame(10, "111111111", old_board),
        decision,
        frame(30, "222222222", new_board),
        frame(40, "222222222", new_board),
    ]

    enriched = enrich(hand, frames)

    assert enriched["room_hand_number"] == "222222222"
    assert enriched["board"]["flop"] == ["Qc", "7c", "8s"]
    assert enriched["board"]["turn"] == "9c"
    assert enriched["board"]["river"] == "Js"
    assert enriched["card_validation"]["status"] == "VALID"


def test_epoch_end_frame_is_inclusive_for_final_showdown_board_evidence():
    hand = complete_hand()
    hand["authoritative_epoch_end_frame"] = 40
    final_board = {
        "FLOP_1": slot("FLOP_1", "Jc", frames=(30, 40)),
        "FLOP_2": slot("FLOP_2", "Jh", frames=(30, 40)),
        "FLOP_3": slot("FLOP_3", "Ah", frames=(30, 40)),
        "TURN": slot("TURN", "Qs", frames=(30, 40)),
        "RIVER": slot("RIVER", "Ad", frames=(30, 40)),
    }
    enriched = enrich(
        hand,
        [
            frame(30, "123456789", {}),
            frame(40, "123456789", final_board),
            frame(50, "987654321", {}),
        ],
    )
    assert enriched["board"]["flop"] == ["Jc", "Jh", "Ah"]
    assert enriched["board"]["turn"] == "Qs"
    assert enriched["board"]["river"] == "Ad"


def test_renderer_uses_current_epoch_settlement_not_raw_repeated_rows():
    hand = complete_hand()
    hand["winner_events"] = [
        {"event_type": "collected_main_pot", "actor": "StalePlayer", "amount": 999},
        {"event_type": "collected_main_pot", "actor": "StalePlayer", "amount": 999},
    ]
    hand["settlement"] = {
        "payouts": [{
            "event_type": "collected_main_pot",
            "actor": "FullNicknameOne",
            "amount": 2_020,
        }],
        "uncalled_returns": [],
        "observed_payout_total": 2_020,
    }

    text = render_hand_history(hand)

    assert text.count("FullNicknameOne wins 2,020") == 1
    assert "StalePlayer" not in text
    assert "Pot: 2,020" in text


def test_settlement_record_keeps_rejected_payout_as_diagnostic_only(monkeypatch):
    rejected = {
        "settlement_event_id": "settlement:rejected",
        "occurrence_id": "occ-rejected",
        "event_type": "collected_main_pot",
        "actor": "WeakActor",
        "seat": 2,
        "resolved_amount": 99_999,
        "source_frame_index": 50,
        "temporal_binding": "CURRENT_EPOCH",
        "settlement_status": "REJECTED_AMOUNT_TOO_LARGE",
        "validation_status": "CONTRADICTED",
        "reason": "payout_exceeds_authoritative_settlement_balance",
    }
    monkeypatch.setattr(
        "app.pipeline.complete_hand_record.project_primary_ledger_events",
        lambda _hand: {
            "authoritative_source": "primary_betting_events",
            "settlement_projection": [rejected],
        },
    )

    settlement = build_settlement_record({})

    assert settlement["payouts"] == []
    assert settlement["status"] == "SETTLEMENT_OBSERVED_LEDGER_UNRESOLVED"
    assert settlement["rejected_current_epoch_rows"][0]["event_id"] == (
        "settlement:rejected"
    )


def test_renderer_prefers_canonical_forced_bets_over_raw_duplicates():
    hand = complete_hand()
    hand["forced_bets"].append(
        {
            "event_type": "posts_ante",
            "actor": "GhostDuplicate",
            "actor_resolved": True,
            "amount": 999,
        }
    )
    hand["canonical_forced_bets"] = [
        {
            "event_type": "posts_ante",
            "actor": "FullNicknameOne",
            "amount": 10,
        }
    ]

    text = render_hand_history(hand)

    assert "Ante: 10" in text
    assert "GhostDuplicate" not in text
    assert "999" not in text


def test_renderer_names_structured_unresolved_items_instead_of_anonymous_fact():
    hand = complete_hand()
    hand["unresolved_items"] = [{
        "kind": "unresolved_actor_ambiguous",
        "event_type": "posts_small_blind",
        "street": "preflop",
        "actor_raw": "weak-ocr",
        "unknown_actor_reason_code": "unknown_unresolved_multiple_candidates",
    }]

    text = render_hand_history(hand)

    assert "unresolved_actor_ambiguous: posts_small_blind" in text
    assert "actor=weak-ocr" in text
    assert "- fact: UNRESOLVED" not in text

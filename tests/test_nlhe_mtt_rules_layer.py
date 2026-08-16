from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.poker import NlheMttRulesValidator
from app.pipeline.hand_assembler import HandAssembler


def _event(
    idx: int,
    event_type: str,
    *,
    actor: Optional[str] = None,
    amount: Optional[int] = None,
    hand_id: Optional[str] = None,
    street: str = "preflop",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "event_type": event_type,
        "line_hash": f"rules_{idx}_{event_type}_{actor or 'na'}_{amount if amount is not None else 'na'}",
        "line_index": idx,
        "street": street,
    }
    if hand_id is not None:
        payload["hand_id"] = hand_id
    if actor is not None:
        payload["nick_resolved"] = actor
    if amount is not None:
        payload["amount"] = amount
    return payload


def _hh_row(
    idx: int,
    event_type: str,
    *,
    street: str = "preflop",
    actor: Optional[str] = None,
    actor_raw: Optional[str] = None,
    actor_resolved: Optional[bool] = None,
    amount: Optional[int] = None,
    section: str = "test",
) -> Dict[str, Any]:
    event: Dict[str, Any] = {
        "event_type": event_type,
        "street": street,
        "source": {
            "event_index": int(idx),
            "line_hash": f"hh_{idx}_{event_type}_{actor or actor_raw or 'na'}",
        },
    }
    if actor is not None:
        event["actor"] = actor
    if actor_raw is not None:
        event["actor_raw"] = actor_raw
    if actor_resolved is not None:
        event["actor_resolved"] = bool(actor_resolved)
    if amount is not None:
        event["amount"] = int(amount)
    return {"section": section, "event": event}


def _impossible_codes(hand: Dict[str, Any]) -> set[str]:
    transitions = dict((hand.get("rules_validation") or {}).get("transitions") or {})
    rows = list(transitions.get("impossible_observed") or [])
    return {str(row.get("code") or "") for row in rows}


def _forensic_codes(hand: Dict[str, Any]) -> set[str]:
    rows = list((hand.get("rules_validation") or {}).get("forensic_flags") or [])
    return {str(row.get("code") or "") for row in rows}


def _suspicious_codes(hand: Dict[str, Any]) -> set[str]:
    transitions = dict((hand.get("rules_validation") or {}).get("transitions") or {})
    rows = list(transitions.get("suspicious_observed") or [])
    return {str(row.get("code") or "") for row in rows}


def _final_state(hand: Dict[str, Any]) -> Dict[str, Any]:
    return dict((hand.get("rules_validation") or {}).get("final_state") or {})


def test_rules_layer_attached_without_preflop_lifecycle_break() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="r100"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="C", amount=100),
        _event(5, "checks", actor="B"),
        _event(6, "street_flop", street="flop"),
        _event(7, "bets", actor="A", amount=200, street="flop"),
        _event(8, "folds", actor="B", street="flop"),
        _event(9, "folds", actor="C", street="flop"),
        _event(10, "uncalled_bet_returned", actor="A", amount=200, street="flop"),
        _event(11, "collected_main_pot", actor="A", amount=450, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]

    assert hand["lifecycle"]["hand_closed"] is True
    assert isinstance(hand.get("rules_validation"), dict)
    assert hand["rules_validation"]["summary"]["events_analyzed"] >= 8
    assert "rules_state_validation" in result["report"]


def test_rules_layer_flags_check_with_open_bet() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="r200"),
        _event(2, "posts_small_blind", actor="B", amount=50),
        _event(3, "posts_big_blind", actor="C", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "checks", actor="B"),
        _event(6, "folds", actor="C"),
        _event(7, "folds", actor="B"),
        _event(8, "uncalled_bet_returned", actor="A", amount=200),
        _event(9, "collected_main_pot", actor="A", amount=450, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    assert not any(
        row.get("event_type") == "checks" and row.get("actor") == "B"
        for row in hand.get("preflop_events") or []
    )
    assert "ILLEGAL_CHECK_FACING_BET" in {
        str(row.get("reason") or "")
        for row in (hand.get("preflop_legality") or {}).get("diagnostics") or []
    }


def test_rules_layer_flags_postflop_check_with_open_bet_as_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r210"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "checks", actor="B", street="flop"),
        _event(7, "folds", actor="B", street="flop"),
        _event(8, "uncalled_bet_returned", actor="A", amount=200, street="flop"),
        _event(9, "collected_main_pot", actor="A", amount=150, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    assert "check_with_open_bet" in _impossible_codes(hand)
    assert "check_with_open_bet" in _forensic_codes(hand)


def test_rules_layer_flags_postflop_call_without_open_bet_as_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r215"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "calls", actor="B", amount=100, street="flop"),
        _event(6, "collected_main_pot", actor="A", amount=150, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    assert "call_without_open_bet" in _impossible_codes(hand)
    assert "call_without_open_bet" in _forensic_codes(hand)


def test_rules_layer_flags_postflop_bet_with_open_bet_as_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r218"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "bets", actor="B", amount=300, street="flop"),
        _event(7, "collected_main_pot", actor="A", amount=150, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    assert "bet_after_bet_already_open_on_street" in _impossible_codes(hand)
    assert "bet_after_bet_already_open_on_street" in _forensic_codes(hand)


def test_rules_layer_flags_postflop_raise_to_without_open_bet_as_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "raises_to", actor="B", amount=300, street="flop"),
        _event(6, "collected_main_pot", actor="A", amount=150, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    assert "raise_to_without_open_bet" in _impossible_codes(hand)
    assert "raise_to_without_open_bet" in _forensic_codes(hand)


def test_rules_layer_accepts_valid_postflop_raise_to_on_flop_and_updates_aggression_state() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219f"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "raises_to", actor="B", amount=600, street="flop"),
        _event(7, "calls", actor="A", amount=400, street="flop"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "raise_to_without_open_bet" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "flop"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 600
    assert str(final.get("last_aggressor") or "") == "B"


def test_rules_layer_accepts_valid_postflop_raise_to_on_turn_and_updates_aggression_state() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219t"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "bets", actor="A", amount=300, street="turn"),
        _event(7, "raises_to", actor="B", amount=900, street="turn"),
        _event(8, "calls", actor="A", amount=600, street="turn"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "raise_to_without_open_bet" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "turn"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 900
    assert str(final.get("last_aggressor") or "") == "B"


def test_rules_layer_accepts_valid_postflop_raise_to_on_river_and_updates_aggression_state() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219r"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_river", street="river"),
        _event(7, "bets", actor="A", amount=400, street="river"),
        _event(8, "raises_to", actor="B", amount=1200, street="river"),
        _event(9, "calls", actor="A", amount=800, street="river"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "raise_to_without_open_bet" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "river"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 1200
    assert str(final.get("last_aggressor") or "") == "B"


def test_rules_layer_accepts_valid_postflop_open_all_in_on_flop() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219ai_f"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "is_all_in", actor="A", amount=700, street="flop"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "all_in_without_amount_on_postflop" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "flop"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 700
    assert str(final.get("last_aggressor") or "") == "A"
    assert "A" in set(final.get("players_all_in") or [])
    assert bool(final.get("all_in_seen_on_street")) is True
    assert bool(final.get("pending_all_in_resolution")) is True


def test_rules_layer_accepts_valid_postflop_call_all_in_on_turn() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219ai_t"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "bets", actor="A", amount=300, street="turn"),
        _event(7, "is_all_in", actor="B", amount=300, street="turn"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "all_in_without_amount_on_postflop" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "turn"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 300
    assert str(final.get("last_aggressor") or "") == "A"
    assert "B" in set(final.get("players_all_in") or [])
    assert bool(final.get("all_in_seen_on_street")) is True
    assert bool(final.get("pending_all_in_resolution")) is False


def test_rules_layer_accepts_valid_postflop_raise_all_in_on_river() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219ai_r"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_river", street="river"),
        _event(7, "bets", actor="A", amount=400, street="river"),
        _event(8, "is_all_in", actor="B", amount=1200, street="river"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "all_in_without_amount_on_postflop" not in _impossible_codes(hand)
    assert str(final.get("current_street") or "") == "river"
    assert bool(final.get("bet_open")) is True
    assert int(final.get("current_highest_bet") or 0) == 1200
    assert str(final.get("last_aggressor") or "") == "B"
    assert "B" in set(final.get("players_all_in") or [])
    assert bool(final.get("all_in_seen_on_street")) is True
    assert bool(final.get("pending_all_in_resolution")) is True


def test_rules_layer_flags_turn_before_flop_street_jump() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r300"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_turn", street="turn"),
        _event(5, "collected_main_pot", actor="A", amount=150, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    impossible = _impossible_codes(hand)
    forensic = _forensic_codes(hand)
    assert "street_turn_before_street_flop" in impossible
    assert "unexpected_street_jump" in forensic


def test_rules_layer_flags_uncalled_without_aggression() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="r400"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="C", amount=100),
        _event(5, "checks", actor="B"),
        _event(6, "street_flop", street="flop"),
        _event(7, "checks", actor="A", street="flop"),
        _event(8, "checks", actor="B", street="flop"),
        _event(9, "checks", actor="C", street="flop"),
        _event(10, "uncalled_bet_returned", actor="A", amount=50, street="flop"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    assert "uncalled_bet_returned_without_uncovered_aggression" in _impossible_codes(hand)


def test_rules_layer_flags_action_after_winner_close() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="r500"),
        _event(2, "posts_small_blind", actor="B", amount=50),
        _event(3, "posts_big_blind", actor="C", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "folds", actor="B"),
        _event(6, "folds", actor="C"),
        _event(7, "uncalled_bet_returned", actor="A", amount=200),
        _event(8, "collected_main_pot", actor="A", amount=450, street="showdown"),
        _event(9, "shows_hand", actor="A", street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    assert "action_after_hand_closed" in _impossible_codes(hand)
    assert "action_after_closed_hand" in _forensic_codes(hand)


def test_rules_layer_flags_check_after_hand_close() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "street": "showdown",
                    "source": {"event_index": 1},
                },
            },
            {
                "section": "river_action",
                "event": {
                    "event_type": "checks",
                    "actor": "B",
                    "street": "river",
                    "source": {"event_index": 2},
                },
            },
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "action_after_hand_closed" in impossible_codes
    assert "action_after_closed_hand" in forensic_codes


def test_rules_layer_flags_call_after_hand_close() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "street": "showdown",
                    "source": {"event_index": 1},
                },
            },
            {
                "section": "river_action",
                "event": {
                    "event_type": "calls",
                    "actor": "B",
                    "amount": 100,
                    "street": "river",
                    "source": {"event_index": 2},
                },
            },
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "action_after_hand_closed" in impossible_codes
    assert "action_after_closed_hand" in forensic_codes


def test_rules_layer_flags_bet_after_hand_close() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "street": "showdown",
                    "source": {"event_index": 1},
                },
            },
            {
                "section": "river_action",
                "event": {
                    "event_type": "bets",
                    "actor": "B",
                    "amount": 100,
                    "street": "river",
                    "source": {"event_index": 2},
                },
            },
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "action_after_hand_closed" in impossible_codes
    assert "action_after_closed_hand" in forensic_codes


def test_rules_layer_flags_raise_to_after_hand_close() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "street": "showdown",
                    "source": {"event_index": 1},
                },
            },
            {
                "section": "river_action",
                "event": {
                    "event_type": "raises_to",
                    "actor": "B",
                    "amount": 300,
                    "street": "river",
                    "source": {"event_index": 2},
                },
            },
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "action_after_hand_closed" in impossible_codes
    assert "action_after_closed_hand" in forensic_codes


def test_rules_layer_flags_all_in_after_hand_close() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "street": "showdown",
                    "source": {"event_index": 1},
                },
            },
            {
                "section": "river_action",
                "event": {
                    "event_type": "is_all_in",
                    "actor": "B",
                    "amount": 300,
                    "street": "river",
                    "source": {"event_index": 2},
                },
            },
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "action_after_hand_closed" in impossible_codes
    assert "action_after_closed_hand" in forensic_codes


def test_rules_layer_flags_impossible_all_in_path_as_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r219ai_impossible"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "is_all_in", actor="A", street="flop"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    assert "all_in_without_amount_on_postflop" in _impossible_codes(hand)
    assert "all_in_without_amount_on_postflop" in _forensic_codes(hand)


def test_rules_layer_flags_street_marker_after_close() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r600"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "collected_main_pot", actor="A", amount=150, street="showdown"),
        _event(6, "street_turn", street="turn"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    assert "street_marker_after_hand_close" in _impossible_codes(hand)
    assert "tail_or_replay_marker_after_hand_close" in _forensic_codes(hand)


def test_after_close_replay_chain_near_next_hand_boundary_is_suppressed() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    events = [
        _event(1, "hand_start", hand_id="r605"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "collected_main_pot", actor="A", amount=150, street="showdown"),
        _event(7, "street_turn", street="turn"),
        _event(8, "street_turn", street="turn"),
        _event(9, "posts_ante", actor="C", amount=60),
        _event(10, "posts_ante", actor="D", amount=60),
    ]

    result = assembler.assemble(
        events,
        seat_map=seat_map,
        starting_stacks={"A": 1000, "B": 1000, "C": 1000, "D": 1000},
    )
    hand = result["hands"][0]

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 2
    assert all(str(row.get("code") or "") == "street_marker_after_hand_close" for row in replay_rows)
    assert (hand.get("lifecycle") or {}).get("closed_by") == "closed_by_next_ante_cycle"

    impossible_codes = _impossible_codes(hand)
    forensic_codes = _forensic_codes(hand)
    assert "street_marker_after_hand_close" not in impossible_codes
    assert "tail_or_replay_marker_after_hand_close" not in forensic_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in impossible_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in forensic_codes


def test_rules_layer_flags_multiple_conflicting_street_transitions() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r700"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_turn", street="turn"),
        _event(5, "street_river", street="river"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    assert "multiple_conflicting_street_transitions_in_one_hand" in _impossible_codes(hand)
    assert "multiple_conflicting_street_transitions_in_one_hand" in _forensic_codes(hand)
    assert "unexpected_street_jump" in _forensic_codes(hand)
    assert "street_turn_before_street_flop" in _impossible_codes(hand)
    assert "street_river_before_street_turn" in _impossible_codes(hand)


def test_replay_tail_duplicate_street_marker_does_not_raise_false_conflict() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {"section": "street", "event": {"event_type": "street_flop", "street": "flop", "source": {"event_index": 1, "line_hash": "m1"}}},
            {"section": "street", "event": {"event_type": "street_flop", "street": "flop", "source": {"event_index": 2, "line_hash": "m1"}}},
        ],
    }
    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    impossible_codes = {str(row.get("code") or "") for row in list(dict(rules.get("transitions") or {}).get("impossible_observed") or [])}
    assert "duplicate_street_marker_on_same_street" not in forensic_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in forensic_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in impossible_codes


def test_alias_drift_of_confirmed_street_marker_does_not_raise_false_conflict() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {"section": "street", "event": {"event_type": "street_flop", "street": "flop", "source": {"event_index": 10, "line_hash": "flop_a"}}},
            {"section": "street", "event": {"event_type": "street_flop", "street": "flop", "source": {"event_index": 11, "line_hash": "flop_b"}}},
        ],
    }
    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    assert "duplicate_street_marker_alias_drift_same_street" not in forensic_codes
    assert "duplicate_street_marker_on_same_street" not in forensic_codes


def test_real_new_street_transition_still_remains_valid() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="r710"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="A", amount=50),
        _event(5, "checks", actor="B"),
        _event(6, "street_flop", street="flop"),
        _event(7, "checks", actor="A", street="flop"),
        _event(8, "checks", actor="B", street="flop"),
        _event(9, "street_turn", street="turn"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    assert "street_turn_before_street_flop" not in _impossible_codes(hand)
    assert "multiple_conflicting_street_transitions_in_one_hand" not in _forensic_codes(hand)


def test_implicit100_like_replay_duplicate_marker_no_longer_escalates_false_conflict() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "forced",
                "event": {
                    "event_type": "posts_small_blind",
                    "actor": "A",
                    "amount": 50,
                    "street": "preflop",
                    "source": {"event_index": 1, "line_hash": "sb_1"},
                },
            },
            {
                "section": "forced",
                "event": {
                    "event_type": "posts_big_blind",
                    "actor": "B",
                    "amount": 100,
                    "street": "preflop",
                    "source": {"event_index": 2, "line_hash": "bb_2"},
                },
            },
            {
                "section": "preflop_action",
                "event": {
                    "event_type": "calls",
                    "actor": "A",
                    "amount": 100,
                    "street": "preflop",
                    "source": {"event_index": 3, "line_hash": "c_3"},
                },
            },
            {
                "section": "street",
                "event": {
                    "event_type": "street_flop",
                    "street": "flop",
                    "source": {"event_index": 4, "line_hash": "flop_primary"},
                },
            },
            {
                "section": "flop_action",
                "event": {
                    "event_type": "checks",
                    "actor": "A",
                    "street": "flop",
                    "source": {"event_index": 5, "line_hash": "chk_5"},
                },
            },
            {
                "section": "flop_action",
                "event": {
                    "event_type": "checks",
                    "actor": "B",
                    "street": "flop",
                    "source": {"event_index": 6, "line_hash": "chk_6"},
                },
            },
        ],
        "street_marker_replays": [
            {
                "code": "duplicate_street_marker_on_current_street",
                "current_street": "flop",
                "target_street": "flop",
                "alias_drift_suspected": True,
                "event": {
                    "event_type": "street_flop",
                    "street": "flop",
                    "source": {"event_index": 7, "line_hash": "flop_alias"},
                },
            }
        ],
    }
    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    suspicious_codes = {str(row.get("code") or "") for row in list(dict(rules.get("transitions") or {}).get("suspicious_observed") or [])}
    impossible_codes = {str(row.get("code") or "") for row in list(dict(rules.get("transitions") or {}).get("impossible_observed") or [])}

    assert "duplicate_street_marker_on_same_street" not in forensic_codes
    assert "duplicate_street_marker_alias_drift_same_street" not in forensic_codes
    assert "duplicate_street_marker_on_current_street" not in suspicious_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in forensic_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in impossible_codes


def test_real_flop_to_turn_progression_remains_valid_with_duplicate_marker_noise() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "forced",
                "event": {
                    "event_type": "posts_small_blind",
                    "actor": "A",
                    "amount": 50,
                    "street": "preflop",
                    "source": {"event_index": 1, "line_hash": "sb_1"},
                },
            },
            {
                "section": "forced",
                "event": {
                    "event_type": "posts_big_blind",
                    "actor": "B",
                    "amount": 100,
                    "street": "preflop",
                    "source": {"event_index": 2, "line_hash": "bb_2"},
                },
            },
            {
                "section": "preflop_action",
                "event": {
                    "event_type": "calls",
                    "actor": "A",
                    "amount": 100,
                    "street": "preflop",
                    "source": {"event_index": 3, "line_hash": "c_3"},
                },
            },
            {
                "section": "street",
                "event": {
                    "event_type": "street_flop",
                    "street": "flop",
                    "source": {"event_index": 4, "line_hash": "flop_primary"},
                },
            },
            {
                "section": "flop_action",
                "event": {
                    "event_type": "checks",
                    "actor": "A",
                    "street": "flop",
                    "source": {"event_index": 5, "line_hash": "chk_5"},
                },
            },
            {
                "section": "flop_action",
                "event": {
                    "event_type": "checks",
                    "actor": "B",
                    "street": "flop",
                    "source": {"event_index": 6, "line_hash": "chk_6"},
                },
            },
            {
                "section": "street",
                "event": {
                    "event_type": "street_turn",
                    "street": "turn",
                    "source": {"event_index": 8, "line_hash": "turn_primary"},
                },
            },
        ],
        "street_marker_replays": [
            {
                "code": "duplicate_street_marker_on_current_street",
                "current_street": "flop",
                "target_street": "flop",
                "alias_drift_suspected": True,
                "event": {
                    "event_type": "street_flop",
                    "street": "flop",
                    "source": {"event_index": 7, "line_hash": "flop_alias"},
                },
            }
        ],
    }
    rules = validator.analyze_hand(hand)
    impossible_codes = {str(row.get("code") or "") for row in list(dict(rules.get("transitions") or {}).get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "street_turn_before_street_flop" not in impossible_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in impossible_codes
    assert "multiple_conflicting_street_transitions_in_one_hand" not in forensic_codes
    assert str((rules.get("final_state") or {}).get("current_street") or "") == "turn"


def test_winner_resolution_path_aggression_folds_uncalled_winner_close_is_clean() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="wr100"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "raises_to", actor="C", amount=300),
        _event(5, "folds", actor="A"),
        _event(6, "folds", actor="B"),
        _event(7, "uncalled_bet_returned", actor="C", amount=200),
        _event(8, "collected_main_pot", actor="C", amount=450, street="showdown"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000, "C": 2000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "uncalled_bet_returned_without_uncovered_aggression" not in _impossible_codes(hand)
    assert bool(final.get("winner_resolution_seen")) is True
    assert bool(final.get("main_pot_awarded")) is True
    assert bool(final.get("hand_is_closed")) is True
    assert bool(final.get("pending_winner_resolution")) is False


def test_river_check_check_then_winner_is_valid_showdown_like_finish() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr110"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "checks", actor="A", street="flop"),
        _event(6, "checks", actor="B", street="flop"),
        _event(7, "street_turn", street="turn"),
        _event(8, "checks", actor="A", street="turn"),
        _event(9, "checks", actor="B", street="turn"),
        _event(10, "street_river", street="river"),
        _event(11, "checks", actor="A", street="river"),
        _event(12, "checks", actor="B", street="river"),
        _event(13, "collected_main_pot", actor="A", amount=200, street="showdown"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "wins_main_pot_before_reasonable_betting_conflict_resolution" not in _impossible_codes(hand)
    assert bool(final.get("showdown_reached")) is True
    assert bool(final.get("main_pot_awarded")) is True


def test_all_in_branch_then_winner_resolution_is_valid_safe_close() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr120"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "is_all_in", actor="A", amount=900, street="flop"),
        _event(6, "is_all_in", actor="B", amount=900, street="flop"),
        _event(7, "street_turn", street="turn"),
        _event(8, "street_river", street="river"),
        _event(9, "collected_main_pot", actor="A", amount=1900, street="showdown"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]
    final = _final_state(hand)

    assert "all_in_without_amount_on_postflop" not in _impossible_codes(hand)
    assert bool(final.get("winner_resolution_seen")) is True
    assert bool(final.get("main_pot_awarded")) is True
    assert bool(final.get("pending_all_in_resolution")) is False


def test_uncalled_without_aggression_is_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr130"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "checks", actor="A", street="flop"),
        _event(6, "checks", actor="B", street="flop"),
        _event(7, "uncalled_bet_returned", actor="A", amount=50, street="flop"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]

    assert "uncalled_bet_returned_without_uncovered_aggression" in _impossible_codes(hand)
    assert "uncalled_return_without_aggression_context" in _forensic_codes(hand)


def test_wins_main_pot_after_hand_close_is_flagged() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "lifecycle",
                "event": {
                    "event_type": "hand_closed",
                    "street": "hand_end",
                    "source": {"event_index": 1, "line_hash": "hc_1"},
                },
            },
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "amount": 150,
                    "street": "showdown",
                    "source": {"event_index": 2, "line_hash": "w_2"},
                },
            },
        ],
    }
    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "wins_main_pot_after_hand_closed" in impossible_codes
    assert "winner_after_hand_close" in forensic_codes


def test_replay_tail_aggression_near_hand_end_does_not_raise_false_pot_resolution_inconsistency() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr140"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "folds", actor="B"),
        _event(6, "raises_to", actor="A", amount=301),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]

    assert "pot_resolution_inconsistency" not in _forensic_codes(hand)
    assert "wins_main_pot_before_reasonable_betting_conflict_resolution" not in _suspicious_codes(hand)


def test_replay_tail_duplicate_bet_at_end_of_stream_does_not_raise_orphan_aggression() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr145"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "bets", actor="A", amount=201, street="flop"),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]

    assert (hand.get("lifecycle") or {}).get("closed_by") == "end_of_stream"
    assert "orphan_aggression_without_matching_resolution" not in _forensic_codes(hand)
    assert "orphan_aggression_without_matching_resolution" not in _suspicious_codes(hand)
    assert "bet_after_bet_already_open_on_street" in _forensic_codes(hand)


def test_real_new_tail_aggression_still_keeps_pot_resolution_conflict() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="wr150"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "folds", actor="B"),
        _event(6, "raises_to", actor="A", amount=600),
    ]
    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 2000, "B": 2000})
    hand = result["hands"][0]

    assert "pot_resolution_inconsistency" in _forensic_codes(hand)


def test_duplicate_winner_snapshot_is_deduped_without_extra_state_shift() -> None:
    validator = NlheMttRulesValidator()
    single = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "amount": 250,
                    "street": "showdown",
                    "source": {"event_index": 1, "line_hash": "dup_winner"},
                },
            }
        ],
    }
    duplicate = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "amount": 250,
                    "street": "showdown",
                    "source": {"event_index": 1, "line_hash": "dup_winner"},
                },
            },
            {
                "section": "winner",
                "event": {
                    "event_type": "collected_main_pot",
                    "actor": "A",
                    "amount": 250,
                    "street": "showdown",
                    "source": {"event_index": 2, "line_hash": "dup_winner"},
                },
            },
        ],
    }

    rules_single = validator.analyze_hand(single)
    rules_duplicate = validator.analyze_hand(duplicate)
    final_single = dict(rules_single.get("final_state") or {})
    final_duplicate = dict(rules_duplicate.get("final_state") or {})
    forensic_codes = {str(row.get("code") or "") for row in list(rules_duplicate.get("forensic_flags") or [])}

    assert "duplicate_winner_event_snapshot" in forensic_codes
    assert final_single == final_duplicate


def test_unresolved_actor_action_without_reliable_roster_does_not_raise_actor_drift() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": [],
        "seat_map": {},
        "hh_like_canonical_order": [
            _hh_row(1, "posts_big_blind", actor_raw="raw_bb", actor_resolved=False, amount=100),
            _hh_row(2, "folds", actor_raw="raw_fold", actor_resolved=False),
        ],
    }

    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    assert "actor_drift" not in forensic_codes


def test_unresolved_action_conflicts_are_suppressed_without_reliable_actor_context() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": [],
        "seat_map": {},
        "hh_like_canonical_order": [
            _hh_row(1, "street_flop", street="flop"),
            _hh_row(2, "raises_to", street="flop", actor_raw="raw_a", actor_resolved=False, amount=400),
            _hh_row(3, "bets", street="flop", actor_raw="raw_a", actor_resolved=False, amount=200),
            _hh_row(4, "street_turn", street="turn"),
            _hh_row(5, "bets", street="turn", actor_raw="raw_a", actor_resolved=False, amount=300),
            _hh_row(6, "bets", street="turn", actor_raw="raw_a", actor_resolved=False, amount=300),
        ],
    }

    rules = validator.analyze_hand(hand)
    transitions = dict(rules.get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}

    assert "raise_to_without_open_bet" not in impossible_codes
    assert "bet_after_bet_already_open_on_street" not in impossible_codes
    assert "missing_response_to_raise_before_next_street" not in forensic_codes
    assert "pot_resolution_inconsistency" not in forensic_codes


def test_actor_drift_still_flagged_for_resolved_actor_outside_roster() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": ["A", "B"],
        "seat_map": {1: "A", 2: "B"},
        "hh_like_canonical_order": [
            _hh_row(1, "posts_small_blind", actor="A", amount=50),
            _hh_row(2, "posts_big_blind", actor="B", amount=100),
            _hh_row(3, "folds", actor="C"),
        ],
    }

    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    assert "actor_drift" in forensic_codes


def test_uncalled_return_in_weak_unresolved_context_does_not_force_pot_resolution_flag() -> None:
    validator = NlheMttRulesValidator()
    hand = {
        "active_players_at_hand_start": [],
        "seat_map": {},
        "hh_like_canonical_order": [
            _hh_row(1, "posts_big_blind", actor_raw="raw_bb", actor_resolved=False, amount=100),
            _hh_row(2, "raises_to", actor_raw="raw_a", actor_resolved=False, amount=300),
            _hh_row(3, "folds", actor_raw="raw_b", actor_resolved=False),
            _hh_row(4, "uncalled_bet_returned", actor_raw="raw_a", actor_resolved=False, amount=200),
        ],
    }

    rules = validator.analyze_hand(hand)
    forensic_codes = {str(row.get("code") or "") for row in list(rules.get("forensic_flags") or [])}
    assert "pot_resolution_inconsistency" not in forensic_codes

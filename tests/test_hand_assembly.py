from __future__ import annotations

from typing import Any, Dict, Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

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
        "line_hash": f"h{idx}_{event_type}_{actor or 'na'}_{amount if amount is not None else 'na'}",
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


def test_lifecycle_and_street_segmentation() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    starting_stacks = {"A": 1000, "B": 1000, "C": 1000, "D": 1000}
    events = [
        _event(1, "hand_start", hand_id="101"),
        _event(2, "posts_small_blind", actor="B", amount=50),
        _event(3, "posts_big_blind", actor="C", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="D", amount=100),
        _event(6, "raises_to", actor="A", amount=300),
        _event(7, "calls", actor="B", amount=250),
        _event(8, "calls", actor="C", amount=200),
        _event(9, "street_flop", street="flop"),
        _event(10, "checks", actor="B", street="flop"),
        _event(11, "bets", actor="C", amount=300, street="flop"),
        _event(12, "calls", actor="A", amount=300, street="flop"),
        _event(13, "street_turn", street="turn"),
        _event(14, "checks", actor="A", street="turn"),
        _event(15, "street_river", street="river"),
        _event(16, "bets", actor="A", amount=200, street="river"),
        _event(17, "folds", actor="C", street="river"),
        _event(18, "uncalled_bet_returned", actor="A", amount=200, street="river"),
        _event(19, "collected_main_pot", actor="A", amount=1700, street="showdown"),
        _event(20, "hand_start", hand_id="102"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks=starting_stacks)
    hands = result["hands"]

    assert len(hands) == 2
    first = hands[0]
    assert first["hand_id"] == "101"
    assert first["lifecycle"]["closed_by"] == "next_hand_start"
    assert len(first["flop_events"]) == 3
    assert len(first["turn_events"]) == 1
    assert len(first["river_events"]) == 2
    assert len(first["winner_events"]) == 1
    assert len(first["uncalled_bet_returned_events"]) == 1


def test_preflop_fold_inference_between_confirmed_actions() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    starting_stacks = {"A": 1000, "B": 1000, "C": 1000, "D": 1000}
    events = [
        _event(1, "hand_start", hand_id="200"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=100),
        _event(6, "raises_to", actor="A", amount=400),
        _event(7, "calls", actor="B", amount=300),
        _event(8, "calls", actor="C", amount=300),
        _event(9, "street_flop", street="flop"),
        _event(10, "collected_main_pot", actor="A", amount=1300, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks=starting_stacks)
    hand = result["hands"][0]
    preflop = hand["preflop_events"]

    inferred_folds = [ev for ev in preflop if ev.get("inferred") and ev.get("event_type") == "folds"]
    assert len(inferred_folds) == 1
    assert inferred_folds[0]["actor"] == "D"
    assert hand["preflop_inference"]["enabled"] is True
    assert hand["preflop_inference"]["inferred_folds"] == 1


def test_forced_bet_inference_and_stack_ledger_updates() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    starting_stacks = {"A": 1000, "B": 1000, "C": 1000}
    events = [
        _event(1, "hand_start", hand_id="300"),
        _event(2, "posts_big_blind", actor="C", amount=100),
        _event(3, "hole_cards_dealt"),
        _event(4, "calls", actor="A", amount=100),
        _event(5, "folds", actor="B"),
        _event(6, "checks", actor="C"),
        _event(7, "street_flop", street="flop"),
        _event(8, "collected_main_pot", actor="A", amount=200, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks=starting_stacks)
    hand = result["hands"][0]

    inferred_forced = [ev for ev in hand["forced_bets"] if ev.get("inferred")]
    assert any(ev.get("event_type") == "posts_small_blind" and ev.get("actor") == "B" for ev in inferred_forced)

    stacks = hand["stack_state"]["current_stacks"]
    assert stacks["A"] == 1100
    assert stacks["B"] == 950
    assert stacks["C"] == 900
    assert hand["confidence_flags"]["has_inferred_events"] is True


def test_close_by_next_hand_start() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="401"),
        _event(2, "posts_big_blind", actor="B", amount=100),
        _event(3, "hand_start", hand_id="402"),
        _event(4, "posts_big_blind", actor="A", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    assert len(result["hands"]) == 2
    first = result["hands"][0]

    assert first["lifecycle"]["closed_by"] == "next_hand_start"
    assert first["lifecycle"]["close_event_index"] == 2
    assert result["report"]["hand_assembly"]["hands_started_count"] == 2
    assert result["report"]["hand_assembly"]["hands_closed_count"] == 2


def test_close_by_end_of_stream() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="500"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    assert len(result["hands"]) == 1
    hand = result["hands"][0]

    assert hand["lifecycle"]["closed_by"] == "end_of_stream"
    assert hand["lifecycle"]["close_event_index"] is None
    assert hand["lifecycle"]["hand_closed"] is True


def test_ante_cycle_boundary_does_not_split_ante_only_stream() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "posts_ante", actor="B", amount=50),
        _event(3, "posts_ante", actor="C", amount=50),
        _event(4, "posts_ante", actor="A", amount=50),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    assert len(result["hands"]) == 1
    assert result["hands"][0]["lifecycle"]["closed_by"] == "end_of_stream"


def test_ante_cycle_boundary_still_splits_after_confirmed_progress() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "posts_ante", actor="B", amount=50),
        _event(3, "calls", actor="C", amount=50),
        _event(4, "posts_ante", actor="A", amount=50),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    assert len(result["hands"]) == 2
    assert result["hands"][0]["lifecycle"]["closed_by"] == "closed_by_next_ante_cycle"
    assert result["hands"][1]["lifecycle"]["closed_by"] == "end_of_stream"


def test_ante_cycle_boundary_overlap_noise_does_not_open_new_hand() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    noisy_overlap_ante = _event(4, "posts_ante", actor="D", amount=50)
    noisy_overlap_ante["_source_is_overlap"] = True
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "posts_ante", actor="B", amount=50),
        _event(3, "calls", actor="C", amount=50),
        noisy_overlap_ante,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    assert len(result["hands"]) == 1
    assert result["hands"][0]["lifecycle"]["closed_by"] == "end_of_stream"


def test_ante_cycle_boundary_overlap_burst_shortly_after_open_does_not_resplit() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F", 7: "G"}
    overlap_ante_a = _event(6, "posts_ante", actor="E", amount=50)
    overlap_ante_a["_source_is_overlap"] = True
    overlap_ante_b = _event(7, "posts_ante", actor="F", amount=50)
    overlap_ante_b["_source_is_overlap"] = True
    overlap_sb = _event(8, "posts_small_blind", actor="G", amount=100)
    overlap_sb["_source_is_overlap"] = True
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "calls", actor="B", amount=50),
        _event(3, "posts_ante", actor="C", amount=50),
        _event(4, "posts_ante", actor="D", amount=50),
        _event(5, "calls", actor="A", amount=50),
        overlap_ante_a,
        overlap_ante_b,
        overlap_sb,
        _event(9, "folds", actor="B"),
    ]

    result = assembler.assemble(
        events,
        seat_map=seat_map,
        starting_stacks={"A": 1000, "B": 1000, "C": 1000, "D": 1000, "E": 1000, "F": 1000, "G": 1000},
    )
    assert len(result["hands"]) == 1
    assert result["hands"][0]["lifecycle"]["closed_by"] == "end_of_stream"


def test_ante_set_repair_posts_ante_without_opening_signals_does_not_split() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    weak_ante_repair = _event(4, "posts_ante", actor="A", amount=50)
    weak_ante_repair["pattern_name"] = "posts_ante_from_ante_set"
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "posts_ante", actor="B", amount=50),
        _event(3, "calls", actor="C", amount=50),
        weak_ante_repair,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    assert len(result["hands"]) == 1
    assert result["hands"][0]["lifecycle"]["closed_by"] == "end_of_stream"


def test_ante_set_repair_weak_second_ante_signal_shortly_after_open_does_not_split() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    weak_repair = _event(3, "posts_ante", actor="C", amount=50)
    weak_repair["pattern_name"] = "posts_ante_from_ante_set"
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "calls", actor="B", amount=50),
        weak_repair,
        _event(4, "posts_ante", actor="D", amount=50),
        _event(5, "folds", actor="B"),
    ]

    result = assembler.assemble(
        events,
        seat_map=seat_map,
        starting_stacks={"A": 1000, "B": 1000, "C": 1000, "D": 1000},
    )
    assert len(result["hands"]) == 1
    assert result["hands"][0]["lifecycle"]["closed_by"] == "end_of_stream"


def test_forced_phase_ante_cycle_before_blinds_stays_in_current_hand() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="fp1"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_ante", actor="C", amount=60),
        _event(5, "posts_small_blind", actor="A", amount=250),
        _event(6, "posts_big_blind", actor="B", amount=500),
        _event(7, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]

    assert len(result["hands"]) == 1
    assert [str(ev.get("event_type") or "") for ev in list(hand.get("forced_bets") or [])] == [
        "posts_ante",
        "posts_ante",
        "posts_ante",
        "posts_small_blind",
        "posts_big_blind",
    ]
    assert list(hand.get("misplaced_forced_bet_tails") or []) == []


def test_late_ante_after_forced_phase_lock_not_committed_into_current_hand() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="fp2"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_ante", actor="C", amount=60),
        _event(5, "posts_small_blind", actor="A", amount=250),
        _event(6, "posts_big_blind", actor="B", amount=500),
        _event(7, "hole_cards_dealt"),
        _event(8, "posts_ante", actor="C", amount=60),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]
    codes = {str(row.get("code") or "") for row in list(hand.get("structural_violations") or [])}
    forced = list(hand.get("forced_bets") or [])

    ante_actors = [str(ev.get("actor") or "") for ev in forced if str(ev.get("event_type") or "") == "posts_ante"]
    assert ante_actors == ["A", "B", "C"]
    assert "post_blind_ante_violation" not in codes
    assert "forced_bet_sequence_violation" not in codes

    misplaced = list(hand.get("misplaced_forced_bet_tails") or [])
    assert len(misplaced) == 1
    assert str(misplaced[0].get("code") or "") == "misplaced_forced_bet_after_forced_phase_lock"
    assert str(((misplaced[0].get("event") or {}).get("event_type")) or "") == "posts_ante"


def test_valid_sb_bb_and_preflop_open_locks_forced_phase() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="fp3"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="A", amount=100),
        _event(5, "posts_big_blind", actor="C", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 3000, "B": 3000, "C": 3000})
    hand = result["hands"][0]

    forced = [(str(ev.get("event_type") or ""), str(ev.get("actor") or "")) for ev in list(hand.get("forced_bets") or [])]
    assert forced == [("posts_small_blind", "A"), ("posts_big_blind", "B")]
    misplaced = list(hand.get("misplaced_forced_bet_tails") or [])
    assert len(misplaced) == 1
    assert str(misplaced[0].get("code") or "") == "misplaced_forced_bet_after_forced_phase_lock"
    assert str(((misplaced[0].get("event") or {}).get("event_type")) or "") == "posts_big_blind"


def test_noisy_late_ante_becomes_next_hand_candidate_not_current_forced_event() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="fp4"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_small_blind", actor="A", amount=250),
        _event(5, "posts_big_blind", actor="B", amount=500),
        _event(6, "calls", actor="A", amount=500),
        _event(7, "posts_ante", actor="C", amount=60),
        _event(8, "posts_small_blind", actor="C", amount=250),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hands = list(result.get("hands") or [])

    assert len(hands) == 2
    first_forced_actors = [str(ev.get("actor") or "") for ev in list(hands[0].get("forced_bets") or [])]
    assert "C" not in first_forced_actors
    second_forced = list(hands[1].get("forced_bets") or [])
    second_ante_actors = [
        str(ev.get("actor") or "")
        for ev in second_forced
        if str(ev.get("event_type") or "").strip().lower() == "posts_ante"
    ]
    assert "C" in second_ante_actors


def test_real_hand_with_valid_forced_sequence_still_parses_correctly() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="fp5"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_small_blind", actor="A", amount=250),
        _event(5, "posts_big_blind", actor="B", amount=500),
        _event(6, "hole_cards_dealt"),
        _event(7, "calls", actor="A", amount=250),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]
    codes = {str(row.get("code") or "") for row in list(hand.get("structural_violations") or [])}

    assert len(list(hand.get("forced_bets") or [])) == 4
    preflop = list(hand.get("preflop_events") or [])
    assert any(str(ev.get("event_type") or "") == "calls" and str(ev.get("actor") or "") == "A" for ev in preflop)
    assert list(hand.get("misplaced_forced_bet_tails") or []) == []
    assert "post_blind_ante_violation" not in codes
    assert "forced_bet_sequence_violation" not in codes


def test_winner_and_uncalled_return_preserve_order() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="600"),
        _event(2, "posts_small_blind", actor="B", amount=50),
        _event(3, "posts_big_blind", actor="C", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "raises_to", actor="A", amount=300),
        _event(6, "folds", actor="B"),
        _event(7, "folds", actor="C"),
        _event(8, "uncalled_bet_returned", actor="A", amount=200),
        _event(9, "collected_main_pot", actor="A", amount=450, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    sections = [row.get("section") for row in hand["hh_like_canonical_order"]]

    assert "uncalled_bet_returned" in sections
    assert "winner" in sections
    assert sections.index("uncalled_bet_returned") < sections.index("winner")


def test_showdown_without_board_transition_noise() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="700"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=100),
        _event(6, "raises_to", actor="A", amount=300),
        _event(7, "calls", actor="B", amount=200),
        _event(8, "folds", actor="C"),
        _event(9, "shows_hand", actor="A", street="showdown"),
        _event(10, "collected_main_pot", actor="A", amount=800, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]

    assert hand["flop_marker"] is None
    assert hand["turn_marker"] is None
    assert hand["river_marker"] is None
    assert len(hand["showdown_events"]) == 1
    assert len(hand["winner_events"]) == 1
    assert all(t.get("to") == "preflop" for t in hand["lifecycle"]["street_transitions"])


def test_preflop_state_noise_disables_unsafe_inference() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    starting_stacks = {"A": 1000, "B": 1000, "C": 1000, "D": 1000}
    events = [
        _event(1, "hand_start", hand_id="800"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "player_left", actor="D"),
        _event(5, "player_back_in", actor="D"),
        _event(6, "hole_cards_dealt"),
        _event(7, "calls", actor="C", amount=100),
        _event(8, "raises_to", actor="A", amount=400),
        _event(9, "calls", actor="B", amount=300),
        _event(10, "calls", actor="C", amount=300),
        _event(11, "street_flop", street="flop"),
        _event(12, "collected_main_pot", actor="A", amount=1300, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks=starting_stacks)
    hand = result["hands"][0]
    disabled_reasons = set(hand["preflop_inference"]["disabled_reasons"] or [])
    inferred_folds = [ev for ev in hand["preflop_events"] if ev.get("event_type") == "folds" and ev.get("inferred")]

    assert hand["preflop_inference"]["enabled"] is False
    assert "preflop_player_state_noise" in disabled_reasons
    assert inferred_folds == []


def test_repeated_flop_marker_same_hand_does_not_create_second_transition() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m100"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_flop", street="flop"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "flop"]
    assert len(transitions) == 1
    assert str(hand["lifecycle"]["current_street"] or "") == "flop"

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert str(replay_rows[0].get("code") or "") == "duplicate_street_marker_on_current_street"

def test_repeated_turn_marker_same_hand_does_not_create_second_transition() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m110"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_turn", street="turn"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    turn_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "turn"]
    assert len(turn_transitions) == 1
    assert str(hand["lifecycle"]["current_street"] or "") == "turn"

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert str(replay_rows[0].get("code") or "") == "duplicate_street_marker_on_current_street"

def test_alias_drift_flop_marker_variant_same_hand_is_not_second_transition() -> None:
    assembler = HandAssembler()
    flop_a = _event(4, "street_flop", street="flop")
    flop_a["line_hash"] = "alias_flop_a"
    flop_a["normalized_line"] = "[14:35] @ Pasaaerca Onon (As Kd 7c)"

    flop_b = _event(5, "street_flop", street="flop")
    flop_b["line_hash"] = "alias_flop_b"
    flop_b["normalized_line"] = "[14:35] @ Pasgaerca Onon (As Kd 7c)"

    events = [
        _event(1, "hand_start", hand_id="m120"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        flop_a,
        flop_b,
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    flop_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "flop"]
    assert len(flop_transitions) == 1

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert bool(replay_rows[0].get("alias_drift_suspected")) is True

def test_valid_turn_to_river_transition_applies_once() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m130"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_river", street="river"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    river_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "river"]
    assert len(river_transitions) == 1
    assert str(hand["lifecycle"]["current_street"] or "") == "river"
    assert str((hand.get("river_marker") or {}).get("event_type") or "") == "street_river"
    assert list(hand.get("street_marker_replays") or []) == []


def test_river_without_turn_is_flagged_impossible_and_forensic() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m140"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_river", street="river"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    river_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "river"]
    assert len(river_transitions) == 0
    assert str(hand["lifecycle"]["current_street"] or "") == "flop"

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert str(replay_rows[0].get("code") or "") == "street_river_before_street_turn"

    transitions = dict((hand.get("rules_validation") or {}).get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list((hand.get("rules_validation") or {}).get("forensic_flags") or [])}
    assert "street_river_before_street_turn" in impossible_codes
    assert "unexpected_street_jump" in forensic_codes


def test_repeated_river_marker_same_hand_does_not_create_second_transition() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m150"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_river", street="river"),
        _event(7, "street_river", street="river"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    river_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "river"]
    assert len(river_transitions) == 1
    assert str(hand["lifecycle"]["current_street"] or "") == "river"

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert str(replay_rows[0].get("code") or "") == "duplicate_street_marker_on_current_street"

def test_alias_drift_river_marker_variant_same_hand_is_not_second_transition() -> None:
    assembler = HandAssembler()
    river_a = _event(6, "street_river", street="river")
    river_a["line_hash"] = "alias_river_a"
    river_a["normalized_line"] = "[14:34] @ Pasgaerca Pueep (As Kd 7c Jd 2h)"

    river_b = _event(7, "street_river", street="river")
    river_b["line_hash"] = "alias_river_b"
    river_b["normalized_line"] = "[14:34] @ Pasgaerca ривер (As Kd 7c Jd 2h)"

    events = [
        _event(1, "hand_start", hand_id="m160"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        river_a,
        river_b,
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    river_transitions = [row for row in list(hand["lifecycle"]["street_transitions"]) if str(row.get("to") or "") == "river"]
    assert len(river_transitions) == 1

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert bool(replay_rows[0].get("alias_drift_suspected")) is True

def test_river_marker_after_hand_close_is_flagged() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="m170"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "collected_main_pot", actor="A", amount=150, street="showdown"),
        _event(7, "street_river", street="river"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]

    replay_rows = list(hand.get("street_marker_replays") or [])
    assert len(replay_rows) == 1
    assert str(replay_rows[0].get("code") or "") == "street_marker_after_hand_close"
    assert str(hand["lifecycle"]["current_street"] or "") == "turn"

    transitions = dict((hand.get("rules_validation") or {}).get("transitions") or {})
    impossible_codes = {str(row.get("code") or "") for row in list(transitions.get("impossible_observed") or [])}
    forensic_codes = {str(row.get("code") or "") for row in list((hand.get("rules_validation") or {}).get("forensic_flags") or [])}
    assert "street_marker_after_hand_close" in impossible_codes
    assert "tail_or_replay_marker_after_hand_close" in forensic_codes


def test_preflop_only_hand_then_next_hand_flop_attaches_to_next_hand() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="chronology_preflop"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hand_start", hand_id="chronology_flop"),
        _event(5, "posts_small_blind", actor="A", amount=50),
        _event(6, "posts_big_blind", actor="B", amount=100),
        _event(7, "street_flop", street="flop"),
    ]

    hands = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
    )["hands"]

    assert hands[0].get("flop_marker") is None
    assert str((hands[1].get("flop_marker") or {}).get("event_type") or "") == "street_flop"


def test_preflop_all_in_shows_then_full_board_runout_is_valid() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="chronology_all_in_runout"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "is_all_in", actor="C", amount=1000),
        _event(5, "is_all_in", actor="A", amount=1000),
        _event(6, "is_all_in", actor="B", amount=1000),
        _event(7, "shows_hand", actor="A", street="showdown"),
        _event(8, "shows_hand", actor="B", street="showdown"),
        _event(9, "shows_hand", actor="C", street="showdown"),
        _event(10, "street_flop", street="flop"),
        _event(11, "street_turn", street="turn"),
        _event(12, "street_river", street="river"),
        _event(13, "collected_main_pot", actor="C", amount=3000, street="showdown"),
    ]

    hand = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 1000, "B": 1000, "C": 1000},
    )["hands"][0]

    transitions = [
        str(row.get("to") or "")
        for row in list(hand["lifecycle"]["street_transitions"])
        if str(row.get("to") or "") in {"flop", "turn", "river"}
    ]
    assert transitions == ["flop", "turn", "river"]
    assert list(hand.get("flop_events") or []) == []
    assert list(hand.get("turn_events") or []) == []
    assert list(hand.get("river_events") or []) == []
    assert list(hand.get("street_marker_replays") or []) == []


def test_previous_river_then_next_hand_flop_resets_hand_scoped_street() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="chronology_river"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "street_turn", street="turn"),
        _event(6, "street_river", street="river"),
        _event(7, "hand_start", hand_id="chronology_next_flop"),
        _event(8, "posts_small_blind", actor="A", amount=50),
        _event(9, "posts_big_blind", actor="B", amount=100),
        _event(10, "street_flop", street="flop"),
    ]

    hands = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
    )["hands"]

    assert str(hands[0]["lifecycle"].get("current_street") or "") == "river"
    assert str(hands[1]["lifecycle"].get("current_street") or "") == "flop"


def test_flop_only_hand_has_no_synthetic_turn_or_violation() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="chronology_flop_only"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "checks", actor="A", street="flop"),
    ]

    hand = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
    )["hands"][0]

    assert hand.get("turn_marker") is None
    assert str(hand["lifecycle"].get("current_street") or "") == "flop"
    assert list(hand.get("street_marker_replays") or []) == []


def test_early_showdown_carryover_is_suppressed_before_betting_progress() -> None:
    assembler = HandAssembler()
    carryover_show = _event(4, "shows_hand", actor="Z", street="showdown")
    carryover_show["normalized_line"] = "[11:37] pyka #2722210313 posts_ante 60"
    events = [
        _event(1, "hand_start", hand_id="tail100"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_small_blind", actor="B", amount=250),
        carryover_show,
        _event(5, "posts_big_blind", actor="C", amount=500),
        _event(6, "calls", actor="A", amount=500),
    ]

    result = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C", 4: "Z"},
        starting_stacks={"A": 5000, "B": 5000, "C": 5000, "Z": 5000},
    )
    hand = result["hands"][0]

    assert len(hand["showdown_events"]) == 0
    assert hand["lifecycle"]["showdown_or_result_seen"] is False
    assert all(str(ev.get("event_type") or "") != "shows_hand" for ev in hand.get("hh_like_canonical_order", []) if ev.get("event"))


def test_forced_bet_replay_after_flop_is_suppressed() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="tail110"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "posts_ante", actor="C", amount=50),
        _event(7, "posts_big_blind", actor="D", amount=100),
    ]

    result = assembler.assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C", 4: "D"},
        starting_stacks={"A": 3000, "B": 3000, "C": 3000, "D": 3000},
    )
    hand = result["hands"][0]

    assert len(hand["forced_bets"]) == 2
    assert len(hand["flop_events"]) == 1
    forced_actors = [str(ev.get("actor") or "") for ev in hand["forced_bets"]]
    assert forced_actors == ["A", "B"]


def test_multi_hand_sequence_five_hands_stays_explicit_and_closed() -> None:
    assembler = HandAssembler()
    events = []
    idx = 1
    for hand_no in range(1, 6):
        hand_id = f"mh{hand_no}"
        events.extend(
            [
                _event(idx, "hand_start", hand_id=hand_id),
                _event(idx + 1, "posts_small_blind", actor="A", amount=50),
                _event(idx + 2, "posts_big_blind", actor="B", amount=100),
                _event(idx + 3, "folds", actor="A"),
                _event(idx + 4, "collected_main_pot", actor="B", amount=150, street="showdown"),
            ]
        )
        idx += 5

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 2000, "B": 2000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 5
    assert all(not str(h.get("hand_id") or "").startswith("implicit_") for h in hands)
    assert all(bool((h.get("lifecycle") or {}).get("hand_closed")) for h in hands)


def test_stack_state_is_carried_across_hand_boundary() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="carry1"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "folds", actor="A"),
        _event(5, "collected_main_pot", actor="B", amount=150, street="showdown"),
        _event(6, "hand_start", hand_id="carry2"),
        _event(7, "posts_small_blind", actor="A", amount=50),
        _event(8, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 2
    assert hands[0]["stack_state"]["current_stacks"]["A"] == 950
    assert hands[0]["stack_state"]["current_stacks"]["B"] == 1050
    assert hands[1]["starting_stacks"]["A"] == 950
    assert hands[1]["starting_stacks"]["B"] == 1050


def test_occupied_seats_do_not_synthesize_unobserved_antes() -> None:
    players = [
        "damir6635",
        "veteran51",
        "igOSUMaxme",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]
    observed_actors = players[:5]
    events = [
        _event(index, "posts_ante", actor=actor, amount=300)
        for index, actor in enumerate(observed_actors, 1)
    ]
    events.extend(
        [
            _event(6, "posts_small_blind", actor="ibra05ru", amount=1_250),
            _event(7, "posts_big_blind", actor="linkinil", amount=2_500),
        ]
    )

    hand = HandAssembler().assemble(
        events,
        seat_map={index: actor for index, actor in enumerate(players, 1)},
        starting_stacks={actor: 100_000 for actor in players},
    )["hands"][0]

    antes = [
        event
        for event in hand["forced_bets"]
        if event.get("event_type") == "posts_ante"
    ]
    assert [event["actor"] for event in antes] == observed_actors
    assert len(antes) == 5
    assert not any(bool(event.get("inferred")) for event in antes)


def test_all_eight_observed_h2_antes_assemble_exactly_once() -> None:
    players = [
        "damir6635",
        "veteran51",
        "igOSUMaxme",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]
    events = [
        _event(index, "posts_ante", actor=actor, amount=300)
        for index, actor in enumerate(players, 1)
    ]
    events.extend(
        [
            _event(9, "posts_small_blind", actor="ibra05ru", amount=1_250),
            _event(10, "posts_big_blind", actor="linkinil", amount=2_500),
        ]
    )

    hand = HandAssembler().assemble(
        events,
        seat_map={index: actor for index, actor in enumerate(players, 1)},
        starting_stacks={actor: 100_000 for actor in players},
    )["hands"][0]

    assert [event["event_type"] for event in hand["forced_bets"]] == [
        *(["posts_ante"] * 8),
        "posts_small_blind",
        "posts_big_blind",
    ]
    assert sum(int(event.get("amount") or 0) for event in hand["forced_bets"]) == 6_150


def test_authoritative_h3_boundary_showdown_tail_does_not_suppress_opening() -> None:
    players = [
        "damir6635",
        "veteran51",
        "igOSUMaxme",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]
    events = [_event(1, "shows", actor="igOSUMaxme", street="showdown")]
    events.extend(
        _event(index, "posts_ante", actor=actor, amount=300)
        for index, actor in enumerate(players, 2)
    )
    events.extend(
        [
            _event(10, "posts_small_blind", actor="linkinil", amount=1_250),
            _event(11, "posts_big_blind", actor="bsstxt", amount=2_500),
            _event(12, "raises_to", actor="easybro", amount=7_500),
        ]
    )
    for row in events:
        row.update(
            {
                "_source_frame_index": 1560 if row["line_index"] <= 11 else 1880,
                "authoritative_epoch_id": "h3",
                "authoritative_epoch_start_frame": 1560,
                "authoritative_epoch_end_frame": 2720,
                "authoritative_epoch_partial": False,
            }
        )

    hand = HandAssembler().assemble(
        events,
        seat_map={index: actor for index, actor in enumerate(players, 1)},
        starting_stacks={actor: 200_000 for actor in players},
    )["hands"][0]

    assert hand["authoritative_epoch_id"] == "h3"
    assert hand["showdown_events"] == []
    assert [row["actor"] for row in hand["forced_bets"][:8]] == players
    assert [row["event_type"] for row in hand["forced_bets"]] == [
        *("posts_ante" for _ in players),
        "posts_small_blind",
        "posts_big_blind",
    ]
    assert sum(int(row.get("amount") or 0) for row in hand["forced_bets"]) == 6_150
    assert not any(bool(row.get("inferred")) for row in hand["forced_bets"])
    assert [
        (row["actor"], row["amount"])
        for row in hand["preflop_events"]
        if not bool(row.get("inferred"))
    ] == [
        ("easybro", 7_500)
    ]


def test_ante_is_not_part_of_raise_to_commitment_or_next_hand_carry() -> None:
    events = [
        _event(1, "hand_start", hand_id="h1"),
        _event(2, "posts_ante", actor="bsstxt", amount=300),
        _event(3, "posts_big_blind", actor="other", amount=2_500),
        _event(4, "raises_to", actor="bsstxt", amount=7_500),
        _event(5, "folds", actor="other"),
        _event(6, "uncalled_bet_returned", actor="bsstxt", amount=5_000),
        _event(7, "collected_main_pot", actor="bsstxt", amount=8_650, street="showdown"),
        _event(8, "hand_start", hand_id="h2"),
    ]

    hands = HandAssembler().assemble(
        events,
        seat_map={1: "bsstxt", 2: "other"},
        starting_stacks={"bsstxt": 70_034, "other": 100_000},
    )["hands"]

    assert hands[0]["stack_state"]["current_stacks"]["bsstxt"] == 75_884
    assert hands[1]["starting_stacks"]["bsstxt"] == 75_884


def test_qosumax_result_actor_resolves_to_decorated_frozen_nickname() -> None:
    payout = _event(2, "collected_main_pot", amount=39_166, street="showdown")
    payout["nick_raw"] = "qosumax"
    hand = HandAssembler().assemble(
        [_event(1, "posts_big_blind", actor="linkinil", amount=2_500), payout],
        seat_map={5: "igOSUMaxme", 7: "linkinil"},
        starting_stacks={"igOSUMaxme": 100_000, "linkinil": 100_000},
    )["hands"][0]

    assert hand["winner_events"][0]["actor"] == "igOSUMaxme"


def test_noise_classified_line_cannot_open_implicit_hand() -> None:
    assembler = HandAssembler()
    noisy_sb = _event(1, "posts_small_blind", actor="A", amount=50)
    noisy_sb["line_class"] = "system_noise"
    events = [
        noisy_sb,
        _event(2, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    orphans = list(result.get("orphan_events") or [])
    assert len(hands) == 1
    assert any(str(row.get("orphan_reason") or "") == "implicit_open_blocked_by_noise_or_system_line_class" for row in orphans)


def test_overlap_posts_ante_cannot_open_implicit_hand_without_active_hand() -> None:
    assembler = HandAssembler()
    overlap_ante = _event(1, "posts_ante", actor="A", amount=50)
    overlap_ante["_source_is_overlap"] = True
    events = [
        overlap_ante,
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    orphans = list(result.get("orphan_events") or [])
    assert len(hands) == 1
    assert any(str(row.get("orphan_reason") or "") == "implicit_open_blocked_overlap_replay_ante_cycle" for row in orphans)


def test_tail_event_without_active_hand_is_orphaned_not_implicit_hand() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "collected_main_pot", actor="A", amount=400, street="showdown"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    orphans = list(result.get("orphan_events") or [])
    assert len(hands) == 1
    assert any(str(row.get("orphan_reason") or "") == "orphan_tail_event_without_active_hand" for row in orphans)


def test_duplicate_hand_id_across_boundary_flagged_as_impossible_transition() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="dup10"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hand_start", hand_id="dup10"),
        _event(5, "posts_small_blind", actor="A", amount=50),
        _event(6, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 2

    second = hands[1]
    issues = list((second.get("transition_validation") or {}).get("issues") or [])
    codes = {str(row.get("code") or "") for row in issues}
    assert "duplicate_hand_id_across_transition" in codes
    assert bool((second.get("confidence_flags") or {}).get("unresolved_hand_transition")) is True


def test_pending_actions_from_previous_hand_are_flagged_on_next_open() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="pend1"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "hand_start", hand_id="pend2"),
        _event(6, "posts_small_blind", actor="A", amount=50),
        _event(7, "posts_big_blind", actor="B", amount=100),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 2
    second = hands[1]
    issues = list((second.get("transition_validation") or {}).get("issues") or [])
    codes = {str(row.get("code") or "") for row in issues}
    assert "pending_actions_carried_across_hand_boundary" in codes


def test_range_edge_filter_marks_leading_partial_until_first_confirmed_start_anchor() -> None:
    assembler = HandAssembler()
    leading_fold = _event(1, "folds", actor="A")
    leading_fold["timestamp"] = "11:00"
    leading_call = _event(2, "calls", actor="B", amount=100)
    leading_call["timestamp"] = "11:00"
    events = [
        leading_fold,
        leading_call,
        _event(3, "hand_start", hand_id="edge_anchor_h2"),
        _event(4, "posts_small_blind", actor="A", amount=50),
        _event(5, "posts_big_blind", actor="B", amount=100),
        _event(6, "folds", actor="A"),
        _event(7, "collected_main_pot", actor="B", amount=200, street="showdown"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 2

    first = hands[0]
    second = hands[1]
    assert bool(first.get("range_edge_leading_partial")) is True
    assert bool(first.get("excluded_from_primary_count")) is True
    assert str((first.get("range_edge_filter") or {}).get("range_edge_class") or "") == "leading_partial_fragment"
    assert bool(second.get("excluded_from_primary_count")) is False
    assert str((second.get("range_edge_filter") or {}).get("range_edge_class") or "") == "full_hand_inside_range"

    hand_assembly = dict((result.get("report") or {}).get("hand_assembly") or {})
    assert int(hand_assembly.get("raw_hands_count") or 0) == 2
    assert int(hand_assembly.get("primary_hands_count") or 0) == 1
    assert int(hand_assembly.get("leading_partial_fragments_excluded_count") or 0) == 1
    assert int(hand_assembly.get("trailing_partial_fragments_excluded_count") or 0) == 0


def test_range_edge_filter_marks_unresolved_end_of_stream_tail_as_trailing_partial() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="edge_tail_1"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "raises_to", actor="A", amount=300),
        _event(5, "folds", actor="B"),
    ]

    result = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    hands = list(result.get("hands") or [])
    assert len(hands) == 1
    hand = hands[0]

    assert bool(hand.get("range_edge_leading_partial")) is False
    assert bool(hand.get("range_edge_trailing_partial")) is True
    assert bool(hand.get("excluded_from_primary_count")) is True
    assert str((hand.get("range_edge_filter") or {}).get("range_edge_class") or "") == "trailing_partial_fragment"

    hand_assembly = dict((result.get("report") or {}).get("hand_assembly") or {})
    assert int(hand_assembly.get("raw_hands_count") or 0) == 1
    assert int(hand_assembly.get("primary_hands_count") or 0) == 0
    assert int(hand_assembly.get("leading_partial_fragments_excluded_count") or 0) == 0
    assert int(hand_assembly.get("trailing_partial_fragments_excluded_count") or 0) == 1

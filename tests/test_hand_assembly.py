from __future__ import annotations

from typing import Any, Dict, Optional
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline.hand_assembler import HandAssembler
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.rules.adapter import validate_authoritative_hand
from app.poker.shadow_validation.math_engine import ContinuousChipAccountingEngine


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


def test_stage5_final_short_post_ante_stack_reaches_all_consumers_once() -> None:
    epoch_id = "stage5-final-short-post-ante"
    events = [
        _event(1, "hand_start", hand_id=epoch_id),
        _event(2, "posts_ante", actor="A", amount=300),
        _event(3, "posts_ante", actor="B", amount=300),
        _event(4, "posts_ante", actor="C", amount=300),
        _event(5, "posts_small_blind", actor="B", amount=100),
        _event(6, "posts_big_blind", actor="C", amount=200),
        _event(7, "hole_cards_dealt"),
    ]
    for event in events:
        event.update(
            {
                "authoritative_epoch_id": epoch_id,
                "authoritative_epoch_start_frame": 100,
                "_source_frame_index": 120,
            }
        )

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 100, "B": 1_700, "C": 3_700},
        epoch_production_values={
            epoch_id: {
                "roster": {1: "A", 2: "B", 3: "C"},
                "initial_stacks": {1: 100, 2: 1_700, 3: 3_700},
                "provenance": {
                    1: {"effective": {"stack_source": "OPENAI_HIGH_CONFIDENCE"}},
                    2: {"effective": {"stack_source": "OPENAI_HIGH_CONFIDENCE"}},
                    3: {"effective": {"stack_source": "OPENAI_HIGH_CONFIDENCE"}},
                },
                "ante_roi_evidence": {
                    "status": "VISIBLE",
                    "visible": True,
                    "displayed_value": 900,
                    "source_frame_index": 120,
                    "snapshot_frame_index": 120,
                },
            }
        },
    )["hands"][0]

    canonical = hand["canonical_hand_start_state"]
    primary = hand["primary_betting_report"]
    ledger = project_primary_ledger_events(hand)
    math = ContinuousChipAccountingEngine().analyze_hand(hand, completed=False)
    rules = validate_authoritative_hand(hand)
    fingerprint = canonical["fingerprint"]

    assert hand["starting_stack_normalization"]["seats"][1]["math_seed"] == 400
    assert canonical["starting_stacks_pre_forced"]["A"] == 400
    assert canonical["available_stacks_post_forced"]["A"] == 100
    assert {
        primary["canonical_start_state_fingerprint"],
        ledger["canonical_start_state_fingerprint"],
        math["canonical_start_state_fingerprint"],
        rules["adapter"]["canonical_start_state_fingerprint"],
    } == {fingerprint}
    assert primary["primary_start_state"]["starting_stacks_pre_forced"]["A"] == 400
    assert math["math_start_state"]["starting_stacks_pre_forced"]["A"] == 400
    assert rules["adapter"]["rules_start_state"]["starting_stacks_pre_forced"]["A"] == 400
    assert primary["betting_round_start_state"]["state_after_forced_bets"]["players"][
        "A"
    ]["stack_remaining"] == 100
    assert math["players"]["A"]["predicted_ending_stack"] == 100
    assert rules["final_shadow_state"]["players"]["A"]["remaining_stack"] == 100
    assert sum(
        row["event_type"] == "posts_ante" and row["actor"] == "A"
        for row in ledger["ledger_forced_bets"]
    ) == 1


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


def test_unknown_blind_ratio_does_not_invent_small_blind_and_updates_known_ledger() -> None:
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

    assert not any(
        ev.get("event_type") == "posts_small_blind"
        for ev in hand["forced_bets"]
    )

    stacks = hand["stack_state"]["current_stacks"]
    assert stacks["A"] == 1100
    assert stacks["B"] == 1000
    assert stacks["C"] == 900
    assert hand["canonical_hand_start_state"]["small_blind"]["amount"] is None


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


def test_unique_single_glyph_tail_actor_resolves_within_frozen_roster() -> None:
    payout = _event(3, "collected_main_pot", amount=980, street="showdown")
    payout["nick_raw"] = "filny"
    payout["parse_confidence"] = 0.62
    hand = HandAssembler().assemble(
        [
            _event(1, "posts_small_blind", actor="other", amount=50),
            _event(2, "posts_big_blind", actor="filnv", amount=100),
            payout,
        ],
        seat_map={1: "filnv", 2: "other", 3: "third_player"},
        starting_stacks={
            "filnv": 1_000,
            "other": 1_000,
            "third_player": 1_000,
        },
    )["hands"][0]

    assert hand["winner_events"][0]["actor"] == "filnv"
    assert hand["winner_events"][0]["actor_resolution_mode"] == "direct_or_fuzzy"


def test_ambiguous_single_glyph_tail_actor_remains_unresolved() -> None:
    payout = _event(3, "collected_main_pot", amount=300, street="showdown")
    payout["nick_raw"] = "abcde"
    payout["parse_confidence"] = 0.62
    hand = HandAssembler().assemble(
        [
            _event(1, "posts_small_blind", actor="abcdf", amount=50),
            _event(2, "posts_big_blind", actor="abcdg", amount=100),
            payout,
        ],
        seat_map={1: "abcdf", 2: "abcdg", 3: "other"},
        starting_stacks={"abcdf": 1_000, "abcdg": 1_000, "other": 1_000},
    )["hands"][0]

    assert hand["winner_events"][0]["actor"] is None
    assert hand["winner_events"][0]["actor_exclusion_status"] == "unresolved_ambiguous"


def _trusted_blind_event(
    idx: int, event_type: str, *, actor: str, amount: int
) -> Dict[str, Any]:
    event = _event(idx, event_type, actor=actor, amount=amount)
    event.update(
        {
            "raw_line": f"{actor} {event_type} {amount}",
            "parse_confidence": 0.99,
            "_merge_frame_pos": idx,
        }
    )
    return event


def _stage5_2_anchor_stream(*, sb_post_observed: bool) -> Dict[str, Any]:
    anchor = {
        "street": "preflop",
        "street_confidence": 0.99,
        "sb_seat": 1,
        "sb_confidence": 0.99,
        "bb_seat": 2,
        "bb_confidence": 0.99,
        "bet_amount_by_seat": ({1: 500} if sb_post_observed else {}),
        "active_seat_signals": {1: True, 2: True, 3: True},
    }
    return {
        "config": {"loaded": True, "has_required_minimum": True},
        "by_merge_frame_pos": {
            1: dict(anchor),
            2: dict(anchor),
            3: dict(anchor),
            4: dict(anchor),
        },
    }


def test_stage5_2_05_blind_level_and_sb_seat_do_not_create_sb_post() -> None:
    hand_start = _event(1, "hand_start", hand_id="stage5-2-level-only")
    hand_start["_merge_frame_pos"] = 1
    level = _event(2, "blinds_set")
    level.update(
        {"blind_small": 500, "blind_big": 1000, "_merge_frame_pos": 2}
    )
    bb = _trusted_blind_event(
        3, "posts_big_blind", actor="B", amount=1000
    )
    dealt = _event(4, "hole_cards_dealt")
    dealt["_merge_frame_pos"] = 4

    hand = HandAssembler().assemble(
        [hand_start, level, bb, dealt],
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
        table_anchor_stream=_stage5_2_anchor_stream(sb_post_observed=False),
    )["hands"][0]

    assert hand["blinds"] == {"small_blind": 500, "big_blind": 1000}
    assert [row["event_type"] for row in hand["forced_bets"]] == [
        "posts_big_blind"
    ]
    assert not any(
        row.get("inferred_reason")
        == "missing_sb_event_filled_from_anchor_and_blind_level"
        for row in hand["forced_bets"]
    )
    canonical = hand["canonical_hand_start_state"]
    assert canonical["small_blind"]["amount"] == 500
    assert canonical["small_blind"]["posted"] is False
    assert canonical["small_blind"]["posting_state"] == "UNRESOLVED"
    assert canonical["small_blind"]["forced_contribution"] is None
    assert hand["dead_small_blind_evidence"]["status"] == "UNRESOLVED"
    assert any(
        row.get("code") == "forced_bet_sequence_violation"
        for row in hand["structural_violations"]
    )
    assert hand["stack_state"]["current_stacks"]["A"] == 10000
    assert hand["stack_state"]["current_stacks"]["B"] == 9000


def test_stage5_2_06_independent_table_posting_evidence_may_recover_sb() -> None:
    hand_start = _event(1, "hand_start", hand_id="stage5-2-missing-chat")
    hand_start["_merge_frame_pos"] = 1
    level = _event(2, "blinds_set")
    level.update(
        {"blind_small": 500, "blind_big": 1000, "_merge_frame_pos": 2}
    )
    bb = _trusted_blind_event(
        3, "posts_big_blind", actor="B", amount=1000
    )
    dealt = _event(4, "hole_cards_dealt")
    dealt["_merge_frame_pos"] = 4

    hand = HandAssembler().assemble(
        [hand_start, level, bb, dealt],
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
        table_anchor_stream=_stage5_2_anchor_stream(sb_post_observed=True),
    )["hands"][0]

    forced = list(hand["forced_bets"])
    assert [row["event_type"] for row in forced] == [
        "posts_small_blind",
        "posts_big_blind",
    ]
    recovered = forced[0]
    assert recovered["inferred"] is True
    assert recovered["inferred_reason"] == (
        "missing_blind_chat_event_derived_from_independent_table_posting_evidence"
    )
    assert recovered["independent_evidence"] is True
    assert recovered["blind_evidence"]["trusted"] is True
    assert hand["stack_state"]["current_stacks"]["A"] == 9500
    assert hand["stack_state"]["current_stacks"]["B"] == 9000
    canonical = hand["canonical_hand_start_state"]
    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["forced_contribution"] == 500


def test_stage5_2_07_previous_bb_elimination_proves_dead_sb_and_opens_preflop() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-2-before-bust"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_left", actor="B"),
        _event(5, "hand_start", hand_id="stage5-2-dead-sb"),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=1000
        ),
        _event(7, "hole_cards_dealt"),
        _event(8, "calls", actor="A", amount=1000),
    ]

    hands = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"]
    hand = hands[1]

    assert [row["event_type"] for row in hand["forced_bets"]] == [
        "posts_big_blind"
    ]
    assert hand["dead_small_blind_evidence"]["status"] == "SUPPORTED"
    assert hand["dead_small_blind_evidence"]["nominal_small_blind_seat"] == 2
    canonical = hand["canonical_hand_start_state"]
    assert canonical["small_blind"]["amount"] == 500
    assert canonical["small_blind"]["posted"] is False
    assert canonical["small_blind"]["seat"] == 2
    assert canonical["big_blind"]["amount"] == 1000
    assert canonical["big_blind"]["posted"] is True
    assert any(
        row.get("event_type") == "calls" and row.get("actor") == "A"
        for row in hand["preflop_events"]
    )
    assert "sb_seat_unknown" not in set(
        hand["preflop_inference"].get("disabled_reasons") or []
    )
    assert not any(
        row.get("code") == "forced_bet_sequence_violation"
        for row in hand["structural_violations"]
    )
    assert hand["stack_state"]["current_stacks"]["B"] == 9000
    assert hand["stack_state"]["current_stacks"]["C"] == 9000


def test_stage5_2_08_trusted_sb_level_derives_bb_level_without_posts() -> None:
    hand_start = _event(1, "hand_start", hand_id="stage5-2-sb-level")
    level = _event(2, "blinds_set")
    level.update(
        {
            "blind_small": 500,
            "raw_line": "Tournament blinds: small blind 500",
            "parse_confidence": 0.99,
        }
    )

    hand = HandAssembler().assemble(
        [hand_start, level, _event(3, "hole_cards_dealt")],
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][0]

    assert hand["blinds"] == {"small_blind": 500, "big_blind": 1000}
    assert hand["forced_bets"] == []
    canonical = hand["canonical_hand_start_state"]
    assert canonical["small_blind"]["amount"] == 500
    assert canonical["small_blind"]["posted"] is False
    assert canonical["big_blind"]["amount"] == 1000
    assert canonical["big_blind"]["posted"] is False


def _stage5_3_level_event(idx: int, *, small: int, big: int) -> Dict[str, Any]:
    event = _event(idx, "blinds_set")
    event.update(
        {
            "blind_small": int(small),
            "blind_big": int(big),
            "raw_line": f"Tournament blinds {small}/{big}",
            "parse_confidence": 0.99,
            "blind_level_trusted": True,
            "independent_evidence": True,
        }
    )
    return event


def _stage5_final_single_level_event(
    idx: int,
    *,
    small: Optional[int] = None,
    big: Optional[int] = None,
) -> Dict[str, Any]:
    event = _event(idx, "blinds_set")
    event.update(
        {
            "raw_line": f"Tournament blind level {small or ''}/{big or ''}",
            "parse_confidence": 0.99,
            "blind_level_trusted": True,
            "independent_evidence": True,
        }
    )
    if small is not None:
        event["blind_small"] = int(small)
    if big is not None:
        event["blind_big"] = int(big)
    return event


def test_stage5_3_01_short_bb_keeps_full_level_and_actual_contribution() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-short-bb"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(
            3, "posts_small_blind", actor="B", amount=500
        ),
        _trusted_blind_event(
            4, "posts_big_blind", actor="C", amount=800
        ),
        _event(5, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 800},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]
    big_blind = canonical["big_blind"]

    assert big_blind["level_amount"] == 1000
    assert big_blind["actual_post_amount"] == 800
    assert big_blind["forced_contribution"] == 800
    assert canonical["starting_stacks_pre_forced"]["C"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0
    forced_bb = next(
        row
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_big_blind"
    )
    assert forced_bb["amount"] == 800
    assert not any(
        row["event_type"] == "posts_big_blind" and row["amount"] == 200
        for row in canonical["forced_bets"]
    )
    primary_start = hand["primary_betting_report"]["betting_round_start_state"]
    assert primary_start["state_after_forced_bets"]["current_target"] == 1000
    assert primary_start["state_after_forced_bets"]["last_full_raise_size"] == 1000
    assert primary_start["state_after_forced_bets"]["players"]["C"][
        "stack_remaining"
    ] == 0
    assert primary_start["state_after_forced_bets"]["players"]["C"][
        "all_in"
    ] is True


def test_stage5_3_02_short_sb_keeps_level_and_debits_only_stack() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-short-sb"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(
            3, "posts_small_blind", actor="B", amount=300
        ),
        _trusted_blind_event(
            4, "posts_big_blind", actor="C", amount=1000
        ),
        _event(5, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 300, "C": 10000},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 300
    assert canonical["small_blind"]["actual_post_amount"] == 300
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["starting_stacks_pre_forced"]["B"] == 300
    assert canonical["available_stacks_post_forced"]["B"] == 0
    assert sum(
        row["amount"]
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    ) == 300


def test_stage5_3_03_normal_blinds_keep_equal_levels_and_contributions() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-normal"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(
            3, "posts_small_blind", actor="B", amount=500
        ),
        _trusted_blind_event(
            4, "posts_big_blind", actor="C", amount=1000
        ),
        _event(5, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 1000


def test_stage5_3_04_sitout_occupant_is_not_dead_small_blind() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-before-sitout"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-3-sitout-sb"),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=1000
        ),
        _event(7, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]

    assert hand.get("dead_small_blind_evidence") is None
    assert canonical["small_blind"]["seat"] == 2
    assert canonical["small_blind"]["actor"] == "B"
    assert canonical["small_blind"]["posting_state"] == "CONFIRMED_AUTO_POST"
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["small_blind"]["provenance"] == (
        "MANDATORY_OCCUPIED_BLIND_AUTO_POST_DERIVED"
    )
    assert "B" in canonical["sitting_out_players"]
    assert canonical["seats"][2]["voluntary_responder"] is False
    assert [row["event_type"] for row in canonical["forced_bets"]] == [
        "posts_small_blind",
        "posts_big_blind"
    ]


def test_stage5_3_05_real_player_left_still_proves_dead_small_blind() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-before-left"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_left", actor="B"),
        _event(5, "hand_start", hand_id="stage5-3-dead-sb"),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=1000
        ),
        _event(7, "hole_cards_dealt"),
        _event(8, "calls", actor="A", amount=1000),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    evidence = hand["dead_small_blind_evidence"]
    canonical = hand["canonical_hand_start_state"]

    assert evidence["status"] == "SUPPORTED"
    assert evidence["vacancy_proof"] == (
        "previous_big_blind_occupant_explicitly_left"
    )
    assert canonical["small_blind"]["posting_state"] == (
        "CONFIRMED_NOT_POSTED_DEAD_SMALL_BLIND"
    )
    assert canonical["small_blind"]["forced_contribution"] == 0
    assert any(row["event_type"] == "calls" for row in hand["preflop_events"])


def test_stage5_3_06_sitout_with_observed_sb_is_retained_once() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-3-before-sitout-post"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-3-sitout-posts-sb"),
        _trusted_blind_event(
            6, "posts_small_blind", actor="B", amount=500
        ),
        _trusted_blind_event(
            7, "posts_big_blind", actor="C", amount=1000
        ),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    sb_rows = [
        row
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_small_blind" and row["actor"] == "B"
    ]

    assert len(sb_rows) == 1
    assert sb_rows[0]["amount"] == 500
    assert canonical["starting_stacks_pre_forced"]["B"] == 9000
    assert canonical["available_stacks_post_forced"]["B"] == 8500
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["seats"][2]["sitout"] is True
    assert canonical["seats"][2]["voluntary_responder"] is False


def test_stage5_5_assembler_short_sitout_small_blind_posts_remaining_stack() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-5-before-short-sitout"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-5-short-sitout-sb"),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=1000
        ),
        _event(7, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 1300, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_post = next(
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    )

    assert auto_post["actor"] == "B"
    assert auto_post["amount"] == 300
    assert auto_post["short_all_in"] is True
    assert auto_post["blind_level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 300
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["available_stacks_post_forced"]["B"] == 0


def test_stage5_5_assembler_unknown_sitout_stack_confirms_post_not_amount() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-5-before-unknown-sitout"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-5-unknown-sitout-sb"),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=1000
        ),
        _event(7, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_post = next(
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    )

    assert auto_post["actor"] == "B"
    assert auto_post["amount"] is None
    assert auto_post["known_pre_forced_stack"] is None
    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["posting_state"] == (
        "CONFIRMED_AUTO_POST_AMOUNT_UNRESOLVED"
    )
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["forced_contribution_by_player"]["B"] is None
    assert canonical["available_stacks_post_forced"]["B"] is None


def test_stage5_5_assembler_sitout_big_blind_uses_occupied_rotation() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-5-before-sitout-bb"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="C"),
        _event(5, "hand_start", hand_id="stage5-5-sitout-bb"),
        _trusted_blind_event(
            6, "posts_small_blind", actor="B", amount=500
        ),
        _event(7, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 800},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_post = next(
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    )

    assert auto_post["event_type"] == "posts_big_blind"
    assert auto_post["actor"] == "C"
    assert auto_post["amount"] == 800
    assert auto_post["short_all_in"] is True
    assert auto_post["blind_role_evidence"]["seat"] == 3
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0


def test_stage5_final_ante_then_short_sb_uses_immediate_pre_blind_stack() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-short-sb"),
        _stage5_final_single_level_event(2, big=1000),
        _trusted_blind_event(3, "posts_ante", actor="B", amount=300),
        _trusted_blind_event(
            4, "posts_small_blind", actor="B", amount=400
        ),
        _trusted_blind_event(
            5, "posts_big_blind", actor="C", amount=1000
        ),
        _event(6, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 700, "C": 10000},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]
    sb_event = next(
        row
        for row in hand["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    )
    sb_actual = next(
        row
        for row in hand["blind_resolution"]["actual_post_observations"]
        if row["kind"] == "small_blind"
    )

    assert sb_event["stack_before_action"] == 400
    assert sb_event["stack_after_action"] == 0
    assert sb_actual["metadata"]["full_level_post_proven"] is False
    assert hand["blinds"] == {"small_blind": 500, "big_blind": 1000}
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 400
    assert canonical["available_stacks_post_forced"]["B"] == 0
    assert sum(
        row["event_type"] == "posts_small_blind"
        for row in canonical["forced_bets"]
    ) == 1


def test_stage5_final_ante_then_short_bb_keeps_full_primary_target() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-short-bb"),
        _stage5_final_single_level_event(2, small=500),
        _trusted_blind_event(3, "posts_ante", actor="C", amount=300),
        _trusted_blind_event(
            4, "posts_small_blind", actor="B", amount=500
        ),
        _trusted_blind_event(
            5, "posts_big_blind", actor="C", amount=800
        ),
        _event(6, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 1100},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]
    bb_event = next(
        row
        for row in hand["forced_bets"]
        if row["event_type"] == "posts_big_blind"
    )
    primary = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert bb_event["stack_before_action"] == 800
    assert bb_event["stack_after_action"] == 0
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0
    assert primary["current_target"] == 1000
    assert primary["last_full_raise_size"] == 1000


def test_stage5_final_sitout_ante_then_short_sb_auto_posts_once() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-prior-sitout-sb"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-final-sitout-sb"),
        _trusted_blind_event(6, "posts_ante", actor="B", amount=300),
        _trusted_blind_event(
            7, "posts_big_blind", actor="C", amount=1000
        ),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 1700, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_posts = [
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    ]

    assert len(auto_posts) == 1
    assert auto_posts[0]["event_type"] == "posts_small_blind"
    assert auto_posts[0]["amount"] == 400
    assert auto_posts[0]["short_all_in"] is True
    assert auto_posts[0]["stack_before_action"] == 400
    assert auto_posts[0]["stack_after_action"] == 0
    assert canonical["starting_stacks_pre_forced"]["B"] == 700
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 400
    assert canonical["available_stacks_post_forced"]["B"] == 0


def test_stage5_final_sitout_ante_then_short_bb_keeps_primary_target() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-prior-sitout-bb"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="C"),
        _event(5, "hand_start", hand_id="stage5-final-sitout-bb"),
        _trusted_blind_event(6, "posts_ante", actor="C", amount=300),
        _trusted_blind_event(
            7, "posts_small_blind", actor="B", amount=500
        ),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 10000, "C": 1100},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_posts = [
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    ]
    primary = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert len(auto_posts) == 1
    assert auto_posts[0]["event_type"] == "posts_big_blind"
    assert auto_posts[0]["amount"] == 800
    assert auto_posts[0]["short_all_in"] is True
    assert auto_posts[0]["stack_before_action"] == 800
    assert auto_posts[0]["stack_after_action"] == 0
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0
    assert primary["current_target"] == 1000
    assert primary["last_full_raise_size"] == 1000


def test_stage5_final_full_small_blind_after_ante_still_proves_level() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-full-sb"),
        _stage5_final_single_level_event(2, big=1000),
        _trusted_blind_event(3, "posts_ante", actor="B", amount=300),
        _trusted_blind_event(
            4, "posts_small_blind", actor="B", amount=500
        ),
        _trusted_blind_event(
            5, "posts_big_blind", actor="C", amount=1000
        ),
        _event(6, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 1300, "C": 10000},
        room="PokerDom",
    )["hands"][0]
    sb_event = next(
        row
        for row in hand["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    )
    sb_evidence = hand["blind_resolution"]["small_blind_evidence"]

    assert sb_event["stack_before_action"] == 1000
    assert sb_event["stack_after_action"] == 500
    assert sb_evidence["value"] == 500
    assert sb_evidence["source_evidence_type"] == "actual_post"
    assert sb_evidence["level_proof"] == (
        "known_immediate_pre_blind_stack_and_positive_post_stack"
    )
    assert hand["canonical_hand_start_state"]["small_blind"][
        "level_amount"
    ] == 500
    assert hand["canonical_hand_start_state"]["available_stacks_post_forced"][
        "B"
    ] == 500


def test_stage5_final_explicit_levels_win_over_short_posts_after_ante() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-explicit-levels"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(3, "posts_ante", actor="B", amount=300),
        _trusted_blind_event(4, "posts_ante", actor="C", amount=300),
        _trusted_blind_event(
            5, "posts_small_blind", actor="B", amount=400
        ),
        _trusted_blind_event(
            6, "posts_big_blind", actor="C", amount=800
        ),
        _event(7, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "B": 700, "C": 1100},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]

    assert hand["blinds"] == {"small_blind": 500, "big_blind": 1000}
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 400
    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800


def test_stage5_final_unknown_sitout_stack_after_ante_keeps_amount_unknown() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-final-prior-unknown"),
        _trusted_blind_event(
            2, "posts_small_blind", actor="A", amount=500
        ),
        _trusted_blind_event(
            3, "posts_big_blind", actor="B", amount=1000
        ),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-final-unknown-sb"),
        _trusted_blind_event(6, "posts_ante", actor="B", amount=300),
        _trusted_blind_event(
            7, "posts_big_blind", actor="C", amount=1000
        ),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10000, "C": 10000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_post = next(
        row for row in hand["forced_bets"] if row.get("mandatory_auto_post")
    )

    assert auto_post["event_type"] == "posts_small_blind"
    assert auto_post["amount"] is None
    assert auto_post["stack_before_action"] is None
    assert auto_post["stack_after_action"] is None
    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["available_stacks_post_forced"]["B"] is None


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


def _stage5_unknown_ante(idx: int, actor: str) -> Dict[str, Any]:
    event = _event(idx, "posts_ante", actor=actor)
    event.update(
        {
            "raw_line": f"{actor} posts_ante [unreadable]",
            "parse_confidence": 0.99,
            "_merge_frame_pos": idx,
        }
    )
    return event


def _stage5_trusted_ante_level(idx: int, amount: int) -> Dict[str, Any]:
    event = _event(idx, "ante_set")
    event.update(
        {
            "ante": amount,
            "raw_line": f"Tournament ante {amount}",
            "parse_confidence": 0.99,
            "independent_evidence": True,
            "_merge_frame_pos": idx,
        }
    )
    return event


def test_stage5_recovered_ante_updates_stack_before_short_small_blind() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-ante-recovery-short-sb"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(3, "posts_ante", actor="A", amount=300),
        _stage5_unknown_ante(4, "B"),
        _trusted_blind_event(5, "posts_ante", actor="C", amount=300),
        _trusted_blind_event(6, "posts_small_blind", actor="B", amount=400),
        _trusted_blind_event(7, "posts_big_blind", actor="C", amount=1000),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 700, "C": 10_000},
        room="PokerDom",
    )["hands"][0]
    ante = next(
        row
        for row in hand["forced_bets"]
        if row["event_type"] == "posts_ante" and row["actor"] == "B"
    )
    small = next(
        row for row in hand["forced_bets"] if row["event_type"] == "posts_small_blind"
    )

    assert ante["amount"] == 300
    assert ante["inferred"] is True
    assert small["stack_before_action"] == 400
    assert small["stack_after_action"] == 0
    assert hand["canonical_hand_start_state"]["small_blind"]["level_amount"] == 500
    assert hand["canonical_hand_start_state"]["small_blind"]["forced_contribution"] == 400
    assert sum(
        row["event_type"] == "posts_ante" and row["actor"] == "B"
        for row in hand["canonical_hand_start_state"]["forced_bets"]
    ) == 1


def test_stage5_recovered_ante_updates_stack_before_short_big_blind_target() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-ante-recovery-short-bb"),
        _stage5_3_level_event(2, small=500, big=1000),
        _trusted_blind_event(3, "posts_ante", actor="A", amount=300),
        _trusted_blind_event(4, "posts_ante", actor="B", amount=300),
        _stage5_unknown_ante(5, "C"),
        _trusted_blind_event(6, "posts_small_blind", actor="B", amount=500),
        _trusted_blind_event(7, "posts_big_blind", actor="C", amount=800),
        _event(8, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 10_000, "C": 1_100},
        room="PokerDom",
    )["hands"][0]
    big = next(
        row for row in hand["forced_bets"] if row["event_type"] == "posts_big_blind"
    )
    primary = hand["primary_betting_report"]["betting_round_start_state"][
        "state_after_forced_bets"
    ]

    assert big["stack_before_action"] == 800
    assert big["stack_after_action"] == 0
    assert hand["canonical_hand_start_state"]["big_blind"]["level_amount"] == 1000
    assert hand["canonical_hand_start_state"]["big_blind"]["forced_contribution"] == 800
    assert primary["current_target"] == 1000
    assert primary["last_full_raise_size"] == 1000


def test_stage5_trusted_current_level_recovers_unread_personal_ante() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-ante-level"),
        _stage5_trusted_ante_level(2, 300),
        _stage5_unknown_ante(3, "B"),
        _trusted_blind_event(4, "posts_small_blind", actor="B", amount=500),
        _trusted_blind_event(5, "posts_big_blind", actor="C", amount=1000),
        _event(6, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
        room="PokerDom",
    )["hands"][0]
    ante = next(row for row in hand["forced_bets"] if row["event_type"] == "posts_ante")
    canonical_ante = next(
        row
        for row in hand["canonical_hand_start_state"]["forced_bets"]
        if row["event_type"] == "posts_ante"
    )

    assert ante["amount"] == 300
    assert ante["ante_recovery_provenance"] == "DERIVED_FROM_LEVEL"
    assert canonical_ante["canonical_provenance"] == "DERIVED_FROM_LEVEL"
    assert hand["canonical_hand_start_state"]["available_stacks_post_forced"]["B"] == 9_200


def test_stage5_neighbor_stack_delta_recovers_ante_in_production_flow() -> None:
    events = [
        {**_event(0, "hand_start", hand_id="stage5-ante-stack-delta"), "_merge_frame_pos": 0},
        _stage5_unknown_ante(2, "B"),
        _trusted_blind_event(4, "posts_small_blind", actor="B", amount=500),
        _trusted_blind_event(5, "posts_big_blind", actor="C", amount=1000),
        {**_event(6, "hole_cards_dealt"), "_merge_frame_pos": 6},
    ]
    anchors = {
        "config": {"loaded": True, "has_required_minimum": True},
        "by_merge_frame_pos": {
            0: {"stack_chips_by_seat": {2: 10_000}},
            1: {"stack_chips_by_seat": {2: 10_000}},
            3: {"stack_chips_by_seat": {2: 9_700}},
            4: {"stack_chips_by_seat": {2: 9_700}},
            5: {"stack_chips_by_seat": {2: 9_200}},
            6: {"stack_chips_by_seat": {2: 9_200}},
        },
    }

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 10_000, "C": 10_000},
        room="PokerDom",
        table_anchor_stream=anchors,
    )["hands"][0]
    ante = next(row for row in hand["forced_bets"] if row["event_type"] == "posts_ante")

    assert ante["amount"] == 300
    assert ante["ante_recovery_provenance"] == "DERIVED_FROM_STACK_DELTA"
    assert ante["stack_before_action"] == 10_000
    assert ante["stack_after_action"] == 9_700


def test_stage5_irrecoverable_ante_invalidates_only_that_players_stack() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-ante-true-unknown"),
        _stage5_unknown_ante(2, "B"),
        _trusted_blind_event(3, "posts_small_blind", actor="B", amount=500),
        _trusted_blind_event(4, "posts_big_blind", actor="C", amount=1000),
        _event(5, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 1_300, "C": 10_000},
        room="PokerDom",
    )["hands"][0]
    small = next(
        row for row in hand["forced_bets"] if row["event_type"] == "posts_small_blind"
    )
    stacks = hand["stack_state"]["current_stacks"]
    canonical = hand["canonical_hand_start_state"]

    assert hand["ante_recovery"]["status"] == "UNRESOLVED"
    assert stacks["B"] is None
    assert stacks["A"] == 10_000
    assert stacks["C"] == 9_000
    assert small["stack_before_action"] is None
    assert small["stack_after_action"] is None
    assert small["stack_update_uncertain"] is True
    assert canonical["available_stacks_post_forced"]["B"] is None
    assert canonical["forced_contribution_by_player"]["B"] is None


def test_stage5_unknown_ante_preserves_actual_blind_without_stale_level_proof() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-ante-unknown-no-level"),
        _stage5_unknown_ante(2, "B"),
        _trusted_blind_event(3, "posts_small_blind", actor="B", amount=500),
        _trusted_blind_event(4, "posts_big_blind", actor="C", amount=1000),
        _event(5, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 1_300, "C": 10_000},
        room="PokerDom",
    )["hands"][0]
    canonical = hand["canonical_hand_start_state"]

    assert canonical["small_blind"]["actual_post_amount"] == 500
    assert canonical["small_blind"]["level_provenance"] != (
        "IMMEDIATE_PRE_BLIND_STACK_PROVES_FULL_POST"
    )
    assert canonical["available_stacks_post_forced"]["B"] is None


def test_stage5_sitout_recoverable_ante_auto_posts_short_blind_once() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-before-recoverable-sitout"),
        _trusted_blind_event(2, "posts_small_blind", actor="A", amount=500),
        _trusted_blind_event(3, "posts_big_blind", actor="B", amount=1000),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-recoverable-sitout"),
        _stage5_3_level_event(6, small=500, big=1000),
        _trusted_blind_event(7, "posts_ante", actor="A", amount=300),
        _stage5_unknown_ante(8, "B"),
        _trusted_blind_event(9, "posts_ante", actor="C", amount=300),
        _trusted_blind_event(10, "posts_big_blind", actor="C", amount=1000),
        _event(11, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 1_700, "C": 10_000},
        room="PokerDom",
    )["hands"][1]
    auto_posts = [row for row in hand["forced_bets"] if row.get("mandatory_auto_post")]

    assert len(auto_posts) == 1
    assert auto_posts[0]["actor"] == "B"
    assert auto_posts[0]["amount"] == 400
    assert auto_posts[0]["short_all_in"] is True
    assert auto_posts[0]["stack_before_action"] == 400
    assert auto_posts[0]["stack_after_action"] == 0


def test_stage5_sitout_irrecoverable_ante_knows_posting_not_amount() -> None:
    events = [
        _event(1, "hand_start", hand_id="stage5-before-unresolved-sitout"),
        _trusted_blind_event(2, "posts_small_blind", actor="A", amount=500),
        _trusted_blind_event(3, "posts_big_blind", actor="B", amount=1000),
        _event(4, "player_sit_out", actor="B"),
        _event(5, "hand_start", hand_id="stage5-unresolved-sitout"),
        _stage5_3_level_event(6, small=500, big=1000),
        _stage5_unknown_ante(7, "B"),
        _trusted_blind_event(8, "posts_big_blind", actor="C", amount=1000),
        _event(9, "hole_cards_dealt"),
    ]

    hand = HandAssembler().assemble(
        events,
        seat_map={1: "A", 2: "B", 3: "C"},
        starting_stacks={"A": 10_000, "B": 2_300, "C": 10_000},
        room="PokerDom",
    )["hands"][1]
    canonical = hand["canonical_hand_start_state"]
    auto_post = next(row for row in hand["forced_bets"] if row.get("mandatory_auto_post"))

    assert auto_post["actor"] == "B"
    assert auto_post["amount"] is None
    assert auto_post["stack_before_action"] is None
    assert auto_post["stack_after_action"] is None
    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["available_stacks_post_forced"]["B"] is None

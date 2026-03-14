from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline.hand_assembler import HandAssembler


def _event(
    idx: int,
    event_type: str,
    *,
    actor: Optional[str] = None,
    actor_raw: Optional[str] = None,
    amount: Optional[int] = None,
    hand_id: Optional[str] = None,
    street: str = "preflop",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "event_type": event_type,
        "line_hash": f"struct_{idx}_{event_type}_{actor or actor_raw or 'na'}_{amount if amount is not None else 'na'}",
        "line_index": idx,
        "street": street,
    }
    if hand_id is not None:
        payload["hand_id"] = hand_id
    if actor is not None:
        payload["nick_resolved"] = actor
    if actor_raw is not None:
        payload["nick_raw"] = actor_raw
    if amount is not None:
        payload["amount"] = amount
    return payload


def _structural_codes(hand: Dict[str, Any]) -> set[str]:
    return {str(row.get("code") or "") for row in list(hand.get("structural_violations") or []) if str(row.get("code") or "")}


def _attached_event(idx: int, *, event_type: str = "folds", street: str = "preflop") -> Dict[str, Any]:
    return {
        "event_type": event_type,
        "street": street,
        "source": {"event_index": int(idx)},
    }


def _minimal_structural_hand(*, attached_indices: Optional[list[int]] = None) -> Dict[str, Any]:
    hand: Dict[str, Any] = {
        "forced_bets": [],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "showdown_events": [],
        "winner_events": [],
        "uncalled_bet_returned_events": [],
        "unresolved_items": [],
        "street_marker_replays": [],
        "structural_violations": [],
        "structural_violation_codes": [],
        "rules_validation": {
            "transitions": {
                "impossible_observed": [],
                "suspicious_observed": [],
            },
            "forensic_flags": [],
        },
        "_internal": {
            "lifecycle_notes": [],
        },
    }
    for idx in list(attached_indices or []):
        hand["preflop_events"].append(_attached_event(int(idx)))
    return hand


def test_forced_bet_sequence_violation_post_blind_late_ante() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv1"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_ante", actor="C", amount=60),
        _event(5, "posts_small_blind", actor="A", amount=250),
        _event(6, "posts_big_blind", actor="B", amount=500),
        _event(7, "posts_ante", actor="C", amount=60),
        _event(8, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert "post_blind_ante_violation" not in codes
    assert "forced_bet_sequence_violation" not in codes
    misplaced = list(hand.get("misplaced_forced_bet_tails") or [])
    assert len(misplaced) == 1
    assert str(misplaced[0].get("code") or "") == "misplaced_forced_bet_after_blinds"


def test_unknown_actor_resolved_by_exclusion_when_one_candidate_remains() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv2"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="A", amount=100),
        _event(5, "calls", actor="B", amount=50),
        _event(6, "calls", actor_raw="???unknown???", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    deduced = list(hand.get("deduced_by_exclusion_events") or [])

    assert len(deduced) >= 1
    assert any(str(ev.get("actor") or "") == "C" for ev in deduced)
    assert all(bool(ev.get("actor_filled_by_exclusion")) for ev in deduced)
    assert int((result.get("report") or {}).get("unknown_actor_resolution", {}).get("resolved_by_exclusion_total", 0)) >= 1


def test_ambiguous_unknown_actor_stays_unresolved() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv3"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor_raw="???", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    unresolved = list(hand.get("unresolved_items") or [])

    assert list(hand.get("deduced_by_exclusion_events") or []) == []
    assert any(str(row.get("kind") or "") == "unresolved_actor_ambiguous" for row in unresolved)


def test_gq_confusion_bonus_resolves_when_unique_and_safe() -> None:
    assembler = HandAssembler()
    seat_map = {1: "qvabdo", 2: "ducko", 3: "kadmiiv"}
    unknown_call = _event(5, "calls", actor_raw="gvabdo", amount=100)
    unknown_call["parse_confidence"] = 0.2
    events = [
        _event(1, "hand_start", hand_id="sv3_gq_pos"),
        _event(2, "posts_small_blind", actor="qvabdo", amount=50),
        _event(3, "posts_big_blind", actor="ducko", amount=100),
        _event(4, "folds", actor="kadmiiv"),
        unknown_call,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"qvabdo": 1000, "ducko": 1000, "kadmiiv": 1000})
    hand = result["hands"][0]
    deduced = list(hand.get("deduced_by_exclusion_events") or [])
    unresolved = list(hand.get("unresolved_items") or [])

    assert any(str(ev.get("actor") or "") == "qvabdo" for ev in deduced)
    assert not any(str(row.get("kind") or "") == "unresolved_actor_ambiguous" for row in unresolved)


def test_gq_confusion_bonus_guard_low_margin_keeps_unresolved() -> None:
    assembler = HandAssembler()
    seat_map = {1: "qvabdo", 2: "kvabdo", 3: "kadmiiv"}
    unknown_call = _event(5, "calls", actor_raw="gvabdo", amount=100)
    unknown_call["parse_confidence"] = 0.2
    events = [
        _event(1, "hand_start", hand_id="sv3_gq_guard"),
        _event(2, "posts_small_blind", actor="qvabdo", amount=50),
        _event(3, "posts_big_blind", actor="kvabdo", amount=100),
        _event(4, "folds", actor="kadmiiv"),
        unknown_call,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"qvabdo": 1000, "kvabdo": 1000, "kadmiiv": 1000})
    hand = result["hands"][0]
    deduced = list(hand.get("deduced_by_exclusion_events") or [])
    unresolved = list(hand.get("unresolved_items") or [])

    assert deduced == []
    assert any(str(row.get("kind") or "") == "unresolved_actor_ambiguous" for row in unresolved)


def test_non_gq_token_does_not_get_bonus_resolution() -> None:
    assembler = HandAssembler()
    seat_map = {1: "qvabdo", 2: "ducko", 3: "kadmiiv"}
    unknown_call = _event(5, "calls", actor_raw="svamoi86", amount=100)
    unknown_call["parse_confidence"] = 0.2
    events = [
        _event(1, "hand_start", hand_id="sv3_non_gq"),
        _event(2, "posts_small_blind", actor="qvabdo", amount=50),
        _event(3, "posts_big_blind", actor="ducko", amount=100),
        _event(4, "folds", actor="kadmiiv"),
        unknown_call,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"qvabdo": 1000, "ducko": 1000, "kadmiiv": 1000})
    hand = result["hands"][0]
    deduced = list(hand.get("deduced_by_exclusion_events") or [])
    unresolved = list(hand.get("unresolved_items") or [])

    assert deduced == []
    assert any(str(row.get("kind") or "") == "unresolved_actor_ambiguous" for row in unresolved)


def test_single_ambiguous_unknown_actor_does_not_auto_collapse_structural_hand() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv3_low_severity"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor_raw="???", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    unresolved = list(hand.get("unresolved_items") or [])
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
    codes = _structural_codes(hand)

    assert any(str(row.get("kind") or "") == "unresolved_actor_ambiguous" for row in unresolved)
    assert str(unknown_diag.get("severity") or "") != "high"
    assert bool(unknown_diag.get("structural_escalated")) is False
    assert "unknown_actor_unresolved_ambiguous" not in codes
    assert "invalid_hand_structure" not in codes


def test_repeated_ambiguous_unknown_with_broken_basis_still_invalidates_hand() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1, 2])
    hand["preflop_inference"] = {
        "disabled_reasons": ["bb_seat_unknown", "preflop_actor_seat_missing"],
        "order_basis_status": {"usable": False},
    }
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 1,
        }
    )
    hand["unresolved_items"].extend(
        [
            {
                "kind": "unresolved_actor_ambiguous",
                "event_index": 1,
                "exclusion_candidates": ["A", "B"],
                "unknown_actor_resolution_class": "multiple_candidates",
                "unknown_actor_reason_code": "unknown_unresolved_contaminated_basis",
            },
            {
                "kind": "unresolved_actor_ambiguous",
                "event_index": 2,
                "exclusion_candidates": ["A", "B"],
                "unknown_actor_resolution_class": "multiple_candidates",
                "unknown_actor_reason_code": "unknown_unresolved_missing_order_state",
            },
        ]
    )

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})

    assert str(unknown_diag.get("severity") or "") == "high"
    assert "unknown_actor_unresolved_ambiguous" in codes
    assert "invalid_action_order" in codes
    assert "invalid_hand_structure" in codes


def test_no_candidate_and_multi_candidate_reason_classes_remain_distinct() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1, 2])
    hand["unresolved_items"].extend(
        [
            {
                "kind": "unresolved_actor_no_candidate",
                "event_index": 1,
                "unknown_actor_resolution_class": "no_candidate",
                "unknown_actor_reason_code": "unknown_unresolved_no_candidate",
            },
            {
                "kind": "unresolved_actor_ambiguous",
                "event_index": 2,
                "exclusion_candidates": ["A", "B"],
                "unknown_actor_resolution_class": "multiple_candidates",
                "unknown_actor_reason_code": "unknown_unresolved_multiple_candidates",
            },
        ]
    )

    assembler._derive_structural_violations(hand)
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
    reason_counts = dict(unknown_diag.get("reason_code_counts") or {})
    class_counts = dict(unknown_diag.get("resolution_class_counts") or {})
    codes = _structural_codes(hand)

    assert int(reason_counts.get("unknown_unresolved_no_candidate") or 0) == 1
    assert int(reason_counts.get("unknown_unresolved_multiple_candidates") or 0) == 1
    assert int(class_counts.get("no_candidate") or 0) == 1
    assert int(class_counts.get("multiple_candidates") or 0) == 1
    assert "unknown_actor_unresolved_no_candidate" not in codes
    assert "unknown_actor_unresolved_ambiguous" not in codes
    assert "invalid_hand_structure" not in codes


def test_valid_ante_small_blind_big_blind_sequence_remains_valid() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv4"),
        _event(2, "posts_ante", actor="A", amount=60),
        _event(3, "posts_ante", actor="B", amount=60),
        _event(4, "posts_ante", actor="C", amount=60),
        _event(5, "posts_small_blind", actor="A", amount=250),
        _event(6, "posts_big_blind", actor="B", amount=500),
        _event(7, "hole_cards_dealt"),
        _event(8, "folds", actor="C"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert "post_blind_ante_violation" not in codes
    assert "forced_bet_sequence_violation" not in codes


def test_implicit_hand_forced_order_keeps_event_index_zero_ante_before_blinds() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "posts_ante", actor="A", amount=60),
        _event(2, "posts_ante", actor="B", amount=60),
        _event(3, "posts_ante", actor="C", amount=60),
        _event(4, "posts_small_blind", actor="A", amount=250),
        _event(5, "posts_big_blind", actor="B", amount=500),
        _event(6, "hole_cards_dealt"),
        _event(7, "folds", actor="C"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 10000, "B": 10000, "C": 10000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert "post_blind_ante_violation" not in codes
    assert "forced_bet_sequence_violation" not in codes


def test_dynamic_roster_bootstrap_enables_exclusion_without_seat_map() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="sv5"),
        _event(2, "posts_ante", actor="HeroA", amount=50),
        _event(3, "posts_ante", actor="VillB", amount=50),
        _event(4, "posts_ante", actor="VillC", amount=50),
        _event(5, "posts_small_blind", actor="HeroA", amount=100),
        _event(6, "posts_big_blind", actor="VillB", amount=200),
        _event(7, "calls", actor="HeroA", amount=200),
        _event(8, "calls", actor="VillB", amount=100),
        _event(9, "calls", actor_raw="???", amount=200),
    ]

    result = assembler.assemble(events, seat_map={}, starting_stacks={})
    hand = result["hands"][0]
    forced_actors = {str(ev.get("actor") or "") for ev in list(hand.get("forced_bets") or [])}
    deduced = list(hand.get("deduced_by_exclusion_events") or [])

    assert {"HeroA", "VillB", "VillC"}.issubset(forced_actors)
    assert any(str(ev.get("actor") or "") == "VillC" for ev in deduced)


def test_missing_actor_raw_is_resolved_by_exclusion_when_single_candidate_remains() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv6"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "calls", actor="A", amount=100),
        _event(5, "calls", actor="B", amount=50),
        _event(6, "calls", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    deduced = list(hand.get("deduced_by_exclusion_events") or [])

    assert len(deduced) >= 1
    assert any(str(ev.get("actor") or "") == "C" for ev in deduced)
    assert int((result.get("report") or {}).get("unknown_actor_resolution", {}).get("resolved_by_exclusion_total", 0)) >= 1


def test_late_forced_bets_after_preflop_progress_are_suppressed() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C", 4: "D"}
    events = [
        _event(1, "hand_start", hand_id="sv7"),
        _event(2, "posts_ante", actor="A", amount=50),
        _event(3, "posts_ante", actor="B", amount=50),
        _event(4, "posts_small_blind", actor="A", amount=100),
        _event(5, "posts_big_blind", actor="B", amount=200),
        _event(6, "calls", actor="A", amount=200),
        _event(7, "posts_ante", actor="C", amount=50),
        _event(8, "posts_big_blind", actor="D", amount=200),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 3000, "B": 3000, "C": 3000, "D": 3000})
    hands = list(result.get("hands") or [])
    hand = hands[0]

    forced_actors = [str(ev.get("actor") or "") for ev in list(hand.get("forced_bets") or [])]
    assert forced_actors == ["A", "B", "A", "B"]
    assert "C" not in forced_actors
    assert "D" not in forced_actors
    assert len(hands) == 2
    assert str((hand.get("lifecycle") or {}).get("closed_by") or "") == "closed_by_next_ante_cycle"


def test_suppressed_late_replay_blind_does_not_raise_forced_sequence_violation() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv9"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=200, street="flop"),
        _event(6, "posts_big_blind", actor="C", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 3000, "B": 3000, "C": 3000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)
    forced_actors = [str(ev.get("actor") or "") for ev in list(hand.get("forced_bets") or [])]

    assert "C" not in forced_actors
    assert "forced_bet_sequence_violation" not in codes


def test_suppressed_boundary_leak_late_blind_in_trailing_implicit_hand_does_not_raise_forced_sequence_violation() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "posts_ante", actor="A", amount=50),
        _event(2, "posts_ante", actor="B", amount=50),
        _event(3, "posts_small_blind", actor="A", amount=100),
        _event(4, "posts_big_blind", actor="B", amount=200),
        _event(5, "calls", actor="A", amount=200),
        _event(6, "street_flop", street="flop"),
        _event(7, "bets", actor="B", amount=300, street="flop"),
        _event(8, "posts_big_blind", actor="C", amount=200),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 4000, "B": 4000, "C": 4000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert len(result["hands"]) == 1
    assert str((hand.get("lifecycle") or {}).get("closed_by") or "") == "end_of_stream"
    assert "forced_bet_sequence_violation" not in codes


def test_suppressed_blind_type_ante_like_noise_does_not_raise_forced_sequence_violation() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    noisy_blind_like_ante = _event(6, "posts_small_blind", actor="C", amount=60)
    noisy_blind_like_ante["raw_line"] = "[11:37] @ C ctaeut ante 60"
    noisy_blind_like_ante["normalized_line"] = "C ставит анте 60"
    events = [
        _event(1, "hand_start", hand_id="sv10"),
        _event(2, "posts_small_blind", actor="A", amount=100),
        _event(3, "posts_big_blind", actor="B", amount=200),
        _event(4, "street_flop", street="flop"),
        _event(5, "bets", actor="A", amount=300, street="flop"),
        noisy_blind_like_ante,
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 3000, "B": 3000, "C": 3000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert "forced_bet_sequence_violation" not in codes


def test_true_committed_forced_order_break_still_raises_forced_sequence_violation() -> None:
    assembler = HandAssembler()
    seat_map = {1: "B"}
    events = [
        _event(1, "hand_start", hand_id="sv11"),
        _event(2, "posts_big_blind", actor="B", amount=100),
        _event(3, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"B": 1000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert "forced_bet_sequence_violation" in codes


def test_action_before_valid_open_context_is_suppressed() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="sv8"),
        _event(2, "posts_ante", actor="A", amount=50),
        _event(3, "posts_ante", actor="B", amount=50),
        _event(4, "posts_small_blind", actor="A", amount=100),
        _event(5, "posts_big_blind", actor="B", amount=200),
        _event(6, "bets", actor_raw="noise_unknown", amount=4095, street="turn"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 3000, "B": 3000, "C": 3000})
    hand = result["hands"][0]
    codes = _structural_codes(hand)

    assert len(list(hand.get("turn_events") or [])) == 0
    assert "invalid_action_order" not in codes
    assert "invalid_hand_structure" not in codes
    assert "unknown_actor_unresolved_ambiguous" not in codes


def test_suppressed_tail_non_attached_action_does_not_raise_invalid_action_order() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 99,
        }
    )

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    assert "invalid_action_order" not in codes


def test_non_attached_unresolved_actor_does_not_raise_ambiguous_structural_violation() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["unresolved_items"].append(
        {
            "kind": "unresolved_actor_ambiguous",
            "event_index": 99,
            "exclusion_candidates": ["A", "B"],
        }
    )

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    assert "unknown_actor_unresolved_ambiguous" not in codes


def test_non_attached_replay_after_close_does_not_raise_street_or_after_close_structural_violations() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["street_marker_replays"] = [
        {"event": {"source": {"event_index": 99}}},
    ]
    hand["rules_validation"]["forensic_flags"] = [
        {"code": "duplicate_street_marker_on_same_street", "event_index": 99},
        {"code": "tail_or_replay_marker_after_hand_close", "event_index": 99},
    ]

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    assert "street_marker_without_valid_progression" not in codes
    assert "action_after_reasonable_hand_close" not in codes


def test_invalid_action_order_is_caught_even_for_boundary_fragment_marked_hand() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["range_edge_leading_partial"] = True
    hand["range_edge_filter"] = {
        "range_edge_class": "leading_partial_fragment",
        "excluded_from_primary_count": True,
    }
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 1,
        }
    )

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    assert "invalid_action_order" in codes


def test_attached_triggers_still_raise_structural_violations() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 1,
        }
    )
    hand["unresolved_items"].append(
        {
            "kind": "unresolved_actor_ambiguous",
            "event_index": 1,
            "exclusion_candidates": ["A", "B"],
        }
    )
    hand["street_marker_replays"] = [
        {"event": {"source": {"event_index": 1}}},
    ]
    hand["rules_validation"]["forensic_flags"] = [
        {"code": "duplicate_street_marker_on_same_street", "event_index": 1},
        {"code": "tail_or_replay_marker_after_hand_close", "event_index": 1},
    ]

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
    assert "invalid_action_order" in codes
    assert "unknown_actor_unresolved_ambiguous" not in codes
    assert bool(unknown_diag.get("structural_escalated")) is False
    assert "street_marker_without_valid_progression" in codes
    assert "action_after_reasonable_hand_close" in codes
    assert "invalid_hand_structure" in codes


def test_high_severity_unknown_requires_true_unusable_context() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1, 2])
    hand["preflop_inference"] = {
        "disabled_reasons": ["preflop_actor_seat_missing"],
        "order_basis_status": {
            "basis_tier": "weak_order_basis",
            "usable": True,
            "weak_order_state": True,
            "missing_order_state": False,
        },
    }
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 1,
        }
    )
    hand["unresolved_items"].extend(
        [
            {
                "kind": "unresolved_actor_ambiguous",
                "event_index": 1,
                "exclusion_candidates": ["A", "B"],
                "unknown_actor_resolution_class": "multiple_candidates",
                "unknown_actor_reason_code": "unknown_unresolved_weak_order_basis",
            },
            {
                "kind": "unresolved_actor_ambiguous",
                "event_index": 2,
                "exclusion_candidates": ["A", "B"],
                "unknown_actor_resolution_class": "multiple_candidates",
                "unknown_actor_reason_code": "unknown_unresolved_weak_order_basis",
            },
        ]
    )

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})

    assert str(unknown_diag.get("order_basis_level") or "") == "weak_order_basis"
    assert bool(unknown_diag.get("order_basis_true_unusable_context")) is False
    assert str(unknown_diag.get("severity") or "") in {"low", "medium"}
    assert bool(unknown_diag.get("structural_escalated")) is False
    assert "unknown_actor_unresolved_ambiguous" not in codes


def test_invalid_hand_structure_not_emitted_when_only_non_attached_false_positives_are_present() -> None:
    assembler = HandAssembler()
    hand = _minimal_structural_hand(attached_indices=[1])
    hand["_internal"]["lifecycle_notes"].append(
        {
            "kind": "suppressed_tail_event",
            "code": "action_before_valid_open_context",
            "event_index": 99,
        }
    )
    hand["unresolved_items"].append(
        {
            "kind": "unresolved_actor_ambiguous",
            "event_index": 99,
            "exclusion_candidates": ["A", "B"],
        }
    )
    hand["street_marker_replays"] = [
        {"event": {"source": {"event_index": 99}}},
    ]
    hand["rules_validation"]["forensic_flags"] = [
        {"code": "duplicate_street_marker_on_same_street", "event_index": 99},
        {"code": "tail_or_replay_marker_after_hand_close", "event_index": 99},
    ]

    assembler._derive_structural_violations(hand)
    codes = _structural_codes(hand)
    assert "invalid_hand_structure" not in codes

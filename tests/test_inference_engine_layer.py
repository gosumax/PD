from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.inference import run_hand_inference_layer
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
        "line_hash": f"ih_{idx}_{event_type}_{actor or actor_raw or 'na'}_{amount if amount is not None else 'na'}",
        "line_index": idx,
        "street": street,
    }
    if hand_id is not None:
        payload["hand_id"] = hand_id
    if actor is not None:
        payload["nick_resolved"] = actor
    if actor_raw is not None:
        payload["actor_raw"] = actor_raw
    if amount is not None:
        payload["amount"] = amount
    return payload


def test_inference_layer_attached_and_separates_status_buckets() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-attach"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=100),
        _event(6, "folds", actor="A"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]

    layer = dict(hand.get("inference_layer") or {})
    assert layer.get("enabled") is True
    assert isinstance(layer.get("confirmed_events"), list)
    assert isinstance(layer.get("derived_events"), list)
    assert isinstance(layer.get("ambiguous_events"), list)
    assert dict(layer.get("state") or {}).get("hand_id") == "inf-attach"


def test_inference_layer_derives_postflop_check_for_skipped_actor() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-postflop-gap"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=100),
        _event(6, "calls", actor="A", amount=50),
        _event(7, "checks", actor="B"),
        _event(8, "street_flop", street="flop"),
        _event(9, "checks", actor="B", street="flop"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    derived = list((hand.get("inference_layer") or {}).get("derived_events") or [])

    derived_flop_checks = [
        ev for ev in derived if str(ev.get("event_type") or "") == "checks" and str(ev.get("street") or "") == "flop"
    ]
    assert any(int(ev.get("seat_no") or 0) == 1 for ev in derived_flop_checks)


def test_inference_layer_marks_direct_vs_delta_conflict() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-consistency"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=300),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    consistency = dict((hand.get("inference_layer") or {}).get("consistency") or {})

    assert int(consistency.get("conflicts", 0) or 0) >= 1
    assert any(str(row.get("direct_event_type") or "") == "calls" for row in list(consistency.get("conflict_rows") or []))


def test_inference_layer_does_not_invent_sb_from_known_bb_and_active_seats() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-pos"),
        _event(2, "posts_big_blind", actor="B", amount=100),
        _event(3, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    state = dict((hand.get("inference_layer") or {}).get("state") or {})
    order_report = dict(((hand.get("inference_layer") or {}).get("reports") or {}).get("positions_and_order") or {})

    assert int(state.get("bb_seat") or 0) == 2
    assert state.get("sb_seat") is None
    assert state.get("button_seat") is None
    assert order_report.get("preflop_order", [None])[0] == "C"
    assert order_report.get("postflop_order") == []
    assert order_report.get("source") == "canonical_hand_start_state"


def test_inference_layer_tracks_investments_and_to_call() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-track"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="C", amount=100),
        _event(6, "raises_to", actor="A", amount=300),
        _event(7, "calls", actor="B", amount=200),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    state = dict((hand.get("inference_layer") or {}).get("state") or {})
    invested = dict(state.get("invested_by_seat_by_street") or {})

    assert int(state.get("current_to_call") or 0) >= 300
    assert int(((invested.get(1) or {}).get("preflop") or 0)) >= 300
    assert int(((invested.get(2) or {}).get("preflop") or 0)) >= 300
    assert int(((invested.get(3) or {}).get("preflop") or 0)) >= 100


def test_inference_layer_bridges_late_anchors_without_forking_locked_blinds() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-anchor-forced"),
        _event(2, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    hand["table_anchor_signals"] = {
        "bb_seat": 2,
        "bb_seat_confidence": 0.9,
        "sb_seat": 1,
        "sb_seat_confidence": 0.9,
        "street": "preflop",
        "street_confidence": 0.8,
        "current_pot": 150,
        "pot_confidence": 0.8,
        "bet_amount_by_seat": {1: 50, 2: 100},
        "active_seat_signals": {1: True, 2: True, 3: True},
        "issues": [],
        "by_merge_frame_pos": {},
    }

    layer = run_hand_inference_layer(hand)
    derived_types = [str(ev.get("event_type") or "") for ev in list(layer.get("derived_events") or [])]
    forced_report = dict(((layer.get("reports") or {}).get("forced_bets") or {}))

    assert int((layer.get("state") or {}).get("bb_seat") or 0) == 2
    assert int((layer.get("state") or {}).get("sb_seat") or 0) == 1
    assert int(forced_report.get("forced_blind_events_added") or 0) == 0
    assert "posts_small_blind" not in set(derived_types)
    assert "posts_big_blind" not in set(derived_types)
    assert forced_report["diagnostic_only"] is True
    assert forced_report["competing_canonical_state_created"] is False
    assert forced_report["late_state_rewrite_allowed"] is False


def test_inference_layer_records_missing_and_conflicting_anchor_signals() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-anchor-conflict"),
        _event(2, "posts_big_blind", actor="B", amount=100),
        _event(3, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    hand["table_anchor_signals"] = {
        "bb_seat": 1,
        "bb_seat_confidence": 0.9,
        "issues": [
            "missing_anchor_config:required_global_not_filled:pot_main_value",
            "conflicting_bb_seat_anchors",
            "low_confidence_table_signal:street",
        ],
        "by_merge_frame_pos": {},
    }

    layer = run_hand_inference_layer(hand)
    state = dict(layer.get("state") or {})
    ambiguous = list(layer.get("ambiguous_events") or [])
    codes = {str(code) for row in ambiguous for code in list((row or {}).get("reason_codes") or [])}

    assert int(state.get("bb_seat") or 0) == 2
    assert "missing_anchor_config" in codes
    assert "conflicting_table_anchors" in codes
    assert "low_confidence_table_signal" in codes


def test_inference_layer_reports_runtime_precheck_when_deep_path_is_useless() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B"}
    events = [
        _event(1, "hand_start", hand_id="inf-precheck-skip"),
        _event(2, "hole_cards_dealt"),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000})
    hand = result["hands"][0]
    hand["table_anchor_signals"] = {}

    layer = run_hand_inference_layer(hand)
    precheck = dict((layer.get("reports") or {}).get("runtime_precheck") or {})
    skip_reasons = set(str(v) for v in list(precheck.get("skip_reasons") or []))

    assert precheck.get("can_attempt_derived") is False
    assert precheck.get("enable_ambiguous_solver") is False
    assert precheck.get("enable_gap_fill") is False
    assert "insufficient_anchor_data_for_deep_rescue" in skip_reasons
    assert "no_action_events_in_source_stream" in skip_reasons


def test_inference_layer_uses_bridged_state_when_internal_stream_is_missing() -> None:
    assembler = HandAssembler()
    seat_map = {1: "A", 2: "B", 3: "C"}
    events = [
        _event(1, "hand_start", hand_id="inf-bridge-rehydrate"),
        _event(2, "hole_cards_dealt"),
        _event(3, "calls", actor="C", amount=100),
    ]

    result = assembler.assemble(events, seat_map=seat_map, starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand = result["hands"][0]
    hand["table_anchor_signals"] = {}
    hand["inference_bridge_state"] = {
        "bb_seat": 2,
        "sb_seat": 1,
        "bb_amount": 100,
        "sb_amount": 50,
        "seat_to_player": {1: "A", 2: "B", 3: "C"},
        "active_seats": [1, 2, 3],
        "active_seat_signals": {1: True, 2: True, 3: True},
        "bet_amount_by_seat": {1: 50, 2: 100},
        "preflop_unlock": {"next_actor_seat": 3},
        "issues": [],
    }

    layer = run_hand_inference_layer(hand)
    state = dict(layer.get("state") or {})
    precheck = dict((layer.get("reports") or {}).get("runtime_precheck") or {})
    skip_reasons = set(str(v) for v in list(precheck.get("skip_reasons") or []))

    assert int(state.get("bb_seat") or 0) == 2
    assert int(state.get("sb_seat") or 0) == 1
    assert set(int(v) for v in list(state.get("active_seats") or [])) == {1, 2, 3}
    assert "actor_order_context_missing" not in skip_reasons

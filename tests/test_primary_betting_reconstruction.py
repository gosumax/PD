from __future__ import annotations

from copy import deepcopy

import numpy as np

from app.inference.table_anchors import _build_snapshot_from_frame
from app.models.frame_record import FrameResult, SeatInfo
from app.poker.primary_betting import (
    apply_primary_betting_reconstruction,
    derive_action_from_amounts,
)
from app.parsers.frame_parser import FrameParser


def _event(kind, actor, seat, amount=None):
    return {
        "event_type": kind,
        "actor": actor,
        "actor_seat": seat,
        "actor_resolved": True,
        "amount": amount,
        "source": {},
    }


def _hand(*, seats=3, stacks=None, chat=None):
    seat_map = {seat: f"P{seat}" for seat in range(1, seats + 1)}
    sb = seats - 1
    bb = seats
    hand = {
        "seat_map": seat_map,
        "active_players_at_hand_start": list(seat_map.values()),
        "starting_stacks": stacks
        or {name: 1_000 for name in seat_map.values()},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            _event("posts_small_blind", seat_map[sb], sb, 50),
            _event("posts_big_blind", seat_map[bb], bb, 100),
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
    }
    for street, events in dict(chat or {}).items():
        hand[f"{street}_events"] = list(events)
    return hand


def _row(
    t,
    *,
    street="preflop",
    sizing=None,
    stack_delta=None,
    stacks=None,
    raw=None,
    center_pot=None,
    top_pot=None,
    stack_states=None,
):
    sizing = dict(sizing or {})
    row = {
        "timestamp_sec": float(t),
        "street": street,
        "action_bet_changed_by_seat": {seat: True for seat in sizing},
        "sizing_candidate_by_seat": sizing,
        "sizing_raw_text_by_seat": raw
        or {seat: str(value) for seat, value in sizing.items()},
        "sizing_confidence_by_seat": {seat: 0.9 for seat in sizing},
        "sizing_status_by_seat": {seat: "READ" for seat in sizing},
        "stack_delta_by_seat": dict(stack_delta or {}),
        "stack_chips_by_seat": dict(stacks or {}),
        "stack_observation_state_by_seat": dict(stack_states or {}),
    }
    if center_pot is not None:
        row.update({"pot_center_observed_chips": center_pot, "pot_center_confidence": 0.9})
    if top_pot is not None:
        row.update({
            "pot_top_observed_chips": top_pot,
            "pot_top_raw_text": f"{top_pot:,}",
            "pot_top_status": "VISIBLE",
            "pot_top_confidence": 0.0,
        })
    return row


def _run(rows, *, hand=None):
    target = deepcopy(hand or _hand())
    report = apply_primary_betting_reconstruction(target, anchors=rows)
    return target, report, report["events"]


def _run_after_closed_preflop(rows, *, hand=None):
    """Enter postflop through real PRIMARY actions, not a synthetic state reset."""

    source_hand = deepcopy(hand or _hand())
    seat_map = {int(seat): name for seat, name in source_hand["seat_map"].items()}
    big_blind = int(source_hand["blinds"]["big_blind"])
    target = 2 * big_blind
    closure_rows = []
    for index, seat in enumerate(sorted(seat_map), 1):
        row = _row(-len(seat_map) + index, sizing={seat: target})
        row.update(
            {
                "source_frame_index": -100 + index,
                "merge_frame_pos": -100 + index,
            }
        )
        closure_rows.append(row)
    rebuilt, report, events = _run(closure_rows + list(rows), hand=source_hand)
    return rebuilt, report, [event for event in events if event["street"] != "preflop"]


def test_01_preflop_call_from_sizing_equal_current_bb():
    _, _, events = _run([_row(1, sizing={1: 100})])
    assert (events[0]["semantic_action"], events[0]["incremental_amount"]) == (
        "CALL",
        100,
    )


def test_02_preflop_raise_from_sizing_above_current_bet():
    _, _, events = _run([_row(1, sizing={1: 300})])
    assert (events[0]["semantic_action"], events[0]["raise_to"]) == (
        "RAISE_TO",
        300,
    )


def test_03_postflop_bet_when_current_bet_is_zero():
    _, _, events = _run_after_closed_preflop(
        [_row(1, street="flop", sizing={2: 200})]
    )
    assert (events[0]["semantic_action"], events[0]["incremental_amount"]) == (
        "BET",
        200,
    )


def test_04_call_derived_only_from_stack_delta():
    _, report, events = _run([_row(1, stack_delta={1: -100})])
    assert events[0]["semantic_action"] == "CALL"
    assert events[0]["evidence_source"] == "stack_delta"
    assert report["actions_derived_from_stack_delta"] == 1


def test_05_uncertified_stack_delta_does_not_replace_source_sizing():
    _, _, events = _run([_row(1, sizing={1: 300}, stack_delta={1: -100})])
    assert events[0]["semantic_action"] == "RAISE_TO"
    assert events[0]["sizing_status"] == "SUPPORTED"
    assert events[0]["total_street_contribution"] == 300
    assert events[0]["compatibility_status"] == "NO_STACK_EVIDENCE"


def test_06_bb_calling_raise_uses_only_incremental_stack_movement():
    rows = [
        _row(1, sizing={1: 300}),
        _row(2, stack_delta={2: 0, 3: -200}),
    ]
    _, _, events = _run(rows)
    bb_call = next(event for event in events if event["actor_seat"] == 3)
    assert bb_call["semantic_action"] == "CALL"
    assert bb_call["incremental_amount"] == 200
    assert bb_call["total_street_contribution"] == 300


def test_07_fold_is_inferred_when_owed_and_later_actor_acts():
    _, _, events = _run([_row(1, sizing={2: 100}, stack_delta={1: 0})])
    assert (events[0]["actor_seat"], events[0]["semantic_action"]) == (1, "FOLD")


def test_08_check_is_inferred_when_nothing_owed_and_later_actor_acts():
    _, _, events = _run_after_closed_preflop(
        [_row(1, street="flop", sizing={3: 200}, stack_delta={2: 0})]
    )
    assert (events[0]["actor_seat"], events[0]["semantic_action"]) == (2, "CHECK")


def test_09_thirty_second_think_does_not_force_fold():
    _, report, events = _run([_row(0), _row(30)])
    assert events == []
    assert report["actor_timeouts"] == 0


def test_10_eighty_second_think_does_not_force_fold():
    _, report, events = _run([_row(0), _row(80)])
    assert events == []
    assert report["actor_timeouts"] == 0


def test_11_240_second_timeout_is_unresolved_not_fold():
    _, report, events = _run([_row(0), _row(240)])
    assert events == []
    assert report["actor_timeouts"] == 1
    assert report["waiting_states"][0]["forced_action"] is None


def test_12_multiple_skipped_preflop_players_fold_sequentially():
    _, _, events = _run(
        [_row(1, sizing={3: 100}, stack_delta={1: 0, 2: 0})],
        hand=_hand(seats=4),
    )
    assert [(event["actor_seat"], event["semantic_action"]) for event in events[:2]] == [
        (1, "FOLD"),
        (2, "FOLD"),
    ]


def test_13_multiple_postflop_checks_are_inferred_before_bet():
    _, _, events = _run_after_closed_preflop(
        [
            _row(
                1,
                street="flop",
                sizing={1: 200},
                stack_delta={3: 0, 4: 0},
            )
        ],
        hand=_hand(seats=4),
    )
    assert [(event["actor_seat"], event["semantic_action"]) for event in events[:2]] == [
        (3, "CHECK"),
        (4, "CHECK"),
    ]


def test_14_folded_seat_is_removed_from_later_monitoring():
    rows = [
        _row(1, sizing={2: 200}, stack_delta={1: 0}),
        _row(2, sizing={3: 200}),
        _row(3, street="flop"),
    ]
    _, report, _ = _run(rows)
    assert 1 not in report["monitored_seats_postflop"]["flop"]


def test_15_all_in_seat_is_removed_from_later_monitoring():
    hand = _hand(stacks={"P1": 100, "P2": 1_000, "P3": 1_000})
    rows = [
        _row(1, stack_delta={1: -100}),
        _row(2, sizing={2: 200}),
        _row(3, sizing={3: 200}),
        _row(4, street="flop"),
    ]
    _, report, events = _run(rows, hand=hand)
    assert events[0]["semantic_action"] == "CALL_ALL_IN"
    assert 1 not in report["monitored_seats_postflop"]["flop"]


def test_16_postflop_monitoring_contains_only_surviving_seats():
    rows = [
        _row(1, sizing={3: 200}, stack_delta={1: 0, 2: 0}),
        _row(2, sizing={4: 200}),
        _row(3, street="flop"),
    ]
    _, report, _ = _run(rows, hand=_hand(seats=4))
    assert report["monitored_seats_postflop"]["flop"] == [3, 4]


def test_17_sizing_missing_stack_delta_available():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=None,
        stack_delta=-100,
    )
    assert (decision["semantic_type"].value, decision["status"]) == ("CALL", "DERIVED")


def test_18_stack_delta_missing_sizing_available():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=100,
        stack_delta=None,
    )
    assert (decision["semantic_type"].value, decision["source"]) == ("CALL", "sizing")


def test_19_sizing_and_stack_agree():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=100,
        stack_delta=-100,
        stack_evidence_certified=True,
        stack_scope="INDIVIDUAL_ACTION",
    )
    assert (decision["status"], decision["source"]) == ("SUPPORTED", "sizing+stack")


def test_20_sizing_and_stack_conflict():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=300,
        stack_delta=-100,
        stack_evidence_certified=True,
        stack_scope="INDIVIDUAL_ACTION",
    )
    assert decision["semantic_type"] is None
    assert decision["status"] == "UNRESOLVED"
    assert decision["sizing_status"] == "CONTRADICTED"
    assert decision["compatibility_status"] == "CONTRADICTED"
    assert decision["total_street_contribution"] is None


def test_21_raise_to_is_distinct_from_incremental_amount():
    decision = derive_action_from_amounts(
        previous_street_contribution=100,
        current_bet=300,
        sizing_candidate=500,
        stack_delta=-400,
    )
    assert decision["semantic_type"].value == "RAISE_TO"
    assert decision["raise_to"] == 500
    assert decision["incremental_amount"] == 400


def test_22_call_all_in_comes_from_stack_exhaustion():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=None,
        stack_delta=-60,
        stack_before=60,
        stack_after=0,
    )
    assert decision["semantic_type"].value == "CALL_ALL_IN"


def test_23_raise_all_in_comes_from_stack_exhaustion():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=100,
        sizing_candidate=300,
        stack_delta=-300,
        stack_before=300,
        stack_after=0,
    )
    assert decision["semantic_type"].value == "RAISE_TO_ALL_IN"
    assert decision["raise_to"] == 300


def _certified_stack_decision(**kwargs):
    return derive_action_from_amounts(
        stack_evidence_certified=True,
        stack_scope="INDIVIDUAL_ACTION",
        stack_provenance="test_current_epoch_fresh_stack_ocr_pair",
        stack_confirmation_frame=20,
        **kwargs,
    )


def test_sizing_stack_a_raise_to_conflict_is_unresolved_without_replacement():
    decision = _certified_stack_decision(
        previous_street_contribution=500,
        current_bet=1_500,
        sizing_candidate=5_000,
        stack_delta=-1_500,
        stack_before=10_000,
        stack_after=8_500,
    )

    assert decision["semantic_type"] is None
    assert decision["compatibility_status"] == "CONTRADICTED"
    assert decision["expected_increment"] == 4_500
    assert decision["certified_stack_delta"] == -1_500
    assert decision["total_street_contribution"] is None
    assert decision["rejection_reason"] == "SIZING_CONTRADICTED_BY_CERTIFIED_STACK"


def test_sizing_stack_b_raise_to_compatible_uses_total_minus_contribution():
    decision = _certified_stack_decision(
        previous_street_contribution=500,
        current_bet=1_500,
        sizing_candidate=2_000,
        stack_delta=-1_500,
        stack_before=10_000,
        stack_after=8_500,
    )

    assert decision["semantic_type"].value == "RAISE_TO"
    assert decision["incremental_amount"] == 1_500
    assert decision["compatibility_status"] == "COMPATIBLE"


def test_sizing_stack_c_call_compatible_uses_amount_owed():
    decision = _certified_stack_decision(
        previous_street_contribution=0,
        current_bet=1_500,
        sizing_candidate=1_500,
        stack_delta=-1_500,
        stack_before=5_000,
        stack_after=3_500,
    )

    assert decision["semantic_type"].value == "CALL"
    assert decision["expected_increment"] == 1_500
    assert decision["compatibility_status"] == "COMPATIBLE"


def test_sizing_stack_d_normal_call_conflict_is_unresolved():
    decision = _certified_stack_decision(
        previous_street_contribution=0,
        current_bet=1_500,
        sizing_candidate=1_500,
        stack_delta=-500,
        stack_before=5_000,
        stack_after=4_500,
    )

    assert decision["semantic_type"] is None
    assert decision["action_type"] == "CALL"
    assert decision["compatibility_status"] == "CONTRADICTED"


def test_sizing_stack_e_short_all_in_call_is_compatible():
    decision = _certified_stack_decision(
        previous_street_contribution=0,
        current_bet=1_500,
        sizing_candidate=500,
        stack_delta=-500,
        stack_before=500,
        stack_after=0,
    )

    assert decision["semantic_type"].value == "CALL_ALL_IN"
    assert decision["incremental_amount"] == 500
    assert decision["compatibility_status"] == "COMPATIBLE"


def test_sizing_stack_f_bet_conflict_is_unresolved():
    decision = _certified_stack_decision(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=1_000,
        stack_delta=-500,
        stack_before=5_000,
        stack_after=4_500,
    )

    assert decision["semantic_type"] is None
    assert decision["action_type"] == "BET"
    assert decision["compatibility_status"] == "CONTRADICTED"


def test_sizing_stack_g_no_stack_evidence_does_not_reject_source_bet():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=1_000,
        stack_delta=None,
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["compatibility_status"] == "NO_STACK_EVIDENCE"


def test_sizing_stack_h_overlay_or_cached_stack_cannot_veto_source_bet():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=1_000,
        stack_delta=-500,
        stack_evidence_certified=False,
        stack_scope="NO_STACK_EVIDENCE",
        stack_provenance="overlay_or_cached_stack_roi",
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["incremental_amount"] == 1_000
    assert decision["compatibility_status"] == "NO_STACK_EVIDENCE"


def test_sizing_stack_j_multi_action_interval_is_batch_level_not_individual_veto():
    decision = derive_action_from_amounts(
        previous_street_contribution=500,
        current_bet=1_500,
        sizing_candidate=5_000,
        stack_delta=-1_500,
        stack_evidence_certified=True,
        stack_scope="BATCH_LEVEL_ONLY",
    )

    assert decision["semantic_type"].value == "RAISE_TO"
    assert decision["total_street_contribution"] == 5_000
    assert decision["compatibility_status"] == "BATCH_LEVEL_ONLY"


def test_sizing_stack_k_other_actor_delta_is_not_bound_to_candidate():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=1_000,
        stack_delta=-500,
        stack_evidence_certified=False,
        stack_scope="NO_STACK_EVIDENCE",
        stack_provenance="different_actor_seat",
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["total_street_contribution"] == 1_000


def test_sizing_stack_l_identity_mismatch_is_not_certified_for_veto():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=1_000,
        stack_delta=-500,
        stack_evidence_certified=False,
        stack_scope="NO_STACK_EVIDENCE",
        stack_provenance="identity_mismatch",
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["compatibility_status"] == "NO_STACK_EVIDENCE"


def test_actor_bound_source_numeric_plus_stack_is_not_replaced_by_aggregate_top():
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=None,
        stack_delta=-1_500,
        stack_before=10_000,
        stack_after=8_500,
        center_collected_pot_chips=3_000,
        top_live_pot_chips=6_000,
        pot_evidence_confident=True,
        source_numeric_candidate=1_500,
        source_numeric_action_type="BET",
        stack_evidence_certified=True,
        stack_scope="INDIVIDUAL_ACTION",
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["incremental_amount"] == 1_500
    assert decision["source"] == "source_numeric+stack"
    assert decision["compatibility_status"] == "COMPATIBLE"
    assert decision["pot_scope_status"] == "BATCH_LEVEL_ONLY"
    assert decision["contradictions"] == []


def test_current_epoch_fresh_stack_pair_blocks_conflicting_primary_admission():
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-current"
    hand["hand_start_stack_baseline"] = {
        "epoch_id": "epoch-current",
        "baseline_source": "current_epoch_hand_start_snapshot",
        "baseline_source_epoch": "epoch-current",
        "confidence": "high",
        "reconciled": True,
        "forced_bets_already_reflected": False,
        "seats": {
            1: {
                "nickname": "P1",
                "baseline_source": "current_epoch_hand_start_snapshot",
                "baseline_source_epoch": "epoch-current",
                "observed_visual_stack": 10_000,
                "confidence": "high",
                "carry_from_previous_hand": False,
            }
        },
    }
    first = _row(
        1,
        stacks={1: 10_000},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    second = _row(
        2,
        sizing={1: 5_000},
        stacks={1: 8_500},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    for frame, row in ((10, first), (20, second)):
        row["source_frame_index"] = frame
        row["merge_frame_pos"] = frame // 10
        row["stack_ocr_ran_by_seat"] = {1: True}
        row["stack_cache_reused_by_seat"] = {1: False}
        row["stack_confidence_by_seat"] = {1: 0.5}

    _, report, events = _run([first, second], hand=hand)

    assert events == []
    waiting = report["waiting_states"][-1]
    assert waiting["primary_path_status"] == "SIZING_UNRESOLVED"
    assert waiting["compatibility_status"] == "CONTRADICTED"
    assert waiting["expected_increment"] == 5_000
    assert waiting["certified_stack_delta"] == -1_500
    assert waiting["rejection_reason"] == "SIZING_CONTRADICTED_BY_CERTIFIED_STACK"


def test_24_stale_chat_cannot_create_duplicate_primary_event():
    chat_call = _event("calls", "P1", 1, 100)
    hand = _hand(chat={"preflop": [chat_call, deepcopy(chat_call)]})
    _, report, events = _run([_row(1, sizing={1: 100})], hand=hand)
    assert len(events) == 1
    assert report["stale_chat_betting_events_ignored"] == 1
    assert report["duplicate_betting_events"] == 0


def test_25_chat_contradiction_does_not_overwrite_visual_math():
    hand = _hand(chat={"preflop": [_event("raises_to", "P1", 1, 300)]})
    _, report, events = _run([_row(1, sizing={1: 100}, stack_delta={1: -100})], hand=hand)
    assert events[0]["semantic_action"] == "CALL"
    assert events[0]["chat_hint"]["status"] == "CONTRADICTION"
    assert report["chat_contradictions"] == 1


def test_visible_top_and_confident_center_correct_h4_bad_sizing_before_model_apply():
    _, report, events = _run_after_closed_preflop(
        [_row(1, street="flop", sizing={2: 11_596}, center_pot=3_191, top_pot=4_787)]
    )
    assert events[0]["semantic_action"] == "BET"
    assert events[0]["raw_sizing_ocr"] == 11_596
    assert events[0]["sizing_status"] == "CONTRADICTED"
    assert events[0]["total_street_contribution"] == 1_596
    assert report["sizing_candidates_corrected_by_live_pot"] == 1


def test_contradictory_expected_observation_is_not_replayed_with_later_change():
    _, report, events = _run(
        [_row(1, stack_delta={1: -150, 2: -100})]
    )
    assert events == []
    assert report["illegal_transitions"] == 1
    assert report["unresolved_actions"] == 1


def test_numeric_sizing_ocr_normalizes_grouped_chip_examples_conservatively():
    parser = FrameParser(use_ocr_stub=True)
    values = [
        parser._normalize_stack_numeric_candidate(text, "stack_chips")[0]
        for text in ("150", "600", "1 500", "1 596")
    ]
    assert values == [150.0, 600.0, 1500.0, 1596.0]
    assert parser._sizing_numeric_grouping_valid("1 596") is True
    assert parser._sizing_numeric_grouping_valid("700 2.") is False


def test_h1_delayed_stack_confirmation_recovers_two_calls_after_bad_sizing():
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    chat_call = _event("calls", "P3", 3, 1_415)
    chat_call["source"] = {"source_frame_index": 20, "merge_frame_pos": 2}
    hand["flop_events"] = [chat_call]
    rows = [
        _row(1, street="flop", sizing={2: 1_415}, stack_delta={2: -1_415}),
        _row(2, street="flop", sizing={3: 11_415}, stack_delta={3: 0}),
        _row(
            3,
            street="flop",
            sizing={1: 1_415},
            stack_delta={3: -1_415, 1: 0},
        ),
    ]
    rows[1].update({"source_frame_index": 20, "merge_frame_pos": 2})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert [event["semantic_action"] for event in events] == ["BET", "CALL", "CALL"]
    assert [event["incremental_amount"] for event in events] == [1_415, 1_415, 1_415]
    assert all(event["primary_path_status"] == "PRIMARY_ACCEPTED" for event in events)
    unresolved = next(
        row for row in report["waiting_states"] if row.get("source_frame_index") == 20
    )
    assert unresolved["primary_path_status"] == "SIZING_UNRESOLVED"
    assert unresolved["contradictions"][0]["code"] == (
        "sizing_contradicted_by_unchanged_stack_and_chat"
    )


def test_h7_preflop_sitout_does_not_block_later_stack_bet():
    hand = _hand()
    hand["starting_stack_normalization"] = {
        "seats": {2: {"seat_state": "SITOUT"}}
    }

    _, _, events = _run_after_closed_preflop(
        [_row(1, street="flop", stack_delta={2: 0, 3: -403})],
        hand=hand,
    )

    assert [(event["actor_seat"], event["semantic_action"]) for event in events] == [
        (3, "BET"),
    ]
    assert events[0]["incremental_amount"] == 403
    assert events[0]["evidence_source"] == "stack_delta"


def test_h6_invalid_grouping_is_diagnostic_only_and_never_creates_raise():
    row = _row(
        1,
        sizing={1: 700},
        stack_delta={1: 0},
        raw={1: "700 2."},
    )
    row.update({"source_frame_index": 6_120, "merge_frame_pos": 153})

    _, report, events = _run([row])

    assert events == []
    diagnostic = next(
        item
        for item in report["waiting_states"]
        if item.get("sizing_raw_text") == "700 2."
    )
    assert diagnostic["primary_path_status"] == "SIZING_UNRESOLVED"
    assert diagnostic["numeric_resolution_status"] == "INVALID_GROUPING"
    assert diagnostic["drop_reason"] == "invalid_numeric_grouping"


def _heads_up_hand(*, small_blind=175, big_blind=350):
    hand = _hand(seats=2, stacks={"P1": 20_000, "P2": 20_000})
    hand["blinds"] = {"small_blind": small_blind, "big_blind": big_blind}
    hand["forced_bets"] = [
        _event("posts_small_blind", "P1", 1, small_blind),
        _event("posts_big_blind", "P2", 2, big_blind),
    ]
    return hand


def _source_event(kind, actor, seat, amount, *, street, frame, merge):
    event = _event(kind, actor, seat, amount)
    event["street"] = street
    event["source"] = {
        "source_frame_index": frame,
        "merge_frame_pos": merge,
        "event_index": merge,
    }
    return event


def _batch_source_event(
    kind, actor, seat, amount, *, order, street="preflop", epoch=None
):
    event = _source_event(
        kind, actor, seat, amount, street=street, frame=20, merge=2
    )
    occurrence_id = f"batch-occurrence-{order}"
    event["action_occurrence_id"] = occurrence_id
    event["authoritative_epoch_id"] = epoch
    event["source"].update(
        {
            "action_occurrence_id": occurrence_id,
            "merge_event_pos": order,
            "event_index": 100 + order,
        }
    )
    return event


def _run_source_batch(events, *, top_pot=None, hand=None):
    target = deepcopy(hand or _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000}))
    target.setdefault("_internal", {})["all_events"] = list(events)
    row = _row(2, top_pot=top_pot)
    row.update({"source_frame_index": 20, "merge_frame_pos": 2})
    return _run([row], hand=target)


def test_ordered_source_batch_raise_then_call_uses_one_final_top():
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P2", 2, 250, order=2),
    ]

    _, report, primary = _run_source_batch(events, top_pot=700)

    assert [(row["semantic_action"], row["actor"], row["incremental_amount"]) for row in primary] == [
        ("RAISE_TO", "P1", 300),
        ("CALL", "P2", 250),
    ]
    assert report["source_action_batches_validated"] == 1
    assert report["source_actions_accepted_from_batches"] == 2


def test_ordered_source_batch_supports_three_actions_and_n_actions():
    three = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P2", 2, 250, order=2),
        _batch_source_event("calls", "P3", 3, 200, order=3),
    ]
    _, _, primary_three = _run_source_batch(three, top_pot=900)
    assert [row["actor"] for row in primary_three] == ["P1", "P2", "P3"]

    four = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P2", 2, 250, order=2),
        _batch_source_event("raises_to", "P3", 3, 700, order=3),
        _batch_source_event("calls", "P1", 1, 400, order=4),
    ]
    _, _, primary_four = _run_source_batch(four, top_pot=1_700)
    assert [row["actor"] for row in primary_four] == ["P1", "P2", "P3", "P1"]


def test_ordered_source_batch_reraise_updates_target_before_call():
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("raises_to", "P2", 2, 700, order=2),
        _batch_source_event("calls", "P3", 3, 600, order=3),
    ]

    _, report, primary = _run_source_batch(events, top_pot=1_700)

    assert [row.get("raise_to") for row in primary[:2]] == [300, 700]
    assert primary[2]["incremental_amount"] == 600
    diagnostic = report["source_action_batches"][0]
    assert [row["target_before"] for row in diagnostic["events"]] == [100, 300, 700]


def test_ordered_source_batch_missing_middle_action_is_not_invented():
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P3", 3, 200, order=3),
    ]

    _, report, primary = _run_source_batch(events, top_pot=900)

    assert primary == []
    diagnostic = report["source_action_batches"][0]
    assert diagnostic["batch_status"] == "PARTIAL_UNRESOLVED"
    assert diagnostic["rejection_reason"] == "source_actor_order_conflict"


def test_ordered_source_batch_illegal_second_action_rejects_dependent_tail():
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P2", 2, 100, order=2),
        _batch_source_event("calls", "P3", 3, 200, order=3),
    ]

    _, report, primary = _run_source_batch(events, top_pot=900)

    assert primary == []
    assert report["source_action_batches"][0]["rejection_reason"] == (
        "illegal_source_call_amount"
    )


def test_ordered_source_batch_preserves_same_frame_physical_order():
    raise_event = _batch_source_event("raises_to", "P1", 1, 300, order=1)
    call_event = _batch_source_event("calls", "P2", 2, 250, order=2)

    _, report, primary = _run_source_batch(
        [call_event, raise_event], top_pot=700
    )

    assert [row["actor"] for row in primary] == ["P1", "P2"]
    assert [row["merge_event_pos"] for row in report["source_action_batches"][0]["source_order"]] == [1, 2]


def test_ordered_source_batch_duplicate_occurrence_is_applied_once():
    raise_event = _batch_source_event("raises_to", "P1", 1, 300, order=1)
    call_event = _batch_source_event("calls", "P2", 2, 250, order=2)

    _, report, primary = _run_source_batch(
        [raise_event, deepcopy(raise_event), call_event], top_pot=700
    )

    assert len(primary) == 2
    assert report["source_actions_accepted_from_batches"] == 2

    _, replay_report, replay_primary = _run_source_batch(
        [raise_event, deepcopy(raise_event), call_event], top_pot=700
    )
    assert [
        (
            row["source_action_evidence"]["action_occurrence_id"],
            row["semantic_action"],
            row["actor"],
            row["incremental_amount"],
        )
        for row in replay_primary
    ] == [
        (
            row["source_action_evidence"]["action_occurrence_id"],
            row["semantic_action"],
            row["actor"],
            row["incremental_amount"],
        )
        for row in primary
    ]
    assert replay_report["source_action_batches"][0]["batch_id"] == (
        report["source_action_batches"][0]["batch_id"]
    )


def test_ordered_source_batch_does_not_cross_epoch_or_street():
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    hand["authoritative_epoch_id"] = "epoch-a"
    cross_epoch = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1, epoch="epoch-a"),
        _batch_source_event("calls", "P2", 2, 250, order=2, epoch="epoch-b"),
    ]
    _, epoch_report, epoch_primary = _run_source_batch(
        cross_epoch, top_pot=700, hand=hand
    )
    assert epoch_primary == []
    assert epoch_report["source_action_batches"][0]["rejection_reason"] == (
        "cross_epoch_source_batch"
    )

    cross_street = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("bets", "P2", 2, 250, order=2, street="flop"),
    ]
    _, street_report, street_primary = _run_source_batch(
        cross_street, top_pot=700
    )
    assert street_primary == []
    assert street_report["source_action_batches"][0]["rejection_reason"] == (
        "cross_street_source_batch"
    )


def test_ordered_source_batch_without_or_with_contradictory_top_stays_unresolved():
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("calls", "P2", 2, 250, order=2),
    ]

    _, no_top_report, no_top_primary = _run_source_batch(events)
    assert no_top_primary == []
    assert no_top_report["source_action_batches"][0]["rejection_reason"] == (
        "final_top_checkpoint_unavailable"
    )

    _, bad_top_report, bad_top_primary = _run_source_batch(events, top_pot=701)
    assert bad_top_primary == []
    assert bad_top_report["source_action_batches"][0]["batch_status"] == (
        "CONTRADICTED"
    )
    assert bad_top_report["source_action_batches"][0]["rejection_reason"] == (
        "final_top_checkpoint_mismatch"
    )


def test_h7_preflop_call_403_is_confirmed_after_flop_transition_once():
    hand = _hand(seats=3, stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    hand["blinds"] = {"small_blind": 175, "big_blind": 350}
    hand["forced_bets"] = [
        _event("posts_small_blind", "P2", 2, 175),
        _event("posts_big_blind", "P3", 3, 350),
    ]
    hand["starting_stack_normalization"] = {"displayed_ante_pool": 280}
    call = _source_event(
        "calls", "P3", 3, 403, street="preflop", frame=20, merge=2
    )
    # Production H7 keeps this source event in the all-event stream even when
    # legacy street assembly suppresses it from preflop_events.
    hand["_internal"] = {"all_events": [call]}
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -753}, top_pot=1_558),
        _row(2, top_pot=1_961, stack_delta={2: 0}),
        _row(3, street="flop", center_pot=1_961, top_pot=1_961),
        _row(
            4,
            street="flop",
            center_pot=1_961,
            top_pot=1_961,
            stack_delta={3: -403},
        ),
        _row(5, street="flop", stack_delta={3: 0}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run(rows, hand=hand)

    calls = [event for event in events if event["semantic_action"] == "CALL"]
    assert len(calls) == 1
    assert calls[0]["street"] == "preflop"
    assert calls[0]["incremental_amount"] == 403
    assert calls[0]["event_source_frame"] == 20
    assert calls[0]["confirmation_frame"] == 40
    assert calls[0]["cross_transition_confirmation"] is True
    assert calls[0]["binding_reason"] == (
        "delayed_stack_confirmation_of_previous_street_candidate"
    )
    assert report["cross_transition_confirmations"] == 1


def test_h7_delayed_call_does_not_create_phantom_flop_bet_403():
    hand = _heads_up_hand()
    call = _source_event(
        "calls", "P2", 2, 403, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -578}, top_pot=1_103),
        _row(2, top_pot=1_506),
        _row(3, street="flop", center_pot=1_506, top_pot=1_506),
        _row(4, street="flop", stack_delta={2: -403}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run(rows, hand=hand)

    assert not any(
        event["street"] == "flop"
        and event["semantic_action"] == "BET"
        and event["incremental_amount"] == 403
        for event in events
    )


def test_h4_preflop_call_300_keeps_event_time_when_confirmation_is_on_flop():
    hand = _heads_up_hand(small_blind=150, big_blind=300)
    call = _source_event(
        "calls", "P2", 2, 300, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 600}, stack_delta={1: -450}, top_pot=900),
        _row(2, top_pot=1_200),
        _row(3, street="flop", center_pot=1_200, top_pot=1_200),
        _row(4, street="flop"),
        _row(5, street="flop", stack_delta={2: -300}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run(rows, hand=hand)
    call_event = next(event for event in events if event["semantic_action"] == "CALL")

    assert call_event["street"] == "preflop"
    assert call_event["incremental_amount"] == 300
    assert call_event["event_source_frame"] == 20
    assert call_event["confirmation_frame"] == 50


def test_h4_flop_bet_and_delayed_call_remain_on_flop_not_turn():
    hand = _heads_up_hand(small_blind=150, big_blind=300)
    bet = _source_event("bets", "P2", 2, 798, street="flop", frame=10, merge=1)
    call = _source_event("calls", "P1", 1, 798, street="flop", frame=20, merge=2)
    hand["flop_events"] = [bet, call]
    rows = [
        _row(1, street="flop", center_pot=1_200, top_pot=1_998),
        _row(2, street="flop", top_pot=2_796),
        _row(3, street="turn", center_pot=2_796, top_pot=2_796, stack_delta={1: -798}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run_after_closed_preflop(rows, hand=hand)
    monetary = [
        (event["street"], event["semantic_action"], event["incremental_amount"])
        for event in events
        if event["incremental_amount"]
    ]

    assert monetary == [("flop", "BET", 798), ("flop", "CALL", 798)]
    assert not any(event["street"] == "turn" and event["incremental_amount"] for event in events)


def test_stale_physical_label_rebinds_exact_expected_action_to_authoritative_round():
    hand = _heads_up_hand(small_blind=150, big_blind=300)
    bet = _source_event("bets", "P2", 2, 798, street="flop", frame=10, merge=1)
    # The retained chat observation is exact, but its parser-local street is
    # stale. PRIMARY has already accepted FLOP before this synchronized row.
    call = _source_event(
        "calls", "P1", 1, 798, street="preflop", frame=20, merge=2
    )
    hand["flop_events"] = [bet]
    hand["preflop_events"] = [call]
    rows = [
        _row(1, street="flop", center_pot=1_200, top_pot=1_998),
        _row(2, street="flop", top_pot=2_796, stack_delta={1: -798}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run_after_closed_preflop(rows, hand=hand)
    call_event = next(event for event in events if event["semantic_action"] == "CALL")

    assert call_event["actor"] == "P1"
    assert call_event["actor_seat"] == 1
    assert call_event["street"] == "flop"
    assert call_event["observed_source_street"] == "preflop"
    assert call_event["binding_reason"] == (
        "authoritative_current_round_source_rebind"
    )
    assert call_event["source_action_evidence"][
        "logical_street_binding_source"
    ] == "AUTHORITATIVE_CURRENT_BETTING_ROUND"


def test_stale_street_label_does_not_rebind_by_skipping_pending_actor():
    hand = _hand(seats=3, stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    stale = _source_event(
        "bets", "P3", 3, 400, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [stale]
    rows = [
        _row(1, street="flop"),
        _row(2, street="flop", top_pot=1_000, stack_delta={2: 0}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run_after_closed_preflop(rows, hand=hand)

    assert not any(
        event.get("binding_reason") == "authoritative_current_round_source_rebind"
        for event in events
    )


def test_real_current_street_bet_competes_and_is_not_rebound_backward():
    hand = _heads_up_hand()
    call = _source_event(
        "calls", "P2", 2, 403, street="preflop", frame=20, merge=2
    )
    flop_bet = _source_event("bets", "P2", 2, 400, street="flop", frame=30, merge=3)
    hand["preflop_events"] = [call]
    hand["flop_events"] = [flop_bet]
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -578}, top_pot=1_103),
        _row(
            2,
            top_pot=1_506,
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(3, street="flop", top_pot=1_906, stack_delta={2: -400}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run(rows, hand=hand)

    assert not any(event["semantic_action"] == "CALL" for event in events)
    assert not any(event["street"] == "flop" for event in events)
    assert report["final_state"]["street"] == "preflop"
    assert any(
        row.get("drop_reason") == "competing_current_street_action"
        for row in report["waiting_states"]
    )
    assert any(
        row.get("primary_path_status") == "REJECTED_PREVIOUS_ROUND_OPEN"
        for row in report["waiting_states"]
    )


def test_no_previous_source_candidate_means_no_cross_street_reassignment():
    hand = _heads_up_hand()
    rows = [
        _row(1, street="preflop"),
        _row(2, street="flop", stack_delta={2: -403}),
    ]

    _, report, events = _run(rows, hand=hand)

    assert report["cross_transition_confirmations"] == 0
    assert all(not event.get("cross_transition_confirmation") for event in events)
    assert not any(event["street"] == "flop" for event in events)
    assert report["final_state"]["street"] == "preflop"
    assert report["street_transition_observations"][0]["decision"] == (
        "REJECTED_PREVIOUS_ROUND_OPEN"
    )


def test_actor_mismatch_rejects_cross_transition_confirmation():
    hand = _heads_up_hand()
    call = _source_event(
        "calls", "P2", 2, 403, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -578}, top_pot=1_103),
        _row(2, top_pot=1_506),
        _row(3, street="flop", stack_delta={1: -403, 2: 0}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run(rows, hand=hand)

    assert report["cross_transition_confirmations"] == 0
    assert not any(event["semantic_action"] == "CALL" for event in events)
    assert any(
        row.get("drop_reason") == "actor_mismatch"
        for row in report["waiting_states"]
    )


def test_amount_mismatch_rejects_cross_transition_confirmation():
    hand = _heads_up_hand()
    call = _source_event(
        "calls", "P2", 2, 403, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -578}, top_pot=1_103),
        _row(2, top_pot=1_506),
        _row(3, street="flop", stack_delta={2: -400}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run(rows, hand=hand)

    assert report["cross_transition_confirmations"] == 0
    assert not any(event["semantic_action"] == "CALL" for event in events)
    assert any(
        row.get("drop_reason") == "amount_mismatch"
        for row in report["waiting_states"]
    )


def test_old_pending_candidate_expires_before_late_stack_delta():
    hand = _heads_up_hand()
    call = _source_event(
        "calls", "P2", 2, 403, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 753}, stack_delta={1: -578}, top_pot=1_103),
        _row(2, top_pot=1_506),
        _row(3, street="flop"),
        _row(4, street="flop"),
        _row(5, street="flop"),
        _row(6, street="flop"),
        _row(7, street="flop"),
        _row(8, street="flop", stack_delta={2: -403}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run(rows, hand=hand)

    assert report["cross_transition_confirmations"] == 0
    assert report["expired_pending_candidates"] == 1
    assert not any(event["semantic_action"] == "CALL" for event in events)


def test_source_candidate_can_follow_existing_legal_zero_contribution_path():
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    call = _source_event(
        "calls", "P3", 3, 200, street="preflop", frame=20, merge=2
    )
    hand["preflop_events"] = [call]
    rows = [
        _row(1, sizing={1: 300}, stack_delta={1: -300}, top_pot=450),
        _row(2, top_pot=650, stack_delta={2: 0}),
        _row(3, street="flop"),
        _row(4, street="flop", stack_delta={3: -200}),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, _, events = _run(rows, hand=hand)

    assert any(
        event["actor"] == "P2" and event["semantic_action"] == "FOLD"
        for event in events
    )
    call_event = next(event for event in events if event["semantic_action"] == "CALL")
    assert call_event["actor"] == "P3"
    assert call_event["street"] == "preflop"
    assert call_event["cross_transition_confirmation"] is True


def test_h5_current_epoch_stack_baseline_recovers_real_700_and_2100_raises():
    names = {
        1: "garrik", 2: "filnv", 3: "katrinwow163", 4: "poluytrewq",
        5: "aleshka314917", 6: "kaptblrabho", 7: "igracica", 8: "buddist1",
    }
    observed = {
        1: 27665, 2: 27296, 3: 7, 4: 12951,
        5: 12255, 6: 13320, 7: 14275, 8: 16866,
    }
    hand = {
        "authoritative_epoch_id": "H5",
        "seat_map": names,
        "active_players_at_hand_start": list(names.values()),
        "starting_stacks": {
            **{names[seat]: value for seat, value in observed.items()},
            "garrik": 27840,
            "filnv": 27646,
        },
        "blinds": {"small_blind": 175, "big_blind": 350},
        "forced_bets": [
            _event("posts_small_blind", "garrik", 1, 175),
            _event("posts_big_blind", "filnv", 2, 350),
        ],
        "preflop_events": [], "flop_events": [],
        "turn_events": [], "river_events": [],
        "hand_start_stack_baseline": {
            "forced_bets_already_reflected": True,
            "seats": {
                seat: {
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "baseline_source_epoch": "H5",
                    "observed_visual_stack": value,
                    "confidence": "high",
                }
                for seat, value in observed.items()
            }
        },
    }
    after_700 = dict(observed)
    after_700[5] -= 700
    after_2100 = dict(after_700)
    after_2100[2] -= 1750

    _, report, events = _run(
        [
            _row(250, stacks=after_700, top_pot=1505),
            _row(268, stacks=after_2100, top_pot=3255),
        ],
        hand=hand,
    )

    raises = [
        (row["actor"], row["raise_to"])
        for row in events
        if row.get("semantic_action") == "RAISE_TO"
    ]
    assert raises == [("aleshka314917", 700), ("filnv", 2100)]
    assert not any(
        row.get("actor") == "garrik" and row.get("raise_to") == 3151
        for row in events
    )
    assert report["stack_baselines_seeded"] == 8


def test_previous_epoch_stack_baseline_is_not_seeded_into_current_epoch():
    hand = _hand()
    hand["authoritative_epoch_id"] = "new"
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            1: {
                "baseline_source": "current_epoch_hand_start_snapshot",
                "baseline_source_epoch": "old",
                "observed_visual_stack": 1000,
                "confidence": "high",
            }
        }
    }

    _, report, events = _run([_row(1, stacks={1: 900})], hand=hand)

    assert report["stack_baselines_seeded"] == 0
    assert events == []


def test_later_stack_confirmation_does_not_rewrite_hand_start_baseline():
    hand = _hand()
    hand["authoritative_epoch_id"] = "current"
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            1: {
                "baseline_source": "current_epoch_hand_start_snapshot",
                "baseline_source_epoch": "current",
                "observed_visual_stack": 1000,
                "baseline_value": 1000,
                "confidence": "high",
            }
        }
    }

    target, _, events = _run(
        [_row(1, stacks={1: 900}), _row(2, stacks={1: 800})],
        hand=hand,
    )

    assert sum(row.get("actor") == "P1" for row in events) == 1
    assert target["hand_start_stack_baseline"]["seats"][1]["baseline_value"] == 1000


def test_certified_baseline_rejects_sizing_only_action_with_unchanged_stack():
    hand = _hand()
    hand["authoritative_epoch_id"] = "current"
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            1: {
                "baseline_source": "current_epoch_hand_start_snapshot",
                "baseline_source_epoch": "current",
                "observed_visual_stack": 1000,
                "confidence": "high",
            }
        },
    }

    _, _, events = _run(
        [_row(1, sizing={1: 300}, stacks={1: 1000})],
        hand=hand,
    )

    assert events == []


def test_stack_overlay_band_is_unavailable_and_not_exported_as_a_stack():
    parser = FrameParser(use_ocr_stub=True)
    ordinary_stack_roi = np.zeros((32, 190, 3), dtype=np.uint8)
    overlay_stack_roi = ordinary_stack_roi.copy()
    overlay_stack_roi[8:26, :] = (205, 205, 205)
    payout_overlay_roi = ordinary_stack_roi.copy()
    payout_overlay_roi[8:26, :] = (0, 190, 210)

    assert parser._is_stack_roi_occluded(ordinary_stack_roi) is False
    assert parser._is_stack_roi_occluded(overlay_stack_roi) is True
    assert parser._is_stack_roi_occluded(payout_overlay_roi) is True

    frame = FrameResult(
        seats=[
            SeatInfo(
                seat_no=2,
                stack_visible=False,
                stack_trusted=False,
                stack_state_reason="stack_overlay_occluded",
            )
        ]
    )
    snapshot, _ = _build_snapshot_from_frame(
        frame=frame,
        frame_pos=0,
        roi_runtime={},
        ocr=None,
    )
    assert snapshot["stack_chips_by_seat"] == {}
    assert snapshot["stack_observation_state_by_seat"] == {
        2: "STACK_OVERLAY_CONTAMINATED"
    }


def test_source_candidate_is_confirmed_by_stack_change_after_overlay_gap():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=20, merge=2
    )
    hand["flop_events"] = [bet]
    rows = [
        _row(1, street="flop", stacks={2: 10_000}),
        _row(
            2,
            street="flop",
            top_pot=4_400,
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(
            3,
            street="flop",
            stacks={2: 7_000},
            stack_states={2: "VALID_STACK_OBSERVATION"},
        ),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert [(event["actor_seat"], event["semantic_action"]) for event in events] == [
        (2, "BET")
    ]
    assert events[0]["incremental_amount"] == 3_000
    assert report["delayed_occlusion_confirmations"] == 1


def test_stack_change_after_overlay_without_source_does_not_create_action():
    rows = [
        _row(1, street="flop", stacks={2: 10_000}),
        _row(
            2,
            street="flop",
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(
            3,
            street="flop",
            stacks={2: 7_000},
            stack_states={2: "VALID_STACK_OBSERVATION"},
        ),
    ]

    _, report, events = _run_after_closed_preflop(rows, hand=_heads_up_hand())

    assert events == []
    assert report["unresolved_occlusion_deltas"] == 1
    assert any(
        row.get("drop_reason") == "source_action_required_after_stack_occlusion"
        for row in report["waiting_states"]
    )


def test_large_certified_stack_change_without_overlay_remains_usable():
    rows = [
        _row(1, street="flop", stacks={2: 10_000}),
        _row(
            2,
            street="flop",
            stacks={2: 7_000},
            stack_states={2: "VALID_STACK_OBSERVATION"},
        ),
    ]

    _, _, events = _run_after_closed_preflop(rows, hand=_heads_up_hand())

    assert [(event["semantic_action"], event["incremental_amount"]) for event in events] == [
        ("BET", 3_000)
    ]


def test_sizing_from_stack_occluding_overlay_waits_without_source_candidate():
    row = _row(
        1,
        street="flop",
        sizing={2: 3_000},
        stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
    )

    _, report, events = _run_after_closed_preflop([row], hand=_heads_up_hand())

    assert events == []
    assert report["occluded_sizing_candidates_deferred"] == 1


def test_pending_source_rejects_other_actor_change_after_overlay():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=20, merge=2
    )
    hand["flop_events"] = [bet]
    rows = [
        _row(1, street="flop", stacks={1: 10_000, 2: 10_000}),
        _row(
            2,
            street="flop",
            top_pot=4_400,
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(
            3,
            street="flop",
            stacks={1: 7_000, 2: 10_000},
            stack_states={1: "VALID_STACK_OBSERVATION", 2: "VALID_STACK_OBSERVATION"},
        ),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert not any(
        event["actor_seat"] == 2
        and event["semantic_action"] == "BET"
        and event["incremental_amount"] == 3_000
        for event in events
    )
    assert any(
        row.get("drop_reason") == "actor_mismatch"
        for row in report["waiting_states"]
    )


def test_overlay_bridge_state_does_not_cross_hand_reconstruction_boundary():
    first_hand = _heads_up_hand()
    pending_bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=20, merge=2
    )
    first_hand["flop_events"] = [pending_bet]
    first_rows = [
        _row(1, street="flop", stacks={2: 10_000}),
        _row(
            2,
            street="flop",
            top_pot=3_525,
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        ),
    ]
    for merge, row in enumerate(first_rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})
    _run_after_closed_preflop(first_rows, hand=first_hand)

    _, report, events = _run_after_closed_preflop(
        [
            _row(
                1,
                street="flop",
                stacks={2: 7_000},
                stack_states={2: "VALID_STACK_OBSERVATION"},
            )
        ],
        hand=_heads_up_hand(),
    )

    assert events == []
    assert report["delayed_occlusion_confirmations"] == 0


def test_pending_source_times_out_during_overlay_and_is_not_late_fused():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=20, merge=2
    )
    hand["flop_events"] = [bet]
    rows = [_row(1, street="flop", stacks={2: 10_000})]
    rows.extend(
        _row(
            float(merge),
            street="flop",
            top_pot=4_400 if merge == 2 else None,
            stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
        )
        for merge in range(2, 8)
    )
    rows.append(
        _row(
            8,
            street="flop",
            stacks={2: 7_000},
            stack_states={2: "VALID_STACK_OBSERVATION"},
        )
    )
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert events == []
    assert report["expired_pending_candidates"] == 1
    assert report["unresolved_occlusion_deltas"] == 1

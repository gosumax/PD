from __future__ import annotations

from copy import deepcopy

import numpy as np

from app.inference.table_anchors import _build_snapshot_from_frame
from app.models.frame_record import FrameResult, SeatInfo
from app.poker.primary_betting import (
    PrimaryBettingReconstructor,
    _latest_terminal_evidence_cluster,
    _model_stacks_before_reflected_forced_bets,
    apply_primary_betting_reconstruction,
    derive_action_from_amounts,
    reconcile_primary_betting_after_canonical_inference,
)
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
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


def test_unresolved_source_batch_action_is_not_admitted_to_primary():
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": None, "B": None},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    before = deepcopy(model.public())
    unresolved_probe = model.apply(SemanticType.BET_ALL_IN, "A", 50)
    assert unresolved_probe.status is ValidationStatus.UNRESOLVED
    assert model.public() == before
    actions = [
        {
            "candidate_id": "all-in-without-stack-proof",
            "event_type": "bets",
            "actor": "A",
            "actor_seat": 1,
            "amount": 50,
            "status_flag": "all_in",
            "source_street": "flop",
            "event_source_frame": 10,
            "event_source_merge_pos": 10,
            "source_order": {"stream_position": 0},
            "source": {},
        },
        {
            "candidate_id": "later-fold",
            "event_type": "folds",
            "actor": "B",
            "actor_seat": 2,
            "amount": 0,
            "source_street": "flop",
            "event_source_frame": 10,
            "event_source_merge_pos": 10,
            "source_order": {"stream_position": 1},
            "source": {},
        },
    ]

    result = PrimaryBettingReconstructor._reconcile_source_action_batch(
        actions,
        model=model,
        player_to_seat={"A": 1, "B": 2},
        current_street="flop",
        row={
            "source_frame_index": 10,
            "merge_frame_pos": 10,
            "pot_top_status": "VISIBLE",
            "pot_top_observed_chips": 50,
            "pot_top_raw_text": "50",
        },
        row_time=1.0,
        unattributed_ante=0,
        consumed_source_candidates=set(),
        authoritative_epoch_id="",
        interval_start_frame=0,
    )

    assert result is not None
    assert result["candidates"] == []
    assert result["diagnostic"]["batch_status"] == "UNRESOLVED"
    assert (
        result["diagnostic"]["rejection_reason"]
        == "source_action_rules_not_supported"
    )
    attempted = result["diagnostic"]["events"][0]
    assert attempted["legality"] == ValidationStatus.UNRESOLVED.value
    assert attempted["unresolved"][0]["code"] == "all_in_stack_unknown"
    assert model.public() == before


def _run(rows, *, hand=None):
    target = deepcopy(hand or _hand())
    report = apply_primary_betting_reconstruction(target, anchors=rows)
    return target, report, report["events"]


def _sitout_hand(*, seat: int, seats: int = 3):
    hand = _hand(seats=seats)
    hand["starting_stacks"].pop(hand["seat_map"][seat], None)
    hand["starting_stack_normalization"] = {
        "seats": {
            seat: {
                "seat_state": "SITOUT",
                "math_seed": None,
                "stack_reason": "sitout_overlay",
            }
        }
    }
    return hand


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


def test_08_check_vs_fold_stays_unresolved_when_later_actor_alone_cannot_distinguish():
    _, report, events = _run_after_closed_preflop(
        [_row(1, street="flop", sizing={3: 200}, stack_delta={2: 0})]
    )
    assert events == []
    unresolved = next(
        row
        for row in report["waiting_states"]
        if row.get("state") == "MISSING_ACTION_HYPOTHESES_UNRESOLVED"
    )
    assert unresolved["expected_actor_seat"] == 2
    assert unresolved["surviving_candidates"] == ["FOLD", "CHECK"]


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


def test_13_multiway_zero_delta_does_not_guess_checks_before_bet():
    _, report, events = _run_after_closed_preflop(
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
    assert events == []
    unresolved = [
        row
        for row in report["waiting_states"]
        if row.get("state") == "MISSING_ACTION_HYPOTHESES_UNRESOLVED"
    ]
    assert unresolved[0]["expected_actor_seat"] == 3
    assert unresolved[0]["surviving_candidates"] == ["FOLD", "CHECK"]


def test_14_folded_seat_is_removed_from_later_monitoring():
    rows = [
        _row(1, sizing={2: 200}, stack_delta={1: 0}),
        _row(2, sizing={3: 200}),
        _row(3, street="flop"),
    ]
    _, report, _ = _run(rows)
    assert 1 not in report["monitored_seats_postflop"]["flop"]


def test_non_betting_reward_overlay_cannot_become_action_sizing_or_stack_delta():
    row = _row(
        1,
        sizing={1: 2_250},
        stack_delta={1: -2_250},
    )
    row["table_visual_events"] = [
        {
            "event_type": "KNOCKOUT_BOUNTY_REWARD",
            "frame_index": 1,
            "raw_text": "2250",
            "numeric_value": 2_250,
            "affected_seats": [1],
            "excludes_betting_sizing": True,
            "excludes_stack_reconstruction": True,
            "occurrence_id": "reward:1",
        }
    ]

    _, report, events = _run([row])

    assert events == []
    assert report["sizing_candidates_quarantined"] == 1
    assert report["stack_evidence_quarantined"] == 1
    diagnostic = next(
        row
        for row in report["waiting_states"]
        if row.get("state") == "NON_BETTING_OVERLAY_QUARANTINE"
    )
    assert diagnostic["sizing_candidates"] == {1: 2_250}
    assert diagnostic["drop_reason"] == "numeric_overlay_is_not_betting_action"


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


def test_stack_delta_larger_than_authoritative_remaining_stack_is_diagnostic_only():
    decision = derive_action_from_amounts(
        previous_street_contribution=125,
        current_bet=250,
        sizing_candidate=None,
        stack_delta=-40_507,
        stack_before=44_507,
        stack_after=4_000,
        available_stack=4_500,
        stack_evidence_certified=False,
        stack_scope="NO_STACK_EVIDENCE",
        stack_provenance="no_independent_stack_pair",
    )

    assert decision["semantic_type"] is None
    assert decision["status"] == "UNRESOLVED"
    assert decision["stack_status"] == "CONTRADICTED"
    assert decision["rejection_reason"] == "STACK_DELTA_EXCEEDS_AUTHORITATIVE_REMAINING_STACK"
    assert decision["contradictions"] == [{
        "code": "stack_delta_exceeds_authoritative_remaining_stack",
        "stack_derived_increment": 40_507,
        "authoritative_remaining_stack": 4_500,
        "stack_before_observation": 44_507,
        "stack_after_observation": 4_000,
        "stack_provenance": "no_independent_stack_pair",
    }]


def test_impossible_same_row_stack_delta_cannot_create_primary_action():
    hand = _hand(stacks={"P1": 500, "P2": 1_000, "P3": 1_000})
    _, report, events = _run(
        [_row(1, stack_delta={1: -5_000})],
        hand=hand,
    )

    assert events == []
    diagnostic = next(
        row
        for row in report["waiting_states"]
        if row.get("expected_actor") == "P1"
    )
    assert diagnostic["drop_reason"] == "numeric_or_physical_evidence_unresolved"
    assert diagnostic["rejection_reason"] == "STACK_DELTA_EXCEEDS_AUTHORITATIVE_REMAINING_STACK"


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


def test_exact_source_and_live_pot_override_conflicting_sizing_ocr() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=1_415,
        sizing_candidate=11_415,
        sizing_confidence=0.87,
        center_collected_pot_chips=2_830,
        top_live_pot_chips=5_660,
        other_outstanding_bets_chips=1_415,
        pot_evidence_confident=True,
        source_numeric_candidate=1_415,
        source_numeric_action_type="CALL",
        source_numeric_exact_pot_validated=True,
    )

    assert decision["semantic_type"].value == "CALL"
    assert decision["incremental_amount"] == 1_415
    assert decision["source"] == "source_numeric+exact_pot"
    assert decision["sizing_status"] == "CONTRADICTED"


def test_exact_source_checkpoint_overrides_sizing_when_center_confidence_is_weak() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=1_415,
        sizing_candidate=11_415,
        center_collected_pot_chips=2_830,
        top_live_pot_chips=5_660,
        other_outstanding_bets_chips=1_415,
        pot_evidence_confident=False,
        source_numeric_candidate=1_415,
        source_numeric_action_type="CALL",
        source_numeric_exact_pot_validated=True,
    )

    assert decision["semantic_type"].value == "CALL"
    assert decision["incremental_amount"] == 1_415
    assert decision["source_amount"] == 1_415
    assert decision["raw_sizing_ocr"] == 11_415


def test_transient_stack_drop_is_vetoed_by_unchanged_visible_pot_checkpoint() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=None,
        stack_delta=-14_908,
        stack_before=14_985,
        stack_after=77,
        center_collected_pot_chips=5_945,
        top_live_pot_chips=5_945,
        exact_visible_pot_checkpoint=True,
        stack_evidence_certified=True,
        stack_scope="INDIVIDUAL_ACTION",
    )

    assert decision["semantic_type"] is None
    assert decision["stack_status"] == "CONTRADICTED"
    assert decision["contradictions"][0]["code"] == (
        "stack_delta_contradicted_by_unchanged_visible_pot_checkpoint"
    )


def test_stack_drop_remains_available_without_synchronized_pot_checkpoint() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=None,
        stack_delta=-200,
        stack_before=1_000,
        stack_after=800,
        center_collected_pot_chips=500,
        top_live_pot_chips=500,
        exact_visible_pot_checkpoint=False,
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["incremental_amount"] == 200


def test_batch_top_does_not_replace_actor_bound_source_and_stack_pair() -> None:
    decision = derive_action_from_amounts(
        previous_street_contribution=0,
        current_bet=0,
        sizing_candidate=None,
        stack_delta=-1_500,
        stack_before=16_485,
        stack_after=14_985,
        center_collected_pot_chips=2_945,
        top_live_pot_chips=5_945,
        pot_evidence_confident=True,
        source_numeric_candidate=1_500,
        source_numeric_action_type="BET",
        stack_evidence_certified=True,
        stack_scope="BATCH_LEVEL_ONLY",
    )

    assert decision["semantic_type"].value == "BET"
    assert decision["incremental_amount"] == 1_500
    assert decision["source"] == "source_numeric+stack"
    assert decision["pot_scope_status"] == "BATCH_LEVEL_ONLY"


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
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    _, report, events = _run_after_closed_preflop(
        [_row(1, street="flop", sizing={2: 11_596}, center_pot=3_191, top_pot=4_787)],
        hand=hand,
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


def test_transition_source_suffix_bridges_passive_action_with_exact_final_pot():
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    hand["preflop_events"] = [
        _source_event(
            "folds", "P2", 2, None, street="preflop", frame=20, merge=2
        ),
        _source_event(
            "calls", "P3", 3, 200, street="preflop", frame=30, merge=3
        ),
    ]
    opening = _row(1, sizing={1: 300})
    opening.update({"source_frame_index": 10, "merge_frame_pos": 1})
    transition = _row(4, street="flop", top_pot=650)
    transition.update({"source_frame_index": 40, "merge_frame_pos": 4})

    _, report, primary = _run([opening, transition], hand=hand)

    assert [row["semantic_action"] for row in primary] == [
        "RAISE_TO",
        "FOLD",
        "CALL",
    ]
    assert [row["actor"] for row in primary] == ["P1", "P2", "P3"]
    assert report["transition_source_suffix_batches_validated"] == 1
    diagnostic = report["source_action_batches"][-1]
    assert diagnostic["binding_scope"] == "physical_transition_source_suffix"
    assert diagnostic["round_closed_after_batch"] is True
    assert diagnostic["predicted_final_top"] == 650
    assert diagnostic["observed_final_top"] == 650


def test_actor_ordered_passive_source_is_applied_before_a_later_gap() -> None:
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    hand["preflop_events"] = [
        _source_event(
            "folds", "P1", 1, None, street="preflop", frame=20, merge=2
        )
    ]
    unchanged_top = _row(2, top_pot=150)
    unchanged_top.update({"source_frame_index": 20, "merge_frame_pos": 2})

    _, report, primary = _run([unchanged_top], hand=hand)

    assert [(row["actor"], row["semantic_action"]) for row in primary] == [
        ("P1", "FOLD")
    ]
    assert primary[0]["binding_reason"] == (
        "actor_ordered_passive_source_exact_top"
    )
    assert report["passive_source_actions_accepted"] == 1
    # A later unresolved responder is still explicit; it cannot erase the
    # already validated prefix or move the lifecycle back to P1.
    assert report["final_state"]["next_actor"] == "P2"


def test_transition_sequence_uses_unanchored_derived_passive_without_fake_time() -> None:
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000})
    missing_fold = _event("folds", "P2", 2, None)
    missing_fold.update(
        {
            "street": "preflop",
            "inferred": True,
            "inferred_reason": (
                "missing_preflop_fold_between_confirmed_active_actions"
            ),
            "legality_status": "ACCEPTED",
            "source": {},
        }
    )
    hand["preflop_events"] = [
        _source_event(
            "raises_to", "P1", 1, 300, street="preflop", frame=10, merge=1
        ),
        missing_fold,
        _source_event(
            "calls", "P3", 3, 200, street="preflop", frame=30, merge=3
        ),
    ]
    no_exact_checkpoint = _row(1)
    no_exact_checkpoint.update({"source_frame_index": 10, "merge_frame_pos": 1})
    transition = _row(4, street="flop", top_pot=650)
    transition.update({"source_frame_index": 40, "merge_frame_pos": 4})

    _, report, primary = _run(
        [no_exact_checkpoint, transition],
        hand=hand,
    )

    assert [row["semantic_action"] for row in primary] == [
        "RAISE_TO",
        "FOLD",
        "CALL",
    ]
    assert [row["actor"] for row in primary] == ["P1", "P2", "P3"]
    derived_bridge = primary[1]
    assert derived_bridge["source_frame_index"] is None
    assert derived_bridge["source_action_evidence"]["canonical_unanchored"] is True
    assert report["transition_source_suffix_batches_validated"] == 1
    assert report["street_transitions_applied"] == 1
    assert not any(
        slot.get("blocker") and slot.get("street") == "preflop"
        for slot in report["mandatory_missing_action_slots"]
    )
    assert report["betting_round_completion_audit"]["preflop"][
        "round_closed"
    ] is True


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


def test_ordered_source_batch_accepts_short_call_all_in_equal_to_remaining_stack():
    hand = _hand(stacks={"P1": 20_000, "P2": 20_000, "P3": 300})
    events = [
        _batch_source_event("raises_to", "P1", 1, 500, order=1),
        _batch_source_event("calls", "P2", 2, 450, order=2),
        _batch_source_event("calls_all_in", "P3", 3, 200, order=3),
    ]

    _, report, primary = _run_source_batch(events, top_pot=1_300, hand=hand)

    assert [row["semantic_action"] for row in primary] == [
        "RAISE_TO",
        "CALL",
        "CALL_ALL_IN",
    ]
    assert primary[-1]["incremental_amount"] == 200
    assert report["source_action_batches"][0]["batch_status"] == "VALIDATED"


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


def test_late_invalid_source_action_does_not_rollback_legal_response_prefix():
    hand = _hand(
        seats=4,
        stacks={"P1": 20_000, "P2": 20_000, "P3": 20_000, "P4": 20_000},
    )
    events = [
        _batch_source_event("raises_to", "P1", 1, 300, order=1),
        _batch_source_event("folds", "P2", 2, None, order=2),
        _batch_source_event("folds", "P3", 3, None, order=3),
        # P4 is still the required responder, so this late P1 line is invalid.
        _batch_source_event("calls", "P1", 1, 200, order=4),
    ]

    _, report, primary = _run_source_batch(events, top_pot=450, hand=hand)

    assert [(row["actor"], row["semantic_action"]) for row in primary] == [
        ("P1", "RAISE_TO"),
        ("P2", "FOLD"),
        ("P3", "FOLD"),
    ]
    diagnostic = report["source_action_batches"][0]
    assert diagnostic["batch_status"] == "PARTIAL_UNRESOLVED"
    assert diagnostic["rejection_reason"] == "source_actor_order_conflict"
    assert diagnostic["legal_prefix_committed"] is True
    assert diagnostic["legal_prefix_action_count"] == 3
    assert report["source_action_legal_prefix_batches_committed"] == 1
    assert report["final_state"]["next_actor"] == "P4"


def test_ordered_source_batch_preserves_same_frame_physical_order():
    raise_event = _batch_source_event("raises_to", "P1", 1, 300, order=1)
    call_event = _batch_source_event("calls", "P2", 2, 250, order=2)

    _, report, primary = _run_source_batch(
        [call_event, raise_event], top_pot=700
    )

    assert [row["actor"] for row in primary] == ["P1", "P2"]
    assert [row["merge_event_pos"] for row in report["source_action_batches"][0]["source_order"]] == [1, 2]


def test_same_checkpoint_reverse_chat_order_uses_unique_legal_sequence() -> None:
    call_event = _batch_source_event("calls", "P2", 2, 200, order=1)
    raise_event = _batch_source_event("raises_to", "P1", 1, 300, order=2)
    hand = _heads_up_hand(small_blind=50, big_blind=100)

    _, report, primary = _run_source_batch(
        [call_event, raise_event], top_pot=600, hand=hand
    )

    assert [row["actor"] for row in primary] == ["P1", "P2"]
    assert [row["semantic_action"] for row in primary] == ["RAISE_TO", "CALL"]
    diagnostic = report["source_action_batches"][0]
    assert diagnostic["batch_status"] == "VALIDATED"
    assert diagnostic["source_order_reconciled"] is True
    assert diagnostic["source_order_resolution"] == (
        "UNIQUE_LEGAL_ORDER_AT_SAME_VISUAL_CHECKPOINT"
    )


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


def test_expired_chat_candidate_does_not_block_later_rules_stack_reconstruction():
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
    call_event = next(event for event in events if event["semantic_action"] == "CALL")
    assert call_event["provenance_status"] == "DERIVED_MULTI_EVIDENCE"
    assert call_event["source_frame_index"] == 80
    assert call_event["reason_codes"] == [
        "DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE"
    ]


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
                    "nickname": names[seat],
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
    first_row = _row(
        250,
        stacks=after_700,
        top_pot=1505,
        stack_states={
            seat: "VALID_STACK_OBSERVATION" for seat in observed
        },
    )
    first_row["stack_ocr_ran_by_seat"] = {
        seat: True for seat in observed
    }
    second_row = _row(
        268,
        stacks=after_2100,
        top_pot=3255,
        stack_states={
            seat: "VALID_STACK_OBSERVATION" for seat in observed
        },
    )
    second_row["stack_ocr_ran_by_seat"] = {
        seat: True for seat in observed
    }

    _, report, events = _run(
        [first_row, second_row],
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
                "nickname": "P1",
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
                "nickname": "P1",
                "baseline_source": "current_epoch_hand_start_snapshot",
                "baseline_source_epoch": "current",
                "observed_visual_stack": 1000,
                "baseline_value": 1000,
                "confidence": "high",
            }
        }
    }

    first_confirmation = _row(
        1,
        stacks={1: 900},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    first_confirmation["stack_ocr_ran_by_seat"] = {1: True}
    second_confirmation = _row(
        2,
        stacks={1: 800},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    second_confirmation["stack_ocr_ran_by_seat"] = {1: True}

    target, _, events = _run(
        [first_confirmation, second_confirmation],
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
    assert report["unresolved_actions"] == 0
    assert any(
        row.get("primary_path_status")
        == "RESOLVED_BY_DELAYED_STACK_CONFIRMATION"
        for row in report["waiting_states"]
    )


def test_delayed_stack_change_can_confirm_already_accepted_primary():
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
            sizing={2: 3_000},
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
    assert report["late_physical_confirmations_of_primary"] == 1
    assert report["unresolved_occlusion_deltas"] == 0
    assert events[0]["delayed_physical_confirmation_frame"] == 30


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


def test_next_street_uses_actor_bound_stack_delta_saved_across_occlusion() -> None:
    hand = _hand(seats=4)
    rows = [
        _row(
            1,
            sizing={1: 300},
            stacks={2: 1_000, 3: 950, 4: 900},
        ),
        _row(
            2,
            stack_states={4: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(
            3,
            stacks={4: 700},
            stack_states={4: "VALID_STACK_OBSERVATION"},
        ),
        # This quiet sample used to overwrite P4's stronger -200 evidence.
        _row(
            4,
            stacks={4: 700},
            stack_states={4: "UNCHANGED_STACK"},
        ),
        _row(
            5,
            street="flop",
            stacks={2: 1_000, 3: 950, 4: 700},
            stack_states={
                2: "UNCHANGED_STACK",
                3: "UNCHANGED_STACK",
                4: "UNCHANGED_STACK",
            },
        ),
    ]
    for merge, row in enumerate(rows, 1):
        row.update(
            {
                "source_frame_index": merge * 10,
                "merge_frame_pos": merge,
            }
        )
    rows[-1]["cards_present_by_seat"] = {1: True, 4: True}
    rows[-1]["cards_present_confidence_by_seat"] = {1: 0.9, 4: 0.9}

    _, report, events = _run(rows, hand=hand)

    assert [
        (event["actor_seat"], event["semantic_action"])
        for event in events
        if event["street"] == "preflop"
    ] == [
        (1, "RAISE_TO"),
        (2, "FOLD"),
        (3, "FOLD"),
        (4, "CALL"),
    ]
    assert report["unresolved_occlusion_deltas"] == 0
    assert any(
        row.get("primary_path_status")
        == "RESOLVED_BY_NEXT_STREET_ACTOR_BOUND_STACK_DELTA"
        for row in report["waiting_states"]
    )


def test_stack_change_after_overlay_can_bind_to_bounded_later_source():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=40, merge=4
    )
    hand["flop_events"] = [bet]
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
        _row(4, street="flop", top_pot=4_400),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert [(event["actor_seat"], event["semantic_action"]) for event in events] == [
        (2, "BET")
    ]
    assert events[0]["incremental_amount"] == 3_000
    assert events[0]["confirmation_frame"] == 30
    assert events[0]["event_source_frame"] == 40
    assert events[0]["confirmation_direction"] == "STACK_BEFORE_SOURCE"
    assert report["prior_stack_confirmations"] == 1
    assert report["unresolved_occlusion_deltas"] == 0
    assert any(
        row.get("primary_path_status")
        == "RESOLVED_BY_BOUNDED_LATER_SOURCE"
        for row in report["waiting_states"]
    )


def test_prior_stack_change_does_not_bind_to_different_source_actor():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=40, merge=4
    )
    hand["flop_events"] = [bet]
    rows = [
        _row(1, street="flop", stacks={1: 10_000, 2: 10_000}),
        _row(
            2,
            street="flop",
            stack_states={1: "STACK_OVERLAY_CONTAMINATED"},
        ),
        _row(
            3,
            street="flop",
            stacks={1: 7_000},
            stack_states={1: "VALID_STACK_OBSERVATION"},
        ),
        _row(4, street="flop", top_pot=4_400),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert events == []
    assert report["prior_stack_confirmations"] == 0


def test_prior_stack_change_requires_exact_source_amount():
    hand = _heads_up_hand()
    bet = _source_event(
        "bets", "P2", 2, 3_000, street="flop", frame=40, merge=4
    )
    hand["flop_events"] = [bet]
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
            stacks={2: 8_000},
            stack_states={2: "VALID_STACK_OBSERVATION"},
        ),
        _row(4, street="flop", top_pot=4_400),
    ]
    for merge, row in enumerate(rows, 1):
        row.update({"source_frame_index": merge * 10, "merge_frame_pos": merge})

    _, report, events = _run_after_closed_preflop(rows, hand=hand)

    assert events == []
    assert report["prior_stack_confirmations"] == 0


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


def test_sitout_bb_after_limps_auto_checks_with_unknown_numeric_stack() -> None:
    hand = _sitout_hand(seat=3)
    _, report, events = _run(
        [
            _row(1, sizing={1: 100}),
            _row(2, sizing={2: 100}),
            _row(3, street="flop"),
        ],
        hand=hand,
    )

    automatic = next(event for event in events if event.get("actor_seat") == 3)
    assert automatic["semantic_action"] == "CHECK"
    assert automatic["automatic"] is True
    assert automatic["seat_state"] == "SITOUT"
    assert automatic["reason_codes"] == [
        "DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED"
    ]
    assert report["sitout_auto_checks"] == 1
    assert report["street_transitions_applied"] == 1
    assert not any(
        slot.get("blocker") and slot.get("actor") == hand["seat_map"][3]
        for slot in report["mandatory_missing_action_slots"]
    )


def test_sitout_bb_facing_raise_auto_folds() -> None:
    hand = _sitout_hand(seat=3)
    _, report, events = _run(
        [
            _row(1, sizing={1: 300}),
            _row(2, sizing={2: 300}),
        ],
        hand=hand,
    )

    automatic = next(event for event in events if event.get("actor_seat") == 3)
    assert automatic["semantic_action"] == "FOLD"
    assert automatic["owed_before"] == 200
    assert automatic["reason_codes"] == [
        "DERIVED_AUTO_FOLD_SITOUT_FACING_BET"
    ]
    assert report["sitout_auto_folds"] == 1


def test_boundary_stale_winner_does_not_block_ordered_h6_class_recovery() -> None:
    hand = _sitout_hand(seat=5, seats=5)
    hand["starting_stacks"].update(
        {f"P{seat}": 30_000 for seat in range(1, 5)}
    )
    hand["blinds"] = {"small_blind": 175, "big_blind": 350}
    hand["forced_bets"] = [
        _event("posts_small_blind", "P4", 4, 175),
        _event("posts_big_blind", "P5", 5, 350),
    ]
    # P3's real fold is actor-bound source evidence, but the same observation
    # window also contains a legal-yet-false numeric stack jump for P3.  The
    # latter is intentionally accepted first so settlement recovery must roll
    # back and replay the ordered source suffix.
    p1_fold = _event("folds", "P1", 1)
    p1_fold["source"] = {"source_frame_index": 10}
    p2_fold = _event("folds", "P2", 2)
    p2_fold["source"] = {"source_frame_index": 20}
    p3_fold = _event("folds", "P3", 3)
    p3_fold["source"] = {"source_frame_index": 30}
    # Keep the actor-bound observation available to ordered recovery while its
    # low-level actor resolution remains insufficient for direct admission.
    p3_fold["actor_resolved"] = False
    hand["preflop_events"] = [p1_fold, p2_fold, p3_fold]
    hand["authoritative_epoch_start_frame"] = 0
    hand["authoritative_epoch_end_frame"] = 100
    stale_winner = _event("collected_main_pot", "P2", 2, 12_482)
    stale_winner["source"] = {"source_frame_index": 0}
    current_winner = _event("collected_main_pot", "P4", 4, 980)
    current_winner["source"] = {"source_frame_index": 80}
    hand["winner_events"] = [stale_winner, current_winner]
    returned = _event("uncalled_bet_returned", "P4", 4, 350)
    returned["source"] = {"source_frame_index": 70}
    hand["uncalled_bet_returned_events"] = [returned]
    observation = _row(
        2,
        sizing={3: 14_228},
        stack_delta={1: 0, 2: 0},
    )
    observation.update(
        {"source_frame_index": 40, "merge_frame_pos": 40}
    )

    quiet_1 = _row(0.5)
    quiet_1.update({"source_frame_index": 10, "merge_frame_pos": 10})
    quiet_2 = _row(1.0)
    quiet_2.update({"source_frame_index": 20, "merge_frame_pos": 20})

    _, report, events = _run(
        [quiet_1, quiet_2, observation], hand=hand
    )

    assert [
        (event["actor"], event["semantic_action"])
        for event in events
    ] == [
        ("P1", "FOLD"),
        ("P2", "FOLD"),
        ("P3", "FOLD"),
        ("P4", "RAISE_TO"),
        ("P5", "FOLD"),
    ]
    assert events[3]["raise_to"] == 700
    assert [event["owed_before"] for event in events[2:]] == [
        350,
        175,
        350,
    ]
    assert events[3]["current_bet_before"] == 350
    assert events[4]["automatic"] is True
    assert events[4]["reason_codes"] == [
        "DERIVED_AUTO_FOLD_SITOUT_FACING_BET"
    ]
    assert report["contradicted_action_recovery"][0]["status"] == "RECOVERED"
    assert report["contradicted_action_recovery"][0][
        "actor_originally_bound"
    ] == "P3"
    assert report["contradicted_action_recovery"][0]["corrected_actor"] == "P4"
    assert report["settlement_consistency"]["status"] == "SUPPORTED"
    assert report["final_state"]["closed"] is True
    assert report["state_invariants"][
        "aggressive_contribution_explainable_by_settlement"
    ] is True


def test_latest_terminal_cluster_excludes_repeated_prior_hand_rows() -> None:
    rows = [
        {
            "event_type": "collected_main_pot",
            "actor": "STALE",
            "resolved_amount": 2_045,
            "source_frame_index": 100,
        },
        {
            "event_type": "uncalled_bet_returned",
            "actor": "CURRENT",
            "resolved_amount": 1_596,
            "source_frame_index": 400,
        },
        {
            "event_type": "collected_main_pot",
            "actor": "CURRENT",
            "resolved_amount": 3_191,
            "source_frame_index": 420,
        },
    ]

    clustered = _latest_terminal_evidence_cluster(rows, source_fps=20.0)

    assert [row["actor"] for row in clustered] == ["CURRENT", "CURRENT"]


def test_stale_payout_cluster_before_late_return_fails_closed() -> None:
    hand = _hand(
        seats=8,
        stacks={f"P{seat}": 2_500_000 for seat in range(1, 9)},
    )
    hand["seat_map"][4] = "deepmind"
    hand["active_players_at_hand_start"] = list(hand["seat_map"].values())
    hand["starting_stacks"].pop("P4")
    hand["starting_stacks"]["deepmind"] = 2_500_000
    hand.update(
        {
            "hand_id": (
                "hepoch_105ba824a14a11254031d427729a32897dbe7b815844487efa5d4071274edf86"
            ),
            "authoritative_epoch_id": (
                "hepoch_105ba824a14a11254031d427729a32897dbe7b815844487efa5d4071274edf86"
            ),
            "authoritative_epoch_start_frame": 23_700,
            "authoritative_epoch_end_frame": 26_040,
        }
    )

    payout_occurrences = [
        (23_820, "actocc_1e4bd816593e537b51ab880f31043b6d655d7c68859e7ddf1f69434be1fccef3"),
        (23_860, "actocc_4b5c244d2790e542e85da4acddb406f34dd5e9eda5a909a8d7b3bce9ef82c352"),
        (23_900, "actocc_a5fcbda3e310a11a5ccb67451d41ee6b07d2a621741f579bacfd7eb8bc3f54e9"),
    ]
    hand["winner_events"] = []
    for frame, occurrence_id in payout_occurrences:
        winner = _event("collected_main_pot", "deepmind", 4, 67_300)
        winner["source"] = {
            "source_frame_index": frame,
            "occurrence_id": occurrence_id,
            "chip_occurrence_id": occurrence_id,
        }
        hand["winner_events"].append(winner)

    return_occurrence_id = (
        "actocc_616d3e6608af66923c2df4c732e1113240b1c4fe6d7ee77b236f684422f36e9b"
    )
    returned = _event("uncalled_bet_returned", "deepmind", 4, 1_249_673)
    returned["source"] = {
        "source_frame_index": 26_020,
        "occurrence_id": return_occurrence_id,
        "chip_occurrence_id": return_occurrence_id,
    }
    hand["uncalled_bet_returned_events"] = [returned]
    source_winners = deepcopy(hand["winner_events"])
    source_returns = deepcopy(hand["uncalled_bet_returned_events"])

    valid_call = _row(1, sizing={1: 100})
    valid_call.update(
        {"source_frame_index": 23_720, "merge_frame_pos": 1}
    )
    rebuilt, report, events = _run([valid_call], hand=hand)

    assert [(event["actor"], event["semantic_action"]) for event in events] == [
        ("P1", "CALL")
    ]
    assert report["terminal_source_reconciliation"]["winner_row_count"] == 0
    assert report["lifecycle_gate"]["hand_end_allowed"] is False
    assert any(
        slot.get("blocker")
        for slot in report["mandatory_missing_action_slots"]
    )
    assert rebuilt["winner_events"] == source_winners
    assert rebuilt["uncalled_bet_returned_events"] == source_returns
    assert [
        event["source"]["occurrence_id"] for event in rebuilt["winner_events"]
    ] == [occurrence_id for _, occurrence_id in payout_occurrences]
    assert (
        rebuilt["uncalled_bet_returned_events"][0]["source"]["occurrence_id"]
        == return_occurrence_id
    )


def test_missing_aggression_is_rebuilt_from_return_above_matched_contribution() -> None:
    hand = _hand()
    winner = _event("collected_main_pot", "P1", 1, 250)
    winner["source"] = {"source_frame_index": 80}
    returned = _event("uncalled_bet_returned", "P1", 1, 200)
    returned["source"] = {"source_frame_index": 70}
    hand["winner_events"] = [winner]
    hand["uncalled_bet_returned_events"] = [returned]
    observation = _row(
        2,
        stack_delta={1: 0, 2: 0, 3: 0},
    )
    observation.update({"source_frame_index": 60, "merge_frame_pos": 3})

    _, report, events = _run([observation], hand=hand)

    assert [event["semantic_action"] for event in events] == [
        "RAISE_TO",
        "FOLD",
        "FOLD",
    ]
    assert events[0]["raise_to"] == 300
    assert "return_plus_highest_opponent_contribution" in events[0]["evidence"]
    assert report["lifecycle_gate"]["hand_end_allowed"] is True


def test_terminal_suffix_rebinds_lagging_source_street_after_physical_flop() -> None:
    hand = _hand()
    hand["preflop_events"] = [
        _source_event("checks", "P2", 2, None, street="preflop", frame=20, merge=20),
        _source_event("checks", "P3", 3, None, street="preflop", frame=30, merge=30),
        _source_event("calls", "P2", 2, 100, street="preflop", frame=35, merge=35),
        _source_event("bets", "P1", 1, 200, street="preflop", frame=40, merge=40),
        _source_event("folds", "P2", 2, None, street="preflop", frame=50, merge=50),
        _source_event("folds", "P3", 3, None, street="preflop", frame=60, merge=60),
    ]
    winner = _event("collected_main_pot", "P1", 1, 600)
    winner["source"] = {"source_frame_index": 80}
    returned = _event("uncalled_bet_returned", "P1", 1, 200)
    returned["source"] = {"source_frame_index": 70}
    hand["winner_events"] = [winner]
    hand["uncalled_bet_returned_events"] = [returned]
    transition = _row(1, street="flop", top_pot=600)
    transition.update({"source_frame_index": 10, "merge_frame_pos": 10})
    terminal = _row(6, street="flop", top_pot=600)
    terminal.update({"source_frame_index": 65, "merge_frame_pos": 65})

    _, report, events = _run_after_closed_preflop(
        [transition, terminal],
        hand=hand,
    )

    assert [event["semantic_action"] for event in events] == [
        "CHECK",
        "CHECK",
        "BET",
        "FOLD",
        "FOLD",
    ]
    assert report["terminal_source_suffix_batches_validated"] == 1
    assert report["lifecycle_gate"]["hand_end_allowed"] is True
    terminal_batch = report["source_action_batches"][-1]
    assert terminal_batch["binding_scope"] == "uncontested_terminal_source_suffix"
    assert terminal_batch["predicted_final_top"] == 800
    assert terminal_batch["observed_final_top"] == 800
    assert terminal_batch["source_noise_resolution"] == (
        "UNIQUE_RULES_AND_EXACT_POT_VALIDATED_SUBSEQUENCE"
    )


def test_reflected_forced_bets_are_not_double_debited_from_model_stack() -> None:
    hand = _hand(seats=2, stacks={"P1": 250, "P2": 900})
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
    }

    stacks = _model_stacks_before_reflected_forced_bets(hand)

    assert stacks == {"P1": 300, "P2": 1_000}


def test_reflected_stack_model_prefers_certified_visual_over_early_math_seed() -> None:
    hand = _hand(seats=2, stacks={"P1": 300, "P2": 1_000})
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            1: {"nickname": "P1", "observed_visual_stack": 250},
            2: {"nickname": "P2", "observed_visual_stack": 900},
        },
    }

    stacks = _model_stacks_before_reflected_forced_bets(hand)

    assert stacks == {"P1": 300, "P2": 1_000}


def test_sole_pending_call_is_recovered_from_exact_pot_conservation() -> None:
    hand = _hand(seats=2, stacks={"P1": 250, "P2": 900})
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
    }
    first = _row(1, sizing={1: 300})
    first.update({"source_frame_index": 20, "merge_frame_pos": 1})
    transition = _row(2, street="flop", top_pot=600)
    transition.update({"source_frame_index": 40, "merge_frame_pos": 2})

    _, report, events = _run([first, transition], hand=hand)

    assert [event["semantic_action"] for event in events[:2]] == [
        "RAISE_TO_ALL_IN",
        "CALL",
    ]
    call = events[1]
    assert call["actor"] == "P2"
    assert call["incremental_amount"] == 200
    assert "exact_pot_conservation" in call["evidence"]
    assert report["street_transitions_applied"] == 1


def test_first_epoch_stack_delta_without_before_cannot_fold_skipped_actors() -> None:
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-current"
    row = _row(
        1,
        stack_delta={3: -900},
        stacks={3: 0},
        stack_states={3: "VALID_STACK_OBSERVATION"},
    )
    row.update({"source_frame_index": 20, "merge_frame_pos": 1})

    _, _, events = _run([row], hand=hand)

    assert not any(event["semantic_action"] == "FOLD" for event in events)


def test_unresolved_big_blind_blocks_voluntary_reconstruction_at_zero_target() -> None:
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-missing-bb"
    hand["forced_bets"] = [
        event
        for event in hand["forced_bets"]
        if event["event_type"] != "posts_big_blind"
    ]
    hand["preflop_events"] = [
        _source_event(
            "folds",
            "P1",
            1,
            None,
            street="preflop",
            frame=20,
            merge=20,
        )
    ]

    _, report, events = _run([_row(1)], hand=hand)

    assert events == []
    assert report["disabled_reason"] == "required_big_blind_unresolved"
    assert report["preflop_start_state_invariant"]["unknown_is_zero"] is False
    assert report["preflop_start_state_invariant"][
        "voluntary_reconstruction_blocked"
    ] is True


def test_prior_epoch_stack_cache_cannot_seed_fresh_epoch_monetary_delta() -> None:
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-current"
    cached = _row(1, stacks={1: 1_250})
    cached.update(
        {
            "source_frame_index": 20,
            "merge_frame_pos": 1,
            "stack_cache_reused_by_seat": {1: True},
            "stack_ocr_ran_by_seat": {1: False},
        }
    )
    fresh = _row(2, stacks={1: 1_000})
    fresh.update(
        {
            "source_frame_index": 40,
            "merge_frame_pos": 2,
            "stack_cache_reused_by_seat": {1: False},
            "stack_ocr_ran_by_seat": {1: True},
        }
    )

    _, report, events = _run([cached, fresh], hand=hand)

    assert events == []
    assert not any(
        row.get("reason_codes") == ["DERIVED_FROM_STACK_DELTA"]
        for row in report["events"]
    )


def test_sitout_sb_facing_limp_amount_auto_folds_not_checks() -> None:
    hand = _sitout_hand(seat=2)
    _, _, events = _run([_row(1, sizing={1: 100})], hand=hand)

    automatic = next(event for event in events if event.get("actor_seat") == 2)
    assert automatic["semantic_action"] == "FOLD"
    assert automatic["owed_before"] == 50


def test_sitout_auto_action_works_postflop_for_zero_and_positive_owed() -> None:
    passive = _sitout_hand(seat=2, seats=2)
    _, passive_report, passive_events = _run(
        [_row(1, sizing={1: 100}), _row(2, street="flop")],
        hand=passive,
    )
    flop_auto = next(
        event
        for event in passive_events
        if event.get("actor_seat") == 2 and event.get("street") == "flop"
    )
    assert flop_auto["semantic_action"] == "CHECK"
    assert passive_report["sitout_auto_checks"] >= 1

    facing = _sitout_hand(seat=3)
    _, _, facing_events = _run(
        [
            _row(1, sizing={1: 100}),
            _row(2, sizing={2: 100}),
            _row(3, street="flop"),
            _row(4, street="flop", sizing={2: 200}),
        ],
        hand=facing,
    )
    flop_fold = next(
        event
        for event in facing_events
        if event.get("actor_seat") == 3 and event.get("street") == "flop"
    )
    assert flop_fold["semantic_action"] == "FOLD"
    assert flop_fold["automatic"] is True


def test_four_way_next_street_recursively_materializes_full_check_around() -> None:
    hand = _hand(seats=4)
    stable = _row(
        1,
        street="flop",
        stack_delta={1: 0, 2: 0, 3: 0, 4: 0},
    )
    transition = _row(
        2,
        street="turn",
        stack_delta={1: 0, 2: 0, 3: 0, 4: 0},
    )
    transition["cards_present_by_seat"] = {1: True, 2: True, 3: True, 4: True}
    transition["cards_present_confidence_by_seat"] = {
        1: 0.9,
        2: 0.9,
        3: 0.9,
        4: 0.9,
    }

    _, report, events = _run_after_closed_preflop(
        [stable, transition], hand=hand
    )
    flop = [event for event in events if event.get("street") == "flop"]
    assert [event["semantic_action"] for event in flop] == [
        "CHECK",
        "CHECK",
        "CHECK",
        "CHECK",
    ]
    assert report["betting_round_completion_audit"]["flop"][
        "canonical_transition_validated"
    ] is True
    assert not report["betting_round_completion_audit"]["flop"][
        "remaining_blockers"
    ]


def test_current_epoch_unbound_stack_change_is_quarantined_not_action() -> None:
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-current"
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            1: {
                "nickname": "P1",
                "baseline_source": "previous_hand_final_stack",
                "baseline_source_epoch": "epoch-previous",
                "observed_visual_stack": 1_000,
                "confidence": "high",
                "carry_from_previous_hand": True,
            }
        },
    }
    contaminated = _row(
        1,
        stacks={1: 77},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    contaminated.update(
        {
            "source_frame_index": 20,
            "merge_frame_pos": 1,
            "stack_ocr_ran_by_seat": {1: True},
            "stack_confidence_by_seat": {1: 0.5},
        }
    )
    recovered = _row(
        2,
        stacks={1: 1_000},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    recovered.update(
        {
            "source_frame_index": 40,
            "merge_frame_pos": 2,
            "stack_ocr_ran_by_seat": {1: True},
        }
    )

    _, report, events = _run([contaminated, recovered], hand=hand)

    assert events == []
    assert report["stack_evidence_quarantined"] >= 1
    assert not any(
        event.get("reason_codes") == ["DERIVED_FROM_STACK_DELTA"]
        for event in report["events"]
    )


def test_current_hand_identity_does_not_certify_unbounded_stack_delta() -> None:
    hand = _hand()
    hand["authoritative_epoch_id"] = "epoch-current"
    hand["identity_by_seat"] = {
        1: {
            "actor": "P1",
            "status": "RESOLVED",
            "confidence": 1.0,
            "provenance": "CURRENT_HAND_AGGREGATE_ROSTER",
        }
    }
    before = _row(
        1,
        stacks={1: 1_000},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    before.update(
        {
            "source_frame_index": 20,
            "merge_frame_pos": 1,
            "stack_ocr_ran_by_seat": {1: True},
            "stack_cache_reused_by_seat": {1: False},
            "stack_confidence_by_seat": {1: 0.99},
        }
    )
    changed = _row(
        2,
        stacks={1: 700},
        stack_states={1: "VALID_STACK_OBSERVATION"},
    )
    changed.update(
        {
            "source_frame_index": 40,
            "merge_frame_pos": 2,
            "stack_ocr_ran_by_seat": {1: True},
            "stack_cache_reused_by_seat": {1: False},
            "stack_confidence_by_seat": {1: 0.99},
        }
    )

    _, report, events = _run([before, changed], hand=hand)

    assert events == []
    assert report["stack_evidence_quarantined"] >= 1
    assert not any(
        event.get("reason_codes") == ["DERIVED_FROM_STACK_DELTA"]
        for event in report["events"]
    )


def test_passive_transition_suffix_requires_later_survival_for_every_actor() -> None:
    hand = _hand()
    hand["preflop_events"] = [
        _source_event("checks", "P2", 2, None, street="preflop", frame=20, merge=20),
        _source_event("checks", "P3", 3, None, street="preflop", frame=30, merge=30),
        _source_event("checks", "P1", 1, None, street="preflop", frame=40, merge=40),
        _source_event("bets", "P2", 2, 100, street="preflop", frame=60, merge=60),
        _source_event("folds", "P3", 3, None, street="preflop", frame=70, merge=70),
        _source_event("folds", "P1", 1, None, street="preflop", frame=80, merge=80),
    ]
    flop = _row(1, street="flop", top_pot=600)
    flop.update({"source_frame_index": 10, "merge_frame_pos": 10})
    turn = _row(2, street="turn", top_pot=600)
    turn.update({"source_frame_index": 50, "merge_frame_pos": 50})

    _, report, events = _run_after_closed_preflop([flop, turn], hand=hand)

    flop_events = [event for event in events if event.get("street") == "flop"]
    assert [event["semantic_action"] for event in flop_events] == [
        "CHECK",
        "CHECK",
        "CHECK",
    ]
    assert report["transition_source_suffix_batches_validated"] == 1
    validated = next(
        batch
        for batch in report["source_action_batches"]
        if batch.get("passive_source_sequence_validated")
    )
    assert validated["passive_source_survival_actors"] == ["P1", "P2", "P3"]

    incomplete = _hand()
    incomplete["preflop_events"] = hand["preflop_events"][:-2] + [
        hand["preflop_events"][-1]
    ]
    _, incomplete_report, _ = _run_after_closed_preflop(
        [flop, turn], hand=incomplete
    )
    assert incomplete_report["transition_source_suffix_batches_validated"] == 0
    assert any(
        slot.get("blocker")
        for slot in incomplete_report["mandatory_missing_action_slots"]
    )


def test_return_only_terminal_validates_rebound_check_bet_fold() -> None:
    hand = _heads_up_hand(small_blind=50, big_blind=100)
    hand["preflop_events"] = [
        _source_event("checks", "P2", 2, None, street="preflop", frame=20, merge=20),
        _source_event("bets", "P1", 1, 200, street="preflop", frame=40, merge=40),
        _source_event("folds", "P2", 2, None, street="preflop", frame=50, merge=50),
    ]
    returned = _event("uncalled_bet_returned", "P1", 1, 200)
    returned["source"] = {"source_frame_index": 55, "merge_frame_pos": 55}
    hand["uncalled_bet_returned_events"] = [returned]
    flop = _row(1, street="flop", top_pot=400)
    flop.update({"source_frame_index": 10, "merge_frame_pos": 10})
    transient_stack_glitch = _row(
        1.5,
        street="flop",
        center_pot=400,
        top_pot=400,
        stack_delta={2: -900},
    )
    transient_stack_glitch.update(
        {"source_frame_index": 30, "merge_frame_pos": 30}
    )
    bet = _row(
        2,
        street="flop",
        top_pot=600,
        stack_delta={1: -200, 2: 0},
    )
    bet.update({"source_frame_index": 40, "merge_frame_pos": 40})
    terminal = _row(3, street="flop", top_pot=400)
    terminal.update({"source_frame_index": 60, "merge_frame_pos": 60})

    _, report, events = _run_after_closed_preflop(
        [flop, transient_stack_glitch, bet, terminal], hand=hand
    )

    assert [event["semantic_action"] for event in events] == [
        "CHECK",
        "BET",
        "FOLD",
    ]
    assert report["terminal_source_suffix_batches_validated"] == 1
    terminal_batch = next(
        batch
        for batch in report["source_action_batches"]
        if batch.get("terminal_fold_only_validated")
    )
    assert terminal_batch["terminal_payout"] is None
    assert terminal_batch["uncalled_return"] == 200
    assert report["final_state"]["closed"] is True
    assert any(
        row.get("code")
        == "stack_delta_contradicted_by_unchanged_visible_pot_checkpoint"
        for diagnostic in report["waiting_states"]
        for row in diagnostic.get("contradictions") or []
    )
    assert not any(
        slot.get("blocker") for slot in report["mandatory_missing_action_slots"]
    )


def test_exact_pending_source_is_confirmed_when_it_closes_into_next_street() -> None:
    hand = _heads_up_hand(small_blind=50, big_blind=100)
    call = _source_event(
        "calls", "P2", 2, 100, street="preflop", frame=20, merge=20
    )
    hand["preflop_events"] = [call]
    hand["shown_cards"] = [{"player": "P2", "source_frames": [60]}]
    raise_row = _row(1, sizing={1: 200})
    raise_row.update({"source_frame_index": 10, "merge_frame_pos": 10})
    pending_call = _row(
        2,
        top_pot=400,
        stack_states={2: "STACK_OVERLAY_CONTAMINATED"},
    )
    pending_call.update({"source_frame_index": 20, "merge_frame_pos": 20})
    flop = _row(3, street="flop", top_pot=400)
    flop.update({"source_frame_index": 40, "merge_frame_pos": 40})

    _, report, events = _run([raise_row, pending_call, flop], hand=hand)

    assert [event["semantic_action"] for event in events[:2]] == [
        "RAISE_TO",
        "CALL",
    ]
    assert events[1]["binding_reason"] == (
        "source_exact_pot_confirmed_by_physical_next_street"
    )
    assert report["source_confirmations_from_physical_transition"] == 1
    assert report["street_transitions_applied"] == 1


def test_legacy_rejected_passive_actions_are_replayed_on_physical_terminal_street() -> None:
    hand = _heads_up_hand(small_blind=50, big_blind=100)
    stale_duplicate = _source_event(
        "checks", "P1", 1, None, street="preflop", frame=15, merge=15
    )
    stale_duplicate["source"].update(
        {
            "physical_board_street": "flop",
            "physical_board_evidence_source": "visual_board_card_presence",
        }
    )
    # A scroll/re-OCR copy can be observed before the actor who physically
    # checked first.  It must not delete the later order-compatible copy.
    hand["preflop_events"] = [stale_duplicate]
    rejected = []
    for actor, seat, frame in (("P2", 2, 20), ("P1", 1, 30)):
        event = _source_event(
            "checks",
            actor,
            seat,
            None,
            street="preflop",
            frame=frame,
            merge=frame,
        )
        event["source"].update(
            {
                "physical_board_street": "flop",
                "physical_board_evidence_source": (
                    "visual_board_card_presence"
                ),
            }
        )
        rejected.append(
            {
                "status": "REJECTED",
                "reason": "ILLEGAL_CHECK_FACING_BET",
                "original_event": event,
            }
        )
    hand["preflop_legality"] = {"diagnostics": rejected}
    hand["shown_cards"] = [
        {"player": "P1", "source_frames": [60]},
        {"player": "P2", "source_frames": [60]},
    ]
    winner = _event("collected_main_pot", "P1", 1, 400)
    winner["source"] = {"source_frame_index": 60, "merge_frame_pos": 60}
    hand["winner_events"] = [winner]
    flop = _row(1, street="flop", center_pot=400, top_pot=400)
    flop.update({"source_frame_index": 10, "merge_frame_pos": 10})
    terminal = _row(2, street="flop", center_pot=400, top_pot=400)
    terminal.update({"source_frame_index": 60, "merge_frame_pos": 60})

    _, report, events = _run_after_closed_preflop(
        [flop, terminal], hand=hand
    )

    assert [event["semantic_action"] for event in events] == ["CHECK", "CHECK"]
    assert all(
        event["binding_reason"]
        == "terminal_passive_source_cycle_exact_pot"
        for event in events
    )
    assert report["terminal_source_reconciliation"][
        "passive_cycle_status"
    ] == "VALIDATED"
    assert not any(
        slot.get("blocker") for slot in report["mandatory_missing_action_slots"]
    )


def test_post_canonical_reconciliation_accepts_only_monotonic_progress(
    monkeypatch,
) -> None:
    first = {
        "street": "preflop",
        "actor": "P1",
        "actor_seat": 1,
        "semantic_action": "FOLD",
        "incremental_amount": 0,
        "total_street_contribution": 0,
    }
    second = {
        "street": "preflop",
        "actor": "P2",
        "actor_seat": 2,
        "semantic_action": "CALL",
        "incremental_amount": 100,
        "total_street_contribution": 100,
    }
    blocker = {"street": "preflop", "actor": "P2", "blocker": True}
    hand = {
        "betting_action_source": "visual_math_primary",
        "primary_betting_events": [first],
        "primary_betting_by_street": {"preflop": [first]},
        "primary_betting_report": {
            "events": [first],
            "mandatory_missing_action_slots": [blocker],
            "state_invariants": {"legal": True},
        },
    }

    def publish_progress(target, **_kwargs):
        target["betting_action_source"] = "visual_math_primary"
        target["primary_betting_events"] = [first, second]
        target["primary_betting_by_street"] = {"preflop": [first, second]}
        target["primary_betting_report"] = {
            "events": [first, second],
            "mandatory_missing_action_slots": [],
            "state_invariants": {"legal": True},
        }
        return target["primary_betting_report"]

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        publish_progress,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "ACCEPTED"
    assert hand["primary_betting_events"] == [first, second]
    assert hand["primary_betting_report"][
        "canonical_secondary_reconciliation"
    ]["accepted"] is True


def test_post_canonical_reconciliation_rejects_lost_primary_event(
    monkeypatch,
) -> None:
    first = {
        "street": "preflop",
        "actor": "P1",
        "actor_seat": 1,
        "semantic_action": "FOLD",
        "incremental_amount": 0,
        "total_street_contribution": 0,
    }
    replacement = {
        "street": "preflop",
        "actor": "P2",
        "actor_seat": 2,
        "semantic_action": "CALL",
        "incremental_amount": 100,
        "total_street_contribution": 100,
    }
    original_report = {
        "events": [first],
        "mandatory_missing_action_slots": [
            {"street": "preflop", "actor": "P2", "blocker": True}
        ],
        "state_invariants": {"legal": True},
    }
    hand = {
        "betting_action_source": "visual_math_primary",
        "primary_betting_events": [first],
        "primary_betting_by_street": {"preflop": [first]},
        "primary_betting_report": deepcopy(original_report),
    }

    def publish_replacement(target, **_kwargs):
        target["primary_betting_events"] = [replacement]
        target["primary_betting_by_street"] = {"preflop": [replacement]}
        target["primary_betting_report"] = {
            "events": [replacement],
            "mandatory_missing_action_slots": [],
            "state_invariants": {"legal": True},
        }
        return target["primary_betting_report"]

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        publish_replacement,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert "previous_primary_events_lost" in audit["decision_reasons"]
    assert hand["primary_betting_events"] == [first]
    assert hand["primary_betting_report"][
        "canonical_secondary_reconciliation"
    ]["accepted"] is False

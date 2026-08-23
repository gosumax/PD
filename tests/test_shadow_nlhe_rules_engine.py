"""Formal shadow NLHE judge: actions, raises, reopening, closure and batches."""

from __future__ import annotations

from copy import deepcopy

import pytest

from app.poker.rules.adapter import validate_authoritative_hand
from app.poker.rules.engine import RulesConfig, ShadowNLHERulesEngine
from app.poker.rules.models import HandPhase, RuleAction, RuleEvent, RuleReason, RulesStatus


def engine(*, stacks=None, ordered=False, players=("A", "B", "C"), bb=100):
    order = tuple(players)
    starting_stacks = (
        dict(stacks)
        if stacks is not None
        else {name: 10**9 for name in order}
    )
    return ShadowNLHERulesEngine(RulesConfig(
        epoch_id="epoch-test",
        players=order,
        seat_by_player={name: index + 1 for index, name in enumerate(order)},
        starting_stacks=starting_stacks,
        big_blind=bb,
        action_order_by_street={street: order for street in ("preflop", "flop", "turn", "river")},
        order_authoritative_by_street={street: ordered for street in ("preflop", "flop", "turn", "river")},
    ))


def ev(index, action, actor="A", amount=None, target=None, street="flop", event_id=None):
    return RuleEvent(
        event_id=event_id or f"e{index}", order=index, action=action, actor=actor,
        seat=None, amount=amount, target=target, street=street,
    )


def flop_model(*, stacks=None, ordered=False, players=("A", "B", "C"), bb=100):
    model = engine(stacks=stacks, ordered=ordered, players=players, bb=bb)
    model.current_street = "flop"
    model.current_target = 0
    model.pending_responders = set(players)
    model.street_closed = False
    return model


def force_preflop(model):
    model.apply(ev(0, RuleAction.SMALL_BLIND, "A", 50, street="preflop"))
    model.apply(ev(1, RuleAction.BIG_BLIND, "B", 100, street="preflop"))


def test_01_check_with_zero_owed_is_legal():
    assert flop_model().apply(ev(1, RuleAction.CHECK)).reason_code is RuleReason.LEGAL_CHECK


def test_02_check_facing_bet_is_illegal():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.CHECK, "B")).reason_code is RuleReason.ILLEGAL_CHECK_FACING_BET


def test_03_call_exact_owed_is_legal():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.CALL, "B", 100)).reason_code is RuleReason.LEGAL_CALL


def test_04_call_with_nothing_to_call_is_illegal():
    assert flop_model().apply(ev(1, RuleAction.CALL, "A", 100)).reason_code is RuleReason.ILLEGAL_CALL_NOTHING_TO_CALL


def test_05_short_all_in_call_is_legal():
    m = flop_model(stacks={"A": 1000, "B": 60, "C": 1000}); m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.CALL_ALL_IN, "B", 60))
    assert (row.status, row.reason_code, m.players["B"].all_in) == (RulesStatus.LEGAL, RuleReason.LEGAL_SHORT_ALL_IN_CALL, True)


def test_06_bet_without_existing_bet_is_legal():
    assert flop_model().apply(ev(1, RuleAction.BET, "A", 100)).reason_code is RuleReason.LEGAL_BET


def test_07_bet_facing_existing_bet_is_illegal():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.BET, "B", 200)).reason_code is RuleReason.ILLEGAL_BET_FACING_BET


def test_08_fold_facing_action_is_legal():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.FOLD, "B")).reason_code is RuleReason.LEGAL_FOLD


def test_09_action_after_fold_is_illegal():
    m = flop_model(); m.apply(ev(1, RuleAction.FOLD, "A"))
    assert m.apply(ev(2, RuleAction.CHECK, "A")).reason_code is RuleReason.ILLEGAL_ACTION_AFTER_FOLD


def test_10_action_after_all_in_is_illegal():
    m = flop_model(stacks={"A": 100, "B": 1000, "C": 1000}); m.apply(ev(1, RuleAction.BET_ALL_IN, "A", 100))
    assert m.apply(ev(2, RuleAction.FOLD, "A")).reason_code is RuleReason.ILLEGAL_ACTION_AFTER_ALL_IN


@pytest.mark.parametrize("target", [200, 250])
def test_11_12_normal_and_exact_minimum_full_raise(target):
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO, "B", target=target))
    assert row.reason_code is RuleReason.LEGAL_FULL_RAISE


def test_13_below_minimum_raise_not_all_in_is_illegal():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.RAISE_TO, "B", target=150)).reason_code is RuleReason.ILLEGAL_RAISE_BELOW_MINIMUM


def test_14_short_all_in_raise_is_legal_and_not_full():
    m = flop_model(stacks={"A": 1000, "B": 150, "C": 1000}); m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO_ALL_IN, "B", target=150))
    assert (row.reason_code, m.last_full_raise_increment) == (RuleReason.LEGAL_SHORT_ALL_IN_RAISE, 100)


def _raise_chain(count):
    names = ("A", "B")
    m = flop_model(players=names, stacks={name: 10**9 for name in names})
    target = 100
    assert m.apply(ev(1, RuleAction.BET, "A", target)).status is RulesStatus.LEGAL
    for index in range(2, count + 1):
        target += 100
        actor = names[(index - 1) % 2]
        assert m.apply(ev(index, RuleAction.RAISE_TO, actor, target=target)).status is RulesStatus.LEGAL
    return m


def test_15_multiple_full_raises():
    assert _raise_chain(6).current_target == 600


def test_16_synthetic_15_bet_sequence_has_no_cap():
    assert _raise_chain(15).current_target == 1500


def test_17_synthetic_31_bet_sequence_has_no_cap():
    assert _raise_chain(31).current_target == 3100


def test_18_full_raise_reopens_action():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.CALL, "B", 100))
    m.apply(ev(3, RuleAction.RAISE_TO, "C", target=200))
    assert m.apply(ev(4, RuleAction.RAISE_TO, "A", target=300)).reason_code is RuleReason.LEGAL_FULL_RAISE


def test_19_short_all_in_alone_does_not_reopen_actor_who_acted():
    m = flop_model(stacks={"A": 1000, "B": 1000, "C": 150}); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.CALL, "B", 100))
    m.apply(ev(3, RuleAction.RAISE_TO_ALL_IN, "C", target=150))
    assert m.apply(ev(4, RuleAction.RAISE_TO, "A", target=250)).reason_code is RuleReason.ILLEGAL_RAISE_NOT_REOPENED


def test_20_player_not_yet_acted_can_raise_after_short_all_in():
    m = flop_model(stacks={"A": 1000, "B": 1000, "C": 150}); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.RAISE_TO_ALL_IN, "C", target=150))
    assert m.apply(ev(3, RuleAction.RAISE_TO, "B", target=250)).reason_code is RuleReason.LEGAL_FULL_RAISE


def _cumulative_short_model(second_target):
    m = flop_model(players=("A", "B", "C", "D"), stacks={"A": 1000, "B": 1000, "C": 150, "D": second_target})
    m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.CALL, "B", 100))
    m.apply(ev(3, RuleAction.RAISE_TO_ALL_IN, "C", target=150)); m.apply(ev(4, RuleAction.RAISE_TO_ALL_IN, "D", target=second_target))
    return m


def test_21_cumulative_short_all_ins_are_tracked_from_previous_action_target():
    assert _cumulative_short_model(200)._raise_reopened("A")


def test_22_reopening_threshold_reached():
    m = _cumulative_short_model(200)
    assert m.apply(ev(5, RuleAction.RAISE_TO, "A", target=300)).reason_code is RuleReason.LEGAL_FULL_RAISE


def test_23_reopening_threshold_not_reached():
    m = _cumulative_short_model(190)
    assert m.apply(ev(5, RuleAction.RAISE_TO, "A", target=290)).reason_code is RuleReason.ILLEGAL_RAISE_NOT_REOPENED


def test_24_subsequent_full_raise_resets_minimum_increment():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.RAISE_TO, "B", target=300))
    assert m.last_full_raise_increment == 200


def test_25_bet_leaves_pending_responders_open():
    m = flop_model(); row = m.apply(ev(1, RuleAction.BET, "A", 100))
    assert not row.street_closed_after and set(row.pending_responders_after) == {"B", "C"}


def test_26_bet_call_with_no_other_responder_closes_street():
    m = flop_model(players=("A", "B")); m.apply(ev(1, RuleAction.BET, "A", 100))
    assert m.apply(ev(2, RuleAction.CALL, "B", 100)).street_closed_after


def test_27_bet_fold_with_no_other_responder_ends_hand():
    m = flop_model(players=("A", "B")); m.apply(ev(1, RuleAction.BET, "A", 100)); row = m.apply(ev(2, RuleAction.FOLD, "B"))
    assert row.street_closed_after and m.won_by_folds


def test_28_check_around_closes_street():
    m = flop_model(players=("A", "B")); m.apply(ev(1, RuleAction.CHECK, "A"))
    assert m.apply(ev(2, RuleAction.CHECK, "B")).street_closed_after


def test_29_raise_with_incomplete_responses_keeps_street_open():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100)); row = m.apply(ev(2, RuleAction.RAISE_TO, "B", target=200))
    assert not row.street_closed_after and set(row.pending_responders_after) == {"A", "C"}


def test_30_all_opponents_folded_closes_hand():
    m = flop_model(); m.apply(ev(1, RuleAction.FOLD, "B")); m.apply(ev(2, RuleAction.FOLD, "C"))
    assert m.hand_closed and m.won_by_folds


def test_31_all_in_player_is_excluded_from_pending_responders():
    m = flop_model(stacks={"A": 100, "B": 1000, "C": 1000}); row = m.apply(ev(1, RuleAction.BET_ALL_IN, "A", 100))
    assert "A" not in row.pending_responders_after


def test_32_illegal_street_transition_with_owed_responder():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.CHECK, "B", street="turn"))
    assert row.reason_code is RuleReason.ILLEGAL_STREET_TRANSITION_WITH_PENDING_RESPONDERS


def test_33_ante_does_not_increase_street_owed():
    m = engine(); m.apply(ev(1, RuleAction.ANTE, "A", 10, street="preflop"))
    assert m.players["A"].street_contribution == 0 and m.current_target == 0


def test_34_35_36_sb_bb_and_preflop_call_owed():
    m = engine(); force_preflop(m)
    row = m.apply(ev(2, RuleAction.CALL, "C", 100, street="preflop"))
    assert (m.players["A"].street_contribution, row.target_before, row.owed_before) == (50, 100, 100)


def test_37_raise_increment_is_distinct_from_actor_increment():
    m = engine(players=("A", "B")); force_preflop(m)
    row = m.apply(ev(2, RuleAction.RAISE_TO, "A", target=200, street="preflop"))
    assert row.reason_code is RuleReason.LEGAL_FULL_RAISE and m.players["A"].street_contribution == 200


def test_38_duplicate_forced_bet_is_not_applied_twice():
    m = engine(); event = ev(1, RuleAction.BIG_BLIND, "B", 100, street="preflop", event_id="bb")
    m.apply(event); row = m.apply(event)
    assert m.players["B"].street_contribution == 100 and row.reason_code is RuleReason.DUPLICATE_EVENT_IGNORED


def return_ready_model():
    m = flop_model(players=("A", "B"), stacks={"A": 1000, "B": 100})
    m.apply(ev(1, RuleAction.BET, "A", 300)); m.apply(ev(2, RuleAction.CALL_ALL_IN, "B", 100))
    return m


def test_39_42_valid_return_exactly_unmatched():
    m = return_ready_model(); row = m.apply(ev(3, RuleAction.RETURN, "A", 200))
    assert row.reason_code is RuleReason.LEGAL_UNCALLED_RETURN and m.players["A"].street_contribution == 100


def test_40_return_larger_than_unmatched_is_illegal():
    assert return_ready_model().apply(ev(3, RuleAction.RETURN, "A", 201)).reason_code is RuleReason.ILLEGAL_RETURN_EXCEEDS_UNMATCHED


def test_41_return_without_unmatched_is_illegal():
    m = flop_model(players=("A", "B")); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.CALL, "B", 100))
    assert m.apply(ev(3, RuleAction.RETURN, "A", 1)).reason_code is RuleReason.ILLEGAL_RETURN_WITHOUT_UNMATCHED


def test_43_duplicate_return_is_idempotent():
    m = return_ready_model(); event = ev(3, RuleAction.RETURN, "A", 200, event_id="return")
    m.apply(event); row = m.apply(event)
    assert m.players["A"].street_contribution == 100 and row.reason_code is RuleReason.DUPLICATE_EVENT_IGNORED


def test_44_raise_then_call_same_batch_is_sequential():
    m = flop_model(players=("A", "B")); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.RAISE_TO, "B", target=200))
    assert m.apply(ev(3, RuleAction.CALL, "A", 100)).street_closed_after


def test_45_raise_reraise_call_uses_updated_target():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100)); m.apply(ev(2, RuleAction.RAISE_TO, "B", target=200)); m.apply(ev(3, RuleAction.RAISE_TO, "C", target=300))
    assert m.apply(ev(4, RuleAction.CALL, "A", 200)).owed_before == 200


def test_46_four_action_batch_advances_state_each_time():
    m = flop_model(players=("A", "B")); actions = [
        ev(1, RuleAction.BET, "A", 100), ev(2, RuleAction.RAISE_TO, "B", target=200),
        ev(3, RuleAction.RAISE_TO, "A", target=300), ev(4, RuleAction.CALL, "B", 100),
    ]
    rows = [m.apply(action) for action in actions]
    assert [row.target_after for row in rows] == [100, 200, 300, 300]


def test_47_illegal_middle_event_is_not_applied_to_dependent_state():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100)); bad = m.apply(ev(2, RuleAction.CHECK, "B"))
    assert bad.status is RulesStatus.ILLEGAL and m.players["B"].street_contribution == 0 and "B" in m.pending_responders


def test_48_batch_replay_is_deterministic():
    def run():
        m = flop_model(players=("A", "B")); return [m.apply(ev(1, RuleAction.BET, "A", 100)).public(), m.apply(ev(2, RuleAction.CALL, "B", 100)).public()]
    assert run() == run()


def test_49_missing_action_is_not_invented_and_gap_is_unresolved():
    m = flop_model(ordered=True); row = m.apply(ev(1, RuleAction.CHECK, "B"))
    assert row.status is RulesStatus.UNRESOLVED and row.reason_code is RuleReason.UNRESOLVED_ORDER_GAP and len(m.results) == 1


def test_adapter_is_read_only_and_reports_primary_ledger_rules_comparison():
    hand = {
        "authoritative_epoch_id": "epoch-adapter", "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"], "starting_stacks": {"A": 1000, "B": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100}, "button_seat": 1,
        "forced_bets": [
            {"event_type": "posts_small_blind", "actor": "A", "actor_seat": 1, "amount": 50},
            {"event_type": "posts_big_blind", "actor": "B", "actor_seat": 2, "amount": 100},
        ],
        "primary_betting_events": [{
            "primary_event_id": "primary:a", "primary": True, "primary_path_status": "PRIMARY_ACCEPTED",
            "status": "SUPPORTED", "street": "preflop", "event_type": "calls", "semantic_action": "CALL",
            "actor": "A", "actor_seat": 1, "expected_actor_seat": 1, "incremental_amount": 50,
            "total_street_contribution": 100, "current_bet_before": 100,
        }],
        "hh_like_canonical_order": [], "uncalled_bet_returned_events": [],
    }
    frozen = deepcopy(hand); report = validate_authoritative_hand(hand)
    event = report["events"][-1]
    assert hand == frozen and report["production_output_unchanged"]
    assert event["details"]["primary_status"] == "PRIMARY_ACCEPTED"
    assert event["details"]["physical_ledger_status"] == "APPLIED"


def test_forced_bets_already_reflected_are_recorded_without_second_stack_deduction():
    config = RulesConfig(
        epoch_id="reflected", players=("A", "B"), seat_by_player={"A": 1, "B": 2},
        starting_stacks={"A": 950, "B": 900}, big_blind=100,
        action_order_by_street={"preflop": ("A", "B")},
        order_authoritative_by_street={"preflop": False},
        forced_bets_already_reflected=True,
    )
    m = ShadowNLHERulesEngine(config)
    m.apply(ev(1, RuleAction.SMALL_BLIND, "A", 50, street="preflop"))
    m.apply(ev(2, RuleAction.BIG_BLIND, "B", 100, street="preflop"))
    assert m.players["A"].remaining_stack == 950
    assert m.players["B"].remaining_stack == 900
    assert m.players["A"].street_contribution == 50
    assert m.players["B"].street_contribution == 100


def test_full_all_in_raise_with_exact_authoritative_stack_locks_actor():
    m = flop_model(stacks={"A": 1000, "B": 200, "C": 1000})
    m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO_ALL_IN, "B", target=200))
    assert row.reason_code is RuleReason.LEGAL_FULL_RAISE
    assert m.players["B"].all_in


def test_all_in_label_with_chips_behind_is_illegal():
    m = flop_model(stacks={"A": 1000, "B": 500, "C": 1000})
    m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO_ALL_IN, "B", target=200))
    assert row.reason_code is RuleReason.ILLEGAL_ALL_IN_AMOUNT_MISMATCH


def test_event_after_illegal_street_transition_is_unresolved_not_replayed_as_new_violation():
    m = flop_model(); m.apply(ev(1, RuleAction.BET, "A", 100))
    first = m.apply(ev(2, RuleAction.CHECK, "B", street="turn"))
    dependent = m.apply(ev(3, RuleAction.CHECK, "C", street="turn"))
    assert first.status is RulesStatus.ILLEGAL
    assert dependent.reason_code is RuleReason.UNRESOLVED_RULE_STATE


def test_next_minimum_raise_uses_last_full_increment_not_current_target():
    m = flop_model(bb=100)
    m.apply(ev(1, RuleAction.BET, "A", 500))
    row = m.apply(ev(2, RuleAction.RAISE_TO, "B", target=1300))
    assert row.last_full_raise_increment == 800
    assert row.min_full_raise == 2100


def test_adapter_projects_only_authoritative_forced_bet_semantics_and_keeps_raw_diagnostic():
    hand = {
        "authoritative_epoch_id": "epoch-forced-boundary",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1000, "B": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {
                "event_type": "posts_small_blind", "actor": "A", "actor_seat": 1,
                "actor_resolved": True, "amount": 50, "inferred": True,
                "inferred_reason": "authoritative_anchor",
            },
            {
                "event_type": "posts_small_blind", "actor": None, "actor_seat": None,
                "actor_resolved": False, "unresolved_actor": "noise", "amount": 50,
                "source": {"raw_line": "@ A posts small blind 50", "occurrence_id": "raw-sb"},
            },
            {"event_type": "posts_big_blind", "actor": "B", "actor_seat": 2, "amount": 100},
        ],
        "primary_betting_events": [], "uncalled_bet_returned_events": [],
    }

    first = validate_authoritative_hand(hand)
    second = validate_authoritative_hand(hand)
    forced_events = [row for row in first["events"] if row["action"] in {"SMALL_BLIND", "BIG_BLIND"}]
    diagnostics = first["adapter"]["forced_bet_projection_diagnostics"]

    assert first == second
    assert len(forced_events) == 2
    assert forced_events[0]["actor"] == "A"
    assert forced_events[0]["event_id"].startswith("forced:logical:")
    rejected = [row for row in diagnostics if not row["projected_to_rules"]]
    assert len(rejected) == 1
    assert rejected[0]["rules_adapter_classification"] == "CANONICAL_START_REJECTED_FORCED_BET_OBSERVATION"
    assert rejected[0]["source_occurrence_id"] == "raw-sb"


def test_adapter_keeps_distinct_or_contradictory_forced_bet_claims_visible():
    hand = {
        "authoritative_epoch_id": "epoch-forced-contradiction",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1000, "B": 1000, "C": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {"event_type": "posts_small_blind", "actor": "A", "actor_seat": 1, "amount": 50},
            {"event_type": "posts_big_blind", "actor": "B", "actor_seat": 2, "amount": 100},
            {"event_type": "posts_big_blind", "actor": "B", "actor_seat": 2, "amount": 120},
            {"event_type": "posts_big_blind", "actor": "C", "actor_seat": 3, "amount": 100},
        ],
        "primary_betting_events": [], "uncalled_bet_returned_events": [],
    }

    report = validate_authoritative_hand(hand)
    big_blinds = [row for row in report["events"] if row["action"] == "BIG_BLIND"]

    assert [(row["actor"], row["amount"]) for row in big_blinds] == [
        ("C", 100),
    ]
    diagnostics = report["adapter"]["forced_bet_projection_diagnostics"]
    rejected = [row for row in diagnostics if row["actor"] == "B"]
    assert [row["amount"] for row in rejected] == [100, 120]
    assert all(row["projected_to_rules"] is False for row in rejected)
    assert report["adapter"]["non_authoritative_forced_bet_count"] == 2


@pytest.mark.parametrize(
    ("action", "amount", "target"),
    [
        (RuleAction.BET, 100, None),
        (RuleAction.BET_ALL_IN, 100, None),
    ],
)
def test_unknown_stack_bet_cap_is_unresolved_but_structural_state_advances(action, amount, target):
    m = flop_model(stacks={"A": None, "B": 1000, "C": 1000})
    row = m.apply(ev(1, action, "A", amount=amount, target=target))

    assert row.status is RulesStatus.UNRESOLVED
    assert row.reason_code is RuleReason.UNRESOLVED_STACK
    assert row.details["structural_legality"] == "RULES_LEGAL"
    assert row.details["numeric_stack_cap_legality"] == "RULES_UNRESOLVED"
    assert row.details["state_advanced_from_authoritative_event"] is True
    assert m.current_target == 100
    if action is RuleAction.BET_ALL_IN:
        assert m.players["A"].all_in is True


def test_unknown_stack_call_cap_is_unresolved_and_can_structurally_close_round():
    m = flop_model(players=("A", "B"), stacks={"A": 1000, "B": None})
    assert m.apply(ev(1, RuleAction.BET, "A", 100)).status is RulesStatus.LEGAL
    row = m.apply(ev(2, RuleAction.CALL, "B", 100))

    assert row.status is RulesStatus.UNRESOLVED
    assert row.reason_code is RuleReason.UNRESOLVED_STACK
    assert row.street_closed_after is True
    assert m.players["B"].street_contribution == 100


def test_unknown_stack_raise_cap_is_unresolved_after_structural_min_raise_validation():
    m = flop_model(stacks={"A": 1000, "B": None, "C": 1000})
    m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO, "B", target=200))

    assert row.status is RulesStatus.UNRESOLVED
    assert row.reason_code is RuleReason.UNRESOLVED_STACK
    assert row.details["structural_reason_code"] == "LEGAL_FULL_RAISE"
    assert m.current_target == 200


def test_unknown_stack_short_all_in_is_unresolved_and_does_not_become_full_raise():
    m = flop_model(stacks={"A": 1000, "B": None, "C": 1000})
    m.apply(ev(1, RuleAction.BET, "A", 100))
    row = m.apply(ev(2, RuleAction.RAISE_TO_ALL_IN, "B", target=150))

    assert row.status is RulesStatus.UNRESOLVED
    assert row.reason_code is RuleReason.UNRESOLVED_STACK
    assert row.details["structural_reason_code"] == "LEGAL_SHORT_ALL_IN_RAISE"
    assert m.last_full_raise_increment == 100
    assert m.players["B"].all_in is True


def test_unknown_stack_forced_bet_is_structurally_applied_but_cap_unresolved():
    m = engine(stacks={"A": None, "B": 1000, "C": 1000})
    row = m.apply(ev(1, RuleAction.SMALL_BLIND, "A", 50, street="preflop"))

    assert row.status is RulesStatus.UNRESOLVED
    assert row.reason_code is RuleReason.UNRESOLVED_STACK
    assert row.details["structural_legality"] == "RULES_LEGAL"
    assert m.players["A"].street_contribution == 50


def test_uncalled_return_does_not_require_remaining_stack_knowledge():
    m = flop_model(players=("A", "B"), stacks={"A": None, "B": 100})
    assert m.apply(ev(1, RuleAction.BET, "A", 300)).status is RulesStatus.UNRESOLVED
    assert m.apply(ev(2, RuleAction.CALL_ALL_IN, "B", 100)).status is RulesStatus.LEGAL
    row = m.apply(ev(3, RuleAction.RETURN, "A", 200))

    assert row.status is RulesStatus.LEGAL
    assert row.reason_code is RuleReason.LEGAL_UNCALLED_RETURN
    assert m.players["A"].street_contribution == 100


def test_fold_and_check_do_not_require_stack_cap_evidence():
    check_model = flop_model(players=("A", "B"), stacks={"A": None, "B": None})
    check = check_model.apply(ev(1, RuleAction.CHECK, "A"))
    fold_model = flop_model(players=("A", "B"), stacks={"A": None, "B": None})
    fold = fold_model.apply(ev(1, RuleAction.FOLD, "A"))

    assert check.status is RulesStatus.LEGAL
    assert check.details["numeric_stack_cap_legality"] == "NOT_REQUIRED"
    assert fold.status is RulesStatus.LEGAL
    assert fold.details["numeric_stack_cap_legality"] == "NOT_REQUIRED"


def test_out_of_order_direct_action_is_diagnostic_and_does_not_mutate_state():
    m = flop_model(ordered=True)
    before_pending = set(m.pending_responders)

    row = m.apply(ev(1, RuleAction.BET, "B", 100))

    assert row.reason_code is RuleReason.UNRESOLVED_ORDER_GAP
    assert row.details["state_advanced_from_authoritative_event"] is False
    assert m.current_target == 0
    assert m.players["B"].total_contribution == 0
    assert m.pending_responders == before_pending


def test_sitting_out_player_remains_live_and_uses_canonical_auto_actions():
    config = RulesConfig(
        epoch_id="sitout",
        players=("A", "B", "C"),
        seat_by_player={"A": 1, "B": 2, "C": 3},
        starting_stacks={"A": 1000, "B": None, "C": 1000},
        big_blind=100,
        action_order_by_street={street: ("A", "B", "C") for street in ("preflop", "flop", "turn", "river")},
        order_authoritative_by_street={street: True for street in ("preflop", "flop", "turn", "river")},
        sitting_out_players=("B",),
    )
    m = ShadowNLHERulesEngine(config)

    assert m.live_players == {"A", "B", "C"}
    assert m.eligible_players == {"A", "C"}
    assert m._expected_actor() == "A"
    assert m.apply(ev(1, RuleAction.CHECK, "A", street="preflop")).status is RulesStatus.LEGAL
    automatic = m.apply(RuleEvent(
        event_id="e2", order=2, action=RuleAction.CHECK, actor="B",
        street="preflop", source={"automatic": True, "seat_state": "SITOUT"},
    ))
    assert automatic.status is RulesStatus.LEGAL
    assert automatic.reason_code is RuleReason.LEGAL_CHECK
    assert automatic.details["numeric_stack_cap_legality"] == "NOT_REQUIRED"


def test_side_pot_projection_uses_contribution_caps_and_showdown_eligibility():
    m = flop_model(
        players=("A", "B", "C"),
        stacks={"A": 1000, "B": 300, "C": 100},
    )
    m.apply(ev(1, RuleAction.BET, "A", 300))
    m.apply(ev(2, RuleAction.CALL_ALL_IN, "B", 300))
    m.apply(ev(3, RuleAction.CALL_ALL_IN, "C", 100))

    report = m.final_report()

    assert [(pot["pot_type"], pot["amount"]) for pot in report["pot_projection"]] == [
        ("MAIN_POT", 300),
        ("SIDE_POT_1", 400),
    ]
    assert report["pot_projection"][0]["eligible_winners"] == ["A", "B", "C"]
    assert report["pot_projection"][1]["eligible_winners"] == ["A", "B"]
    assert report["total_pot_projected"] == 700
    assert report["state_invariants_status"] == "INVARIANTS_VALID"


def test_final_state_exposes_phase_owed_reopening_and_expected_actor():
    m = flop_model(players=("A", "B"), stacks={"A": 1000, "B": 1000})
    m.phase = HandPhase.FLOP
    m.phase_history = [HandPhase.INIT.value, HandPhase.PREFLOP.value, HandPhase.FLOP.value]
    m.apply(ev(1, RuleAction.BET, "A", 100))

    state = m.final_report()["final_shadow_state"]

    assert state["phase"] == "FLOP"
    assert state["phase_history"] == ["INIT", "PREFLOP", "FLOP"]
    assert state["expected_actor"] == "B"
    assert state["players"]["B"]["action_owed"] is True
    assert state["players"]["B"]["amount_to_call"] == 100
    assert state["players"]["B"]["reopening_eligible"] is True
    assert state["players"]["A"]["acted_since_last_full_raise"] is True


def test_adapter_keeps_normalized_sitout_as_occupied_automatic_responder():
    hand = {
        "authoritative_epoch_id": "epoch-sitout",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1000, "C": 1000},
        "starting_stack_normalization": {
            "seats": {2: {"seat_state": "SITOUT"}},
        },
        "blinds": {"small_blind": 50, "big_blind": 100},
        "button_seat": 3,
        "forced_bets": [],
        "primary_betting_events": [],
        "uncalled_bet_returned_events": [],
    }

    report = validate_authoritative_hand(hand)

    assert report["adapter"]["sitting_out_players"] == ["B"]
    player = report["final_shadow_state"]["players"]["B"]
    assert player["sitting_out"] is True
    assert player["active"] is True
    assert player["occupied"] is True
    assert player["live"] is True
    assert player["seat_state"] == "SITOUT"
    assert player["action_owed"] is False

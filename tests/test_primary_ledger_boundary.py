from __future__ import annotations

from copy import deepcopy

from app.poker.primary_betting import apply_primary_betting_reconstruction
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.shadow_validation import ContinuousChipAccountingEngine


def _legacy(kind, actor=None, amount=None, street="preflop", frame=1):
    return {
        "event_type": kind, "actor": actor, "amount": amount, "street": street,
        "source": {"event_index": frame, "source_frame_index": frame, "merge_frame_pos": frame},
    }


def _primary(action, actor="A", seat=1, incremental=100, total=100, *, street="preflop", frame=10, status="SUPPORTED", event_id=None, poker_status="SUPPORTED", raw=None, raise_to=None):
    kind = {
        "CALL": "calls", "CALL_ALL_IN": "calls_all_in", "BET": "bets",
        "BET_ALL_IN": "bets", "RAISE_TO": "raises_to",
        "RAISE_TO_ALL_IN": "raises_to_all_in", "FOLD": "folds", "CHECK": "checks",
    }[action]
    return {
        "primary": True, "event_type": kind, "semantic_action": action,
        "actor": actor, "actor_seat": seat, "expected_actor": actor,
        "expected_actor_seat": seat, "street": street, "source_frame_index": frame,
        "merge_frame_pos": frame, "incremental_amount": incremental,
        "total_street_contribution": total, "raise_to": raise_to,
        "status": status, "poker_math": {"status": poker_status},
        "primary_event_id": event_id, "raw_sizing_ocr": raw,
    }


def _hand(primary=None, *, forced=None, legacy=None, ante_pool=0, seats=None):
    seat_map = seats or {1: "A", 2: "B", 3: "C"}
    forced = forced or []
    events = list(forced) + list(legacy or [])
    return {
        "hand_id": "fixture", "authoritative_epoch_id": "epoch-1",
        "seat_map": seat_map, "active_players_at_hand_start": list(seat_map.values()),
        "starting_stacks": {name: 5_000 for name in seat_map.values()},
        "forced_bets": list(forced),
        "hh_like_canonical_order": [{"event": deepcopy(row)} for row in events],
        "primary_betting_events": list(primary or []),
        "starting_stack_normalization": {"displayed_ante_pool": ante_pool, "seats": {}},
        "lifecycle": {"hand_closed": False},
    }


def _analyze(hand):
    return ContinuousChipAccountingEngine().analyze_hand(hand, completed=False)


def _rows_for_epoch(*streets):
    return [
        {"merge_frame_pos": i, "source_frame_index": i, "timestamp_sec": float(i), "street": street,
         "action_bet_changed_by_seat": {}, "sizing_candidate_by_seat": {},
         "sizing_raw_text_by_seat": {}, "sizing_confidence_by_seat": {},
         "sizing_status_by_seat": {}, "stack_delta_by_seat": {}, "stack_chips_by_seat": {}}
        for i, street in enumerate(streets, 100)
    ]


def _reconstruction_hand():
    return {
        "hand_id": "reset", "authoritative_epoch_id": "epoch-reset",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1000, "B": 1000, "C": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {**_legacy("posts_small_blind", "B", 50), "actor_seat": 2},
            {**_legacy("posts_big_blind", "C", 100), "actor_seat": 3},
        ],
    }


def test_01_new_epoch_initializes_preflop():
    hand = _reconstruction_hand()
    report = apply_primary_betting_reconstruction(hand, anchors=_rows_for_epoch("preflop"), start_merge_pos=100)
    assert report["final_state"]["street"] == "preflop"


def test_02_stale_boundary_flop_cannot_poison_new_epoch():
    hand = _reconstruction_hand()
    report = apply_primary_betting_reconstruction(hand, anchors=_rows_for_epoch("flop"), start_merge_pos=100)
    assert report["final_state"]["street"] == "preflop"
    assert report["stale_epoch_street_observations_ignored"] == 1


def test_03_fresh_current_epoch_flop_waits_for_preflop_closure_after_boundary():
    hand = _reconstruction_hand()
    report = apply_primary_betting_reconstruction(hand, anchors=_rows_for_epoch("flop", "flop"), start_merge_pos=100)
    assert report["final_state"]["street"] == "preflop"
    assert report["street_transition_observations"][-1]["decision"] == (
        "REJECTED_PREVIOUS_ROUND_OPEN"
    )


def test_04_aggregate_ante_enters_with_zero_actors():
    report = _analyze(_hand(ante_pool=280))
    assert report["accounting"]["net_pot"] == 280
    assert report["ante_pool"] == {"ante_pool_total_chips": 280, "ante_attributed_chips": 0, "ante_unattributed_chips": 280}


def test_05_later_ante_attribution_does_not_double_count():
    report = _analyze(_hand(ante_pool=280, forced=[_legacy("posts_ante", "A", 40)]))
    assert report["accounting"]["net_pot"] == 280


def test_06_partial_ante_attribution_preserves_total():
    report = _analyze(_hand(ante_pool=280, forced=[_legacy("posts_ante", "A", 40), _legacy("posts_ante", "B", 40, frame=2)]))
    assert report["ante_pool"]["ante_unattributed_chips"] == 200


def test_07_full_ante_attribution_preserves_total():
    forced = [_legacy("posts_ante", name, 40, frame=seat) for seat, name in enumerate("ABCDEFG", 1)]
    report = _analyze(_hand(ante_pool=280, forced=forced, seats={i: name for i, name in enumerate("ABCDEFG", 1)}))
    assert report["ante_pool"]["ante_unattributed_chips"] == 0
    assert report["accounting"]["net_pot"] == 280


def test_08_h6_initial_forced_state_is_805():
    forced = [_legacy("posts_small_blind", "B", 175), _legacy("posts_big_blind", "C", 350, frame=2)]
    report = _analyze(_hand(ante_pool=280, forced=forced))
    assert report["accounting"]["net_pot"] == 805


def test_09_accepted_primary_bet_changes_ledger():
    report = _analyze(_hand([_primary("BET", incremental=200, total=200, street="flop", frame=20)], legacy=[_legacy("street_flop", street="flop", frame=10)]))
    assert report["accounting"]["net_pot"] == 200


def test_10_accepted_primary_call_changes_ledger():
    forced = [_legacy("posts_big_blind", "B", 100)]
    report = _analyze(_hand([_primary("CALL", incremental=100, total=100)], forced=forced))
    assert report["accounting"]["net_pot"] == 200


def test_11_accepted_primary_raise_changes_by_incremental_delta():
    forced = [_legacy("posts_big_blind", "B", 100)]
    report = _analyze(_hand([_primary("RAISE_TO", incremental=300, total=300, raise_to=300)], forced=forced))
    assert report["players"]["A"]["preflop_contribution"] == 300


def test_12_primary_fold_changes_state_and_zero_chips():
    forced = [_legacy("posts_big_blind", "B", 100)]
    report = _analyze(_hand([_primary("FOLD", incremental=0, total=0)], forced=forced))
    assert report["players"]["A"]["folded"] is True and report["accounting"]["net_pot"] == 100


def test_13_primary_check_adds_zero_chips():
    report = _analyze(_hand([_primary("CHECK", incremental=0, total=0)]))
    assert report["accounting"]["net_pot"] == 0


def test_14_contradicted_primary_is_rejected():
    report = _analyze(_hand([_primary("BET", status="CONTRADICTED")]))
    assert report["accounting"]["net_pot"] == 0
    assert report["primary_action_projection"][0]["projection_status"] == "REJECTED_CONTRADICTED"


def test_15_unresolved_primary_is_rejected():
    report = _analyze(_hand([_primary("BET", status="UNRESOLVED")]))
    assert report["accounting"]["net_pot"] == 0


def test_16_repeated_primary_event_id_applies_once():
    event = _primary("BET", event_id="same", street="flop", frame=20)
    report = _analyze(_hand([event, deepcopy(event)], legacy=[_legacy("street_flop", street="flop", frame=10)]))
    assert report["accounting"]["net_pot"] == 100
    assert [row["projection_status"] for row in report["primary_action_projection"]] == ["APPLIED", "ALREADY_APPLIED"]


def test_17_h4_raw_11596_resolved_1596_only():
    report = _analyze(_hand([_primary("BET", incremental=1596, total=1596, street="river", frame=40, raw="11596")], legacy=[_legacy("street_flop", street="flop", frame=10), _legacy("street_turn", street="turn", frame=20), _legacy("street_river", street="river", frame=30)]))
    assert report["accounting"]["net_pot"] == 1596


def test_18_bb_call_total_600_applies_incremental_300():
    forced = [_legacy("posts_big_blind", "A", 300)]
    primary = [_primary("RAISE_TO", actor="B", seat=2, incremental=600, total=600, raise_to=600, frame=10), _primary("CALL", actor="A", seat=1, incremental=300, total=600, frame=20)]
    report = _analyze(_hand(primary, forced=forced))
    assert report["players"]["A"]["preflop_contribution"] == 600
    assert report["players"]["A"]["predicted_ending_stack"] == 4400


def test_19_h1_turn_bet_1415_applies():
    report = _analyze(_hand([_primary("BET", incremental=1415, total=1415, street="turn", frame=30)], legacy=[_legacy("street_flop", street="flop", frame=10), _legacy("street_turn", street="turn", frame=20)]))
    assert report["players"]["A"]["turn_contribution"] == 1415


def test_20_h4_preflop_raise_600_not_lost():
    forced = [_legacy("posts_big_blind", "B", 300)]
    report = _analyze(_hand([_primary("RAISE_TO", incremental=600, total=600, raise_to=600)], forced=forced))
    assert report["primary_action_projection"][0]["ledger_after"] == 900


def test_21_h4_river_bet_1596_not_lost():
    test_17_h4_raw_11596_resolved_1596_only()


def test_22_sitout_forced_blind_remains_in_pot():
    report = _analyze(_hand(ante_pool=280, forced=[_legacy("posts_big_blind", "C", 350)]))
    assert report["accounting"]["net_pot"] == 630


def test_23_sitout_facing_positive_owed_auto_folds():
    hand = _reconstruction_hand()
    hand["starting_stack_normalization"] = {"seats": {3: {"seat_state": "SITOUT"}}}
    row = _rows_for_epoch("preflop")[0]
    row.update({"action_bet_changed_by_seat": {1: True, 2: True}, "sizing_candidate_by_seat": {1: 300, 2: 300}, "sizing_raw_text_by_seat": {1: "300", 2: "300"}, "sizing_confidence_by_seat": {1: .9, 2: .9}, "sizing_status_by_seat": {1: "READ", 2: "READ"}})
    report = apply_primary_betting_reconstruction(hand, anchors=[row], start_merge_pos=100)
    assert any(event.get("operational_action") == "SITOUT_AUTO_FOLD" for event in report["events"])


def test_24_empty_seat_is_outside_action_order():
    hand = _reconstruction_hand()
    assert 4 not in hand["seat_map"]
    report = apply_primary_betting_reconstruction(hand, anchors=_rows_for_epoch("preflop"), start_merge_pos=100)
    assert "P4" not in report["final_state"]["players"]


def test_25_legacy_chat_action_cannot_duplicate_primary():
    legacy = [_legacy("bets", "A", 999, street="flop", frame=20), _legacy("street_flop", street="flop", frame=10)]
    projection = project_primary_ledger_events(_hand([_primary("BET", incremental=200, total=200, street="flop", frame=20)], legacy=legacy))
    bets = [event for event in projection["events"] if event.get("event_type") == "bets"]
    assert len(bets) == 1 and bets[0]["amount"] == 200


def test_exact_source_and_pot_correction_is_ledger_grade():
    event = _primary("BET", incremental=200, total=200, street="river", frame=40)
    event.update({
        "evidence_source": "source_numeric+exact_pot",
        "source_action_evidence": {"event_type": "bets", "amount": 200},
        "center_collected_pot_chips": 500,
        "other_outstanding_bets_chips": 0,
        "top_live_pot_chips": 700,
        "contradictions": [{"code": "sizing_contradicted_by_live_pot"}],
    })
    projection = project_primary_ledger_events(
        _hand(
            [event],
            legacy=[
                _legacy("street_flop", street="flop", frame=10),
                _legacy("street_turn", street="turn", frame=20),
                _legacy("street_river", street="river", frame=30),
            ],
        )
    )

    assert projection["projection_table"][0]["projection_status"] == "APPLIED"
    assert next(row for row in projection["events"] if row.get("primary"))["amount"] == 200

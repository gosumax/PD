from __future__ import annotations

from copy import deepcopy

from app.parsers.chat_parser import ChatParser
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.shadow_validation import ContinuousChipAccountingEngine


def _source(frame: int, *, raw: str = "observed settlement", occurrence: str | None = None):
    return {
        "event_index": frame,
        "source_frame_index": frame,
        "merge_frame_pos": frame,
        "raw_line": raw,
        "normalized_line": raw,
        "timestamp": f"00:{frame:02d}",
        "chip_occurrence_id": occurrence or f"occ-{frame}",
    }


def _legacy(kind: str, actor: str | None, amount: int | None, *, street="preflop", frame=1, raw="observed settlement"):
    return {
        "event_type": kind,
        "actor": actor,
        "amount": amount,
        "street": street,
        "source": _source(frame, raw=raw),
    }


def _primary(
    action: str,
    *,
    actor="A",
    seat=1,
    incremental=0,
    total=0,
    street="preflop",
    frame=10,
    top=None,
    center=None,
):
    kind = {
        "BET": "bets",
        "RAISE_TO": "raises_to",
        "CALL": "calls",
        "FOLD": "folds",
        "CHECK": "checks",
    }[action]
    return {
        "primary": True,
        "event_type": kind,
        "semantic_action": action,
        "actor": actor,
        "actor_seat": seat,
        "expected_actor": actor,
        "expected_actor_seat": seat,
        "street": street,
        "source_frame_index": frame,
        "merge_frame_pos": frame,
        "incremental_amount": incremental,
        "total_street_contribution": total,
        "raise_to": total if action == "RAISE_TO" else None,
        "status": "SUPPORTED",
        "poker_math": {"status": "SUPPORTED"},
        "top_live_pot_chips": top,
        "center_collected_pot_chips": center,
    }


def _hand(primary, *, forced=None, settlement=None, ante_pool=0, pot_observations=None):
    forced = list(forced or [])
    settlement = list(settlement or [])
    return {
        "hand_id": "settlement-fixture",
        "authoritative_epoch_id": "epoch-settlement",
        "authoritative_epoch_start_frame": 0,
        "authoritative_epoch_end_frame": 100,
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 10_000, "B": 10_000, "C": 10_000},
        "forced_bets": forced,
        "uncalled_bet_returned_events": [
            row for row in settlement if row["event_type"] == "uncalled_bet_returned"
        ],
        "winner_events": [
            row for row in settlement if row["event_type"] != "uncalled_bet_returned"
        ],
        "hh_like_canonical_order": [
            {"event": deepcopy(row)} for row in forced + settlement
        ],
        "primary_betting_events": list(primary),
        "starting_stack_normalization": {"displayed_ante_pool": ante_pool, "seats": {}},
        "pot_observations": list(pot_observations or []),
        "lifecycle": {"hand_closed": False},
    }


def _analyze(hand):
    return ContinuousChipAccountingEngine().analyze_hand(hand, completed=False)


def test_impossible_return_is_not_applied_to_ledger():
    hand = _hand(
        [_primary("CHECK", frame=10)],
        settlement=[_legacy("uncalled_bet_returned", "A", 50, frame=20)],
    )
    report = _analyze(hand)
    assert report["accounting"]["net_pot"] == 0
    assert report["settlement_projection"][0]["settlement_status"] == "REJECTED_NO_SOURCE_CONTRIBUTION"


def test_return_cannot_exceed_authoritative_unmatched_contribution():
    forced = [_legacy("posts_big_blind", "B", 100)]
    primary = [_primary("RAISE_TO", incremental=200, total=200, frame=10)]
    returned = _legacy("uncalled_bet_returned", "A", 150, frame=20)
    report = _analyze(_hand(primary, forced=forced, settlement=[returned]))
    row = report["settlement_projection"][0]
    assert row["expected_unmatched"] == 100
    assert row["settlement_status"] == "REJECTED_AMOUNT_TOO_LARGE"
    assert report["accounting"]["net_pot"] == 300


def test_return_cannot_compensate_absent_voluntary_action():
    forced = [
        _legacy("posts_small_blind", "A", 175),
        _legacy("posts_big_blind", "B", 350, frame=2),
    ]
    returned = _legacy("uncalled_bet_returned", "A", 350, frame=30)
    report = _analyze(
        _hand([_primary("FOLD", actor="C", seat=3, frame=20)], forced=forced, settlement=[returned], ante_pool=280)
    )
    row = report["settlement_projection"][0]
    assert row["actor_street_contribution"] == 175
    assert row["expected_unmatched"] == 0
    assert row["settlement_status"] == "REJECTED_NO_SOURCE_CONTRIBUTION"
    assert report["accounting"]["net_pot"] == 805


def test_repeated_return_observation_applies_exactly_once():
    primary = [_primary("BET", incremental=200, total=200, street="river", frame=10)]
    first = _legacy("uncalled_bet_returned", "A", 200, street="river", frame=20)
    second = _legacy("uncalled_bet_returned", "A", 200, street="river", frame=21)
    report = _analyze(_hand(primary, settlement=[first, second]))
    assert [row["settlement_status"] for row in report["settlement_projection"]] == [
        "APPLIED",
        "ALREADY_APPLIED",
    ]
    assert report["players"]["A"]["returned_chips"] == 200
    assert report["accounting"]["net_pot"] == 0


def test_evidence_backed_uncalled_return_still_applies():
    primary = [
        _primary(
            "BET", incremental=200, total=200, street="river", frame=10,
            top=300, center=100,
        )
    ]
    returned = _legacy("uncalled_bet_returned", "A", 200, street="river", frame=20)
    pot = [{
        "source_frame_index": 20,
        "street": "river",
        "pot_top_observed_chips": 100,
        "pot_center_observed_chips": 100,
    }]
    report = _analyze(_hand(primary, settlement=[returned], pot_observations=pot))
    row = report["settlement_projection"][0]
    assert row["physical_evidence"]["status"] == "SUPPORTED"
    assert row["settlement_status"] == "APPLIED"
    assert report["accounting"]["net_pot"] == 0


def test_physical_contradiction_rejects_otherwise_matching_return():
    primary = [
        _primary(
            "BET", incremental=200, total=200, street="river", frame=10,
            top=300, center=100,
        )
    ]
    returned = _legacy("uncalled_bet_returned", "A", 200, street="river", frame=20)
    pot = [{
        "source_frame_index": 20,
        "street": "river",
        "pot_top_observed_chips": 250,
        "pot_center_observed_chips": 100,
    }]
    report = _analyze(_hand(primary, settlement=[returned], pot_observations=pot))
    assert report["settlement_projection"][0]["settlement_status"] == "REJECTED_PHYSICAL_CONTRADICTION"
    assert report["accounting"]["net_pot"] == 200


def test_h4_glued_leading_group_resolves_from_same_raw_observation():
    raw = "[1:48] @ garrrik nonyyaet o6patHo , HeyDaBHeHHYWO CcTaBky1 596 |"
    parsed = ChatParser().parse_chip_occurrences(
        [raw], known_nicks_map={1: "garrik"}, occurrence_ids=["h4-return"]
    )[0]
    assert parsed["amount"] == 1596
    assert parsed["normalized_amount_candidate"] == 596
    assert parsed["raw_amount_candidate"] == 1596
    assert parsed["amount_resolution_source"] == "raw_settlement_tail_grouping"

    forced = [
        _legacy("posts_small_blind", "B", 150),
        _legacy("posts_big_blind", "C", 300, frame=2),
    ]
    primary = [
        _primary("RAISE_TO", actor="A", incremental=600, total=600, frame=10),
        _primary(
            "BET", actor="A", incremental=1596, total=1596,
            street="river", frame=30, top=4787, center=3191,
        ),
    ]
    returned = {
        "event_type": "uncalled_bet_returned",
        "actor": "A",
        "actor_seat": 1,
        "amount": parsed["amount"],
        "normalized_amount_candidate": parsed["normalized_amount_candidate"],
        "raw_amount_candidate": parsed["raw_amount_candidate"],
        "amount_resolution_source": parsed["amount_resolution_source"],
        "parse_confidence": parsed["parse_confidence"],
        "street": "river",
        "source": {
            **_source(40, raw=raw, occurrence="h4-return"),
            "normalized_line": parsed["normalized_line"],
        },
    }
    pot = [{
        "source_frame_index": 40,
        "street": "river",
        "pot_top_observed_chips": 3191,
        "pot_center_observed_chips": 3191,
    }]
    report = _analyze(
        _hand(primary, forced=forced, settlement=[returned], ante_pool=245, pot_observations=pot)
    )
    row = report["settlement_projection"][0]
    assert (row["ledger_before"], row["ledger_after"]) == (2891, 1295)
    assert row["expected_unmatched"] == 1596
    assert row["settlement_status"] == "APPLIED"


def test_h6_unresolved_raise_cannot_enable_return_accounting():
    test_return_cannot_compensate_absent_voluntary_action()


def test_settlement_observed_before_later_primary_action_is_wrong_hand():
    returned = _legacy("uncalled_bet_returned", "A", 200, street="river", frame=10)
    primary = [_primary("BET", incremental=200, total=200, street="river", frame=20)]
    projection = project_primary_ledger_events(_hand(primary, settlement=[returned]))
    assert projection["settlement_projection"][0]["settlement_status"] == "REJECTED_WRONG_HAND"


def test_repeated_payout_observation_applies_exactly_once():
    primary = [_primary("BET", incremental=200, total=200, street="river", frame=10)]
    first = _legacy("collected_main_pot", "A", 200, street="showdown", frame=20)
    second = _legacy("collected_main_pot", "A", 200, street="showdown", frame=21)
    projection = project_primary_ledger_events(_hand(primary, settlement=[first, second]))
    assert [row["settlement_status"] for row in projection["settlement_projection"]] == [
        "APPLIED",
        "ALREADY_APPLIED",
    ]
    payouts = [
        row for row in projection["events"] if row.get("event_type") == "collected_main_pot"
    ]
    assert len(payouts) == 1

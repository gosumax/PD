from __future__ import annotations

from copy import deepcopy
import json

from app.poker.rules import adapter as rules_adapter
from app.poker.rules.adapter import validate_authoritative_hand
from scripts.build_shadow_nlhe_rules_report import build


def _primary(action: str, actor: str, seat: int, incremental: int, total: int, frame: int):
    return {
        "primary_event_id": f"primary:{frame}:{actor}:{action}",
        "primary": True,
        "primary_path_status": "PRIMARY_ACCEPTED",
        "status": "SUPPORTED",
        "poker_math": {"status": "SUPPORTED"},
        "event_type": {
            "BET": "bets",
            "CALL": "calls",
            "CALL_ALL_IN": "calls_all_in",
        }[action],
        "semantic_action": action,
        "actor": actor,
        "actor_seat": seat,
        "expected_actor": actor,
        "expected_actor_seat": seat,
        "street": "preflop",
        "incremental_amount": incremental,
        "total_street_contribution": total,
        "source_frame_index": frame,
        "merge_frame_pos": frame,
    }


def _settlement(
    kind: str,
    actor: str | None,
    amount: int,
    frame: int,
    *,
    occurrence: str | None = None,
):
    return {
        "event_type": kind,
        "actor": actor,
        "actor_seat": {"A": 1, "B": 2, "C": 3}.get(actor),
        "amount": amount,
        "street": "preflop" if kind == "uncalled_bet_returned" else "showdown",
        "source": {
            "event_index": frame,
            "source_frame_index": frame,
            "merge_frame_pos": frame,
            "timestamp": f"00:{frame:02d}",
            "raw_line": f"observed {kind} {actor} {amount}",
            "normalized_line": f"observed {kind} {actor} {amount}",
            "chip_occurrence_id": occurrence or f"occ-{frame}",
        },
    }


def _hand(primary, settlement, *, stacks=None):
    settlement = list(settlement)
    return {
        "hand_id": "rules-settlement-fixture",
        "authoritative_epoch_id": "epoch-rules-settlement",
        "authoritative_epoch_start_frame": 0,
        "authoritative_epoch_end_frame": 100,
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": stacks or {"A": 10_000, "B": 10_000, "C": 10_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [],
        "primary_betting_events": list(primary),
        "uncalled_bet_returned_events": [
            row for row in settlement if row["event_type"] == "uncalled_bet_returned"
        ],
        "winner_events": [
            row for row in settlement if row["event_type"] != "uncalled_bet_returned"
        ],
        "hh_like_canonical_order": [{"event": deepcopy(row)} for row in settlement],
        "starting_stack_normalization": {"displayed_ante_pool": 0, "seats": {}},
        "pot_observations": [],
    }


def _rules_returns(report):
    return [row for row in report["events"] if row["action"] == "UNCALLED_RETURN"]


def _diagnostic_returns(report):
    return [
        row
        for row in report["adapter"]["settlement_projection_diagnostics"]
        if row["event_type"] == "uncalled_bet_returned"
    ]


def test_authoritative_legal_return_is_projected_exactly_once():
    primary = [
        _primary("BET", "A", 1, 300, 300, 10),
        _primary("CALL_ALL_IN", "B", 2, 100, 100, 20),
    ]
    report = validate_authoritative_hand(
        _hand(primary, [_settlement("uncalled_bet_returned", "A", 200, 30)], stacks={"A": 1000, "B": 100, "C": 1000})
    )

    returns = _rules_returns(report)
    assert len(returns) == 1
    assert returns[0]["event_rules_status"] == "RULES_LEGAL"
    assert returns[0]["reason_code"] == "LEGAL_UNCALLED_RETURN"
    assert returns[0]["details"]["physical_ledger_status"] == "APPLIED"
    assert report["adapter"]["projected_return_count"] == 1


def test_rejected_return_is_not_projected_but_remains_diagnostic():
    primary = [
        _primary("BET", "A", 1, 100, 100, 10),
        _primary("CALL", "B", 2, 100, 100, 20),
    ]
    report = validate_authoritative_hand(
        _hand(primary, [_settlement("uncalled_bet_returned", "A", 50, 30)])
    )

    assert _rules_returns(report) == []
    diagnostic = _diagnostic_returns(report)[0]
    assert diagnostic["settlement_status"] == "REJECTED_NO_SOURCE_CONTRIBUTION"
    assert diagnostic["rules_adapter_classification"] == "UPSTREAM_REJECTED_RETURN"
    assert diagnostic["projected_to_rules"] is False
    assert diagnostic["raw_source_text"] == "observed uncalled_bet_returned A 50"
    assert diagnostic["reason"] == "authoritative_ledger_has_no_unmatched_actor_contribution"


def test_unresolved_and_missing_verdict_returns_are_not_promoted():
    unresolved = validate_authoritative_hand(
        _hand([_primary("BET", "A", 1, 100, 100, 10)], [_settlement("uncalled_bet_returned", None, 100, 20)])
    )
    assert _rules_returns(unresolved) == []
    assert _diagnostic_returns(unresolved)[0]["settlement_status"] == "UNRESOLVED_ACTOR"

    no_primary = _hand([], [_settlement("uncalled_bet_returned", "A", 100, 20)])
    missing = validate_authoritative_hand(no_primary)
    assert _rules_returns(missing) == []
    diagnostic = _diagnostic_returns(missing)[0]
    assert diagnostic["settlement_status"] is None
    assert diagnostic["reason"] == "authoritative_settlement_verdict_unavailable"


def test_authoritative_impossible_return_is_still_rejected_by_rules(monkeypatch):
    primary = [
        _primary("BET", "A", 1, 100, 100, 10),
        _primary("CALL", "B", 2, 100, 100, 20),
    ]
    hand = _hand(primary, [_settlement("uncalled_bet_returned", "A", 50, 30)])
    real_project = rules_adapter.project_primary_ledger_events

    def authoritative_fixture(value):
        projection = real_project(value)
        projection["settlement_projection"][0]["settlement_status"] = "APPLIED"
        projection["settlement_projection"][0]["validation_status"] = "SUPPORTED"
        return projection

    monkeypatch.setattr(rules_adapter, "project_primary_ledger_events", authoritative_fixture)
    report = validate_authoritative_hand(hand)

    returned = _rules_returns(report)[0]
    assert returned["details"]["physical_ledger_status"] == "APPLIED"
    assert returned["event_rules_status"] == "RULES_ILLEGAL"
    assert returned["reason_code"] == "ILLEGAL_RETURN_WITHOUT_UNMATCHED"


def test_duplicate_authoritative_return_and_already_applied_are_idempotent():
    primary = [
        _primary("BET", "A", 1, 300, 300, 10),
        _primary("CALL_ALL_IN", "B", 2, 100, 100, 20),
    ]
    first = _settlement("uncalled_bet_returned", "A", 200, 30, occurrence="first")
    replay = _settlement("uncalled_bet_returned", "A", 200, 31, occurrence="adjacent-replay")
    hand = _hand(primary, [first, replay], stacks={"A": 1000, "B": 100, "C": 1000})

    report = validate_authoritative_hand(hand)
    diagnostics = _diagnostic_returns(report)
    assert [row["settlement_status"] for row in diagnostics] == ["APPLIED", "ALREADY_APPLIED"]
    assert [row["projected_to_rules"] for row in diagnostics] == [True, False]
    assert diagnostics[1]["rules_adapter_classification"] == "SKIPPED_DUPLICATE_AUTHORITATIVE_RETURN"
    assert len(_rules_returns(report)) == 1
    assert report["final_shadow_state"]["players"]["A"]["street_contribution"] == 100


def test_repeated_adapter_validation_is_semantically_identical_and_read_only():
    hand = _hand(
        [_primary("BET", "A", 1, 300, 300, 10), _primary("CALL_ALL_IN", "B", 2, 100, 100, 20)],
        [_settlement("uncalled_bet_returned", "A", 200, 30)],
        stacks={"A": 1000, "B": 100, "C": 1000},
    )
    frozen = deepcopy(hand)
    first = validate_authoritative_hand(hand)
    second = validate_authoritative_hand(hand)

    assert first == second
    assert hand == frozen
    assert first["production_output_unchanged"] is True


def test_multiple_contribution_caps_keep_legal_return_supported():
    primary = [
        _primary("BET", "A", 1, 1000, 1000, 10),
        _primary("CALL_ALL_IN", "B", 2, 700, 700, 20),
        _primary("CALL_ALL_IN", "C", 3, 500, 500, 25),
    ]
    report = validate_authoritative_hand(
        _hand(
            primary,
            [_settlement("uncalled_bet_returned", "A", 300, 30)],
            stacks={"A": 2000, "B": 700, "C": 500},
        )
    )
    assert _rules_returns(report)[0]["reason_code"] == "LEGAL_UNCALLED_RETURN"
    assert report["final_shadow_state"]["players"]["A"]["street_contribution"] == 700


def test_stale_replayed_return_is_not_projected():
    primary = [_primary("BET", "A", 1, 200, 200, 40)]
    stale = _settlement("uncalled_bet_returned", "A", 200, 10)
    report = validate_authoritative_hand(_hand(primary, [stale]))

    assert _rules_returns(report) == []
    assert _diagnostic_returns(report)[0]["settlement_status"] == "REJECTED_WRONG_HAND"


def test_accepted_payout_is_preserved_when_adjacent_return_is_rejected():
    primary = [
        _primary("BET", "A", 1, 100, 100, 10),
        _primary("CALL", "B", 2, 100, 100, 20),
    ]
    payout = _settlement("collected_main_pot", "A", 200, 30)
    rejected_return = _settlement("uncalled_bet_returned", "A", 50, 40)
    report = validate_authoritative_hand(_hand(primary, [payout, rejected_return]))

    diagnostics = report["adapter"]["settlement_projection_diagnostics"]
    assert diagnostics[0]["event_type"] == "collected_main_pot"
    assert diagnostics[0]["settlement_status"] == "APPLIED"
    assert diagnostics[0]["rules_adapter_classification"] == "NOT_A_RULES_EVENT"
    assert _rules_returns(report) == []
    assert diagnostics[1]["settlement_status"] == "REJECTED_NO_SOURCE_CONTRIBUTION"


def test_hand_without_return_events_keeps_rules_event_stream_unchanged():
    primary = [
        _primary("BET", "A", 1, 100, 100, 10),
        _primary("CALL", "B", 2, 100, 100, 20),
    ]
    report = validate_authoritative_hand(_hand(primary, []))

    assert [row["action"] for row in report["events"]] == ["BET", "CALL"]
    assert report["adapter"]["settlement_projection_diagnostics"] == []
    assert report["adapter"]["projected_return_count"] == 0


def test_shadow_report_exposes_rejected_upstream_return_without_rules_event(tmp_path):
    hand = _hand(
        [_primary("BET", "A", 1, 100, 100, 10), _primary("CALL", "B", 2, 100, 100, 20)],
        [_settlement("uncalled_bet_returned", "A", 50, 30)],
    )
    baseline = tmp_path / "baseline.json"
    output_json = tmp_path / "rules.json"
    output_md = tmp_path / "rules.md"
    baseline.write_text(
        json.dumps({"production_result": {"data": {"hand": {"assembled_hands": [hand]}}}}),
        encoding="utf-8",
    )

    payload = build(baseline_path=baseline, output_json=output_json, output_markdown=output_md)
    markdown = output_md.read_text(encoding="utf-8")

    assert payload["totals"]["settlement_adapter"]["UPSTREAM_REJECTED_RETURN"] == 1
    assert "Upstream settlement diagnostics" in markdown
    assert "REJECTED_NO_SOURCE_CONTRIBUTION" in markdown
    assert "UPSTREAM_REJECTED_RETURN" in markdown
    assert "UNCALLED_RETURN" not in [row["action"] for row in payload["hands"][0]["events"]]

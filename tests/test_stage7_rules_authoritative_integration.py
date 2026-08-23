from __future__ import annotations

from copy import deepcopy

from app.pipeline.hand_assembler import HandAssembler
from app.poker import NlheMttRulesValidator
from app.poker.rules.adapter import validate_authoritative_hand
from app.poker.rules.stage7_integration import (
    NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
    OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    attach_parallel_rules_validation,
    validate_parallel_rules,
)
from scripts.build_stage7_rules_authority_report import (
    build_report,
    revalidate_rules_in_memory,
)


def _primary(
    event_id: str,
    *,
    status: str = "SUPPORTED",
    frame: int = 10,
) -> dict:
    return {
        "primary_event_id": event_id,
        "primary": True,
        "primary_path_status": "PRIMARY_ACCEPTED",
        "provenance_status": "DERIVED",
        "status": status,
        "street": "preflop",
        "event_type": "calls",
        "semantic_action": "CALL",
        "actor": "A",
        "actor_seat": 1,
        "expected_actor": "A",
        "expected_actor_seat": 1,
        "incremental_amount": 50,
        "total_street_contribution": 100,
        "current_bet_before": 100,
        "source_frame_index": frame,
        "merge_frame_pos": frame,
    }


def _hand(*, primary: list[dict] | None = None) -> dict:
    forced = [
        {
            "event_type": "posts_small_blind",
            "actor": "A",
            "actor_seat": 1,
            "actor_resolved": True,
            "amount": 50,
        },
        {
            "event_type": "posts_big_blind",
            "actor": "B",
            "actor_seat": 2,
            "actor_resolved": True,
            "amount": 100,
        },
    ]
    call = {
        "event_type": "calls",
        "actor": "A",
        "actor_seat": 1,
        "amount": 50,
        "street": "preflop",
    }
    return {
        "hand_id": "stage7-hand",
        "authoritative_epoch_id": "stage7-epoch",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1000, "B": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "button_seat": 1,
        "forced_bets": forced,
        "primary_betting_events": primary or [_primary("primary:call")],
        "hh_like_canonical_order": [
            {"section": "forced_bets", "event": deepcopy(forced[0])},
            {"section": "forced_bets", "event": deepcopy(forced[1])},
            {"section": "preflop", "event": call},
        ],
        "uncalled_bet_returned_events": [],
        "winner_events": [],
    }


def test_stage7_adapter_input_is_exact_ledger_projection_without_duplicate_logical_event() -> None:
    duplicate = _primary("primary:call", frame=11)
    report = validate_authoritative_hand(
        _hand(primary=[_primary("primary:call"), duplicate])
    )
    adapter = report["adapter"]
    betting = [
        row
        for row in adapter["authoritative_input_events"]
        if row["category"] == "BETTING_ACTION"
    ]

    assert len(betting) == 1
    assert betting[0]["event_id"] == "primary:call"
    assert betting[0]["provenance"] == "PRIMARY_DERIVED"
    assert adapter["authoritative_input_duplicate_event_ids"] == []
    assert adapter["ledger_betting_input_parity"]["exact_ordered_match"] is True
    assert adapter["ledger_betting_input_parity"]["ledger_event_count"] == 1
    assert [
        row["projection_status"]
        for row in adapter["primary_actions_skipped_by_projection"]
    ] == ["ALREADY_APPLIED"]


def test_stage7_new_rules_consumes_primary_in_published_ledger_order() -> None:
    later_call = _primary("primary:later-call", frame=20)
    earlier_fold = {
        **_primary("primary:earlier-fold", frame=10),
        "event_type": "folds",
        "semantic_action": "FOLD",
        "actor": "B",
        "actor_seat": 2,
        "expected_actor": "B",
        "expected_actor_seat": 2,
        "incremental_amount": 0,
        "total_street_contribution": 100,
    }
    report = validate_authoritative_hand(
        _hand(primary=[later_call, earlier_fold])
    )
    adapter = report["adapter"]
    betting = [
        row
        for row in adapter["authoritative_input_events"]
        if row["category"] == "BETTING_ACTION"
    ]

    assert [row["event_id"] for row in betting] == [
        "primary:earlier-fold",
        "primary:later-call",
    ]
    assert adapter["ledger_betting_input_parity"]["exact_ordered_match"] is True


def test_stage7_parallel_shadow_attaches_both_results_and_keeps_old_authority() -> None:
    hand = _hand()
    frozen = deepcopy(hand)
    result = validate_parallel_rules(
        hand,
        NlheMttRulesValidator(),
        authority=OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    )

    assert hand == frozen
    assert result["rules_authority"]["authoritative_rules_engine"] == "OLD_RULES"
    assert result["authoritative_rules_result"] == result["old_rules_result"]
    assert result["new_rules_result"]["adapter"]["ledger_betting_input_parity"][
        "exact_ordered_match"
    ] is True
    mutation = result["rules_divergence"]["rules_mutation_check"]
    assert mutation["old_rules_input_unchanged"] is True
    assert mutation["new_rules_input_unchanged"] is True
    assert mutation["both_rules_input_unchanged"] is True


def test_stage7_divergence_exposes_physical_inputs_verdict_pair_and_first_event() -> None:
    result = validate_parallel_rules(_hand(), NlheMttRulesValidator())
    divergence = result["rules_divergence"]

    assert divergence["old_input"]["source_stream"] == "hh_like_canonical_order"
    assert divergence["new_input"]["source_stream"].startswith(
        "canonical_start_forced_bets_plus_primary_ledger_APPLIED"
    )
    assert divergence["verdict_parity"]["pair"].startswith("OLD_")
    assert divergence["root_cause_class"] != "UNKNOWN"
    if divergence["root_cause_class"] != "NONE":
        first = divergence["first_divergence"]
        assert first is not None
        assert "old_interpretation" in first
        assert "new_interpretation" in first
        assert first["old_reason"]
        assert first["new_reason"]


def test_stage7_new_authority_selection_does_not_rewrite_legacy_consumer_schema() -> None:
    hand = _hand()
    source_streams = {
        key: deepcopy(hand[key])
        for key in (
            "forced_bets",
            "primary_betting_events",
            "hh_like_canonical_order",
        )
    }
    result = attach_parallel_rules_validation(
        hand,
        NlheMttRulesValidator(),
        authority=NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
    )

    assert hand["rules_authority"]["authoritative_rules_engine"] == "NEW_RULES"
    assert hand["authoritative_rules_result"] == hand["new_rules_result"]
    assert hand["rules_validation"] == hand["old_rules_result"]
    assert result["rules_authority"]["old_rules_role"] == "DIAGNOSTIC_SHADOW"
    for key, value in source_streams.items():
        assert hand[key] == value


def test_stage7_production_hand_assembler_path_runs_old_and_new_in_parallel() -> None:
    hand = _hand()
    assembler = HandAssembler()
    assembler._apply_rules_validation(hand)

    assert hand["rules_validation"] == hand["old_rules_result"]
    assert hand["rules_authority"]["mode"] == OLD_RULES_AUTHORITY_NEW_RULES_SHADOW
    assert hand["new_rules_result"]["production_output_unchanged"] is True
    assert hand["rules_divergence"]["new_input"]["duplicate_event_ids"] == []


def test_stage7_unresolved_and_contradicted_primary_never_enter_new_rules_input() -> None:
    report = validate_authoritative_hand(
        _hand(
            primary=[
                _primary("primary:supported"),
                _primary("primary:unresolved", status="UNRESOLVED", frame=20),
                _primary("primary:contradicted", status="CONTRADICTED", frame=30),
            ]
        )
    )
    ids = {
        row["event_id"]
        for row in report["adapter"]["authoritative_input_events"]
        if row["category"] == "BETTING_ACTION"
    }

    assert ids == {"primary:supported"}
    assert {
        row["projection_status"]
        for row in report["adapter"]["primary_actions_skipped_by_projection"]
    } == {"REJECTED_UNRESOLVED", "REJECTED_CONTRADICTED"}


def test_stage7_report_aggregates_parallel_results_without_promoting_failed_gate(tmp_path) -> None:
    baseline = _hand()
    fresh = deepcopy(baseline)
    baseline_smoke = {
        "production_result": {"data": {"hand": {"assembled_hands": [baseline]}}}
    }
    fresh_smoke = {
        "video": {
            "video_opened_this_run": False,
            "frames_decoded_this_run": 0,
            "pixels_read_this_run": False,
        },
        "pipeline": {"ocr_calls_this_run": 0, "api_hard_off": True},
        "production_result": {"data": {"hand": {"assembled_hands": [fresh]}}},
    }
    assert revalidate_rules_in_memory(
        fresh_smoke,
        authority_mode=OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    ) == 1
    assert fresh["rules_divergence"]["rules_mutation_check"][
        "both_rules_input_unchanged"
    ] is True
    cache = tmp_path / "cache.json"
    cache.write_text("[]", encoding="utf-8")
    tests = {"passed": 1, "failed": 0, "warnings": 0, "success": True}
    report = build_report(
        baseline_smoke=baseline_smoke,
        fresh_smoke=fresh_smoke,
        stage6_parity={
            "fresh_reassembly_parity": {
                "primary": {
                    "historical_stream": {"accepted_added_derived_total": 2}
                }
            }
        },
        cache_path=cache,
        replay_metadata={
            "cached_frame_count": 1,
            "api_calls_this_run": 0,
            "api_forbidden": True,
        },
        progress={"status": "complete", "ocr_calls": 0, "api_calls": 0},
        targeted=tests,
        full=tests,
        authority_mode=OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    )

    assert report["rules"]["hands_total"] == 1
    assert report["authoritative_input_parity"]["ledger_betting_exact_matches"] == 1
    assert report["promotion_gate"]["pass"] is False
    assert report["authority_status"] == OLD_RULES_AUTHORITY_NEW_RULES_SHADOW

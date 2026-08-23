from __future__ import annotations

from copy import deepcopy

import pytest

from app.inference import run_hand_inference_layer
from app.pipeline.complete_hand_record import (
    canonicalize_cross_hand_identities,
    enrich_complete_hand_records,
)
from app.poker.canonical_hand_start import (
    build_canonical_hand_start_state,
    canonical_hand_start_integrity,
    get_canonical_hand_start_state,
    publish_canonical_hand_start_state,
)
from app.poker.forced_blinds import (
    BlindObservation,
    BlindValidationConfig,
    pokerdom_mtt_blind_validation_config,
    resolve_forced_blinds,
)
from app.poker.primary_betting import apply_primary_betting_reconstruction
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.rules.adapter import validate_authoritative_hand
from app.poker.shadow_validation.math_engine import ContinuousChipAccountingEngine


def _forced(
    event_type: str,
    actor: str,
    seat: int,
    amount: int | None,
    *,
    inferred: bool = False,
    reason: str | None = None,
    index: int = 1,
    confidence: float | None = None,
    independent_evidence: bool = False,
) -> dict:
    return {
        "event_type": event_type,
        "actor": actor,
        "actor_seat": seat,
        "actor_resolved": True,
        "amount": amount,
        "inferred": inferred,
        "inferred_reason": reason,
        "parse_confidence": (
            float(confidence)
            if confidence is not None
            else 0.99
            if not inferred
            else 0.65
        ),
        "independent_evidence": bool(independent_evidence),
        "source": {
            "event_index": index,
            "source_frame_index": index * 10,
            "raw_line": f"{actor} {event_type} {amount}",
        },
    }


def _mandatory_sitout_auto_post(
    event_type: str,
    actor: str,
    seat: int,
    amount: int | None,
    *,
    level_amount: int,
    index: int = 1,
) -> dict:
    row = _forced(
        event_type,
        actor,
        seat,
        amount,
        inferred=True,
        reason="mandatory_occupied_sitout_blind_auto_post_from_proven_role",
        index=index,
        confidence=1.0,
    )
    row.update(
        {
            "mandatory_auto_post": True,
            "nominal_blind_role_confirmed": True,
            "occupied_blind_role_confirmed": True,
            "rotation_confirmed": True,
            "room_profile": "pokerdom_mtt",
            "blind_level_amount": int(level_amount),
            "blind_role_evidence": {
                "state": "PROVEN",
                "source": "previous_big_blind_position_rotation",
                "seat": int(seat),
                "confidence": 1.0,
            },
        }
    )
    return row


def _hand(*, starting_stacks: dict[str, int] | None = None) -> dict:
    return {
        "hand_id": "stage5-general",
        "authoritative_epoch_id": "stage5-general",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": starting_stacks or {"A": 1000, "B": 1000, "C": 1000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            _forced("posts_ante", "A", 1, 10, index=1),
            _forced("posts_small_blind", "B", 2, 50, index=2),
            _forced("posts_big_blind", "C", 3, 100, index=3),
        ],
        "starting_stack_normalization": {"displayed_ante_pool": 30, "seats": {}},
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "uncalled_bet_returned_events": [],
        "winner_events": [],
    }


def _publish_all_consumers(hand: dict) -> tuple[dict, dict, dict, dict, dict]:
    canonical = publish_canonical_hand_start_state(hand)
    primary = apply_primary_betting_reconstruction(hand, anchors={})
    ledger = project_primary_ledger_events(hand)
    math = ContinuousChipAccountingEngine().analyze_hand(hand, completed=False)
    rules = validate_authoritative_hand(hand)
    return canonical, primary, ledger, math, rules


def _identity_hand(player: str) -> dict:
    return {
        "hand_id": "identity-general",
        "authoritative_epoch_id": "identity-general",
        "seat_map": {4: player, 5: "OpponentOne"},
        "active_players_at_hand_start": [player, "OpponentOne"],
        "starting_stacks": {player: 2000, "OpponentOne": 2000},
        "blinds": {"small_blind": None, "big_blind": 200},
        "forced_bets": [
            _forced("posts_big_blind", player, 4, 200, index=1),
        ],
        "starting_stack_normalization": {"seats": {}},
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "uncalled_bet_returned_events": [],
        "winner_events": [],
    }


def _late_alias_bundle() -> list[dict]:
    return [
        _identity_hand("PlayerAlfa"),
        _identity_hand("PlayerAlpha"),
        _identity_hand("PlayerAlpha"),
    ]


def test_01_same_start_state_everywhere() -> None:
    canonical, primary, ledger, math, rules = _publish_all_consumers(_hand())
    fingerprint = canonical["fingerprint"]

    assert primary["canonical_start_state_fingerprint"] == fingerprint
    assert primary["betting_round_start_state"]["canonical_start_state_fingerprint"] == fingerprint
    assert ledger["canonical_start_state_fingerprint"] == fingerprint
    assert math["canonical_start_state_fingerprint"] == fingerprint
    assert rules["adapter"]["canonical_start_state_fingerprint"] == fingerprint
    expected = canonical["starting_stacks_pre_forced"]
    assert primary["primary_start_state"]["starting_stacks_pre_forced"] == expected
    assert math["math_start_state"]["starting_stacks_pre_forced"] == expected
    assert rules["adapter"]["rules_start_state"]["starting_stacks_pre_forced"] == expected


def test_02_no_double_forced_bet_subtraction() -> None:
    canonical, primary, _, math, rules = _publish_all_consumers(_hand())

    assert canonical["available_stacks_post_forced"] == {
        "A": 990,
        "B": 950,
        "C": 900,
    }
    primary_players = primary["betting_round_start_state"]["state_after_forced_bets"]["players"]
    assert {actor: row["stack_remaining"] for actor, row in primary_players.items()} == {
        "A": 990,
        "B": 950,
        "C": 900,
    }
    assert {actor: row["predicted_ending_stack"] for actor, row in math["players"].items()} == {
        "A": 990,
        "B": 950,
        "C": 900,
    }
    rules_players = rules["final_shadow_state"]["players"]
    assert {actor: row["remaining_stack"] for actor, row in rules_players.items()} == {
        "A": 990,
        "B": 950,
        "C": 900,
    }


def test_03_attributed_plus_unattributed_ante_without_fabrication() -> None:
    canonical = publish_canonical_hand_start_state(_hand())

    assert canonical["ante"] == {
        **canonical["ante"],
        "total": 30,
        "attributed": 10,
        "unattributed": 20,
        "fabricated_personal_events": 0,
    }
    assert len(canonical["ante"]["attributed_events"]) == 1


def test_04_direct_blind_wins_over_weaker_inference() -> None:
    hand = _hand()
    hand["forced_bets"].insert(
        2,
        _forced(
            "posts_small_blind",
            "B",
            2,
            75,
            inferred=True,
            reason="weak_rotation_hypothesis",
            index=20,
        ),
    )
    canonical = build_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["amount"] == 50
    assert canonical["small_blind"]["provenance"] == "DIRECT_OBSERVATION"
    assert canonical["contradictions"][0]["rejected_amount"] == 75


def test_05_unknown_blind_structure_does_not_assume_one_to_two() -> None:
    result = resolve_forced_blinds(
        [BlindObservation("big_blind", 100, confidence=0.99, trusted=True)]
    )

    assert result["big_blind"] == 100
    assert result["small_blind"] is None
    assert result["state"] == "unresolved"


def test_06_confirmed_blind_structure_allows_derived_missing_blind() -> None:
    result = resolve_forced_blinds(
        [BlindObservation("big_blind", 100, confidence=0.99, trusted=True)],
        config=BlindValidationConfig(
            confirmed_ratio=(1, 2),
            confirmed_ratio_source="explicit_level_config",
        ),
    )

    assert result["small_blind"] == 50
    assert result["small_blind_evidence"]["state"] == "structurally_inferred"
    assert result["confirmed_ratio_source"] == "explicit_level_config"


def test_07_sitout_forced_bet_is_retained_without_voluntary_response() -> None:
    hand = _hand()
    hand["starting_stack_normalization"]["seats"] = {
        3: {"seat_state": "SITOUT", "stack_visible": False}
    }
    canonical = publish_canonical_hand_start_state(hand)
    rules = validate_authoritative_hand(hand)

    assert canonical["seats"][3]["sitout"] is True
    assert canonical["seats"][3]["voluntary_responder"] is False
    assert canonical["forced_contribution_by_seat"][3] == 100
    rules_player = rules["final_shadow_state"]["players"]["C"]
    assert rules_player["remaining_stack"] == 900
    assert rules_player["action_owed"] is False


def test_08_late_inference_cannot_fork_locked_start_state() -> None:
    hand = _hand()
    canonical = publish_canonical_hand_start_state(hand)
    before = canonical["fingerprint"]
    inference = run_hand_inference_layer(hand)
    hand["forced_bets"].append(
        _forced("posts_small_blind", "B", 2, 75, index=99)
    )
    after = publish_canonical_hand_start_state(hand)

    assert inference["reports"]["forced_bets"]["competing_canonical_state_created"] is False
    assert inference["reports"]["forced_bets"]["late_state_rewrite_allowed"] is False
    assert after["fingerprint"] == before
    assert hand["canonical_hand_start_diagnostics"][-1]["rebuild_required"] is True
    assert hand["canonical_hand_start_diagnostics"][-1]["canonical_state_rewritten"] is False


def test_09_ledger_forced_bets_are_semantically_identical() -> None:
    hand = _hand()
    canonical = publish_canonical_hand_start_state(hand)
    ledger = project_primary_ledger_events(hand)

    assert [row["canonical_forced_bet_id"] for row in ledger["ledger_forced_bets"]] == [
        row["canonical_forced_bet_id"] for row in canonical["forced_bets"]
    ]
    assert sum(row["amount"] for row in ledger["ledger_forced_bets"]) == 160


def test_10_canonical_state_is_idempotent_and_deduplicated() -> None:
    hand = _hand()
    hand["forced_bets"].append(deepcopy(hand["forced_bets"][1]))
    first = publish_canonical_hand_start_state(hand)
    second = publish_canonical_hand_start_state(hand)

    assert first["fingerprint"] == second["fingerprint"]
    assert len(second["forced_bets"]) == 3
    assert len({row["canonical_forced_bet_id"] for row in second["forced_bets"]}) == 3


def test_11_every_accepted_forced_bet_has_provenance() -> None:
    canonical = publish_canonical_hand_start_state(_hand())

    assert all(row["canonical_provenance"] for row in canonical["forced_bets"])
    assert all(row["canonical_authority_rank"] > 0 for row in canonical["forced_bets"])
    assert all(row["canonical_forced_bet_id"] for row in canonical["forced_bets"])


def test_12_unknown_start_fields_remain_unresolved() -> None:
    hand = _hand()
    hand["forced_bets"] = [
        _forced("posts_big_blind", "C", 3, 100, index=1),
        _forced("posts_small_blind", "B", 2, 40, index=2),
        _forced("posts_small_blind", "B", 2, 60, index=3),
    ]
    hand["blinds"] = {"small_blind": None, "big_blind": 100}
    canonical = build_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["amount"] is None
    assert any(
        row["field"] == "small_blind.amount"
        for row in canonical["unresolved_fields"]
    )
    assert any(
        row.get("reason") == "equally_authoritative_forced_bet_conflict"
        for row in canonical["contradictions"]
    )


def test_13_raw_post_forced_stack_is_not_subtracted_twice() -> None:
    hand = _hand(starting_stacks={"A": 1000, "B": 1000, "C": 1000})
    hand["hand_start_stack_baseline"] = {
        "forced_bets_already_reflected": True,
        "seats": {
            3: {
                "nickname": "C",
                "observed_visual_stack": 900,
                "baseline_value": 1000,
                "baseline_source": "current_epoch_hand_start_snapshot",
                "observation_semantics": "post_forced_visual_to_pre_forced_math_seed",
                "confidence": "high",
            }
        },
    }
    canonical, primary, _, _, _ = _publish_all_consumers(hand)

    assert canonical["seats"][3]["raw_observed_visual_stack"] == 900
    assert canonical["seats"][3]["pre_forced_stack"] == 1000
    assert canonical["seats"][3]["available_for_first_voluntary_action"] == 900
    assert primary["betting_round_start_state"]["state_after_forced_bets"]["players"]["C"]["stack_remaining"] == 900


def test_14_pre_forced_engine_stack_replays_forced_once() -> None:
    canonical, primary, _, _, _ = _publish_all_consumers(_hand())
    start = primary["betting_round_start_state"]

    assert start["starting_stacks_pre_forced"] == canonical["starting_stacks_pre_forced"]
    assert len(start["forced_bets_applied_once"]) == len(canonical["forced_bets"])
    assert start["state_after_forced_bets"]["players"]["B"]["stack_remaining"] == 950


def test_15_one_canonical_change_is_visible_to_every_consumer() -> None:
    hand = _hand(starting_stacks={"A": 1200, "B": 1000, "C": 1000})
    canonical, primary, _, math, rules = _publish_all_consumers(hand)

    assert canonical["starting_stacks_pre_forced"]["A"] == 1200
    assert primary["primary_start_state"]["starting_stacks_pre_forced"]["A"] == 1200
    assert math["math_start_state"]["starting_stacks_pre_forced"]["A"] == 1200
    assert rules["adapter"]["rules_start_state"]["starting_stacks_pre_forced"]["A"] == 1200
    enrich_complete_hand_records([hand], [])
    assert hand["final_authoritative_start_state"][
        "starting_stacks_pre_forced"
    ]["A"] == 1200
    assert hand["final_authoritative_start_state"][
        "canonical_start_state_fingerprint"
    ] == canonical["fingerprint"]


def test_stage5_1_01_locked_content_survives_late_identity_alias() -> None:
    hands = _late_alias_bundle()
    locked = publish_canonical_hand_start_state(hands[0])
    before = deepcopy(locked)

    canonicalize_cross_hand_identities(hands)

    assert hands[0]["canonical_hand_start_state"] == before
    assert canonical_hand_start_integrity(
        hands[0]["canonical_hand_start_state"]
    )["valid"] is True


def test_stage5_1_02_recursive_alias_cannot_touch_nested_locked_fields() -> None:
    hands = _late_alias_bundle()
    before = deepcopy(publish_canonical_hand_start_state(hands[0]))

    canonicalize_cross_hand_identities(hands)
    after = hands[0]["canonical_hand_start_state"]

    assert after["seat_to_player"] == before["seat_to_player"]
    assert after["players"] == before["players"]
    assert after["active_players"] == before["active_players"]
    assert after["starting_stacks_pre_forced"] == before[
        "starting_stacks_pre_forced"
    ]
    assert after["forced_bets"] == before["forced_bets"]
    assert after["positions"] == before["positions"]


def test_stage5_1_03_late_identity_alias_requires_rebuild_diagnostic() -> None:
    hands = _late_alias_bundle()
    publish_canonical_hand_start_state(hands[0])

    report = canonicalize_cross_hand_identities(hands)
    diagnostic = hands[0]["canonical_hand_start_diagnostics"][-1]

    assert report["locked_start_rebuild_required"] == 1
    assert report["locked_start_state_rewritten"] is False
    assert diagnostic["code"] == "LATE_START_STATE_CONTRADICTION"
    assert diagnostic["rebuild_required"] is True
    assert diagnostic["canonical_state_rewritten"] is False


def test_stage5_1_04_downstream_enrichment_keeps_one_integral_start_state() -> None:
    hands = _late_alias_bundle()
    before = deepcopy(publish_canonical_hand_start_state(hands[0]))

    enrich_complete_hand_records(hands, [])
    after = hands[0]["canonical_hand_start_state"]

    assert after == before
    assert canonical_hand_start_integrity(after) == {
        "valid": True,
        "stored_fingerprint": before["fingerprint"],
        "computed_fingerprint": before["fingerprint"],
    }
    assert hands[0]["final_authoritative_start_state"][
        "canonical_start_state_fingerprint"
    ] == before["fingerprint"]
    assert sum(
        key == "canonical_hand_start_state" for key in hands[0]
    ) == 1


def test_stage5_1_05_weak_direct_does_not_beat_trusted_independent_roi() -> None:
    hand = _hand()
    hand["forced_bets"] = [
        _forced(
            "posts_big_blind",
            "C",
            3,
            100,
            confidence=0.20,
            index=1,
        ),
        _forced(
            "posts_big_blind",
            "C",
            3,
            200,
            inferred=True,
            reason="trusted_table_roi_anchor",
            confidence=0.99,
            independent_evidence=True,
            index=2,
        ),
    ]
    hand["blinds"] = {"small_blind": None, "big_blind": 100}

    canonical = build_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["amount"] == 200
    assert canonical["big_blind"]["provenance"] == "TABLE_ANCHOR_DERIVED"
    assert any(
        row.get("rejected_amount") == 100
        and row.get("accepted_amount") == 200
        for row in canonical["contradictions"]
    )


def test_stage5_1_06_reliable_direct_still_beats_weaker_inference() -> None:
    hand = _hand()
    hand["forced_bets"] = [
        _forced("posts_big_blind", "C", 3, 200, confidence=0.99, index=1),
        _forced(
            "posts_big_blind",
            "C",
            3,
            300,
            inferred=True,
            reason="weak_rotation_hypothesis",
            confidence=0.60,
            index=2,
        ),
    ]

    canonical = build_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["amount"] == 200
    assert canonical["big_blind"]["provenance"] == "DIRECT_OBSERVATION"


def test_stage5_1_07_legacy_blind_number_without_trust_is_unresolved() -> None:
    hand = _hand()
    hand["forced_bets"] = []
    hand["blinds"] = {"small_blind": None, "big_blind": 200}
    hand["_internal"] = {"bb_seat": 3}

    canonical = build_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["seat"] == 3
    assert canonical["big_blind"]["amount"] is None
    assert canonical["big_blind"]["provenance"] == "UNRESOLVED"
    assert any(
        row.get("reason") == "legacy_blind_amount_ignored_without_trust"
        for row in canonical["unresolved_fields"]
    )


def test_stage5_1_08_confirmed_blind_structure_may_supply_amount() -> None:
    resolution = resolve_forced_blinds(
        [BlindObservation("big_blind", 200, confidence=0.99, trusted=True)],
        config=BlindValidationConfig(
            confirmed_ratio=(1, 2),
            confirmed_ratio_source="explicit_level_config",
        ),
    )
    hand = _hand()
    hand["forced_bets"] = []
    hand["blinds"] = {"small_blind": 100, "big_blind": 200}
    hand["blind_resolution"] = resolution
    hand["_internal"] = {"sb_seat": 2, "bb_seat": 3}

    canonical = build_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["amount"] == 100
    assert canonical["small_blind"]["provenance"] == (
        "CONFIRMED_BLIND_STRUCTURE_DERIVED"
    )
    assert canonical["big_blind"]["amount"] == 200
    assert canonical["big_blind"]["provenance"] == "TRUSTED_BLIND_RESOLUTION"


def test_stage5_1_09_equal_reliable_direct_conflict_remains_unresolved() -> None:
    hand = _hand()
    hand["forced_bets"] = [
        _forced("posts_big_blind", "C", 3, 100, confidence=0.99, index=1),
        _forced("posts_big_blind", "C", 3, 200, confidence=0.99, index=2),
    ]
    hand["blinds"] = {"small_blind": None, "big_blind": None}

    canonical = build_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["amount"] is None
    assert any(
        row.get("reason") == "equally_authoritative_forced_bet_conflict"
        for row in canonical["contradictions"]
    )


def test_stage5_1_10_lock_repair_is_idempotent() -> None:
    hands = _late_alias_bundle()
    before = publish_canonical_hand_start_state(hands[0])

    first_report = canonicalize_cross_hand_identities(hands)
    after_first = deepcopy(hands[0]["canonical_hand_start_state"])
    second_report = canonicalize_cross_hand_identities(hands)

    assert after_first == before
    assert hands[0]["canonical_hand_start_state"] == after_first
    assert first_report["locked_start_rebuild_required"] == 1
    assert second_report["locked_start_rebuild_required"] == 0
    assert len(hands[0]["canonical_hand_start_diagnostics"]) == 1


def test_stage5_1_11_consumer_fingerprint_parity_is_preserved() -> None:
    canonical, primary, ledger, math, rules = _publish_all_consumers(_hand())
    fingerprint = canonical["fingerprint"]

    assert canonical_hand_start_integrity(canonical)["valid"] is True
    assert {
        primary["canonical_start_state_fingerprint"],
        primary["betting_round_start_state"]["canonical_start_state_fingerprint"],
        ledger["canonical_start_state_fingerprint"],
        math["canonical_start_state_fingerprint"],
        rules["adapter"]["canonical_start_state_fingerprint"],
    } == {fingerprint}


def test_stage5_1_12_forced_bets_are_still_applied_exactly_once() -> None:
    canonical, primary, ledger, math, rules = _publish_all_consumers(_hand())

    assert len(primary["betting_round_start_state"]["forced_bets_applied_once"]) == len(
        canonical["forced_bets"]
    )
    assert len(ledger["ledger_forced_bets"]) == len(canonical["forced_bets"])
    assert primary["betting_round_start_state"]["state_after_forced_bets"]["players"][
        "C"
    ]["stack_remaining"] == 900
    assert math["players"]["C"]["predicted_ending_stack"] == 900
    assert rules["final_shadow_state"]["players"]["C"]["remaining_stack"] == 900


def test_stage5_1_13_stale_fingerprint_content_is_rejected_fail_closed() -> None:
    hand = _hand()
    publish_canonical_hand_start_state(hand)
    hand["canonical_hand_start_state"]["seat_to_player"][1] = "ChangedAfterLock"

    integrity = canonical_hand_start_integrity(hand["canonical_hand_start_state"])

    assert integrity["valid"] is False
    with pytest.raises(
        ValueError, match="canonical_hand_start_state fingerprint integrity violation"
    ):
        get_canonical_hand_start_state(hand)


def test_stage5_2_01_pokerdom_mtt_bb_level_derives_sb_level_only() -> None:
    result = resolve_forced_blinds(
        [BlindObservation("big_blind", 1000, confidence=0.99, trusted=True)],
        config=pokerdom_mtt_blind_validation_config(),
    )

    assert result["big_blind"] == 1000
    assert result["small_blind"] == 500
    assert result["small_blind_evidence"]["state"] == "structurally_inferred"
    assert result["confirmed_ratio"] == [1, 2]
    assert result["confirmed_ratio_source"] == (
        "pokerdom_mtt_confirmed_blind_profile"
    )


def test_stage5_2_02_pokerdom_mtt_sb_level_derives_bb_level_only() -> None:
    result = resolve_forced_blinds(
        [BlindObservation("small_blind", 500, confidence=0.99, trusted=True)],
        config=pokerdom_mtt_blind_validation_config(),
    )

    assert result["small_blind"] == 500
    assert result["big_blind"] == 1000
    assert result["big_blind_evidence"]["state"] == "structurally_inferred"


def test_stage5_2_03_dead_sb_level_is_not_a_post_or_stack_debit() -> None:
    resolution = resolve_forced_blinds(
        [BlindObservation("big_blind", 1000, confidence=0.99, trusted=True)],
        config=pokerdom_mtt_blind_validation_config(),
    )
    hand = {
        **_hand(starting_stacks={"A": 10000, "B": 10000, "C": 10000}),
        "source": {"room": "PokerDom"},
        "active_players_at_hand_start": ["B", "C"],
        "blinds": {"small_blind": 500, "big_blind": 1000},
        "blind_resolution": resolution,
        "forced_bets": [
            _forced(
                "posts_big_blind",
                "B",
                2,
                1000,
                confidence=0.99,
                index=1,
            )
        ],
        "_internal": {"sb_seat": 1, "bb_seat": 2},
        "dead_small_blind_evidence": {
            "status": "SUPPORTED",
            "small_blind_posted": False,
            "nominal_small_blind_seat": 1,
        },
    }

    canonical, primary, ledger, math, rules = _publish_all_consumers(hand)

    assert canonical["small_blind"]["amount"] == 500
    assert canonical["small_blind"]["posted"] is False
    assert canonical["small_blind"]["forced_contribution"] == 0
    assert canonical["big_blind"]["amount"] == 1000
    assert canonical["big_blind"]["posted"] is True
    assert canonical["big_blind"]["forced_contribution"] == 1000
    assert [row["event_type"] for row in canonical["forced_bets"]] == [
        "posts_big_blind"
    ]
    assert canonical["forced_contribution_by_player"]["A"] == 0
    assert canonical["forced_contribution_by_player"]["B"] == 1000
    assert canonical["available_stacks_post_forced"]["A"] == 10000
    assert canonical["available_stacks_post_forced"]["B"] == 9000
    primary_players = primary["betting_round_start_state"][
        "state_after_forced_bets"
    ]["players"]
    assert primary["primary_start_state"]["starting_stacks_pre_forced"]["A"] == 10000
    assert primary_players["B"]["stack_remaining"] == 9000
    assert [row["event_type"] for row in ledger["ledger_forced_bets"]] == [
        "posts_big_blind"
    ]
    assert math["players"]["A"]["predicted_ending_stack"] == 10000
    assert math["players"]["B"]["predicted_ending_stack"] == 9000
    assert rules["final_shadow_state"]["players"]["A"]["remaining_stack"] == 10000
    assert rules["final_shadow_state"]["players"]["B"]["remaining_stack"] == 9000


def test_stage5_2_04_normal_hand_keeps_both_posts_exactly_once() -> None:
    canonical = publish_canonical_hand_start_state(_hand())

    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["forced_contribution"] == 50
    assert canonical["big_blind"]["posted"] is True
    assert canonical["big_blind"]["forced_contribution"] == 100
    assert [row["event_type"] for row in canonical["forced_bets"]].count(
        "posts_small_blind"
    ) == 1
    assert [row["event_type"] for row in canonical["forced_bets"]].count(
        "posts_big_blind"
    ) == 1


def test_stage5_3_resolver_keeps_actual_post_out_of_blind_level_evidence() -> None:
    result = resolve_forced_blinds(
        [
            BlindObservation(
                "big_blind",
                800,
                evidence_type="actual_post",
                confidence=0.99,
                trusted=True,
                independent_evidence=True,
            ),
            BlindObservation(
                "big_blind",
                1000,
                evidence_type="blind_level",
                confidence=0.99,
                trusted=True,
                independent_evidence=True,
            ),
        ],
        config=pokerdom_mtt_blind_validation_config(),
    )

    assert result["big_blind"] == 1000
    assert result["small_blind"] == 500
    assert result["big_blind_evidence"]["evidence_type"] == "blind_level"
    assert [row["value"] for row in result["actual_post_observations"]] == [800]


def _stage5_4_level_resolution(*, small: int = 500, big: int = 1000) -> dict:
    return resolve_forced_blinds(
        [
            BlindObservation(
                "small_blind",
                small,
                confidence=0.99,
                trusted=True,
                independent_evidence=True,
            ),
            BlindObservation(
                "big_blind",
                big,
                confidence=0.99,
                trusted=True,
                independent_evidence=True,
            ),
        ],
        config=pokerdom_mtt_blind_validation_config(),
    )


def _stage5_4_hand(
    *,
    forced_bets: list[dict],
    starting_stacks: dict[str, int] | None = None,
    sitout_b: bool = False,
    dead_small_blind: bool = False,
    trusted_levels: bool = True,
) -> dict:
    hand = _hand(
        starting_stacks=starting_stacks
        or {"A": 10000, "B": 10000, "C": 10000}
    )
    hand.update(
        {
            "hand_id": "stage5-4-general",
            "authoritative_epoch_id": "stage5-4-general",
            "blinds": {"small_blind": 500, "big_blind": 1000},
            "forced_bets": forced_bets,
            "_internal": {"sb_seat": 2, "bb_seat": 3},
            "button_seat": 1,
            "starting_stack_normalization": {
                "seats": (
                    {2: {"seat_state": "SITOUT"}} if sitout_b else {}
                )
            },
            "dead_small_blind_evidence": {
                "status": "SUPPORTED" if dead_small_blind else "UNRESOLVED",
                "small_blind_posted": False,
                "nominal_small_blind_seat": 2,
            },
        }
    )
    if trusted_levels:
        hand["blind_resolution"] = _stage5_4_level_resolution()
    else:
        hand.pop("blind_resolution", None)
    return hand


def test_stage5_4_01_unresolved_sitout_sb_is_not_aggregate_zero() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _forced("posts_big_blind", "C", 3, 1000, index=1),
        ],
        sitout_b=True,
    )

    canonical, primary, ledger, math, rules = _publish_all_consumers(hand)

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["posting_state"] == "UNRESOLVED"
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["forced_contribution_by_seat"][2] is None
    assert canonical["forced_contribution_by_player"]["B"] is None
    assert canonical["seats"][2]["forced_contribution"] is None
    assert primary["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]["B"]["stack_remaining"] is None
    assert math["players"]["B"]["predicted_ending_stack"] is None
    assert rules["final_shadow_state"]["players"]["B"]["remaining_stack"] is None
    assert ledger["unresolved_forced_contribution_players"] == ["B"]


def test_stage5_4_02_unresolved_sb_makes_post_forced_stack_unknown() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_big_blind", "C", 3, 1000, index=1),
            ],
            sitout_b=True,
        )
    )

    assert canonical["starting_stacks_pre_forced"]["B"] == 10000
    assert canonical["available_stacks_post_forced"]["B"] is None
    assert canonical["seats"][2]["post_forced_stack"] is None
    assert canonical["seats"][2]["available_for_first_voluntary_action"] is None
    assert canonical["seats"][2]["stack_semantics"] == (
        "FORCED_CONTRIBUTION_UNRESOLVED"
    )


def test_stage5_4_03_confirmed_dead_sb_remains_exact_zero() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_big_blind", "C", 3, 1000, index=1),
            ],
            dead_small_blind=True,
        )
    )

    assert canonical["small_blind"]["posting_state"] == (
        "CONFIRMED_NOT_POSTED_DEAD_SMALL_BLIND"
    )
    assert canonical["small_blind"]["forced_contribution"] == 0
    assert canonical["forced_contribution_by_seat"][2] == 0
    assert canonical["forced_contribution_by_player"]["B"] == 0
    assert canonical["seats"][2]["forced_contribution"] == 0
    assert canonical["available_stacks_post_forced"]["B"] == 10000


def test_stage5_4_04_observed_sitout_sb_remains_exactly_once() -> None:
    canonical, primary, ledger, math, rules = _publish_all_consumers(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_small_blind", "B", 2, 500, index=1),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            sitout_b=True,
        )
    )

    sb_rows = [
        row
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_small_blind" and row["actor"] == "B"
    ]
    assert len(sb_rows) == 1
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["forced_contribution_by_player"]["B"] == 500
    assert canonical["available_stacks_post_forced"]["B"] == 9500
    assert canonical["seats"][2]["voluntary_responder"] is False
    assert primary["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]["B"]["stack_remaining"] == 9500
    assert math["players"]["B"]["predicted_ending_stack"] == 9500
    assert rules["final_shadow_state"]["players"]["B"]["remaining_stack"] == 9500
    assert ledger["unresolved_forced_contribution_players"] == []


def test_stage5_4_05_short_bb_keeps_level_target_and_actual_debit() -> None:
    canonical, primary, _, _, _ = _publish_all_consumers(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_small_blind", "B", 2, 500, index=1),
                _forced("posts_big_blind", "C", 3, 800, index=2),
            ],
            starting_stacks={"A": 10000, "B": 10000, "C": 800},
        )
    )

    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["forced_contribution_by_player"]["C"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0
    state = primary["betting_round_start_state"]["state_after_forced_bets"]
    assert state["current_target"] == 1000
    assert state["last_full_raise_size"] == 1000


def test_stage5_4_06_short_sb_keeps_level_and_actual_debit() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_small_blind", "B", 2, 300, index=1),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            starting_stacks={"A": 10000, "B": 300, "C": 10000},
        )
    )

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 300
    assert canonical["forced_contribution_by_player"]["B"] == 300
    assert canonical["available_stacks_post_forced"]["B"] == 0


def test_stage5_4_07_invalid_actual_post_does_not_become_nominal_level() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _forced("posts_big_blind", "C", 3, 850, index=1),
        ],
        trusted_levels=False,
    )
    hand["blinds"] = {"small_blind": None, "big_blind": 850}
    hand["_internal"] = {"bb_seat": 3}

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["posting_state"] == "POSTED"
    assert canonical["big_blind"]["actual_post_amount"] == 850
    assert canonical["big_blind"]["forced_contribution"] == 850
    assert canonical["big_blind"]["level_amount"] is None
    assert canonical["big_blind"]["level_provenance"] == "UNRESOLVED"
    assert canonical["forced_contribution_by_player"]["C"] == 850
    assert canonical["available_stacks_post_forced"]["C"] == 9150


def test_stage5_5_01_sitout_small_blind_auto_posts_full_level() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _mandatory_sitout_auto_post(
                    "posts_small_blind", "B", 2, 500, level_amount=500
                ),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            sitout_b=True,
        )
    )

    assert canonical["small_blind"]["posting_state"] == "CONFIRMED_AUTO_POST"
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["small_blind"]["provenance"] == (
        "MANDATORY_OCCUPIED_BLIND_AUTO_POST_DERIVED"
    )
    assert canonical["available_stacks_post_forced"]["B"] == 9500


def test_stage5_5_02_sitout_big_blind_auto_posts_full_level() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _forced("posts_small_blind", "B", 2, 500, index=1),
            _mandatory_sitout_auto_post(
                "posts_big_blind", "C", 3, 1000, level_amount=1000, index=2
            ),
        ]
    )
    hand["starting_stack_normalization"]["seats"] = {
        3: {"seat_state": "SITOUT"}
    }

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["posting_state"] == "CONFIRMED_AUTO_POST"
    assert canonical["big_blind"]["forced_contribution"] == 1000
    assert canonical["available_stacks_post_forced"]["C"] == 9000
    assert canonical["seats"][3]["voluntary_responder"] is False


def test_stage5_5_03_sitout_small_blind_short_stack_posts_all_in() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _mandatory_sitout_auto_post(
                    "posts_small_blind", "B", 2, 300, level_amount=500
                ),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            starting_stacks={"A": 10000, "B": 300, "C": 10000},
            sitout_b=True,
        )
    )

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 300
    assert canonical["available_stacks_post_forced"]["B"] == 0


def test_stage5_5_04_sitout_big_blind_short_stack_keeps_level_target() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _forced("posts_small_blind", "B", 2, 500, index=1),
            _mandatory_sitout_auto_post(
                "posts_big_blind", "C", 3, 800, level_amount=1000, index=2
            ),
        ],
        starting_stacks={"A": 10000, "B": 10000, "C": 800},
    )
    hand["starting_stack_normalization"]["seats"] = {
        3: {"seat_state": "SITOUT"}
    }

    canonical, primary, _, _, _ = _publish_all_consumers(hand)

    assert canonical["big_blind"]["level_amount"] == 1000
    assert canonical["big_blind"]["forced_contribution"] == 800
    assert canonical["available_stacks_post_forced"]["C"] == 0
    state = primary["betting_round_start_state"]["state_after_forced_bets"]
    assert state["current_target"] == 1000
    assert state["last_full_raise_size"] == 1000


def test_stage5_5_05_unknown_sitout_small_blind_stack_keeps_post_amount_unknown() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _mandatory_sitout_auto_post(
                "posts_small_blind", "B", 2, None, level_amount=500
            ),
            _forced("posts_big_blind", "C", 3, 1000, index=2),
        ],
        starting_stacks={"A": 10000, "C": 10000},
        sitout_b=True,
    )

    canonical, primary, ledger, math, rules = _publish_all_consumers(hand)

    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["posting_state"] == (
        "CONFIRMED_AUTO_POST_AMOUNT_UNRESOLVED"
    )
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["forced_contribution_by_player"]["B"] is None
    assert canonical["available_stacks_post_forced"]["B"] is None
    assert primary["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]["B"]["stack_remaining"] is None
    assert ledger["unresolved_forced_contribution_players"] == ["B"]
    assert math["players"]["B"]["predicted_ending_stack"] is None
    assert rules["final_shadow_state"]["players"]["B"]["remaining_stack"] is None


def test_stage5_5_06_unknown_sitout_big_blind_stack_is_not_zero() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _forced("posts_small_blind", "B", 2, 500, index=1),
            _mandatory_sitout_auto_post(
                "posts_big_blind", "C", 3, None, level_amount=1000, index=2
            ),
        ],
        starting_stacks={"A": 10000, "B": 10000},
    )
    hand["starting_stack_normalization"]["seats"] = {
        3: {"seat_state": "SITOUT"}
    }

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["big_blind"]["posted"] is True
    assert canonical["big_blind"]["actual_post_amount"] is None
    assert canonical["big_blind"]["forced_contribution"] is None
    assert canonical["forced_contribution_by_seat"][3] is None
    assert canonical["available_stacks_post_forced"]["C"] is None


def test_stage5_5_07_empty_nominal_small_blind_remains_exact_dead_zero() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_big_blind", "C", 3, 1000, index=1),
            ],
            dead_small_blind=True,
        )
    )

    assert canonical["small_blind"]["posted"] is False
    assert canonical["small_blind"]["posting_state"] == (
        "CONFIRMED_NOT_POSTED_DEAD_SMALL_BLIND"
    )
    assert canonical["small_blind"]["forced_contribution"] == 0
    assert not any(
        row.get("mandatory_auto_post") for row in canonical["forced_bets"]
    )


def test_stage5_5_08_sitout_occupant_can_never_be_classified_as_dead_blind() -> None:
    hand = _stage5_4_hand(
        forced_bets=[
            _mandatory_sitout_auto_post(
                "posts_small_blind", "B", 2, 500, level_amount=500
            ),
            _forced("posts_big_blind", "C", 3, 1000, index=2),
        ],
        sitout_b=True,
        dead_small_blind=True,
    )

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["posting_state"] == "CONFIRMED_AUTO_POST"
    assert canonical["small_blind"]["forced_contribution"] == 500


def test_stage5_5_09_direct_sitout_post_wins_and_is_retained_once() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_small_blind", "B", 2, 500, index=1),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            sitout_b=True,
        )
    )

    sb_rows = [
        row
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    ]
    assert len(sb_rows) == 1
    assert sb_rows[0]["canonical_provenance"] == "DIRECT_OBSERVATION"
    assert canonical["small_blind"]["posting_state"] == "POSTED"
    assert canonical["forced_contribution_by_player"]["B"] == 500


def test_stage5_5_10_unproven_sitout_role_stays_unresolved() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _forced("posts_big_blind", "C", 3, 1000, index=1),
            ],
            sitout_b=True,
        )
    )

    assert canonical["small_blind"]["posted"] is False
    assert canonical["small_blind"]["posting_state"] == "UNRESOLVED"
    assert canonical["small_blind"]["forced_contribution"] is None
    assert canonical["forced_contribution_by_player"]["B"] is None


def test_stage5_final_canonical_short_blind_ignores_hand_start_stack() -> None:
    ante = _forced("posts_ante", "B", 2, 300, index=1)
    ante.update(
        {
            "stack_before_action": 700,
            "stack_after_action": 400,
            "stack_update_uncertain": False,
        }
    )
    short_sb = _forced("posts_small_blind", "B", 2, 400, index=2)
    short_sb.update(
        {
            "stack_before_action": 400,
            "stack_after_action": 0,
            "stack_update_uncertain": False,
        }
    )
    hand = _stage5_4_hand(
        forced_bets=[ante, short_sb],
        starting_stacks={"A": 10000, "B": 700, "C": 10000},
        trusted_levels=False,
    )
    hand["blinds"] = {"small_blind": None, "big_blind": None}

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["posted"] is True
    assert canonical["small_blind"]["actual_post_amount"] == 400
    assert canonical["small_blind"]["forced_contribution"] == 400
    assert canonical["small_blind"]["level_amount"] is None
    assert canonical["small_blind"]["level_provenance"] == "UNRESOLVED"
    assert canonical["available_stacks_post_forced"]["B"] == 0


def test_stage5_final_canonical_full_blind_uses_transactional_stack() -> None:
    ante = _forced("posts_ante", "B", 2, 300, index=1)
    ante.update(
        {
            "stack_before_action": 1300,
            "stack_after_action": 1000,
            "stack_update_uncertain": False,
        }
    )
    full_sb = _forced("posts_small_blind", "B", 2, 500, index=2)
    full_sb.update(
        {
            "stack_before_action": 1000,
            "stack_after_action": 500,
            "stack_update_uncertain": False,
        }
    )
    hand = _stage5_4_hand(
        forced_bets=[ante, full_sb],
        starting_stacks={"A": 10000, "B": 1300, "C": 10000},
        trusted_levels=False,
    )
    hand["blinds"] = {"small_blind": None, "big_blind": None}

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["level_amount"] == 500
    assert canonical["small_blind"]["forced_contribution"] == 500
    assert canonical["small_blind"]["level_provenance"] == (
        "IMMEDIATE_PRE_BLIND_STACK_PROVES_FULL_POST"
    )
    assert canonical["available_stacks_post_forced"]["B"] == 500


def test_stage5_final_unresolved_prior_forced_claim_blocks_start_equivalence() -> None:
    unresolved_ante = _forced("posts_ante", "B", 2, None, index=1)
    full_candidate = _forced("posts_small_blind", "B", 2, 500, index=2)
    hand = _stage5_4_hand(
        forced_bets=[unresolved_ante, full_candidate],
        starting_stacks={"A": 10000, "B": 1300, "C": 10000},
        trusted_levels=False,
    )
    hand["blinds"] = {"small_blind": None, "big_blind": None}

    canonical = publish_canonical_hand_start_state(hand)

    assert canonical["small_blind"]["actual_post_amount"] == 500
    assert canonical["small_blind"]["level_amount"] is None
    assert canonical["small_blind"]["level_provenance"] == "UNRESOLVED"
    assert any(
        row.get("event_type") == "posts_ante"
        and row.get("reason") == "forced_bet_actor_seat_or_amount_unresolved"
        for row in canonical["unresolved_fields"]
    )


def test_stage5_5_11_direct_conflict_wins_without_erasing_contradiction() -> None:
    canonical = publish_canonical_hand_start_state(
        _stage5_4_hand(
            forced_bets=[
                _mandatory_sitout_auto_post(
                    "posts_small_blind", "B", 2, 500, level_amount=500, index=1
                ),
                _forced("posts_small_blind", "B", 2, 700, index=2),
                _forced("posts_big_blind", "C", 3, 1000, index=3),
            ],
            sitout_b=True,
        )
    )

    sb_rows = [
        row
        for row in canonical["forced_bets"]
        if row["event_type"] == "posts_small_blind"
    ]
    assert len(sb_rows) == 1
    assert sb_rows[0]["amount"] == 700
    assert sb_rows[0]["canonical_provenance"] == "DIRECT_OBSERVATION"
    assert any(
        row.get("reason") == "stronger_forced_bet_evidence_wins"
        for row in canonical["contradictions"]
    )
    assert any(
        row.get("reason") == "actual_blind_contribution_exceeds_nominal_level"
        for row in canonical["contradictions"]
    )


def test_stage5_5_12_all_consumers_share_auto_post_fingerprint_and_debit() -> None:
    canonical, primary, ledger, math, rules = _publish_all_consumers(
        _stage5_4_hand(
            forced_bets=[
                _mandatory_sitout_auto_post(
                    "posts_small_blind", "B", 2, 500, level_amount=500
                ),
                _forced("posts_big_blind", "C", 3, 1000, index=2),
            ],
            sitout_b=True,
        )
    )
    fingerprint = canonical["fingerprint"]

    assert {
        primary["canonical_start_state_fingerprint"],
        ledger["canonical_start_state_fingerprint"],
        math["canonical_start_state_fingerprint"],
        rules["adapter"]["canonical_start_state_fingerprint"],
    } == {fingerprint}
    assert len(
        [
            row
            for row in primary["betting_round_start_state"][
                "forced_bets_applied_once"
            ]
            if row["event_type"] == "posts_small_blind"
        ]
    ) == 1
    assert primary["betting_round_start_state"]["state_after_forced_bets"][
        "players"
    ]["B"]["stack_remaining"] == 9500
    assert math["players"]["B"]["predicted_ending_stack"] == 9500
    assert rules["final_shadow_state"]["players"]["B"]["remaining_stack"] == 9500


def test_stage6_seat_bound_big_blind_survives_unknown_identity() -> None:
    event = _forced("posts_big_blind", "UNKNOWN", 3, 9_000)
    event.update(
        {
            "actor": None,
            "actor_resolved": False,
            "identity_provenance": "UNRESOLVED_IDENTITY",
            "independent_evidence": True,
            "blind_observation_trusted": True,
        }
    )
    hand = _stage5_4_hand(
        forced_bets=[event],
        starting_stacks={"GosuMax": 100_000},
        trusted_levels=False,
    )
    hand["seat_map"] = {3: "GosuMax"}
    canonical = publish_canonical_hand_start_state(hand)

    assert len(canonical["forced_bets"]) == 1
    retained = canonical["forced_bets"][0]
    assert (retained["event_type"], retained["actor_seat"], retained["amount"]) == (
        "posts_big_blind",
        3,
        9_000,
    )
    assert retained["actor"] is None
    assert canonical["big_blind"]["posting_actor"] is None
    assert canonical["forced_contribution_by_seat"][3] == 9_000
    assert canonical["forced_contribution_by_player"]["GosuMax"] == 0
    assert any(
        row.get("reason") == "seat_bound_event_preserved_identity_unresolved"
        for row in canonical["unresolved_fields"]
    )


def test_stage6_separate_identity_upgrade_does_not_change_forced_event_id() -> None:
    event = _forced("posts_big_blind", "UNKNOWN", 3, 9_000)
    event.update(
        {
            "actor": None,
            "actor_resolved": False,
            "identity_provenance": "UNRESOLVED_IDENTITY",
            "independent_evidence": True,
            "blind_observation_trusted": True,
        }
    )
    unresolved_hand = _stage5_4_hand(
        forced_bets=[event],
        starting_stacks={"GosuMax": 100_000},
        trusted_levels=False,
    )
    unresolved_hand["seat_map"] = {3: "GosuMax"}
    unresolved = build_canonical_hand_start_state(unresolved_hand)

    resolved_hand = deepcopy(unresolved_hand)
    resolved_hand["identity_by_seat"] = {
        3: {
            "seat": 3,
            "actor": "GosuMax",
            "status": "RESOLVED",
            "confidence": 0.9,
            "provenance": "DERIVED_MULTI_HAND_CONTINUITY",
        }
    }
    resolved = build_canonical_hand_start_state(resolved_hand)

    assert unresolved["forced_bets"][0]["actor"] is None
    assert resolved["forced_bets"][0]["actor"] == "GosuMax"
    assert (
        unresolved["forced_bets"][0]["canonical_forced_bet_id"]
        == resolved["forced_bets"][0]["canonical_forced_bet_id"]
    )

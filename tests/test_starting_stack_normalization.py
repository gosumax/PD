from __future__ import annotations

from app.pipeline.starting_stack_normalization import (
    normalize_posted_ante_stacks,
    recover_missing_ante_contributions,
)


def _provenance(source: str = "OPENAI_HIGH_CONFIDENCE") -> dict[int, dict]:
    return {1: {"effective": {"stack_source": source}}}


def _evidence(status: str = "VISIBLE", displayed: int | None = 35) -> dict:
    return {
        "status": status,
        "visible": status == "VISIBLE",
        "displayed_value": displayed,
        "source_frame_index": 120,
        "snapshot_frame_index": 120,
        "snapshot_timestamp_sec": 6.0,
    }


def _event(amount: int = 35) -> dict:
    return {"event_type": "posts_ante", "actor": "garrrik", "amount": amount}


def test_snapshot_before_ante_is_not_normalized_without_visible_posted_pool() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17622}, roster={1: "garrrik"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence("ABSENT", None),
        ante_events=[_event()],
    )
    assert result["applied"] is False


def test_snapshot_after_ante_becomes_pre_ante_math_seed() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17587}, roster={1: "garrrik"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(),
        ante_events=[_event()],
    )
    row = result["seats"][1]
    assert row["observed_stack"] == 17587
    assert row["pre_forced_bet_starting_stack"] == row["math_seed"] == 17622
    assert row["math_seed"] - row["forced_bet_amount"] == row["observed_stack"]


def test_trusted_short_post_ante_stack_accepts_full_exactly_once_ante() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 100}, roster={1: "short_player"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(displayed=300),
        ante_events=[
            {"event_type": "posts_ante", "actor": "short_player", "amount": 300}
        ],
    )

    row = result["seats"][1]
    assert row["observed_stack"] == 100
    assert row["pre_forced_bet_starting_stack"] == 400
    assert row["math_seed"] == 400
    assert row["trusted"] is True


def test_trusted_zero_post_ante_stack_accepts_proven_full_ante() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 0}, roster={1: "all_in_player"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(displayed=300),
        ante_events=[
            {"event_type": "posts_ante", "actor": "all_in_player", "amount": 300}
        ],
    )

    row = result["seats"][1]
    assert row["pre_forced_bet_starting_stack"] == 300
    assert row["math_seed"] == 300
    assert row["trusted"] is True


def test_zero_stack_without_full_personal_ante_proof_fails_closed() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 0, 2: 2_000}, roster={1: "short_player", 2: "peer"},
        snapshot_provenance={1: _provenance()[1], 2: _provenance()[1]},
        ante_roi_evidence=_evidence(displayed=600),
        ante_events=[
            {
                "event_type": "posts_ante",
                "actor": "short_player",
                "amount": None,
                "nominal_ante": 300,
            },
            {"event_type": "posts_ante", "actor": "peer", "amount": 300},
            {"event_type": "posts_ante", "actor": "outside_roster", "amount": 300},
        ],
    )

    row = result["seats"][1]
    assert row["trusted"] is False
    assert row["pre_forced_bet_starting_stack"] is None
    assert row["math_seed"] == 0
    assert row["normalization_reason"] == "full_personal_ante_not_proven"


def test_conflicting_short_all_in_flag_blocks_nominal_full_ante_promotion() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 0}, roster={1: "short_player"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(displayed=300),
        ante_events=[
            {
                "event_type": "posts_ante",
                "actor": "short_player",
                "amount": 300,
                "short_all_in": True,
            }
        ],
    )

    row = result["seats"][1]
    assert row["trusted"] is False
    assert row["pre_forced_bet_starting_stack"] is None
    assert row["normalization_reason"] == "full_personal_ante_not_proven"


def test_negative_post_ante_stack_is_never_normalized() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: -1}, roster={1: "impossible_player"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(displayed=300),
        ante_events=[
            {"event_type": "posts_ante", "actor": "impossible_player", "amount": 300}
        ],
    )

    row = result["seats"][1]
    assert row["trusted"] is False
    assert row["pre_forced_bet_starting_stack"] is None
    assert row["math_seed"] is None


def test_absent_or_unreadable_roi_never_guesses_normalization() -> None:
    for status in ("ABSENT", "UNREADABLE", "UNAVAILABLE"):
        result = normalize_posted_ante_stacks(
            observed_stacks={1: 17587}, roster={1: "garrrik"},
            snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(status, None),
            ante_events=[_event()],
        )
        assert result["applied"] is False


def test_untrusted_stack_is_not_made_trusted() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 1}, roster={1: "katrinwow163"},
        snapshot_provenance=_provenance("LOCAL_FALLBACK"), ante_roi_evidence=_evidence(),
        ante_events=[_event()],
    )
    row = result["seats"][1]
    assert row["trusted"] is False
    assert row["pre_forced_bet_starting_stack"] is None
    assert row["math_seed"] is None


def test_duplicate_ante_prevents_normalization() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17587}, roster={1: "garrrik"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(displayed=70),
        ante_events=[_event(), _event()],
    )
    assert result["applied"] is False


def test_provenance_preserves_observed_and_normalized_values() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17587}, roster={1: "garrrik"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(),
        ante_events=[_event()],
    )
    row = result["seats"][1]
    assert row == {
        "seat_id": 1,
        "nickname": "garrrik",
        "observed_stack": 17587,
        "observed_source": "OPENAI_HIGH_CONFIDENCE",
        "snapshot_frame": 120,
        "snapshot_timestamp_sec": 6.0,
        "ante_displayed_pool": 35,
        "ante_amount": 35,
        "ante_already_posted": True,
        "ante_event_actor_matched_exactly_once": True,
        "forced_bet": "ante",
        "forced_bet_amount": 35,
        "normalization": "post_ante_to_pre_ante",
        "normalization_reason": "aggregate_ante_pool_matches_complete_exactly_once_ante_events",
        "pre_forced_bet_starting_stack": 17622,
        "math_seed": 17622,
        "trusted": True,
    }


def test_aggregate_pool_requires_complete_roster_event_match() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17587, 2: 29189}, roster={1: "garrrik", 2: "filnv"},
        snapshot_provenance={1: _provenance()[1], 2: _provenance()[1]},
        ante_roi_evidence=_evidence(displayed=35), ante_events=[_event()],
    )
    assert result["applied"] is False


def test_seat_without_exact_actor_event_is_not_normalized_one_sidedly() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 14665}, roster={1: "kaptblrabho"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(),
        ante_events=[{"event_type": "posts_ante", "actor": None, "amount": 35}],
    )
    row = result["seats"][1]
    assert row["ante_already_posted"] is True
    assert row["ante_event_actor_matched_exactly_once"] is False
    assert row["normalization"] == "not_applied"
    assert row["math_seed"] == 14665


def test_preassembly_nick_resolved_counts_as_the_exact_actor() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={1: 17587}, roster={1: "garrrik"},
        snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(),
        ante_events=[{"event_type": "posts_ante", "nick_resolved": "garrrik", "amount": 35}],
    )
    assert result["seats"][1]["math_seed"] == 17622


def _trusted_personal_ante(actor: str, amount: int | None) -> dict:
    row = {
        "event_type": "posts_ante",
        "actor": actor,
        "actor_seat": ord(actor) - ord("A") + 1,
        "amount": amount,
        "parse_confidence": 0.99,
        "raw_line": f"{actor} posts_ante {amount if amount is not None else ''}",
        "source": {
            "raw_line": f"{actor} posts_ante {amount if amount is not None else ''}"
        },
        "inferred": False,
    }
    return row


def test_stage5_missing_ante_recovered_from_same_hand_peer_antes() -> None:
    forced = [
        _trusted_personal_ante("A", 300),
        _trusted_personal_ante("B", None),
        _trusted_personal_ante("C", 300),
        _trusted_personal_ante("D", 300),
    ]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["A", "B", "C", "D"],
        starting_stacks={player: 10_000 for player in "ABCD"},
    )

    assert report["status"] == "SUPPORTED"
    assert forced[1]["amount"] == 300
    assert forced[1]["ante_recovery_provenance"] == (
        "DERIVED_FROM_SAME_HAND_ANTE"
    )


def test_stage5_missing_ante_recovered_from_trusted_current_level() -> None:
    forced = [_trusted_personal_ante("B", None)]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["B"],
        starting_stacks={"B": 10_000},
        trusted_level_antes=[300],
    )

    assert report["status"] == "SUPPORTED"
    assert forced[0]["amount"] == 300
    assert forced[0]["ante_recovery_provenance"] == "DERIVED_FROM_LEVEL"


def test_stage5_missing_ante_recovered_from_exact_stack_delta() -> None:
    forced = [_trusted_personal_ante("B", None)]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["B"],
        starting_stacks={"B": 10_000},
        stack_delta_evidence={
            "B": [
                {
                    "before": 10_000,
                    "after": 9_700,
                    "trusted": True,
                    "other_monetary_event_between": False,
                }
            ]
        },
    )

    assert report["status"] == "SUPPORTED"
    assert forced[0]["amount"] == 300
    assert forced[0]["ante_recovery_provenance"] == (
        "DERIVED_FROM_STACK_DELTA"
    )


def test_stage5_missing_ante_recovered_from_safe_ante_pool_math() -> None:
    players = list("ABCDEFGH")
    forced = [_trusted_personal_ante(player, None) for player in players]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=players,
        starting_stacks={player: 10_000 for player in players},
        ante_pool_evidence={
            "trusted": True,
            "total": 2_400,
            "obligated_count_known": True,
            "attribution_complete": True,
            "short_all_in_absent": True,
        },
    )

    assert report["status"] == "SUPPORTED"
    assert {row["amount"] for row in forced} == {300}
    assert {row["ante_recovery_provenance"] for row in forced} == {
        "DERIVED_FROM_ANTE_POOL"
    }


def test_stage5_ambiguous_ante_pool_math_does_not_guess() -> None:
    forced = [_trusted_personal_ante("A", None), _trusted_personal_ante("B", None)]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["A", "B"],
        starting_stacks={"A": 10_000, "B": 10_000},
        ante_pool_evidence={
            "trusted": True,
            "total": 600,
            "obligated_count_known": True,
            "attribution_complete": False,
            "short_all_in_absent": False,
        },
    )

    assert report["status"] == "UNRESOLVED"
    assert all(row["amount"] is None for row in forced)


def test_stage5_missing_ante_recovered_from_forced_bet_math() -> None:
    forced = [_trusted_personal_ante("B", None)]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["B"],
        starting_stacks={"B": 1_300},
        forced_bet_math_evidence={
            "B": [
                {
                    "start": 1_300,
                    "final_after_forced": 500,
                    "known_other_forced": 500,
                    "trusted": True,
                    "other_unknown_monetary_event": False,
                }
            ]
        },
    )

    assert report["status"] == "SUPPORTED"
    assert forced[0]["amount"] == 300
    assert forced[0]["ante_recovery_provenance"] == (
        "DERIVED_FROM_FORCED_BET_MATH"
    )


def test_stage5_competing_ante_evidence_remains_unresolved_without_majority() -> None:
    forced = [
        _trusted_personal_ante("A", 300),
        _trusted_personal_ante("B", None),
        _trusted_personal_ante("C", 300),
        _trusted_personal_ante("D", 250),
    ]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["A", "B", "C", "D"],
        starting_stacks={player: 10_000 for player in "ABCD"},
        trusted_level_antes=[300],
    )

    assert report["status"] == "CONTRADICTION"
    assert forced[1]["amount"] is None
    assert report["results"][0]["candidate_values"] == [250, 300]


def test_stage5_direct_ante_is_never_duplicated_or_rewritten() -> None:
    direct = _trusted_personal_ante("B", 300)
    forced = [direct]

    report = recover_missing_ante_contributions(
        forced_bets=forced,
        obligated_players=["B"],
        starting_stacks={"B": 10_000},
        trusted_level_antes=[300],
    )

    assert report["status"] == "NOT_APPLICABLE"
    assert forced == [direct]
    assert forced[0]["inferred"] is False

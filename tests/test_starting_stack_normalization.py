from __future__ import annotations

from app.pipeline.starting_stack_normalization import normalize_posted_ante_stacks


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


def test_absent_or_unreadable_roi_never_guesses_normalization() -> None:
    for status in ("ABSENT", "UNREADABLE", "UNAVAILABLE"):
        result = normalize_posted_ante_stacks(
            observed_stacks={1: 17587}, roster={1: "garrrik"},
            snapshot_provenance=_provenance(), ante_roi_evidence=_evidence(status, None),
            ante_events=[_event()],
        )
        assert result["applied"] is False


def test_implausible_or_untrusted_stack_is_not_made_trusted() -> None:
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

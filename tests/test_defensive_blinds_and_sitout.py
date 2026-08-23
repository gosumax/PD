from __future__ import annotations

from pathlib import Path

import cv2

from app.models.frame_record import FrameResult, SeatInfo
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_start_snapshot import local_seat_snapshots
from app.pipeline.starting_stack_normalization import (
    normalize_posted_ante_stacks,
    resolve_hidden_sitout_stack,
)
from app.poker.forced_blinds import (
    BlindObservation,
    BlindValidationConfig,
    is_valid_blind_value,
    resolve_forced_blinds,
)
from app.vision.sitout import (
    SeatState,
    SitoutMatch,
    SitoutTemplateMatcher,
    SitoutTemporalConsensus,
)


def _obs(kind: str, value: int | None, *, trusted: bool, confidence: float = 0.9, nearby=(), independent=True):
    return BlindObservation(
        kind=kind, value=value, trusted=trusted, confidence=confidence,
        source="chat.chat_log", raw_text=str(value), independent_evidence=independent,
        nearby_text=tuple(nearby),
    )


def test_trusted_bb_repairs_malformed_contaminated_sb_with_provenance() -> None:
    result = resolve_forced_blinds(
        [
            _obs("small_blind", 314917, trusted=False, confidence=0.78, nearby=("aleshka314917",), independent=False),
            _obs("big_blind", 300, trusted=True),
        ],
        config=BlindValidationConfig(
            confirmed_ratio=(1, 2),
            confirmed_ratio_source="explicit_test_structure",
        ),
    )
    assert (result["small_blind"], result["big_blind"]) == (150, 300)
    assert result["source"] == "confirmed_structure_from_bb"
    assert result["small_blind_evidence"]["state"] == "structurally_inferred"
    assert result["rejected"][0]["value"] == 314917
    assert result["rejected"][0]["contamination_suspected"] is True


def test_trusted_sb_infers_unknown_bb() -> None:
    result = resolve_forced_blinds(
        [_obs("small_blind", 500, trusted=True)],
        config=BlindValidationConfig(
            confirmed_ratio=(1, 2),
            confirmed_ratio_source="explicit_test_structure",
        ),
    )
    assert result["big_blind"] == 1000
    assert result["source"] == "confirmed_structure_from_sb"


def test_two_weak_blinds_do_not_invent_a_level() -> None:
    result = resolve_forced_blinds([
        _obs("small_blind", 500, trusted=False, confidence=0.4, independent=False),
        _obs("big_blind", 1000, trusted=False, confidence=0.4, independent=False),
    ])
    assert result["small_blind"] is None
    assert result["big_blind"] is None
    assert result["state"] == "unresolved"


def test_invalid_huge_blind_fails_closed() -> None:
    assert is_valid_blind_value(314917) is False
    result = resolve_forced_blinds([_obs("small_blind", 314917, trusted=True)])
    assert result["small_blind"] is None


def test_nickname_collision_flags_contamination() -> None:
    result = resolve_forced_blinds([
        _obs("small_blind", 314917, trusted=False, nearby=("aleshka314917",), independent=False)
    ])
    assert result["rejected"][0]["contamination_suspected"] is True


def test_independently_strong_real_blind_survives_text_coincidence() -> None:
    result = resolve_forced_blinds([
        _obs("small_blind", 150, trusted=True, nearby=("player150",), independent=True),
        _obs("big_blind", 300, trusted=True),
    ])
    assert (result["small_blind"], result["big_blind"]) == (150, 300)
    assert result["state"] == "observed"


def test_chat_wrap_rejects_314917_and_keeps_real_pair() -> None:
    raw = (
        "[1:44] @ aleshka314917 ctasut manbiit | 6naiing 150\n"
        "[1:44] @ kaptblrabho crasut 6onbwioii 6naiina 300"
    )
    events = ChatParser().process_snapshot(
        raw, frame_index=0, known_nicks_map={5: "aleshka314917", 6: "kaptblrabho"}
    )["all_events"]
    assert [row["amount"] for row in events] == [150, 300]
    rejected = events[0]["blind_defensive_evidence"]
    assert rejected["raw_candidate"] == 314917
    assert rejected["state"] == "rejected"
    assert rejected["contamination_match"]["matched_text"] == "aleshka314917"


def test_sitout_visual_nulls_fake_numeric_stack() -> None:
    seat = SeatInfo(
        seat_no=3, nick="katrinwow163", stack_chips=1, stack_chips_raw="1",
        seat_active=True, seat_state="SITOUT", stack_visible=False,
        stack_trusted=False, stack_state_reason="sitout_overlay",
    )
    frame = FrameResult(seats=[seat])
    snapshot = local_seat_snapshots(frame)[2]
    assert snapshot.seat_state == "SITOUT"
    assert snapshot.occupied is True
    assert snapshot.nickname == "katrinwow163"
    assert snapshot.stack_visible is False
    assert snapshot.stack_value is None


def test_sitout_plus_ante_keeps_stack_unknown() -> None:
    result = normalize_posted_ante_stacks(
        observed_stacks={3: 1}, roster={3: "katrinwow163"},
        snapshot_provenance={3: {"effective": {"stack_source": "LOCAL_FALLBACK"}}},
        ante_roi_evidence={
            "status": "VISIBLE", "visible": True, "displayed_value": 35,
            "source_frame_index": 120, "snapshot_frame_index": 120,
        },
        ante_events=[{"event_type": "posts_ante", "actor": "katrinwow163", "amount": 35}],
        seat_states={3: {"seat_state": "SITOUT", "stack_visible": False}},
    )
    row = result["seats"][3]
    assert row["observed_stack"] is None
    assert row["math_seed"] is None
    assert row["forced_bet_amount"] == 35


def test_sitout_carry_and_backward_reconstruction_are_explicit() -> None:
    carried = resolve_hidden_sitout_stack(previous_trusted_stack=11000, known_deltas=(-35,))
    assert carried == {
        "stack": 10965, "state": "carried_inferred", "trusted": True,
        "reason": "trusted_previous_stack_plus_complete_deltas", "known_delta": -35,
    }
    backward = resolve_hidden_sitout_stack(later_trusted_stack=10895, known_deltas=(-35, -35, -35))
    assert backward["stack"] == 11000
    assert backward["state"] == "backward_inferred"
    assert resolve_hidden_sitout_stack(known_deltas=(-35,))["stack"] is None


def test_local_sitout_matcher_uses_no_api() -> None:
    ref_dir = Path("config/visual_references/pokerdom/sitout")
    crop_path = ref_dir / "sitout_smoke01_f120_s3.png"
    result = SitoutTemplateMatcher(ref_dir).match(cv2.imread(str(crop_path)))
    assert result.detected is True
    assert result.as_dict()["api_calls"] == 0
    assert result.references_loaded >= 3


def _sitout_match(detected: bool, confidence: float) -> SitoutMatch:
    return SitoutMatch(
        detected=detected,
        available=True,
        confidence=confidence,
        threshold=0.80,
        reference_path="real-pokerdom-reference.png" if detected else None,
        references_loaded=3,
        reason="sitout_overlay" if detected else "below_threshold",
    )


def test_visual_sitout_requires_three_distinct_temporal_observations() -> None:
    consensus = SitoutTemporalConsensus(confirmation_observations=3)

    first = consensus.observe(
        seat=4, frame_index=100, match=_sitout_match(True, 0.94)
    )
    second = consensus.observe(
        seat=4, frame_index=140, match=_sitout_match(True, 0.95)
    )
    confirmed = consensus.observe(
        seat=4, frame_index=180, match=_sitout_match(True, 0.96)
    )

    assert first.status_candidate == "SITOUT_UNRESOLVED"
    assert second.confirmed is False
    assert confirmed.confirmed is True
    assert confirmed.seat_state is SeatState.SITOUT
    assert confirmed.source_frames == (100, 140, 180)
    assert confirmed.recognition_method.endswith("temporal_consensus")


def test_one_random_vg_like_frame_never_confirms_sitout() -> None:
    consensus = SitoutTemporalConsensus(confirmation_observations=3)
    candidate = consensus.observe(
        seat=2, frame_index=10, match=_sitout_match(True, 0.81)
    )
    active = consensus.observe(
        seat=2, frame_index=20, match=_sitout_match(False, 0.12)
    )

    assert candidate.confirmed is False
    assert candidate.status_candidate == "SITOUT_UNRESOLVED"
    assert active.seat_state is SeatState.ACTIVE
    assert active.confirmed is False


def test_sitout_to_active_transition_also_requires_temporal_confirmation() -> None:
    consensus = SitoutTemporalConsensus(
        confirmation_observations=3,
        active_confirmation_observations=3,
    )
    for frame in (10, 20, 30):
        confirmed = consensus.observe(
            seat=6, frame_index=frame, match=_sitout_match(True, 0.95)
        )
    assert confirmed.seat_state is SeatState.SITOUT

    for frame in (40, 50):
        retained = consensus.observe(
            seat=6,
            frame_index=frame,
            match=_sitout_match(False, 0.10),
            active_evidence=True,
        )
        assert retained.seat_state is SeatState.SITOUT
    released = consensus.observe(
        seat=6,
        frame_index=60,
        match=_sitout_match(False, 0.10),
        active_evidence=True,
    )
    assert released.seat_state is SeatState.ACTIVE
    assert released.transition == "SITOUT_TO_ACTIVE_CONFIRMED"


def test_sitout_survives_plain_template_nonmatches_without_opposite_evidence() -> None:
    consensus = SitoutTemporalConsensus(
        confirmation_observations=3,
        active_confirmation_observations=3,
    )
    for frame in (10, 20, 30):
        confirmed = consensus.observe(
            seat=3, frame_index=frame, match=_sitout_match(True, 0.95)
        )
    assert confirmed.seat_state is SeatState.SITOUT

    for frame in (40, 50, 60, 70):
        retained = consensus.observe(
            seat=3, frame_index=frame, match=_sitout_match(False, 0.05)
        )
        assert retained.seat_state is SeatState.SITOUT
        assert retained.consecutive_active_observations == 0

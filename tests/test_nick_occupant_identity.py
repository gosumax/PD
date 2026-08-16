from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.models.frame_record import SeatInfo
from app.parsers.frame_parser import FrameParser
from app.parsers.state_aware_cache import (
    NickIdentityDecision,
    ROIChangeDecision,
    ROIChangeState,
    StateAwareParserCache,
)
from app.roi.roi_registry import ROITemplate


def _crop(text: str) -> np.ndarray:
    image = np.zeros((42, 180, 3), dtype=np.uint8)
    cv2.putText(
        image,
        text,
        (4, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    return image


def _step(
    cache: StateAwareParserCache,
    frame: int,
    crop: np.ndarray | None,
    *,
    nick: str | None,
    ocr_calls: int = 1,
    active: bool = True,
    has_stack: bool = True,
    occluded: bool = False,
    new_hand: bool = False,
    credible_change: bool = False,
) -> NickIdentityDecision:
    cache.begin_frame(frame)
    roi = cache.evaluate_roi(
        key="seat:1:nick",
        entity="nick",
        crop=crop,
    )
    decision = cache.evaluate_nick_identity(
        seat_no=1,
        roi_decision=roi,
        crop_present=crop is not None and crop.size > 0,
        temporarily_occluded=occluded,
        production_new_hand=new_hand,
        credible_transition_signal=credible_change,
    )
    cache.observe_nick_identity(
        seat_no=1,
        decision=decision,
        roi_decision=roi,
        baseline_nick=nick if ocr_calls else None,
        confidence=0.9,
        ocr_calls=ocr_calls,
        seat_active=active,
        has_stack=has_stack,
        temporarily_occluded=occluded,
        seat_disappeared=crop is None,
        production_new_hand=new_hand,
    )
    return decision


def _trust_alice(cache: StateAwareParserCache) -> None:
    alice = _crop("Alice")
    assert _step(cache, 1, alice, nick="Alice") is NickIdentityDecision.READ
    assert _step(cache, 2, alice.copy(), nick="Alice") is NickIdentityDecision.RETRY_UNRESOLVED
    assert cache.trusted_nick_for_seat(1) == "Alice"


def test_stable_occupant_survives_many_frames_without_identity_reads() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    alice = _crop("Alice")

    decisions = [
        _step(cache, frame, alice.copy(), nick=None, ocr_calls=0)
        for frame in range(3, 13)
    ]

    assert decisions == [NickIdentityDecision.SAFE_REUSE] * 10
    assert cache.trusted_nick_for_seat(1) == "Alice"


def test_same_occupant_spelling_noise_is_not_a_transition() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    alice = _crop("Alice")

    _step(cache, 3, alice.copy(), nick="A1ice")
    decision = _step(cache, 4, alice.copy(), nick="Alice")

    stats = cache.stats()["nick_identity_validator"]
    assert decision is NickIdentityDecision.SAFE_REUSE
    assert stats["nick_visual_noise"] == 1
    assert stats["nick_true_occupant_transitions"] == 0
    assert stats["nick_transition_false_negatives"] == 0


def test_single_garbage_observation_cannot_replace_stable_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)

    _step(cache, 3, _crop("NoiseNick"), nick="NoiseNick")

    assert cache.trusted_nick_for_seat(1) == "Alice"
    identity = cache.stats()["nick_identity_validator"]["seats"]["1"]
    assert identity["pending_nick"] == "NoiseNick"
    assert identity["pending_hits"] == 1
    assert identity["raw_variants"]["NoiseNick"]["count"] == 1


def test_production_seat_cache_never_promotes_unresolved_raw_candidate() -> None:
    cache = StateAwareParserCache(mode="gated")
    cache.nick_identity_production_enabled = True

    cache.remember_seat(
        seat_no=1,
        nick="TransientNoise",
        nick_confidence=.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )

    assert 1 not in cache.session.seat_nicks
    assert cache.trusted_nick_for_seat(1) is None


def test_compatible_variants_accumulate_under_one_resolved_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)

    _step(cache, 3, _crop("A1ice"), nick="A1ice")
    _step(cache, 4, _crop("Alice"), nick="Alice")

    assert cache.trusted_nick_for_seat(1) == "Alice"
    variants = cache.stats()["nick_identity_validator"]["seats"]["1"]["raw_variants"]
    assert variants["Alice"]["count"] == 3
    assert variants["A1ice"]["count"] == 1


def test_similar_nickname_on_another_seat_has_independent_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    roi = ROIChangeDecision(ROIChangeState.CHANGED, reason="targeted_test")
    for frame, nick in ((1, "PlayerOne"), (2, "PlayerOne")):
        cache.begin_frame(frame)
        decision = cache.evaluate_nick_identity(
            seat_no=1, roi_decision=roi, crop_present=True,
            temporarily_occluded=False, production_new_hand=False,
        )
        cache.observe_nick_identity(
            seat_no=1, decision=decision, roi_decision=roi,
            baseline_nick=nick, confidence=.9, ocr_calls=1,
            seat_active=True, has_stack=True, temporarily_occluded=False,
            seat_disappeared=False, production_new_hand=False,
        )
    for frame, nick in ((3, "PlayerOnes"), (4, "PlayerOnes")):
        cache.begin_frame(frame)
        decision = cache.evaluate_nick_identity(
            seat_no=2, roi_decision=roi, crop_present=True,
            temporarily_occluded=False, production_new_hand=False,
        )
        cache.observe_nick_identity(
            seat_no=2, decision=decision, roi_decision=roi,
            baseline_nick=nick, confidence=.9, ocr_calls=1,
            seat_active=True, has_stack=True, temporarily_occluded=False,
            seat_disappeared=False, production_new_hand=False,
        )

    assert cache.trusted_nick_for_seat(1) == "PlayerOne"
    assert cache.trusted_nick_for_seat(2) == "PlayerOnes"


def test_temporary_action_overlay_preserves_trusted_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)

    decision = _step(
        cache,
        3,
        _crop("FOLD"),
        nick=None,
        ocr_calls=0,
        active=False,
        has_stack=False,
        occluded=True,
    )

    assert decision is NickIdentityDecision.TEMPORARILY_OCCLUDED
    assert cache.trusted_nick_for_seat(1) == "Alice"
    assert cache.stats()["nick_identity_validator"]["nick_temporary_occlusions"] == 1


def test_unresolved_identity_gets_targeted_delayed_retries_then_resolves() -> None:
    cache = StateAwareParserCache(mode="shadow")
    unknown = _crop("????")

    assert _step(cache, 1, unknown, nick=None) is NickIdentityDecision.READ
    assert _step(cache, 2, unknown.copy(), nick=None) is NickIdentityDecision.RETRY_UNRESOLVED
    assert _step(cache, 3, _crop("Alice"), nick="Alice") is NickIdentityDecision.RETRY_UNRESOLVED
    assert _step(cache, 4, _crop("Alice"), nick="Alice") is NickIdentityDecision.RETRY_UNRESOLVED
    assert cache.trusted_nick_for_seat(1) == "Alice"


def test_occupied_to_empty_requires_confirmation_and_invalidates_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    empty = np.zeros((42, 180, 3), dtype=np.uint8)

    assert _step(cache, 3, empty, nick=None, active=False, has_stack=False) is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
    assert cache.trusted_nick_for_seat(1) == "Alice"
    assert _step(cache, 4, empty.copy(), nick=None, active=False, has_stack=False) is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE

    stats = cache.stats()["nick_identity_validator"]
    assert cache.trusted_nick_for_seat(1) is None
    assert stats["seats"]["1"]["status"] == "empty"
    assert stats["nick_transition_false_negatives"] == 0


def test_empty_to_new_occupant_requires_resolution_before_reuse() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    empty = np.zeros((42, 180, 3), dtype=np.uint8)
    _step(cache, 3, empty, nick=None, active=False, has_stack=False)
    _step(cache, 4, empty.copy(), nick=None, active=False, has_stack=False)

    bob = _crop("Bobby")
    assert _step(cache, 5, bob, nick="Bobby") is NickIdentityDecision.READ
    assert _step(cache, 6, bob.copy(), nick="Bobby") is NickIdentityDecision.RETRY_UNRESOLVED
    assert cache.trusted_nick_for_seat(1) == "Bobby"
    assert cache.stats()["nick_identity_validator"]["nick_true_occupant_transitions"] == 2


def test_trusted_a_to_b_transition_forces_confirmation_reads_and_has_zero_false_negatives() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    bob = _crop("Bobby")

    first = _step(cache, 3, bob, nick="Bobby")
    second = _step(cache, 4, bob.copy(), nick="Bobby")
    third = _step(cache, 5, bob.copy(), nick="Bobby")

    stats = cache.stats()["nick_identity_validator"]
    assert first is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
    assert second is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
    assert third is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
    assert cache.trusted_nick_for_seat(1) == "Bobby"
    assert stats["nick_true_occupant_transitions"] == 1
    assert stats["nick_transition_false_negatives"] == 0


def test_same_occupant_survives_production_hand_boundary_without_read() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)

    decision = _step(
        cache,
        3,
        _crop("Alice"),
        nick=None,
        ocr_calls=0,
        new_hand=True,
    )

    assert decision is NickIdentityDecision.SAFE_REUSE
    assert cache.trusted_nick_for_seat(1) == "Alice"
    assert cache.stats()["nick_identity_validator"]["nick_hand_boundary_safe_reuses"] == 1


def test_gated_parser_reuses_session_identity_after_temporal_hand_reset() -> None:
    cache = StateAwareParserCache(mode="gated")
    _trust_alice(cache)
    cache.nick_identity_production_enabled = True
    alice = _crop("Alice")
    parser = FrameParser(use_ocr_stub=True)
    parser.state_aware = cache
    parser.roi_template = ROITemplate(
        {
            "resolution_reference": {"width": 180, "height": 42},
            "seats": [
                {
                    "seat_no": 1,
                    "name": {"x": 0, "y": 0, "w": 180, "h": 42},
                }
            ],
        }
    )
    parser._crop_roi = lambda *_args, **_kwargs: alice.copy()  # type: ignore[method-assign]
    calls: list[str] = []

    def fail_read(*_args, **kwargs):
        calls.append(str(kwargs.get("entity") or ""))
        raise AssertionError("trusted session identity must avoid nick OCR")

    parser._ocr_read = fail_read  # type: ignore[method-assign]
    parser._reset_nick_temporal_state()
    parser._current_frame_index = 3
    parser._state_hand_changed_this_frame = True
    cache.begin_frame(3)

    seat, state = parser._parse_single_seat(alice, 1)

    assert isinstance(seat, SeatInfo)
    assert seat.nick == "Alice"
    assert state == "session_identity_reuse"
    assert calls == []


def test_hand_boundary_does_not_freeze_unresolved_occupant() -> None:
    cache = StateAwareParserCache(mode="shadow")
    unknown = _crop("????")
    _step(cache, 1, unknown, nick=None)

    decision = _step(cache, 2, unknown.copy(), nick=None, new_hand=True)

    assert decision is NickIdentityDecision.RETRY_UNRESOLVED
    assert cache.trusted_nick_for_seat(1) is None
    assert cache.stats()["nick_identity_validator"]["nick_hand_boundary_rereads"] == 1


@pytest.mark.parametrize("state", [ROIChangeState.CHANGED, ROIChangeState.UNCERTAIN])
def test_changed_or_uncertain_visual_signal_without_transition_prefers_false_positive_read(
    state: ROIChangeState,
) -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    cache.begin_frame(3)
    roi = ROIChangeDecision(state=state, reason="targeted_test")

    decision = cache.evaluate_nick_identity(
        seat_no=1,
        roi_decision=roi,
        crop_present=True,
        temporarily_occluded=False,
        production_new_hand=False,
    )
    cache.observe_nick_identity(
        seat_no=1,
        decision=decision,
        roi_decision=roi,
        baseline_nick="Alice",
        confidence=0.9,
        ocr_calls=1,
        seat_active=True,
        has_stack=True,
        temporarily_occluded=False,
        seat_disappeared=False,
        production_new_hand=False,
    )

    stats = cache.stats()["nick_identity_validator"]
    assert decision is NickIdentityDecision.POSSIBLE_OCCUPANT_CHANGE
    assert stats["nick_transition_false_positives"] == 1
    assert stats["nick_transition_false_negatives"] == 0


def test_shadow_validator_never_mutates_production_nick_cache() -> None:
    cache = StateAwareParserCache(mode="gated")
    cache.session.seat_nicks[1] = "ProductionNick"
    before = dict(cache.session.seat_nicks)

    _trust_alice(cache)

    assert cache.session.seat_nicks == before
    assert cache.stats()["nick_identity_validator"]["shadow_only"] is True


def test_uncorroborated_ocr_cannot_become_trusted_when_chat_roster_is_available() -> None:
    cache = StateAwareParserCache(mode="shadow")
    roi = ROIChangeDecision(ROIChangeState.CHANGED, reason="targeted_test")
    for frame in range(1, 5):
        cache.begin_frame(frame)
        decision = cache.evaluate_nick_identity(
            seat_no=1,
            roi_decision=roi,
            crop_present=True,
            temporarily_occluded=False,
            production_new_hand=False,
        )
        cache.observe_nick_identity(
            seat_no=1,
            decision=decision,
            roi_decision=roi,
            baseline_nick="OverlayNoise",
            confidence=0.9,
            ocr_calls=1,
            seat_active=True,
            has_stack=True,
            temporarily_occluded=False,
            seat_disappeared=False,
            production_new_hand=False,
            known_nicks=["Alice", "Bobby"],
        )

    stats = cache.stats()["nick_identity_validator"]
    assert cache.trusted_nick_for_seat(1) is None
    assert stats["nick_uncorroborated_candidates"] == 4


def test_shadow_hand_epoch_boundary_cannot_invalidate_session_identity() -> None:
    cache = StateAwareParserCache(mode="shadow")
    _trust_alice(cache)
    production_generation = cache.hand.generation

    # Shadow HandEpoch lives outside StateAwareParserCache and therefore has
    # no reset API here; advancing frames alone cannot touch session identity.
    cache.begin_frame(999)

    assert cache.hand.generation == production_generation
    assert cache.trusted_nick_for_seat(1) == "Alice"


@pytest.mark.parametrize("mode", ["off", "shadow", "gated"])
def test_off_shadow_and_gated_identity_validation_are_deterministic(mode: str) -> None:
    def replay() -> dict:
        cache = StateAwareParserCache(mode=mode)
        _trust_alice(cache)
        _step(cache, 3, _crop("Alice"), nick=None, ocr_calls=0)
        return cache.stats()["nick_identity_validator"]

    assert replay() == replay()

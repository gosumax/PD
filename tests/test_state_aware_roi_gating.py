from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.models.frame_record import FrameResult
from app.ocr.ocr_engine import OCRResult
from app.parsers.frame_parser import FrameParser
from app.parsers.state_aware_cache import (
    ROIChangeState,
    SeatHandState,
    StateAwareParserCache,
)
from app.roi.roi_registry import ROITemplate


def _text_crop(text: str, *, width: int = 180, height: int = 42) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(image, text, (4, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    return image


def _event(event_type: str, actor: str = "", *, hand_id: str = "h1", line_hash: str = "line") -> dict[str, Any]:
    return {
        "event_type": event_type,
        "nick_resolved": actor or None,
        "hand_id": hand_id,
        "line_hash": line_hash,
        "normalized_line": f"{actor} {event_type}".strip(),
        "parse_confidence": 0.9,
    }


def _resolved_roi(cache: StateAwareParserCache, key: str, entity: str, crop: np.ndarray, value: Any) -> None:
    cache.begin_frame(1)
    cache.evaluate_roi(key=key, entity=entity, crop=crop)
    cache.record_heavy_result(key=key, entity=entity, value=value, cacheable=True)


def test_stable_nick_reuses_resolved_roi_without_a_second_heavy_read() -> None:
    cache = StateAwareParserCache(mode="gated")
    crop = _text_crop("Alice")
    _resolved_roi(cache, "seat:1:nick", "nick", crop, "Alice")

    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=crop.copy())

    assert decision.state is ROIChangeState.UNCHANGED
    assert cache.should_skip_unchanged(key="seat:1:nick", decision=decision)
    assert cache.cached_result("seat:1:nick") == "Alice"


def test_unresolved_nick_is_retried_even_when_roi_is_unchanged() -> None:
    cache = StateAwareParserCache(mode="gated")
    crop = _text_crop("???")
    cache.begin_frame(1)
    cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=crop)
    cache.record_heavy_result(
        key="seat:1:nick",
        entity="nick",
        value=None,
        cacheable=False,
    )

    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=crop.copy())

    assert decision.state is ROIChangeState.UNCHANGED
    assert not cache.should_skip_unchanged(key="seat:1:nick", decision=decision)


def test_seat_occupant_change_invalidates_visual_reuse_and_updates_identity() -> None:
    cache = StateAwareParserCache(mode="gated")
    alice = _text_crop("Alice")
    bob = _text_crop("Bob")
    _resolved_roi(cache, "seat:1:nick", "nick", alice, "Alice")
    cache.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )

    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=bob)
    assert decision.state is ROIChangeState.CHANGED
    assert not cache.should_skip_unchanged(key="seat:1:nick", decision=decision)
    cache.record_heavy_result(key="seat:1:nick", entity="nick", value="Bob")
    cache.remember_seat(
        seat_no=1,
        nick="Bob",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    assert cache.session.seat_nicks[1] == "Bob"


def _terminal_parser(state: SeatHandState) -> tuple[FrameParser, np.ndarray, list[str]]:
    template = ROITemplate(
        {
            "room": "PokerDom",
            "layout_code": "test",
            "resolution_reference": {"width": 120, "height": 80},
            "seats": [
                {
                    "seat_no": 1,
                    "name": {"x": 2, "y": 2, "w": 40, "h": 12},
                    "stack_chips": {"x": 2, "y": 16, "w": 40, "h": 12},
                    "action_label": {"x": 2, "y": 30, "w": 40, "h": 12},
                    "bet_amount_bb": {"x": 2, "y": 44, "w": 40, "h": 12},
                    "cards_shown": {"x": 50, "y": 2, "w": 30, "h": 24},
                }
            ],
        }
    )
    parser = FrameParser(use_ocr_stub=True)
    parser.roi_template = template
    parser.state_aware = StateAwareParserCache(mode="gated")
    parser.state_aware.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    parser.state_aware.hand.boundary_trusted = True
    parser.state_aware.hand.seat(1).state = state
    calls: list[str] = []

    def fail_if_called(_crop: np.ndarray, *, mode: str = "default", entity: str = "unknown") -> OCRResult:
        calls.append(entity)
        return OCRResult(text="unexpected", confidence=1.0)

    parser._ocr_read = fail_if_called  # type: ignore[method-assign]
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[2:26, 50:80] = 255
    return parser, image, calls


def test_fold_disables_nick_stack_action_and_sizing_reads_without_losing_identity() -> None:
    parser, image, calls = _terminal_parser(SeatHandState.FOLDED)

    results = [parser._parse_single_seat(image, 1) for _ in range(5)]
    seat, label = results[-1]

    assert calls == []
    assert all(row_label == "folded_cache" for _, row_label in results)
    assert label == "folded_cache"
    assert seat.nick == "Alice"
    assert seat.stack_chips == 1000
    assert seat.in_hand is False
    assert parser.get_state_aware_stats()["fold_gating_avoided"] == {
        "action": 5,
        "nick": 5,
        "stack": 5,
    }


def test_next_unique_hand_boundary_reactivates_a_folded_seat() -> None:
    cache = StateAwareParserCache(mode="gated")
    cache.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    cache.observe_events([_event("new_hand", hand_id="h1", line_hash="start-h1")])
    cache.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    cache.observe_events([_event("folds", "Alice")])
    assert cache.terminal_state(1) is SeatHandState.FOLDED

    assert cache.observe_events([_event("new_hand", hand_id="h2", line_hash="start-h2")])
    assert cache.terminal_state(1) is None
    cache.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=950,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    assert cache.hand.seat(1).state is SeatHandState.ACTIVE


def test_reconstructed_history_does_not_retrigger_old_hand_boundaries() -> None:
    cache = StateAwareParserCache(mode="gated")
    history = [
        _event("new_hand", hand_id="h1", line_hash="start-h1"),
        _event("folds", "Alice", hand_id="h1", line_hash="fold-h1"),
        _event("new_hand", hand_id="h2", line_hash="start-h2"),
    ]

    assert cache.observe_events(history)
    assert cache.hand.generation == 1
    assert cache.hand.hand_id == "h2"
    assert not cache.observe_events(history)
    assert cache.hand.generation == 1

    extended = [*history, _event("new_hand", hand_id="h3", line_hash="start-h3")]
    assert cache.observe_events(extended)
    assert cache.hand.generation == 2
    assert cache.hand.hand_id == "h3"


def test_all_in_stops_polling_without_fabricating_showdown_card_visibility() -> None:
    parser, image, calls = _terminal_parser(SeatHandState.ALL_IN)

    seat, label = parser._parse_single_seat(image, 1)

    assert calls == []
    assert label == "all_in_cache"
    assert seat.in_hand is True
    # Brightness in cards_shown is not enough: the targeted asset matcher in
    # _parse_shown_cards is the only publisher of shown-card visibility.
    assert seat.cards_visible is not True
    assert parser.state_aware.hand.seat(1).state is SeatHandState.ALL_IN


def test_unchanged_stack_uses_cached_value() -> None:
    cache = StateAwareParserCache(mode="gated")
    crop = _text_crop("1000")
    _resolved_roi(cache, "seat:1:stack", "stack", crop, {"value": 1000})
    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:stack", entity="stack", crop=crop.copy())
    assert cache.should_skip_unchanged(key="seat:1:stack", decision=decision)


def test_changed_stack_requires_a_new_read() -> None:
    cache = StateAwareParserCache(mode="gated")
    _resolved_roi(cache, "seat:1:stack", "stack", _text_crop("1000"), {"value": 1000})
    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:stack", entity="stack", crop=_text_crop("850"))
    assert decision.state is ROIChangeState.CHANGED
    assert not cache.should_skip_unchanged(key="seat:1:stack", decision=decision)


def _table_parser() -> tuple[FrameParser, list[str]]:
    template = ROITemplate(
        {
            "resolution_reference": {"width": 160, "height": 80},
            "global": {
                "players_left": {"x": 0, "y": 0, "w": 40, "h": 20},
                "paid_places": {"x": 40, "y": 0, "w": 40, "h": 20},
                "tournament_name": {"x": 80, "y": 0, "w": 40, "h": 20},
                "buy_in": {"x": 120, "y": 0, "w": 40, "h": 20},
            },
        }
    )
    parser = FrameParser(use_ocr_stub=True)
    parser.roi_template = template
    parser.state_aware = StateAwareParserCache(mode="gated")
    calls: list[str] = []

    def crop(image: np.ndarray, roi: Any, anchor: str = "frame") -> np.ndarray:
        return image[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]

    def read(region: np.ndarray, *, mode: str = "default", entity: str = "unknown") -> OCRResult:
        calls.append(entity)
        if entity == "players_left":
            return OCRResult(text="99" if float(np.mean(region)) > 20 else "100", confidence=0.95)
        if entity == "paid_places":
            return OCRResult(text="10", confidence=0.95)
        if entity == "tournament_name":
            return OCRResult(text="Main Event", confidence=0.95)
        return OCRResult(text="$1", confidence=0.95)

    parser._crop_roi = crop  # type: ignore[method-assign]
    parser._ocr_read = read  # type: ignore[method-assign]
    return parser, calls


def test_unchanged_table_context_skips_all_resolved_heavy_reads() -> None:
    parser, calls = _table_parser()
    image = np.zeros((80, 160, 3), dtype=np.uint8)
    parser.state_aware.begin_frame(1)
    parser._parse_tournament_context(image, FrameResult())
    assert len(calls) == 4

    parser.state_aware.begin_frame(2)
    second = FrameResult()
    parser._parse_tournament_context(image.copy(), second)
    assert len(calls) == 4
    assert second.tournament_context.players_left == 100
    assert second.tournament_context.paid_places == 10


def test_changed_table_context_refreshes_only_the_changed_roi() -> None:
    parser, calls = _table_parser()
    image = np.zeros((80, 160, 3), dtype=np.uint8)
    parser.state_aware.begin_frame(1)
    parser._parse_tournament_context(image, FrameResult())

    changed = image.copy()
    changed[0:20, 0:40] = 255
    parser.state_aware.begin_frame(2)
    result = FrameResult()
    parser._parse_tournament_context(changed, result)

    assert calls.count("players_left") == 2
    assert calls.count("paid_places") == 1
    assert result.tournament_context.players_left == 99


def _chat_parser() -> tuple[FrameParser, list[str]]:
    parser = FrameParser(use_ocr_stub=True)
    parser.enable_chat_block_reconstruction = False
    parser.state_aware = StateAwareParserCache(mode="gated")
    calls: list[str] = []
    parser._resolve_chat_roi_runtime = lambda image: {  # type: ignore[method-assign]
        "available": True,
        "coordinates": {"x1": 0, "y1": 0, "x2": image.shape[1], "y2": image.shape[0]},
        "zone_name": "chat_feed",
        "warnings": [],
    }

    def read(region: np.ndarray, *, mode: str = "default", entity: str = "unknown") -> OCRResult:
        calls.append(entity)
        text = "Alice calls 100" if float(np.mean(region)) < 20 else "Alice folds"
        return OCRResult(text=text, confidence=0.95)

    parser._ocr_read = read  # type: ignore[method-assign]
    return parser, calls


def test_unchanged_chat_skips_ocr_and_reuses_snapshot() -> None:
    parser, calls = _chat_parser()
    image = np.zeros((60, 240, 3), dtype=np.uint8)
    parser._current_frame_index = 1
    parser.state_aware.begin_frame(1)
    parser._parse_chat_region(image, FrameResult())
    assert calls == ["chat"]

    parser._current_frame_index = 2
    parser.state_aware.begin_frame(2)
    result = FrameResult()
    parser._parse_chat_region(image.copy(), result)
    assert calls == ["chat"]
    assert result.table_context.chat_snapshot_reused is True


def test_unchanged_chat_retries_after_hand_semantic_cache_reset() -> None:
    parser, calls = _chat_parser()
    image = np.zeros((60, 240, 3), dtype=np.uint8)
    parser._current_frame_index = 1
    parser.state_aware.begin_frame(1)
    parser._parse_chat_region(image, FrameResult())

    parser._reset_nick_temporal_state()
    parser._current_frame_index = 2
    parser.state_aware.begin_frame(2)
    parser._parse_chat_region(image.copy(), FrameResult())

    assert calls == ["chat", "chat"]


def test_changed_chat_triggers_ocr() -> None:
    parser, calls = _chat_parser()
    first = np.zeros((60, 240, 3), dtype=np.uint8)
    parser._current_frame_index = 1
    parser.state_aware.begin_frame(1)
    parser._parse_chat_region(first, FrameResult())

    parser._current_frame_index = 2
    parser.state_aware.begin_frame(2)
    parser._parse_chat_region(np.full_like(first, 255), FrameResult())
    assert calls == ["chat", "chat"]


def test_compression_noise_is_classified_unchanged() -> None:
    cache = StateAwareParserCache(mode="gated")
    base = _text_crop("Alice calls")
    _resolved_roi(cache, "chat", "chat", base, "Alice calls")
    rng = np.random.default_rng(7)
    noise = rng.integers(-2, 3, size=base.shape, dtype=np.int16)
    compressed = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="chat", entity="chat", crop=compressed)
    assert decision.state is ROIChangeState.UNCHANGED


def test_real_text_change_is_never_classified_unchanged() -> None:
    cache = StateAwareParserCache(mode="gated")
    _resolved_roi(cache, "chat", "chat", _text_crop("Alice calls"), "Alice calls")
    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="chat", entity="chat", crop=_text_crop("Bob raises"))
    assert decision.state in {ROIChangeState.CHANGED, ROIChangeState.UNCERTAIN}


def test_cache_lifecycles_are_isolated_at_hand_boundary() -> None:
    cache = StateAwareParserCache(mode="gated")
    crop = _text_crop("Alice")
    _resolved_roi(cache, "seat:1:nick", "nick", crop, "Alice")
    cache.session.table_values["paid_places"] = 10
    cache.remember_seat(
        seat_no=1,
        nick="Alice",
        nick_confidence=0.9,
        stack_value=1000,
        stack_zone_name="stack_chips",
        seat_active=True,
    )
    old_generation = cache.hand.generation

    assert cache.observe_events([_event("new_hand", hand_id="h2", line_hash="start-h2")])
    assert cache.hand.generation == old_generation + 1
    assert cache.hand.seats == {}
    assert cache.session.seat_nicks[1] == "Alice"
    assert cache.session.table_values["paid_places"] == 10
    cache.begin_frame(2)
    decision = cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=crop.copy())
    assert cache.should_skip_unchanged(key="seat:1:nick", decision=decision)


def test_hand_boundary_invalidates_hand_scoped_roi_results_only() -> None:
    cache = StateAwareParserCache(mode="gated")
    nick_crop = _text_crop("Alice")
    action_crop = _text_crop("FOLD")
    pot_crop = _text_crop("100")
    _resolved_roi(cache, "seat:1:nick", "nick", nick_crop, "Alice")
    _resolved_roi(cache, "seat:1:action", "action", action_crop, "fold")
    _resolved_roi(cache, "table:pot", "pot", pot_crop, {"chips": 100})

    cache.observe_events([_event("new_hand", hand_id="h2", line_hash="start-h2")])
    cache.begin_frame(2)
    nick_decision = cache.evaluate_roi(key="seat:1:nick", entity="nick", crop=nick_crop.copy())
    action_decision = cache.evaluate_roi(
        key="seat:1:action", entity="action", crop=action_crop.copy()
    )
    pot_decision = cache.evaluate_roi(key="table:pot", entity="pot", crop=pot_crop.copy())

    assert cache.should_skip_unchanged(key="seat:1:nick", decision=nick_decision)
    assert not cache.should_skip_unchanged(key="seat:1:action", decision=action_decision)
    assert not cache.should_skip_unchanged(key="table:pot", decision=pot_decision)


def test_shadow_validation_counts_false_negative_and_false_positive() -> None:
    cache = StateAwareParserCache(mode="shadow")
    crop = _text_crop("same")
    _resolved_roi(cache, "chat", "chat", crop, "A")
    cache.begin_frame(2)
    cache.evaluate_roi(key="chat", entity="chat", crop=crop.copy())
    cache.record_heavy_result(key="chat", entity="chat", value="B")
    cache.begin_frame(3)
    cache.evaluate_roi(key="chat", entity="chat", crop=_text_crop("different"))
    cache.record_heavy_result(key="chat", entity="chat", value="B")
    detector = cache.stats()["change_detector"]
    assert detector["false_negatives"] == 1
    assert detector["false_positives"] == 1


def test_deterministic_replay_produces_identical_decisions_and_state() -> None:
    def replay() -> tuple[list[str], dict[str, Any]]:
        cache = StateAwareParserCache(mode="shadow")
        decisions: list[str] = []
        for index, crop in enumerate(
            [_text_crop("A"), _text_crop("A"), _text_crop("B"), _text_crop("B")],
            start=1,
        ):
            cache.begin_frame(index)
            decision = cache.evaluate_roi(key="seat:1:stack", entity="stack", crop=crop)
            decisions.append(decision.state.value)
            cache.record_heavy_result(key="seat:1:stack", entity="stack", value=index // 3)
        cache.remember_seat(
            seat_no=1,
            nick="Alice",
            nick_confidence=0.9,
            stack_value=1000,
            stack_zone_name="stack_chips",
            seat_active=True,
        )
        cache.observe_events([_event("folds", "Alice")])
        return decisions, cache.stats()

    assert replay() == replay()

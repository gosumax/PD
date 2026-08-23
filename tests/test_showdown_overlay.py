from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from app.models.frame_record import (
    FrameResult,
    SeatInfo,
    ShowdownOverlayObservation,
    TableContext,
)
from app.parsers.frame_parser import FrameParser
from app.ocr.ocr_engine import OCRResult
from app.poker.settlement_boundary import validate_settlement_events
from app.vision.cards import CardMatch, VisualCardState
from app.vision.showdown_overlay import (
    OverlayVisualFeatures,
    ShowdownOccurrenceTracker,
    ShowdownOverlayDetector,
    ShowdownOverlayState,
)


def _status(color: tuple[int, int, int] | None = None) -> np.ndarray:
    crop = np.full((42, 193, 3), 28, dtype=np.uint8)
    if color is not None:
        cv2.putText(crop, "SHOWDOWN", (7, 29), cv2.FONT_HERSHEY_SIMPLEX, .72, color, 2, cv2.LINE_AA)
    return crop


def _info(color: tuple[int, int, int] | None = None) -> np.ndarray:
    crop = np.full((47, 276, 3), 28, dtype=np.uint8)
    if color is not None:
        cv2.rectangle(crop, (8, 6), (268, 41), color, -1)
    return crop


def _observation(state: str = "SHOWING") -> ShowdownOverlayObservation:
    return ShowdownOverlayObservation(
        seat_no=2,
        player="player2",
        frame_index=100,
        state=state,
        normalized_status=state,
        occurrence_id="showdown:test",
        first_frame_index=100,
        last_frame_index=100,
    )


def test_normal_seat_has_no_showdown_event() -> None:
    detector = ShowdownOverlayDetector()
    features = detector.inspect(_status(), _info())
    reading = detector.interpret(features)
    assert features.active is False
    assert reading.state is ShowdownOverlayState.NONE


def test_showing_and_winner_are_visual_states_not_ocr_only() -> None:
    detector = ShowdownOverlayDetector()
    showing = detector.interpret(
        detector.inspect(_status((0, 255, 0)), _info()),
        status_context_supported=True,
    )
    winner = detector.interpret(
        detector.inspect(_status((0, 210, 255)), _info()),
        status_context_supported=True,
    )
    assert showing.state is ShowdownOverlayState.SHOWING
    assert showing.raw_status_ocr == ""
    assert winner.state is ShowdownOverlayState.WINNER
    assert winner.raw_status_ocr == ""


def test_lone_colored_action_label_is_not_a_showdown_overlay() -> None:
    detector = ShowdownOverlayDetector()
    candidate = detector.inspect(_status((0, 210, 255)), _info())
    reading = detector.interpret(candidate, raw_status_ocr="СБРАСЫВАЕТ")
    assert candidate.active is True
    assert reading.state is ShowdownOverlayState.NONE


def test_ambiguous_supported_overlay_uses_unknown_state() -> None:
    detector = ShowdownOverlayDetector()
    reading = detector.interpret(
        OverlayVisualFeatures(
            active=True,
            status_green_active=True,
            status_yellow_active=True,
            confidence=.8,
        ),
        status_context_supported=True,
    )
    assert reading.state is ShowdownOverlayState.UNKNOWN_SHOWDOWN_OVERLAY


def test_lower_info_bar_extracts_description_hand_class_and_auxiliary_equity() -> None:
    detector = ShowdownOverlayDetector()
    features = detector.inspect(_status(), _info((205, 205, 205)))
    reading = detector.interpret(
        features,
        raw_info_bar_ocr="Фулл-хаус, JJJAA, 99%",
        info_ocr_confidence=.88,
    )
    assert reading.state is ShowdownOverlayState.RESULT_OVERLAY
    assert reading.hand_class == "FULL_HOUSE"
    assert reading.displayed_hand_description == "Фулл-хаус, JJJAA"
    assert reading.equity_percent == 99
    assert reading.split_marker is False


def test_split_marker_is_visual_and_textual_without_fixed_percentage() -> None:
    detector = ShowdownOverlayDetector()
    features = detector.inspect(_status((0, 210, 255)), _info((0, 210, 255)))
    reading = detector.interpret(
        features,
        raw_info_bar_ocr="Фулл-хаус, AAAJJ, 50% делёж",
    )
    assert reading.state is ShowdownOverlayState.SPLIT_RESULT
    assert reading.equity_percent == 50
    assert reading.split_marker is True
    assert reading.winner_marker is True


def test_repeated_frames_share_one_occurrence_and_disappearance_releases_it() -> None:
    tracker = ShowdownOccurrenceTracker()
    first = tracker.observe(2, ShowdownOverlayState.SHOWING, 100)
    second = tracker.observe(2, ShowdownOverlayState.SHOWING, 101)
    assert first and second
    assert first["occurrence_id"] == second["occurrence_id"]
    assert first["is_new_occurrence"] is True
    assert second["is_new_occurrence"] is False
    assert second["stable_frames"] == 2
    assert tracker.observe(2, ShowdownOverlayState.NONE, 102) is None
    resumed = tracker.observe(2, ShowdownOverlayState.SHOWING, 110)
    assert resumed and resumed["occurrence_id"] != first["occurrence_id"]


class _SeatZones:
    def get_all_seat_zones(self, _seat_no):
        return {"name": object(), "stack_chips": object(), "action_bet": object()}


class _StateAware:
    def __init__(self):
        self.skips = []

    def mark_possible(self, _entity):
        pass

    def record_skip(self, entity, reason):
        self.skips.append((entity, reason))

    def cached_seat(self, _seat_no):
        return SimpleNamespace(nick=None)


def test_overlay_blocks_nick_stack_and_sizing_without_replacing_certified_stack() -> None:
    parser = FrameParser.__new__(FrameParser)
    parser.roi_template = _SeatZones()
    parser._showdown_overlay_current = {2: {"reading": object()}}
    parser._chat_state = {"known_nicks_map": {2: "player2"}}
    parser.enable_nick_temporal_cache = False
    parser.state_aware = _StateAware()
    seat, state = parser._parse_single_seat(np.zeros((1, 1, 3), np.uint8), 2)
    assert state == "showdown_overlay_occluded"
    assert seat.nick == "player2"
    assert seat.nick_raw is None
    assert seat.stack_chips is None
    assert seat.sizing_chips is None
    assert seat.stack_trusted is False
    assert seat.occluded_rois == ["nick", "stack", "sizing"]
    assert all(reason == "showdown_overlay_occluded" for _, reason in parser.state_aware.skips)


def test_showing_triggers_asset_card_read_but_only_matches_publish_cards() -> None:
    cards = iter((CardMatch("Ac", .91), CardMatch("Kd", .93)))
    parser = FrameParser.__new__(FrameParser)
    parser.roi_template = SimpleNamespace(
        get_all_seat_zones=lambda _seat_no: {"cards_shown": object()}
    )
    parser._crop_roi = lambda _image, _zone: np.full((60, 120, 3), 220, np.uint8)
    parser.visual_card_state = VisualCardState(lambda _crop: next(cards))
    observation = _observation()
    parser._showdown_overlay_current = {
        2: {
            "reading": SimpleNamespace(
                state=ShowdownOverlayState.SHOWING,
                showing_marker=True,
            ),
            "observation": observation,
        }
    }
    parser._current_frame_index = 100
    result = FrameResult(seats=[SeatInfo(seat_no=2, nick="player2")], showdown_overlays=[observation])
    parser._parse_shown_cards(np.zeros((1, 1, 3), np.uint8), result)
    assert observation.cards_read_triggered is True
    assert observation.cards_confirmed is True
    assert observation.cards == ["Ac", "Kd"]
    assert result.seats[0].cards_parsed == ["Ac", "Kd"]


def test_unconfirmed_card_assets_never_become_shown_cards() -> None:
    parser = FrameParser.__new__(FrameParser)
    parser.roi_template = SimpleNamespace(
        get_all_seat_zones=lambda _seat_no: {"cards_shown": object()}
    )
    parser._crop_roi = lambda _image, _zone: np.full((60, 120, 3), 220, np.uint8)
    parser.visual_card_state = VisualCardState(lambda _crop: None)
    observation = _observation()
    parser._showdown_overlay_current = {
        2: {
            "reading": SimpleNamespace(
                state=ShowdownOverlayState.SHOWING,
                showing_marker=True,
            ),
            "observation": observation,
        }
    }
    parser._current_frame_index = 100
    result = FrameResult(seats=[SeatInfo(seat_no=2)], showdown_overlays=[observation])
    parser._parse_shown_cards(np.zeros((1, 1, 3), np.uint8), result)
    assert observation.cards_read_triggered is True
    assert observation.cards_confirmed is False
    assert result.seats[0].cards_visible is not True
    assert result.shown_cards == []


def test_overlay_target_reads_fixed_card_roi_even_when_occlusion_omits_seat_row() -> None:
    cards = iter((CardMatch("Ac", .94), CardMatch("9c", .95)))
    parser = FrameParser.__new__(FrameParser)
    parser.roi_template = SimpleNamespace(
        get_all_seat_zones=lambda _seat_no: {"cards_shown": object()}
    )
    parser._crop_roi = lambda _image, _zone: np.full((60, 120, 3), 220, np.uint8)
    parser.visual_card_state = VisualCardState(lambda _crop: next(cards))
    observation = _observation()
    parser._showdown_overlay_current = {
        2: {
            "reading": SimpleNamespace(state=ShowdownOverlayState.SHOWING),
            "observation": observation,
        }
    }
    parser._chat_state = {"known_nicks_map": {2: "FullCanonicalPlayer"}}
    parser._current_frame_index = 100
    result = FrameResult(seats=[], showdown_overlays=[observation])

    parser._parse_shown_cards(np.zeros((1, 1, 3), np.uint8), result)

    assert observation.cards_read_triggered is True
    assert observation.cards_confirmed is True
    assert result.shown_cards[0].seat_no == 2
    assert result.shown_cards[0].player == "FullCanonicalPlayer"
    assert result.shown_cards[0].cards_parsed == ["Ac", "9c"]


def test_result_sweep_reads_other_survivor_when_only_one_overlay_row_exists() -> None:
    cards = iter((CardMatch("Ac", .94), CardMatch("9c", .95), CardMatch("As", .96), CardMatch("Jd", .93)))
    parser = FrameParser.__new__(FrameParser)
    parser.roi_template = SimpleNamespace(
        seats=[{"seat_no": 2}, {"seat_no": 5}],
        get_all_seat_zones=lambda _seat_no: {"cards_shown": object()},
    )
    parser._crop_roi = lambda _image, _zone: np.full((60, 120, 3), 220, np.uint8)
    parser.visual_card_state = VisualCardState(lambda _crop: next(cards))
    observation = _observation()
    observation.seat_no = 5
    parser._showdown_overlay_current = {
        5: {
            "reading": SimpleNamespace(state=ShowdownOverlayState.SHOWING),
            "observation": observation,
        }
    }
    parser._chat_state = {"known_nicks_map": {2: "filnv", 5: "aleshka314917"}}
    parser._current_frame_index = 100
    result = FrameResult(
        seats=[SeatInfo(seat_no=5, nick="aleshka314917")],
        showdown_overlays=[observation],
        table_context=TableContext(
            chat_events=[{
                # A repeated chat-window row must not discard physical card
                # evidence before epoch-aware enrichment can classify it.
                "event_type": "folds",
                "actor": "filnv",
            }, {
                "event_type": "collected_main_pot",
                "actor": "filnv",
                "amount": 100,
            }]
        ),
    )

    parser._parse_shown_cards(np.zeros((1, 1, 3), np.uint8), result)

    shown = {row.seat_no: row for row in result.shown_cards}
    assert shown[2].player == "filnv"
    assert shown[2].cards_parsed == ["Ac", "9c"]
    assert shown[2].trigger == "showdown_result_sweep"
    assert shown[5].cards_parsed == ["As", "Jd"]


def test_winner_visual_evidence_alone_cannot_create_or_mutate_ledger() -> None:
    hand = {
        "hand_id": "epoch-1",
        "visual_showdown_observations": [
            {**_observation("WINNER").model_dump(), "winner_marker": True}
        ],
    }
    result = validate_settlement_events(
        hand,
        retained=[],
        projected=[],
        primary_events=[],
        epoch_id="epoch-1",
    )
    assert result["events"] == []
    assert result["gross_authoritative_ledger"] == 0
    assert result["remaining_payout_balance"] == 0


def test_winner_visual_evidence_is_additive_settlement_support_only() -> None:
    visual = {**_observation("WINNER").model_dump(), "winner_marker": True}
    hand = {
        "hand_id": "epoch-1",
        "seat_map": {2: "player2"},
        "visual_showdown_observations": [visual],
    }
    payout = {
        "event_type": "collected_main_pot",
        "actor": "player2",
        "actor_seat": 2,
        "amount": 200,
        "street": "showdown",
        "source": {
            "event_index": 1,
            "source_frame_index": 110,
            "raw_line": "player2 collected 200",
            "occurrence_id": "chat:payout",
        },
    }
    projected = [{
        "actor": "player2",
        "street": "river",
        "total_street_contribution": 200,
        "source_frame_index": 90,
    }]
    result = validate_settlement_events(
        hand,
        retained=[payout],
        projected=projected,
        primary_events=projected,
        epoch_id="epoch-1",
    )
    assert result["settlement_projection"][0]["settlement_status"] == "APPLIED"
    assert result["settlement_projection"][0]["visual_winner_evidence"]
    assert result["gross_authoritative_ledger"] == 200
    assert result["remaining_payout_balance"] == 0


def test_99_percent_is_never_stack_and_clear_frame_reads_real_stack_change(tmp_path) -> None:
    paths = []
    for ordinal, displayed in enumerate(("10000", "99%", "9000")):
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[45:1035, 2:1388] = (18, 55, 48)
        cv2.rectangle(image, (979, 245), (1172, 320), (35, 35, 35), -1)
        cv2.putText(image, "player2", (990, 275), cv2.FONT_HERSHEY_SIMPLEX, .7, (230, 230, 230), 2)
        cv2.putText(image, displayed, (1000, 313), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 230, 230), 2)
        if ordinal == 1:
            cv2.rectangle(image, (900, 288), (1176, 332), (205, 205, 205), -1)
            cv2.putText(image, "99%", (1020, 320), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2)
        path = tmp_path / f"frame_{ordinal}.png"
        assert cv2.imwrite(str(path), image)
        paths.append(path)

    parser = FrameParser(
        manual_seat_roi_path="config/manual_roi_8max_1920x1080.json",
        enable_manual_seat_roi_override=True,
        use_ocr_stub=True,
    )
    stack_ocr_frames = []

    def fake_read(_crop, *, mode="default", entity="unknown"):
        if entity == "nick":
            return OCRResult("player2", .95, "player2")
        if entity == "stack":
            stack_ocr_frames.append(parser._current_frame_index)
            value = "10000" if parser._current_frame_index == 0 else "9000"
            return OCRResult(value, .95, value)
        if entity == "showdown_info_bar":
            return OCRResult("Result, 99%", .88, "Result, 99%")
        return OCRResult("", 0.0, "")

    parser._ocr_read = fake_read
    before = parser.parse(str(paths[0]), 0)
    covered = parser.parse(str(paths[1]), 1)
    after = parser.parse(str(paths[2]), 2)
    before_seat = next(row for row in before.seats if row.seat_no == 2)
    covered_seat = next(row for row in covered.seats if row.seat_no == 2)
    after_seat = next(row for row in after.seats if row.seat_no == 2)

    assert before_seat.stack_chips == 10000
    assert covered.showdown_overlays[0].equity_percent == 99
    assert covered_seat.stack_chips is None
    assert covered_seat.stack_state_reason == "showdown_overlay_occluded"
    assert covered_seat.nick_raw is None
    assert 1 not in stack_ocr_frames
    assert after.parser_meta.showdown_overlay_debug["released_seats"] == [2]
    assert after_seat.stack_chips == 9000
    assert after_seat.stack_trusted is True
    assert after_seat.nick_raw not in {"99%", "Result, 99%"}
    assert 2 in stack_ocr_frames

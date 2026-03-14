from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

import app.inference.table_anchors as table_anchors
from app.inference.table_anchors import extract_table_anchor_stream
from app.models.frame_record import FrameResult, SeatInfo


def _seat(seat_no: int, nick: str, *, sizing_chips: int | None = None) -> SeatInfo:
    return SeatInfo(
        seat_no=seat_no,
        nick=nick,
        seat_active=True,
        in_hand=True,
        cards_visible=True,
        sizing_chips=sizing_chips,
    )


class _FakeOCRRow:
    def __init__(self, text: str, confidence: float = 0.9) -> None:
        self.text = text
        self.confidence = confidence


class _FakeOCR:
    def __init__(self, use_stub: bool = False) -> None:
        self.use_stub = use_stub

    def is_available(self) -> bool:
        return True

    def read_text(self, crop: Any, mode: str = "text") -> _FakeOCRRow:
        if str(mode) == "numeric":
            return _FakeOCRRow("100", 0.91)
        return _FakeOCRRow("bb", 0.84)


class _UnavailableOCR:
    def __init__(self, use_stub: bool = False) -> None:
        self.use_stub = use_stub

    def is_available(self) -> bool:
        return False

    def read_text(self, crop: Any, mode: str = "text") -> _FakeOCRRow:
        return _FakeOCRRow("", 0.0)


class _InconclusiveOCR:
    def __init__(self, use_stub: bool = False) -> None:
        self.use_stub = use_stub

    def is_available(self) -> bool:
        return True

    def read_text(self, crop: Any, mode: str = "text") -> _FakeOCRRow:
        if str(mode) == "numeric":
            return _FakeOCRRow("", 0.0)
        return _FakeOCRRow("", 0.0)


def _fake_runtime_with_required_minimum() -> Dict[str, Any]:
    shared_bet_rect = [10, 10, 40, 30]
    return {
        "source_path": "test://inference_roi",
        "loaded": True,
        "has_required_minimum": True,
        "schema_errors": [],
        "missing_required": [],
        "global": {
            "pot_main_value": [5, 5, 30, 20],
            "street_indicator_area": [30, 5, 80, 20],
        },
        "seats": {
            1: {
                "seat_bet_amount_roi": shared_bet_rect,
                "seat_sb_marker_roi": [45, 10, 60, 22],
                "seat_bb_marker_roi": [60, 10, 78, 22],
                "seat_action_highlight_roi": [10, 35, 35, 50],
                "seat_cards_presence_roi": [10, 55, 35, 70],
            },
            2: {
                "seat_bet_amount_roi": shared_bet_rect,
                "seat_sb_marker_roi": [85, 10, 100, 22],
                "seat_bb_marker_roi": [100, 10, 118, 22],
                "seat_action_highlight_roi": [75, 35, 100, 50],
                "seat_cards_presence_roi": [75, 55, 100, 70],
            },
        },
    }


def test_table_anchor_extraction_uses_chat_fallback_for_blinds_and_action(tmp_path: Path) -> None:
    bad_cfg_path = tmp_path / "bad.json"
    bad_cfg_path.write_text("{}", encoding="utf-8")

    frame = FrameResult()
    frame.parser_meta.frame_index = 10
    frame.stage.stage_code = "preflop"
    frame.table_context.pot_chips = 250
    frame.table_context.chat_events = [
        {"event_type": "posts_small_blind", "nick_resolved": "A", "amount": 50},
        {"event_type": "posts_big_blind", "nick_resolved": "B", "amount": 100},
        {"event_type": "calls", "nick_resolved": "C", "amount": 100},
    ]
    frame.seats = [
        _seat(1, "A", sizing_chips=50),
        _seat(2, "B", sizing_chips=100),
        _seat(3, "C", sizing_chips=100),
    ]

    result = extract_table_anchor_stream([frame], inference_roi_path=str(bad_cfg_path))
    snapshot = dict(result["by_merge_frame_pos"][0] or {})

    assert int(snapshot.get("sb_seat") or 0) == 1
    assert int(snapshot.get("bb_seat") or 0) == 2
    assert int(snapshot.get("action_highlight_seat") or 0) == 3
    assert int(snapshot.get("current_pot") or 0) == 250
    assert any(str(issue).startswith("missing_anchor_config:") for issue in list(snapshot.get("issues") or []))


def test_table_anchor_extraction_can_infer_blinds_from_bet_amount_pattern(tmp_path: Path) -> None:
    bad_cfg_path = tmp_path / "bad.json"
    bad_cfg_path.write_text("{}", encoding="utf-8")

    frame = FrameResult()
    frame.parser_meta.frame_index = 11
    frame.stage.stage_code = "preflop"
    frame.table_context.chat_events = []
    frame.seats = [
        _seat(3, "C", sizing_chips=100),
        _seat(4, "D", sizing_chips=200),
        _seat(5, "E", sizing_chips=0),
    ]

    result = extract_table_anchor_stream([frame], inference_roi_path=str(bad_cfg_path))
    snapshot = dict(result["by_merge_frame_pos"][0] or {})
    issues = set(str(v) for v in list(snapshot.get("issues") or []))

    assert int(snapshot.get("bb_seat") or 0) == 4
    assert int(snapshot.get("sb_seat") or 0) == 3
    assert "bb_seat_inferred_from_bet_amount" in issues
    assert "sb_seat_inferred_from_bet_amount" in issues


def test_table_anchor_timing_and_skip_structure_exposed_when_direct_signal_sufficient(tmp_path: Path) -> None:
    bad_cfg_path = tmp_path / "bad.json"
    bad_cfg_path.write_text("{}", encoding="utf-8")

    frame = FrameResult()
    frame.parser_meta.frame_index = 21
    frame.stage.stage_code = "preflop"
    frame.table_context.pot_chips = 250
    frame.table_context.chat_events = [
        {"event_type": "posts_small_blind", "nick_resolved": "A", "amount": 50},
        {"event_type": "posts_big_blind", "nick_resolved": "B", "amount": 100},
        {"event_type": "calls", "nick_resolved": "C", "amount": 100},
    ]
    frame.seats = [
        _seat(1, "A", sizing_chips=50),
        _seat(2, "B", sizing_chips=100),
        _seat(3, "C", sizing_chips=100),
    ]

    result = extract_table_anchor_stream([frame], inference_roi_path=str(bad_cfg_path))
    snapshot = dict(result["by_merge_frame_pos"][0] or {})
    timing = dict(result.get("timing") or {})
    counters = dict(timing.get("counters") or {})
    summary = dict(result.get("summary") or {})
    skip_counter = dict(summary.get("skip_reason_counter") or {})

    assert isinstance(timing.get("stages_sec"), dict)
    assert isinstance(timing.get("per_frame_heavy_summary"), list)
    assert int(timing.get("per_frame_total_count") or 0) == 1
    assert int(summary.get("frames_with_expensive_rescue") or 0) == 0
    assert "table_anchor_not_needed" in set(snapshot.get("skip_reasons") or [])
    assert "direct_signal_sufficient" in set(snapshot.get("skip_reasons") or [])
    assert int(skip_counter.get("table_anchor_not_needed", 0) or 0) >= 1
    assert int(counters.get("image_load_calls", 0) or 0) == 0
    rescue_outcome_counts = dict(timing.get("rescue_outcome_counts") or {})
    assert int(rescue_outcome_counts.get("rescue_skipped_not_actionable", 0) or 0) >= 1


def test_table_anchor_cache_reuses_snapshot_and_avoids_redundant_ocr(monkeypatch: Any) -> None:
    monkeypatch.setattr(table_anchors, "OCREngine", _FakeOCR)
    monkeypatch.setattr(table_anchors, "load_inference_roi_runtime_config", lambda _path=None: _fake_runtime_with_required_minimum())
    monkeypatch.setattr(table_anchors, "_read_image_bgr", lambda _path: np.ones((120, 160, 3), dtype=np.uint8) * 200)

    frame_a = FrameResult()
    frame_a.parser_meta.frame_index = 30
    frame_a.parser_meta.image_path = "synthetic://same-frame.png"
    frame_a.stage.stage_code = "preflop"
    frame_a.table_context.chat_events = []
    frame_a.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True),
    ]

    frame_b = FrameResult()
    frame_b.parser_meta.frame_index = 31
    frame_b.parser_meta.image_path = "synthetic://same-frame.png"
    frame_b.stage.stage_code = "preflop"
    frame_b.table_context.chat_events = []
    frame_b.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True),
    ]

    result = extract_table_anchor_stream([frame_a, frame_b], inference_roi_path=None)
    timing = dict(result.get("timing") or {})
    counters = dict(timing.get("counters") or {})
    gating_counts = dict(timing.get("gating_reason_counts") or {})
    second_snapshot = dict(result["by_merge_frame_pos"][1] or {})

    assert int(counters.get("frames_reused_cached_snapshot", 0) or 0) >= 1
    assert int(gating_counts.get("anchor_already_cached", 0) or 0) >= 1
    assert "anchor_already_cached" in set(second_snapshot.get("skip_reasons") or [])
    assert int(counters.get("ocr_numeric_calls", 0) or 0) > 0


def test_table_anchor_prereq_missing_skips_heavy_rescue(monkeypatch: Any) -> None:
    monkeypatch.setattr(table_anchors, "OCREngine", _UnavailableOCR)
    monkeypatch.setattr(table_anchors, "load_inference_roi_runtime_config", lambda _path=None: _fake_runtime_with_required_minimum())
    monkeypatch.setattr(table_anchors, "_read_image_bgr", lambda _path: np.ones((120, 160, 3), dtype=np.uint8) * 200)

    frame = FrameResult()
    frame.parser_meta.frame_index = 50
    frame.parser_meta.image_path = "synthetic://prereq-missing.png"
    frame.stage.stage_code = "flop"
    frame.table_context.pot_chips = 300
    frame.table_context.chat_events = []
    frame.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True, cards_visible=False),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True, cards_visible=False),
    ]

    result = extract_table_anchor_stream([frame], inference_roi_path=None)
    snapshot = dict(result["by_merge_frame_pos"][0] or {})
    timing = dict(result.get("timing") or {})
    summary = dict(result.get("summary") or {})
    outcomes = dict(timing.get("rescue_outcome_counts") or {})

    assert int(summary.get("frames_with_expensive_rescue") or 0) == 0
    assert "no_bb_anchor_possible_skip" in set(snapshot.get("skip_reasons") or [])
    assert "table_anchor_prereq_missing_skip" in set(snapshot.get("skip_reasons") or [])
    assert str((snapshot.get("gating") or {}).get("rescue_outcome") or "") == "rescue_skipped_prereq_missing"
    assert int(outcomes.get("rescue_skipped_prereq_missing", 0) or 0) >= 1


def test_table_anchor_repeated_inconclusive_signature_uses_cached_no_benefit_skip(monkeypatch: Any) -> None:
    monkeypatch.setattr(table_anchors, "OCREngine", _InconclusiveOCR)
    monkeypatch.setattr(table_anchors, "load_inference_roi_runtime_config", lambda _path=None: _fake_runtime_with_required_minimum())
    monkeypatch.setattr(table_anchors, "_read_image_bgr", lambda _path: np.ones((120, 160, 3), dtype=np.uint8) * 200)

    frame_a = FrameResult()
    frame_a.parser_meta.frame_index = 60
    frame_a.parser_meta.image_path = "synthetic://signature-a.png"
    frame_a.stage.stage_code = "flop"
    frame_a.table_context.pot_chips = 400
    frame_a.table_context.chat_events = []
    frame_a.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True, cards_visible=False),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True, cards_visible=False),
    ]

    frame_b = FrameResult()
    frame_b.parser_meta.frame_index = 61
    frame_b.parser_meta.image_path = "synthetic://signature-b.png"
    frame_b.stage.stage_code = "flop"
    frame_b.table_context.pot_chips = 400
    frame_b.table_context.chat_events = []
    frame_b.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True, cards_visible=False),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True, cards_visible=False),
    ]

    result = extract_table_anchor_stream([frame_a, frame_b], inference_roi_path=None)
    timing = dict(result.get("timing") or {})
    counters = dict(timing.get("counters") or {})
    gating_counts = dict(timing.get("gating_reason_counts") or {})
    outcomes = dict(timing.get("rescue_outcome_counts") or {})
    second_snapshot = dict(result["by_merge_frame_pos"][1] or {})

    assert int(counters.get("frames_expensive_pass_ran", 0) or 0) == 1
    assert int(counters.get("frames_skipped_expensive_pass", 0) or 0) >= 1
    assert int(gating_counts.get("cached_no_benefit_skip", 0) or 0) >= 1
    assert "cached_no_benefit_skip" in set(second_snapshot.get("skip_reasons") or [])
    assert int(outcomes.get("rescue_attempted_inconclusive", 0) or 0) >= 1
    assert int(outcomes.get("rescue_skipped_cached_no_benefit", 0) or 0) >= 1


def test_table_anchor_targeted_local_rescue_avoids_full_bet_scan(monkeypatch: Any) -> None:
    monkeypatch.setattr(table_anchors, "OCREngine", _FakeOCR)
    monkeypatch.setattr(table_anchors, "load_inference_roi_runtime_config", lambda _path=None: _fake_runtime_with_required_minimum())
    monkeypatch.setattr(table_anchors, "_read_image_bgr", lambda _path: np.ones((120, 160, 3), dtype=np.uint8) * 200)

    frame = FrameResult()
    frame.parser_meta.frame_index = 70
    frame.parser_meta.image_path = "synthetic://targeted-local-rescue.png"
    frame.stage.stage_code = "preflop"
    frame.table_context.pot_chips = 200
    frame.table_context.chat_events = [
        {"event_type": "posts_small_blind", "nick_resolved": "A", "amount": 50},
        {"event_type": "posts_big_blind", "nick_resolved": "B"},
    ]
    frame.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True, cards_visible=True, sizing_chips=50),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True, cards_visible=True),
    ]

    result = extract_table_anchor_stream([frame], inference_roi_path=None)
    timing = dict(result.get("timing") or {})
    counters = dict(timing.get("counters") or {})
    outcomes = dict(timing.get("rescue_outcome_counts") or {})
    heavy_rows = list(timing.get("per_frame_heavy_summary") or [])

    assert len(heavy_rows) == 1
    rescue_plan = dict(heavy_rows[0].get("rescue_plan") or {})
    assert rescue_plan.get("full_bet_scan") is False
    assert list(rescue_plan.get("target_bet_seats") or []) == [2]
    assert int(counters.get("ocr_numeric_calls", 0) or 0) == 1
    assert int(outcomes.get("rescue_succeeded", 0) or 0) >= 1

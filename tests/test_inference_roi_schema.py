from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.roi.inference_roi_schema import (
    REQUIRED_GLOBAL_ZONES,
    REQUIRED_SEAT_ZONES,
    build_inference_roi_template,
    validate_inference_roi_payload,
)


def test_build_inference_roi_template_contains_all_required_keys() -> None:
    payload = build_inference_roi_template()

    assert payload["resolution"]["width"] == 1920
    assert payload["resolution"]["height"] == 1080
    assert set(REQUIRED_GLOBAL_ZONES).issubset(set(payload["global"].keys()))
    assert len(payload["seats"]) == 8
    for seat_no in range(1, 9):
        seat = payload["seats"][f"seat{seat_no}"]
        assert set(REQUIRED_SEAT_ZONES).issubset(set(seat.keys()))


def test_validate_inference_roi_payload_accepts_template_shape() -> None:
    payload = build_inference_roi_template()

    errors = validate_inference_roi_payload(payload)

    assert errors == []


def test_validate_inference_roi_payload_enforces_filled_minimum_when_requested() -> None:
    payload = build_inference_roi_template()
    payload["global"]["pot_main_value"] = [700, 300, 850, 360]
    payload["global"]["street_indicator_area"] = [900, 80, 1040, 120]
    for seat_no in range(1, 9):
        seat = payload["seats"][f"seat{seat_no}"]
        seat["seat_bet_amount_roi"] = [500, 500, 560, 530]
        seat["seat_sb_marker_roi"] = [480, 480, 495, 495]
        seat["seat_bb_marker_roi"] = [565, 480, 580, 495]

    errors = validate_inference_roi_payload(payload, require_filled_minimum=True)

    assert errors == []

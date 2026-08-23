from __future__ import annotations

import json

from app.roi.manual_table_roi import (
    OPTIONAL_SEAT_FIELDS,
    extract_seat_zone_rois,
    load_manual_table_roi,
    save_manual_table_roi,
    validate_action_bet_rois,
)
from app.roi.manual_seat_roi import load_manual_seat_roi
from scripts.manual_roi_editor import build_targets


def _seats(action_bet=True):
    return {
        seat: {
            "nick": (10 + seat, 20, 110 + seat, 40),
            "stack": (10 + seat, 41, 110 + seat, 61),
            "shown_cards": (20 + seat, 70, 80 + seat, 120),
            "action_label": None,
            "bet_amount_bb": None,
            "action_bet": (100 * seat, 200, 100 * seat + 80, 240) if action_bet else None,
        }
        for seat in range(1, 9)
    }


def test_all_eight_action_bet_fields_round_trip_and_preserve_existing(tmp_path) -> None:
    path = tmp_path / "manual.json"
    seats = _seats()
    save_manual_table_roi(path, seats=seats, chat={"chat_log": (1, 2, 30, 40)}, global_rois={"board_flop": (500, 400, 800, 500)})
    raw = json.loads(path.read_text(encoding="utf-8"))
    loaded = load_manual_table_roi(path)
    zones = extract_seat_zone_rois(loaded)

    assert "action_bet" in OPTIONAL_SEAT_FIELDS
    for seat in range(1, 9):
        assert raw["seats"][f"seat{seat}"]["action_bet"] == list(seats[seat]["action_bet"])
        assert zones[seat]["action_bet"] == seats[seat]["action_bet"]
        assert zones[seat]["cards_shown"] == seats[seat]["shown_cards"]
        assert loaded["seats"][seat]["nick"] == seats[seat]["nick"]
        assert loaded["seats"][seat]["stack"] == seats[seat]["stack"]
        assert loaded["seats"][seat]["shown_cards"] == seats[seat]["shown_cards"]
    assert loaded["global"]["board_flop"] == (500, 400, 800, 500)
    assert load_manual_seat_roi(path)[1]["cards_shown"] == seats[1]["shown_cards"]


def test_old_config_without_action_bet_remains_compatible(tmp_path) -> None:
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"seats": {"seat1": {"nick": [1, 2, 20, 10], "stack": [1, 11, 20, 19]}}}), encoding="utf-8")
    loaded = load_manual_table_roi(path)
    assert loaded["seats"][1]["nick"] == (1, 2, 20, 10)
    assert loaded["seats"][1]["action_bet"] is None


def test_tab_target_order_contains_consecutive_action_bet_seats() -> None:
    ids = [target.id for target in build_targets()]
    start = ids.index("seat1.action_bet")
    assert ids[start : start + 8] == [f"seat{seat}.action_bet" for seat in range(1, 9)]


def test_action_bet_validation_checks_presence_size_and_bounds() -> None:
    data = {"seats": _seats()}
    data["seats"][2]["action_bet"] = None
    data["seats"][3]["action_bet"] = (1900, 1000, 1950, 1100)
    report = validate_action_bet_rois(data)
    assert report["seat1.action_bet"]["valid"] is True
    assert report["seat2.action_bet"]["valid"] is False
    assert report["seat3.action_bet"]["valid"] is False

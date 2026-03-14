from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.roi.inference_roi_runtime import load_inference_roi_runtime_config
from app.roi.inference_roi_schema import build_inference_roi_template


def _fill_required(payload: dict) -> dict:
    payload["global"]["pot_main_value"] = [680, 300, 840, 360]
    payload["global"]["street_indicator_area"] = [880, 70, 1040, 120]
    for seat_no in range(1, 9):
        seat = payload["seats"][f"seat{seat_no}"]
        seat["seat_bet_amount_roi"] = [500, 500, 560, 530]
        seat["seat_sb_marker_roi"] = [480, 480, 495, 495]
        seat["seat_bb_marker_roi"] = [565, 480, 580, 495]
    return payload


def test_runtime_loader_reports_required_zone_gaps_for_invalid_payload(tmp_path: Path) -> None:
    bad_cfg_path = tmp_path / "bad.json"
    bad_cfg_path.write_text("{}", encoding="utf-8")
    cfg = load_inference_roi_runtime_config(path=str(bad_cfg_path))

    assert cfg["loaded"] is True
    assert cfg["has_required_minimum"] is False
    assert "resolution_missing" in set(cfg["schema_errors"])
    assert any(str(row).startswith("required_global_not_filled:") for row in list(cfg["missing_required"]))


def test_runtime_loader_accepts_filled_payload_with_seat_alias_keys(tmp_path: Path) -> None:
    payload = _fill_required(build_inference_roi_template())
    payload["seats"] = {f"seat_{seat_no}": payload["seats"][f"seat{seat_no}"] for seat_no in range(1, 9)}
    cfg_path = tmp_path / "manual_inference_roi_alias.json"
    cfg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cfg = load_inference_roi_runtime_config(path=str(cfg_path))

    assert cfg["loaded"] is True
    assert cfg["has_required_minimum"] is True
    assert cfg["schema_errors"] == []
    assert cfg["missing_required"] == []
    assert cfg["global"]["pot_main_value"] == (680, 300, 840, 360)
    assert cfg["seats"][1]["seat_bet_amount_roi"] == (500, 500, 560, 530)

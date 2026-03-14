"""Runtime loader/normalizer for inference ROI configuration.

This module keeps step-2 schema checks but exposes a runtime-friendly payload:
- config source path discovery
- schema and minimum-required diagnostics
- normalized global/per-seat rectangles
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import json
import os

from app.roi.inference_roi_schema import (
    ALL_GLOBAL_ZONES,
    ALL_SEAT_ZONES,
    REQUIRED_GLOBAL_ZONES,
    REQUIRED_SEAT_ZONES,
    SUPPORTED_SEATS,
    validate_inference_roi_payload,
)


Rect = Tuple[int, int, int, int]

DEFAULT_FILLED_INFERENCE_ROI_PATH = Path("config/manual_inference_roi_8max_1920x1080.json")
DEFAULT_TEMPLATE_INFERENCE_ROI_PATH = Path("config/manual_inference_roi_8max_1920x1080.template.json")
ENV_MANUAL_INFERENCE_ROI_PATH = "MANUAL_INFERENCE_ROI_PATH"


def _seat_key(seat_no: int) -> str:
    return f"seat{int(seat_no)}"


def _seat_keys(seat_no: int) -> Tuple[str, str]:
    seat = int(seat_no)
    return f"seat{seat}", f"seat_{seat}"


def _normalize_rect(value: Any) -> Optional[Rect]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(v) for v in value]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 <= x1 or y2 <= y1:
        return None
    return int(x1), int(y1), int(x2), int(y2)


def _discover_runtime_path(explicit_path: Optional[str]) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = str(os.getenv(ENV_MANUAL_INFERENCE_ROI_PATH, "") or "").strip()
    if env_path:
        candidates.append(Path(env_path))

    candidates.append(DEFAULT_FILLED_INFERENCE_ROI_PATH)
    candidates.append(DEFAULT_TEMPLATE_INFERENCE_ROI_PATH)

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate
    return None


def _missing_required(errors: Iterable[str]) -> List[str]:
    out: List[str] = []
    for err in errors:
        row = str(err or "").strip()
        if not row:
            continue
        if row.startswith("required_global_not_filled:") or row.startswith("required_seat_not_filled:"):
            out.append(row)
    return out


def load_inference_roi_runtime_config(
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load inference ROI config with runtime diagnostics.

    Returns a dictionary with keys:
    - loaded: bool
    - source_path: str|None
    - schema_errors: List[str]
    - missing_required: List[str]
    - has_required_minimum: bool
    - global: Dict[str, Rect|None]
    - seats: Dict[int, Dict[str, Rect|None]]
    - payload: raw JSON payload or {}
    """

    source_path = _discover_runtime_path(path)
    if source_path is None:
        return {
            "loaded": False,
            "source_path": None,
            "schema_errors": ["inference_roi_config_not_found"],
            "missing_required": [f"required_global_not_filled:{name}" for name in REQUIRED_GLOBAL_ZONES]
            + [f"required_seat_not_filled:{_seat_key(seat_no)}:{zone}" for seat_no in range(1, SUPPORTED_SEATS + 1) for zone in REQUIRED_SEAT_ZONES],
            "has_required_minimum": False,
            "global": {name: None for name in ALL_GLOBAL_ZONES},
            "seats": {seat_no: {name: None for name in ALL_SEAT_ZONES} for seat_no in range(1, SUPPORTED_SEATS + 1)},
            "payload": {},
        }

    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "loaded": False,
            "source_path": str(source_path),
            "schema_errors": [f"inference_roi_config_load_error:{exc.__class__.__name__}"],
            "missing_required": [],
            "has_required_minimum": False,
            "global": {name: None for name in ALL_GLOBAL_ZONES},
            "seats": {seat_no: {name: None for name in ALL_SEAT_ZONES} for seat_no in range(1, SUPPORTED_SEATS + 1)},
            "payload": {},
        }

    schema_errors = validate_inference_roi_payload(payload, require_filled_minimum=False)
    minimum_errors = validate_inference_roi_payload(payload, require_filled_minimum=True)
    missing_required = _missing_required(minimum_errors)

    global_raw = payload.get("global") if isinstance(payload, dict) else {}
    seat_raw = payload.get("seats") if isinstance(payload, dict) else {}
    if not isinstance(global_raw, dict):
        global_raw = {}
    if not isinstance(seat_raw, dict):
        seat_raw = {}

    global_map: Dict[str, Optional[Rect]] = {}
    for zone_name in ALL_GLOBAL_ZONES:
        global_map[zone_name] = _normalize_rect(global_raw.get(zone_name))

    seats_map: Dict[int, Dict[str, Optional[Rect]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        seat_key, seat_alias = _seat_keys(seat_no)
        slot = seat_raw.get(seat_key)
        if not isinstance(slot, dict):
            slot = seat_raw.get(seat_alias)
        if not isinstance(slot, dict):
            slot = {}
        out_slot: Dict[str, Optional[Rect]] = {}
        for zone_name in ALL_SEAT_ZONES:
            out_slot[zone_name] = _normalize_rect(slot.get(zone_name))
        seats_map[seat_no] = out_slot

    return {
        "loaded": True,
        "source_path": str(source_path),
        "schema_errors": list(schema_errors),
        "missing_required": list(missing_required),
        "has_required_minimum": len(missing_required) == 0 and len(schema_errors) == 0,
        "global": global_map,
        "seats": seats_map,
        "payload": payload if isinstance(payload, dict) else {},
    }

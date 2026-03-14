"""Schema helpers for step-2 inference ROI design (no pipeline integration)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

SUPPORTED_SEATS = 8
SUPPORTED_RESOLUTION = (1920, 1080)

# Step-2 mandatory first-wave zones from TZ.
REQUIRED_GLOBAL_ZONES: Tuple[str, ...] = (
    "pot_main_value",
    "street_indicator_area",
)
REQUIRED_SEAT_ZONES: Tuple[str, ...] = (
    "seat_bet_amount_roi",
    "seat_sb_marker_roi",
    "seat_bb_marker_roi",
)

# Step-2 optional/conditional zones from TZ.
OPTIONAL_GLOBAL_ZONES: Tuple[str, ...] = (
    "hand_start_anchor_area",
    "blind_value_area",
    "button_marker_roi",
)
OPTIONAL_SEAT_ZONES: Tuple[str, ...] = (
    "seat_action_highlight_roi",
    "seat_cards_presence_roi",
    "seat_stack_roi",
    "seat_dealer_button_roi",
    "seat_all_in_marker_roi",
    "seat_fold_visual_state_roi",
)

ALL_GLOBAL_ZONES: Tuple[str, ...] = REQUIRED_GLOBAL_ZONES + OPTIONAL_GLOBAL_ZONES
ALL_SEAT_ZONES: Tuple[str, ...] = REQUIRED_SEAT_ZONES + OPTIONAL_SEAT_ZONES

Rect = Tuple[int, int, int, int]


def _seat_key(seat_no: int) -> str:
    return f"seat{int(seat_no)}"


def _seat_key_aliases(seat_no: int) -> Tuple[str, str]:
    seat = int(seat_no)
    return f"seat{seat}", f"seat_{seat}"


def _normalize_rect(rect: Sequence[int]) -> Optional[Rect]:
    if len(rect) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(v) for v in rect]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def build_inference_roi_template(
    *,
    resolution: Tuple[int, int] = SUPPORTED_RESOLUTION,
    seats: int = SUPPORTED_SEATS,
) -> Dict[str, Any]:
    """Build empty manual-markup template for inference ROI zones."""

    w, h = int(resolution[0]), int(resolution[1])
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "spec": "logic_fallback_inference_step2",
        "table_size": f"{int(seats)}max",
        "resolution": {"width": w, "height": h},
        "required_minimum": {
            "global": list(REQUIRED_GLOBAL_ZONES),
            "per_seat": list(REQUIRED_SEAT_ZONES),
        },
        "global": {name: None for name in ALL_GLOBAL_ZONES},
        "seats": {
            _seat_key(seat_no): {name: None for name in ALL_SEAT_ZONES}
            for seat_no in range(1, int(seats) + 1)
        },
    }
    return payload


def validate_inference_roi_payload(
    payload: Dict[str, Any],
    *,
    require_filled_minimum: bool = False,
) -> List[str]:
    """Validate inference ROI schema shape and optional required-zone completeness."""

    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["payload_must_be_object"]

    resolution = payload.get("resolution")
    if not isinstance(resolution, dict):
        errors.append("resolution_missing")
    else:
        width = int(resolution.get("width") or 0)
        height = int(resolution.get("height") or 0)
        if width <= 0 or height <= 0:
            errors.append("resolution_invalid")

    global_map = payload.get("global")
    if not isinstance(global_map, dict):
        errors.append("global_section_missing")
        global_map = {}

    seats_map = payload.get("seats")
    if not isinstance(seats_map, dict):
        errors.append("seats_section_missing")
        seats_map = {}

    for zone in ALL_GLOBAL_ZONES:
        if zone not in global_map:
            errors.append(f"global_zone_missing:{zone}")

    for seat_no in range(1, SUPPORTED_SEATS + 1):
        key, key_alias = _seat_key_aliases(seat_no)
        seat_data = seats_map.get(key)
        if not isinstance(seat_data, dict):
            seat_data = seats_map.get(key_alias)
        if not isinstance(seat_data, dict):
            errors.append(f"seat_missing:{key}")
            continue
        for zone in ALL_SEAT_ZONES:
            if zone not in seat_data:
                errors.append(f"seat_zone_missing:{key}:{zone}")

    def _check_rect(raw_value: Any, tag: str) -> None:
        if raw_value is None:
            return
        if not isinstance(raw_value, list):
            errors.append(f"rect_format_invalid:{tag}")
            return
        rect = _normalize_rect(raw_value)
        if rect is None:
            errors.append(f"rect_value_invalid:{tag}")

    for zone in ALL_GLOBAL_ZONES:
        if zone in global_map:
            _check_rect(global_map.get(zone), f"global:{zone}")

    for seat_no in range(1, SUPPORTED_SEATS + 1):
        key, key_alias = _seat_key_aliases(seat_no)
        seat_data = seats_map.get(key)
        if not isinstance(seat_data, dict):
            seat_data = seats_map.get(key_alias)
        if not isinstance(seat_data, dict):
            continue
        for zone in ALL_SEAT_ZONES:
            if zone in seat_data:
                _check_rect(seat_data.get(zone), f"{key}:{zone}")

    if require_filled_minimum:
        for zone in REQUIRED_GLOBAL_ZONES:
            if global_map.get(zone) is None:
                errors.append(f"required_global_not_filled:{zone}")
        for seat_no in range(1, SUPPORTED_SEATS + 1):
            key, key_alias = _seat_key_aliases(seat_no)
            seat_data = seats_map.get(key)
            if not isinstance(seat_data, dict):
                seat_data = seats_map.get(key_alias)
            if not isinstance(seat_data, dict):
                continue
            for zone in REQUIRED_SEAT_ZONES:
                if seat_data.get(zone) is None:
                    errors.append(f"required_seat_not_filled:{key}:{zone}")

    return errors

"""Unified manual ROI config helpers (8-max, 1920x1080).

Schema v1 stores:
- seats[*].nick (required)
- seats[*].stack (required)
- chat.chat_log (required)
- global tournament context, pot/hand/ante, board and non-betting popup ROIs (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Tuple
import json


SUPPORTED_RESOLUTION = (1920, 1080)
SUPPORTED_SEATS = 8
REQUIRED_SEAT_FIELDS = ("nick", "stack")
ALL_SEAT_FIELDS = REQUIRED_SEAT_FIELDS
OPTIONAL_SEAT_FIELDS = (
    "action_label",
    "bet_amount_bb",
    "shown_cards",
    "action_bet",
    "showdown_status",
    "showdown_info_bar",
)
OPTIONAL_GLOBAL_FIELDS = (
    "players_left",
    "paid_places",
    "stage_color_banner",
    "pot_value",
    "hand_number",
    "ante",
    "board_flop",
    "board_turn",
    "board_river",
    "tournament_bounty_popup",
    "tournament_elimination_popup",
    "tournament_notification",
)
DEFAULT_MANUAL_TABLE_ROI_PATH = Path("config/manual_roi_8max_1920x1080.json")

# Internal parser-zone mapping.
SEAT_FIELD_TO_ZONE = {
    "nick": "name",
    "stack": "stack_chips",
    "action_label": "action_label",
    "bet_amount_bb": "bet_amount_bb",
    "shown_cards": "cards_shown",
    "action_bet": "action_bet",
    "showdown_status": "showdown_status",
    "showdown_info_bar": "showdown_info_bar",
}


Rect = Tuple[int, int, int, int]


def seat_key(seat_no: int) -> str:
    return f"seat{int(seat_no)}"


def normalize_rect(rect: Tuple[int, int, int, int]) -> Rect:
    x1, y1, x2, y2 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _parse_rect(value: Any) -> Optional[Rect]:
    if not isinstance(value, list) or len(value) != 4:
        return None
    rect = normalize_rect((int(value[0]), int(value[1]), int(value[2]), int(value[3])))
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None
    return rect


def _load_legacy_nick(raw: Mapping[str, Any]) -> Dict[str, Any]:
    seats: Dict[int, Dict[str, Optional[Rect]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        rect = _parse_rect(raw.get(seat_key(seat_no)))
        if rect is None:
            continue
        seats[seat_no] = {
            "nick": rect,
            "stack": None,
        }
    return {
        "seats": seats,
        "chat": {},
        "global": {},
    }


def _load_legacy_seat(raw: Mapping[str, Any]) -> Dict[str, Any]:
    seats: Dict[int, Dict[str, Optional[Rect]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        seat_raw = raw.get(seat_key(seat_no))
        if not isinstance(seat_raw, Mapping):
            continue
        slot: Dict[str, Optional[Rect]] = {
            "nick": None,
            "stack": _parse_rect(seat_raw.get("stack_chips")),
        }
        if any(v is not None for v in slot.values()):
            seats[seat_no] = slot
    return {
        "seats": seats,
        "chat": {},
        "global": {},
    }


def load_manual_table_roi(path: str | Path) -> Dict[str, Any]:
    """Load unified manual ROI config or compatible legacy config."""
    p = Path(path)
    if not p.exists():
        return {"seats": {}, "chat": {}, "global": {}}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"manual roi must be object: {p}")

    # New schema.
    if isinstance(raw.get("seats"), Mapping):
        seats: Dict[int, Dict[str, Optional[Rect]]] = {}
        for seat_no in range(1, SUPPORTED_SEATS + 1):
            seat_raw = raw["seats"].get(seat_key(seat_no))
            if not isinstance(seat_raw, Mapping):
                continue
            slot: Dict[str, Optional[Rect]] = {}
            for field in ALL_SEAT_FIELDS:
                slot[field] = _parse_rect(seat_raw.get(field))
            for field in OPTIONAL_SEAT_FIELDS:
                slot[field] = _parse_rect(seat_raw.get(field))
            seats[seat_no] = slot

        chat: Dict[str, Optional[Rect]] = {}
        chat_raw = raw.get("chat")
        if isinstance(chat_raw, Mapping):
            for name, val in chat_raw.items():
                chat[str(name)] = _parse_rect(val)
        global_rois: Dict[str, Optional[Rect]] = {}
        global_raw = raw.get("global")
        if isinstance(global_raw, Mapping):
            for name in OPTIONAL_GLOBAL_FIELDS:
                global_rois[name] = _parse_rect(global_raw.get(name))
        return {"seats": seats, "chat": chat, "global": global_rois}

    # Legacy formats.
    has_legacy_nick = any(isinstance(raw.get(seat_key(n)), list) for n in range(1, SUPPORTED_SEATS + 1))
    if has_legacy_nick:
        return _load_legacy_nick(raw)
    has_legacy_seat = any(isinstance(raw.get(seat_key(n)), Mapping) for n in range(1, SUPPORTED_SEATS + 1))
    if has_legacy_seat:
        return _load_legacy_seat(raw)
    return {"seats": {}, "chat": {}, "global": {}}


def extract_nick_rois(data: Mapping[str, Any]) -> Dict[int, Rect]:
    out: Dict[int, Rect] = {}
    seats = data.get("seats")
    if not isinstance(seats, Mapping):
        return out
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        slot = seats.get(seat_no) if seat_no in seats else seats.get(seat_key(seat_no))
        if not isinstance(slot, Mapping):
            continue
        rect = slot.get("nick")
        if isinstance(rect, tuple):
            out[seat_no] = normalize_rect(rect)
    return out


def extract_seat_zone_rois(data: Mapping[str, Any]) -> Dict[int, Dict[str, Rect]]:
    out: Dict[int, Dict[str, Rect]] = {}
    seats = data.get("seats")
    if not isinstance(seats, Mapping):
        return out
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        slot = seats.get(seat_no) if seat_no in seats else seats.get(seat_key(seat_no))
        if not isinstance(slot, Mapping):
            continue
        seat_out: Dict[str, Rect] = {}
        for field, zone_name in SEAT_FIELD_TO_ZONE.items():
            rect = slot.get(field)
            if isinstance(rect, tuple):
                seat_out[zone_name] = normalize_rect(rect)
        if seat_out:
            out[seat_no] = seat_out
    return out


def extract_chat_rois(data: Mapping[str, Any]) -> Dict[str, Rect]:
    out: Dict[str, Rect] = {}
    chat = data.get("chat")
    if not isinstance(chat, Mapping):
        return out
    rect = chat.get("chat_log")
    if isinstance(rect, tuple):
        out["chat_log"] = normalize_rect(rect)
        # Keep parser compatibility when user marks only chat_log.
        out["chat_feed"] = out["chat_log"]
    return out


def extract_global_rois(data: Mapping[str, Any]) -> Dict[str, Rect]:
    out: Dict[str, Rect] = {}
    global_raw = data.get("global")
    if not isinstance(global_raw, Mapping):
        return out
    for name in OPTIONAL_GLOBAL_FIELDS:
        rect = global_raw.get(name)
        if isinstance(rect, tuple):
            out[name] = normalize_rect(rect)
    return out


def validate_action_bet_rois(
    data: Mapping[str, Any],
    *,
    resolution: Tuple[int, int] = SUPPORTED_RESOLUTION,
) -> Dict[str, Dict[str, Any]]:
    """Report calibration validity for every per-seat action/bet ROI."""
    frame_w, frame_h = int(resolution[0]), int(resolution[1])
    seats = data.get("seats") if isinstance(data.get("seats"), Mapping) else {}
    report: Dict[str, Dict[str, Any]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        slot = seats.get(seat_no) if seat_no in seats else seats.get(seat_key(seat_no))
        rect = slot.get("action_bet") if isinstance(slot, Mapping) else None
        valid = (
            isinstance(rect, tuple)
            and len(rect) == 4
            and 0 <= rect[0] < rect[2] <= frame_w
            and 0 <= rect[1] < rect[3] <= frame_h
        )
        report[f"seat{seat_no}.action_bet"] = {
            "rect": list(rect) if isinstance(rect, tuple) else None,
            "valid": bool(valid),
            "status": "CALIBRATED" if valid else "UNSET_OR_INVALID",
        }
    return report


def save_manual_table_roi(
    path: str | Path,
    *,
    seats: Mapping[int, Mapping[str, Optional[Rect]]],
    chat: Mapping[str, Optional[Rect]],
    global_rois: Optional[Mapping[str, Optional[Rect]]] = None,
) -> Path:
    """Save unified manual ROI config in deterministic order."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    seat_payload: MutableMapping[str, Dict[str, Optional[list[int]]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        slot = seats.get(seat_no) or {}
        row: Dict[str, Optional[list[int]]] = {}
        for field in ALL_SEAT_FIELDS:
            rect = slot.get(field)
            if rect is None:
                row[field] = None
                continue
            x1, y1, x2, y2 = normalize_rect(rect)
            row[field] = [int(x1), int(y1), int(x2), int(y2)]
        for field in OPTIONAL_SEAT_FIELDS:
            rect = slot.get(field)
            if rect is None:
                row[field] = None
                continue
            x1, y1, x2, y2 = normalize_rect(rect)
            row[field] = [int(x1), int(y1), int(x2), int(y2)]
        seat_payload[seat_key(seat_no)] = row

    chat_payload: MutableMapping[str, Optional[list[int]]] = {}
    chat_log_rect = chat.get("chat_log")
    if chat_log_rect is None:
        chat_payload["chat_log"] = None
    else:
        x1, y1, x2, y2 = normalize_rect(chat_log_rect)
        chat_payload["chat_log"] = [int(x1), int(y1), int(x2), int(y2)]

    global_payload: MutableMapping[str, Optional[list[int]]] = {}
    source = global_rois or {}
    for field in OPTIONAL_GLOBAL_FIELDS:
        rect = source.get(field)
        if rect is None:
            global_payload[field] = None
            continue
        x1, y1, x2, y2 = normalize_rect(rect)
        global_payload[field] = [int(x1), int(y1), int(x2), int(y2)]

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "table_size": "8max",
        "resolution": {"width": SUPPORTED_RESOLUTION[0], "height": SUPPORTED_RESOLUTION[1]},
        "roi_types": {
            "required": ["nick", "stack", "chat_log"],
            "optional": list(OPTIONAL_SEAT_FIELDS) + list(OPTIONAL_GLOBAL_FIELDS),
        },
        "seats": seat_payload,
        "chat": chat_payload,
        "global": global_payload,
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def apply_manual_global_roi_to_template(
    template: Any,
    global_rois: Mapping[str, Tuple[int, int, int, int]],
) -> int:
    """Patch in-memory template global zones with manual coords."""
    if not global_rois:
        return 0
    if not isinstance(getattr(template, "global_zones", None), dict):
        template.global_zones = {}
    updated = 0
    for zone_name, rect in global_rois.items():
        if zone_name not in OPTIONAL_GLOBAL_FIELDS:
            continue
        x1, y1, x2, y2 = normalize_rect(rect)
        zone = template.global_zones.get(zone_name)
        if not isinstance(zone, dict):
            zone = {}
            template.global_zones[zone_name] = zone
        zone["x"] = int(x1)
        zone["y"] = int(y1)
        zone["w"] = int(max(1, x2 - x1))
        zone["h"] = int(max(1, y2 - y1))
        updated += 1
    return updated

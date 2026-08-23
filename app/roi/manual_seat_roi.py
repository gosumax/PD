"""Helpers for manual seat-zone ROI overrides (8-max, 1920x1080)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Tuple
import json

from app.roi.roi_registry import ROITemplate
from app.roi.manual_table_roi import (
    extract_chat_rois,
    extract_seat_zone_rois,
    load_manual_table_roi,
)


DEFAULT_MANUAL_SEAT_ROI_PATH = Path("config/manual_seat_roi_8max_1920x1080.json")
SUPPORTED_RESOLUTION = (1920, 1080)
SUPPORTED_SEATS = 8
SUPPORTED_ZONE_NAMES = (
    "stack_chips",
    "action_label",
    "bet_amount_bb",
    "action_bet",
    "cards_shown",
    "showdown_status",
    "showdown_info_bar",
)


def seat_key(seat_no: int) -> str:
    return f"seat{int(seat_no)}"


def normalize_rect(rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def load_manual_seat_roi(path: str | Path) -> Dict[int, Dict[str, Tuple[int, int, int, int]]]:
    """Load manual seat ROI config from json."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"manual seat roi must be object: {p}")

    # New unified schema support.
    if isinstance(raw.get("seats"), dict):
        unified = load_manual_table_roi(p)
        parsed = extract_seat_zone_rois(unified)
        out: Dict[int, Dict[str, Tuple[int, int, int, int]]] = {}
        for seat_no, seat_data in parsed.items():
            slot = {k: v for k, v in seat_data.items() if k in SUPPORTED_ZONE_NAMES}
            if slot:
                out[seat_no] = slot
        return out

    result: Dict[int, Dict[str, Tuple[int, int, int, int]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        seat_data = raw.get(seat_key(seat_no))
        if not isinstance(seat_data, dict):
            continue
        seat_slot: Dict[str, Tuple[int, int, int, int]] = {}
        for zone_name in SUPPORTED_ZONE_NAMES:
            val = seat_data.get(zone_name)
            if not isinstance(val, list) or len(val) != 4:
                continue
            rect = normalize_rect((int(val[0]), int(val[1]), int(val[2]), int(val[3])))
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            seat_slot[zone_name] = rect
        if seat_slot:
            result[seat_no] = seat_slot
    return result


def load_manual_chat_roi(path: str | Path) -> Dict[str, Tuple[int, int, int, int]]:
    """Load manual chat ROI override from unified config format."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"manual seat/chat roi must be object: {p}")
    if not isinstance(raw.get("seats"), dict):
        return {}
    unified = load_manual_table_roi(p)
    return extract_chat_rois(unified)


def save_manual_seat_roi(
    path: str | Path,
    rois: Mapping[int, Mapping[str, Tuple[int, int, int, int]]],
) -> Path:
    """Save manual seat ROI config using seat1..seat8 key format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: MutableMapping[str, Dict[str, list[int]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        seat_rois = rois.get(seat_no)
        if not seat_rois:
            continue
        seat_payload: Dict[str, list[int]] = {}
        for zone_name in SUPPORTED_ZONE_NAMES:
            rect = seat_rois.get(zone_name)
            if rect is None:
                continue
            x1, y1, x2, y2 = normalize_rect(rect)
            seat_payload[zone_name] = [int(x1), int(y1), int(x2), int(y2)]
        if seat_payload:
            payload[seat_key(seat_no)] = seat_payload
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def is_supported_template(template: ROITemplate) -> bool:
    """Check if template is 8-max 1920x1080 target."""
    ref = template.resolution if isinstance(template.resolution, dict) else {}
    ref_w = int(ref.get("width", 0))
    ref_h = int(ref.get("height", 0))
    if (ref_w, ref_h) != SUPPORTED_RESOLUTION:
        return False
    return len(template.seats) == SUPPORTED_SEATS


def apply_manual_seat_roi_to_template(
    template: ROITemplate,
    rois: Mapping[int, Mapping[str, Tuple[int, int, int, int]]],
) -> int:
    """Patch in-memory template seats with manual seat-zone coordinates."""
    if not rois:
        return 0
    updated = 0
    for seat in template.seats:
        seat_no = int(seat.get("seat_no", 0) or 0)
        seat_rois = rois.get(seat_no)
        if not seat_rois:
            continue
        for zone_name, rect in seat_rois.items():
            if zone_name not in SUPPORTED_ZONE_NAMES:
                continue
            x1, y1, x2, y2 = normalize_rect(rect)
            zone = seat.get(zone_name)
            if not isinstance(zone, dict):
                zone = {}
                seat[zone_name] = zone
            zone["x"] = int(x1)
            zone["y"] = int(y1)
            zone["w"] = int(max(1, x2 - x1))
            zone["h"] = int(max(1, y2 - y1))
            updated += 1
    return updated


def apply_manual_chat_roi_to_template(
    template: ROITemplate,
    chat_rois: Mapping[str, Tuple[int, int, int, int]],
) -> int:
    """Patch in-memory template chat_regions with manual coords."""
    if not chat_rois:
        return 0
    if not isinstance(template.chat_regions, dict):
        template.chat_regions = {}
    updated = 0
    for zone_name, rect in chat_rois.items():
        x1, y1, x2, y2 = normalize_rect(rect)
        zone = template.chat_regions.get(zone_name)
        if not isinstance(zone, dict):
            zone = {}
            template.chat_regions[zone_name] = zone
        zone["x"] = int(x1)
        zone["y"] = int(y1)
        zone["w"] = int(max(1, x2 - x1))
        zone["h"] = int(max(1, y2 - y1))
        updated += 1

    # Parser currently reads chat_feed; keep compatibility when only chat_log provided.
    if "chat_feed" not in template.chat_regions and "chat_log" in template.chat_regions:
        z = template.chat_regions["chat_log"]
        template.chat_regions["chat_feed"] = {
            "x": int(z.get("x", 0)),
            "y": int(z.get("y", 0)),
            "w": int(z.get("w", 0)),
            "h": int(z.get("h", 0)),
        }
        updated += 1
    return updated

"""Helpers for manual nickname ROI overrides (classic 8-max, 1920x1080)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Tuple
import json

from app.roi.roi_registry import ROITemplate
from app.roi.manual_table_roi import extract_nick_rois, load_manual_table_roi


DEFAULT_MANUAL_NICK_ROI_PATH = Path("config/manual_nick_roi_8max_1920x1080.json")
SUPPORTED_RESOLUTION = (1920, 1080)
SUPPORTED_SEATS = 8


def seat_key(seat_no: int) -> str:
    return f"seat{int(seat_no)}"


def normalize_rect(rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def load_manual_nick_roi(path: str | Path) -> Dict[int, Tuple[int, int, int, int]]:
    """Load manual nick ROI config from json: seatN -> [x1, y1, x2, y2]."""
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"manual nick roi must be object: {p}")

    # New unified schema support.
    if isinstance(raw.get("seats"), dict):
        unified = load_manual_table_roi(p)
        return extract_nick_rois(unified)

    result: Dict[int, Tuple[int, int, int, int]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        val = raw.get(seat_key(seat_no))
        if not isinstance(val, list) or len(val) != 4:
            continue
        rect = normalize_rect((int(val[0]), int(val[1]), int(val[2]), int(val[3])))
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            continue
        result[seat_no] = rect
    return result


def save_manual_nick_roi(path: str | Path, rois: Mapping[int, Tuple[int, int, int, int]]) -> Path:
    """Save manual nick ROI config using seat1..seat8 key format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: MutableMapping[str, list[int]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        if seat_no not in rois:
            continue
        x1, y1, x2, y2 = normalize_rect(rois[seat_no])
        payload[seat_key(seat_no)] = [int(x1), int(y1), int(x2), int(y2)]
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def is_supported_template(template: ROITemplate) -> bool:
    """Check if template is classic 8-max 1920x1080 target."""
    ref = template.resolution if isinstance(template.resolution, dict) else {}
    ref_w = int(ref.get("width", 0))
    ref_h = int(ref.get("height", 0))
    if (ref_w, ref_h) != SUPPORTED_RESOLUTION:
        return False
    return len(template.seats) == SUPPORTED_SEATS


def apply_manual_nick_roi_to_template(
    template: ROITemplate,
    rois: Mapping[int, Tuple[int, int, int, int]],
) -> int:
    """Patch in-memory template seats[*].name with manual coords."""
    if not rois:
        return 0
    updated = 0
    for seat in template.seats:
        seat_no = int(seat.get("seat_no", 0) or 0)
        rect = rois.get(seat_no)
        if rect is None:
            continue
        x1, y1, x2, y2 = normalize_rect(rect)
        name_zone = seat.get("name")
        if not isinstance(name_zone, dict):
            name_zone = {}
            seat["name"] = name_zone
        name_zone["x"] = int(x1)
        name_zone["y"] = int(y1)
        name_zone["w"] = int(max(1, x2 - x1))
        name_zone["h"] = int(max(1, y2 - y1))
        updated += 1
    return updated

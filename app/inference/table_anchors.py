"""Table-anchor extraction helpers for inference-layer runtime bridge."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import hashlib
import re
import time

from app.models.frame_record import FrameResult, SeatInfo
from app.ocr.ocr_engine import OCREngine, parse_int
from app.roi.inference_roi_runtime import load_inference_roi_runtime_config


Rect = Tuple[int, int, int, int]
_ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}

_MAX_HEAVY_RESCUE_FRAMES_PER_CHUNK = 24
_MAX_HEAVY_RESCUE_ATTEMPTS_PER_SIGNATURE = 2
_MAX_HEAVY_RESCUE_INCONCLUSIVE_PER_SIGNATURE = 1
_MAX_MARKER_SCAN_SEATS_PER_FRAME = 3
_MAX_ACTION_SCAN_SEATS_PER_FRAME = 3
_MAX_ACTIVE_SCAN_SEATS_PER_FRAME = 4
_MAX_TARGET_BET_SEATS_PER_FRAME = 2

_RESCUE_OUTCOME_SUCCEEDED = "rescue_succeeded"
_RESCUE_OUTCOME_ATTEMPTED_INCONCLUSIVE = "rescue_attempted_inconclusive"
_RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE = "rescue_skipped_not_actionable"
_RESCUE_OUTCOME_SKIPPED_PREREQ_MISSING = "rescue_skipped_prereq_missing"
_RESCUE_OUTCOME_SKIPPED_CACHED_NO_BENEFIT = "rescue_skipped_cached_no_benefit"


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _stage_to_street(stage_code: Any) -> Optional[str]:
    raw = str(stage_code or "").strip().lower()
    if not raw:
        return None
    if "preflop" in raw:
        return "preflop"
    if "river" in raw or "ривер" in raw:
        return "river"
    if "turn" in raw or "терн" in raw:
        return "turn"
    if "flop" in raw or "флоп" in raw:
        return "flop"
    return None


def _street_from_text(text: str) -> Optional[str]:
    raw = str(text or "").strip().lower()
    if not raw:
        return None
    if "preflop" in raw:
        return "preflop"
    if "river" in raw or "ривер" in raw:
        return "river"
    if "turn" in raw or "терн" in raw:
        return "turn"
    if "flop" in raw or "флоп" in raw:
        return "flop"
    return None


def _normalize_marker_text(text: str) -> str:
    raw = str(text or "").strip().lower().replace(" ", "")
    raw = raw.replace("СЃР±", "sb").replace("РјР±", "sb")
    raw = raw.replace("Р±Р±", "bb").replace("РІРІ", "bb")
    raw = raw.replace("|", "l")
    return raw


def _marker_kind(text: str) -> Optional[str]:
    norm = _normalize_marker_text(text)
    if "bb" in norm:
        return "bb"
    if "sb" in norm:
        return "sb"
    return None


def _seat_bet_amount_from_parsed_seat(seat: SeatInfo) -> Optional[int]:
    chips = _safe_int(getattr(seat, "sizing_chips", None))
    if chips is not None and chips > 0:
        return int(chips)
    bb = _safe_float(getattr(seat, "sizing_bb", None))
    if bb is None:
        return None
    chips_from_bb = int(round(float(bb) * 100.0))
    return chips_from_bb if chips_from_bb > 0 else None


def _normalize_player_key(value: Any) -> str:
    raw = str(value or "").strip().lower().replace("С‘", "Рµ")
    if not raw:
        return ""
    return re.sub(r"[^a-zР°-СЏ0-9_.-]+", "", raw, flags=re.IGNORECASE)


def _build_seat_lookup(seats: Sequence[SeatInfo]) -> Dict[str, int]:
    lookup: Dict[str, int] = {}
    for seat in list(seats or []):
        seat_no = _safe_int(getattr(seat, "seat_no", None))
        if seat_no is None:
            continue
        for value in (getattr(seat, "nick", None), getattr(seat, "nick_raw", None)):
            key = _normalize_player_key(value)
            if key and key not in lookup:
                lookup[key] = int(seat_no)
    return lookup


def _resolve_actor_seat_from_lookup(actor: Any, seat_lookup: Mapping[str, int]) -> Optional[int]:
    key = _normalize_player_key(actor)
    if not key:
        return None
    if key in seat_lookup:
        return int(seat_lookup[key])
    for known_key, seat_no in seat_lookup.items():
        if min(len(key), len(known_key)) < 4:
            continue
        if key in known_key or known_key in key:
            return int(seat_no)
    return None


def _extract_chat_anchor_signals(frame: FrameResult, seats: Sequence[SeatInfo]) -> Dict[str, Any]:
    table_context = getattr(frame, "table_context", None)
    events = list(getattr(table_context, "chat_events", []) or [])
    seat_lookup = _build_seat_lookup(seats)

    out: Dict[str, Any] = {
        "bb_seat": None,
        "bb_confidence": 0.0,
        "sb_seat": None,
        "sb_confidence": 0.0,
        "bb_amount": None,
        "sb_amount": None,
        "action_highlight_seat": None,
        "action_highlight_confidence": 0.0,
        "action_bet_delta_by_seat": {},
        "action_bet_changed_by_seat": {},
        "sizing_candidate_by_seat": {},
        "sizing_raw_text_by_seat": {},
        "sizing_confidence_by_seat": {},
        "sizing_status_by_seat": {},
        "stack_chips_by_seat": {},
        "stack_delta_by_seat": {},
        "stack_confidence_by_seat": {},
        "stack_changed_by_seat": {},
        "stack_ocr_ran_by_seat": {},
        "stack_cache_reused_by_seat": {},
        "direct_actor_weak": False,
        "action_events_seen": 0,
        "unresolved_action_events_seen": 0,
    }
    action_candidates: List[int] = []
    unresolved_action_events_seen = 0
    action_events_seen = 0
    for row in events:
        if not isinstance(row, dict):
            continue
        event_type = str(row.get("event_type") or "").strip().lower()
        actor = row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or row.get("actor_raw")
        seat_no = _resolve_actor_seat_from_lookup(actor, seat_lookup)
        amount = _safe_int(row.get("amount"))
        if event_type == "posts_big_blind" and seat_no is not None:
            out["bb_seat"] = int(seat_no)
            out["bb_confidence"] = 0.82
            if amount is not None and amount > 0:
                out["bb_amount"] = int(amount)
        elif event_type == "posts_small_blind" and seat_no is not None:
            out["sb_seat"] = int(seat_no)
            out["sb_confidence"] = 0.82
            if amount is not None and amount > 0:
                out["sb_amount"] = int(amount)
        elif event_type in _ACTION_EVENT_TYPES:
            action_events_seen += 1
            if seat_no is not None:
                action_candidates.append(int(seat_no))
            else:
                unresolved_action_events_seen += 1

    if len(action_candidates) == 1:
        out["action_highlight_seat"] = int(action_candidates[0])
        out["action_highlight_confidence"] = 0.66
    out["action_events_seen"] = int(action_events_seen)
    out["unresolved_action_events_seen"] = int(unresolved_action_events_seen)
    out["direct_actor_weak"] = bool(
        unresolved_action_events_seen > 0
        or (action_events_seen > 0 and len(action_candidates) == 0)
    )
    return out


def _prev_seat_in_cycle(seats: Sequence[int], seat_no: int) -> Optional[int]:
    cycle = [int(v) for v in list(seats or [])]
    if not cycle:
        return None
    if int(seat_no) not in cycle:
        return cycle[-1]
    idx = cycle.index(int(seat_no))
    return cycle[(idx - 1) % len(cycle)]


def _infer_blinds_from_bet_map(
    *,
    street: Optional[str],
    bet_amount_by_seat: Mapping[int, int],
    active_seat_signals: Mapping[int, bool],
) -> Tuple[Optional[int], float, Optional[int], float]:
    if str(street or "") != "preflop":
        return None, 0.0, None, 0.0

    candidates = [
        (int(seat_no), int(amount))
        for seat_no, amount in dict(bet_amount_by_seat or {}).items()
        if _safe_int(seat_no) is not None and _safe_int(amount) is not None and int(amount) > 0
    ]
    if len(candidates) < 2:
        return None, 0.0, None, 0.0

    ordered = sorted(candidates, key=lambda row: int(row[1]), reverse=True)
    bb_seat: Optional[int] = None
    bb_conf = 0.0
    sb_seat: Optional[int] = None
    sb_conf = 0.0

    top_seat, top_amount = ordered[0]
    if len(ordered) == 1 or int(ordered[1][1]) < int(top_amount):
        bb_seat = int(top_seat)
        bb_conf = 0.58

    if bb_seat is not None:
        # Prefer explicit second-largest stake when close to blind ratio.
        if len(ordered) >= 2:
            second_seat, second_amount = ordered[1]
            if int(second_amount) > 0 and int(top_amount) <= int(second_amount) * 3:
                sb_seat = int(second_seat)
                sb_conf = 0.56
        if sb_seat is None:
            active_cycle = sorted(
                {
                    int(seat_no)
                    for seat_no, flag in dict(active_seat_signals or {}).items()
                    if _safe_int(seat_no) is not None and bool(flag)
                }
            )
            if len(active_cycle) >= 2:
                prev_seat = _prev_seat_in_cycle(active_cycle, int(bb_seat))
                if prev_seat is not None:
                    sb_seat = int(prev_seat)
                    sb_conf = 0.52
    return bb_seat, float(bb_conf), sb_seat, float(sb_conf)


def _read_image_bgr(path: str) -> Optional[Any]:
    if not path:
        return None
    try:
        import cv2
        import numpy as np

        fp = Path(path)
        if not fp.exists():
            return None
        blob = np.fromfile(str(fp), dtype=np.uint8)
        if blob.size <= 0:
            return None
        image = cv2.imdecode(blob, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def _crop_bgr(image: Any, rect: Rect) -> Optional[Any]:
    try:
        x1, y1, x2, y2 = [int(v) for v in rect]
        h, w = image.shape[:2]
        x1 = max(0, min(int(x1), int(w)))
        x2 = max(0, min(int(x2), int(w)))
        y1 = max(0, min(int(y1), int(h)))
        y2 = max(0, min(int(y2), int(h)))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        if crop is None or crop.size <= 0:
            return None
        return crop
    except Exception:
        return None


def _new_runtime_diag() -> Dict[str, Any]:
    return {
        "stage_sec": defaultdict(float),
        "counters": Counter(),
        "gating_reason_counts": Counter(),
        "rescue_outcome_counts": Counter(),
        "image_cache": {},
        "crop_cache": {},
        "ocr_numeric_cache": {},
        "ocr_text_cache": {},
        "marker_detection_cache": {},
        "snapshot_cache": {},
        "rescue_signature_stats": {},
        "per_frame_summary": [],
    }


def _add_stage_time(runtime_diag: Optional[Mapping[str, Any]], stage: str, elapsed_sec: float) -> None:
    if not isinstance(runtime_diag, dict):
        return
    stage_slot = runtime_diag.get("stage_sec")
    if isinstance(stage_slot, dict):
        stage_slot[str(stage)] = float(stage_slot.get(str(stage), 0.0) or 0.0) + float(max(0.0, elapsed_sec))


def _inc_counter(runtime_diag: Optional[Mapping[str, Any]], key: str, inc: int = 1) -> None:
    if not isinstance(runtime_diag, dict):
        return
    slot = runtime_diag.get("counters")
    if isinstance(slot, dict):
        slot[str(key)] = int(slot.get(str(key), 0) or 0) + int(inc)


def _inc_gating_reason(runtime_diag: Optional[Mapping[str, Any]], reason: str, inc: int = 1) -> None:
    if not isinstance(runtime_diag, dict):
        return
    slot = runtime_diag.get("gating_reason_counts")
    if isinstance(slot, dict):
        slot[str(reason)] = int(slot.get(str(reason), 0) or 0) + int(inc)


def _inc_rescue_outcome(runtime_diag: Optional[Mapping[str, Any]], outcome: str, inc: int = 1) -> None:
    if not isinstance(runtime_diag, dict):
        return
    slot = runtime_diag.get("rescue_outcome_counts")
    if isinstance(slot, dict):
        slot[str(outcome)] = int(slot.get(str(outcome), 0) or 0) + int(inc)


def _rect_key(rect: Optional[Rect]) -> Optional[Rect]:
    if rect is None:
        return None
    try:
        return tuple(int(v) for v in rect)  # type: ignore[return-value]
    except Exception:
        return None


def _frame_cache_key(frame: FrameResult) -> str:
    parser_meta = getattr(frame, "parser_meta", None)
    image_path = str(getattr(parser_meta, "image_path", "") or "")
    source_frame_index = _safe_int(getattr(parser_meta, "frame_index", None))
    if image_path:
        return str(image_path)
    return f"frame_index:{source_frame_index if source_frame_index is not None else 'na'}"


def _load_image_cached(
    *,
    frame: FrameResult,
    runtime_diag: Optional[Mapping[str, Any]],
) -> Tuple[Optional[Any], str]:
    key = _frame_cache_key(frame)
    if not isinstance(runtime_diag, dict):
        image_path = str(getattr(getattr(frame, "parser_meta", object()), "image_path", "") or "")
        return _read_image_bgr(image_path), key

    image_cache = runtime_diag.get("image_cache")
    if isinstance(image_cache, dict) and key in image_cache:
        _inc_counter(runtime_diag, "image_cache_hits", 1)
        return image_cache.get(key), key

    image_path = str(getattr(getattr(frame, "parser_meta", object()), "image_path", "") or "")
    t0 = time.perf_counter()
    image = _read_image_bgr(image_path)
    _add_stage_time(runtime_diag, "roi_image_loading_sec", time.perf_counter() - t0)
    _inc_counter(runtime_diag, "image_load_calls", 1)
    if isinstance(image_cache, dict):
        image_cache[key] = image
    return image, key


def _crop_cached(
    *,
    image: Any,
    frame_key: str,
    rect: Optional[Rect],
    runtime_diag: Optional[Mapping[str, Any]],
) -> Optional[Any]:
    rect_norm = _rect_key(rect)
    if rect_norm is None or image is None:
        return None
    if not isinstance(runtime_diag, dict):
        return _crop_bgr(image, rect_norm)

    cache = runtime_diag.get("crop_cache")
    cache_key = (str(frame_key), rect_norm)
    if isinstance(cache, dict) and cache_key in cache:
        _inc_counter(runtime_diag, "roi_crop_cache_hits", 1)
        return cache.get(cache_key)

    t0 = time.perf_counter()
    crop = _crop_bgr(image, rect_norm)
    _add_stage_time(runtime_diag, "roi_cropping_sec", time.perf_counter() - t0)
    _inc_counter(runtime_diag, "roi_crop_calls", 1)
    if isinstance(cache, dict):
        cache[cache_key] = crop
    return crop


def _snapshot_signature(snapshot: Mapping[str, Any], frame_key: str) -> Tuple[Any, ...]:
    bet_map = tuple(
        sorted(
            (int(k), int(v))
            for k, v in dict(snapshot.get("bet_amount_by_seat") or {}).items()
            if _safe_int(k) is not None and _safe_int(v) is not None and int(v) > 0
        )
    )
    active_map = tuple(
        sorted(
            (int(k), bool(v))
            for k, v in dict(snapshot.get("active_seat_signals") or {}).items()
            if _safe_int(k) is not None
        )
    )
    cards_map = tuple(
        sorted(
            (int(k), bool(v))
            for k, v in dict(snapshot.get("cards_present_by_seat") or {}).items()
            if _safe_int(k) is not None
        )
    )
    table_event_ids = tuple(
        sorted(
            str(row.get("occurrence_id") or row.get("event_type") or "")
            for row in list(snapshot.get("table_visual_events") or [])
            if isinstance(row, Mapping)
        )
    )
    return (
        str(frame_key),
        str(snapshot.get("street") or ""),
        _safe_int(snapshot.get("current_pot")),
        _safe_int(snapshot.get("bb_seat")),
        _safe_int(snapshot.get("sb_seat")),
        _safe_int(snapshot.get("action_highlight_seat")),
        bet_map,
        active_map,
        cards_map,
        table_event_ids,
    )


def _safe_seat_roi_map(roi_runtime: Mapping[str, Any]) -> Dict[int, Dict[str, Optional[Rect]]]:
    out: Dict[int, Dict[str, Optional[Rect]]] = {}
    for seat_no, slot in dict(roi_runtime.get("seats") or {}).items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None or not isinstance(slot, dict):
            continue
        out[int(seat_idx)] = {
            str(zone): (_rect_key(rect) if rect is not None else None)
            for zone, rect in slot.items()
        }
    return out


def _has_any_rect(
    seat_rois: Mapping[int, Mapping[str, Optional[Rect]]],
    zone_name: str,
) -> bool:
    for slot in seat_rois.values():
        if _rect_key(slot.get(str(zone_name))) is not None:
            return True
    return False


def _build_rescue_capabilities(
    *,
    global_rois: Mapping[str, Optional[Rect]],
    seat_rois: Mapping[int, Mapping[str, Optional[Rect]]],
    ocr_available: bool,
) -> Dict[str, bool]:
    return {
        "can_read_pot": bool(ocr_available and _rect_key(global_rois.get("pot_main_value")) is not None),
        "can_read_street": bool(ocr_available and _rect_key(global_rois.get("street_indicator_area")) is not None),
        "can_read_seat_bets": bool(ocr_available and _has_any_rect(seat_rois, "seat_bet_amount_roi")),
        "can_find_bb_anchor": bool(ocr_available and _has_any_rect(seat_rois, "seat_bb_marker_roi")),
        "can_find_sb_anchor": bool(ocr_available and _has_any_rect(seat_rois, "seat_sb_marker_roi")),
        "can_scan_action_highlight": bool(_has_any_rect(seat_rois, "seat_action_highlight_roi")),
        "can_scan_active_presence": bool(_has_any_rect(seat_rois, "seat_cards_presence_roi")),
    }


def _ordered_candidate_seats(
    *,
    snapshot: Mapping[str, Any],
    available_seats: Sequence[int],
) -> List[int]:
    active_map = {
        int(k): bool(v)
        for k, v in dict(snapshot.get("active_seat_signals") or {}).items()
        if _safe_int(k) is not None
    }
    cards_map = {
        int(k): bool(v)
        for k, v in dict(snapshot.get("cards_present_by_seat") or {}).items()
        if _safe_int(k) is not None
    }
    bet_map = {
        int(k): int(v)
        for k, v in dict(snapshot.get("bet_amount_by_seat") or {}).items()
        if _safe_int(k) is not None and _safe_int(v) is not None and int(v) > 0
    }
    order: List[int] = []

    for seat_no in sorted(int(v) for v, flag in active_map.items() if bool(flag)):
        if seat_no not in order:
            order.append(int(seat_no))

    for seat_no, _amount in sorted(bet_map.items(), key=lambda row: int(row[1]), reverse=True):
        if seat_no not in order:
            order.append(int(seat_no))

    for seat_no in sorted(int(v) for v, flag in cards_map.items() if bool(flag)):
        if seat_no not in order:
            order.append(int(seat_no))

    action_highlight = _safe_int(snapshot.get("action_highlight_seat"))
    if action_highlight is not None and int(action_highlight) not in order:
        order.append(int(action_highlight))

    for seat_no in sorted(int(v) for v in list(available_seats or []) if _safe_int(v) is not None):
        if seat_no not in order:
            order.append(int(seat_no))
    return order


def _apply_guarded_seat_limit(candidates: Sequence[int], limit: int) -> List[int]:
    out: List[int] = []
    for seat_no in candidates:
        seat_idx = _safe_int(seat_no)
        if seat_idx is None:
            continue
        if int(seat_idx) in out:
            continue
        out.append(int(seat_idx))
        if len(out) >= max(0, int(limit)):
            break
    return out


def _rescue_signature(
    *,
    snapshot: Mapping[str, Any],
    trigger_reasons: Sequence[str],
    rescue_plan: Mapping[str, Any],
) -> Tuple[Any, ...]:
    active_true = tuple(
        sorted(
            int(k)
            for k, flag in dict(snapshot.get("active_seat_signals") or {}).items()
            if _safe_int(k) is not None and bool(flag)
        )
    )
    bet_known = tuple(
        sorted(
            int(k)
            for k, amount in dict(snapshot.get("bet_amount_by_seat") or {}).items()
            if _safe_int(k) is not None and _safe_int(amount) is not None and int(amount) > 0
        )
    )
    return (
        str(snapshot.get("street") or ""),
        bool(_safe_int(snapshot.get("current_pot")) is not None),
        bool(_safe_int(snapshot.get("bb_seat")) is not None),
        bool(_safe_int(snapshot.get("sb_seat")) is not None),
        bool(snapshot.get("_direct_actor_weak")),
        tuple(sorted(str(v) for v in list(trigger_reasons or []))),
        tuple(int(v) for v in list(rescue_plan.get("marker_scan_seats") or [])),
        tuple(int(v) for v in list(rescue_plan.get("target_bet_seats") or [])),
        active_true,
        bet_known,
    )


def _rescue_signature_token(signature: Tuple[Any, ...]) -> str:
    raw = repr(signature).encode("utf-8", errors="ignore")
    return str(hashlib.sha1(raw).hexdigest()[:12])


def _rescue_signature_stats(runtime_diag: Optional[Mapping[str, Any]], signature: Tuple[Any, ...]) -> Dict[str, int]:
    if not isinstance(runtime_diag, dict):
        return {"attempts": 0, "succeeded": 0, "inconclusive": 0}
    slot = runtime_diag.get("rescue_signature_stats")
    if not isinstance(slot, dict):
        return {"attempts": 0, "succeeded": 0, "inconclusive": 0}
    stats = slot.get(signature)
    if not isinstance(stats, dict):
        stats = {"attempts": 0, "succeeded": 0, "inconclusive": 0}
        slot[signature] = stats
    return stats


def _rescue_signature_cached_no_benefit(
    runtime_diag: Optional[Mapping[str, Any]],
    signature: Tuple[Any, ...],
) -> bool:
    stats = _rescue_signature_stats(runtime_diag, signature)
    attempts = int(stats.get("attempts", 0) or 0)
    succeeded = int(stats.get("succeeded", 0) or 0)
    inconclusive = int(stats.get("inconclusive", 0) or 0)
    if succeeded > 0:
        return False
    return bool(
        inconclusive >= int(_MAX_HEAVY_RESCUE_INCONCLUSIVE_PER_SIGNATURE)
        or attempts >= int(_MAX_HEAVY_RESCUE_ATTEMPTS_PER_SIGNATURE)
    )


def _register_rescue_signature_result(
    runtime_diag: Optional[Mapping[str, Any]],
    signature: Tuple[Any, ...],
    *,
    succeeded: bool,
) -> None:
    stats = _rescue_signature_stats(runtime_diag, signature)
    stats["attempts"] = int(stats.get("attempts", 0) or 0) + 1
    if bool(succeeded):
        stats["succeeded"] = int(stats.get("succeeded", 0) or 0) + 1
    else:
        stats["inconclusive"] = int(stats.get("inconclusive", 0) or 0) + 1


def _count_active_true(snapshot: Mapping[str, Any]) -> int:
    return int(
        sum(
            1
            for _seat_no, flag in dict(snapshot.get("active_seat_signals") or {}).items()
            if bool(flag)
        )
    )


def _evaluate_rescue_success(
    *,
    before_snapshot: Mapping[str, Any],
    after_snapshot: Mapping[str, Any],
    rescue_plan: Mapping[str, Any],
) -> Tuple[bool, List[str]]:
    benefit_codes: List[str] = []

    if bool(rescue_plan.get("need_pot_ocr")):
        if _safe_int(before_snapshot.get("current_pot")) is None and _safe_int(after_snapshot.get("current_pot")) is not None:
            benefit_codes.append("pot_anchor_recovered")

    if bool(rescue_plan.get("need_marker_detection")):
        if _safe_int(before_snapshot.get("bb_seat")) is None and _safe_int(after_snapshot.get("bb_seat")) is not None:
            benefit_codes.append("bb_anchor_recovered")
        if _safe_int(before_snapshot.get("sb_seat")) is None and _safe_int(after_snapshot.get("sb_seat")) is not None:
            benefit_codes.append("sb_anchor_recovered")

    if bool(rescue_plan.get("need_action_highlight_scan")):
        if _safe_int(before_snapshot.get("action_highlight_seat")) is None and _safe_int(after_snapshot.get("action_highlight_seat")) is not None:
            benefit_codes.append("action_highlight_recovered")

    if bool(rescue_plan.get("need_active_presence_scan")):
        if _count_active_true(after_snapshot) > _count_active_true(before_snapshot):
            benefit_codes.append("active_seat_anchor_improved")

    target_bet_seats = [int(v) for v in list(rescue_plan.get("target_bet_seats") or []) if _safe_int(v) is not None]
    if target_bet_seats:
        before_bets = dict(before_snapshot.get("bet_amount_by_seat") or {})
        after_bets = dict(after_snapshot.get("bet_amount_by_seat") or {})
        for seat_no in target_bet_seats:
            if _safe_int(before_bets.get(int(seat_no))) is None and _safe_int(after_bets.get(int(seat_no))) is not None:
                benefit_codes.append(f"seat_bet_recovered:{int(seat_no)}")

    return bool(benefit_codes), benefit_codes

def _cheap_precheck_for_rescue(
    *,
    snapshot: Mapping[str, Any],
) -> Tuple[bool, List[str], List[str], Dict[str, Any], str]:
    trigger_reasons: List[str] = []
    skip_reasons: List[str] = []

    bb_seat = _safe_int(snapshot.get("bb_seat"))
    active_map = {
        int(k): bool(v)
        for k, v in dict(snapshot.get("active_seat_signals") or {}).items()
        if _safe_int(k) is not None
    }
    active_true_count = int(sum(1 for flag in active_map.values() if bool(flag)))
    current_pot = _safe_int(snapshot.get("current_pot"))
    direct_actor_weak = bool(snapshot.get("_direct_actor_weak"))
    street = str(snapshot.get("street") or "").strip().lower()
    bet_map = {
        int(k): int(v)
        for k, v in dict(snapshot.get("bet_amount_by_seat") or {}).items()
        if _safe_int(k) is not None and _safe_int(v) is not None
    }
    sb_seat = _safe_int(snapshot.get("sb_seat"))
    seat_rois_raw = snapshot.get("_seat_rois")
    seat_rois: Dict[int, Dict[str, Optional[Rect]]] = {}
    if isinstance(seat_rois_raw, dict):
        for seat_no, slot in seat_rois_raw.items():
            seat_idx = _safe_int(seat_no)
            if seat_idx is None or not isinstance(slot, dict):
                continue
            seat_rois[int(seat_idx)] = {
                str(zone): (_rect_key(rect) if rect is not None else None)
                for zone, rect in slot.items()
            }
    global_rois = {
        str(k): _rect_key(v)
        for k, v in dict(snapshot.get("_global_rois") or {}).items()
    }
    ocr_available = bool(snapshot.get("_ocr_available"))
    capabilities = _build_rescue_capabilities(
        global_rois=global_rois,
        seat_rois=seat_rois,
        ocr_available=ocr_available,
    )
    available_seats = sorted(int(v) for v in seat_rois.keys())
    seat_candidates = _ordered_candidate_seats(snapshot=snapshot, available_seats=available_seats)

    if bb_seat is None:
        trigger_reasons.append("missing_bb_seat")
    if active_true_count < 2:
        trigger_reasons.append("missing_active_seat_anchors")
    if current_pot is None or current_pot <= 0:
        trigger_reasons.append("missing_pot_anchor")
    if direct_actor_weak:
        trigger_reasons.append("direct_actor_weak_or_ambiguous")

    seat_local_bet_confirmation_needed = False
    if street == "preflop":
        if bb_seat is not None and _safe_int(bet_map.get(int(bb_seat))) is None:
            seat_local_bet_confirmation_needed = True
        if sb_seat is not None and _safe_int(bet_map.get(int(sb_seat))) is None:
            seat_local_bet_confirmation_needed = True
    if seat_local_bet_confirmation_needed:
        trigger_reasons.append("seat_local_bet_confirmation_needed")

    if not trigger_reasons:
        skip_reasons.append("table_anchor_not_needed")
        skip_reasons.append("direct_signal_sufficient")
        rescue_plan: Dict[str, Any] = {
            "need_pot_ocr": False,
            "need_street_ocr": False,
            "need_marker_detection": False,
            "need_action_highlight_scan": False,
            "need_active_presence_scan": False,
            "target_bet_seats": [],
            "full_bet_scan": False,
            "marker_scan_seats": [],
            "action_scan_seats": [],
            "active_scan_seats": [],
            "actionable_trigger_reasons": [],
            "blocked_trigger_reasons": [],
        }
        return False, trigger_reasons, skip_reasons, rescue_plan, _RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE

    target_bet_seats: List[int] = []
    if seat_local_bet_confirmation_needed:
        for seat_no in (bb_seat, sb_seat):
            if seat_no is None:
                continue
            if _safe_int(bet_map.get(int(seat_no))) is None:
                target_bet_seats.append(int(seat_no))
    target_bet_seats = _apply_guarded_seat_limit(target_bet_seats, _MAX_TARGET_BET_SEATS_PER_FRAME)

    actionable_reasons: List[str] = []
    blocked_reasons: List[str] = []

    def _block_trigger(reason: str) -> None:
        if reason not in blocked_reasons:
            blocked_reasons.append(reason)

    if "missing_bb_seat" in trigger_reasons:
        if bool(capabilities.get("can_find_bb_anchor")):
            actionable_reasons.append("missing_bb_seat")
        else:
            _block_trigger("missing_bb_seat")
            skip_reasons.append("no_bb_anchor_possible_skip")

    if "missing_active_seat_anchors" in trigger_reasons:
        if bool(capabilities.get("can_scan_active_presence")):
            actionable_reasons.append("missing_active_seat_anchors")
        else:
            _block_trigger("missing_active_seat_anchors")
            skip_reasons.append("no_active_seat_anchor_possible_skip")

    if "missing_pot_anchor" in trigger_reasons:
        if bool(capabilities.get("can_read_pot")):
            actionable_reasons.append("missing_pot_anchor")
        else:
            _block_trigger("missing_pot_anchor")

    if "direct_actor_weak_or_ambiguous" in trigger_reasons:
        if bool(capabilities.get("can_scan_action_highlight")):
            actionable_reasons.append("direct_actor_weak_or_ambiguous")
        else:
            _block_trigger("direct_actor_weak_or_ambiguous")

    if "seat_local_bet_confirmation_needed" in trigger_reasons:
        if bool(capabilities.get("can_read_seat_bets")) and bool(target_bet_seats):
            actionable_reasons.append("seat_local_bet_confirmation_needed")
        else:
            _block_trigger("seat_local_bet_confirmation_needed")

    marker_scan_seats: List[int] = []
    if "missing_bb_seat" in actionable_reasons:
        marker_scan_seats = _apply_guarded_seat_limit(seat_candidates, _MAX_MARKER_SCAN_SEATS_PER_FRAME)
        if not marker_scan_seats:
            _block_trigger("missing_bb_seat")
            skip_reasons.append("no_bb_anchor_possible_skip")

    action_scan_seats: List[int] = []
    if "direct_actor_weak_or_ambiguous" in actionable_reasons:
        action_scan_seats = _apply_guarded_seat_limit(seat_candidates, _MAX_ACTION_SCAN_SEATS_PER_FRAME)
        if not action_scan_seats:
            _block_trigger("direct_actor_weak_or_ambiguous")

    active_scan_candidates = [seat_no for seat_no in seat_candidates if not bool(active_map.get(int(seat_no), False))]
    active_scan_seats: List[int] = []
    if "missing_active_seat_anchors" in actionable_reasons:
        if not active_scan_candidates:
            active_scan_candidates = list(seat_candidates)
        active_scan_seats = _apply_guarded_seat_limit(active_scan_candidates, _MAX_ACTIVE_SCAN_SEATS_PER_FRAME)
        if not active_scan_seats:
            _block_trigger("missing_active_seat_anchors")
            skip_reasons.append("no_active_seat_anchor_possible_skip")

    actionable_reasons = [reason for reason in actionable_reasons if reason not in blocked_reasons]

    rescue_plan: Dict[str, Any] = {
        "need_pot_ocr": bool("missing_pot_anchor" in actionable_reasons),
        "need_street_ocr": bool(snapshot.get("street") in (None, "") and capabilities.get("can_read_street")),
        "need_marker_detection": bool("missing_bb_seat" in actionable_reasons and bool(marker_scan_seats)),
        "need_action_highlight_scan": bool("direct_actor_weak_or_ambiguous" in actionable_reasons and bool(action_scan_seats)),
        "need_active_presence_scan": bool("missing_active_seat_anchors" in actionable_reasons and bool(active_scan_seats)),
        "target_bet_seats": sorted(set(int(v) for v in target_bet_seats)),
        "full_bet_scan": False,
        "marker_scan_seats": list(marker_scan_seats),
        "action_scan_seats": list(action_scan_seats),
        "active_scan_seats": list(active_scan_seats),
        "actionable_trigger_reasons": list(actionable_reasons),
        "blocked_trigger_reasons": list(blocked_reasons),
        "guardrail_limits": {
            "max_marker_scan_seats": int(_MAX_MARKER_SCAN_SEATS_PER_FRAME),
            "max_action_scan_seats": int(_MAX_ACTION_SCAN_SEATS_PER_FRAME),
            "max_active_scan_seats": int(_MAX_ACTIVE_SCAN_SEATS_PER_FRAME),
            "max_target_bet_seats": int(_MAX_TARGET_BET_SEATS_PER_FRAME),
        },
    }

    expensive_needed = bool(actionable_reasons) and bool(
        rescue_plan.get("need_pot_ocr")
        or rescue_plan.get("need_street_ocr")
        or rescue_plan.get("need_marker_detection")
        or rescue_plan.get("need_action_highlight_scan")
        or rescue_plan.get("need_active_presence_scan")
        or list(rescue_plan.get("target_bet_seats") or [])
    )

    if not expensive_needed:
        if blocked_reasons:
            if "table_anchor_prereq_missing_skip" not in skip_reasons:
                skip_reasons.append("table_anchor_prereq_missing_skip")
            return False, trigger_reasons, skip_reasons, rescue_plan, _RESCUE_OUTCOME_SKIPPED_PREREQ_MISSING
        if "rescue_not_actionable_skip" not in skip_reasons:
            skip_reasons.append("rescue_not_actionable_skip")
        return False, trigger_reasons, skip_reasons, rescue_plan, _RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE

    return True, trigger_reasons, skip_reasons, rescue_plan, ""


def _apply_skip_reasons(snapshot: Dict[str, Any], skip_reasons: Sequence[str]) -> None:
    existing = [str(v) for v in list(snapshot.get("skip_reasons") or []) if str(v).strip()]
    for reason in list(skip_reasons or []):
        text = str(reason or "").strip()
        if text and text not in existing:
            existing.append(text)
    snapshot["skip_reasons"] = existing


def _apply_skip_reasons_with_metrics(
    snapshot: Dict[str, Any],
    skip_reasons: Sequence[str],
    runtime_diag: Optional[Mapping[str, Any]],
) -> None:
    existing_before = set(str(v) for v in list(snapshot.get("skip_reasons") or []) if str(v).strip())
    _apply_skip_reasons(snapshot, skip_reasons)
    existing_after = set(str(v) for v in list(snapshot.get("skip_reasons") or []) if str(v).strip())
    for reason in sorted(existing_after.difference(existing_before)):
        _inc_gating_reason(runtime_diag, str(reason), 1)


def _set_rescue_outcome(
    *,
    snapshot: Dict[str, Any],
    frame_runtime: Dict[str, Any],
    outcome: str,
    runtime_diag: Optional[Mapping[str, Any]],
) -> None:
    text = str(outcome or "").strip()
    if not text:
        return
    frame_runtime["rescue_outcome"] = str(text)
    gating = dict(snapshot.get("gating") or {})
    gating["rescue_outcome"] = str(text)
    snapshot["gating"] = gating
    _inc_rescue_outcome(runtime_diag, str(text), 1)

def _read_numeric_from_roi(
    *,
    image: Any,
    frame_key: str,
    rect: Optional[Rect],
    ocr: Optional[OCREngine],
    runtime_diag: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[int], float]:
    if rect is None or image is None or ocr is None:
        return None, 0.0
    rect_norm = _rect_key(rect)
    if rect_norm is None:
        return None, 0.0

    cache_key = (str(frame_key), rect_norm, "numeric")
    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("ocr_numeric_cache")
        if isinstance(cache, dict) and cache_key in cache:
            _inc_counter(runtime_diag, "ocr_numeric_cache_hits", 1)
            cached = cache.get(cache_key)
            if isinstance(cached, tuple) and len(cached) == 2:
                return cached[0], cached[1]

    crop = _crop_cached(
        image=image,
        frame_key=frame_key,
        rect=rect_norm,
        runtime_diag=runtime_diag,
    )
    if crop is None:
        return None, 0.0
    t0 = time.perf_counter()
    set_context = getattr(ocr, "set_profile_context", None)
    clear_context = getattr(ocr, "clear_profile_context", None)
    if callable(set_context):
        set_context(entity="table_anchor", frame_index=None)
    try:
        ocr_row = ocr.read_text(crop, mode="numeric")
    finally:
        if callable(clear_context):
            clear_context()
    _add_stage_time(runtime_diag, "numeric_ocr_sec", time.perf_counter() - t0)
    _inc_counter(runtime_diag, "ocr_numeric_calls", 1)
    parsed, parse_conf = parse_int(str(ocr_row.text or ""))
    if parsed is None or parsed <= 0:
        result: Tuple[Optional[int], float] = (None, 0.0)
    else:
        conf = max(float(parse_conf or 0.0), float(ocr_row.confidence or 0.0))
        result = (int(parsed), float(round(min(1.0, max(0.0, conf)), 4)))

    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("ocr_numeric_cache")
        if isinstance(cache, dict):
            cache[cache_key] = result
    return result


def _read_text_from_roi(
    *,
    image: Any,
    frame_key: str,
    rect: Optional[Rect],
    ocr: Optional[OCREngine],
    runtime_diag: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, float]:
    if rect is None or image is None or ocr is None:
        return "", 0.0
    rect_norm = _rect_key(rect)
    if rect_norm is None:
        return "", 0.0

    cache_key = (str(frame_key), rect_norm, "text")
    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("ocr_text_cache")
        if isinstance(cache, dict) and cache_key in cache:
            _inc_counter(runtime_diag, "ocr_text_cache_hits", 1)
            cached = cache.get(cache_key)
            if isinstance(cached, tuple) and len(cached) == 2:
                return str(cached[0] or ""), float(cached[1] or 0.0)

    crop = _crop_cached(
        image=image,
        frame_key=frame_key,
        rect=rect_norm,
        runtime_diag=runtime_diag,
    )
    if crop is None:
        return "", 0.0
    t0 = time.perf_counter()
    set_context = getattr(ocr, "set_profile_context", None)
    clear_context = getattr(ocr, "clear_profile_context", None)
    if callable(set_context):
        set_context(entity="table_anchor", frame_index=None)
    try:
        ocr_row = ocr.read_text(crop, mode="text")
    finally:
        if callable(clear_context):
            clear_context()
    _add_stage_time(runtime_diag, "marker_text_ocr_sec", time.perf_counter() - t0)
    _inc_counter(runtime_diag, "ocr_text_calls", 1)
    text = str(ocr_row.text or "").strip()
    conf = float(round(min(1.0, max(0.0, float(ocr_row.confidence or 0.0))), 4))
    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("ocr_text_cache")
        if isinstance(cache, dict):
            cache[cache_key] = (text, conf)
    return text, conf


def _read_presence_score_from_roi(
    *,
    image: Any,
    frame_key: str,
    rect: Optional[Rect],
    runtime_diag: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[bool], float]:
    if rect is None or image is None:
        return None, 0.0
    crop = _crop_cached(
        image=image,
        frame_key=frame_key,
        rect=rect,
        runtime_diag=runtime_diag,
    )
    if crop is None:
        return None, 0.0
    try:
        import cv2
        import numpy as np

        t0 = time.perf_counter()
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        std = float(np.std(gray))
        bright = float(np.mean(gray > 150))
        mean = float(np.mean(gray))
        _add_stage_time(runtime_diag, "presence_detection_sec", time.perf_counter() - t0)
        score = min(1.0, max(0.0, (std / 45.0) + (bright * 0.8)))
        present = bool(mean > 18.0 and (std > 12.0 or bright > 0.05))
        return present, float(round(score, 4))
    except Exception:
        return None, 0.0


def _resolve_marker_seat(
    *,
    marker_name: str,
    candidates: Sequence[Tuple[int, float]],
    issues: List[str],
) -> Tuple[Optional[int], float]:
    if not candidates:
        return None, 0.0
    ordered = sorted(candidates, key=lambda row: float(row[1]), reverse=True)
    top_seat, top_conf = ordered[0]
    if len(ordered) >= 2 and abs(float(top_conf) - float(ordered[1][1])) <= 0.05:
        issues.append(f"conflicting_{marker_name}_anchors")
    return int(top_seat), float(top_conf)


def _extract_marker_candidates(
    *,
    image: Any,
    frame_key: str,
    seat_rois: Mapping[int, Mapping[str, Optional[Rect]]],
    zone_name: str,
    marker_kind: str,
    ocr: Optional[OCREngine],
    runtime_diag: Optional[Mapping[str, Any]] = None,
    seat_filter: Optional[Sequence[int]] = None,
) -> List[Tuple[int, float]]:
    out: List[Tuple[int, float]] = []
    if image is None or ocr is None:
        return out

    scan_source: Sequence[Any]
    if seat_filter is None:
        scan_source = list(seat_rois.keys())
    else:
        scan_source = list(seat_filter)
    scan_seats = {int(seat_no) for seat_no in scan_source if _safe_int(seat_no) is not None}
    cache_key = (str(frame_key), str(zone_name), str(marker_kind), tuple(sorted(scan_seats)))
    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("marker_detection_cache")
        if isinstance(cache, dict) and cache_key in cache:
            _inc_counter(runtime_diag, "marker_detection_cache_hits", 1)
            cached = cache.get(cache_key)
            if isinstance(cached, list):
                return [(int(v[0]), float(v[1])) for v in cached if isinstance(v, tuple) and len(v) == 2]

    t0 = time.perf_counter()
    for seat_no, slot in seat_rois.items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None:
            continue
        if seat_filter is not None and int(seat_idx) not in scan_seats:
            continue
        rect = slot.get(zone_name)
        text, conf = _read_text_from_roi(
            image=image,
            frame_key=frame_key,
            rect=rect,
            ocr=ocr,
            runtime_diag=runtime_diag,
        )
        if not text:
            continue
        kind = _marker_kind(text)
        if kind != marker_kind:
            continue
        out.append((int(seat_idx), max(0.55, float(conf))))
    _add_stage_time(runtime_diag, "marker_detection_sec", time.perf_counter() - t0)
    _inc_counter(runtime_diag, "marker_detection_calls", 1)
    if isinstance(runtime_diag, dict):
        cache = runtime_diag.get("marker_detection_cache")
        if isinstance(cache, dict):
            cache[cache_key] = list(out)
    return out


def _build_snapshot_from_frame(
    *,
    frame: FrameResult,
    frame_pos: int,
    roi_runtime: Mapping[str, Any],
    ocr: Optional[OCREngine],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    seats = list(getattr(frame, "seats", []) or [])

    snapshot: Dict[str, Any] = {
        "merge_frame_pos": int(frame_pos),
        "source_frame_index": _safe_int(getattr(getattr(frame, "parser_meta", object()), "frame_index", None)),
        "bb_seat": None,
        "bb_confidence": 0.0,
        "sb_seat": None,
        "sb_confidence": 0.0,
        "street": None,
        "street_confidence": 0.0,
        "physical_board_street": None,
        "board_confidence": 0.0,
        "board_source": None,
        "board_slots": {},
        "current_pot": None,
        "pot_confidence": 0.0,
        "pot_top_raw_text": "",
        "pot_top_observed_chips": None,
        "pot_top_confidence": 0.0,
        "pot_top_status": "UNAVAILABLE",
        "pot_center_raw_text": "",
        "pot_center_observed_chips": None,
        "pot_center_confidence": 0.0,
        "pot_center_status": "UNAVAILABLE",
        "central_roi_semantic_mode": "ANTE",
        "central_roi_checkpoint_due": False,
        "central_roi_ocr_performed": False,
        "pot_observation_street": None,
        "pot_observation_round_closed": False,
        "bet_amount_by_seat": {},
        "bet_amount_confidence_by_seat": {},
        "action_highlight_seat": None,
        "action_highlight_confidence": 0.0,
        "action_bet_delta_by_seat": {},
        "action_bet_changed_by_seat": {},
        "sizing_candidate_by_seat": {},
        "sizing_raw_text_by_seat": {},
        "sizing_confidence_by_seat": {},
        "sizing_status_by_seat": {},
        "stack_chips_by_seat": {},
        "stack_delta_by_seat": {},
        "stack_observation_state_by_seat": {},
        "stack_confidence_by_seat": {},
        "stack_changed_by_seat": {},
        "stack_ocr_ran_by_seat": {},
        "stack_cache_reused_by_seat": {},
        "seat_state_by_seat": {},
        "seat_status_evidence_by_seat": {},
        "cards_present_by_seat": {},
        "cards_present_confidence_by_seat": {},
        "active_seat_signals": {},
        "showdown_overlay_observations": [],
        "table_visual_events": [],
        "issues": [],
        "skip_reasons": [],
        "gating": {
            "expensive_pass_ran": False,
            "rescue_trigger_reasons": [],
            "skip_reasons": [],
            "used_cached_snapshot": False,
            "rescue_plan": {},
        },
    }

    table_context = getattr(frame, "table_context", None)
    stage = getattr(frame, "stage", None)
    parser_meta = getattr(frame, "parser_meta", None)
    action_bet_debug = dict(getattr(parser_meta, "action_bet_debug", {}) or {})
    snapshot["showdown_overlay_observations"] = [
        row.model_dump() if hasattr(row, "model_dump") else dict(row)
        for row in list(getattr(frame, "showdown_overlays", []) or [])
    ]
    snapshot["table_visual_events"] = [
        row.model_dump() if hasattr(row, "model_dump") else dict(row)
        for row in list(getattr(table_context, "table_visual_events", []) or [])
        if hasattr(row, "model_dump") or isinstance(row, Mapping)
    ]
    physical_board_street = str(
        getattr(table_context, "physical_board_street", "") or ""
    ).strip().lower()
    if physical_board_street in {"preflop", "flop", "turn", "river"}:
        snapshot["physical_board_street"] = physical_board_street
    snapshot["board_confidence"] = float(
        _safe_float(getattr(table_context, "board_confidence", None)) or 0.0
    )
    snapshot["board_source"] = (
        str(getattr(table_context, "board_source", "") or "").strip()
        or None
    )
    snapshot["board_slots"] = deepcopy(
        dict(getattr(table_context, "board_slots", {}) or {})
    )
    for seat_no, delta in dict(action_bet_debug.get("delta_by_seat") or {}).items():
        seat_idx = _safe_int(seat_no)
        value = _safe_float(delta)
        if seat_idx is None or value is None:
            continue
        snapshot["action_bet_delta_by_seat"][int(seat_idx)] = float(value)
        # Threshold is the calibrated mean-delta threshold from the read-only
        # ROI audit.  The signal remains evidence, never an actor selector.
        snapshot["action_bet_changed_by_seat"][int(seat_idx)] = bool(value >= 0.014)
    for seat_no, observation in dict(
        action_bet_debug.get("sizing_observation_by_seat") or {}
    ).items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None or not isinstance(observation, Mapping):
            continue
        candidate = _safe_int(observation.get("numeric_candidate"))
        if candidate is not None and candidate > 0:
            snapshot["sizing_candidate_by_seat"][int(seat_idx)] = int(candidate)
        snapshot["sizing_raw_text_by_seat"][int(seat_idx)] = str(
            observation.get("raw_text") or ""
        )
        snapshot["sizing_confidence_by_seat"][int(seat_idx)] = float(
            _safe_float(observation.get("confidence")) or 0.0
        )
        snapshot["sizing_status_by_seat"][int(seat_idx)] = str(
            observation.get("status") or "UNRESOLVED"
        )
    for seat_no, watch in dict(action_bet_debug.get("stack_watch_by_seat") or {}).items():
        seat_idx = _safe_int(seat_no)
        if seat_idx is None or not isinstance(watch, Mapping):
            continue
        snapshot["stack_confidence_by_seat"][int(seat_idx)] = float(
            _safe_float(watch.get("confidence")) or 0.0
        )
        snapshot["stack_changed_by_seat"][int(seat_idx)] = bool(watch.get("changed"))
        snapshot["stack_ocr_ran_by_seat"][int(seat_idx)] = bool(watch.get("ocr_ran"))
        snapshot["stack_cache_reused_by_seat"][int(seat_idx)] = bool(
            watch.get("cache_reused")
        )

    frame_runtime: Dict[str, Any] = {
        "merge_frame_pos": int(frame_pos),
        "source_frame_index": _safe_int(getattr(getattr(frame, "parser_meta", object()), "frame_index", None)),
        "expensive_pass_ran": False,
        "used_cached_snapshot": False,
        "rescue_trigger_reasons": [],
        "skip_reasons": [],
        "rescue_plan": {},
        "stage_sec": {},
    }
    runtime_diag = roi_runtime.get("_runtime_diag")
    if isinstance(runtime_diag, dict):
        _inc_counter(runtime_diag, "frames_total", 1)

    lightweight_t0 = time.perf_counter()

    pot_chips = _safe_int(getattr(table_context, "pot_top_observed_chips", None))
    if pot_chips is None:
        pot_chips = _safe_int(getattr(table_context, "pot_chips", None))
    if pot_chips is not None and pot_chips > 0:
        snapshot["current_pot"] = int(pot_chips)
        snapshot["pot_confidence"] = float(
            _safe_float(getattr(table_context, "pot_top_confidence", None)) or 0.9
        )
    snapshot["pot_top_raw_text"] = str(
        getattr(table_context, "pot_top_raw_text", None) or ""
    )
    snapshot["pot_top_observed_chips"] = pot_chips
    snapshot["pot_top_confidence"] = float(
        _safe_float(getattr(table_context, "pot_top_confidence", None)) or 0.0
    )
    snapshot["pot_top_status"] = str(
        getattr(table_context, "pot_top_status", "UNAVAILABLE") or "UNAVAILABLE"
    )
    snapshot["pot_center_raw_text"] = str(
        getattr(table_context, "pot_center_raw_text", None) or ""
    )
    snapshot["pot_center_observed_chips"] = _safe_int(
        getattr(table_context, "pot_center_observed_chips", None)
    )
    snapshot["pot_center_confidence"] = float(
        _safe_float(getattr(table_context, "pot_center_confidence", None)) or 0.0
    )
    snapshot["pot_center_status"] = str(
        getattr(table_context, "pot_center_status", "UNAVAILABLE") or "UNAVAILABLE"
    )
    snapshot["central_roi_semantic_mode"] = str(
        getattr(table_context, "central_roi_semantic_mode", "ANTE") or "ANTE"
    )
    snapshot["central_roi_checkpoint_due"] = bool(
        getattr(table_context, "central_roi_checkpoint_due", False)
    )
    snapshot["central_roi_ocr_performed"] = bool(
        getattr(table_context, "central_roi_ocr_performed", False)
    )
    snapshot["pot_observation_street"] = str(
        getattr(table_context, "pot_observation_street", None) or ""
    ).lower() or None
    snapshot["pot_observation_round_closed"] = bool(
        getattr(table_context, "pot_observation_round_closed", False)
    )

    # Poker street is a table/board state, not the tournament stage banner.
    # Prefer the frame parser's monotonic visual street and retain the old
    # stage-code adapter only as compatibility fallback.
    table_street = str(getattr(table_context, "street", "") or "").strip().lower()
    street = (
        table_street
        if table_street in {"preflop", "flop", "turn", "river"}
        else _stage_to_street(getattr(stage, "stage_code", None))
    )
    if street is not None:
        snapshot["street"] = str(street)
        snapshot["street_confidence"] = 0.9 if table_street == street else 0.75

    for seat in seats:
        seat_no = _safe_int(getattr(seat, "seat_no", None))
        if seat_no is None:
            continue
        seat_state = str(getattr(seat, "seat_state", "ACTIVE") or "ACTIVE").upper()
        snapshot["seat_state_by_seat"][int(seat_no)] = seat_state
        status_evidence = dict(getattr(seat, "sitout_evidence", {}) or {})
        if status_evidence:
            snapshot["seat_status_evidence_by_seat"][int(seat_no)] = status_evidence
        stack_value = _safe_int(getattr(seat, "stack_chips", None))
        stack_trusted = bool(getattr(seat, "stack_trusted", False))
        if stack_value is not None and stack_value >= 0 and stack_trusted:
            snapshot["stack_chips_by_seat"][int(seat_no)] = int(stack_value)
            snapshot["stack_observation_state_by_seat"][int(seat_no)] = (
                "VALID_STACK_OBSERVATION"
            )
        elif str(getattr(seat, "stack_state_reason", "") or "") in {
            "stack_overlay_occluded",
            "showdown_overlay_occluded",
        }:
            snapshot["stack_observation_state_by_seat"][int(seat_no)] = (
                "STACK_OVERLAY_CONTAMINATED"
            )
        elif seat_state == "SITOUT":
            snapshot["stack_observation_state_by_seat"][int(seat_no)] = (
                "STACK_SITOUT"
            )
        elif getattr(seat, "stack_visible", None) is False:
            snapshot["stack_observation_state_by_seat"][int(seat_no)] = "STACK_OCCLUDED"
        else:
            snapshot["stack_observation_state_by_seat"][int(seat_no)] = "STACK_UNRESOLVED"
        bet_amount = _seat_bet_amount_from_parsed_seat(seat)
        if bet_amount is not None:
            snapshot["bet_amount_by_seat"][int(seat_no)] = int(bet_amount)
            snapshot["bet_amount_confidence_by_seat"][int(seat_no)] = 0.75

        cards_visible = getattr(seat, "cards_visible", None)
        if cards_visible is not None:
            snapshot["cards_present_by_seat"][int(seat_no)] = bool(cards_visible)
            snapshot["cards_present_confidence_by_seat"][int(seat_no)] = 0.8

        seat_in_hand = getattr(seat, "in_hand", None)
        active_signal = bool((seat_in_hand is True) or (cards_visible is True) or (bet_amount is not None and bet_amount > 0))
        snapshot["active_seat_signals"][int(seat_no)] = bool(active_signal)

    # Chat-line anchors are used as conservative fallback when ROI marker OCR is unavailable.
    chat_anchors = _extract_chat_anchor_signals(frame, seats)
    snapshot["_direct_actor_weak"] = bool(chat_anchors.get("direct_actor_weak"))
    if snapshot["bb_seat"] is None and _safe_int(chat_anchors.get("bb_seat")) is not None:
        snapshot["bb_seat"] = int(_safe_int(chat_anchors.get("bb_seat")) or 0)
        snapshot["bb_confidence"] = max(float(snapshot["bb_confidence"]), float(_safe_float(chat_anchors.get("bb_confidence")) or 0.0))
    if snapshot["sb_seat"] is None and _safe_int(chat_anchors.get("sb_seat")) is not None:
        snapshot["sb_seat"] = int(_safe_int(chat_anchors.get("sb_seat")) or 0)
        snapshot["sb_confidence"] = max(float(snapshot["sb_confidence"]), float(_safe_float(chat_anchors.get("sb_confidence")) or 0.0))

    if snapshot["bb_seat"] is not None and _safe_int(chat_anchors.get("bb_amount")) is not None:
        bb_seat = int(snapshot["bb_seat"])
        if bb_seat not in snapshot["bet_amount_by_seat"]:
            snapshot["bet_amount_by_seat"][bb_seat] = int(_safe_int(chat_anchors.get("bb_amount")) or 0)
            snapshot["bet_amount_confidence_by_seat"][bb_seat] = max(
                float(snapshot["bet_amount_confidence_by_seat"].get(bb_seat, 0.0)),
                0.78,
            )
    if snapshot["sb_seat"] is not None and _safe_int(chat_anchors.get("sb_amount")) is not None:
        sb_seat = int(snapshot["sb_seat"])
        if sb_seat not in snapshot["bet_amount_by_seat"]:
            snapshot["bet_amount_by_seat"][sb_seat] = int(_safe_int(chat_anchors.get("sb_amount")) or 0)
            snapshot["bet_amount_confidence_by_seat"][sb_seat] = max(
                float(snapshot["bet_amount_confidence_by_seat"].get(sb_seat, 0.0)),
                0.78,
            )

    if snapshot["action_highlight_seat"] is None and _safe_int(chat_anchors.get("action_highlight_seat")) is not None:
        snapshot["action_highlight_seat"] = int(_safe_int(chat_anchors.get("action_highlight_seat")) or 0)
        snapshot["action_highlight_confidence"] = max(
            float(snapshot["action_highlight_confidence"]),
            float(_safe_float(chat_anchors.get("action_highlight_confidence")) or 0.0),
        )

    if snapshot["bb_seat"] is None or snapshot["sb_seat"] is None:
        inferred_bb, inferred_bb_conf, inferred_sb, inferred_sb_conf = _infer_blinds_from_bet_map(
            street=snapshot.get("street"),
            bet_amount_by_seat=snapshot.get("bet_amount_by_seat") or {},
            active_seat_signals=snapshot.get("active_seat_signals") or {},
        )
        if snapshot["bb_seat"] is None and inferred_bb is not None:
            snapshot["bb_seat"] = int(inferred_bb)
            snapshot["bb_confidence"] = max(float(snapshot["bb_confidence"]), float(inferred_bb_conf))
            snapshot["issues"].append("bb_seat_inferred_from_bet_amount")
        if snapshot["sb_seat"] is None and inferred_sb is not None:
            snapshot["sb_seat"] = int(inferred_sb)
            snapshot["sb_confidence"] = max(float(snapshot["sb_confidence"]), float(inferred_sb_conf))
            snapshot["issues"].append("sb_seat_inferred_from_bet_amount")
    lightweight_elapsed = time.perf_counter() - lightweight_t0
    frame_runtime["stage_sec"]["lightweight_snapshot_sec"] = float(round(lightweight_elapsed, 6))
    _add_stage_time(runtime_diag, "lightweight_snapshot_sec", lightweight_elapsed)

    global_rois = {
        str(zone): (_rect_key(rect) if rect is not None else None)
        for zone, rect in dict(roi_runtime.get("global") or {}).items()
    }
    seat_rois = _safe_seat_roi_map(roi_runtime)
    snapshot["_global_rois"] = dict(global_rois)
    snapshot["_seat_rois"] = dict(seat_rois)
    snapshot["_ocr_available"] = bool(ocr is not None)

    expensive_needed, trigger_reasons, skip_reasons, rescue_plan, precheck_outcome = _cheap_precheck_for_rescue(snapshot=snapshot)
    frame_runtime["rescue_trigger_reasons"] = list(trigger_reasons)
    frame_runtime["skip_reasons"] = list(skip_reasons)
    frame_runtime["rescue_plan"] = dict(rescue_plan)
    frame_runtime["rescue_outcome"] = str(precheck_outcome or "")

    snapshot["gating"] = {
        "expensive_pass_ran": False,
        "rescue_trigger_reasons": list(trigger_reasons),
        "skip_reasons": list(skip_reasons),
        "used_cached_snapshot": False,
        "rescue_plan": dict(rescue_plan),
        "rescue_outcome": str(precheck_outcome or ""),
    }
    _apply_skip_reasons_with_metrics(snapshot, skip_reasons, runtime_diag)

    has_required_minimum = bool(roi_runtime.get("has_required_minimum"))
    if expensive_needed and not has_required_minimum:
        _apply_skip_reasons_with_metrics(snapshot, ["table_anchor_rescue_skipped_missing_required_config"], runtime_diag)
        frame_runtime["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        _set_rescue_outcome(
            snapshot=snapshot,
            frame_runtime=frame_runtime,
            outcome=_RESCUE_OUTCOME_SKIPPED_PREREQ_MISSING,
            runtime_diag=runtime_diag,
        )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime

    frame_key = _frame_cache_key(frame)
    cache_signature = _snapshot_signature(snapshot, frame_key)
    if expensive_needed and isinstance(runtime_diag, dict):
        snapshot_cache = runtime_diag.get("snapshot_cache")
        if isinstance(snapshot_cache, dict) and cache_signature in snapshot_cache:
            cached_snapshot = deepcopy(snapshot_cache.get(cache_signature))
            if isinstance(cached_snapshot, dict):
                cached_snapshot["merge_frame_pos"] = int(frame_pos)
                cached_snapshot["source_frame_index"] = _safe_int(getattr(getattr(frame, "parser_meta", object()), "frame_index", None))
                issues = [str(v) for v in list(cached_snapshot.get("issues") or []) if str(v)]
                if "anchor_already_cached" not in issues:
                    issues.append("anchor_already_cached")
                cached_snapshot["issues"] = issues
                _apply_skip_reasons_with_metrics(cached_snapshot, ["anchor_already_cached"], runtime_diag)
                cached_snapshot["gating"] = {
                    "expensive_pass_ran": False,
                    "rescue_trigger_reasons": list(trigger_reasons),
                    "skip_reasons": list(cached_snapshot.get("skip_reasons") or []),
                    "used_cached_snapshot": True,
                    "rescue_plan": dict(rescue_plan),
                    "rescue_outcome": _RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE,
                }
                frame_runtime["used_cached_snapshot"] = True
                frame_runtime["skip_reasons"] = list(cached_snapshot.get("skip_reasons") or [])
                frame_runtime["rescue_outcome"] = _RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE
                _inc_counter(runtime_diag, "frames_reused_cached_snapshot", 1)
                cached_snapshot.pop("_direct_actor_weak", None)
                cached_snapshot.pop("_global_rois", None)
                cached_snapshot.pop("_seat_rois", None)
                cached_snapshot.pop("_ocr_available", None)
                _inc_rescue_outcome(runtime_diag, _RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE, 1)
                return cached_snapshot, frame_runtime

    if not expensive_needed:
        _inc_counter(runtime_diag, "frames_skipped_expensive_pass", 1)
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        if precheck_outcome:
            _set_rescue_outcome(
                snapshot=snapshot,
                frame_runtime=frame_runtime,
                outcome=precheck_outcome,
                runtime_diag=runtime_diag,
            )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime

    frame_budget_cap = int(_MAX_HEAVY_RESCUE_FRAMES_PER_CHUNK)
    frames_expensive_already = int((runtime_diag or {}).get("counters", {}).get("frames_expensive_pass_ran", 0) or 0)
    if frames_expensive_already >= frame_budget_cap:
        _apply_skip_reasons_with_metrics(snapshot, ["rescue_chunk_budget_exceeded_skip", "rescue_not_actionable_skip"], runtime_diag)
        _inc_counter(runtime_diag, "frames_skipped_expensive_pass", 1)
        frame_runtime["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        _set_rescue_outcome(
            snapshot=snapshot,
            frame_runtime=frame_runtime,
            outcome=_RESCUE_OUTCOME_SKIPPED_NOT_ACTIONABLE,
            runtime_diag=runtime_diag,
        )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime

    rescue_signature = _rescue_signature(
        snapshot=snapshot,
        trigger_reasons=trigger_reasons,
        rescue_plan=rescue_plan,
    )
    rescue_signature_token = _rescue_signature_token(rescue_signature)
    snapshot["gating"]["rescue_signature"] = str(rescue_signature_token)
    frame_runtime["rescue_signature"] = str(rescue_signature_token)
    if _rescue_signature_cached_no_benefit(runtime_diag, rescue_signature):
        _apply_skip_reasons_with_metrics(snapshot, ["cached_no_benefit_skip"], runtime_diag)
        _inc_counter(runtime_diag, "frames_skipped_expensive_pass", 1)
        frame_runtime["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        _set_rescue_outcome(
            snapshot=snapshot,
            frame_runtime=frame_runtime,
            outcome=_RESCUE_OUTCOME_SKIPPED_CACHED_NO_BENEFIT,
            runtime_diag=runtime_diag,
        )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime

    frame_runtime["expensive_pass_ran"] = True
    snapshot["gating"]["expensive_pass_ran"] = True
    _inc_counter(runtime_diag, "frames_expensive_pass_ran", 1)
    for reason in list(trigger_reasons):
        _inc_gating_reason(runtime_diag, reason, 1)

    image, frame_cache_key = _load_image_cached(
        frame=frame,
        runtime_diag=runtime_diag,
    )
    image_path = str(getattr(getattr(frame, "parser_meta", object()), "image_path", "") or "")
    if not bool(image_path):
        snapshot["issues"].append("frame_image_path_missing")
        _apply_skip_reasons_with_metrics(snapshot, ["table_anchor_rescue_skipped_image_missing"], runtime_diag)
        _register_rescue_signature_result(runtime_diag, rescue_signature, succeeded=False)
        frame_runtime["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        _set_rescue_outcome(
            snapshot=snapshot,
            frame_runtime=frame_runtime,
            outcome=_RESCUE_OUTCOME_ATTEMPTED_INCONCLUSIVE,
            runtime_diag=runtime_diag,
        )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime
    if image is None:
        snapshot["issues"].append("frame_image_load_failed")
        _apply_skip_reasons_with_metrics(snapshot, ["table_anchor_rescue_skipped_image_load_failed"], runtime_diag)
        _register_rescue_signature_result(runtime_diag, rescue_signature, succeeded=False)
        frame_runtime["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
        _set_rescue_outcome(
            snapshot=snapshot,
            frame_runtime=frame_runtime,
            outcome=_RESCUE_OUTCOME_ATTEMPTED_INCONCLUSIVE,
            runtime_diag=runtime_diag,
        )
        snapshot.pop("_direct_actor_weak", None)
        snapshot.pop("_global_rois", None)
        snapshot.pop("_seat_rois", None)
        snapshot.pop("_ocr_available", None)
        return snapshot, frame_runtime

    heavy_t0 = time.perf_counter()
    before_rescue_snapshot = deepcopy(snapshot)
    need_pot_ocr = bool(rescue_plan.get("need_pot_ocr"))
    need_street_ocr = bool(rescue_plan.get("need_street_ocr"))
    need_marker_detection = bool(rescue_plan.get("need_marker_detection"))
    need_action_scan = bool(rescue_plan.get("need_action_highlight_scan"))
    need_active_scan = bool(rescue_plan.get("need_active_presence_scan"))
    target_bet_seats = {
        int(v)
        for v in list(rescue_plan.get("target_bet_seats") or [])
        if _safe_int(v) is not None
    }
    marker_scan_seats = {
        int(v)
        for v in list(rescue_plan.get("marker_scan_seats") or [])
        if _safe_int(v) is not None
    }
    action_scan_seats = {
        int(v)
        for v in list(rescue_plan.get("action_scan_seats") or [])
        if _safe_int(v) is not None
    }
    active_scan_seats = {
        int(v)
        for v in list(rescue_plan.get("active_scan_seats") or [])
        if _safe_int(v) is not None
    }

    if need_pot_ocr and snapshot["current_pot"] is None:
        pot_from_roi, pot_conf = _read_numeric_from_roi(
            image=image,
            frame_key=frame_cache_key,
            rect=global_rois.get("pot_main_value"),
            ocr=ocr,
            runtime_diag=runtime_diag,
        )
        if pot_from_roi is not None:
            snapshot["current_pot"] = int(pot_from_roi)
            snapshot["pot_confidence"] = max(float(snapshot["pot_confidence"]), float(pot_conf), 0.55)

    if need_street_ocr and snapshot["street"] is None:
        street_text, street_conf = _read_text_from_roi(
            image=image,
            frame_key=frame_cache_key,
            rect=global_rois.get("street_indicator_area"),
            ocr=ocr,
            runtime_diag=runtime_diag,
        )
        street_from_roi = _street_from_text(street_text)
        if street_from_roi is not None:
            snapshot["street"] = str(street_from_roi)
            snapshot["street_confidence"] = max(float(snapshot["street_confidence"]), float(street_conf), 0.55)

    for seat_idx in sorted(target_bet_seats):
        if seat_idx in snapshot["bet_amount_by_seat"]:
            continue
        slot = seat_rois.get(int(seat_idx))
        if not isinstance(slot, dict):
            continue
        bet_from_roi, bet_conf = _read_numeric_from_roi(
            image=image,
            frame_key=frame_cache_key,
            rect=slot.get("seat_bet_amount_roi"),
            ocr=ocr,
            runtime_diag=runtime_diag,
        )
        if bet_from_roi is not None:
            snapshot["bet_amount_by_seat"][int(seat_idx)] = int(bet_from_roi)
            snapshot["bet_amount_confidence_by_seat"][int(seat_idx)] = max(float(bet_conf), 0.55)

    if need_active_scan:
        for seat_idx in sorted(active_scan_seats):
            slot = seat_rois.get(int(seat_idx))
            if not isinstance(slot, dict):
                continue
            if seat_idx in snapshot["cards_present_by_seat"]:
                continue
            cards_present, cards_conf = _read_presence_score_from_roi(
                image=image,
                frame_key=frame_cache_key,
                rect=slot.get("seat_cards_presence_roi"),
                runtime_diag=runtime_diag,
            )
            if cards_present is not None:
                snapshot["cards_present_by_seat"][int(seat_idx)] = bool(cards_present)
                snapshot["cards_present_confidence_by_seat"][int(seat_idx)] = max(float(cards_conf), 0.5)
                snapshot["active_seat_signals"][int(seat_idx)] = bool(
                    snapshot["active_seat_signals"].get(int(seat_idx)) or cards_present
                )

    if need_marker_detection:
        bb_candidates = _extract_marker_candidates(
            image=image,
            frame_key=frame_cache_key,
            seat_rois=seat_rois,
            zone_name="seat_bb_marker_roi",
            marker_kind="bb",
            ocr=ocr,
            runtime_diag=runtime_diag,
            seat_filter=sorted(marker_scan_seats),
        )
        sb_candidates = _extract_marker_candidates(
            image=image,
            frame_key=frame_cache_key,
            seat_rois=seat_rois,
            zone_name="seat_sb_marker_roi",
            marker_kind="sb",
            ocr=ocr,
            runtime_diag=runtime_diag,
            seat_filter=sorted(marker_scan_seats),
        )

        bb_seat, bb_conf = _resolve_marker_seat(
            marker_name="bb_seat",
            candidates=bb_candidates,
            issues=snapshot["issues"],
        )
        if bb_seat is not None:
            snapshot["bb_seat"] = int(bb_seat)
            snapshot["bb_confidence"] = float(round(max(0.55, float(bb_conf)), 4))

        sb_seat, sb_conf = _resolve_marker_seat(
            marker_name="sb_seat",
            candidates=sb_candidates,
            issues=snapshot["issues"],
        )
        if sb_seat is not None:
            snapshot["sb_seat"] = int(sb_seat)
            snapshot["sb_confidence"] = float(round(max(0.55, float(sb_conf)), 4))

    if need_action_scan and snapshot["action_highlight_seat"] is None:
        action_candidates: List[Tuple[int, float]] = []
        for seat_no in sorted(action_scan_seats):
            slot = seat_rois.get(int(seat_no))
            if not isinstance(slot, dict):
                continue
            present, score = _read_presence_score_from_roi(
                image=image,
                frame_key=frame_cache_key,
                rect=slot.get("seat_action_highlight_roi"),
                runtime_diag=runtime_diag,
            )
            if present is True and score >= 0.5:
                action_candidates.append((int(seat_no), float(score)))
        if action_candidates:
            action_candidates.sort(key=lambda row: row[1], reverse=True)
            top_seat, top_score = action_candidates[0]
            snapshot["action_highlight_seat"] = int(top_seat)
            snapshot["action_highlight_confidence"] = float(round(max(0.55, float(top_score)), 4))
            if len(action_candidates) >= 2 and abs(float(top_score) - float(action_candidates[1][1])) <= 0.04:
                snapshot["issues"].append("conflicting_action_highlight_anchors")

    if snapshot["bb_seat"] is None or snapshot["sb_seat"] is None:
        inferred_bb, inferred_bb_conf, inferred_sb, inferred_sb_conf = _infer_blinds_from_bet_map(
            street=snapshot.get("street"),
            bet_amount_by_seat=snapshot.get("bet_amount_by_seat") or {},
            active_seat_signals=snapshot.get("active_seat_signals") or {},
        )
        if snapshot["bb_seat"] is None and inferred_bb is not None:
            snapshot["bb_seat"] = int(inferred_bb)
            snapshot["bb_confidence"] = max(float(snapshot["bb_confidence"]), float(inferred_bb_conf))
            if "bb_seat_inferred_from_bet_amount" not in snapshot["issues"]:
                snapshot["issues"].append("bb_seat_inferred_from_bet_amount")
        if snapshot["sb_seat"] is None and inferred_sb is not None:
            snapshot["sb_seat"] = int(inferred_sb)
            snapshot["sb_confidence"] = max(float(snapshot["sb_confidence"]), float(inferred_sb_conf))
            if "sb_seat_inferred_from_bet_amount" not in snapshot["issues"]:
                snapshot["issues"].append("sb_seat_inferred_from_bet_amount")

    heavy_elapsed = time.perf_counter() - heavy_t0
    frame_runtime["stage_sec"]["expensive_rescue_sec"] = float(round(heavy_elapsed, 6))
    _add_stage_time(runtime_diag, "expensive_rescue_sec", heavy_elapsed)

    rescue_succeeded, benefit_codes = _evaluate_rescue_success(
        before_snapshot=before_rescue_snapshot,
        after_snapshot=snapshot,
        rescue_plan=rescue_plan,
    )
    frame_runtime["rescue_benefit_codes"] = list(benefit_codes)
    snapshot["gating"]["rescue_benefit_codes"] = list(benefit_codes)
    _register_rescue_signature_result(runtime_diag, rescue_signature, succeeded=rescue_succeeded)

    if isinstance(runtime_diag, dict):
        snapshot_cache = runtime_diag.get("snapshot_cache")
        if isinstance(snapshot_cache, dict):
            cache_row = deepcopy(snapshot)
            cache_row.pop("_direct_actor_weak", None)
            cache_row.pop("_global_rois", None)
            cache_row.pop("_seat_rois", None)
            cache_row.pop("_ocr_available", None)
            snapshot_cache[cache_signature] = cache_row

    snapshot["gating"]["skip_reasons"] = list(snapshot.get("skip_reasons") or [])
    _set_rescue_outcome(
        snapshot=snapshot,
        frame_runtime=frame_runtime,
        outcome=_RESCUE_OUTCOME_SUCCEEDED if rescue_succeeded else _RESCUE_OUTCOME_ATTEMPTED_INCONCLUSIVE,
        runtime_diag=runtime_diag,
    )
    snapshot.pop("_direct_actor_weak", None)
    snapshot.pop("_global_rois", None)
    snapshot.pop("_seat_rois", None)
    snapshot.pop("_ocr_available", None)
    return snapshot, frame_runtime


def _aggregate_stream_summary(frame_rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = list(frame_rows)
    bb_counter: Counter[int] = Counter()
    sb_counter: Counter[int] = Counter()
    street_counter: Counter[str] = Counter()
    pot_values: List[int] = []
    active_signal_counter: Dict[int, int] = defaultdict(int)
    issues_counter: Counter[str] = Counter()
    skip_reason_counter: Counter[str] = Counter()
    rescue_outcome_counter: Counter[str] = Counter()
    expensive_rescue_frames = 0
    cached_snapshot_frames = 0

    for row in rows:
        bb_seat = _safe_int(row.get("bb_seat"))
        sb_seat = _safe_int(row.get("sb_seat"))
        street = str(row.get("street") or "").strip().lower()
        pot = _safe_int(row.get("current_pot"))
        if bb_seat is not None:
            bb_counter[int(bb_seat)] += 1
        if sb_seat is not None:
            sb_counter[int(sb_seat)] += 1
        if street:
            street_counter[street] += 1
        if pot is not None and pot > 0:
            pot_values.append(int(pot))
        active_map = dict(row.get("active_seat_signals") or {})
        for seat_no, flag in active_map.items():
            seat_idx = _safe_int(seat_no)
            if seat_idx is None:
                continue
            if bool(flag):
                active_signal_counter[int(seat_idx)] += 1
        for issue in list(row.get("issues") or []):
            issues_counter[str(issue)] += 1
        for reason in list(row.get("skip_reasons") or []):
            skip_reason_counter[str(reason)] += 1
        gating = dict(row.get("gating") or {})
        if bool(gating.get("expensive_pass_ran")):
            expensive_rescue_frames += 1
        if bool(gating.get("used_cached_snapshot")):
            cached_snapshot_frames += 1
        rescue_outcome = str(gating.get("rescue_outcome") or "").strip()
        if rescue_outcome:
            rescue_outcome_counter[rescue_outcome] += 1

    summary: Dict[str, Any] = {
        "frames_total": int(len(rows)),
        "frames_with_bb_anchor": int(sum(1 for row in rows if _safe_int(row.get("bb_seat")) is not None)),
        "frames_with_sb_anchor": int(sum(1 for row in rows if _safe_int(row.get("sb_seat")) is not None)),
        "frames_with_pot_anchor": int(sum(1 for row in rows if _safe_int(row.get("current_pot")) is not None)),
        "frames_with_street_anchor": int(sum(1 for row in rows if str(row.get("street") or "").strip())),
        "bb_seat_votes": {int(k): int(v) for k, v in sorted(bb_counter.items())},
        "sb_seat_votes": {int(k): int(v) for k, v in sorted(sb_counter.items())},
        "street_votes": {str(k): int(v) for k, v in sorted(street_counter.items())},
        "active_seat_votes": {int(k): int(v) for k, v in sorted(active_signal_counter.items())},
        "issues_counter": {str(k): int(v) for k, v in sorted(issues_counter.items())},
        "skip_reason_counter": {str(k): int(v) for k, v in sorted(skip_reason_counter.items())},
        "rescue_outcome_counter": {str(k): int(v) for k, v in sorted(rescue_outcome_counter.items())},
        "frames_with_expensive_rescue": int(expensive_rescue_frames),
        "frames_reused_cached_snapshot": int(cached_snapshot_frames),
    }
    if pot_values:
        summary["pot_observed_min"] = int(min(pot_values))
        summary["pot_observed_max"] = int(max(pot_values))
    else:
        summary["pot_observed_min"] = None
        summary["pot_observed_max"] = None
    return summary


def extract_table_anchor_stream(
    frame_results: Sequence[FrameResult],
    *,
    inference_roi_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract normalized table-anchor signals from frame stream."""

    roi_runtime = load_inference_roi_runtime_config(inference_roi_path)
    has_required_minimum = bool(roi_runtime.get("has_required_minimum"))
    roi_issues: List[str] = []
    if not bool(roi_runtime.get("loaded")):
        roi_issues.append("missing_anchor_config:inference_roi_config_not_found")
    for err in list(roi_runtime.get("schema_errors") or []):
        roi_issues.append(f"missing_anchor_config:{err}")
    for err in list(roi_runtime.get("missing_required") or []):
        roi_issues.append(f"missing_anchor_config:{err}")

    ocr: Optional[OCREngine] = None
    try:
        ocr = OCREngine(use_stub=False)
        if not bool(ocr.is_available()):
            ocr = None
    except Exception:
        ocr = None

    runtime_diag = _new_runtime_diag()
    runtime_diag_started = time.perf_counter()

    roi_runtime_local = dict(roi_runtime)
    roi_runtime_local["_runtime_diag"] = runtime_diag

    by_merge_pos: Dict[int, Dict[str, Any]] = {}
    frame_rows: List[Dict[str, Any]] = []
    per_frame_runtime_rows: List[Dict[str, Any]] = []
    for frame_pos, frame in enumerate(list(frame_results or [])):
        frame_t0 = time.perf_counter()
        snapshot, frame_runtime = _build_snapshot_from_frame(
            frame=frame,
            frame_pos=int(frame_pos),
            roi_runtime=roi_runtime_local,
            ocr=ocr,
        )
        frame_elapsed = time.perf_counter() - frame_t0
        frame_runtime["elapsed_sec"] = float(round(frame_elapsed, 6))
        _add_stage_time(runtime_diag, "frame_snapshot_total_sec", frame_elapsed)
        per_frame_runtime_rows.append(frame_runtime)
        if not has_required_minimum:
            snapshot["issues"] = list(snapshot.get("issues") or []) + list(roi_issues or [])
        by_merge_pos[int(frame_pos)] = snapshot
        frame_rows.append(snapshot)

    # Stack OCR is already performed upstream.  Convert consecutive trusted
    # observations into a coarse support/veto signal without requiring exact
    # chip arithmetic or introducing any new OCR work.
    previous_stack_by_seat: Dict[int, int] = {}
    for snapshot in frame_rows:
        deltas: Dict[int, int] = {}
        for seat_no, value in dict(snapshot.get("stack_chips_by_seat") or {}).items():
            seat_idx = int(seat_no)
            chips = int(value)
            if seat_idx in previous_stack_by_seat:
                deltas[seat_idx] = int(chips - previous_stack_by_seat[seat_idx])
                if deltas[seat_idx] == 0:
                    snapshot["stack_observation_state_by_seat"][seat_idx] = (
                        "UNCHANGED_STACK"
                    )
            previous_stack_by_seat[seat_idx] = chips
        snapshot["stack_delta_by_seat"] = deltas

    summary = _aggregate_stream_summary(frame_rows)
    total_elapsed = time.perf_counter() - runtime_diag_started
    stage_sec = {
        str(k): float(round(v, 6))
        for k, v in sorted(dict(runtime_diag.get("stage_sec") or {}).items())
    }
    counters = {
        str(k): int(v)
        for k, v in sorted(dict(runtime_diag.get("counters") or {}).items())
    }
    gating_reason_counts = {
        str(k): int(v)
        for k, v in sorted(dict(runtime_diag.get("gating_reason_counts") or {}).items())
    }
    rescue_outcome_counts = {
        str(k): int(v)
        for k, v in sorted(dict(runtime_diag.get("rescue_outcome_counts") or {}).items())
    }

    heavy_frames = [
        dict(row)
        for row in per_frame_runtime_rows
        if bool(row.get("expensive_pass_ran")) or bool(row.get("used_cached_snapshot"))
    ]
    return {
        "enabled": True,
        "config": {
            "source_path": roi_runtime.get("source_path"),
            "loaded": bool(roi_runtime.get("loaded")),
            "has_required_minimum": bool(has_required_minimum),
            "schema_errors": list(roi_runtime.get("schema_errors") or []),
            "missing_required": list(roi_runtime.get("missing_required") or []),
            "issues": list(roi_issues),
            "ocr_available": bool(ocr is not None),
            "rescue_guardrails": {
                "max_heavy_rescue_frames_per_chunk": int(_MAX_HEAVY_RESCUE_FRAMES_PER_CHUNK),
                "max_signature_attempts": int(_MAX_HEAVY_RESCUE_ATTEMPTS_PER_SIGNATURE),
                "max_signature_inconclusive": int(_MAX_HEAVY_RESCUE_INCONCLUSIVE_PER_SIGNATURE),
                "max_marker_scan_seats_per_frame": int(_MAX_MARKER_SCAN_SEATS_PER_FRAME),
                "max_action_scan_seats_per_frame": int(_MAX_ACTION_SCAN_SEATS_PER_FRAME),
                "max_active_scan_seats_per_frame": int(_MAX_ACTIVE_SCAN_SEATS_PER_FRAME),
                "max_target_bet_seats_per_frame": int(_MAX_TARGET_BET_SEATS_PER_FRAME),
            },
        },
        "by_merge_frame_pos": by_merge_pos,
        "summary": summary,
        "timing": {
            "total_sec": float(round(total_elapsed, 6)),
            "stages_sec": stage_sec,
            "counters": counters,
            "gating_reason_counts": gating_reason_counts,
            "rescue_outcome_counts": rescue_outcome_counts,
            "per_frame_heavy_summary": heavy_frames,
            "per_frame_rescue_summary": [dict(row) for row in per_frame_runtime_rows],
            "per_frame_total_count": int(len(per_frame_runtime_rows)),
            "per_frame_heavy_count": int(len(heavy_frames)),
        },
    }


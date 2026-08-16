#!/usr/bin/env python
"""Interactive manual ROI editor for unified 8-max config.

Targets:
- seat nick (required)
- seat stack (required)
- chat_log (required)
- global context ROIs, including hand_number and ante (optional)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser
from app.roi.manual_table_roi import (
    ALL_SEAT_FIELDS,
    OPTIONAL_SEAT_FIELDS,
    OPTIONAL_GLOBAL_FIELDS,
    SUPPORTED_SEATS,
    extract_chat_rois,
    extract_global_rois,
    extract_nick_rois,
    extract_seat_zone_rois,
    load_manual_table_roi,
    normalize_rect,
    save_manual_table_roi,
)


Rect = Tuple[int, int, int, int]

DEFAULT_OUT = Path("config/manual_roi_8max_1920x1080.json")

TYPE_COLORS = {
    "nick": (0, 255, 0),
    "stack": (0, 200, 255),
    "chat": (255, 0, 255),
    "global": (0, 128, 255),
    "shown_cards": (255, 180, 0),
    "action_bet": (80, 220, 255),
    "showdown_status": (20, 255, 80),
    "showdown_info_bar": (0, 210, 255),
}


@dataclass
class Target:
    scope: str  # seat | chat | global
    key: str
    seat_no: int = 0
    required: bool = False

    @property
    def id(self) -> str:
        if self.scope == "seat":
            return f"seat{self.seat_no}.{self.key}"
        if self.scope == "global":
            return f"global.{self.key}"
        return f"chat.{self.key}"


@dataclass
class DragState:
    mode: str
    start_xy: Tuple[int, int]
    start_rect: Rect


def clamp_rect(rect: Rect, frame_w: int, frame_h: int, min_w: int = 8, min_h: int = 8) -> Rect:
    x1, y1, x2, y2 = normalize_rect(rect)
    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(1, min(frame_w, x2))
    y2 = max(1, min(frame_h, y2))
    if x2 - x1 < min_w:
        x2 = min(frame_w, x1 + min_w)
        x1 = max(0, x2 - min_w)
    if y2 - y1 < min_h:
        y2 = min(frame_h, y1 + min_h)
        y1 = max(0, y2 - min_h)
    return x1, y1, x2, y2


def shift_rect(rect: Rect, dx: int, dy: int, frame_w: int, frame_h: int) -> Rect:
    x1, y1, x2, y2 = rect
    w = x2 - x1
    h = y2 - y1
    x1 = max(0, min(frame_w - w, x1 + dx))
    y1 = max(0, min(frame_h - h, y1 + dy))
    return x1, y1, x1 + w, y1 + h


def resize_centered(rect: Rect, dw: int, dh: int, frame_w: int, frame_h: int) -> Rect:
    x1, y1, x2, y2 = rect
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    w = max(8, (x2 - x1) + dw)
    h = max(8, (y2 - y1) + dh)
    nx1 = cx - (w // 2)
    ny1 = cy - (h // 2)
    return clamp_rect((nx1, ny1, nx1 + w, ny1 + h), frame_w, frame_h)


def _resolve_rect(parser: FrameParser, image, zone, anchor: str = "content") -> Optional[Rect]:
    rect = parser._resolve_roi_rect(image, zone, anchor=anchor)
    if rect is None:
        return None
    return int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])


def load_template_baseline(
    image,
    roi_template_path: str,
    chat_zone_name: str,
) -> Tuple[Dict[int, Dict[str, Optional[Rect]]], Dict[str, Optional[Rect]], Dict[str, Optional[Rect]]]:
    parser = FrameParser(
        roi_template_path=roi_template_path,
        debug_mode=False,
        vision_settings=load_vision_settings(),
    )
    parser._select_roi_template_for_image(image)
    tpl = parser.roi_template
    if tpl is None:
        raise RuntimeError("ROI template is not selected")

    seats: Dict[int, Dict[str, Optional[Rect]]] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        zones = tpl.get_all_seat_zones(seat_no)
        row: Dict[str, Optional[Rect]] = {k: None for k in ALL_SEAT_FIELDS + OPTIONAL_SEAT_FIELDS}
        row["nick"] = _resolve_rect(parser, image, zones.get("name"), anchor="content")
        row["stack"] = _resolve_rect(parser, image, zones.get("stack_chips"), anchor="content")
        seats[seat_no] = row

    chat: Dict[str, Optional[Rect]] = {chat_zone_name: None}
    z = tpl.get_chat_region(chat_zone_name)
    if z is None and chat_zone_name == "chat_log":
        z = tpl.get_chat_region("chat_feed")
    chat[chat_zone_name] = _resolve_rect(parser, image, z, anchor="frame")

    global_rois: Dict[str, Optional[Rect]] = {name: None for name in OPTIONAL_GLOBAL_FIELDS}
    for name in OPTIONAL_GLOBAL_FIELDS:
        zone = tpl.get_global_zone(name)
        if zone is None and name == "pot_value":
            zone = tpl.get_table_region("pot_text_region")
        global_rois[name] = _resolve_rect(parser, image, zone, anchor="frame")
    return seats, chat, global_rois


def write_overlay_and_report(
    image,
    *,
    seats: Dict[int, Dict[str, Optional[Rect]]],
    chat: Dict[str, Optional[Rect]],
    global_rois: Dict[str, Optional[Rect]],
    reference_path: Path,
    config_path: Path,
    out_dir: Path,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas = image.copy()

    rows: List[Dict[str, object]] = []
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        row = seats.get(seat_no) or {}
        out_row: Dict[str, object] = {"seat_no": seat_no}
        for key in ALL_SEAT_FIELDS + OPTIONAL_SEAT_FIELDS:
            rect = row.get(key)
            out_row[key] = rect
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            color = TYPE_COLORS.get(key, TYPE_COLORS["global"])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                canvas,
                f"seat{seat_no}.{key}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        rows.append(out_row)

    for name, rect in sorted(chat.items()):
        if name != "chat_log" or rect is None:
            continue
        x1, y1, x2, y2 = rect
        color = TYPE_COLORS["chat"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"chat.{name}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for name in OPTIONAL_GLOBAL_FIELDS:
        rect = global_rois.get(name)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        color = TYPE_COLORS["global"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"global.{name}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    overlay_path = out_dir / f"{reference_path.stem}_manual_roi_overlay.png"
    cv2.imwrite(str(overlay_path), canvas)
    report = {
        "reference": str(reference_path),
        "manual_roi_path": str(config_path),
        "overlay_path": str(overlay_path),
        "roi_types_added": ["nick", "stack", "chat_log", *OPTIONAL_GLOBAL_FIELDS],
        "required": ["nick", "stack", "chat_log"],
        "optional": list(OPTIONAL_GLOBAL_FIELDS),
        "seats": rows,
        "chat": {"chat_log": chat.get("chat_log")},
        "global": {name: global_rois.get(name) for name in OPTIONAL_GLOBAL_FIELDS},
    }
    report_path = out_dir / "manual_roi_overlay_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return overlay_path, report_path


class ManualROIEditor:
    def __init__(
        self,
        image,
        reference_path: Path,
        out_path: Path,
        overlay_out_dir: Path,
        seats: Dict[int, Dict[str, Optional[Rect]]],
        chat: Dict[str, Optional[Rect]],
        global_rois: Dict[str, Optional[Rect]],
        baseline_seats: Dict[int, Dict[str, Optional[Rect]]],
        baseline_chat: Dict[str, Optional[Rect]],
        baseline_global_rois: Dict[str, Optional[Rect]],
        targets: List[Target],
    ) -> None:
        self.image = image
        self.frame_h, self.frame_w = image.shape[:2]
        self.reference_path = reference_path
        self.out_path = out_path
        self.overlay_out_dir = overlay_out_dir

        self.seats = seats
        self.chat = chat
        self.global_rois = global_rois
        self.baseline_seats = baseline_seats
        self.baseline_chat = baseline_chat
        self.baseline_global_rois = baseline_global_rois
        self.targets = targets
        self.target_index = 0

        self.scale = 1.0
        self.show_help = True
        self.show_grid = False
        self.drag: Optional[DragState] = None
        self.dirty = False
        self.quit_armed = False
        self.last_overlay: Optional[Path] = None
        self.last_report: Optional[Path] = None

    def _current_target(self) -> Target:
        return self.targets[self.target_index]

    def _get_rect(self, target: Target) -> Optional[Rect]:
        if target.scope == "seat":
            return self.seats.get(target.seat_no, {}).get(target.key)
        if target.scope == "global":
            return self.global_rois.get(target.key)
        return self.chat.get(target.key)

    def _set_rect(self, target: Target, rect: Optional[Rect]) -> None:
        if target.scope == "seat":
            self.seats.setdefault(target.seat_no, {k: None for k in ALL_SEAT_FIELDS})[target.key] = rect
        elif target.scope == "global":
            self.global_rois[target.key] = rect
        else:
            self.chat[target.key] = rect

    def _to_image_xy(self, x: int, y: int) -> Tuple[int, int]:
        ix = int(round(x / self.scale))
        iy = int(round(y / self.scale))
        return max(0, min(self.frame_w - 1, ix)), max(0, min(self.frame_h - 1, iy))

    @staticmethod
    def _point_in_rect(x: int, y: int, rect: Rect) -> bool:
        x1, y1, x2, y2 = rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def _resize_handle(self, x: int, y: int, rect: Rect) -> Optional[str]:
        x1, y1, x2, y2 = rect
        d = max(5, int(round(8.0 / max(0.35, self.scale))))
        handles = {
            "tl": (x1, y1), "tr": (x2, y1), "br": (x2, y2), "bl": (x1, y2),
            "tm": ((x1 + x2) // 2, y1), "bm": ((x1 + x2) // 2, y2),
            "ml": (x1, (y1 + y2) // 2), "mr": (x2, (y1 + y2) // 2),
        }
        for name, (hx, hy) in handles.items():
            if abs(x - hx) <= d and abs(y - hy) <= d:
                return name
        return None

    def _apply_resize(self, rect: Rect, handle: str, x: int, y: int) -> Rect:
        x1, y1, x2, y2 = rect
        if "l" in handle:
            x1 = x
        if "r" in handle:
            x2 = x
        if "t" in handle:
            y1 = y
        if "b" in handle:
            y2 = y
        if handle == "tm":
            y1 = y
        if handle == "bm":
            y2 = y
        if handle == "ml":
            x1 = x
        if handle == "mr":
            x2 = x
        return clamp_rect((x1, y1, x2, y2), self.frame_w, self.frame_h)

    def on_mouse(self, event: int, x: int, y: int, flags: int) -> None:
        ix, iy = self._to_image_xy(x, y)
        target = self._current_target()
        rect = self._get_rect(target)

        if event == cv2.EVENT_LBUTTONDOWN:
            if rect is not None:
                handle = self._resize_handle(ix, iy, rect)
                if handle is not None:
                    self.drag = DragState(mode=f"resize:{handle}", start_xy=(ix, iy), start_rect=rect)
                    return
                if self._point_in_rect(ix, iy, rect):
                    self.drag = DragState(mode="move", start_xy=(ix, iy), start_rect=rect)
                    return
            new_rect = clamp_rect((ix, iy, ix + 1, iy + 1), self.frame_w, self.frame_h)
            self._set_rect(target, new_rect)
            self.drag = DragState(mode="draw", start_xy=(ix, iy), start_rect=new_rect)
            self.dirty = True
            return

        if event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            if self.drag.mode == "move":
                dx = ix - self.drag.start_xy[0]
                dy = iy - self.drag.start_xy[1]
                self._set_rect(target, shift_rect(self.drag.start_rect, dx, dy, self.frame_w, self.frame_h))
            elif self.drag.mode.startswith("resize:"):
                handle = self.drag.mode.split(":", 1)[1]
                self._set_rect(target, self._apply_resize(self.drag.start_rect, handle, ix, iy))
            elif self.drag.mode == "draw":
                self._set_rect(target, clamp_rect((self.drag.start_xy[0], self.drag.start_xy[1], ix, iy), self.frame_w, self.frame_h))
            self.dirty = True
            return

        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            self.scale = min(3.0, self.scale * 1.1) if flags > 0 else max(0.35, self.scale / 1.1)

    def _draw_help(self, canvas) -> None:
        lines = [
            "Controls:",
            "  n/p or Tab/Backspace: next/prev ROI target",
            "  Mouse drag: move/resize/draw current ROI",
            "  w/a/s/d or arrows: nudge by 1 px",
            "  W/A/S/D: nudge by 10 px",
            "  j/l: width -/+ | i/k: height -/+",
            "  r: reset current | R: reset all",
            "  +/-: zoom | g: grid | h: help",
            "  Enter/Ctrl+S: save json + overlay report",
            "  q/Esc: quit (double press if unsaved)",
        ]
        x0, y0 = 8, 8
        lh = 18
        pad = 6
        w = 0
        for ln in lines:
            (tw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)
            w = max(w, tw)
        box_w = w + pad * 2
        box_h = lh * len(lines) + pad * 2
        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (255, 255, 255), 1)
        for i, ln in enumerate(lines):
            yy = y0 + pad + 14 + i * lh
            cv2.putText(canvas, ln, (x0 + pad, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)

    def _draw_scene(self):
        canvas = self.image.copy()
        if self.show_grid:
            step = 50
            for x in range(0, self.frame_w, step):
                cv2.line(canvas, (x, 0), (x, self.frame_h), (40, 40, 40), 1)
            for y in range(0, self.frame_h, step):
                cv2.line(canvas, (0, y), (self.frame_w, y), (40, 40, 40), 1)

        current = self._current_target().id
        for idx, target in enumerate(self.targets):
            rect = self._get_rect(target)
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            if target.scope == "chat":
                color = TYPE_COLORS["chat"]
            elif target.scope == "global":
                color = TYPE_COLORS["global"]
            else:
                color = TYPE_COLORS[target.key]
            selected = idx == self.target_index
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if selected else 1)
            label = target.id
            cv2.putText(canvas, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if selected:
                handles = [
                    (x1, y1), (x2, y1), (x2, y2), (x1, y2),
                    ((x1 + x2) // 2, y1), ((x1 + x2) // 2, y2),
                    (x1, (y1 + y2) // 2), (x2, (y1 + y2) // 2),
                ]
                for hx, hy in handles:
                    cv2.rectangle(canvas, (hx - 3, hy - 3), (hx + 3, hy + 3), (255, 255, 255), -1)

        target = self._current_target()
        status = f"target={current} idx={self.target_index + 1}/{len(self.targets)} zoom={self.scale:.2f} dirty={self.dirty}"
        cv2.rectangle(canvas, (0, self.frame_h - 26), (self.frame_w, self.frame_h), (0, 0, 0), -1)
        cv2.putText(canvas, status, (8, self.frame_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if self.last_overlay is not None:
            cv2.putText(
                canvas,
                f"saved: {self.out_path.name} | report: {self.last_report.name if self.last_report else ''}",
                (8, self.frame_h - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 255, 180),
                1,
                cv2.LINE_AA,
            )
        if self.show_help:
            self._draw_help(canvas)

        if abs(self.scale - 1.0) < 1e-6:
            return canvas
        out_w = max(1, int(round(self.frame_w * self.scale)))
        out_h = max(1, int(round(self.frame_h * self.scale)))
        return cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    def _save(self) -> None:
        saved = save_manual_table_roi(self.out_path, seats=self.seats, chat=self.chat, global_rois=self.global_rois)
        overlay, report = write_overlay_and_report(
            self.image,
            seats=self.seats,
            chat=self.chat,
            global_rois=self.global_rois,
            reference_path=self.reference_path,
            config_path=saved,
            out_dir=self.overlay_out_dir,
        )
        self.last_overlay = overlay
        self.last_report = report
        self.dirty = False
        print(f"[saved] config={saved}")
        print(f"[saved] overlay={overlay}")
        print(f"[saved] report={report}")

    def _nudge(self, dx: int, dy: int) -> None:
        target = self._current_target()
        rect = self._get_rect(target)
        if rect is None:
            return
        self._set_rect(target, shift_rect(rect, dx, dy, self.frame_w, self.frame_h))
        self.dirty = True

    def _resize_wh(self, dw: int, dh: int) -> None:
        target = self._current_target()
        rect = self._get_rect(target)
        if rect is None:
            return
        self._set_rect(target, resize_centered(rect, dw, dh, self.frame_w, self.frame_h))
        self.dirty = True

    def _reset_current(self) -> None:
        t = self._current_target()
        if t.scope == "seat":
            self._set_rect(t, self.baseline_seats.get(t.seat_no, {}).get(t.key))
        elif t.scope == "global":
            self._set_rect(t, self.baseline_global_rois.get(t.key))
        else:
            self._set_rect(t, self.baseline_chat.get(t.key))
        self.dirty = True

    def _reset_all(self) -> None:
        self.seats = {k: dict(v) for k, v in self.baseline_seats.items()}
        self.chat = dict(self.baseline_chat)
        self.global_rois = dict(self.baseline_global_rois)
        self.dirty = True

    def _next_target(self, step: int) -> None:
        self.target_index = (self.target_index + step) % len(self.targets)
        self.quit_armed = False

    def run(self) -> int:
        win = "manual_roi_editor"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1600, 900)
        cv2.setMouseCallback(win, lambda e, x, y, f, p: self.on_mouse(e, x, y, f))

        while True:
            cv2.imshow(win, self._draw_scene())
            k = cv2.waitKeyEx(20)
            if k < 0:
                continue
            if k in (27, ord("q")):
                if self.dirty and not self.quit_armed:
                    self.quit_armed = True
                    print("[warn] unsaved changes; press q or Esc again to quit.")
                    continue
                break
            self.quit_armed = False

            if k in (ord("n"), 9):
                self._next_target(1)
                continue
            if k in (ord("p"), 8):
                self._next_target(-1)
                continue
            if k == 2424832:
                self._nudge(-1, 0)
                continue
            if k == 2555904:
                self._nudge(1, 0)
                continue
            if k == 2490368:
                self._nudge(0, -1)
                continue
            if k == 2621440:
                self._nudge(0, 1)
                continue

            if k == ord("h"):
                self.show_help = not self.show_help
            elif k == ord("g"):
                self.show_grid = not self.show_grid
            elif k in (ord("+"), ord("=")):
                self.scale = min(3.0, self.scale * 1.1)
            elif k in (ord("-"), ord("_")):
                self.scale = max(0.35, self.scale / 1.1)
            elif k == ord("w"):
                self._nudge(0, -1)
            elif k == ord("a"):
                self._nudge(-1, 0)
            elif k == ord("s"):
                self._nudge(0, 1)
            elif k == ord("d"):
                self._nudge(1, 0)
            elif k == ord("W"):
                self._nudge(0, -10)
            elif k == ord("A"):
                self._nudge(-10, 0)
            elif k == ord("S"):
                self._nudge(0, 10)
            elif k == ord("D"):
                self._nudge(10, 0)
            elif k == ord("j"):
                self._resize_wh(-2, 0)
            elif k == ord("l"):
                self._resize_wh(2, 0)
            elif k == ord("i"):
                self._resize_wh(0, -2)
            elif k == ord("k"):
                self._resize_wh(0, 2)
            elif k in (10, 13, 19):
                self._save()
            elif k == ord("r"):
                self._reset_current()
            elif k == ord("R"):
                self._reset_all()

        cv2.destroyAllWindows()
        return 0


def build_targets() -> List[Target]:
    targets: List[Target] = []
    for key in ("nick", "stack"):
        for seat_no in range(1, SUPPORTED_SEATS + 1):
            targets.append(Target(scope="seat", key=key, seat_no=seat_no, required=True))
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        targets.append(Target(scope="seat", key="shown_cards", seat_no=seat_no, required=False))
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        targets.append(Target(scope="seat", key="action_bet", seat_no=seat_no, required=False))
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        targets.append(Target(scope="seat", key="showdown_status", seat_no=seat_no, required=False))
        targets.append(Target(scope="seat", key="showdown_info_bar", seat_no=seat_no, required=False))
    targets.append(Target(scope="chat", key="chat_log", required=True))
    for key in OPTIONAL_GLOBAL_FIELDS:
        targets.append(Target(scope="global", key=key, required=False))
    return targets


def merge_loaded(
    seats: Dict[int, Dict[str, Optional[Rect]]],
    chat: Dict[str, Optional[Rect]],
    global_rois: Dict[str, Optional[Rect]],
    loaded_path: Path,
    frame_w: int,
    frame_h: int,
) -> None:
    loaded = load_manual_table_roi(loaded_path)
    nick = extract_nick_rois(loaded)
    seat_zones = extract_seat_zone_rois(loaded)
    chat_loaded = extract_chat_rois(loaded)
    global_loaded = extract_global_rois(loaded)
    for seat_no, rect in nick.items():
        seats.setdefault(seat_no, {k: None for k in ALL_SEAT_FIELDS + OPTIONAL_SEAT_FIELDS})["nick"] = clamp_rect(rect, frame_w, frame_h)
    for seat_no, row in seat_zones.items():
        slot = seats.setdefault(seat_no, {k: None for k in ALL_SEAT_FIELDS + OPTIONAL_SEAT_FIELDS})
        if "stack_chips" in row:
            slot["stack"] = clamp_rect(row["stack_chips"], frame_w, frame_h)
        if "cards_shown" in row:
            slot["shown_cards"] = clamp_rect(row["cards_shown"], frame_w, frame_h)
        if "action_bet" in row:
            slot["action_bet"] = clamp_rect(row["action_bet"], frame_w, frame_h)
    chat_log_rect = chat_loaded.get("chat_log")
    if chat_log_rect is not None:
        chat["chat_log"] = clamp_rect(chat_log_rect, frame_w, frame_h)
    for name, rect in global_loaded.items():
        global_rois[name] = clamp_rect(rect, frame_w, frame_h)


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified manual ROI editor for 8-max parser prep.")
    ap.add_argument("--reference", required=True, help="Path to 1920x1080 reference frame")
    ap.add_argument("--roi-template", default="roi-template-1920x1080.json", help="Template for initial boxes")
    ap.add_argument("--load", default=None, help="Optional existing config path (new or legacy)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Unified output config path")
    ap.add_argument("--overlay-out-dir", default="debug/manual_roi_8max_1920x1080", help="Overlay/report output dir")
    ap.add_argument(
        "--target",
        default=None,
        help="Optional ROI target to focus initially (for example ante or global.ante)",
    )
    args = ap.parse_args()

    reference_path = Path(args.reference)
    image = cv2.imread(str(reference_path))
    if image is None:
        raise FileNotFoundError(reference_path)
    frame_h, frame_w = image.shape[:2]

    seats, chat, global_rois = load_template_baseline(image, args.roi_template, "chat_log")
    load_path = Path(args.load) if args.load else Path(args.out)
    if load_path.exists():
        merge_loaded(seats, chat, global_rois, load_path, frame_w, frame_h)

    # Safety defaults for required fields.
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        slot = seats.setdefault(seat_no, {k: None for k in ALL_SEAT_FIELDS + OPTIONAL_SEAT_FIELDS})
        if slot.get("nick") is None:
            slot["nick"] = clamp_rect((30 * seat_no, 30 * seat_no, 30 * seat_no + 140, 30 * seat_no + 30), frame_w, frame_h)
        if slot.get("stack") is None:
            nick = slot["nick"]
            slot["stack"] = clamp_rect((nick[0], nick[3] + 4, nick[2], nick[3] + 34), frame_w, frame_h)
    if chat.get("chat_log") is None:
        chat["chat_log"] = clamp_rect((frame_w - 420, 40, frame_w - 40, frame_h - 80), frame_w, frame_h)
    for name in OPTIONAL_GLOBAL_FIELDS:
        if global_rois.get(name) is not None:
            continue
        if name == "players_left":
            global_rois[name] = clamp_rect((frame_w // 2 - 30, 150, frame_w // 2 + 30, 190), frame_w, frame_h)
        elif name == "paid_places":
            global_rois[name] = clamp_rect((frame_w - 760, 0, frame_w - 520, 50), frame_w, frame_h)
        elif name == "stage_color_banner":
            global_rois[name] = clamp_rect((frame_w // 2 - 40, 0, frame_w // 2 + 40, 56), frame_w, frame_h)
        elif name == "pot_value":
            global_rois[name] = clamp_rect((frame_w // 2 - 80, frame_h // 2 - 30, frame_w // 2 + 80, frame_h // 2 + 20), frame_w, frame_h)

    targets = build_targets()
    editor = ManualROIEditor(
        image=image,
        reference_path=reference_path,
        out_path=Path(args.out),
        overlay_out_dir=Path(args.overlay_out_dir),
        seats={k: dict(v) for k, v in seats.items()},
        chat=dict(chat),
        global_rois=dict(global_rois),
        baseline_seats={k: dict(v) for k, v in seats.items()},
        baseline_chat=dict(chat),
        baseline_global_rois=dict(global_rois),
        targets=targets,
    )
    if args.target:
        requested_target = str(args.target)
        if "." not in requested_target:
            requested_target = f"global.{requested_target}"
        matching_indexes = [idx for idx, target in enumerate(targets) if target.id == requested_target]
        if not matching_indexes:
            valid_targets = ", ".join(target.id for target in targets)
            raise ValueError(f"Unknown ROI target {args.target!r}; valid targets: {valid_targets}")
        editor.target_index = matching_indexes[0]
    print(f"[manual-roi] reference={reference_path}")
    print(f"[manual-roi] load={load_path} (exists={load_path.exists()})")
    print(f"[manual-roi] out={args.out}")
    print(f"[manual-roi] mode=manual target={editor._current_target().id}")
    print("[manual-roi] Press 'h' for controls.")
    return editor.run()


if __name__ == "__main__":
    raise SystemExit(main())

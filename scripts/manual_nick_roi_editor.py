#!/usr/bin/env python
"""Interactive manual ROI editor for nick boxes (classic 8-max, 1920x1080)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import load_vision_settings
from app.parsers.frame_parser import FrameParser
from app.roi.manual_nick_roi import (
    DEFAULT_MANUAL_NICK_ROI_PATH,
    SUPPORTED_SEATS,
    load_manual_nick_roi,
    normalize_rect,
    save_manual_nick_roi,
)


Rect = Tuple[int, int, int, int]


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
    nx2 = nx1 + w
    ny2 = ny1 + h
    return clamp_rect((nx1, ny1, nx2, ny2), frame_w, frame_h)


def load_template_nick_rois(image, roi_template_path: str) -> Dict[int, Rect]:
    parser = FrameParser(
        roi_template_path=roi_template_path,
        debug_mode=False,
        vision_settings=load_vision_settings(),
    )
    parser._select_roi_template_for_image(image)
    tpl = parser.roi_template
    if tpl is None:
        raise RuntimeError("ROI template is not selected")

    out: Dict[int, Rect] = {}
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        zones = tpl.get_all_seat_zones(seat_no)
        roi = zones.get("name")
        rect = parser._resolve_roi_rect(image, roi, anchor="content")
        if rect is None:
            continue
        out[seat_no] = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    return out


def write_overlay(
    image,
    rois: Dict[int, Rect],
    reference_path: Path,
    manual_roi_path: Path,
    out_dir: Path,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    rows = []
    for seat_no in range(1, SUPPORTED_SEATS + 1):
        rect = rois.get(seat_no)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        color = (0, 255, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            overlay,
            f"seat{seat_no} [{x1},{y1},{x2},{y2}]",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        rows.append(
            {
                "seat_no": seat_no,
                "rect": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1},
            }
        )

    overlay_path = out_dir / f"{reference_path.stem}_manual_nick_roi_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    report = {
        "reference": str(reference_path),
        "manual_roi_path": str(manual_roi_path),
        "overlay_path": str(overlay_path),
        "seats": rows,
        "seats_drawn": len(rows),
    }
    report_path = out_dir / "manual_nick_roi_overlay_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return overlay_path, report_path


@dataclass
class DragState:
    mode: str
    seat_no: int
    start_xy: Tuple[int, int]
    start_rect: Rect


class ManualNickROIEditor:
    def __init__(
        self,
        image,
        reference_path: Path,
        rois: Dict[int, Rect],
        baseline: Dict[int, Rect],
        out_path: Path,
        overlay_out_dir: Path,
        window_name: str = "manual_nick_roi_editor",
    ):
        self.image = image
        self.frame_h, self.frame_w = image.shape[:2]
        self.reference_path = reference_path
        self.rois = dict(rois)
        self.baseline = dict(baseline)
        self.out_path = out_path
        self.overlay_out_dir = overlay_out_dir
        self.window_name = window_name

        self.selected_seat = 1
        self.scale = 1.0
        self.show_grid = False
        self.show_help = True
        self.drag: Optional[DragState] = None
        self.dirty = False
        self.quit_armed = False
        self.last_save_overlay: Optional[Path] = None
        self.last_save_report: Optional[Path] = None

    def _to_image_xy(self, x: int, y: int) -> Tuple[int, int]:
        ix = int(round(x / self.scale))
        iy = int(round(y / self.scale))
        ix = max(0, min(self.frame_w - 1, ix))
        iy = max(0, min(self.frame_h - 1, iy))
        return ix, iy

    @staticmethod
    def _point_in_rect(x: int, y: int, rect: Rect) -> bool:
        x1, y1, x2, y2 = rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def _resize_handle(self, x: int, y: int, rect: Rect) -> Optional[str]:
        x1, y1, x2, y2 = rect
        d = max(5, int(round(8.0 / max(0.35, self.scale))))
        handles = {
            "tl": (x1, y1),
            "tr": (x2, y1),
            "br": (x2, y2),
            "bl": (x1, y2),
            "tm": ((x1 + x2) // 2, y1),
            "bm": ((x1 + x2) // 2, y2),
            "ml": (x1, (y1 + y2) // 2),
            "mr": (x2, (y1 + y2) // 2),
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

    def _pick_seat_by_point(self, x: int, y: int) -> Optional[int]:
        for seat_no in range(1, SUPPORTED_SEATS + 1):
            rect = self.rois.get(seat_no)
            if rect is None:
                continue
            if self._point_in_rect(x, y, rect):
                return seat_no
        return None

    def on_mouse(self, event: int, x: int, y: int, flags: int) -> None:
        ix, iy = self._to_image_xy(x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            hit_seat = self._pick_seat_by_point(ix, iy)
            if hit_seat is not None:
                self.selected_seat = hit_seat
            rect = self.rois.get(self.selected_seat)
            if rect is None:
                return
            handle = self._resize_handle(ix, iy, rect)
            if handle is not None:
                self.drag = DragState(mode=f"resize:{handle}", seat_no=self.selected_seat, start_xy=(ix, iy), start_rect=rect)
                return
            if self._point_in_rect(ix, iy, rect):
                self.drag = DragState(mode="move", seat_no=self.selected_seat, start_xy=(ix, iy), start_rect=rect)
                return
            self.drag = DragState(mode="draw", seat_no=self.selected_seat, start_xy=(ix, iy), start_rect=(ix, iy, ix + 1, iy + 1))
            self.rois[self.selected_seat] = self.drag.start_rect
            self.dirty = True
            return

        if event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            drag = self.drag
            if drag.mode == "move":
                dx = ix - drag.start_xy[0]
                dy = iy - drag.start_xy[1]
                self.rois[drag.seat_no] = shift_rect(drag.start_rect, dx, dy, self.frame_w, self.frame_h)
            elif drag.mode.startswith("resize:"):
                handle = drag.mode.split(":", 1)[1]
                self.rois[drag.seat_no] = self._apply_resize(drag.start_rect, handle, ix, iy)
            elif drag.mode == "draw":
                self.rois[drag.seat_no] = clamp_rect((drag.start_xy[0], drag.start_xy[1], ix, iy), self.frame_w, self.frame_h)
            self.dirty = True
            return

        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            if flags > 0:
                self.scale = min(3.0, self.scale * 1.1)
            else:
                self.scale = max(0.35, self.scale / 1.1)

    def _draw_help(self, canvas) -> None:
        lines = [
            "Controls:",
            "  Mouse drag: move / resize / draw selected seat box",
            "  1..8: select seat | n/p: next/prev seat",
            "  w/a/s/d: move by 1 px | W/A/S/D: move by 10 px",
            "  Arrow keys: move by 1 px",
            "  j/l: width -/+ | i/k: height -/+",
            "  +/-: zoom in/out | mouse wheel: zoom",
            "  g: toggle grid | h: toggle help",
            "  r: reset current seat | R: reset all",
            "  Enter or Ctrl+S: save json + diagnostic overlay",
            "  q or Esc: quit (double press if unsaved)",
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
                cv2.line(canvas, (x, 0), (x, self.frame_h), (42, 42, 42), 1)
            for y in range(0, self.frame_h, step):
                cv2.line(canvas, (0, y), (self.frame_w, y), (42, 42, 42), 1)

        for seat_no in range(1, SUPPORTED_SEATS + 1):
            rect = self.rois.get(seat_no)
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            selected = seat_no == self.selected_seat
            color = (0, 255, 0) if selected else (0, 180, 255)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if selected else 2)
            txt = f"seat{seat_no} [{x1},{y1},{x2},{y2}] {x2-x1}x{y2-y1}"
            cv2.putText(canvas, txt, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            if selected:
                handles = [
                    (x1, y1),
                    (x2, y1),
                    (x2, y2),
                    (x1, y2),
                    ((x1 + x2) // 2, y1),
                    ((x1 + x2) // 2, y2),
                    (x1, (y1 + y2) // 2),
                    (x2, (y1 + y2) // 2),
                ]
                for hx, hy in handles:
                    cv2.rectangle(canvas, (hx - 3, hy - 3), (hx + 3, hy + 3), (255, 255, 255), -1)

        status = f"selected=seat{self.selected_seat} zoom={self.scale:.2f} dirty={self.dirty}"
        cv2.rectangle(canvas, (0, self.frame_h - 26), (self.frame_w, self.frame_h), (0, 0, 0), -1)
        cv2.putText(canvas, status, (8, self.frame_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        if self.last_save_overlay is not None:
            msg = f"saved: {self.out_path} | overlay: {self.last_save_overlay}"
            cv2.putText(canvas, msg, (8, self.frame_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 255, 180), 1, cv2.LINE_AA)

        if self.show_help:
            self._draw_help(canvas)

        if abs(self.scale - 1.0) < 1e-6:
            return canvas
        out_w = max(1, int(round(self.frame_w * self.scale)))
        out_h = max(1, int(round(self.frame_h * self.scale)))
        return cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    def _save(self) -> None:
        saved = save_manual_nick_roi(self.out_path, self.rois)
        overlay_path, report_path = write_overlay(
            image=self.image,
            rois=self.rois,
            reference_path=self.reference_path,
            manual_roi_path=saved,
            out_dir=self.overlay_out_dir,
        )
        self.last_save_overlay = overlay_path
        self.last_save_report = report_path
        self.dirty = False
        print(f"[saved] manual_roi={saved}")
        print(f"[saved] overlay={overlay_path}")
        print(f"[saved] report={report_path}")

    def _nudge(self, dx: int, dy: int) -> None:
        rect = self.rois.get(self.selected_seat)
        if rect is None:
            return
        self.rois[self.selected_seat] = shift_rect(rect, dx, dy, self.frame_w, self.frame_h)
        self.dirty = True

    def _resize_wh(self, dw: int, dh: int) -> None:
        rect = self.rois.get(self.selected_seat)
        if rect is None:
            return
        self.rois[self.selected_seat] = resize_centered(rect, dw, dh, self.frame_w, self.frame_h)
        self.dirty = True

    def run(self) -> int:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1600, 900)
        cv2.setMouseCallback(self.window_name, lambda e, x, y, f, p: self.on_mouse(e, x, y, f))

        while True:
            frame = self._draw_scene()
            cv2.imshow(self.window_name, frame)
            k = cv2.waitKeyEx(20)
            if k < 0:
                continue

            if ord("1") <= k <= ord("8"):
                self.selected_seat = int(chr(k))
                self.quit_armed = False
                continue

            if k in (27, ord("q")):
                if self.dirty and not self.quit_armed:
                    self.quit_armed = True
                    print("[warn] unsaved changes; press q or Esc again to quit.")
                    continue
                break

            self.quit_armed = False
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
            elif k == ord("n"):
                self.selected_seat = 1 if self.selected_seat >= SUPPORTED_SEATS else self.selected_seat + 1
            elif k == ord("p"):
                self.selected_seat = SUPPORTED_SEATS if self.selected_seat <= 1 else self.selected_seat - 1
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
            elif k in (10, 13, 19):
                self._save()
            elif k == ord("j"):
                self._resize_wh(-2, 0)
            elif k == ord("l"):
                self._resize_wh(2, 0)
            elif k == ord("i"):
                self._resize_wh(0, -2)
            elif k == ord("k"):
                self._resize_wh(0, 2)
            elif k == ord("r"):
                if self.selected_seat in self.baseline:
                    self.rois[self.selected_seat] = self.baseline[self.selected_seat]
                    self.dirty = True
            elif k == ord("R"):
                self.rois = dict(self.baseline)
                self.dirty = True

        cv2.destroyAllWindows()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="Path to 1920x1080 reference frame image")
    ap.add_argument("--roi-template", default="roi-template-v2.json", help="ROI template path for initial boxes")
    ap.add_argument("--load", default=None, help="Load initial manual ROI json (default: --out if exists)")
    ap.add_argument("--out", default=str(DEFAULT_MANUAL_NICK_ROI_PATH), help="Save path for manual ROI json")
    ap.add_argument("--overlay-out-dir", default="debug/manual_nick_roi_8max_1920x1080", help="Where to save overlay after save")
    args = ap.parse_args()

    reference_path = Path(args.reference)
    image = cv2.imread(str(reference_path))
    if image is None:
        raise FileNotFoundError(reference_path)

    out_path = Path(args.out)
    load_path = Path(args.load) if args.load else out_path

    base_rois = load_template_nick_rois(image, args.roi_template)
    manual_rois = load_manual_nick_roi(load_path)

    rois: Dict[int, Rect] = dict(base_rois)
    for seat_no, rect in manual_rois.items():
        rois[seat_no] = clamp_rect(rect, image.shape[1], image.shape[0])

    for seat_no in range(1, SUPPORTED_SEATS + 1):
        if seat_no not in rois:
            rois[seat_no] = clamp_rect((20 * seat_no, 20 * seat_no, 20 * seat_no + 140, 20 * seat_no + 30), image.shape[1], image.shape[0])

    baseline = dict(rois)
    editor = ManualNickROIEditor(
        image=image,
        reference_path=reference_path,
        rois=rois,
        baseline=baseline,
        out_path=out_path,
        overlay_out_dir=Path(args.overlay_out_dir),
    )
    print(f"[manual-roi] reference={reference_path}")
    print(f"[manual-roi] load={load_path} (exists={load_path.exists()})")
    print(f"[manual-roi] save={out_path}")
    print("[manual-roi] Press 'h' for controls.")
    return editor.run()


if __name__ == "__main__":
    raise SystemExit(main())

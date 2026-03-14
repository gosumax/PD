#!/usr/bin/env python
"""Interactive editor for manual chat blocks config."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.roi.chat_blocks import (
    ChatBlock,
    DEFAULT_CHAT_BLOCKS_CONFIG_PATH,
    build_chat_blocks_template,
    load_chat_blocks_config,
    save_chat_blocks_config,
)
from app.roi.manual_table_roi import DEFAULT_MANUAL_TABLE_ROI_PATH, extract_chat_rois, load_manual_table_roi


Rect = Tuple[int, int, int, int]


@dataclass
class DragState:
    mode: str
    start_xy: Tuple[int, int]
    start_rect: Rect


def normalize_rect(rect: Rect) -> Rect:
    x1, y1, x2, y2 = rect
    nx1, nx2 = (x1, x2) if x1 <= x2 else (x2, x1)
    ny1, ny2 = (y1, y2) if y1 <= y2 else (y2, y1)
    return int(nx1), int(ny1), int(nx2), int(ny2)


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
    return int(x1), int(y1), int(x2), int(y2)


def load_reference_frame(image_path: Optional[str], video_path: Optional[str], time_sec: float) -> Tuple[Path, Any]:
    if image_path:
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"image not found: {p}")
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"cannot read image: {p}")
        return p, img

    if not video_path:
        raise ValueError("either --image or --video is required")

    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"video not found: {vp}")
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {vp}")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(max(0.0, time_sec)) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"cannot read frame at {time_sec:.3f}s from {vp}")
    return vp, frame


class ChatBlocksEditor:
    def __init__(
        self,
        *,
        image,
        config_path: Path,
        reference_resolution: Tuple[int, int],
        chat_roi: Optional[Rect],
        blocks: List[ChatBlock],
        template_block_height: int,
        template_block_gap: int,
        template_min_blocks: int,
    ) -> None:
        self.image = image
        self.frame_h, self.frame_w = image.shape[:2]
        self.config_path = config_path
        self.reference_resolution = reference_resolution
        self.chat_roi = chat_roi
        self.blocks: List[ChatBlock] = sorted(list(blocks), key=lambda b: (int(b.order_index), int(b.y1), str(b.block_id)))
        self.template_block_height = int(template_block_height)
        self.template_block_gap = int(template_block_gap)
        self.template_min_blocks = int(template_min_blocks)

        self.index = 0
        self.scale = 1.0
        self.show_help = True
        self.show_grid = False
        self.drag: Optional[DragState] = None
        self.dirty = False
        self.quit_armed = False
        self.window_name = "manual_chat_blocks_editor"

    def _current_block(self) -> Optional[ChatBlock]:
        if not self.blocks:
            return None
        self.index = max(0, min(self.index, len(self.blocks) - 1))
        return self.blocks[self.index]

    def _set_current_rect(self, rect: Rect) -> None:
        block = self._current_block()
        if block is None:
            return
        x1, y1, x2, y2 = clamp_rect(rect, self.frame_w, self.frame_h)
        self.blocks[self.index] = ChatBlock(
            block_id=str(block.block_id),
            x1=int(x1),
            y1=int(y1),
            x2=int(x2),
            y2=int(y2),
            order_index=int(block.order_index),
        )
        self.dirty = True

    def _to_image_xy(self, x: int, y: int) -> Tuple[int, int]:
        ix = int(round(float(x) / max(0.35, self.scale)))
        iy = int(round(float(y) / max(0.35, self.scale)))
        return max(0, min(self.frame_w - 1, ix)), max(0, min(self.frame_h - 1, iy))

    def _draw(self):
        canvas = self.image.copy()
        if self.show_grid:
            for x in range(0, self.frame_w, 50):
                cv2.line(canvas, (x, 0), (x, self.frame_h), (32, 32, 32), 1)
            for y in range(0, self.frame_h, 50):
                cv2.line(canvas, (0, y), (self.frame_w, y), (32, 32, 32), 1)

        if self.chat_roi is not None:
            x1, y1, x2, y2 = self.chat_roi
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(canvas, "chat_roi", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)

        for idx, block in enumerate(self.blocks):
            color = (0, 200, 255) if idx == self.index else (120, 120, 120)
            thickness = 2 if idx == self.index else 1
            cv2.rectangle(canvas, (int(block.x1), int(block.y1)), (int(block.x2), int(block.y2)), color, thickness)
            label = f"{idx + 1:02d}:{block.block_id}"
            cv2.putText(
                canvas,
                label,
                (int(block.x1), max(16, int(block.y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

        status = f"blocks={len(self.blocks)} idx={self.index + 1 if self.blocks else 0} scale={self.scale:.2f} dirty={int(self.dirty)}"
        cv2.rectangle(canvas, (0, 0), (self.frame_w, 28), (0, 0, 0), -1)
        cv2.putText(canvas, status, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

        if self.show_help:
            lines = [
                "n/p: next/prev block | mouse drag: move/redraw current",
                "Shift+W/A/S/D: move 10 px | arrows: move 1 px | IJKL: resize",
                "t: regenerate template from chat_roi | s/Enter: save | h: help | g: grid | q/Esc: quit",
            ]
            x0, y0 = 8, 34
            h = 18 * len(lines) + 8
            cv2.rectangle(canvas, (x0, y0), (self.frame_w - 8, y0 + h), (0, 0, 0), -1)
            cv2.rectangle(canvas, (x0, y0), (self.frame_w - 8, y0 + h), (255, 255, 255), 1)
            for i, line in enumerate(lines):
                cv2.putText(canvas, line, (x0 + 6, y0 + 18 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 230, 230), 1, cv2.LINE_AA)

        if abs(self.scale - 1.0) > 1e-3:
            disp = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_LINEAR)
        else:
            disp = canvas
        return disp

    def on_mouse(self, event: int, x: int, y: int, flags: int, _userdata=None) -> None:
        block = self._current_block()
        if block is None:
            return
        ix, iy = self._to_image_xy(x, y)
        rect = (int(block.x1), int(block.y1), int(block.x2), int(block.y2))

        if event == cv2.EVENT_LBUTTONDOWN:
            x1, y1, x2, y2 = rect
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                self.drag = DragState(mode="move", start_xy=(ix, iy), start_rect=rect)
            else:
                self.drag = DragState(mode="draw", start_xy=(ix, iy), start_rect=(ix, iy, ix + 1, iy + 1))
                self._set_current_rect((ix, iy, ix + 1, iy + 1))
            return

        if event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            if self.drag.mode == "move":
                dx = ix - int(self.drag.start_xy[0])
                dy = iy - int(self.drag.start_xy[1])
                sx1, sy1, sx2, sy2 = self.drag.start_rect
                self._set_current_rect((sx1 + dx, sy1 + dy, sx2 + dx, sy2 + dy))
            elif self.drag.mode == "draw":
                self._set_current_rect((self.drag.start_xy[0], self.drag.start_xy[1], ix, iy))
            return

        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            self.scale = min(3.0, self.scale * 1.1) if flags > 0 else max(0.35, self.scale / 1.1)

    def _regen_template(self) -> None:
        if self.chat_roi is None:
            return
        blocks = build_chat_blocks_template(
            chat_roi=self.chat_roi,
            block_height=self.template_block_height,
            block_gap=self.template_block_gap,
            min_blocks=self.template_min_blocks,
        )
        if not blocks:
            return
        self.blocks = list(blocks)
        self.index = 0
        self.dirty = True

    def _save(self) -> None:
        save_chat_blocks_config(
            self.config_path,
            blocks=self.blocks,
            resolution=(int(self.reference_resolution[0]), int(self.reference_resolution[1])),
            chat_roi=self.chat_roi,
        )
        self.dirty = False
        self.quit_armed = False
        print(f"saved: {self.config_path}")

    def run(self) -> int:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)

        while True:
            cv2.imshow(self.window_name, self._draw())
            key = int(cv2.waitKeyEx(30))
            if key == -1:
                continue

            if key in (ord("n"), 9):
                if self.blocks:
                    self.index = (self.index + 1) % len(self.blocks)
                self.quit_armed = False
            elif key in (ord("p"), 8):
                if self.blocks:
                    self.index = (self.index - 1) % len(self.blocks)
                self.quit_armed = False
            elif key in (ord("h"),):
                self.show_help = not self.show_help
            elif key in (ord("g"),):
                self.show_grid = not self.show_grid
            elif key in (ord("t"),):
                self._regen_template()
            elif key in (ord("s"), 13):
                self._save()
            elif key in (ord("+"), ord("=")):
                self.scale = min(3.0, self.scale * 1.1)
            elif key in (ord("-"), ord("_")):
                self.scale = max(0.35, self.scale / 1.1)
            elif key in (27, ord("q")):
                if self.dirty and not self.quit_armed:
                    self.quit_armed = True
                    print("unsaved changes: press q/Esc again to quit without saving")
                else:
                    break
            else:
                block = self._current_block()
                if block is None:
                    continue
                x1, y1, x2, y2 = int(block.x1), int(block.y1), int(block.x2), int(block.y2)
                if key == 81:  # left
                    self._set_current_rect((x1 - 1, y1, x2 - 1, y2))
                elif key == 83:  # right
                    self._set_current_rect((x1 + 1, y1, x2 + 1, y2))
                elif key == 82:  # up
                    self._set_current_rect((x1, y1 - 1, x2, y2 - 1))
                elif key == 84:  # down
                    self._set_current_rect((x1, y1 + 1, x2, y2 + 1))
                elif key == ord("A"):
                    self._set_current_rect((x1 - 10, y1, x2 - 10, y2))
                elif key == ord("D"):
                    self._set_current_rect((x1 + 10, y1, x2 + 10, y2))
                elif key == ord("W"):
                    self._set_current_rect((x1, y1 - 10, x2, y2 - 10))
                elif key == ord("S"):
                    self._set_current_rect((x1, y1 + 10, x2, y2 + 10))
                elif key == ord("j"):
                    self._set_current_rect((x1, y1, x2 - 6, y2))
                elif key == ord("l"):
                    self._set_current_rect((x1, y1, x2 + 6, y2))
                elif key == ord("i"):
                    self._set_current_rect((x1, y1, x2, y2 - 6))
                elif key == ord("k"):
                    self._set_current_rect((x1, y1, x2, y2 + 6))

        cv2.destroyWindow(self.window_name)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Manual chat blocks editor.")
    ap.add_argument("--image", default="", help="Path to reference image (preferred).")
    ap.add_argument("--video", default="", help="Optional video path if --image is not provided.")
    ap.add_argument("--time-sec", type=float, default=0.0, help="Video timestamp for frame capture.")
    ap.add_argument("--manual-roi-path", default=str(DEFAULT_MANUAL_TABLE_ROI_PATH), help="Unified manual ROI config.")
    ap.add_argument("--chat-blocks-config", default=str(DEFAULT_CHAT_BLOCKS_CONFIG_PATH), help="Chat blocks config path.")
    ap.add_argument("--block-height", type=int, default=30, help="Template block height.")
    ap.add_argument("--block-gap", type=int, default=2, help="Template block gap.")
    ap.add_argument("--min-blocks", type=int, default=20, help="Template min block count.")
    args = ap.parse_args()

    reference_path, image = load_reference_frame(
        image_path=str(args.image or "").strip() or None,
        video_path=str(args.video or "").strip() or None,
        time_sec=float(args.time_sec),
    )
    frame_h, frame_w = image.shape[:2]

    manual = load_manual_table_roi(str(args.manual_roi_path))
    chat_rois = extract_chat_rois(manual)
    chat_roi = chat_rois.get("chat_log")
    if chat_roi is None:
        raise RuntimeError(f"chat.chat_log is missing in manual ROI config: {args.manual_roi_path}")

    cfg = load_chat_blocks_config(str(args.chat_blocks_config))
    blocks = list(cfg.get("blocks") or [])
    errors = list(cfg.get("errors") or [])
    resolution = dict(cfg.get("resolution") or {})
    ref_resolution = (
        int(resolution.get("width") or frame_w),
        int(resolution.get("height") or frame_h),
    )
    if not blocks:
        blocks = build_chat_blocks_template(
            chat_roi=chat_roi,
            block_height=int(args.block_height),
            block_gap=int(args.block_gap),
            min_blocks=int(args.min_blocks),
        )
    if not blocks:
        raise RuntimeError("failed to build chat blocks template")

    print(f"reference: {reference_path}")
    print(f"chat_blocks_config: {args.chat_blocks_config}")
    if errors:
        print(f"config warnings: {errors}")

    editor = ChatBlocksEditor(
        image=image,
        config_path=Path(str(args.chat_blocks_config)),
        reference_resolution=ref_resolution,
        chat_roi=chat_roi,
        blocks=blocks,
        template_block_height=int(args.block_height),
        template_block_gap=int(args.block_gap),
        template_min_blocks=int(args.min_blocks),
    )
    return int(editor.run())


if __name__ == "__main__":
    raise SystemExit(main())

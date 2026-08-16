#!/usr/bin/env python
"""Print concise manual-ROI visual card proof for one real frame."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.parsers.frame_parser import FrameParser


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--frame-index", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    result = FrameParser(
        roi_template_path="roi-template-1920x1080.json",
        debug_mode=args.debug,
        manual_nick_roi_path="config/manual_roi_8max_1920x1080.json",
        manual_seat_roi_path="config/manual_roi_8max_1920x1080.json",
        enable_manual_seat_roi_override=True,
    ).parse(args.frame, frame_index=args.frame_index)
    ctx = result.table_context
    print(f"hand={ctx.hand_number or ctx.hand_id}")
    print(f"street={ctx.street.upper()}")
    print(f"flop={ctx.flop}")
    print(f"turn={ctx.turn}")
    print(f"river={ctx.river}")
    print("shown_cards:")
    by_seat = {row.seat_no: row.cards_parsed for row in result.shown_cards}
    for seat_no in range(1, 9):
        print(f"  seat_{seat_no}={by_seat.get(seat_no)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

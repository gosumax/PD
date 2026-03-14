from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.models.frame_record import FrameResult, SeatInfo
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler


def _event(idx: int, event_type: str, *, actor: str | None = None, amount: int | None = None, hand_id: str | None = None) -> dict:
    row: dict = {
        "event_type": event_type,
        "line_hash": f"rt_{idx}_{event_type}_{actor or 'na'}_{amount if amount is not None else 'na'}",
        "line_index": idx,
        "street": "preflop",
    }
    if actor is not None:
        row["nick_resolved"] = actor
    if amount is not None:
        row["amount"] = amount
    if hand_id is not None:
        row["hand_id"] = hand_id
    return row


def test_hand_assembler_runtime_timing_contains_inference_stage() -> None:
    assembler = HandAssembler()
    events = [
        _event(1, "hand_start", hand_id="rt-1"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
        _event(5, "calls", actor="A", amount=50),
    ]
    bundle = assembler.assemble(events, seat_map={1: "A", 2: "B"}, starting_stacks={"A": 1000, "B": 1000})
    report = dict(bundle.get("report") or {})
    runtime = dict(report.get("runtime_timing") or {})
    stages = dict(runtime.get("stages_sec") or {})

    assert int(runtime.get("hands_finalized") or 0) >= 1
    assert float(runtime.get("total_sec") or 0.0) >= 0.0
    assert "run_hand_inference_layer_sec" in stages


def test_hand_aggregator_runtime_timing_contains_table_anchor_and_merge_stages() -> None:
    frame = FrameResult()
    frame.parser_meta.frame_index = 1
    frame.stage.stage_code = "preflop"
    frame.table_context.chat_events = [
        _event(1, "hand_start", hand_id="rt-agg"),
        _event(2, "posts_small_blind", actor="A", amount=50),
        _event(3, "posts_big_blind", actor="B", amount=100),
        _event(4, "hole_cards_dealt"),
    ]
    frame.seats = [
        SeatInfo(seat_no=1, nick="A", seat_active=True, in_hand=True, sizing_chips=50),
        SeatInfo(seat_no=2, nick="B", seat_active=True, in_hand=True, sizing_chips=100),
    ]

    aggregator = HandAggregator()
    record = aggregator.aggregate_frames([frame])
    runtime = dict((record.hand_assembly_report or {}).get("runtime_timing") or {})
    table_anchor = dict(runtime.get("table_anchor") or {})
    table_anchor_timing = dict(table_anchor.get("timing") or {})

    assert float(runtime.get("merge_dedup_worker_sec") or 0.0) >= 0.0
    assert float(runtime.get("table_anchor_extraction_sec") or 0.0) >= 0.0
    assert float(runtime.get("hand_assembly_total_sec") or 0.0) >= 0.0
    assert isinstance(table_anchor_timing.get("stages_sec"), dict)

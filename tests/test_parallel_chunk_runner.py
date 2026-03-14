from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from scripts.run_parallel_chunk_live_eval import (
    OverlapWindow,
    _build_chunk_inference_bridge_payload,
    _merge_bridge_rows_for_hand,
    _reconcile_unknown_actor_structural_violations_after_bridge,
    _recover_postflop_actor_identities_with_bridge,
    _refresh_preflop_inference_with_bridge,
    _select_bridge_rows_for_hand,
    merge_chunk_outputs,
    split_range_with_overlap,
)


def test_split_range_into_4_chunks_with_overlap() -> None:
    chunks = split_range_with_overlap(start_sec=0.0, end_sec=240.0, chunks=4, overlap_sec=4.0)
    assert len(chunks) == 4

    assert chunks[0].base_start_sec == 0.0
    assert chunks[0].base_end_sec == 60.0
    assert chunks[0].start_sec == 0.0
    assert chunks[0].end_sec == 64.0

    assert chunks[1].start_sec == 56.0
    assert chunks[1].base_start_sec == 60.0
    assert chunks[1].base_end_sec == 120.0
    assert chunks[1].end_sec == 124.0

    assert chunks[2].start_sec == 116.0
    assert chunks[2].base_start_sec == 120.0
    assert chunks[2].base_end_sec == 180.0
    assert chunks[2].end_sec == 184.0

    assert chunks[3].start_sec == 176.0
    assert chunks[3].base_start_sec == 180.0
    assert chunks[3].base_end_sec == 240.0
    assert chunks[3].end_sec == 240.0


def _event(
    *,
    event_type: str,
    actor: str,
    amount: int | None,
    source_frame_index: int,
    source_video_sec: float,
    chunk_index: int,
    source_event_pos: int,
    line_index: int,
) -> Dict[str, Any]:
    return {
        "event_type": event_type,
        "street": "preflop",
        "nick_resolved": actor,
        "nick_raw": actor,
        "amount": amount,
        "line_index": line_index,
        "raw_line": f"{actor}:{event_type}:{amount}",
        "normalized_line": f"{actor}:{event_type}:{amount}",
        "line_hash": f"{actor}:{event_type}:{amount}:{source_frame_index}",
        "_source_chunk_index": chunk_index,
        "_source_chunk_id": f"chunk_{chunk_index:02d}",
        "_source_frame_index": source_frame_index,
        "_source_video_sec": source_video_sec,
        "_source_event_pos": source_event_pos,
        "_source_is_overlap": True,
        "_merge_frame_pos": source_event_pos,
        "_merge_event_pos": source_event_pos,
    }


def _bridge_row(
    *,
    chunk_index: int,
    chunk_id: str,
    hand_id: str,
    source_frames: List[int],
    open_sec: float,
    end_sec: float,
    bb_seat: int | None,
    sb_seat: int | None,
    active_seats: List[int],
    seat_to_player: Dict[int, str],
    bet_amount_by_seat: Dict[int, int],
    derived_forced_anchors: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    return {
        "chunk_index": chunk_index,
        "chunk_id": chunk_id,
        "hand_id": hand_id,
        "source_window": {
            "open_source_sec": open_sec,
            "end_source_sec": end_sec,
            "min_source_sec": open_sec,
            "max_source_sec": end_sec,
            "open_source_frame_index": min(source_frames),
            "end_source_frame_index": max(source_frames),
            "source_frame_indices": list(source_frames),
        },
        "table_anchor_used": True,
        "table_anchor_issues": [],
        "bb_seat": bb_seat,
        "sb_seat": sb_seat,
        "bb_amount": bet_amount_by_seat.get(bb_seat) if bb_seat is not None else None,
        "sb_amount": bet_amount_by_seat.get(sb_seat) if sb_seat is not None else None,
        "seat_to_player": dict(seat_to_player),
        "active_seats": list(active_seats),
        "active_seat_signals": {int(seat): True for seat in active_seats},
        "bet_amount_by_seat": dict(bet_amount_by_seat),
        "derived_forced_anchors": list(derived_forced_anchors or []),
        "preflop_unlock": {"next_actor_seat": 3},
        "anchor_by_source_frame_index": {},
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_chunk_manifest(
    *,
    tmp_path: Path,
    chunk_id: str,
    chunk_index: int,
    events: List[Dict[str, Any]],
    assembled_hands_count: int,
    bridge_rows: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    chunk_dir = tmp_path / chunk_id
    chunk_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = chunk_dir / "canonical.json"
    live_eval_path = chunk_dir / "live_eval_report.json"

    _write_json(
        canonical_path,
        {
            "chunk": {"chunk_id": chunk_id, "chunk_index": chunk_index},
            "canonical_events_count": len(events),
            "canonical_events": events,
            "chunk_inference_bridge": {
                "version": "chunk_inference_bridge_v1",
                "rows_count": int(len(bridge_rows or [])),
                "rows": list(bridge_rows or []),
            },
        },
    )
    _write_json(
        live_eval_path,
        {
            "assembled_hands_count": assembled_hands_count,
            "canonical_events_count": len(events),
        },
    )
    return {
        "chunk": {"chunk_id": chunk_id, "chunk_index": chunk_index},
        "frames_processed": len({int(ev["_source_frame_index"]) for ev in events}),
        "artifacts": {
            "canonical_json": str(canonical_path),
            "live_eval_report_json": str(live_eval_path),
        },
    }


def _build_overlap_crossing_chunk_data(tmp_path: Path) -> tuple[List[Dict[str, Any]], List[OverlapWindow]]:
    base_events = [
        _event(
            event_type="posts_ante",
            actor="alice",
            amount=10,
            source_frame_index=1,
            source_video_sec=1.0,
            chunk_index=1,
            source_event_pos=0,
            line_index=0,
        ),
        _event(
            event_type="posts_small_blind",
            actor="alice",
            amount=50,
            source_frame_index=2,
            source_video_sec=2.0,
            chunk_index=1,
            source_event_pos=1,
            line_index=1,
        ),
        _event(
            event_type="posts_big_blind",
            actor="bob",
            amount=100,
            source_frame_index=3,
            source_video_sec=3.0,
            chunk_index=1,
            source_event_pos=2,
            line_index=2,
        ),
        _event(
            event_type="folds",
            actor="alice",
            amount=None,
            source_frame_index=4,
            source_video_sec=4.0,
            chunk_index=1,
            source_event_pos=3,
            line_index=3,
        ),
        _event(
            event_type="collected_main_pot",
            actor="bob",
            amount=160,
            source_frame_index=5,
            source_video_sec=5.0,
            chunk_index=1,
            source_event_pos=4,
            line_index=4,
        ),
        _event(
            event_type="posts_ante",
            actor="alice",
            amount=10,
            source_frame_index=6,
            source_video_sec=6.0,
            chunk_index=1,
            source_event_pos=5,
            line_index=5,
        ),
    ]
    chunk1_events = [dict(row) for row in base_events[:5]]
    chunk2_events = [dict(row) for row in base_events[2:]]
    for row in chunk2_events:
        row["_source_chunk_index"] = 2
        row["_source_chunk_id"] = "chunk_02"

    chunk_manifests = [
        _build_chunk_manifest(
            tmp_path=tmp_path,
            chunk_id="chunk_01",
            chunk_index=1,
            events=chunk1_events,
            assembled_hands_count=1,
        ),
        _build_chunk_manifest(
            tmp_path=tmp_path,
            chunk_id="chunk_02",
            chunk_index=2,
            events=chunk2_events,
            assembled_hands_count=1,
        ),
    ]
    overlap_windows = [
        OverlapWindow(boundary_index=1, split_sec=3.5, start_sec=2.5, end_sec=4.5),
    ]
    return chunk_manifests, overlap_windows


def _build_overlap_crossing_chunk_data_with_bridge(
    tmp_path: Path,
    *,
    chunk1_bb_seat: int | None = 2,
    chunk1_sb_seat: int | None = 1,
    chunk2_bb_seat: int | None = 2,
    chunk2_sb_seat: int | None = 1,
    include_derived_forced: bool = True,
) -> tuple[List[Dict[str, Any]], List[OverlapWindow]]:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data(tmp_path)
    derived_forced = (
        [
            {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "alice"},
            {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "bob"},
        ]
        if include_derived_forced
        else []
    )
    bridge_chunk_01 = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-bridge",
        source_frames=[1, 2, 3, 4, 5],
        open_sec=1.0,
        end_sec=5.0,
        bb_seat=chunk1_bb_seat,
        sb_seat=chunk1_sb_seat,
        active_seats=[1, 2, 3],
        seat_to_player={1: "alice", 2: "bob", 3: "carol"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=derived_forced,
    )
    bridge_chunk_02 = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-bridge",
        source_frames=[3, 4, 5, 6],
        open_sec=3.0,
        end_sec=6.0,
        bb_seat=chunk2_bb_seat,
        sb_seat=chunk2_sb_seat,
        active_seats=[1, 2, 3],
        seat_to_player={1: "alice", 2: "bob", 3: "carol"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=derived_forced,
    )

    rebuilt_manifests: List[Dict[str, Any]] = []
    for manifest in chunk_manifests:
        chunk = dict(manifest.get("chunk") or {})
        chunk_id = str(chunk.get("chunk_id") or "")
        canonical_path = Path(str((manifest.get("artifacts") or {}).get("canonical_json") or ""))
        canonical_payload = json.loads(canonical_path.read_text(encoding="utf-8"))
        events = [dict(row) for row in list(canonical_payload.get("canonical_events") or []) if isinstance(row, dict)]
        rebuilt_manifests.append(
            _build_chunk_manifest(
                tmp_path=tmp_path,
                chunk_id=chunk_id,
                chunk_index=int(chunk.get("chunk_index") or 0),
                events=events,
                assembled_hands_count=1,
                bridge_rows=[bridge_chunk_01] if chunk_id == "chunk_01" else [bridge_chunk_02],
            )
        )

    return rebuilt_manifests, overlap_windows


def _build_overlap_crossing_chunk_data_with_unknown_preflop_actor(
    tmp_path: Path,
) -> tuple[List[Dict[str, Any]], List[OverlapWindow]]:
    base_events = [
        _event(
            event_type="posts_ante",
            actor="alice",
            amount=10,
            source_frame_index=1,
            source_video_sec=1.0,
            chunk_index=1,
            source_event_pos=0,
            line_index=0,
        ),
        _event(
            event_type="posts_small_blind",
            actor="alice",
            amount=50,
            source_frame_index=2,
            source_video_sec=2.0,
            chunk_index=1,
            source_event_pos=1,
            line_index=1,
        ),
        _event(
            event_type="posts_big_blind",
            actor="bob",
            amount=100,
            source_frame_index=3,
            source_video_sec=3.0,
            chunk_index=1,
            source_event_pos=2,
            line_index=2,
        ),
        _event(
            event_type="folds",
            actor="",
            amount=None,
            source_frame_index=4,
            source_video_sec=4.0,
            chunk_index=1,
            source_event_pos=3,
            line_index=3,
        ),
        _event(
            event_type="collected_main_pot",
            actor="bob",
            amount=160,
            source_frame_index=5,
            source_video_sec=5.0,
            chunk_index=1,
            source_event_pos=4,
            line_index=4,
        ),
    ]
    chunk1_events = [dict(row) for row in base_events]
    chunk2_events = [dict(row) for row in base_events[2:]]
    for row in chunk2_events:
        row["_source_chunk_index"] = 2
        row["_source_chunk_id"] = "chunk_02"

    bridge_chunk_01 = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-bridge-unknown-actor",
        source_frames=[1, 2, 3, 4, 5],
        open_sec=1.0,
        end_sec=5.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "alice", 2: "bob", 3: "carol"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[
            {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "alice"},
            {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "bob"},
        ],
    )
    bridge_chunk_02 = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-bridge-unknown-actor",
        source_frames=[3, 4, 5],
        open_sec=3.0,
        end_sec=5.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "alice", 2: "bob", 3: "carol"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[
            {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "alice"},
            {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "bob"},
        ],
    )

    chunk_manifests = [
        _build_chunk_manifest(
            tmp_path=tmp_path,
            chunk_id="chunk_01",
            chunk_index=1,
            events=chunk1_events,
            assembled_hands_count=1,
            bridge_rows=[bridge_chunk_01],
        ),
        _build_chunk_manifest(
            tmp_path=tmp_path,
            chunk_id="chunk_02",
            chunk_index=2,
            events=chunk2_events,
            assembled_hands_count=1,
            bridge_rows=[bridge_chunk_02],
        ),
    ]
    overlap_windows = [
        OverlapWindow(boundary_index=1, split_sec=3.5, start_sec=2.5, end_sec=4.5),
    ]
    return chunk_manifests, overlap_windows


def _build_bridge_refresh_hand(*, bridge_issues: List[str] | None = None) -> Dict[str, Any]:
    return {
        "seat_map": {1: "A", 2: "B", 3: "C", 4: "D"},
        "active_players_at_hand_start": [],
        "forced_bets": [],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "preflop_inference": {
            "enabled": False,
            "disabled_reasons": ["preflop_actor_seat_missing"],
            "scenario_flags": {},
        },
        "inference_layer": {
            "state": {
                "bb_seat": 2,
                "sb_seat": 1,
                "active_seats": [1, 2, 3, 4],
                "folded_seats": [],
            },
            "reports": {"positions_and_order": {"preflop_first_actor_seat": 3}},
        },
        "inference_bridge_state": {
            "bb_seat": 2,
            "sb_seat": 1,
            "active_seats": [1, 2, 3, 4],
            "active_seat_signals": {1: True, 2: True, 3: True, 4: True},
            "derived_forced_anchors": [
                {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "A"},
                {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "B"},
            ],
            "preflop_unlock": {"preflop_first_actor_seat": 3},
            "issues": list(bridge_issues or []),
        },
    }


def _build_postflop_recovery_hand() -> Dict[str, Any]:
    return {
        "seat_map": {1: "A", 2: "B", 3: "C", 4: "D"},
        "active_players_at_hand_start": ["A", "B", "C", "D"],
        "forced_bets": [],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "inference_layer": {
            "enabled": True,
            "state": {
                "bb_seat": 2,
                "sb_seat": 1,
                "button_seat": 4,
                "active_seats": [1, 2, 3, 4],
                "folded_seats": [],
            },
            "reports": {
                "positions_and_order": {
                    "preflop_first_actor_seat": 3,
                    "postflop_first_actor_seat": 1,
                }
            },
        },
        "inference_bridge_state": {
            "bb_seat": 2,
            "sb_seat": 1,
            "active_seats": [1, 2, 3, 4],
            "active_seat_signals": {1: True, 2: True, 3: True, 4: True},
            "issues": [],
        },
    }


def test_hand_crossing_boundary_and_no_double_count_actions_winners(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data(tmp_path)
    run_dir = tmp_path / "merged_run"
    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)

    canonical = list((merged.get("merged_canonical") or {}).get("canonical_events") or [])
    event_types = [str(row.get("event_type") or "").strip().lower() for row in canonical]
    assert event_types.count("folds") == 1
    assert event_types.count("collected_main_pot") == 1
    assert (merged.get("dedup") or {}).get("duplicates_removed_events", 0) > 0

    forensic = dict(merged.get("merged_forensic") or {})
    assert int(forensic.get("uncertain_overlap_cases_count") or 0) >= 1


def test_merge_is_stable_on_controlled_sample(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data(tmp_path)
    run_dir_a = tmp_path / "merged_a"
    run_dir_b = tmp_path / "merged_b"

    merged_a = merge_chunk_outputs(run_dir=run_dir_a, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)
    merged_b = merge_chunk_outputs(run_dir=run_dir_b, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)

    canon_a = list((merged_a.get("merged_canonical") or {}).get("canonical_events") or [])
    canon_b = list((merged_b.get("merged_canonical") or {}).get("canonical_events") or [])
    sig_a = [
        (
            str(ev.get("event_type") or ""),
            str(ev.get("nick_resolved") or ev.get("nick_raw") or ""),
            ev.get("amount"),
            ev.get("_source_frame_index"),
        )
        for ev in canon_a
    ]
    sig_b = [
        (
            str(ev.get("event_type") or ""),
            str(ev.get("nick_resolved") or ev.get("nick_raw") or ""),
            ev.get("amount"),
            ev.get("_source_frame_index"),
        )
        for ev in canon_b
    ]
    assert sig_a == sig_b
    assert (merged_a.get("merged_live_eval") or {}).get("assembled_hands_count") == (merged_b.get("merged_live_eval") or {}).get(
        "assembled_hands_count"
    )


def test_merge_rehydrates_inference_from_chunk_bridge_payload(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data_with_bridge(tmp_path)
    run_dir = tmp_path / "merged_with_bridge"

    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)
    merged_live = dict(merged.get("merged_live_eval") or {})
    summary = dict(merged_live.get("summary_metrics") or {})
    per_hand = [dict(row) for row in list(merged_live.get("per_hand_report") or [])]

    assert int((merged.get("dedup") or {}).get("merged_hands_with_bridge") or 0) >= 1
    assert int(summary.get("inference_derived_events_count") or 0) > 0
    assert int(summary.get("inference_table_anchor_used_hands_count") or 0) > 0
    assert int(summary.get("inference_derived_forced_events_count") or 0) > 0
    assert int(((merged_live.get("legacy_report_sections") or {}).get("action_assembly") or {}).get("inferred_forced_bets_count") or 0) > 0
    bridged_rows = [row for row in per_hand if bool(row.get("inference_table_anchor_used"))]
    assert bridged_rows
    for row in bridged_rows:
        disabled = set(str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []))
        assert "bb_seat_unknown" not in disabled
        assert "insufficient_active_seats" not in disabled


def test_merge_keeps_conflicting_chunk_anchors_explainable(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data_with_bridge(
        tmp_path,
        chunk1_bb_seat=2,
        chunk1_sb_seat=1,
        chunk2_bb_seat=3,
        chunk2_sb_seat=2,
        include_derived_forced=False,
    )
    run_dir = tmp_path / "merged_with_bridge_conflict"

    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)
    merged_live = dict(merged.get("merged_live_eval") or {})
    summary = dict(merged_live.get("summary_metrics") or {})
    per_hand = [dict(row) for row in list(merged_live.get("per_hand_report") or [])]

    assert int((merged.get("dedup") or {}).get("merged_hands_with_bridge_conflicts") or 0) >= 1
    assert int(summary.get("inference_table_anchor_conflict_events_total") or 0) >= 1
    assert any(int(row.get("inference_table_anchor_conflict_events_count") or 0) > 0 for row in per_hand)


def test_ephemeral_hand_id_does_not_cross_attach_far_bridge_rows() -> None:
    hand = {
        "hand_id": "implicit_0",
        "lifecycle": {"open_event_index": 0, "close_event_index": 2, "closed_by": "end_of_stream"},
    }
    canonical_events = [
        {"_source_frame_index": 10, "_source_video_sec": 1.0},
        {"_source_frame_index": 12, "_source_video_sec": 1.4},
    ]
    near_row = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="implicit_0",
        source_frames=[10, 12],
        open_sec=1.0,
        end_sec=1.6,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "A", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
    )
    far_row = _bridge_row(
        chunk_index=3,
        chunk_id="chunk_03",
        hand_id="implicit_0",
        source_frames=[900, 910],
        open_sec=90.0,
        end_sec=91.0,
        bb_seat=5,
        sb_seat=4,
        active_seats=[4, 5, 6],
        seat_to_player={4: "X", 5: "Y", 6: "Z"},
        bet_amount_by_seat={4: 50, 5: 100},
    )

    selected = _select_bridge_rows_for_hand(
        hand=hand,
        canonical_events=canonical_events,
        bridge_rows=[near_row, far_row],
    )

    assert len(selected) == 1
    assert str((selected[0] or {}).get("chunk_id") or "") == "chunk_01"


def test_preflop_actor_seat_derived_from_known_bb_sb_order_state() -> None:
    hand = _build_bridge_refresh_hand()
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
        {"event_type": "calls", "street": "preflop", "actor": "A", "actor_seat": None, "source": {"event_index": 2}},
    ]

    _refresh_preflop_inference_with_bridge(hand)

    first = dict((hand.get("preflop_events") or [])[0] or {})
    second = dict((hand.get("preflop_events") or [])[1] or {})
    assert int(first.get("actor_seat") or 0) == 3
    assert str(first.get("actor_resolution_mode") or "") == "derived_from_preflop_order"
    assert str(first.get("actor_seat_derivation_reason_code") or "") == "derived_from_preflop_order"
    assert int(second.get("actor_seat") or 0) == 1
    assert str(second.get("actor_resolution_mode") or "") == "filled_by_bridged_seat_map"
    disabled = set(str(v) for v in list((hand.get("preflop_inference") or {}).get("disabled_reasons") or []))
    assert "preflop_actor_seat_missing" not in disabled


def test_preflop_actor_seat_derived_from_next_actor_pointer_after_folds() -> None:
    hand = _build_bridge_refresh_hand()
    hand["inference_bridge_state"]["preflop_unlock"] = {"next_actor_seat": 1}
    hand["inference_bridge_state"]["active_seats"] = [1, 2, 3, 4]
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": "A", "actor_seat": None, "source": {"event_index": 1}},
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 2}},
    ]

    _refresh_preflop_inference_with_bridge(hand)

    second = dict((hand.get("preflop_events") or [None, None])[1] or {})
    assert int(second.get("actor_seat") or 0) == 2
    assert str(second.get("actor_resolution_mode") or "") == "derived_from_next_actor_pointer"
    assert str(second.get("actor_seat_derivation_reason_code") or "") == "derived_from_next_actor_pointer"


def test_preflop_actor_seat_conflict_stays_unresolved_when_order_is_ambiguous() -> None:
    hand = _build_bridge_refresh_hand(bridge_issues=["conflicting_preflop_next_actor_anchor"])
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["preflop_unlock"] = {"next_actor_seat": 1}
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
    ]

    _refresh_preflop_inference_with_bridge(hand)

    first = dict((hand.get("preflop_events") or [])[0] or {})
    assert first.get("actor_seat") is None
    assert bool(first.get("actor_seat_derivation_ambiguous")) is True
    assert str(first.get("actor_seat_derivation_reason_code") or "") == "preflop_order_pointer_missing"
    disabled = set(str(v) for v in list((hand.get("preflop_inference") or {}).get("disabled_reasons") or []))
    assert "preflop_actor_seat_missing" in disabled


def test_postflop_bet_actor_recovery_from_action_order() -> None:
    hand = _build_postflop_recovery_hand()
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 10}},
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 11}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)

    recovered = dict((hand.get("flop_events") or [None, None])[1] or {})
    assert int(recovered.get("actor_seat") or 0) == 2
    assert str(recovered.get("actor") or "") == "B"
    assert str(recovered.get("postflop_actor_provenance") or "") == "derived_from_postflop_order"
    assert str(recovered.get("actor_resolution_mode") or "") == "derived_from_postflop_order"
    assert bool(recovered.get("postflop_actor_recovered")) is True
    reasons = set(str(v) for v in list(recovered.get("postflop_actor_reason_codes") or []))
    assert "postflop_expected_next_actor_by_order" in reasons
    assert int(result.get("recovered_events_count") or 0) == 1
    assert int(result.get("supported_unresolved_after_count") or 0) == 0


def test_postflop_single_remaining_candidate_recovery() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 1}},
        {"event_type": "folds", "street": "preflop", "actor": "B", "actor_seat": 2, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 2}},
        {"event_type": "folds", "street": "preflop", "actor": "D", "actor_seat": 4, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 3}},
    ]
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 20}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)

    recovered = dict((hand.get("flop_events") or [None])[0] or {})
    assert int(recovered.get("actor_seat") or 0) == 3
    assert str(recovered.get("actor") or "") == "C"
    assert str(recovered.get("postflop_actor_provenance") or "") == "derived_from_single_remaining_candidate"
    assert bool(recovered.get("postflop_actor_recovered")) is True
    assert int(result.get("recovered_events_count") or 0) == 1


def test_postflop_local_order_basis_survives_global_conflict_downgrade() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.28,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": False,
        "allow_postflop_recovery_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": ["disable_postflop_actor_recovery_from_conflicted_bridge"],
    }
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 10}},
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 11}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    recovered = dict((hand.get("flop_events") or [None, None])[1] or {})
    order_basis = dict(result.get("order_basis_diagnostics") or {})
    global_basis = dict(order_basis.get("global_basis") or {})

    assert bool(global_basis.get("allow_postflop_recovery_usage")) is False
    assert bool(recovered.get("postflop_actor_recovered")) is True
    assert int(recovered.get("actor_seat") or 0) == 2
    assert int(result.get("recovered_events_count") or 0) == 1


def test_postflop_recovery_allowed_with_minimal_safe_basis_for_recovery() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["state"]["folded_seats"] = [1, 2, 3, 4]
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 10}},
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 11}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    recovered = dict((hand.get("flop_events") or [None, None])[1] or {})
    reasons = set(str(v) for v in list(recovered.get("postflop_actor_reason_codes") or []))
    order_basis = dict(result.get("order_basis_diagnostics") or {})
    minimal_safe = dict(order_basis.get("minimal_safe_basis_for_recovery") or {})

    assert bool(recovered.get("postflop_actor_recovered")) is True
    assert (
        "postflop_expected_next_actor_by_local_order_basis" in reasons
        or "postflop_expected_next_actor_by_order" in reasons
    )
    assert int(minimal_safe.get("used_events_count") or 0) >= 0


def test_postflop_ambiguous_multi_candidate_stays_unresolved() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["flop_events"] = [
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)

    first = dict((hand.get("flop_events") or [None])[0] or {})
    assert first.get("actor") is None
    assert bool(first.get("postflop_actor_recovered")) is False
    assert str(first.get("postflop_actor_provenance") or "") == "ambiguous_unresolved"
    reasons = set(str(v) for v in list(first.get("postflop_actor_reason_codes") or []))
    assert "postflop_multiple_remaining_candidates" in reasons
    assert int(result.get("ambiguous_unresolved_events_count") or 0) == 1
    assert int(result.get("supported_unresolved_after_count") or 0) == 1


def test_postflop_known_good_two_event_happy_path_is_preserved() -> None:
    hand = _build_postflop_recovery_hand()
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 10}},
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 11}},
        {"event_type": "calls", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 12}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    second = dict((hand.get("flop_events") or [None, None, None])[1] or {})
    third = dict((hand.get("flop_events") or [None, None, None])[2] or {})

    assert bool(second.get("postflop_actor_recovered")) is True
    assert bool(third.get("postflop_actor_recovered")) is True
    assert int(result.get("supported_unresolved_before_count") or 0) == 2
    assert int(result.get("recovered_events_count") or 0) == 2
    assert int(result.get("supported_unresolved_after_count") or 0) == 0


def test_postflop_confirmed_actor_never_overwritten() -> None:
    hand = _build_postflop_recovery_hand()
    hand["flop_events"] = [
        {
            "event_type": "bets",
            "street": "flop",
            "actor": "C",
            "actor_seat": 3,
            "actor_resolved": True,
            "unresolved_actor": False,
            "actor_resolution_mode": "direct_or_fuzzy",
            "source": {"event_index": 40},
        },
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)

    first = dict((hand.get("flop_events") or [None])[0] or {})
    assert str(first.get("actor") or "") == "C"
    assert int(first.get("actor_seat") or 0) == 3
    assert str(first.get("actor_resolution_mode") or "") == "direct_or_fuzzy"
    assert str(first.get("postflop_actor_provenance") or "") == "confirmed_direct"
    assert int(result.get("recovered_events_count") or 0) == 0


def test_postflop_recovery_summary_metrics_emitted_after_merge(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data_with_unknown_preflop_actor(tmp_path)
    run_dir = tmp_path / "merged_with_postflop_metrics"
    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)

    merged_live = dict(merged.get("merged_live_eval") or {})
    summary = dict(merged_live.get("summary_metrics") or {})
    legacy = dict((merged_live.get("legacy_report_sections") or {}).get("postflop_actor_recovery") or {})
    assert "postflop_actor_recovery_recovered_total" in summary
    assert "postflop_actor_recovery_ambiguous_total" in summary
    assert "hands_with_postflop_actor_recovery_help_count" in summary
    assert "recovered_events_total" in legacy


def test_merge_bridge_enables_preflop_actor_derivation_without_regressing_usefulness(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data_with_unknown_preflop_actor(tmp_path)
    run_dir = tmp_path / "merged_with_unknown_actor"
    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)

    merged_live = dict(merged.get("merged_live_eval") or {})
    summary = dict(merged_live.get("summary_metrics") or {})
    per_hand = [dict(row) for row in list(merged_live.get("per_hand_report") or [])]
    action_assembly = dict((merged_live.get("legacy_report_sections") or {}).get("action_assembly") or {})

    assert int(summary.get("preflop_disabled_preflop_actor_seat_missing_count") or 0) == 0
    assert int(summary.get("inference_derived_events_count") or 0) > 0
    assert int(action_assembly.get("inferred_forced_bets_count") or 0) > 0
    assert int(summary.get("inference_table_anchor_used_hands_count") or 0) > 0
    for row in per_hand:
        disabled = set(str(v) for v in list(row.get("preflop_inference_disabled_reasons") or []))
        assert "preflop_actor_seat_missing" not in disabled


def test_chunk_bridge_payload_is_minimal_and_skips_empty_rows() -> None:
    chunk = {"chunk_index": 1, "chunk_id": "chunk_01"}
    canonical_events = [
        {
            "event_type": "hand_start",
            "_source_frame_index": 10,
            "_source_video_sec": 1.0,
        }
    ]
    empty_hand = {
        "hand_id": "h-empty",
        "table_anchor_signals": {},
        "inference_layer": {},
        "forced_bets": [],
        "blinds": {"small_blind": None, "big_blind": None},
        "active_players_at_hand_start": [],
    }
    payload_empty = _build_chunk_inference_bridge_payload(
        assembled_hands=[empty_hand],
        canonical_events=canonical_events,
        chunk=chunk,
    )
    assert int(payload_empty.get("rows_count") or 0) == 0
    assert int(payload_empty.get("skipped_empty_rows_count") or 0) == 1

    usable_hand = {
        "hand_id": "h-usable",
        "table_anchor_signals": {
            "bb_seat": 2,
            "sb_seat": 1,
            "bet_amount_by_seat": {1: 50, 2: 100},
            "active_seat_signals": {1: True, 2: True, 3: True},
            "issues": [],
            "runtime_timing": {"should_not": "leak"},
        },
        "inference_layer": {
            "state": {"seat_to_player": {1: "A", 2: "B", 3: "C"}, "active_seats": [1, 2, 3], "bb_seat": 2, "sb_seat": 1},
            "reports": {"table_anchor_bridge": {"used": True, "issues": []}},
            "derived_events": [],
        },
        "forced_bets": [],
        "blinds": {"small_blind": 50, "big_blind": 100},
        "active_players_at_hand_start": ["A", "B", "C"],
    }
    payload_usable = _build_chunk_inference_bridge_payload(
        assembled_hands=[usable_hand],
        canonical_events=canonical_events,
        chunk=chunk,
    )
    assert int(payload_usable.get("rows_count") or 0) == 1
    row = dict((payload_usable.get("rows") or [])[0] or {})
    assert "runtime_timing" not in row
    assert "_internal" not in row
    assert "all_events" not in row
    expected_keys = {
        "chunk_index",
        "chunk_id",
        "hand_index",
        "hand_id",
        "boundary",
        "source_window",
        "table_anchor_used",
        "table_anchor_issues",
        "bb_seat",
        "sb_seat",
        "bb_amount",
        "sb_amount",
        "seat_to_player",
        "active_seats",
        "active_seat_signals",
        "bet_amount_by_seat",
        "derived_forced_anchors",
        "preflop_unlock",
        "anchor_by_source_frame_index",
    }
    assert set(row.keys()) == expected_keys


def test_bridge_conflict_control_downgrade_path_is_emitted() -> None:
    row_a = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-conflict",
        source_frames=[10, 11, 12],
        open_sec=10.0,
        end_sec=12.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "A", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
    )
    row_b = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-conflict",
        source_frames=[12, 13, 14],
        open_sec=12.0,
        end_sec=14.0,
        bb_seat=3,
        sb_seat=2,
        active_seats=[4, 5, 6],
        seat_to_player={1: "X", 2: "B", 3: "C"},
        bet_amount_by_seat={2: 100, 3: 200},
    )
    row_b["preflop_unlock"] = {"next_actor_seat": 6, "preflop_first_actor_seat": 4}

    merged = _merge_bridge_rows_for_hand([row_a, row_b])
    control = dict(merged.get("bridge_conflict_control") or {})

    assert bool(control.get("has_conflicts")) is True
    assert int(len(list(control.get("conflict_reason_codes") or []))) > 0
    assert int(len(list(control.get("reliable_active_seats") or []))) >= 2
    assert bool(control.get("allow_preflop_order_usage")) is True
    assert bool(control.get("allow_preflop_next_actor_pointer_usage")) is False
    assert bool(list(control.get("downgrade_actions") or []))


def test_forced_anchors_are_downgraded_under_seat_player_conflicts() -> None:
    row_a = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-forced-conflict",
        source_frames=[10, 11, 12],
        open_sec=10.0,
        end_sec=12.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "A", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[{"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "A"}],
    )
    row_b = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-forced-conflict",
        source_frames=[12, 13, 14],
        open_sec=12.0,
        end_sec=14.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "X", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[{"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "A"}],
    )

    merged = _merge_bridge_rows_for_hand([row_a, row_b])
    control = dict(merged.get("bridge_conflict_control") or {})
    downgrade_actions = set(str(v) for v in list(control.get("downgrade_actions") or []))

    assert bool(control.get("allow_forced_anchor_usage")) is False
    assert "disable_forced_anchor_usage_from_conflicted_bridge" in downgrade_actions
    assert list(merged.get("derived_forced_anchors") or []) == []


def test_partial_safe_forced_anchors_survive_conflict_heavy_bridge_merge() -> None:
    row_a = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-forced-partial",
        source_frames=[10, 11, 12],
        open_sec=10.0,
        end_sec=12.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "A", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[
            {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "A"},
            {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "B"},
        ],
    )
    row_b = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-forced-partial",
        source_frames=[12, 13, 14],
        open_sec=12.0,
        end_sec=14.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "X", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[
            {"event_type": "posts_small_blind", "seat_no": 1, "amount": 50, "actor": "A"},
            {"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "B"},
        ],
    )

    merged = _merge_bridge_rows_for_hand([row_a, row_b])
    control = dict(merged.get("bridge_conflict_control") or {})
    forced = [dict(v) for v in list(merged.get("derived_forced_anchors") or [])]

    assert bool(control.get("has_conflicts")) is True
    assert bool(control.get("allow_forced_anchor_usage")) is True
    assert str(control.get("forced_anchor_usage_mode") or "") == "downgraded"
    assert any(int(v.get("seat_no") or 0) == 2 for v in forced)
    assert all(int(v.get("seat_no") or 0) != 1 for v in forced)


def test_clean_bridge_state_survives_dirty_conflicted_rows() -> None:
    clean_row = _bridge_row(
        chunk_index=1,
        chunk_id="chunk_01",
        hand_id="h-clean",
        source_frames=[50, 51, 52],
        open_sec=50.0,
        end_sec=52.0,
        bb_seat=2,
        sb_seat=1,
        active_seats=[1, 2, 3],
        seat_to_player={1: "A", 2: "B", 3: "C"},
        bet_amount_by_seat={1: 50, 2: 100},
        derived_forced_anchors=[{"event_type": "posts_big_blind", "seat_no": 2, "amount": 100, "actor": "B"}],
    )
    dirty_row = _bridge_row(
        chunk_index=2,
        chunk_id="chunk_02",
        hand_id="h-clean",
        source_frames=[53, 54],
        open_sec=53.0,
        end_sec=54.0,
        bb_seat=6,
        sb_seat=5,
        active_seats=[5, 6],
        seat_to_player={5: "X", 6: "Y"},
        bet_amount_by_seat={5: 50, 6: 100},
        derived_forced_anchors=[{"event_type": "posts_big_blind", "seat_no": 6, "amount": 100, "actor": "Y"}],
    )
    dirty_row["table_anchor_issues"] = [
        "conflicting_active_seat_anchor_sets",
        "conflicting_seat_to_player_anchor:seat5",
        "conflicting_seat_to_player_anchor:seat6",
        "conflicting_bb_seat_anchors",
        "conflicting_sb_seat_anchors",
        "conflicting_preflop_next_actor_anchor",
    ]

    merged = _merge_bridge_rows_for_hand([clean_row, dirty_row])

    assert int(merged.get("source_rows_count") or 0) == 2
    assert int(merged.get("selected_rows_count") or 0) == 1
    assert int(merged.get("rows_dropped_low_reliability_count") or 0) == 1
    assert int(merged.get("bb_seat") or 0) == 2
    assert int(merged.get("sb_seat") or 0) == 1
    assert set(int(v) for v in list(merged.get("active_seats") or [])) == {1, 2, 3}
    assert any(str(v).startswith("conflicting_bridge_rows_filtered_by_reliability") for v in list(merged.get("issues") or []))


def test_conflicting_anchors_do_not_poison_active_seat_basis_in_preflop_refresh() -> None:
    hand = _build_bridge_refresh_hand()
    hand["preflop_inference"]["disabled_reasons"] = ["insufficient_active_seats"]
    hand["inference_layer"]["state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seat_signals"] = {1: True, 2: True, 3: True}
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "medium",
        "confidence_score": 0.56,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": True,
        "reliable_active_seats": [1, 2, 3],
        "conflict_reason_codes": ["conflicting_active_seat_anchor_sets"],
        "downgrade_actions": [],
    }

    _refresh_preflop_inference_with_bridge(hand)

    disabled = set(str(v) for v in list((hand.get("preflop_inference") or {}).get("disabled_reasons") or []))
    assert "insufficient_active_seats" not in disabled


def test_weak_order_basis_is_distinct_from_missing_order_state() -> None:
    hand = _build_bridge_refresh_hand()
    hand["preflop_inference"]["disabled_reasons"] = ["preflop_actor_seat_missing"]
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.21,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": False,
        "allow_preflop_next_actor_pointer_usage": False,
        "allow_postflop_recovery_usage": False,
        "allow_forced_anchor_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": ["disable_preflop_next_actor_pointer_from_conflicted_bridge"],
    }
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
    ]

    _refresh_preflop_inference_with_bridge(hand)
    status = dict((hand.get("preflop_inference") or {}).get("order_basis_status") or {})

    assert str(status.get("basis_tier") or "") == "weak_order_basis"
    assert bool(status.get("usable")) is True
    assert bool(status.get("missing_order_state")) is False
    assert bool(status.get("weak_order_state")) is True


def test_unusable_order_basis_remains_unusable_and_missing() -> None:
    hand = _build_bridge_refresh_hand()
    hand["inference_layer"]["state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seat_signals"] = {}
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["preflop_unlock"] = {}
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
    ]

    _refresh_preflop_inference_with_bridge(hand)
    status = dict((hand.get("preflop_inference") or {}).get("order_basis_status") or {})

    assert str(status.get("basis_tier") or "") == "unusable_order_basis"
    assert bool(status.get("usable")) is False
    assert bool(status.get("missing_order_state")) is True
    assert "preflop_order_state_missing_from_source" in set(str(v) for v in list(status.get("failure_reasons") or []))


def test_preflop_order_basis_denied_by_conflict_control_stays_weak_not_missing() -> None:
    hand = _build_bridge_refresh_hand()
    hand["preflop_inference"]["disabled_reasons"] = ["preflop_actor_seat_missing"]
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
    ]
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.21,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": False,
        "allow_preflop_next_actor_pointer_usage": False,
        "allow_postflop_recovery_usage": False,
        "allow_forced_anchor_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": [
            "disable_preflop_next_actor_pointer_from_conflicted_bridge",
        ],
    }

    _refresh_preflop_inference_with_bridge(hand)

    first = dict((hand.get("preflop_events") or [])[0] or {})
    order_basis = dict((hand.get("preflop_inference") or {}).get("order_basis_status") or {})

    assert bool(order_basis.get("usable")) is True
    assert str(order_basis.get("basis_tier") or "") == "weak_order_basis"
    assert bool(order_basis.get("missing_order_state")) is False
    assert "preflop_order_state_denied_by_conflict_control" in set(
        str(v) for v in list(order_basis.get("failure_reasons") or [])
    )
    # Weak basis is bounded but still usable for local pointer derivation.
    assert int(first.get("actor_seat") or 0) >= 1


def test_preflop_actor_recovery_survives_conflict_controlled_merge_state() -> None:
    hand = _build_bridge_refresh_hand()
    hand["preflop_inference"]["disabled_reasons"] = ["preflop_actor_seat_missing"]
    hand["inference_layer"]["state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seats"] = []
    hand["inference_bridge_state"]["preflop_unlock"] = {"next_actor_seat": 3}
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "medium",
        "confidence_score": 0.63,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": True,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_active_seat_anchor_sets_fallback_vote"],
        "downgrade_actions": [],
    }
    hand["preflop_events"] = [
        {"event_type": "folds", "street": "preflop", "actor": None, "actor_seat": None, "source": {"event_index": 1}},
    ]

    _refresh_preflop_inference_with_bridge(hand)

    first = dict((hand.get("preflop_events") or [])[0] or {})
    disabled = set(str(v) for v in list((hand.get("preflop_inference") or {}).get("disabled_reasons") or []))
    assert int(first.get("actor_seat") or 0) == 3
    assert "preflop_actor_seat_missing" not in disabled


def test_postflop_failure_reasons_emitted_on_conflict_contaminated_unresolved_case() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["preflop_inference"] = {"disabled_reasons": ["insufficient_active_seats"]}
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.2,
        "allow_active_seat_usage": False,
        "allow_preflop_order_usage": False,
        "allow_postflop_recovery_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_active_seat_anchor_sets", "conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": ["disable_postflop_actor_recovery_from_conflicted_bridge"],
    }
    hand["flop_events"] = [
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    failure_counts = dict(result.get("failure_reason_counts") or {})
    order_basis_failure_counts = dict(result.get("order_basis_failure_reason_counts") or {})

    assert int(failure_counts.get("postflop_failure_no_viable_order_basis") or 0) >= 1
    assert int(failure_counts.get("postflop_failure_bridge_conflict_contamination") or 0) >= 1
    assert int(failure_counts.get("postflop_failure_insufficient_active_seats_inherited_from_preflop") or 0) >= 1
    assert int(order_basis_failure_counts.get("bridge_conflict_denied_global_basis") or 0) >= 1
    assert int(order_basis_failure_counts.get("missing_next_actor_pointer") or 0) >= 1


def test_postflop_reports_over_aggressive_global_downgrade_when_basis_is_weak() -> None:
    hand = _build_postflop_recovery_hand()
    hand["seat_map"] = {}
    hand["active_players_at_hand_start"] = []
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_layer"]["state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seat_signals"] = {}
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.2,
        "allow_active_seat_usage": False,
        "allow_preflop_order_usage": True,
        "allow_postflop_recovery_usage": False,
        "reliable_active_seats": [],
        "conflict_reason_codes": ["conflicting_preflop_next_actor_anchor"],
        "order_basis_levels": {"postflop_global_basis": "weak_order_basis"},
        "downgrade_actions": ["disable_postflop_actor_recovery_from_conflicted_bridge"],
    }
    hand["flop_events"] = [
        # No cycle + denied global usage keeps this unresolved and emits order-basis failure buckets.
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    order_basis_failure_counts = dict(result.get("order_basis_failure_reason_counts") or {})

    assert int(order_basis_failure_counts.get("order_state_denied_by_conflict_control") or 0) >= 1
    assert int(order_basis_failure_counts.get("order_state_present_but_marked_unusable_too_aggressively") or 0) >= 1


def test_postflop_missing_next_actor_pointer_emits_precise_failure_reason() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["flop_events"] = [
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    order_basis_failure_counts = dict(result.get("order_basis_failure_reason_counts") or {})

    assert int(result.get("recovered_events_count") or 0) == 0
    assert int(order_basis_failure_counts.get("missing_next_actor_pointer") or 0) >= 1
    assert int(order_basis_failure_counts.get("street_transition_state_lost") or 0) >= 1


def test_unknown_structural_codes_are_reconciled_when_escalation_is_not_high() -> None:
    hand = {
        "unknown_actor_diagnostics": {
            "severity": "medium",
            "structural_escalated": False,
        },
        "structural_violations": [
            {"code": "unknown_actor_unresolved_no_candidate", "severity": "suspicious", "collapse_hand": True},
            {"code": "invalid_hand_structure", "severity": "impossible", "collapse_hand": True},
        ],
        "structural_violation_codes": [
            "unknown_actor_unresolved_no_candidate",
            "invalid_hand_structure",
        ],
        "forensic_flags": [
            {"code": "unknown_actor_unresolved_no_candidate", "source": "structural_layer"},
            {"code": "invalid_hand_structure", "source": "structural_layer"},
            {"code": "unknown_actor_unresolved_no_candidate", "source": "unknown_actor_invariant"},
        ],
    }

    _reconcile_unknown_actor_structural_violations_after_bridge(hand)

    codes = set(str(v) for v in list(hand.get("structural_violation_codes") or []))
    assert "unknown_actor_unresolved_no_candidate" not in codes
    assert "invalid_hand_structure" not in codes
    remaining_flags = [dict(v) for v in list(hand.get("forensic_flags") or [])]
    assert any(str(v.get("source") or "") == "unknown_actor_invariant" for v in remaining_flags)
    assert not any(
        str(v.get("source") or "") == "structural_layer"
        and str(v.get("code") or "") in {"unknown_actor_unresolved_no_candidate", "invalid_hand_structure"}
        for v in remaining_flags
    )


def test_postflop_cycle_state_lost_emits_precise_failure_reason() -> None:
    hand = _build_postflop_recovery_hand()
    hand["seat_map"] = {}
    hand["active_players_at_hand_start"] = []
    hand["inference_layer"]["state"]["active_seats"] = []
    hand["inference_layer"]["state"]["folded_seats"] = []
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["active_seats"] = []
    hand["inference_bridge_state"]["active_seat_signals"] = {}
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["flop_events"] = [
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    order_basis_failure_counts = dict(result.get("order_basis_failure_reason_counts") or {})

    assert int(order_basis_failure_counts.get("cycle_state_not_initialized") or 0) >= 1


def test_dirty_conflict_heavy_postflop_path_stays_bounded_and_ambiguous() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["reports"]["positions_and_order"] = {}
    hand["inference_layer"]["state"]["button_seat"] = None
    hand["inference_layer"]["state"]["sb_seat"] = None
    hand["inference_layer"]["state"]["bb_seat"] = None
    hand["inference_bridge_state"]["sb_seat"] = None
    hand["inference_bridge_state"]["bb_seat"] = None
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.1,
        "allow_active_seat_usage": False,
        "allow_preflop_order_usage": False,
        "allow_postflop_recovery_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_active_seat_anchor_sets", "conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": ["disable_postflop_actor_recovery_from_conflicted_bridge"],
    }
    hand["flop_events"] = [
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 30}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)

    assert int(result.get("recovered_events_count") or 0) == 0
    assert int(result.get("ambiguous_unresolved_events_count") or 0) >= 1


def test_postflop_conflicted_folded_state_uses_bounded_relaxed_live_candidates() -> None:
    hand = _build_postflop_recovery_hand()
    hand["inference_layer"]["state"]["folded_seats"] = [1, 2, 3, 4]
    hand["inference_bridge_state"]["bridge_conflict_control"] = {
        "has_conflicts": True,
        "confidence_tier": "low",
        "confidence_score": 0.24,
        "allow_active_seat_usage": True,
        "allow_preflop_order_usage": False,
        "allow_postflop_recovery_usage": False,
        "reliable_active_seats": [1, 2, 3, 4],
        "conflict_reason_codes": ["conflicting_active_seat_anchor_sets", "conflicting_preflop_next_actor_anchor"],
        "downgrade_actions": ["disable_postflop_actor_recovery_from_conflicted_bridge"],
    }
    hand["flop_events"] = [
        {"event_type": "checks", "street": "flop", "actor": "A", "actor_seat": 1, "actor_resolved": True, "unresolved_actor": False, "source": {"event_index": 10}},
        {"event_type": "bets", "street": "flop", "actor": None, "actor_seat": None, "actor_resolved": False, "unresolved_actor": "[missing_actor_raw]", "source": {"event_index": 11}},
    ]

    result = _recover_postflop_actor_identities_with_bridge(hand)
    recovered = dict((hand.get("flop_events") or [None, None])[1] or {})
    reasons = set(str(v) for v in list(recovered.get("postflop_actor_reason_codes") or []))

    assert bool(recovered.get("postflop_actor_recovered")) is True
    assert int(recovered.get("actor_seat") or 0) == 2
    assert "postflop_relaxed_live_candidates_from_reliable_active_seats" in reasons
    assert int(result.get("recovered_events_count") or 0) >= 1


def test_quality_reporting_includes_new_bridge_and_postflop_diagnostics_after_merge(tmp_path: Path) -> None:
    chunk_manifests, overlap_windows = _build_overlap_crossing_chunk_data_with_unknown_preflop_actor(tmp_path)
    run_dir = tmp_path / "merged_with_new_diagnostics"
    merged = merge_chunk_outputs(run_dir=run_dir, chunk_manifests=chunk_manifests, overlap_windows=overlap_windows)

    merged_live = dict(merged.get("merged_live_eval") or {})
    summary = dict(merged_live.get("summary_metrics") or {})
    per_hand = [dict(row) for row in list(merged_live.get("per_hand_report") or [])]
    legacy = dict((merged_live.get("legacy_report_sections") or {}).get("postflop_actor_recovery") or {})

    assert "inference_bridge_conflict_hands_count" in summary
    assert "inference_bridge_conflict_events_total" in summary
    assert "postflop_actor_recovery_failure_reason_counts" in summary
    assert "postflop_actor_recovery_order_basis_failure_reason_counts" in summary
    assert "failure_reason_counts" in legacy
    assert per_hand
    assert all("inference_bridge_conflict_count" in row for row in per_hand)
    assert all("postflop_actor_recovery_failure_reason_counts" in row for row in per_hand)
    assert all("postflop_actor_recovery_order_basis_failure_reason_counts" in row for row in per_hand)

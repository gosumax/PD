"""Read-only adapters that compare selected golden cases with the old pipeline."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def compare_old_pipeline_case(case: dict[str, Any], comparison: dict[str, Any]) -> dict[str, Any]:
    """Run one explicitly selected old-pipeline adapter and classify its result."""
    adapter = str(comparison.get("adapter") or "none")
    if adapter == "none":
        return {
            "status": str(comparison.get("expected_status") or "NOT_YET_WIRED"),
            "adapter": adapter,
            "details": {"executed": False},
        }
    functions = {
        "chat_parser_board": _compare_chat_parser_board,
        "hand_aggregator_events": _compare_hand_aggregator_events,
        "hand_assembler_shape": _compare_hand_assembler_shape,
        "legacy_multi_hand_wrapper": _compare_legacy_multi_hand_wrapper,
    }
    passed, details = functions[adapter](case)
    return {
        "status": "OLD_PASS" if passed else "OLD_FAIL",
        "adapter": adapter,
        "details": {"executed": True, **details},
    }


def _observations(case: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = [dict(row) for row in case.get("source", [])]
    return rows, {str(row["observation_id"]): row for row in rows}


def _observed_actor(event: dict[str, Any]) -> str | None:
    if dict(event.get("field_truth") or {}).get("actor") != "observed":
        return None
    actor = str(event.get("actor") or "").strip()
    return actor or None


def _row_from_event(
    event: dict[str, Any],
    observation: dict[str, Any],
    occurrence_index: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_type": str(event.get("event_type") or ""),
        "hand_id": str(event.get("hand_ref") or ""),
        "line_hash": str(event.get("occurrence_id") or ""),
        "line_index": int(occurrence_index),
        "raw_line": str(observation.get("text") or ""),
        "normalized_line": " ".join(str(observation.get("text") or "").lower().split()),
        "street": str(event.get("street") or "preflop"),
        "_golden_event_id": str(event.get("event_id") or ""),
        "_golden_occurrence_id": str(event.get("occurrence_id") or ""),
    }
    actor = _observed_actor(event)
    if actor:
        row["nick_resolved"] = actor
        row["nick_raw"] = actor
    if dict(event.get("field_truth") or {}).get("amount") == "observed" and event.get("amount") is not None:
        row["amount"] = event.get("amount")
    if dict(event.get("field_truth") or {}).get("cards") == "observed" and event.get("cards") is not None:
        row["cards"] = list(event.get("cards") or [])
    return row


def _source_ordered_rows(case: dict[str, Any], *, repeated_observations: bool) -> list[dict[str, Any]]:
    observations, by_id = _observations(case)
    observation_index = {str(row["observation_id"]): index for index, row in enumerate(observations)}
    occurrence_order = {
        occurrence_id: index
        for index, occurrence_id in enumerate(
            dict.fromkeys(str(row.get("occurrence_id") or "") for row in observations)
        )
    }
    rows_by_observation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in case.get("expected_events", []):
        event = dict(event)
        if event.get("truth_status") != "observed":
            continue
        evidence = [str(value) for value in event.get("evidence", [])]
        if not repeated_observations:
            evidence = evidence[:1]
        for observation_id in evidence:
            observation = by_id[observation_id]
            rows_by_observation[observation_id].append(
                _row_from_event(
                    event,
                    observation,
                    occurrence_order[str(event.get("occurrence_id") or "")],
                )
            )

    ordered: list[dict[str, Any]] = []
    for observation in observations:
        observation_id = str(observation["observation_id"])
        if observation.get("kind") == "hand_marker" and observation.get("marker") == "start":
            ordered.append(
                {
                    "event_type": "hand_start",
                    "hand_id": str(observation.get("hand_ref") or ""),
                    "line_hash": str(observation.get("occurrence_id") or ""),
                    "line_index": occurrence_order[str(observation.get("occurrence_id") or "")],
                    "raw_line": str(observation.get("text") or "hand start"),
                    "street": "preflop",
                    "_source_observation_id": observation_id,
                    "_source_frame": int(observation.get("frame") or 0),
                }
            )
        for row in rows_by_observation.get(observation_id, []):
            row["_source_observation_id"] = observation_id
            row["_source_frame"] = int(observation.get("frame") or 0)
            ordered.append(row)

    ordered.sort(
        key=lambda row: (
            int(row.get("_source_frame") or 0),
            observation_index.get(str(row.get("_source_observation_id") or ""), 0),
        )
    )
    for index, row in enumerate(ordered):
        row["_event_index"] = index
    return ordered


def _seat_map(case: dict[str, Any]) -> dict[int, str]:
    merged: dict[int, str] = {}
    for hand in case.get("expected_hands", []):
        for seat, player in dict(hand.get("seat_map") or {}).items():
            merged[int(seat)] = str(player)
    return merged


def _frames(case: dict[str, Any]) -> list[Any]:
    from app.models.frame_record import FrameResult

    rows = _source_ordered_rows(case, repeated_observations=True)
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_frame[int(row.pop("_source_frame", 0))].append(row)
    max_frame = max((int(row.get("frame") or 0) for row in case.get("source", [])), default=0)
    seat_map = _seat_map(case)
    frames: list[FrameResult] = []
    for frame_index in range(max_frame + 1):
        frames.append(
            FrameResult(
                parser_meta={"frame_index": frame_index},
                table_context={"chat_events": by_frame.get(frame_index, []), "seat_map": seat_map},
            )
        )
    return frames


def _expected_observed_event_ids(case: dict[str, Any]) -> list[str]:
    return [
        str(event["event_id"])
        for event in case.get("expected_events", [])
        if event.get("truth_status") == "observed"
    ]


def _compare_hand_aggregator_events(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from app.pipeline.hand_aggregator import HandAggregator

    merged = HandAggregator()._merge_canonical_events(_frames(case))
    actual_ids = [str(row.get("_golden_event_id")) for row in merged if row.get("_golden_event_id")]
    expected_ids = _expected_observed_event_ids(case)
    missing = list((Counter(expected_ids) - Counter(actual_ids)).elements())
    extra = list((Counter(actual_ids) - Counter(expected_ids)).elements())
    return Counter(actual_ids) == Counter(expected_ids), {
        "expected_event_count": len(expected_ids),
        "actual_event_count": len(actual_ids),
        "missing_event_ids": missing,
        "extra_event_ids": extra,
    }


def _compare_chat_parser_board(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from app.parsers.chat_parser import ChatParser

    rows = _source_ordered_rows(case, repeated_observations=False)
    poker_rows = [row for row in rows if row.get("_golden_event_id")]
    old_board = ChatParser().extract_board_cards(poker_rows)
    expected_board = list((case.get("expected_hands") or [{}])[0].get("board") or [])
    return old_board == expected_board, {
        "expected_board": expected_board,
        "old_board": old_board,
    }


def _assembled_event_ids(hand: dict[str, Any], index_to_id: dict[int, str]) -> list[str]:
    rows: list[dict[str, Any]] = []
    for key in ("forced_bets", "preflop_events", "flop_events", "turn_events", "river_events"):
        rows.extend(dict(row) for row in hand.get(key, []))
    for key in ("flop_marker", "turn_marker", "river_marker"):
        if isinstance(hand.get(key), dict):
            rows.append(dict(hand[key]))
    for key in ("showdown_events", "winner_events", "uncalled_bet_returned_events"):
        rows.extend(dict(row) for row in hand.get(key, []))
    event_ids: list[str] = []
    for row in rows:
        event_index = (row.get("source") or {}).get("event_index")
        if isinstance(event_index, int) and event_index in index_to_id:
            event_ids.append(index_to_id[event_index])
    return event_ids


def _compare_hand_assembler_shape(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from app.pipeline.hand_assembler import HandAssembler

    rows = _source_ordered_rows(case, repeated_observations=False)
    index_to_id = {
        int(row["_event_index"]): str(row["_golden_event_id"])
        for row in rows
        if row.get("_golden_event_id")
    }
    seat_map = _seat_map(case)
    max_seats = max(seat_map, default=8)
    starting_stacks = {player: 10000 for player in seat_map.values()}
    bundle = HandAssembler(max_seats=max_seats).assemble(
        rows,
        seat_map=seat_map,
        starting_stacks=starting_stacks,
    )
    actual_hands = list(bundle.get("hands") or [])
    expected_hands = list(case.get("expected_hands") or [])
    hand_details: list[dict[str, Any]] = []
    passed = len(actual_hands) == len(expected_hands)
    actual_by_id = {str(hand.get("hand_id") or ""): hand for hand in actual_hands}
    for expected_hand in expected_hands:
        hand_ref = str(expected_hand.get("hand_ref") or "")
        actual = actual_by_id.get(hand_ref)
        expected_ids = [
            str(event_id)
            for event_id in expected_hand.get("event_ids", [])
            if str(event_id) in set(index_to_id.values())
        ]
        actual_ids = _assembled_event_ids(actual or {}, index_to_id)
        hand_passed = actual is not None and Counter(actual_ids) == Counter(expected_ids)
        passed = passed and hand_passed
        hand_details.append(
            {
                "hand_ref": hand_ref,
                "expected_event_ids": expected_ids,
                "actual_event_ids": actual_ids,
                "passed": hand_passed,
            }
        )
    return passed, {
        "expected_hand_count": len(expected_hands),
        "actual_hand_count": len(actual_hands),
        "hands": hand_details,
    }


def _compare_legacy_multi_hand_wrapper(case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from app.pipeline.hand_aggregator import HandAggregator

    record = HandAggregator().aggregate_frames(_frames(case))
    expected_hand_count = len(case.get("expected_hands", []))
    assembled_hand_count = len(record.assembled_hands)
    unscoped_action_count = len(record.actions)
    singular_identity = bool(record.hand_id)
    # A single HandRecord with one hand_id and unscoped actions cannot be the
    # primary contract for a sequence containing multiple domain hands.
    passed = not (
        expected_hand_count > 1
        and singular_identity
        and unscoped_action_count > 0
    )
    return passed, {
        "expected_hand_count": expected_hand_count,
        "assembled_hand_count": assembled_hand_count,
        "top_level_hand_id": record.hand_id,
        "unscoped_top_level_action_count": unscoped_action_count,
    }

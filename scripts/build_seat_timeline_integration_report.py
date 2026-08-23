#!/usr/bin/env python
"""Build post-run Seat Timeline evaluation artifacts.

The production parser must already have finished.  Audit labels are read only
here, after extraction and SHADOW reconciliation, and are never fed back into
candidate generation or action admission.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from html import escape
import json
import mmap
from pathlib import Path
from typing import Any, Iterable, Mapping


VOLUNTARY = ("CALL", "CHECK", "RAISE", "BET", "ALL_IN")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _value_end(data: mmap.mmap, start: int) -> int:
    opening = data[start]
    if opening not in (ord("{"), ord("[")):
        raise ValueError("expected structured JSON value")
    closing = ord("}") if opening == ord("{") else ord("]")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(data)):
        byte = data[index]
        if in_string:
            if escaped:
                escaped = False
            elif byte == ord("\\"):
                escaped = True
            elif byte == ord('"'):
                in_string = False
            continue
        if byte == ord('"'):
            in_string = True
        elif byte == opening:
            depth += 1
        elif byte == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("unterminated JSON value")


def _extract_top_level(path: Path, key: str) -> Any:
    marker = f'\n  "{key}": '.encode("utf-8")
    with path.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        offset = data.find(marker)
        if offset < 0:
            raise KeyError(f"top-level key not found: {key}")
        start = offset + len(marker)
        while data[start] in b" \r\n\t":
            start += 1
        end = _value_end(data, start)
        return json.loads(data[start:end])


def _production_header(path: Path) -> dict[str, Any]:
    production_marker = b'\n  "production_result": {'
    data_marker = b'\n    "data": '
    with path.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        production = data.find(production_marker)
        if production < 0:
            raise KeyError("production_result not found")
        start = data.find(b"{", production) + 1
        data_key = data.find(data_marker, start)
        if data_key < 0:
            raise KeyError("production_result.data not found")
        prefix = bytes(data[start:data_key]).rstrip().rstrip(b",")
        return json.loads(b"{" + prefix + b"}")


def _iter_array_objects(path: Path, key: str) -> Iterable[dict[str, Any]]:
    marker = f'"{key}": ['.encode("utf-8")
    with path.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        found = data.find(marker)
        if found < 0:
            return
        index = found + len(marker)
        while index < len(data):
            while index < len(data) and data[index] in b" \r\n\t,":
                index += 1
            if index >= len(data) or data[index] == ord("]"):
                break
            if data[index] != ord("{"):
                raise ValueError(f"expected object in {key} at byte {index}")
            end = _value_end(data, index)
            yield json.loads(data[index:end])
            index = end


def _candidate_rows(seat_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for hand in seat_payload.get("per_hand_reports") or []:
        report = dict(hand.get("report") or {})
        for candidate in report.get("candidates") or []:
            row = dict(candidate)
            row["assembled_hand_id"] = hand.get("hand_id")
            row["assembled_epoch_id"] = hand.get("authoritative_epoch_id")
            rows.append(row)
    return rows


def _match_gt(
    predictions: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    *,
    tolerance_frames: int,
) -> tuple[list[dict[str, Any]], set[int], set[int]]:
    choices: list[tuple[int, int, int]] = []
    for p_index, predicted in enumerate(predictions):
        p_seat = int(predicted.get("seat") or -1)
        p_action = str(predicted.get("action") or "")
        p_frame = int(predicted.get("representative_frame") or -10**9)
        p_start = int(predicted.get("frame_start") or p_frame)
        p_end = int(predicted.get("frame_end") or p_frame)
        for t_index, expected in enumerate(truth):
            if (
                int(expected.get("seat") or -2) != p_seat
                or str(expected.get("action_candidate") or "") != p_action
            ):
                continue
            t_frame = int(expected.get("representative_frame") or -10**9)
            t_start = int(expected.get("start_frame") or t_frame)
            t_end = int(expected.get("end_frame") or t_frame)
            overlaps = max(p_start, t_start) <= min(p_end, t_end)
            distance = abs(p_frame - t_frame)
            if overlaps or distance <= int(tolerance_frames):
                choices.append((0 if overlaps else distance, p_index, t_index))
    matched_predictions: set[int] = set()
    matched_truth: set[int] = set()
    matches: list[dict[str, Any]] = []
    for distance, p_index, t_index in sorted(choices):
        if p_index in matched_predictions or t_index in matched_truth:
            continue
        matched_predictions.add(p_index)
        matched_truth.add(t_index)
        matches.append(
            {
                "prediction_index": p_index,
                "truth_index": t_index,
                "frame_distance": distance,
                "occurrence_id": predictions[p_index].get("occurrence_id"),
                "audit_event_id": truth[t_index].get("event_id"),
            }
        )
    return matches, matched_predictions, matched_truth


def _score(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _residual_error_pairs(
    predictions: list[dict[str, Any]],
    truth: list[dict[str, Any]],
    matched_predictions: set[int],
    matched_truth: set[int],
    *,
    tolerance_frames: int,
) -> list[dict[str, Any]]:
    choices: list[tuple[int, int, int]] = []
    for p_index, predicted in enumerate(predictions):
        if p_index in matched_predictions:
            continue
        p_frame = int(predicted.get("representative_frame") or -10**9)
        p_start = int(predicted.get("frame_start") or p_frame)
        p_end = int(predicted.get("frame_end") or p_frame)
        for t_index, expected in enumerate(truth):
            if t_index in matched_truth:
                continue
            t_frame = int(expected.get("representative_frame") or -10**9)
            t_start = int(expected.get("start_frame") or t_frame)
            t_end = int(expected.get("end_frame") or t_frame)
            overlaps = max(p_start, t_start) <= min(p_end, t_end)
            distance = abs(p_frame - t_frame)
            if overlaps or distance <= int(tolerance_frames):
                choices.append((0 if overlaps else distance, p_index, t_index))
    used_predictions: set[int] = set()
    used_truth: set[int] = set()
    pairs: list[dict[str, Any]] = []
    for distance, p_index, t_index in sorted(choices):
        if p_index in used_predictions or t_index in used_truth:
            continue
        predicted = predictions[p_index]
        expected = truth[t_index]
        same_seat = int(predicted.get("seat") or -1) == int(
            expected.get("seat") or -2
        )
        same_action = str(predicted.get("action") or "") == str(
            expected.get("action_candidate") or ""
        )
        if same_seat and not same_action:
            error = "WRONG_ACTION"
        elif same_action and not same_seat:
            error = "WRONG_SEAT"
        else:
            error = "WRONG_ACTION_AND_SEAT"
        used_predictions.add(p_index)
        used_truth.add(t_index)
        pairs.append(
            {
                "prediction_index": p_index,
                "truth_index": t_index,
                "frame_distance": distance,
                "error": error,
                "predicted_action": predicted.get("action"),
                "expected_action": expected.get("action_candidate"),
                "predicted_seat": predicted.get("seat"),
                "expected_seat": expected.get("seat"),
            }
        )
    return pairs


def _production_summary(hands: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    hand_count = 0
    primary_count = 0
    primary_provenance: Counter[str] = Counter()
    primary_status: Counter[str] = Counter()
    primary_report_counts: Counter[str] = Counter()
    rules_summary: Counter[str] = Counter()
    lifecycle: Counter[str] = Counter()
    settlement_status: Counter[str] = Counter()
    ledger_math_status: Counter[str] = Counter()
    ledger_formal_status: Counter[str] = Counter()
    primary_event_ids: Counter[str] = Counter()
    required_response_blockers = 0
    hh_count = 0
    settlement_count = 0
    for raw_hand in hands:
        hand = dict(raw_hand)
        hand_count += 1
        primary = list(hand.get("primary_betting_events") or [])
        primary_count += len(primary)
        for event in primary:
            primary_provenance[str(event.get("provenance_status") or "UNKNOWN")] += 1
            primary_status[str(event.get("status") or "UNKNOWN")] += 1
            event_id = str(event.get("primary_event_id") or "").strip()
            if event_id:
                primary_event_ids[event_id] += 1
        primary_report = dict(hand.get("primary_betting_report") or {})
        for key in (
            "direct_actions",
            "derived_actions",
            "unresolved_actions",
            "contradicted_actions",
            "rejected_illegal_actions",
            "illegal_transitions",
            "unresolved_action_slots",
            "contradicted_action_slots",
        ):
            primary_report_counts[key] += int(primary_report.get(key) or 0)
        rules = dict(hand.get("rules_validation") or {})
        summary = dict(rules.get("summary") or rules.get("counts") or {})
        for key in (
            "events_analyzed",
            "impossible_count",
            "suspicious_count",
            "forensic_flags_count",
        ):
            rules_summary[key] += int(summary.get(key) or 0)
        lifecycle_row = dict(hand.get("lifecycle") or {})
        lifecycle[str(lifecycle_row.get("range_edge_class") or "UNKNOWN")] += 1
        settlement = dict(hand.get("settlement") or {})
        settlement_status[str(settlement.get("status") or "UNKNOWN")] += 1
        ledger = dict(hand.get("continuous_chip_math_report") or {})
        ledger_math_status[str(ledger.get("math_status") or "UNKNOWN")] += 1
        formal = dict(ledger.get("formal_validation_summary") or {})
        for key, value in dict(formal.get("status_counts") or {}).items():
            ledger_formal_status[str(key)] += int(value or 0)
        required_response_blockers += sum(
            str(row.get("kind") or "") == "mandatory_required_action_blocker"
            for row in list(hand.get("unresolved_facts") or [])
            if isinstance(row, Mapping)
        )
        hh_count += bool(hand.get("hh_like_canonical_order"))
        settlement_count += len(hand.get("winner_events") or []) + len(
            hand.get("uncalled_bet_returned_events") or []
        )
    return {
        "hands": hand_count,
        "primary_events": primary_count,
        "primary_provenance": dict(sorted(primary_provenance.items())),
        "primary_validation_status": dict(sorted(primary_status.items())),
        "primary_report_counts": dict(sorted(primary_report_counts.items())),
        "rules_validation_summary": dict(sorted(rules_summary.items())),
        "lifecycle": dict(sorted(lifecycle.items())),
        "required_response_blockers": int(required_response_blockers),
        "ledger_math_status": dict(sorted(ledger_math_status.items())),
        "ledger_formal_validation": dict(sorted(ledger_formal_status.items())),
        "settlement_status": dict(sorted(settlement_status.items())),
        "duplicate_primary_event_ids": sum(
            count - 1 for count in primary_event_ids.values() if count > 1
        ),
        "hands_with_hh_order": hh_count,
        "settlement_events": settlement_count,
    }


def _frame_is_covered(row: Mapping[str, Any], ranges: Iterable[Mapping[str, Any]]) -> bool:
    frame = int(row.get("representative_frame") or -1)
    return any(
        int(scope.get("start_frame") or 0) <= frame <= int(scope.get("end_frame") or -1)
        for scope in ranges
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "occurrence_id",
        "hand_epoch_id",
        "street",
        "representative_frame",
        "seat",
        "player",
        "action",
        "raw_action",
        "action_confidence",
        "identity_evidence_type",
        "actor_status",
        "stack_validation",
        "boundary_safe",
        "disposition",
        "rejection_reasons",
        "gt_status",
        "gt_actor_status",
        "gt_event_id",
        "action_crop_ref",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(row.get(key), ensure_ascii=False)
                    if isinstance(row.get(key), (dict, list))
                    else row.get(key)
                    for key in columns
                }
            )


def _write_gallery(path: Path, rows: list[dict[str, Any]]) -> None:
    cards = []
    for row in rows:
        image = str(row.get("action_crop_ref") or "")
        image_uri = Path(image).as_uri() if image and Path(image).is_file() else ""
        cards.append(
            "<article>"
            f"<img src='{escape(image_uri)}' alt='seat crop'>"
            f"<b>{escape(str(row.get('action') or 'UNKNOWN'))}</b> "
            f"seat {int(row.get('seat') or 0)} frame {int(row.get('representative_frame') or 0)}"
            f"<br>{escape(str(row.get('player') or 'UNRESOLVED'))}"
            f"<br>scope={escape(str(row.get('boundary_safe')))} "
            f"actor={escape(str(row.get('actor_status')))}"
            f"<br>disposition={escape(str(row.get('disposition') or 'UNSCOPED'))}"
            f"<br>GT={escape(str(row.get('gt_status') or 'UNASSESSED'))}"
            f"<br>OCR={escape(str(row.get('raw_action') or ''))}"
            "</article>"
        )
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Seat Timeline</title>"
        "<style>body{font:14px system-ui;background:#111;color:#eee}main{display:grid;"
        "grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}article{"
        "background:#222;padding:10px;border-radius:8px}img{width:100%;height:110px;"
        "object-fit:contain;background:#000}b{color:#8fe}</style><h1>Seat Timeline "
        "production SHADOW gallery</h1><main>"
        + "".join(cards)
        + "</main>",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    shadow = Path(args.shadow_smoke).resolve()
    off = Path(args.off_smoke).resolve()
    extraction_path = Path(args.extraction).resolve()
    audit_path = Path(args.audit_events).resolve()
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    extraction = dict(_load_json(extraction_path))
    audit_payload = dict(_load_json(audit_path))
    audit_summary_path = (
        Path(args.audit_summary).resolve()
        if args.audit_summary
        else audit_path.with_name("summary.json")
    )
    audit_summary = dict(_load_json(audit_summary_path))
    audit_ranges = list((audit_summary.get("dataset") or {}).get("time_ranges") or [])
    predictions = [
        dict(row)
        for row in extraction.get("candidates") or []
        if str(row.get("action") or "") in VOLUNTARY
    ]
    truth = [
        dict(row)
        for row in audit_payload.get("events") or []
        if str(row.get("action_candidate") or "") in VOLUNTARY
    ]
    covered_prediction_pairs = [
        (index, row)
        for index, row in enumerate(predictions)
        if _frame_is_covered(row, audit_ranges)
    ]
    covered_predictions = [row for _, row in covered_prediction_pairs]
    covered_truth = [row for row in truth if _frame_is_covered(row, audit_ranges)]
    matches, matched_predictions, matched_truth = _match_gt(
        covered_predictions,
        covered_truth,
        tolerance_frames=int(args.tolerance_frames),
    )
    covered_to_global = {
        local_index: global_index
        for local_index, (global_index, _) in enumerate(covered_prediction_pairs)
    }
    match_by_prediction: dict[int, dict[str, Any]] = {}
    for match in matches:
        global_index = covered_to_global[int(match["prediction_index"])]
        match["covered_prediction_index"] = int(match["prediction_index"])
        match["prediction_index"] = global_index
        match_by_prediction[global_index] = match
    residual_pairs = _residual_error_pairs(
        covered_predictions,
        covered_truth,
        matched_predictions,
        matched_truth,
        tolerance_frames=int(args.tolerance_frames),
    )
    residual_by_prediction: dict[int, dict[str, Any]] = {}
    for pair in residual_pairs:
        global_index = covered_to_global[int(pair["prediction_index"])]
        pair["covered_prediction_index"] = int(pair["prediction_index"])
        pair["prediction_index"] = global_index
        residual_by_prediction[global_index] = pair

    seat_payload = dict(_extract_top_level(shadow, "seat_timeline"))
    performance = dict(_extract_top_level(shadow, "performance"))
    shadow_header = _production_header(shadow)
    off_header = _production_header(off)
    short_shadow_header = (
        _production_header(Path(args.short_shadow_smoke).resolve())
        if args.short_shadow_smoke
        else {}
    )
    short_off_header = (
        _production_header(Path(args.short_off_smoke).resolve())
        if args.short_off_smoke
        else {}
    )
    scoped_by_id = {
        str(row.get("occurrence_id") or ""): row
        for row in _candidate_rows(seat_payload)
    }
    for scoped in list(scoped_by_id.values()):
        source_occurrence_id = str(
            (scoped.get("recognition_evidence") or {}).get(
                "source_occurrence_id"
            )
            or ""
        )
        if source_occurrence_id:
            scoped_by_id[source_occurrence_id] = scoped
    event_rows: list[dict[str, Any]] = []
    for index, predicted in enumerate(predictions):
        row = {**predicted, **dict(scoped_by_id.get(str(predicted.get("occurrence_id"))) or {})}
        match = match_by_prediction.get(index)
        residual = residual_by_prediction.get(index)
        covered = _frame_is_covered(predicted, audit_ranges)
        row["gt_status"] = (
            "TP"
            if match
            else str(residual.get("error"))
            if residual
            else "EXTRA"
            if covered
            else "UNASSESSED"
        )
        row["gt_event_id"] = (
            match.get("audit_event_id")
            if match
            else covered_truth[int(residual["truth_index"])].get("event_id")
            if residual
            else None
        )
        if match:
            expected = covered_truth[int(match["truth_index"])]
            predicted_player = str(row.get("player") or "").strip().casefold()
            expected_player = str(expected.get("player") or "").strip().casefold()
            actor_evaluation = (
                "UNRESOLVED"
                if not predicted_player
                or str(row.get("actor_status") or "") == "UNRESOLVED"
                else "EXACT"
                if predicted_player == expected_player
                else "WRONG"
            )
            row["gt_actor_status"] = actor_evaluation
            match["actor_evaluation"] = actor_evaluation
            match["predicted_player"] = row.get("player")
            match["expected_player"] = expected.get("player")
        else:
            row["gt_actor_status"] = "UNASSESSED"
        event_rows.append(row)

    overall = _score(
        len(matched_predictions),
        len(covered_predictions) - len(matched_predictions),
        len(covered_truth) - len(matched_truth),
    )
    by_action: dict[str, Any] = {}
    for action in VOLUNTARY:
        predicted_indices = {
            index
            for index, row in enumerate(covered_predictions)
            if str(row.get("action")) == action
        }
        truth_indices = {
            index
            for index, row in enumerate(covered_truth)
            if str(row.get("action_candidate")) == action
        }
        tp = len(predicted_indices & matched_predictions)
        by_action[action] = _score(
            tp,
            len(predicted_indices) - tp,
            len(truth_indices) - tp,
        )
    residual_counts = Counter(str(row.get("error") or "UNKNOWN") for row in residual_pairs)
    residual_prediction_indices = {
        int(row["covered_prediction_index"]) for row in residual_pairs
    }
    residual_truth_indices = {int(row["truth_index"]) for row in residual_pairs}
    actor_evaluation_counts = Counter(
        str(row.get("gt_actor_status") or "UNASSESSED")
        for row in event_rows
        if row.get("gt_status") == "TP"
    )

    dispositions = Counter(
        str(row.get("disposition") or "UNSCOPED") for row in event_rows
    )
    actor_status = Counter(
        str(row.get("actor_status") or "UNRESOLVED") for row in event_rows
    )
    stack_context = Counter(
        "BEFORE_AFTER"
        if row.get("stack_before_trusted") and row.get("stack_after_trusted")
        else "BEFORE_ONLY"
        if row.get("stack_before_trusted")
        else "AFTER_ONLY"
        if row.get("stack_after_trusted")
        else "NEITHER"
        for row in event_rows
    )
    action_dispositions: dict[str, dict[str, int]] = {}
    for action in VOLUNTARY:
        action_dispositions[action] = dict(
            sorted(
                Counter(
                    str(row.get("disposition") or "UNSCOPED")
                    for row in event_rows
                    if str(row.get("action") or "") == action
                ).items()
            )
        )

    def evidence_ref(row: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "occurrence_id": row.get("occurrence_id"),
            "hand_epoch_id": row.get("hand_epoch_id"),
            "street": row.get("street"),
            "seat": row.get("seat"),
            "player": row.get("player"),
            "action": row.get("action"),
            "representative_frame": row.get("representative_frame"),
            "disposition": row.get("disposition"),
            "rejection_reasons": row.get("rejection_reasons"),
            "gt_status": row.get("gt_status"),
            "action_crop_ref": row.get("action_crop_ref"),
        }

    aggregate_shadow_metrics: Counter[str] = Counter()
    for hand in list(seat_payload.get("per_hand_reports") or []):
        metrics = dict((hand.get("report") or {}).get("metrics") or {})
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                aggregate_shadow_metrics[str(key)] += int(value)
    production = _production_summary(_iter_array_objects(shadow, "assembled_hands"))
    historical_off_production = _production_summary(
        _iter_array_objects(off, "assembled_hands")
    )
    source = dict(extraction.get("source") or {})
    api_calls = int(
        dict(_extract_top_level(shadow, "pipeline")).get("api_calls_this_run")
        or 0
    )
    semantic_equal = bool(
        shadow_header.get("semantic_sha256")
        and shadow_header.get("semantic_sha256")
        == off_header.get("semantic_sha256")
    )
    short_semantic_equal = bool(
        short_shadow_header.get("semantic_sha256")
        and short_shadow_header.get("semantic_sha256")
        == short_off_header.get("semantic_sha256")
        and short_shadow_header.get("hand_semantic_sha256")
        == short_off_header.get("hand_semantic_sha256")
    )
    full_baseline_comparable = bool(args.off_baseline_comparable)
    per_action_precision_safe = all(
        float(by_action[action]["precision"]) >= 0.90 for action in VOLUNTARY
    )
    safety_gates = {
        "source_sha_matches_audit_manifest": (
            str(source.get("original_video_sha256") or "")
            == str(args.expected_video_sha256)
        ),
        "source_size_matches_audit_manifest": int(
            source.get("original_video_size_bytes") or 0
        )
        == int(args.expected_video_size),
        "audit_labels_not_used_as_input": not bool(
            source.get("audit_labels_used_as_input")
        ),
        "api_calls_zero": api_calls == 0,
        "short_current_revision_off_equivalence": short_semantic_equal,
        "full_same_revision_off_equivalence_available": (
            full_baseline_comparable and semantic_equal
        ),
        "primary_illegal_transitions_zero": (
            int(
                (production.get("primary_report_counts") or {}).get(
                    "illegal_transitions", 0
                )
            )
            == 0
        ),
        "duplicate_primary_event_ids_zero": (
            int(production.get("duplicate_primary_event_ids") or 0) == 0
        ),
        "gt_precision_at_least_0_90": overall["precision"] >= 0.90,
        "every_action_precision_at_least_0_90": per_action_precision_safe,
        "trusted_before_after_stack_context_present": int(
            stack_context.get("BEFORE_AFTER") or 0
        )
        > 0,
        "scope_has_resolved_safe_candidates": any(
            bool(row.get("boundary_safe"))
            and str(row.get("actor_status")) == "RESOLVED"
            for row in event_rows
        ),
    }
    report = {
        "schema_version": "seat-timeline-integration-report.v1",
        "input_policy": {
            "production_inputs": ["source_video_pixels", "production_roi", "generic_action_vocabulary"],
            "audit_labels_used_only_after_run_for_evaluation": True,
            "hardcoded_hand_frame_nickname_amount_exceptions": False,
        },
        "source_proof": source,
        "shadow": {
            "smoke": str(shadow),
            "production_header": shadow_header,
            "off_production_header": off_header,
            "historical_off_baseline_comparable": full_baseline_comparable,
            "historical_off_semantic_equal": semantic_equal,
            "short_current_revision_ab": {
                "shadow": short_shadow_header,
                "off": short_off_header,
                "semantic_and_hand_semantic_equal": short_semantic_equal,
            },
            "api_calls": api_calls,
            "scope": dict(seat_payload.get("scope") or {}),
            "performance": performance,
        },
        "extraction": dict(extraction.get("metrics") or {}),
        "evaluation": {
            "policy": {
                "match_keys": ["seat", "action", "overlapping_interval_or_frame_tolerance"],
                "tolerance_frames": int(args.tolerance_frames),
            },
            "ground_truth_voluntary_events": len(covered_truth),
            "predicted_voluntary_events_in_audit_coverage": len(covered_predictions),
            "predicted_voluntary_events_total_source": len(predictions),
            "predicted_unassessed_outside_audit_coverage": (
                len(predictions) - len(covered_predictions)
            ),
            "audit_coverage_ranges": len(audit_ranges),
            "overall": overall,
            "by_action": by_action,
            "error_analysis": {
                "wrong_action": int(residual_counts.get("WRONG_ACTION") or 0),
                "wrong_seat": int(residual_counts.get("WRONG_SEAT") or 0),
                "wrong_action_and_seat": int(
                    residual_counts.get("WRONG_ACTION_AND_SEAT") or 0
                ),
                "extra_unpaired": int(
                    len(covered_predictions)
                    - len(matched_predictions)
                    - len(residual_prediction_indices)
                ),
                "missed_unpaired": int(
                    len(covered_truth)
                    - len(matched_truth)
                    - len(residual_truth_indices)
                ),
                "actor_on_exact_action_seat_matches": dict(
                    sorted(actor_evaluation_counts.items())
                ),
                "ambiguous_or_unresolved_actor_bindings": int(
                    actor_status.get("UNRESOLVED") or 0
                ),
                "residual_pairs": residual_pairs,
            },
            "matches": matches,
        },
        "reconciliation": {
            "dispositions": dict(sorted(dispositions.items())),
            "actor_status": dict(sorted(actor_status.items())),
            "stack_context": dict(sorted(stack_context.items())),
            "action_by_action": action_dispositions,
            "shadow_metrics": dict(sorted(aggregate_shadow_metrics.items())),
            "safe_bound_candidates": sum(
                bool(row.get("boundary_safe"))
                and str(row.get("actor_status")) == "RESOLVED"
                for row in event_rows
            ),
            "exact_conflicts": [
                evidence_ref(row)
                for row in event_rows
                if str(row.get("disposition") or "") == "CONFLICT"
            ],
            "scope_rejected_or_unresolved": [
                evidence_ref(row)
                for row in event_rows
                if row.get("rejection_reasons")
                or str(row.get("disposition") or "") == "UNRESOLVED"
            ],
            "final_reconstruction_changes": [],
            "final_reconstruction_changes_reason": "APPLY_NOT_RUN_SAFETY_GATE_FAILED",
        },
        "production": production,
        "historical_off_production": historical_off_production,
        "safety_gates": safety_gates,
        "apply_gate": {
            "passed": all(safety_gates.values()),
            "decision": "RUN_APPLY" if all(safety_gates.values()) else "KEEP_SHADOW_ONLY",
            "failed": [key for key, value in safety_gates.items() if not value],
        },
    }
    _json_dump(output / "integration_report.json", report)
    _json_dump(output / "events_with_gt.json", event_rows)
    _write_csv(output / "events_with_gt.csv", event_rows)
    _write_gallery(output / "gallery.html", event_rows)
    _json_dump(
        output / "before_after.json",
        {
            "before_off": off_header,
            "after_shadow": shadow_header,
            "historical_baseline_comparable": full_baseline_comparable,
            "historical_semantic_equal": semantic_equal,
            "short_current_revision_ab_equal": short_semantic_equal,
            "production": production,
            "historical_off_production": historical_off_production,
            "seat_timeline": {
                "extraction": report["extraction"],
                "evaluation": report["evaluation"],
                "reconciliation": report["reconciliation"],
            },
        },
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shadow-smoke", required=True)
    parser.add_argument("--off-smoke", required=True)
    parser.add_argument("--extraction", required=True)
    parser.add_argument("--audit-events", required=True)
    parser.add_argument("--audit-summary")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--short-shadow-smoke")
    parser.add_argument("--short-off-smoke")
    parser.add_argument(
        "--off-baseline-comparable",
        action="store_true",
        help="assert that the full OFF artifact was produced from the same code/worktree",
    )
    parser.add_argument("--tolerance-frames", type=int, default=20)
    parser.add_argument("--expected-video-sha256", required=True)
    parser.add_argument("--expected-video-size", required=True, type=int)
    return parser


def main() -> int:
    report = run(build_parser().parse_args())
    print(json.dumps(report["apply_gate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

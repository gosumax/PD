#!/usr/bin/env python
"""Run real-video shadow HandEpoch validation through the existing pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.event_core import (
    FrameRate,
    FrameSize,
    create_source_identity_from_file,
    create_table_identity,
)
from app.pipeline.hand_pipeline import HandPipeline
from scripts import run_hand_assembly_live_eval as live_eval
from scripts import run_parallel_chunk_live_eval as chunk_eval


DEFAULT_END_SEC = 6 * 60 + 32
DEFAULT_STEP_SEC = 0.5
DEFAULT_TOLERANCE_SEC = 1.0
DEFAULT_SOURCE_KEY = "pokerdom:hand-epoch-smoke:smoke-01"
DEFAULT_LAYOUT_PROFILE = "pokerdom-8max-1920x1080:manual-roi-v1"
NON_SEMANTIC_RESULT_KEYS = frozenset({"parsed_at", "parse_duration_ms", "runtime_timing"})


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def semantic_result_projection(value: Any) -> Any:
    """Remove runtime-only fields before deterministic equivalence hashing."""

    if isinstance(value, Mapping):
        projected: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text in NON_SEMANTIC_RESULT_KEYS:
                continue
            if key_text == "frame_refs" and isinstance(item, list):
                projected[key_text] = [Path(str(row)).name for row in item]
            elif key_text in {"frame_ref", "image_path"} and isinstance(item, str):
                projected[key_text] = Path(item).name
            else:
                projected[key_text] = semantic_result_projection(item)
        return projected
    if isinstance(value, list):
        return [semantic_result_projection(item) for item in value]
    return value


def stable_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@contextmanager
def cv_compatible_video_path(path: Path):
    """Expose a temporary ASCII hard link for OpenCV on Windows when needed."""

    if str(path).isascii():
        yield path
        return
    alias_dir = Path(
        tempfile.mkdtemp(prefix="hand_epoch_video_", dir=str(path.anchor))
    )
    alias_path = alias_dir / f"source{path.suffix.lower()}"
    try:
        os.link(path, alias_path)
        yield alias_path
    finally:
        shutil.rmtree(alias_dir, ignore_errors=True)


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("timestamp must not be boolean")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("timestamp must not be blank")
        parts = text.split(":")
        if len(parts) == 1:
            seconds = float(parts[0])
        elif len(parts) == 2:
            seconds = float(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            seconds = (
                float(parts[0]) * 3600.0
                + float(parts[1]) * 60.0
                + float(parts[2])
            )
        else:
            raise ValueError(f"invalid timestamp: {value!r}")
    if seconds < 0.0:
        raise ValueError("timestamp must be non-negative")
    return seconds


def _format_timestamp(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    minutes, remainder = divmod(float(seconds), 60.0)
    return f"{int(minutes):02d}:{remainder:04.1f}"


def load_ground_truth(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        starts_raw = payload
        scored_start_raw: Any = starts_raw[0] if starts_raw else 0.0
        notes: list[str] = []
    elif isinstance(payload, dict):
        starts_raw = payload.get("confirmed_starts") or payload.get("starts") or []
        scored_start_raw = payload.get("scored_start", starts_raw[0] if starts_raw else 0.0)
        notes = [str(row) for row in payload.get("notes") or []]
    else:
        raise ValueError("ground truth must be a JSON object or list")
    starts = [_parse_timestamp(row) for row in starts_raw]
    if starts != sorted(starts):
        raise ValueError("ground-truth starts must be chronological")
    return {
        "confirmed_starts_sec": starts,
        "confirmed_starts": [_format_timestamp(row) for row in starts],
        "scored_start_sec": _parse_timestamp(scored_start_raw),
        "notes": notes,
    }


def _boundary_reasons(epoch: Mapping[str, Any], key: str) -> list[str]:
    return [str(row.get("reason")) for row in epoch.get(key) or []]


def summarize_epochs(
    epochs: Iterable[Mapping[str, Any]],
    *,
    fps: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for epoch in epochs:
        start = dict(epoch.get("start_boundary") or {})
        end_raw = epoch.get("end_boundary")
        end = dict(end_raw) if isinstance(end_raw, Mapping) else None
        start_frame = int(start["absolute_frame_index"])
        end_frame = int(end["absolute_frame_index"]) if end is not None else None
        start_sec = float(start_frame) / float(fps)
        end_sec = float(end_frame) / float(fps) if end_frame is not None else None
        table = dict(epoch.get("table_identity") or {})
        rows.append(
            {
                "epoch_id": epoch.get("epoch_id"),
                "ordinal": epoch.get("sequence_ordinal"),
                "table_id": table.get("table_id"),
                "start_sec": round(start_sec, 6),
                "start_timestamp": _format_timestamp(start_sec),
                "start_absolute_source_frame": start_frame,
                "end_sec": round(end_sec, 6) if end_sec is not None else None,
                "end_timestamp": _format_timestamp(end_sec),
                "end_absolute_source_frame": end_frame,
                "status": epoch.get("status"),
                "confidence": epoch.get("confidence"),
                "start_partial": bool(start.get("partial")),
                "start_boundary_reasons": _boundary_reasons(epoch, "start_evidence"),
                "end_boundary_reasons": _boundary_reasons(epoch, "end_evidence"),
                "start_evidence": epoch.get("start_evidence") or [],
                "end_evidence": epoch.get("end_evidence") or [],
                "occurrence_count": len(epoch.get("occurrence_refs") or []),
            }
        )
    return rows


def compact_shadow_payload(
    shadow: Mapping[str, Any],
    epochs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Retain boundary evidence chains without duplicating all membership refs."""

    if (
        "boundary_occurrence_diagnostics" in shadow
        and "occurrence_diagnostics" not in shadow
    ):
        return dict(shadow)
    memberships = list(shadow.get("occurrence_membership") or [])
    membership_by_occurrence = {
        str(row.get("occurrence_ref")): row
        for row in memberships
        if row.get("occurrence_ref")
    }
    ordinal_by_epoch = {
        str(epoch.get("epoch_id")): epoch.get("ordinal")
        for epoch in epochs
        if epoch.get("epoch_id")
    }
    boundary_refs = {
        str(ref)
        for epoch in epochs
        for evidence_key in ("start_evidence", "end_evidence")
        for evidence in epoch.get(evidence_key) or []
        for ref in evidence.get("occurrence_refs") or []
    }
    diagnostics = list(shadow.get("occurrence_diagnostics") or [])
    boundary_diagnostics: list[dict[str, Any]] = []
    for row in diagnostics:
        occurrence_id = str(row.get("occurrence_id") or "")
        if occurrence_id not in boundary_refs:
            continue
        membership = membership_by_occurrence.get(occurrence_id, {})
        boundary_diagnostics.append(
            {
                "occurrence_id": occurrence_id,
                "epoch_id": membership.get("epoch_id"),
                "epoch_ordinal": ordinal_by_epoch.get(str(membership.get("epoch_id") or "")),
                "membership_relationship": membership.get("relationship"),
                "event_type": row.get("event_type"),
                "actor": row.get("actor"),
                "confidence": row.get("confidence"),
                "status": row.get("status"),
                "replay_candidate_of": row.get("replay_candidate_of"),
                "first_absolute_frame_index": row.get("first_absolute_frame_index"),
                "last_absolute_frame_index": row.get("last_absolute_frame_index"),
                "normalized_text": row.get("normalized_text"),
            }
        )
    return {
        "status": shadow.get("status"),
        "error_type": shadow.get("error_type"),
        "error": shadow.get("error"),
        "message_observations": shadow.get(
            "message_observations",
            shadow.get("message_observations_in_call", 0),
        ),
        "message_occurrences": shadow.get(
            "message_occurrences",
            shadow.get("occurrences_in_call", 0),
        ),
        "occurrence_status_counts": dict(
            Counter(str(row.get("status")) for row in diagnostics)
        ),
        "occurrence_event_type_counts": dict(
            Counter(str(row.get("event_type")) for row in diagnostics)
        ),
        "membership_relationship_counts": dict(
            Counter(str(row.get("relationship")) for row in memberships)
        ),
        "boundary_occurrence_diagnostics": boundary_diagnostics,
        "pending_occurrence_refs": list(shadow.get("pending_occurrence_refs") or []),
    }


def compact_artifact_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compact a completed smoke payload without changing its measured results."""

    out = dict(payload)
    compact_epochs = []
    for epoch in list(out.get("detected_hand_epochs") or []):
        row = dict(epoch)
        row.pop("occurrence_refs", None)
        row.pop("source_observation_refs", None)
        compact_epochs.append(row)
    out["detected_hand_epochs"] = compact_epochs
    out["shadow"] = compact_shadow_payload(
        dict(out.get("shadow") or {}),
        compact_epochs,
    )
    return out


def compare_starts(
    detected_epochs: Sequence[Mapping[str, Any]],
    ground_truth: Mapping[str, Any],
    *,
    tolerance_sec: float,
) -> dict[str, Any]:
    gt_starts = [float(row) for row in ground_truth["confirmed_starts_sec"]]
    scored_start = float(ground_truth["scored_start_sec"])
    detections = [
        (index, float(epoch["start_sec"]), epoch)
        for index, epoch in enumerate(detected_epochs)
        if float(epoch["start_sec"]) >= scored_start
    ]
    candidates = sorted(
        (
            (abs(detected_sec - gt_sec), gt_index, detected_index)
            for gt_index, gt_sec in enumerate(gt_starts)
            for detected_index, (_, detected_sec, _) in enumerate(detections)
            if abs(detected_sec - gt_sec) <= tolerance_sec
        ),
        key=lambda row: (row[0], row[1], row[2]),
    )
    matched_gt: dict[int, int] = {}
    matched_detected: set[int] = set()
    for _, gt_index, detected_index in candidates:
        if gt_index in matched_gt or detected_index in matched_detected:
            continue
        matched_gt[gt_index] = detected_index
        matched_detected.add(detected_index)

    comparison: list[dict[str, Any]] = []
    absolute_deltas: list[float] = []
    for gt_index, gt_sec in enumerate(gt_starts):
        detected_index = matched_gt.get(gt_index)
        if detected_index is None:
            comparison.append(
                {
                    "gt_sec": gt_sec,
                    "gt_timestamp": _format_timestamp(gt_sec),
                    "detected_sec": None,
                    "detected_timestamp": None,
                    "delta_sec": None,
                    "result": "MISS",
                    "reason": None,
                    "confidence": None,
                    "epoch_id": None,
                }
            )
            continue
        _, detected_sec, epoch = detections[detected_index]
        delta = detected_sec - gt_sec
        absolute_deltas.append(abs(delta))
        comparison.append(
            {
                "gt_sec": gt_sec,
                "gt_timestamp": _format_timestamp(gt_sec),
                "detected_sec": detected_sec,
                "detected_timestamp": _format_timestamp(detected_sec),
                "delta_sec": round(delta, 6),
                "result": "MATCH",
                "reason": list(epoch.get("start_boundary_reasons") or []),
                "confidence": epoch.get("confidence"),
                "epoch_id": epoch.get("epoch_id"),
            }
        )

    last_gt = max(gt_starts) if gt_starts else scored_start
    unmatched = [row for index, row in enumerate(detections) if index not in matched_detected]
    extra_candidates = [
        epoch
        for _, detected_sec, epoch in unmatched
        if detected_sec <= last_gt + tolerance_sec
    ]
    trailing_unscored = [
        epoch
        for _, detected_sec, epoch in unmatched
        if detected_sec > last_gt + tolerance_sec
    ]
    return {
        "tolerance_sec": tolerance_sec,
        "comparison": comparison,
        "metrics": {
            "confirmed_gt_hands": len(gt_starts),
            "detected_epochs_in_scored_range": len(detections),
            "matched_starts": len(matched_gt),
            "missed_starts": len(gt_starts) - len(matched_gt),
            "false_extra_start_candidates": len(extra_candidates),
            "trailing_unscored_epochs": len(trailing_unscored),
            "mean_absolute_start_delta_sec": (
                round(sum(absolute_deltas) / len(absolute_deltas), 6)
                if absolute_deltas
                else None
            ),
            "max_absolute_start_delta_sec": (
                round(max(absolute_deltas), 6) if absolute_deltas else None
            ),
        },
        "extra_start_candidates": extra_candidates,
        "trailing_unscored_epochs": trailing_unscored,
    }


def _contains_shadow_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            str(key).startswith("shadow_")
            or str(key) in {"epoch_id", "hand_epoch"}
            or _contains_shadow_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_shadow_key(item) for item in value)
    return False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate shadow HandEpoch boundaries on a real PokerDom video."
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--ground-truth-json", default="")
    parser.add_argument("--out", default="debug/hand_epoch_smoke_01.json")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=DEFAULT_END_SEC)
    parser.add_argument("--step-sec", type=float, default=DEFAULT_STEP_SEC)
    parser.add_argument("--tolerance-sec", type=float, default=DEFAULT_TOLERANCE_SEC)
    parser.add_argument("--source-key", default=DEFAULT_SOURCE_KEY)
    parser.add_argument("--layout-profile", default=DEFAULT_LAYOUT_PROFILE)
    parser.add_argument("--table-slot", type=int, default=0)
    parser.add_argument("--manual-roi-path", default=live_eval.DEFAULT_MANUAL_NICK_ROI_PATH)
    parser.add_argument(
        "--manual-seat-roi-path", default=live_eval.DEFAULT_MANUAL_SEAT_ROI_PATH
    )
    parser.add_argument("--transition-patch", choices=["on", "off"], default="on")
    parser.add_argument(
        "--state-aware-mode",
        choices=["off", "shadow", "gated"],
        default="gated",
        help="State-aware cache mode; shadow keeps all existing heavy reads.",
    )
    parser.add_argument(
        "--work-dir",
        default="",
        help="Optional ASCII directory for temporary extracted frames (system temp by default).",
    )
    parser.add_argument("--keep-keyframes", action="store_true")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    video_path = Path(args.video).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    with cv_compatible_video_path(video_path) as decoder_video_path:
        probe = chunk_eval.probe_video(decoder_video_path)
    probe["video_path"] = str(video_path)
    probe["decoder_ascii_alias_required"] = not str(video_path).isascii()
    fps = float(probe["fps"])
    total_frames = int(probe["total_frames"])
    if not (0.0 <= args.start_sec < args.end_sec <= float(probe["duration_sec"]) + 1e-6):
        raise ValueError("requested range must be inside the video duration")
    if args.tolerance_sec < 0.0:
        raise ValueError("tolerance must be non-negative")

    manual_roi_path, manual_seat_roi_path = live_eval.resolve_manual_paths(
        args.manual_roi_path,
        args.manual_seat_roi_path,
    )
    live_eval.force_runtime(
        manual_roi_path,
        manual_seat_roi_path,
        transition_patch=args.transition_patch == "on",
    )
    os.environ["STATE_AWARE_MODE"] = str(args.state_aware_mode)
    source = create_source_identity_from_file(
        video_path,
        stable_key=args.source_key,
        duration_ms=round(float(probe["duration_sec"]) * 1000.0),
        frame_rate=FrameRate(numerator=int(round(fps * 1000)), denominator=1000),
        frame_size=FrameSize(
            width=int(probe.get("width") or 1920),
            height=int(probe.get("height") or 1080),
        ),
    )
    table = create_table_identity(
        source,
        table_slot=args.table_slot,
        layout_profile=args.layout_profile,
        region_reference=manual_roi_path,
    )

    output_path = Path(args.out).resolve()
    work_parent = output_path.parent
    work_parent.mkdir(parents=True, exist_ok=True)
    temp_parent = Path(args.work_dir).resolve() if args.work_dir else None
    if temp_parent is not None:
        temp_parent.mkdir(parents=True, exist_ok=True)
    temp_dir: Path | None = Path(
        tempfile.mkdtemp(
            prefix="hand_epoch_smoke_",
            dir=str(temp_parent) if temp_parent is not None else None,
        )
    )
    try:
        extraction_started = time.perf_counter()
        with cv_compatible_video_path(video_path) as decoder_video_path:
            ingest = chunk_eval.extract_keyframes_for_chunk(
                video_path=decoder_video_path,
                out_dir=temp_dir,
                fps=fps,
                total_frames=total_frames,
                start_sec=float(args.start_sec),
                end_sec=float(args.end_sec),
                step_sec=float(args.step_sec),
                anchor_start_sec=float(args.start_sec),
            )
        extraction_elapsed = time.perf_counter() - extraction_started
        keyframes = list(ingest.get("keyframes") or [])
        image_paths = [str(row["path"]) for row in keyframes]
        source_frame_indices = [int(row["source_frame_index"]) for row in keyframes]

        pipeline = HandPipeline(
            roi_template_path="roi-template-v2.json",
            debug_mode=False,
            use_ocr_stub=False,
            shadow_hand_tracking=True,
            shadow_source_identity=source,
            shadow_table_identity=table,
        )
        pipeline.frame_parser.ocr_engine.reset_performance_stats()
        pipeline.frame_parser.chat_parser.reset_token_similarity_performance_stats()
        parse_started = time.perf_counter()
        production_result = pipeline.parse_hand(
            image_paths,
            frame_indices=source_frame_indices,
        )
        parse_elapsed = time.perf_counter() - parse_started
        ocr_performance = pipeline.frame_parser.get_ocr_performance_stats()
        state_aware_performance = pipeline.frame_parser.get_state_aware_stats()
        chat_similarity_performance = (
            pipeline.frame_parser.chat_parser.get_token_similarity_performance_stats()
        )
        shadow = dict(pipeline.shadow_hand_epoch_debug or {})
        epochs = summarize_epochs(shadow.get("epochs") or [], fps=fps)
        production_payload = production_result.model_dump(mode="json")
        production_digest = stable_json_sha256(production_payload)
        production_semantic_digest = stable_json_sha256(
            semantic_result_projection(production_payload)
        )
        production_hand_digest = stable_json_sha256(
            semantic_result_projection(production_payload.get("hand"))
        )
        ground_truth = load_ground_truth(
            Path(args.ground_truth_json).resolve() if args.ground_truth_json else None
        )
        comparison = (
            compare_starts(epochs, ground_truth, tolerance_sec=float(args.tolerance_sec))
            if ground_truth is not None
            else None
        )
        total_elapsed = time.perf_counter() - started
        payload = {
            "schema_version": "hand-epoch-smoke.v1",
            "result": "UNASSESSED",
            "video": {
                **probe,
                "requested_range_sec": [float(args.start_sec), float(args.end_sec)],
                "width": int(probe.get("width") or 1920),
                "height": int(probe.get("height") or 1080),
                "decode_backend": "OpenCV VideoCapture",
            },
            "pipeline": {
                "entrypoint": "HandPipeline.parse_hand",
                "frame_extractor": "run_parallel_chunk_live_eval.extract_keyframes_for_chunk",
                "roi_template": "roi-template-v2.json",
                "manual_roi_path": manual_roi_path,
                "manual_seat_roi_path": manual_seat_roi_path,
                "transition_patch": args.transition_patch,
                "state_aware_mode": str(args.state_aware_mode),
                "shadow_hand_tracking": True,
                "sampling_step_sec": float(args.step_sec),
                "sampling_step_frames": ingest.get("step_frames"),
                "absolute_source_frame_identity": True,
            },
            "identity": {
                "source": source.model_dump(mode="json"),
                "table": table.model_dump(mode="json"),
            },
            "production_result": {
                "success": production_result.success,
                "frames_processed": production_result.frames_processed,
                "chat_lines_found": production_result.chat_lines_found,
                "events_extracted": production_result.events_extracted,
                "warnings": production_result.warnings,
                "errors": production_result.errors,
                "sha256": production_digest,
                "semantic_sha256": production_semantic_digest,
                "hand_semantic_sha256": production_hand_digest,
                "contains_shadow_fields": _contains_shadow_key(production_payload),
            },
            "shadow": compact_shadow_payload(shadow, epochs),
            "ground_truth": ground_truth,
            "detected_hand_epochs": epochs,
            "comparison": comparison,
            "performance": {
                "wall_time_sec": round(total_elapsed, 6),
                "frame_extraction_sec": round(extraction_elapsed, 6),
                "pipeline_parse_sec": round(parse_elapsed, 6),
                "video_duration_sec": float(probe["duration_sec"]),
                "requested_range_duration_sec": float(args.end_sec - args.start_sec),
                "real_time_factor": round(total_elapsed / float(args.end_sec - args.start_sec), 6),
                "extracted_sampled_frames": len(keyframes),
                "message_observations": shadow.get("message_observations_in_call", 0),
                "message_occurrences": shadow.get("occurrences_in_call", 0),
                "hand_epochs": len(epochs),
                "ocr_profile": ocr_performance,
                "state_aware_profile": state_aware_performance,
                "chat_similarity_profile": chat_similarity_performance,
            },
        }
        _json_dump(output_path, payload)
        print(json.dumps({
            "artifact": str(output_path),
            "shadow_status": shadow.get("status"),
            "epochs": len(epochs),
            "metrics": (comparison or {}).get("metrics"),
            "wall_time_sec": round(total_elapsed, 3),
        }, ensure_ascii=False, indent=2))
        return payload
    finally:
        if temp_dir is not None:
            if args.keep_keyframes:
                print(f"keyframes kept at: {temp_dir}")
            else:
                shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> int:
    args = build_arg_parser().parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

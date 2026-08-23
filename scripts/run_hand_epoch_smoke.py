#!/usr/bin/env python
"""Run real-video shadow HandEpoch validation through the existing pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import statistics
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.event_core import (
    FrameRate,
    FrameSize,
    SourceIdentity,
    TableIdentity,
    create_source_identity_from_file,
    create_table_identity,
)
from app.models.frame_record import FrameResult
from app.ocr.ocr_engine import OCREngine
from app.pipeline.hand_pipeline import HandPipeline
from app.pipeline.hand_start_snapshot import HandStartSnapshotSettings, SnapshotMode
from app.poker.seat_timeline_evidence import SeatTimelineMode
from app.vision.seat_timeline import SeatTimelineVideoExtractor
from scripts import run_hand_assembly_live_eval as live_eval
from scripts import run_parallel_chunk_live_eval as chunk_eval


DEFAULT_END_SEC = 6 * 60 + 32
DEFAULT_STEP_SEC = 2.0
DEFAULT_TOLERANCE_SEC = 1.0
DEFAULT_SOURCE_KEY = "pokerdom:hand-epoch-smoke:smoke-01"
DEFAULT_LAYOUT_PROFILE = "pokerdom-8max-1920x1080:manual-roi-v1"
NON_SEMANTIC_RESULT_KEYS = frozenset({
    "parsed_at",
    "parse_duration_ms",
    "runtime_timing",
    # Stage 1 attaches this diagnostic-only stream to each hand.  It must not
    # redefine the frozen production semantic hash used by Stage 0.1.
    "authoritative_hand_events_shadow",
    # Seat Timeline diagnostics are additive in SHADOW. APPLY changes the
    # canonical hash through admitted PRIMARY events, not through audit rows.
    "seat_timeline_mode",
    "seat_timeline_candidates",
    "seat_timeline_report",
    "seat_timeline_scope",
})


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class LivePerformanceCheckpoint:
    """Lightweight additive progress/profile writer for long smoke runs."""

    def __init__(self, directory: Path, *, fps: float, total_samples: int, range_start: float, range_duration: float, flush_frames: int) -> None:
        self.directory = directory
        self.fps = float(fps)
        self.total_samples = int(total_samples)
        self.range_start = float(range_start)
        self.range_duration = float(range_duration)
        self.flush_frames = max(1, int(flush_frames))
        self.started = time.perf_counter()
        self.last_flush = self.started
        self.samples: list[dict[str, Any]] = []
        self.decode_samples: list[dict[str, Any]] = []
        self.ocr_rows: list[dict[str, Any]] = []
        self.frame_observations: list[dict[str, Any]] = []
        self.finalize: dict[str, Any] = {}

    @staticmethod
    def _category(entity: Any) -> str:
        text = str(entity or "unknown").lower()
        if "nick" in text or "name" in text:
            return "nick"
        if "stack" in text:
            return "stack"
        if "chat" in text or "action" in text or "message" in text:
            return "chat_action"
        return "other"

    def __call__(self, update: Mapping[str, Any]) -> None:
        now = time.perf_counter()
        if update.get("stage") == "decode":
            self.decode_samples.append({
                "sample_ordinal": int(update.get("sample_ordinal") or 0),
                "source_frame_index": int(update.get("source_frame_index") or 0),
                "source_timestamp_sec": round(float(update.get("source_timestamp_sec") or 0.0), 6),
                "wall_elapsed_sec": round(now - self.started, 6),
            })
        elif update.get("stage") == "frame":
            rows = [dict(row) for row in update.get("ocr_rows") or []]
            self.ocr_rows.extend(rows)
            frame_result = update.get("frame_result")
            if isinstance(frame_result, Mapping):
                self.frame_observations.append({
                    "sample_ordinal": int(update.get("sample_ordinal") or 0),
                    "source_frame_index": int(update.get("source_frame_index") or 0),
                    "source_timestamp_sec": round(int(update.get("source_frame_index") or 0) / self.fps, 6),
                    "frame_result": dict(frame_result),
                })
            counts = Counter(self._category(row.get("entity")) for row in rows)
            times_ms: Counter[str] = Counter()
            for row in rows:
                times_ms[self._category(row.get("entity"))] += float(row.get("elapsed_ms") or 0.0)
            self.samples.append({
                "sample_ordinal": int(update.get("sample_ordinal") or 0),
                "source_frame_index": int(update.get("source_frame_index") or 0),
                "source_timestamp_sec": round(int(update.get("source_frame_index") or 0) / self.fps, 6),
                "processing_sec": round(float(update.get("elapsed_sec") or 0.0), 6),
                "ocr_calls": len(rows),
                "ocr_calls_by_category": dict(counts),
                "ocr_ms_by_category": {key: round(value, 3) for key, value in times_ms.items()},
                "events_extracted_so_far": int(update.get("events_extracted") or 0),
            })
        else:
            self.finalize = dict(update)
            self.ocr_rows.extend(dict(row) for row in update.get("ocr_rows") or [])
        should_flush = (
            update.get("stage") == "finalize"
            or (update.get("stage") == "frame" and len(self.samples) % self.flush_frames == 0)
            or (update.get("stage") == "decode" and len(self.decode_samples) % self.flush_frames == 0)
            or now - self.last_flush >= 30.0
        )
        if should_flush:
            self.flush(now)

    def _ocr_summary(self) -> dict[str, Any]:
        categories: dict[str, dict[str, Any]] = {}
        for row in self.ocr_rows:
            category = self._category(row.get("entity"))
            slot = categories.setdefault(category, {"calls": 0, "logical_ms": 0.0, "backend_calls": 0, "backend_ms": 0.0, "cache_hits": 0, "fallback_calls": 0})
            slot["calls"] += 1
            slot["logical_ms"] += float(row.get("elapsed_ms") or 0.0)
            slot["backend_calls"] += int(row.get("backend_calls") or 0)
            slot["backend_ms"] += float(row.get("backend_ms") or 0.0)
            slot["cache_hits"] += int(bool(row.get("cache_hit")))
            slot["fallback_calls"] += int(row.get("fallback_calls") or 0)
        for slot in categories.values():
            slot["logical_ms"] = round(slot["logical_ms"], 3)
            slot["backend_ms"] = round(slot["backend_ms"], 3)
        return categories

    def flush(self, now: float | None = None) -> None:
        now = now if now is not None else time.perf_counter()
        elapsed = now - self.started
        latest = self.samples[-1] if self.samples else (self.decode_samples[-1] if self.decode_samples else {})
        source_elapsed = max(0.0, float(latest.get("source_timestamp_sec") or 0.0) - self.range_start)
        progress = {
            "status": "complete" if self.finalize else "running",
            "stage": "finalize" if self.finalize else ("frame_parse" if self.samples else "video_decode_extract"),
            "wall_elapsed_sec": round(elapsed, 6),
            "latest_source_frame_index": latest.get("source_frame_index"),
            "latest_source_timestamp_sec": latest.get("source_timestamp_sec"),
            "samples_processed": len(self.samples),
            "samples_decoded": len(self.decode_samples),
            "samples_expected": self.total_samples,
            "samples_percent": round(100.0 * len(self.samples) / self.total_samples, 3) if self.total_samples else 0.0,
            "overall_rtf": round(elapsed / source_elapsed, 6) if source_elapsed > 0 else None,
            "events_reconstructed": latest.get("events_extracted_so_far", 0),
            "completed_hands": self.finalize.get("completed_hands", 0),
            "open_hands": None,
            "timing_counters": {"frame_parser_sec": round(sum(float(row["processing_sec"]) for row in self.samples), 6), **self.finalize},
            "ocr_counters": self._ocr_summary(),
        }
        durations = [float(row["processing_sec"]) for row in self.samples]
        ordered = sorted(durations)
        p95 = ordered[max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95))))] if ordered else 0.0
        sample_buckets = []
        for offset in range(0, len(self.samples), 60):
            rows = self.samples[offset : offset + 60]
            bucket_durations = [float(row["processing_sec"]) for row in rows]
            sample_buckets.append({
                "first_sample": int(rows[0]["sample_ordinal"]),
                "last_sample": int(rows[-1]["sample_ordinal"]),
                "start_source_sec": float(rows[0]["source_timestamp_sec"]),
                "end_source_sec": float(rows[-1]["source_timestamp_sec"]),
                "samples": len(rows),
                "total_sec": round(sum(bucket_durations), 6),
                "average_sec": round(statistics.fmean(bucket_durations), 6),
                "ocr_calls": sum(int(row["ocr_calls"]) for row in rows),
            })
        profile = {
            "wall_elapsed_sec": round(elapsed, 6),
            "samples_processed": len(self.samples),
            "samples_decoded": len(self.decode_samples),
            "frame_parser_sec": progress["timing_counters"]["frame_parser_sec"],
            "sample_time_sec": {
                "average": round(statistics.fmean(durations), 6) if durations else 0.0,
                "median": round(statistics.median(durations), 6) if durations else 0.0,
                "p95": round(p95, 6),
                "maximum": round(max(durations), 6) if durations else 0.0,
            },
            "sample_buckets": sample_buckets,
            "samples": self.samples,
            "finalize": self.finalize,
        }
        _atomic_json_dump(self.directory / "progress.json", progress)
        _atomic_json_dump(self.directory / "performance_profile.json", profile)
        _atomic_json_dump(self.directory / "ocr_counters.json", progress["ocr_counters"])
        _atomic_json_dump(self.directory / "slow_samples.json", sorted(self.samples, key=lambda row: float(row["processing_sec"]), reverse=True)[:10])
        _atomic_json_dump(self.directory / "frame_observations.json", self.frame_observations)
        self.last_flush = now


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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_smoke_header(path: Path) -> dict[str, Any]:
    """Read identity/config preceding the large production payload only."""

    prefix: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith('  "production_result":'):
                break
            prefix.append(line)
        else:
            raise ValueError(f"production_result key not found in source smoke: {path}")
    serialized = "".join(prefix).rstrip()
    if serialized.endswith(","):
        serialized = serialized[:-1]
    return json.loads(serialized + "\n}")


def _iter_json_array(path: Path) -> Iterable[Any]:
    """Incrementally decode a top-level JSON array without loading 600 MB twice."""

    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as stream:
        buffer = ""
        position = 0
        started = False
        complete = False
        while not complete:
            chunk = stream.read(4 * 1024 * 1024)
            if chunk:
                buffer += chunk
            elif position >= len(buffer):
                break
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if not started:
                    if position >= len(buffer):
                        break
                    if buffer[position] != "[":
                        raise ValueError(f"cached observations are not a JSON array: {path}")
                    started = True
                    position += 1
                    continue
                while position < len(buffer) and (
                    buffer[position].isspace() or buffer[position] == ","
                ):
                    position += 1
                if position < len(buffer) and buffer[position] == "]":
                    complete = True
                    position += 1
                    break
                if position >= len(buffer):
                    break
                try:
                    value, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if not chunk:
                        raise
                    break
                yield value
                position = end
            if position > 8 * 1024 * 1024:
                buffer = buffer[position:]
                position = 0
        if not complete:
            raise ValueError(f"cached observations JSON array is truncated: {path}")


def _load_cached_frame_results(path: Path) -> list[FrameResult]:
    rows: list[FrameResult] = []
    previous_ordinal = 0
    previous_frame = -1
    for raw in _iter_json_array(path):
        if not isinstance(raw, Mapping):
            raise ValueError("cached observation row must be an object")
        ordinal_raw = raw.get("sample_ordinal")
        source_frame_raw = raw.get("source_frame_index")
        ordinal = int(ordinal_raw) if ordinal_raw is not None else 0
        source_frame = (
            int(source_frame_raw) if source_frame_raw is not None else -1
        )
        if ordinal != previous_ordinal + 1 or source_frame <= previous_frame:
            raise ValueError(
                "cached observation ordering is not deterministic: "
                f"ordinal={ordinal} frame={source_frame}"
            )
        frame = FrameResult.model_validate(raw.get("frame_result"))
        if int(frame.parser_meta.frame_index) != source_frame:
            raise ValueError(
                "cached source frame identity mismatch: "
                f"row={source_frame} frame_result={frame.parser_meta.frame_index}"
            )
        rows.append(frame)
        previous_ordinal = ordinal
        previous_frame = source_frame
    if not rows:
        raise ValueError(f"cached observations are empty: {path}")
    return rows


def _load_serialized_source_identity(
    raw: Mapping[str, Any],
) -> tuple[SourceIdentity, str | None]:
    """Preserve an older artifact id while validating every payload field."""

    serialized = dict(raw)
    stored_id = str(serialized.pop("source_id", ""))
    current = SourceIdentity.model_validate(serialized)
    if not stored_id:
        return current, None
    if stored_id == current.source_id:
        return current, None
    # `model_construct` bypasses only the cross-version deterministic-id
    # validator.  All other fields above have already passed the current model,
    # including nested frame rate/size and portable keys.
    preserved = SourceIdentity.model_construct(
        **{
            **current.__dict__,
            "source_id": stored_id,
        }
    )
    return preserved, current.source_id


def _git_reproducibility_state() -> dict[str, Any]:
    def capture(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else "UNKNOWN"

    status = capture("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit": capture("rev-parse", "HEAD"),
        "branch": capture("branch", "--show-current"),
        "worktree_dirty": bool(status and status != "UNKNOWN"),
        "worktree_status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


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


def bounded_video_probe(path: Path, *, timeout_sec: float) -> dict[str, Any]:
    """Probe OpenCV in a child process so a broken backend cannot hang the run."""

    probe_code = """
import json
import sys
import cv2

path = sys.argv[1]
cap = cv2.VideoCapture(path)
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {path}")
fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
cap.release()
if fps <= 0.0:
    fps = 25.0
print(json.dumps({
    "video_path": path,
    "fps": fps,
    "total_frames": total_frames,
    "duration_sec": total_frames / fps if total_frames > 0 else 0.0,
    "width": width,
    "height": height,
}))
"""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", probe_code, str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=float(timeout_sec),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"OpenCV video probe timed out after {timeout_sec:g}s: {path}"
        ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "unknown OpenCV error").strip()
        raise RuntimeError(f"OpenCV video probe failed for {path}: {detail}")
    try:
        return dict(json.loads(completed.stdout))
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"OpenCV video probe returned invalid output for {path}") from exc


@contextmanager
def select_video_decoder_path(
    path: Path, *, mode: str = "auto", timeout_sec: float = 10.0
):
    """Select direct path first, retaining the ASCII alias only when required."""

    direct_error: Exception | None = None
    if mode != "compatible-alias":
        try:
            probe = bounded_video_probe(path, timeout_sec=timeout_sec)
            yield path, "direct", probe
            return
        except Exception as exc:
            direct_error = exc
            if mode == "direct":
                raise
    try:
        with cv_compatible_video_path(path) as alias_path:
            probe = bounded_video_probe(alias_path, timeout_sec=timeout_sec)
            yield alias_path, "compatible-alias", probe
    except Exception as alias_error:
        if direct_error is None:
            raise
        raise RuntimeError(
            "OpenCV could not probe the original video path or its compatible "
            f"ASCII alias. Direct error: {direct_error}; alias error: {alias_error}"
        ) from alias_error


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
        "blind_signature_counters": dict(shadow.get("blind_signature_counters") or {}),
        "blind_signature_log": list(shadow.get("blind_signature_log") or []),
        "current_hand_number": shadow.get("current_hand_number"),
        "hand_number_control_occurrences": int(
            shadow.get("hand_number_control_occurrences") or 0
        ),
        "hand_number_transitions": list(shadow.get("hand_number_transitions") or []),
        "hand_number_timeline": list(shadow.get("hand_number_timeline") or []),
        "hand_start_snapshot": dict(shadow.get("hand_start_snapshot") or {}),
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument(
        "--replay-observations",
        help="Cached frame_observations.json; never opens or decodes the video.",
    )
    parser.add_argument(
        "--replay-source-smoke",
        default="",
        help="Original smoke JSON providing immutable source/table identity.",
    )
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
    parser.add_argument("--profile-dir", default="", help="Write live progress and performance checkpoints here.")
    parser.add_argument("--progress-every-frames", type=int, default=20)
    parser.add_argument(
        "--video-path-mode",
        choices=["auto", "compatible-alias", "direct"],
        default="auto",
        help="Path selection: auto probes direct first and falls back to an ASCII alias.",
    )
    parser.add_argument("--video-probe-timeout-sec", type=float, default=10.0)
    parser.add_argument(
        "--api-hard-off",
        action="store_true",
        help="Fail closed unless hand-start snapshot/API mode is explicitly OFF.",
    )
    parser.add_argument(
        "--seat-timeline-mode",
        choices=[mode.value for mode in SeatTimelineMode],
        default=SeatTimelineMode.OFF.value,
        help=(
            "Temporal nick+stack union scanner: OFF is zero-work; SHADOW emits "
            "diagnostics only; APPLY admits only BettingRound SUPPORTED actions."
        ),
    )
    parser.add_argument(
        "--seat-timeline-artifact-dir",
        default="",
        help="Optional output directory for extraction.json and evidence crops.",
    )
    return parser


def _run_cached_replay(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    if SeatTimelineMode.from_value(args.seat_timeline_mode) is not SeatTimelineMode.OFF:
        raise ValueError(
            "cached replay is fail-closed: Seat Timeline SHADOW/APPLY requires "
            "the original source pixels"
        )
    cache_path = Path(args.replay_observations).resolve()
    if not cache_path.is_file():
        raise FileNotFoundError(f"cached observations not found: {cache_path}")
    source_smoke_path = (
        Path(args.replay_source_smoke).resolve()
        if args.replay_source_smoke
        else cache_path.parent.parent / "smoke_03_production.json"
    )
    if not source_smoke_path.is_file():
        raise FileNotFoundError(
            "cached replay requires --replay-source-smoke with original identity: "
            f"{source_smoke_path}"
        )
    header = _load_smoke_header(source_smoke_path)
    identity = dict(header.get("identity") or {})
    raw_source = identity.get("source")
    if not isinstance(raw_source, Mapping):
        raise ValueError("source smoke is missing serialized SourceIdentity")
    source, current_rederived_source_id = _load_serialized_source_identity(
        raw_source
    )
    table = TableIdentity.model_validate(identity.get("table"))
    if source.source_id != table.source_id:
        raise ValueError("cached replay source/table identity mismatch")

    hash_started = time.perf_counter()
    cache_sha256 = _file_sha256(cache_path)
    source_smoke_sha256 = _file_sha256(source_smoke_path)
    hash_elapsed = time.perf_counter() - hash_started
    load_started = time.perf_counter()
    frame_results = _load_cached_frame_results(cache_path)
    load_elapsed = time.perf_counter() - load_started

    pipeline = HandPipeline(
        roi_template_path=str(
            dict(header.get("pipeline") or {}).get("roi_template")
            or "roi-template-v2.json"
        ),
        debug_mode=False,
        use_ocr_stub=False,
        shadow_hand_tracking=True,
        authoritative_hand_epochs=True,
        shadow_source_identity=source,
        shadow_table_identity=table,
        hand_start_snapshot_settings=HandStartSnapshotSettings(
            mode=SnapshotMode.OFF
        ),
        replay_mode=True,
    )
    parse_started = time.perf_counter()
    production_result = pipeline.parse_hand_from_frame_results(frame_results)
    parse_elapsed = time.perf_counter() - parse_started
    snapshot_debug = dict(pipeline.hand_start_snapshot_debug or {})
    api_totals = dict(snapshot_debug.get("api_totals") or {})
    if (
        str(snapshot_debug.get("mode") or "off").lower() != "off"
        or int(api_totals.get("new_api_requests") or 0) != 0
        or int(api_totals.get("provider_calls_this_run") or 0) != 0
    ):
        raise RuntimeError(
            "cached replay API guard tripped: snapshot/provider activity detected"
        )

    fps = float(source.frame_rate.decimal) if source.frame_rate is not None else 20.0
    shadow = dict(pipeline.shadow_hand_epoch_debug or {})
    epochs = summarize_epochs(shadow.get("epochs") or [], fps=fps)
    hand_number_timeline = list(shadow.get("hand_number_timeline") or [])
    distinct_hand_numbers: list[str] = []
    for row in hand_number_timeline:
        number = str(row.get("stable_hand_number") or "").strip()
        if number and (not distinct_hand_numbers or distinct_hand_numbers[-1] != number):
            distinct_hand_numbers.append(number)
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
    source_video = dict(header.get("video") or {})
    source_pipeline = dict(header.get("pipeline") or {})
    payload = {
        "schema_version": "hand-epoch-smoke.v1",
        "result": "UNASSESSED",
        "video": {
            **source_video,
            "video_opened_this_run": False,
            "video_probed_this_run": False,
            "frames_decoded_this_run": 0,
            "pixels_read_this_run": False,
        },
        "pipeline": {
            **source_pipeline,
            "entrypoint": "HandPipeline.parse_hand_from_frame_results",
            "frame_extractor": None,
            "cached_replay": True,
            "ocr_calls_this_run": 0,
            "api_hard_off": True,
            "hand_start_snapshot_mode": "off",
        },
        "identity": {
            "source": source.model_dump(mode="json"),
            "table": table.model_dump(mode="json"),
        },
        "replay": {
            "schema_version": "frame-observation-replay.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_smoke_path": str(source_smoke_path),
            "source_smoke_sha256": source_smoke_sha256,
            "source_identity_fingerprint": source.content_fingerprint,
            "source_identity_validation": (
                "LEGACY_SERIALIZED_ID_PRESERVED"
                if current_rederived_source_id is not None
                else "CURRENT_IDENTITY_CONTRACT_VALID"
            ),
            "current_contract_rederived_source_id": current_rederived_source_id,
            "cache_path": str(cache_path),
            "cache_sha256": cache_sha256,
            "cache_size_bytes": cache_path.stat().st_size,
            "cached_frame_count": len(frame_results),
            "video_io_forbidden": True,
            "decode_forbidden": True,
            "pixel_read_forbidden": True,
            "ocr_forbidden": True,
            "api_forbidden": True,
            "api_calls_this_run": 0,
            "git": _git_reproducibility_state(),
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
            "data": production_payload,
        },
        "shadow": compact_shadow_payload(shadow, epochs),
        "ground_truth": ground_truth,
        "detected_hand_epochs": epochs,
        "hand_number": {
            "distinct_stable_hand_numbers": distinct_hand_numbers,
            "distinct_count": len(distinct_hand_numbers),
            "resulting_hand_epochs": len(epochs),
            "changes": [
                row for row in hand_number_timeline if row.get("boundary_emitted")
            ],
            "timeline": hand_number_timeline,
        },
        "comparison": comparison,
        "performance": {
            "wall_time_sec": round(total_elapsed, 6),
            "source_and_cache_hash_sec": round(hash_elapsed, 6),
            "cache_load_sec": round(load_elapsed, 6),
            "pipeline_parse_sec": round(parse_elapsed, 6),
            "extracted_sampled_frames": len(frame_results),
            "ocr_profile": {"calls": 0, "backend_calls": 0},
            "hand_start_snapshot": {
                "mode": "off",
                "new_api_requests": 0,
                "provider_calls_this_run": 0,
            },
        },
    }
    output_path = Path(args.out).resolve()
    _json_dump(output_path, payload)
    if args.profile_dir:
        profile_dir = Path(args.profile_dir).resolve()
        _atomic_json_dump(profile_dir / "replay_metadata.json", payload["replay"])
        _atomic_json_dump(
            profile_dir / "progress.json",
            {
                "status": "complete",
                "stage": "cached_replay",
                "wall_elapsed_sec": round(total_elapsed, 6),
                "samples_processed": len(frame_results),
                "ocr_calls": 0,
                "api_calls": 0,
            },
        )
    print(json.dumps({
        "artifact": str(output_path),
        "mode": "cached_replay",
        "epochs": len(epochs),
        "frames": len(frame_results),
        "semantic_sha256": production_semantic_digest,
        "api_calls": 0,
        "wall_time_sec": round(total_elapsed, 3),
    }, ensure_ascii=False, indent=2))
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.replay_observations:
        return _run_cached_replay(args)
    started = time.perf_counter()
    seat_timeline_mode = SeatTimelineMode.from_value(args.seat_timeline_mode)
    video_path = Path(args.video).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    startup_progress_path = None
    if args.profile_dir:
        startup_progress_path = Path(args.profile_dir).resolve() / "progress.json"
        _atomic_json_dump(startup_progress_path, {
            "status": "running",
            "stage": "video_probe",
            "wall_elapsed_sec": round(time.perf_counter() - started, 6),
            "samples_processed": 0,
            "samples_decoded": 0,
        })
    probe_started = time.perf_counter()
    decoder_selection = select_video_decoder_path(
        video_path,
        mode=args.video_path_mode,
        timeout_sec=args.video_probe_timeout_sec,
    )
    decoder_video_path, selected_video_path_mode, probe = decoder_selection.__enter__()
    probe_elapsed = time.perf_counter() - probe_started
    if startup_progress_path is not None:
        _atomic_json_dump(startup_progress_path, {
            "status": "running",
            "stage": "source_identity_and_runtime_setup",
            "wall_elapsed_sec": round(time.perf_counter() - started, 6),
            "samples_processed": 0,
            "samples_decoded": 0,
        })
    probe["video_path"] = str(video_path)
    probe["decoder_ascii_alias_required"] = not str(video_path).isascii()
    probe["video_path_mode"] = selected_video_path_mode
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
        expected_samples = max(0, (int(round(float(args.end_sec) * fps)) - int(round(float(args.start_sec) * fps)) + max(1, int(round(float(args.step_sec) * fps))) - 1) // max(1, int(round(float(args.step_sec) * fps))))
        checkpoint = None
        if args.profile_dir:
            checkpoint = LivePerformanceCheckpoint(
                Path(args.profile_dir).resolve(),
                fps=fps,
                total_samples=expected_samples,
                range_start=float(args.start_sec),
                range_duration=float(args.end_sec - args.start_sec),
                flush_frames=int(args.progress_every_frames),
            )
            _atomic_json_dump(Path(args.profile_dir).resolve() / "run_metadata.json", {
                "video": str(video_path),
                "range_sec": [float(args.start_sec), float(args.end_sec)],
                "fps": fps,
                "source_frames": total_frames,
                "expected_sample_frames": expected_samples,
                "step_sec": float(args.step_sec),
                "state_aware_mode": str(args.state_aware_mode),
                "manual_roi_path": manual_roi_path,
                "manual_seat_roi_path": manual_seat_roi_path,
                "video_path_mode": selected_video_path_mode,
            })
            checkpoint.flush()
        extraction_started = time.perf_counter()
        ingest = chunk_eval.extract_keyframes_for_chunk(
            video_path=decoder_video_path,
            out_dir=temp_dir,
            fps=fps,
            total_frames=total_frames,
            start_sec=float(args.start_sec),
            end_sec=float(args.end_sec),
            step_sec=float(args.step_sec),
            anchor_start_sec=float(args.start_sec),
            progress_callback=checkpoint,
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
            authoritative_hand_epochs=True,
            shadow_source_identity=source,
            shadow_table_identity=table,
            hand_start_snapshot_settings=(
                HandStartSnapshotSettings(mode=SnapshotMode.OFF)
                if args.api_hard_off
                else None
            ),
            seat_timeline_mode=seat_timeline_mode,
        )
        seat_timeline_extraction_elapsed = 0.0
        seat_timeline_extraction: dict[str, Any] = {
            "schema_version": "seat-timeline-extraction.v1",
            "mode": seat_timeline_mode.value,
            "status": "OFF_ZERO_WORK",
            "candidates": [],
            "visual_occurrences": [],
            "metrics": {
                "frames_decoded": 0,
                "seat_rois_analyzed": 0,
                "visual_occurrences": 0,
                "voluntary_visual_events": 0,
                "ocr_calls": 0,
                "detection_time_sec": 0.0,
            },
        }
        seat_timeline_artifact_path: Path | None = None
        if seat_timeline_mode is not SeatTimelineMode.OFF:
            seat_artifact_dir = (
                Path(args.seat_timeline_artifact_dir).resolve()
                if args.seat_timeline_artifact_dir
                else output_path.parent / f"{output_path.stem}_seat_timeline"
            )
            seat_artifact_dir.mkdir(parents=True, exist_ok=True)
            seat_timeline_started = time.perf_counter()
            extractor = SeatTimelineVideoExtractor(
                OCREngine(use_stub=False),
                roi_path=manual_roi_path,
                output_dir=seat_artifact_dir,
            )
            seat_timeline_extraction = extractor.extract(
                decoder_video_path,
                start_sec=float(args.start_sec),
                end_sec=float(args.end_sec),
            )
            seat_timeline_extraction_elapsed = (
                time.perf_counter() - seat_timeline_started
            )
            seat_timeline_extraction["mode"] = seat_timeline_mode.value
            seat_timeline_extraction["status"] = "EXTRACTED_FROM_SOURCE_PIXELS"
            seat_timeline_extraction["source"].update(
                {
                    "original_video_path": str(video_path),
                    "original_video_size_bytes": int(video_path.stat().st_size),
                    "original_video_sha256": _file_sha256(video_path),
                    "decoder_video_path": str(Path(decoder_video_path).resolve()),
                    "decoder_path_mode": selected_video_path_mode,
                    "audit_labels_used_as_input": False,
                    "audit_templates_used_as_input": False,
                }
            )
            seat_timeline_artifact_path = seat_artifact_dir / "extraction.json"
            _json_dump(seat_timeline_artifact_path, seat_timeline_extraction)
        pipeline.frame_parser.ocr_engine.reset_performance_stats()
        pipeline.frame_parser.chat_parser.reset_token_similarity_performance_stats()
        parse_started = time.perf_counter()
        production_result = pipeline.parse_hand(
            image_paths,
            frame_indices=source_frame_indices,
            progress_callback=checkpoint,
            seat_timeline_candidates=list(
                seat_timeline_extraction.get("candidates") or []
            ),
        )
        parse_elapsed = time.perf_counter() - parse_started
        ocr_performance = pipeline.frame_parser.get_ocr_performance_stats()
        state_aware_performance = pipeline.frame_parser.get_state_aware_stats()
        chat_similarity_performance = (
            pipeline.frame_parser.chat_parser.get_token_similarity_performance_stats()
        )
        shadow = dict(pipeline.shadow_hand_epoch_debug or {})
        snapshot_debug = dict(shadow.get("hand_start_snapshot") or {})
        snapshot_api_totals = dict(snapshot_debug.get("api_totals") or {})
        api_calls_this_run = int(
            snapshot_api_totals.get("new_api_requests")
            or snapshot_api_totals.get("provider_calls_this_run")
            or 0
        )
        if args.api_hard_off and (
            str(snapshot_debug.get("mode") or "off").lower() != "off"
            or api_calls_this_run != 0
        ):
            raise RuntimeError(
                "API hard-off guard tripped during video smoke"
            )
        epochs = summarize_epochs(shadow.get("epochs") or [], fps=fps)
        hand_number_timeline = list(shadow.get("hand_number_timeline") or [])
        distinct_hand_numbers: list[str] = []
        for row in hand_number_timeline:
            number = str(row.get("stable_hand_number") or "").strip()
            if number and (not distinct_hand_numbers or distinct_hand_numbers[-1] != number):
                distinct_hand_numbers.append(number)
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
                "authoritative_hand_epochs": True,
                "sampling_step_sec": float(args.step_sec),
                "sampling_step_frames": ingest.get("step_frames"),
                "absolute_source_frame_identity": True,
                "api_hard_off": bool(args.api_hard_off),
                "hand_start_snapshot_mode": (
                    "off" if args.api_hard_off else snapshot_debug.get("mode")
                ),
                "api_calls_this_run": api_calls_this_run,
                "seat_timeline_mode": seat_timeline_mode.value,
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
                "data": production_payload,
            },
            "shadow": compact_shadow_payload(shadow, epochs),
            "ground_truth": ground_truth,
            "detected_hand_epochs": epochs,
            "hand_number": {
                "distinct_stable_hand_numbers": distinct_hand_numbers,
                "distinct_count": len(distinct_hand_numbers),
                "resulting_hand_epochs": len(epochs),
                "changes": [
                    row for row in hand_number_timeline if row.get("boundary_emitted")
                ],
                "timeline": hand_number_timeline,
            },
            "seat_timeline": {
                "mode": seat_timeline_mode.value,
                "status": seat_timeline_extraction.get("status"),
                "artifact": (
                    str(seat_timeline_artifact_path)
                    if seat_timeline_artifact_path is not None
                    else None
                ),
                "source": dict(seat_timeline_extraction.get("source") or {}),
                "metrics": dict(seat_timeline_extraction.get("metrics") or {}),
                "candidate_count": len(
                    list(seat_timeline_extraction.get("candidates") or [])
                ),
                "scope": dict(pipeline.seat_timeline_debug.get("scope") or {}),
                "per_hand_reports": [
                    {
                        "hand_id": hand.get("hand_id"),
                        "authoritative_epoch_id": hand.get(
                            "authoritative_epoch_id"
                        ),
                        "report": dict(hand.get("seat_timeline_report") or {}),
                    }
                    for hand in list(
                        (production_payload.get("hand") or {}).get(
                            "assembled_hands"
                        )
                        or []
                    )
                    if hand.get("seat_timeline_report")
                ],
            },
            "comparison": comparison,
            "performance": {
                "wall_time_sec": round(total_elapsed, 6),
                "video_probe_sec": round(probe_elapsed, 6),
                "frame_extraction_sec": round(extraction_elapsed, 6),
                "pipeline_parse_sec": round(parse_elapsed, 6),
                "seat_timeline_extraction_sec": round(
                    seat_timeline_extraction_elapsed, 6
                ),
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
                "hand_start_snapshot": dict(
                    (shadow.get("hand_start_snapshot") or {}).get("stats") or {}
                ),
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
        decoder_selection.__exit__(None, None, None)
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

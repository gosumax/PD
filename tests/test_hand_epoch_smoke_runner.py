from __future__ import annotations

import json
from contextlib import contextmanager
import subprocess

import pytest

import scripts.run_hand_epoch_smoke as runner
from app.models.frame_record import FrameResult
from app.models.hand_record import HandRecord
from app.pipeline.hand_pipeline import HandPipeline
from app.pipeline.hand_start_snapshot import HandStartSnapshotSettings, SnapshotMode

from scripts.run_hand_epoch_smoke import (
    LivePerformanceCheckpoint,
    compact_artifact_payload,
    compare_starts,
    load_ground_truth,
    select_video_decoder_path,
    semantic_result_projection,
    stable_json_sha256,
    summarize_epochs,
)


def _probe(path) -> dict:
    return {"video_path": str(path), "fps": 20.0, "total_frames": 200, "duration_sec": 10.0}


def test_video_path_auto_uses_working_unicode_path_without_alias(monkeypatch, tmp_path) -> None:
    video = tmp_path / "видео.mkv"
    alias_calls = []
    monkeypatch.setattr(runner, "bounded_video_probe", lambda path, **kwargs: _probe(path))

    @contextmanager
    def unexpected_alias(path):
        alias_calls.append(path)
        yield tmp_path / "source.mkv"

    monkeypatch.setattr(runner, "cv_compatible_video_path", unexpected_alias)
    with select_video_decoder_path(video) as (selected, mode, probe):
        assert selected == video
        assert mode == "direct"
        assert probe["fps"] == 20.0
    assert alias_calls == []


def test_video_path_auto_falls_back_to_compatible_alias(monkeypatch, tmp_path) -> None:
    video = tmp_path / "видео.mkv"
    alias = tmp_path / "source.mkv"

    def probe(path, **kwargs):
        if path == video:
            raise RuntimeError("direct failed")
        return _probe(path)

    @contextmanager
    def compatible_alias(path):
        assert path == video
        yield alias

    monkeypatch.setattr(runner, "bounded_video_probe", probe)
    monkeypatch.setattr(runner, "cv_compatible_video_path", compatible_alias)
    with select_video_decoder_path(video) as (selected, mode, result):
        assert selected == alias
        assert mode == "compatible-alias"
        assert result["video_path"] == str(alias)


def test_video_path_auto_fails_clearly_when_both_probes_fail(monkeypatch, tmp_path) -> None:
    video = tmp_path / "видео.mkv"

    @contextmanager
    def compatible_alias(path):
        yield tmp_path / "source.mkv"

    monkeypatch.setattr(runner, "bounded_video_probe", lambda path, **kwargs: (_ for _ in ()).throw(RuntimeError(f"failed {path}")))
    monkeypatch.setattr(runner, "cv_compatible_video_path", compatible_alias)
    with pytest.raises(RuntimeError, match="original video path.*ASCII alias"):
        with select_video_decoder_path(video):
            pass


def test_bounded_probe_converts_subprocess_timeout_to_deterministic_failure(monkeypatch, tmp_path) -> None:
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="timed out after 0.01s"):
        runner.bounded_video_probe(tmp_path / "source.mkv", timeout_sec=0.01)


def test_video_path_auto_preserves_ordinary_ascii_path(monkeypatch, tmp_path) -> None:
    video = tmp_path / "source.mkv"
    monkeypatch.setattr(runner, "bounded_video_probe", lambda path, **kwargs: _probe(path))
    with select_video_decoder_path(video) as (selected, mode, _probe_result):
        assert selected == video
        assert mode == "direct"


def test_live_performance_checkpoint_persists_incremental_profile(tmp_path) -> None:
    checkpoint = LivePerformanceCheckpoint(
        tmp_path,
        fps=20.0,
        total_samples=80,
        range_start=30.0,
        range_duration=40.0,
        flush_frames=1,
    )
    checkpoint({
        "stage": "frame",
        "sample_ordinal": 1,
        "source_frame_index": 610,
        "elapsed_sec": 0.25,
        "events_extracted": 2,
        "ocr_rows": [{
            "entity": "nick:seat1",
            "elapsed_ms": 20.0,
            "backend_calls": 1,
            "backend_ms": 18.0,
            "cache_hit": False,
            "fallback_calls": 0,
        }],
    })

    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    slow = json.loads((tmp_path / "slow_samples.json").read_text(encoding="utf-8"))
    assert progress["samples_processed"] == 1
    assert progress["latest_source_timestamp_sec"] == 30.5
    assert progress["events_reconstructed"] == 2
    assert progress["ocr_counters"]["nick"]["calls"] == 1
    assert progress["overall_rtf"] is not None
    assert slow[0]["ocr_calls_by_category"] == {"nick": 1}


def _epoch(ordinal: int, start_frame: int, *, fps: int = 20) -> dict:
    return {
        "epoch_id": f"hepoch_{ordinal:064x}",
        "sequence_ordinal": ordinal,
        "table_identity": {"table_id": f"tbl_{1:064x}"},
        "start_boundary": {
            "absolute_frame_index": start_frame,
            "partial": False,
        },
        "end_boundary": None,
        "status": "open",
        "confidence": "derived",
        "start_evidence": [{"reason": "forced_bet_cycle"}],
        "end_evidence": [],
        "occurrence_refs": [f"msgocc_{ordinal:064x}"],
        "source_observation_refs": [],
    }


def test_ground_truth_is_loaded_as_separate_postprocessing_input(tmp_path) -> None:
    path = tmp_path / "gt.json"
    path.write_text(
        '{"scored_start":"00:10","confirmed_starts":["00:10","01:01"]}',
        encoding="utf-8",
    )

    assert load_ground_truth(path) == {
        "confirmed_starts_sec": [10.0, 61.0],
        "confirmed_starts": ["00:10.0", "01:01.0"],
        "scored_start_sec": 10.0,
        "notes": [],
    }


def test_matching_is_one_to_one_and_trailing_epochs_are_not_automatic_extras() -> None:
    summarized = summarize_epochs(
        [_epoch(0, 200), _epoch(1, 800), _epoch(2, 1300)],
        fps=20.0,
    )
    gt = {
        "confirmed_starts_sec": [10.0, 40.0],
        "scored_start_sec": 10.0,
    }

    result = compare_starts(summarized, gt, tolerance_sec=1.0)

    assert result["metrics"]["matched_starts"] == 2
    assert result["metrics"]["missed_starts"] == 0
    assert result["metrics"]["false_extra_start_candidates"] == 0
    assert result["metrics"]["trailing_unscored_epochs"] == 1


def test_matching_does_not_reuse_one_detection_for_two_ground_truth_starts() -> None:
    summarized = summarize_epochs([_epoch(0, 200)], fps=20.0)
    gt = {
        "confirmed_starts_sec": [9.5, 10.0],
        "scored_start_sec": 0.0,
    }

    result = compare_starts(summarized, gt, tolerance_sec=1.0)

    assert result["metrics"]["matched_starts"] == 1
    assert result["metrics"]["missed_starts"] == 1


def test_artifact_compaction_preserves_boundary_chain_and_is_idempotent() -> None:
    epoch = summarize_epochs([_epoch(0, 200)], fps=20.0)[0]
    start_ref = "msgocc_" + "a" * 64
    epoch["start_evidence"] = [{"reason": "forced_bet_cycle", "occurrence_refs": [start_ref]}]
    payload = {
        "detected_hand_epochs": [epoch],
        "shadow": {
            "message_observations": 1,
            "message_occurrences": 1,
            "occurrence_diagnostics": [
                {
                    "occurrence_id": start_ref,
                    "event_type": "posts_ante",
                    "status": "replay_candidate",
                    "first_absolute_frame_index": 200,
                    "last_absolute_frame_index": 200,
                    "normalized_text": "A posts ante",
                }
            ],
            "occurrence_membership": [
                {
                    "occurrence_ref": start_ref,
                    "epoch_id": epoch["epoch_id"],
                    "relationship": "direct",
                }
            ],
        },
    }

    compact = compact_artifact_payload(payload)
    second = compact_artifact_payload(compact)

    assert compact == second
    assert compact["shadow"]["occurrence_status_counts"] == {"replay_candidate": 1}
    assert compact["shadow"]["boundary_occurrence_diagnostics"][0]["epoch_ordinal"] == 0


def test_semantic_result_hash_ignores_only_runtime_fields() -> None:
    before = {
        "hand": {
            "events": [{"event_type": "calls", "amount": 100}],
            "frame_refs": ["C:/temp/run_a/key_0001.png"],
            "runtime_timing": {"total_sec": 12.0},
        },
        "parsed_at": "2026-08-11T12:00:00Z",
        "parse_duration_ms": 5000,
    }
    after = {
        "hand": {
            "events": [{"event_type": "calls", "amount": 100}],
            "frame_refs": ["D:/other/run_b/key_0001.png"],
            "runtime_timing": {"total_sec": 2.0},
        },
        "parsed_at": "2026-08-11T12:01:00Z",
        "parse_duration_ms": 1000,
    }

    assert stable_json_sha256(before) != stable_json_sha256(after)
    assert stable_json_sha256(semantic_result_projection(before)) == stable_json_sha256(
        semantic_result_projection(after)
    )


def test_cached_observation_loader_is_streamed_ordered_and_identity_checked(tmp_path) -> None:
    path = tmp_path / "frame_observations.json"
    rows = [
        {
            "sample_ordinal": index + 1,
            "source_frame_index": frame_index,
            "source_timestamp_sec": frame_index / 20.0,
            "frame_result": FrameResult(
                parser_meta={"frame_index": frame_index}
            ).model_dump(mode="json"),
        }
        for index, frame_index in enumerate((0, 30, 50))
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")

    loaded = runner._load_cached_frame_results(path)

    assert [row.parser_meta.frame_index for row in loaded] == [0, 30, 50]


def test_replay_mode_fails_closed_for_api_settings() -> None:
    with pytest.raises(ValueError, match="snapshot mode must be OFF"):
        HandPipeline(
            replay_mode=True,
            hand_start_snapshot_settings=HandStartSnapshotSettings(
                mode=SnapshotMode.PREFER_API
            ),
        )


def test_cached_pipeline_never_calls_frame_parser(monkeypatch) -> None:
    pipeline = HandPipeline(
        replay_mode=True,
        hand_start_snapshot_settings=HandStartSnapshotSettings(mode=SnapshotMode.OFF),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("FrameParser.parse must not run during cached replay")

    monkeypatch.setattr(pipeline.frame_parser, "parse", forbidden)
    monkeypatch.setattr(
        pipeline.aggregator,
        "aggregate_frames",
        lambda frames, **kwargs: HandRecord(frame_refs=["cached"]),
    )
    result = pipeline.parse_hand_from_frame_results(
        [FrameResult(parser_meta={"frame_index": 42})]
    )

    assert result.success
    assert result.frames_processed == 1
    assert result.hand is not None

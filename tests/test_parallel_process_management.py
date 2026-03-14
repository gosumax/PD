from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import scripts.run_parallel_chunk_live_eval as chunk_runner


class _FakePopen:
    registry: list["_FakePopen"] = []
    schedules: Dict[str, Dict[str, Any]] = {}
    _pid_seq = 40000

    def __init__(self, cmd: list[str], cwd: str, stdout: Any, stderr: Any, text: bool, **kwargs: Any) -> None:
        _ = (cwd, stdout, stderr, text, kwargs)
        self.cmd = list(cmd)
        self.pid = int(_FakePopen._pid_seq)
        _FakePopen._pid_seq += 1
        self.terminate_calls = 0
        self._start = time.perf_counter()
        self._terminated = False
        self._terminated_code = -15

        chunk_json = Path(str(cmd[-1]))
        payload = json.loads(chunk_json.read_text(encoding="utf-8"))
        self.chunk_id = str((payload.get("chunk") or {}).get("chunk_id") or "")
        schedule = dict(_FakePopen.schedules.get(self.chunk_id) or {})
        self._finish_after = float(schedule.get("finish_after", 0.02))
        self._exit_code = int(schedule.get("exit_code", 0))
        _FakePopen.registry.append(self)

    def poll(self) -> int | None:
        if self._terminated:
            return int(self._terminated_code)
        if (time.perf_counter() - self._start) >= self._finish_after:
            return int(self._exit_code)
        return None

    def wait(self, timeout: float | None = None) -> int:
        wait_started = time.perf_counter()
        while True:
            code = self.poll()
            if code is not None:
                return int(code)
            if timeout is not None and (time.perf_counter() - wait_started) >= float(timeout):
                raise subprocess.TimeoutExpired(self.cmd, timeout=timeout)
            time.sleep(0.001)

    def terminate(self) -> None:
        self.terminate_calls += 1
        self._terminated = True


def _make_args(tmp_path: Path, video_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        video=str(video_path),
        start_sec=0.0,
        end_sec=10.0,
        step_sec=0.5,
        chunks=2,
        overlap_sec=1.0,
        out_dir=str(tmp_path / "out"),
        manual_roi_path="config/manual_roi_8max_1920x1080.json",
        manual_seat_roi_path="config/manual_roi_8max_1920x1080.json",
        transition_patch="on",
        debug_mode=False,
        chat_debug_early_window=False,
        chat_debug_trace=False,
        dump_chat_block_trace=False,
        baseline_live_eval="",
        baseline_stage_report="",
        expected_hands=None,
        expected_events=None,
    )


def _patch_common(monkeypatch: Any, schedules: Dict[str, Dict[str, Any]]) -> None:
    _FakePopen.registry = []
    _FakePopen.schedules = dict(schedules)
    monkeypatch.setattr(chunk_runner.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(chunk_runner, "_spawn_process_kwargs", lambda: {})
    monkeypatch.setattr(chunk_runner, "probe_video", lambda _path: {"fps": 25.0, "total_frames": 250, "duration_sec": 10.0})

    chunk_a = chunk_runner.ChunkRange(
        chunk_index=1,
        chunk_id="chunk_01",
        base_start_sec=0.0,
        base_end_sec=5.0,
        start_sec=0.0,
        end_sec=6.0,
        overlap_left_sec=0.0,
        overlap_right_sec=1.0,
    )
    chunk_b = chunk_runner.ChunkRange(
        chunk_index=2,
        chunk_id="chunk_02",
        base_start_sec=5.0,
        base_end_sec=10.0,
        start_sec=4.0,
        end_sec=10.0,
        overlap_left_sec=1.0,
        overlap_right_sec=0.0,
    )
    monkeypatch.setattr(chunk_runner, "split_range_with_overlap", lambda **_kwargs: [chunk_a, chunk_b])
    monkeypatch.setattr(chunk_runner, "build_overlap_windows", lambda **_kwargs: [])

    def _fake_maybe_load_json(path: str) -> Dict[str, Any] | None:
        p = Path(path)
        if p.name != "chunk_manifest.json":
            return None
        chunk_id = p.parent.name
        idx = 1 if chunk_id.endswith("01") else 2
        return {
            "chunk": {"chunk_index": idx, "chunk_id": chunk_id},
            "timing": {
                "total_sec": float((_FakePopen.schedules.get(chunk_id) or {}).get("finish_after", 0.01)),
                "stages_sec": {
                    "frame_extraction_sec": 0.01,
                    "parse_keyframes_ocr_chat_sec": 0.01,
                    "table_anchor_extraction_sec": 0.01,
                    "run_hand_inference_layer_sec": 0.01,
                },
            },
            "frames_processed": 5,
            "canonical_events_count": 3,
            "assembled_hands_count": 1,
            "artifacts": {},
        }

    monkeypatch.setattr(chunk_runner, "_maybe_load_json", _fake_maybe_load_json)
    monkeypatch.setattr(
        chunk_runner,
        "merge_chunk_outputs",
        lambda **kwargs: {
            "canonical_path": str(Path(kwargs["run_dir"]) / "merged_canonical.json"),
            "live_eval_path": str(Path(kwargs["run_dir"]) / "merged_live_eval.json"),
            "forensic_path": str(Path(kwargs["run_dir"]) / "merged_forensic.json"),
            "merged_live_eval": {"assembled_hands_count": 2, "canonical_events_count": 6, "primary_hands_count": 2},
            "dedup": {"duplicates_removed_events": 0, "duplicates_removed_frames": 0},
            "merged_canonical": {"canonical_events": []},
            "merged_forensic": {},
        },
    )


def test_run_parent_terminates_pending_workers_on_failure(monkeypatch: Any, tmp_path: Path) -> None:
    _patch_common(
        monkeypatch,
        schedules={
            "chunk_01": {"finish_after": 0.02, "exit_code": 1},
            "chunk_02": {"finish_after": 0.30, "exit_code": 0},
        },
    )

    terminated: list[str] = []

    def _fake_terminate(proc: Any, terminate_timeout_sec: float = 3.0) -> tuple[bool, str]:
        _ = terminate_timeout_sec
        proc.terminate()
        terminated.append(str(getattr(proc, "chunk_id", "")))
        return True, "terminated_test"

    monkeypatch.setattr(chunk_runner, "_terminate_process_tree", _fake_terminate)

    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"fake")
    args = _make_args(tmp_path, video_path)

    with pytest.raises(RuntimeError):
        chunk_runner.run_parent(args)

    assert "chunk_02" in terminated
    assert all(proc.poll() is not None for proc in _FakePopen.registry)


def test_run_parent_wait_loop_uses_real_finish_time_not_sequential_wait(monkeypatch: Any, tmp_path: Path) -> None:
    _patch_common(
        monkeypatch,
        schedules={
            "chunk_01": {"finish_after": 0.16, "exit_code": 0},
            "chunk_02": {"finish_after": 0.01, "exit_code": 0},
        },
    )
    monkeypatch.setattr(chunk_runner, "_terminate_process_tree", lambda proc, terminate_timeout_sec=3.0: (False, "not_used"))

    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"fake")
    args = _make_args(tmp_path, video_path)

    rc = chunk_runner.run_parent(args)
    assert rc == 0

    out_root = Path(args.out_dir)
    run_dirs = sorted([p for p in out_root.iterdir() if p.is_dir()])
    assert run_dirs
    timing_summary = json.loads((run_dirs[-1] / "timing_summary.json").read_text(encoding="utf-8"))
    rows = list(timing_summary.get("chunk_elapsed") or [])
    by_chunk = {str(row.get("chunk_id") or ""): dict(row) for row in rows}

    chunk_fast = float((by_chunk.get("chunk_02") or {}).get("elapsed_sec_wall_clock") or 0.0)
    chunk_slow = float((by_chunk.get("chunk_01") or {}).get("elapsed_sec_wall_clock") or 0.0)
    assert chunk_fast > 0.0
    assert chunk_slow > 0.0
    assert chunk_fast + 0.04 < chunk_slow

from __future__ import annotations

from scripts.run_hand_epoch_smoke import (
    compact_artifact_payload,
    compare_starts,
    load_ground_truth,
    semantic_result_projection,
    stable_json_sha256,
    summarize_epochs,
)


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

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from app.parsers.ante import normalize_chip_amount
from app.parsers.central_ante_pot import (
    CENTRAL_READ_DEFERRED,
    CentralROISemantic,
    StageAwareCentralROIReader,
)
from app.poker.pot_reconciliation import (
    PotEvidenceSource,
    PotReconciliationStatus,
    PotSourceObservation,
    expected_settled_pot_chips,
    reconcile_pot_chips,
)
from app.poker.shadow_validation import ContinuousChipAccountingEngine
from app.pipeline.hand_assembler import HandAssembler


def _signal_crop() -> np.ndarray:
    crop = np.zeros((24, 100, 3), dtype=np.uint8)
    crop[5:19, 12:88] = 255
    return crop


def _obs(value: int | None, confidence: float = 0.9) -> PotSourceObservation:
    return PotSourceObservation.from_values(
        raw_text=(f"{value:,}".replace(",", " ") if value is not None else ""),
        parsed_chips=value,
        confidence=confidence,
    )


def test_initialization_reads_central_roi_as_ante() -> None:
    reader = StageAwareCentralROIReader()
    reading = reader.observe(
        _signal_crop(), frame_index=1, ocr=lambda _crop: ("300", 0.95)
    )
    assert reading.semantic_mode is CentralROISemantic.ANTE
    assert reading.parsed_chips == 300


def test_after_forced_bet_initialization_same_roi_is_pot() -> None:
    reader = StageAwareCentralROIReader()
    phase = reader.update_phase(
        events=[
            {"event_type": "posts_big_blind", "amount": 2_500},
            {"event_type": "calls", "actor": "A", "amount": 2_500},
        ],
        street="preflop",
    )
    reading = reader.observe(
        _signal_crop(),
        frame_index=2,
        checkpoint_due=True,
        ocr=lambda _crop: ("15 000", 0.94),
    )
    assert phase["initialization_complete"] is True
    assert reading.semantic_mode is CentralROISemantic.POT
    assert reading.parsed_chips == 15_000


def test_confirmed_new_hand_resets_semantic_mode_and_clears_old_pot() -> None:
    reader = StageAwareCentralROIReader()
    reader.complete_initialization()
    pot = reader.observe(
        _signal_crop(),
        frame_index=3,
        checkpoint_due=True,
        ocr=lambda _crop: ("31 500", 0.9),
    )
    assert pot.parsed_chips == 31_500

    phase = reader.update_phase(new_hand_boundary=True, street="preflop")
    ante = reader.observe(
        _signal_crop(), frame_index=4, ocr=lambda _crop: ("300", 0.92)
    )
    assert phase["semantic_mode"] == "ANTE"
    assert ante.semantic_mode is CentralROISemantic.ANTE
    assert ante.parsed_chips == 300


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("3 000", 3_000), ("15 000", 15_000), ("125 500", 125_500)],
)
def test_pokerdom_numeric_normalization_is_absolute_integer_chips(
    raw: str, expected: int
) -> None:
    parsed = normalize_chip_amount(raw)
    assert parsed == expected
    assert isinstance(parsed, int)


def test_stage_reader_exposes_no_automatic_bb_conversion() -> None:
    reader = StageAwareCentralROIReader()
    reader.complete_initialization()
    reading = reader.observe(
        _signal_crop(),
        frame_index=5,
        checkpoint_due=True,
        ocr=lambda _crop: ("6", 0.95),
    )
    assert reading.parsed_chips == 6
    assert not hasattr(reading, "parsed_bb")


def test_open_round_without_outstanding_map_still_detects_live_total_mismatch() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=14_000,
        top=_obs(8_000),
        center=_obs(8_000),
        betting_round_closed=False,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.CONTRADICTED.value
    assert result["ledger_overwritten"] is False


def test_closed_round_center_verifies_expected_pot() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=14_000,
        center=_obs(14_000),
        betting_round_closed=True,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["pot_evidence_source"] == PotEvidenceSource.CENTER.value


def test_top_unreadable_center_matching_math_is_accepted_fallback() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=16_000,
        top=_obs(None, 0.0),
        center=_obs(16_000),
        betting_round_closed=True,
    )
    assert result["pot_evidence_source"] == PotEvidenceSource.CENTER.value
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value


def test_center_unreadable_top_matching_math_is_accepted() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=16_000,
        top=_obs(16_000),
        center=_obs(None, 0.0),
        betting_round_closed=True,
    )
    assert result["pot_evidence_source"] == PotEvidenceSource.TOP.value
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value


def test_both_visual_pots_equal_math_is_strongly_supported() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=16_000,
        top=_obs(16_000),
        center=_obs(16_000),
        betting_round_closed=True,
    )
    assert result["pot_evidence_source"] == PotEvidenceSource.BOTH.value
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["pot_top_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["pot_center_status"] == PotReconciliationStatus.SUPPORTED.value


def test_bad_top_is_contradicted_when_center_and_math_agree() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=16_000,
        top=_obs(18_000),
        center=_obs(16_000),
        betting_round_closed=True,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["pot_evidence_source"] == PotEvidenceSource.BOTH.value
    assert result["pot_top_status"] == PotReconciliationStatus.CONTRADICTED.value
    assert result["pot_center_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["visual_source_conflict"] is True


def test_bad_center_is_contradicted_when_top_and_math_agree() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=16_000,
        top=_obs(16_000),
        center=_obs(18_000),
        betting_round_closed=True,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value
    assert result["pot_evidence_source"] == PotEvidenceSource.BOTH.value
    assert result["pot_center_status"] == PotReconciliationStatus.CONTRADICTED.value


def test_visual_consensus_math_conflict_is_preserved_without_ledger_rewrite() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=15_000,
        top=_obs(16_000),
        center=_obs(16_000),
        betting_round_closed=True,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.CONTRADICTED.value
    assert result["difference_chips"] == 1_000
    assert any(row["code"] == "POT_CONTRIBUTION_CONFLICT" for row in result["diagnostics"])
    assert result["ledger_overwritten"] is False
    assert result["invented_actions"] is False


def test_visual_source_disagreement_preserves_both_raw_observations() -> None:
    result = reconcile_pot_chips(
        pot_math_expected_chips=17_000,
        top=_obs(16_000, 0.91),
        center=_obs(18_000, 0.82),
        betting_round_closed=True,
    )
    assert result["pot_reconciliation_status"] == PotReconciliationStatus.CONTRADICTED.value
    assert result["pot_top_observed_chips"] == 16_000
    assert result["pot_center_observed_chips"] == 18_000
    assert result["pot_top_confidence"] == 0.91
    assert result["pot_center_confidence"] == 0.82
    assert any(row["code"] == "POT_LIVE_RELATION_CONTRADICTED" for row in result["diagnostics"])


def test_uncalled_return_is_subtracted_from_settled_pot_in_chips() -> None:
    assert expected_settled_pot_chips(8_000, [3_000, 3_000], [1_000]) == 13_000


def test_unchanged_center_pot_reuses_cache_without_repeated_ocr() -> None:
    reader = StageAwareCentralROIReader()
    reader.complete_initialization()
    calls = 0

    def ocr(_crop: np.ndarray) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return "14 000", 0.9

    first = reader.observe(_signal_crop(), frame_index=10, checkpoint_due=True, ocr=ocr)
    second = reader.observe(_signal_crop().copy(), frame_index=11, checkpoint_due=False, ocr=ocr)
    assert first.parsed_chips == second.parsed_chips == 14_000
    assert second.ocr_performed is False
    assert calls == 1


def test_changed_center_pot_waits_for_event_checkpoint_before_heavy_ocr() -> None:
    reader = StageAwareCentralROIReader()
    reader.complete_initialization()
    calls = 0

    def ocr(_crop: np.ndarray) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return "14 000", 0.9

    deferred = reader.observe(
        _signal_crop(), frame_index=12, checkpoint_due=False, ocr=ocr
    )
    assert deferred.status == CENTRAL_READ_DEFERRED
    assert deferred.ocr_performed is False
    assert calls == 0


def test_change_seen_before_checkpoint_cannot_reuse_stale_cached_pot() -> None:
    reader = StageAwareCentralROIReader(change_threshold=0.001)
    reader.complete_initialization()
    values = iter([("8 000", 0.9), ("14 000", 0.91)])
    calls = 0

    def ocr(_crop: np.ndarray) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return next(values)

    old_crop = _signal_crop()
    new_crop = old_crop.copy()
    new_crop[2:6, 2:20] = 180
    first = reader.observe(old_crop, frame_index=20, checkpoint_due=True, ocr=ocr)
    changed = reader.observe(new_crop, frame_index=21, checkpoint_due=False, ocr=ocr)
    settled = reader.observe(new_crop.copy(), frame_index=22, checkpoint_due=True, ocr=ocr)

    assert first.parsed_chips == 8_000
    assert changed.status == CENTRAL_READ_DEFERRED
    assert settled.parsed_chips == 14_000
    assert settled.ocr_performed is True
    assert calls == 2


def _event(index: int, event_type: str, actor: str | None, amount: int | None) -> dict:
    return {
        "event_type": event_type,
        "actor": actor,
        "amount": amount,
        "street": "preflop",
        "source": {"event_index": index, "source_frame_index": index * 20},
    }


def test_math_engine_exposes_closed_round_dual_pot_reconciliation() -> None:
    events = [
        _event(1, "posts_big_blind", "B", 100),
        _event(2, "calls", "A", 100),
        _event(3, "checks", "B", None),
    ]
    hand = {
        "hand_id": "dual-pot",
        "seat_map": {1: "A", 2: "B"},
        "active_players_at_hand_start": ["A", "B"],
        "starting_stacks": {"A": 1_000, "B": 1_000},
        "hh_like_canonical_order": [
            {"section": "fixture", "event": deepcopy(row)} for row in events
        ],
        "pot_observations": [
            {
                "source_frame_index": 60,
                "street": "preflop",
                "betting_round_closed": True,
                "pot_top_raw_text": "200",
                "pot_top_observed_chips": 200,
                "pot_top_confidence": 0.9,
                "pot_center_raw_text": "200",
                "pot_center_observed_chips": 200,
                "pot_center_confidence": 0.92,
            }
        ],
        "lifecycle": {"hand_closed": False},
    }
    report = ContinuousChipAccountingEngine().analyze_hand(hand, completed=False)
    row = report["pot_reconciliations"][0]
    assert row["pot_math_expected_chips"] == 200
    assert row["pot_reconciliation_status"] == PotReconciliationStatus.SUPPORTED.value
    assert row["pot_evidence_source"] == PotEvidenceSource.BOTH.value
    assert report["accounting"]["net_pot"] == 200


def test_hand_assembly_keeps_pot_checkpoint_from_frame_without_chat_event() -> None:
    checkpoint = {
        "merge_frame_pos": 1,
        "source_frame_index": 40,
        "street": "flop",
        "pot_observation_street": "preflop",
        "pot_observation_round_closed": True,
        "pot_top_raw_text": "14 000",
        "pot_top_observed_chips": 14_000,
        "pot_top_confidence": 0.9,
        "pot_center_raw_text": "14 000",
        "pot_center_observed_chips": 14_000,
        "pot_center_confidence": 0.92,
        "central_roi_semantic_mode": "POT",
        "central_roi_ocr_performed": True,
        "issues": [],
    }
    hand = {
        "table_anchor_signals": {},
        "active_players_at_hand_start": ["A", "B"],
        "_internal": {
            "all_events": [{"source": {"merge_frame_pos": 0}}],
            "table_anchor_by_merge_pos": {
                0: {"merge_frame_pos": 0, "source_frame_index": 0, "issues": []},
                1: checkpoint,
            },
            "table_anchor_config": {},
            "anchor_window_start_merge_pos": 0,
            "anchor_window_end_merge_pos_exclusive": 2,
            "seat_map": {1: "A", 2: "B"},
            "player_to_seat": {"A": 1, "B": 2},
        },
    }

    HandAssembler()._finalize_table_anchor_signals(hand)

    assert hand["table_anchor_signals"]["sampled_merge_frame_positions"] == [0]
    assert hand["pot_observations"] == [
        {
            "source_frame_index": 40,
            "merge_frame_pos": 1,
            "street": "preflop",
            "betting_round_closed": True,
            "pot_top_raw_text": "14 000",
            "pot_top_observed_chips": 14_000,
            "pot_top_confidence": 0.9,
            "pot_center_raw_text": "14 000",
            "pot_center_observed_chips": 14_000,
            "pot_center_confidence": 0.92,
            "central_roi_semantic_mode": "POT",
            "central_roi_ocr_performed": True,
            "unit": "chips",
        }
    ]

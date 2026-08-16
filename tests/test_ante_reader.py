from __future__ import annotations

import numpy as np

from app.parsers.ante import (
    ANTE_ABSENT,
    ANTE_UNAVAILABLE,
    ANTE_UNREADABLE,
    ANTE_VISIBLE,
    AnteReader,
    normalize_ante_amount,
)
from app.roi.manual_table_roi import (
    OPTIONAL_GLOBAL_FIELDS,
    extract_global_rois,
    load_manual_table_roi,
    save_manual_table_roi,
)


def _signal_crop() -> np.ndarray:
    crop = np.zeros((20, 80, 3), dtype=np.uint8)
    crop[4:16, 12:68] = 255
    return crop


def test_roi_unavailable_is_explicit_and_does_not_call_ocr() -> None:
    calls = []
    result = AnteReader().observe(None, frame_index=17, ocr=lambda image: calls.append(image))
    assert result.status == ANTE_UNAVAILABLE
    assert result.visible is None and result.amount is None
    assert calls == []


def test_ante_absent_never_fabricates_amount() -> None:
    calls = []
    result = AnteReader().observe(
        np.full((20, 80, 3), 25, dtype=np.uint8),
        frame_index=18,
        ocr=lambda image: calls.append(image),
    )
    assert result.status == ANTE_ABSENT
    assert result.visible is False and result.amount is None
    assert calls == []


def test_readable_ante_preserves_exact_amount_and_provenance() -> None:
    result = AnteReader().observe(
        _signal_crop(), frame_index=120, timestamp_sec=6.0, ocr=lambda _image: ("35", 0.93)
    )
    assert result.status == ANTE_VISIBLE
    assert result.visible is True and result.amount == 35
    assert result.confidence == 0.93
    assert (result.frame_index, result.timestamp_sec) == (120, 6.0)


def test_noisy_or_ambiguous_ante_is_unreadable_instead_of_guessed() -> None:
    result = AnteReader().observe(
        _signal_crop(), frame_index=19, ocr=lambda _image: ("35 50", 0.99)
    )
    assert result.status == ANTE_UNREADABLE
    assert result.visible is None and result.amount is None
    assert normalize_ante_amount("1 000") == 1000
    assert normalize_ante_amount("35 50") is None


def test_unchanged_ante_reuses_local_result_without_another_ocr_call() -> None:
    calls = 0

    def ocr(_image):
        nonlocal calls
        calls += 1
        return "50", 0.9

    reader = AnteReader()
    first = reader.observe(_signal_crop(), frame_index=1, ocr=ocr)
    second = reader.observe(_signal_crop().copy(), frame_index=2, ocr=ocr)
    assert first.amount == second.amount == 50
    assert second.ocr_performed is False
    assert calls == 1


def test_unified_config_registers_ante_without_coordinates(tmp_path) -> None:
    path = tmp_path / "manual.json"
    save_manual_table_roi(path, seats={}, chat={}, global_rois={"ante": None})
    payload = path.read_text(encoding="utf-8")
    loaded = load_manual_table_roi(path)
    assert "ante" in OPTIONAL_GLOBAL_FIELDS
    assert '"ante": null' in payload
    assert extract_global_rois(loaded).get("ante") is None


def test_ante_observation_has_no_hand_epoch_boundary_field() -> None:
    result = AnteReader().observe(
        _signal_crop(), frame_index=20, ocr=lambda _image: ("35", 0.95)
    )
    assert result.status == ANTE_VISIBLE
    assert not hasattr(result, "boundary_emitted")


def test_reader_module_has_no_api_surface() -> None:
    import app.parsers.ante as ante

    assert not any("api" in name.lower() for name in vars(ante))

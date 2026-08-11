from __future__ import annotations

import numpy as np

from app.ocr.ocr_engine import OCREngine, OCRResult


def _instrumented_engine(monkeypatch, *, cache_enabled: bool) -> tuple[OCREngine, list[str]]:
    monkeypatch.setenv("ENABLE_OCR_PERF_PROFILE", "1")
    monkeypatch.setenv("ENABLE_EXACT_OCR_CACHE", "1" if cache_enabled else "0")
    OCREngine.reset_performance_stats()
    engine = OCREngine(use_stub=False)
    calls: list[str] = []

    def fake_read(_image: np.ndarray, mode: str = "default") -> OCRResult:
        calls.append(mode)
        engine._profile_backend_calls_current += 1
        engine._profile_backend_ms_current += 10.0
        return OCRResult(text=f"value:{mode}", confidence=0.9, raw_text=f"value:{mode}")

    engine._tesseract_available = True
    monkeypatch.setattr(engine, "_tesseract_read", fake_read)
    return engine, calls


def test_exact_ocr_cache_reuses_only_byte_identical_crop_and_mode(monkeypatch) -> None:
    engine, calls = _instrumented_engine(monkeypatch, cache_enabled=True)
    crop = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)

    engine.set_profile_context(entity="stack", frame_index=10)
    first = engine.read_text(crop, mode="numeric")
    engine.set_profile_context(entity="stack", frame_index=20)
    second = engine.read_text(crop.copy(), mode="numeric")
    engine.set_profile_context(entity="stack", frame_index=30)
    third = engine.read_text(crop, mode="text")

    assert first == second
    assert third.text == "value:text"
    assert calls == ["numeric", "text"]
    stats = engine.get_performance_stats()
    assert stats["logical_ocr"]["count"] == 3
    assert stats["backend_calls"] == 2
    assert stats["cache_hits"] == 1
    assert stats["cache_misses"] == 2
    assert stats["exact_repeat_calls"] == 1
    assert stats["sampled_frames"] == 3
    assert stats["by_entity"]["stack"]["count"] == 3


def test_ocr_profile_reports_exact_repeats_without_enabling_cache(monkeypatch) -> None:
    engine, calls = _instrumented_engine(monkeypatch, cache_enabled=False)
    crop = np.zeros((5, 7), dtype=np.uint8)

    engine.set_profile_context(entity="paid_places", frame_index=1)
    engine.read_text(crop, mode="numeric")
    engine.set_profile_context(entity="paid_places", frame_index=2)
    engine.read_text(crop.copy(), mode="numeric")

    assert calls == ["numeric", "numeric"]
    stats = engine.get_performance_stats()
    assert stats["cache_enabled"] is False
    assert stats["cache_hits"] == 0
    assert stats["cache_misses"] == 2
    assert stats["exact_repeat_calls"] == 1
    assert stats["backend_calls"] == 2


def test_exact_ocr_cache_does_not_reuse_backend_error(monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_OCR_PERF_PROFILE", "1")
    monkeypatch.setenv("ENABLE_EXACT_OCR_CACHE", "1")
    OCREngine.reset_performance_stats()
    engine = OCREngine(use_stub=False)
    calls = 0

    def failing_read(_image: np.ndarray, mode: str = "default") -> OCRResult:
        nonlocal calls
        calls += 1
        return OCRResult(text="", confidence=0.0, raw_text="backend failed")

    engine._tesseract_available = True
    monkeypatch.setattr(engine, "_tesseract_read", failing_read)
    crop = np.zeros((4, 4), dtype=np.uint8)

    engine.read_text(crop, mode="numeric")
    engine.read_text(crop.copy(), mode="numeric")

    assert calls == 2
    assert engine.get_performance_stats()["cache_hits"] == 0

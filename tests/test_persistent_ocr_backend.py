from __future__ import annotations

import ctypes
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import pytest

import app.ocr.ocr_engine as ocr_engine_module
from app.ocr.ocr_engine import OCREngine
from app.ocr.persistent_tesseract import (
    PersistentTesseractBackend,
    PersistentTesseractError,
    TSV_HEADER,
    _parse_config,
    _tsv_to_dict,
)


TSV_BODY = (
    "1\t1\t0\t0\t0\t0\t0\t0\t20\t10\t-1\t\n"
    "5\t1\t1\t1\t1\t1\t1\t2\t10\t5\t96.5\tvalue\n"
)


@pytest.fixture(autouse=True)
def _reset_process_config_variables():
    PersistentTesseractBackend._process_config_variables.clear()
    yield
    PersistentTesseractBackend._process_config_variables.clear()


class _FakeNativeLibrary:
    def __init__(self, *, recognize_delay: float = 0.0) -> None:
        self.variable_calls: list[tuple[bytes, bytes]] = []
        self.psm_calls: list[int] = []
        self.adaptive_clears = 0
        self.image_clears = 0
        self.recognize_delay = recognize_delay
        self.active_recognitions = 0
        self.max_active_recognitions = 0
        self._buffers: list[ctypes.Array] = []
        self._guard = threading.Lock()

    def TessBaseAPISetVariable(self, _handle, name: bytes, value: bytes) -> bool:
        self.variable_calls.append((name, value))
        return True

    def TessBaseAPISetPageSegMode(self, _handle, psm: int) -> None:
        self.psm_calls.append(psm)

    def TessBaseAPIClearAdaptiveClassifier(self, _handle) -> None:
        self.adaptive_clears += 1

    def TessBaseAPISetImage(self, *_args) -> None:
        return None

    def TessBaseAPIRecognize(self, *_args) -> int:
        with self._guard:
            self.active_recognitions += 1
            self.max_active_recognitions = max(
                self.max_active_recognitions, self.active_recognitions
            )
        try:
            if self.recognize_delay:
                time.sleep(self.recognize_delay)
            return 0
        finally:
            with self._guard:
                self.active_recognitions -= 1

    def TessBaseAPIGetTsvText(self, *_args) -> int:
        buffer = ctypes.create_string_buffer(TSV_BODY.encode("utf-8"))
        self._buffers.append(buffer)
        return ctypes.addressof(buffer)

    def TessDeleteText(self, _pointer) -> None:
        return None

    def TessBaseAPIClear(self, _handle) -> None:
        self.image_clears += 1


def _fake_native_backend(lib: _FakeNativeLibrary) -> PersistentTesseractBackend:
    backend = object.__new__(PersistentTesseractBackend)
    backend._lib = lib
    backend._pid = os.getpid()
    backend._handles = {"eng": 101}
    backend._variables = {"eng": set()}
    backend._unavailable_languages = {}
    backend._closed = False
    backend.initialization_count = 1
    backend.initialization_attempt_count = 1
    return backend


def test_tsv_conversion_matches_pytesseract_dict_rules() -> None:
    assert _tsv_to_dict(TSV_HEADER + TSV_BODY) == {
        "level": [1, 5],
        "page_num": [1, 1],
        "block_num": [0, 1],
        "par_num": [0, 1],
        "line_num": [0, 1],
        "word_num": [0, 1],
        "left": [0, 1],
        "top": [0, 2],
        "width": [20, 10],
        "height": [10, 5],
        "conf": [-1, 96],
        "text": ["", "value"],
    }


def test_config_parser_supports_current_psm_and_whitelist_routes() -> None:
    assert _parse_config(
        "--psm 7 -c tessedit_char_whitelist=0123456789.,"
    ) == (7, {"tessedit_char_whitelist": "0123456789.,"})
    assert _parse_config("--psm=6") == (6, {})
    with pytest.raises(PersistentTesseractError, match="unsupported"):
        _parse_config("--oem 1")


def test_native_backend_reuses_handle_and_resets_call_configuration() -> None:
    lib = _FakeNativeLibrary()
    backend = _fake_native_backend(lib)
    image = np.zeros((10, 20), dtype=np.uint8)

    first = backend.image_to_data(
        image,
        config="--psm 7 -c tessedit_char_whitelist=0123456789",
        lang="eng",
    )
    second = backend.image_to_data(
        image,
        config="--psm 8 -c tessedit_char_whitelist=ABCxyz",
        lang="eng",
    )
    third = backend.image_to_data(image, config="--psm 6", lang="eng")

    assert first == second == third
    assert backend._handles == {"eng": 101}
    assert backend.initialization_count == 1
    assert lib.psm_calls == [7, 8, 6]
    assert lib.variable_calls == [
        (b"tessedit_char_whitelist", b"0123456789"),
        (b"tessedit_char_whitelist", b"ABCxyz"),
        (b"tessedit_char_whitelist", b""),
    ]
    assert lib.adaptive_clears == 3
    assert lib.image_clears == 3


def test_native_backend_resets_config_left_by_another_engine() -> None:
    first_lib = _FakeNativeLibrary()
    second_lib = _FakeNativeLibrary()
    first = _fake_native_backend(first_lib)
    second = _fake_native_backend(second_lib)
    image = np.zeros((10, 20), dtype=np.uint8)

    first.image_to_data(
        image,
        config="--psm 7 -c tessedit_char_whitelist=0123456789",
        lang="eng",
    )
    second.image_to_data(image, config="--psm 6", lang="eng")

    assert second_lib.variable_calls == [(b"tessedit_char_whitelist", b"")]


def test_native_backend_serializes_threads_with_process_wide_lock() -> None:
    lib = _FakeNativeLibrary(recognize_delay=0.02)
    backend = _fake_native_backend(lib)
    image = np.zeros((10, 20), dtype=np.uint8)
    errors: list[Exception] = []

    def run() -> None:
        try:
            backend.image_to_data(image, config="--psm 6", lang="eng")
        except Exception as exc:  # pragma: no cover - assertion reports detail
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert lib.max_active_recognitions == 1


def test_native_backend_discards_inherited_handles_after_pid_change(monkeypatch) -> None:
    lib = _FakeNativeLibrary()
    backend = _fake_native_backend(lib)
    created: list[str] = []

    def create(language: str) -> int:
        created.append(language)
        backend._handles[language] = 202
        backend._variables[language] = set()
        return 202

    monkeypatch.setattr(ocr_engine_module.os, "getpid", lambda: backend._pid + 1)
    monkeypatch.setattr(backend, "_create_handle", create)
    backend.image_to_data(np.zeros((10, 20), dtype=np.uint8), config="--psm 6")

    assert created == ["eng"]
    assert backend._handles == {"eng": 202}


class _FakePersistentBackend:
    def __init__(self, _path: str, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.initialization_count = 0
        self.closed = False

    def image_to_data(self, _image, **_kwargs):
        self.calls += 1
        if self.fail:
            raise PersistentTesseractError("native failure")
        if self.initialization_count == 0:
            self.initialization_count = 1
        return {
            "text": ["value"],
            "conf": [90],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
            "left": [0],
            "top": [0],
            "width": [10],
            "height": [5],
        }

    def close(self) -> None:
        self.closed = True


def test_persistent_backend_is_the_production_default(monkeypatch) -> None:
    instances: list[_FakePersistentBackend] = []

    def factory(path: str) -> _FakePersistentBackend:
        instance = _FakePersistentBackend(path)
        instances.append(instance)
        return instance

    monkeypatch.delenv("OCR_BACKEND", raising=False)
    monkeypatch.setattr(ocr_engine_module, "PersistentTesseractBackend", factory)
    engine = OCREngine()

    assert engine._backend_requested == "persistent"
    assert engine._persistent_backend is instances[0]


def test_ocr_engine_persistent_cache_and_instrumentation(monkeypatch) -> None:
    instances: list[_FakePersistentBackend] = []

    def factory(path: str) -> _FakePersistentBackend:
        instance = _FakePersistentBackend(path)
        instances.append(instance)
        return instance

    monkeypatch.setenv("OCR_BACKEND", "persistent")
    monkeypatch.setenv("ENABLE_EXACT_OCR_CACHE", "1")
    monkeypatch.setenv("ENABLE_OCR_PERF_PROFILE", "1")
    monkeypatch.setattr(ocr_engine_module, "PersistentTesseractBackend", factory)
    OCREngine.reset_performance_stats()
    engine = OCREngine()
    crop = np.zeros((20, 40), dtype=np.uint8)

    first = engine.read_text(crop, mode="default")
    second = engine.read_text(crop.copy(), mode="default")
    stats = engine.get_performance_stats()

    assert first == second
    assert instances[0].calls == 1
    assert stats["backend_requested"] == "persistent"
    assert stats["backend_calls"] == 1
    assert stats["backend_process_launches"] == 0
    assert stats["persistent_engine_initializations"] == 1
    assert stats["cache_hits"] == 1
    engine.close()
    assert instances[0].closed is True


def test_persistent_failure_falls_back_and_is_not_cached(monkeypatch) -> None:
    instances: list[_FakePersistentBackend] = []

    def factory(path: str) -> _FakePersistentBackend:
        instance = _FakePersistentBackend(path, fail=True)
        instances.append(instance)
        return instance

    subprocess_calls = 0

    def fail_subprocess(*_args, **_kwargs):
        nonlocal subprocess_calls
        subprocess_calls += 1
        raise RuntimeError("subprocess failure")

    monkeypatch.setenv("OCR_BACKEND", "persistent")
    monkeypatch.setenv("OCR_PERSISTENT_FALLBACK", "1")
    monkeypatch.setenv("ENABLE_EXACT_OCR_CACHE", "1")
    monkeypatch.setenv("ENABLE_OCR_PERF_PROFILE", "1")
    monkeypatch.setattr(ocr_engine_module, "PersistentTesseractBackend", factory)
    OCREngine.reset_performance_stats()
    engine = OCREngine()
    monkeypatch.setattr(engine._pytesseract, "image_to_data", fail_subprocess)
    crop = np.zeros((20, 40), dtype=np.uint8)

    first = engine.read_text(crop, mode="default")
    second = engine.read_text(crop.copy(), mode="default")
    stats = engine.get_performance_stats()

    assert first.text == second.text == ""
    assert first.raw_text == second.raw_text == "subprocess failure"
    assert instances[0].calls == 2
    assert subprocess_calls == 2
    assert stats["backend_calls"] == 4
    assert stats["backend_process_launches"] == 2
    assert stats["fallback_backend_calls"] == 2
    assert stats["cache_hits"] == 0


@pytest.mark.skipif(
    not Path(ocr_engine_module.DEFAULT_TESSERACT_PATH).is_file(),
    reason="local Tesseract installation is required for backend parity",
)
def test_real_native_backend_matches_subprocess_and_is_deterministic(monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_EXACT_OCR_CACHE", "0")
    image = np.zeros((80, 400), dtype=np.uint8)
    cv2.putText(
        image,
        "Player_1 987.65",
        (5, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        255,
        2,
        cv2.LINE_AA,
    )

    monkeypatch.setenv("OCR_BACKEND", "subprocess")
    subprocess_engine = OCREngine()
    expected = {
        mode: subprocess_engine.read_text(image, mode=mode)
        for mode in ("numeric", "default", "text")
    }
    monkeypatch.setenv("OCR_BACKEND", "persistent")
    persistent_engine = OCREngine()
    first = {
        mode: persistent_engine.read_text(image, mode=mode)
        for mode in ("numeric", "default", "text")
    }
    second = {
        mode: persistent_engine.read_text(image, mode=mode)
        for mode in ("numeric", "default", "text")
    }

    assert first == expected
    assert second == expected
    assert persistent_engine._persistent_backend is not None
    assert persistent_engine._persistent_backend.initialization_count == 1

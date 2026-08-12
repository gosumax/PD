"""Persistent in-process access to Tesseract's native C API.

The public parser still consumes the same dictionary shape produced by
``pytesseract.image_to_data``.  This adapter keeps language data loaded and
uses Tesseract's own TSV renderer so changing the execution mechanism does not
change downstream OCR interpretation.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
import shlex
import threading
from typing import Any

import numpy as np


TSV_HEADER = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
    "left\ttop\twidth\theight\tconf\ttext\n"
)


class PersistentTesseractError(RuntimeError):
    """Raised when the reusable native backend cannot service a call."""


def _tsv_to_dict(tsv: str) -> dict[str, list[Any]]:
    """Match pytesseract 0.3.x's Output.DICT TSV conversion."""

    rows = [row.split("\t") for row in tsv.strip().split("\n")]
    if len(rows) < 2:
        return {}
    header = rows.pop(0)
    length = len(header)
    if len(rows[-1]) < length:
        rows[-1].append("")
    result: dict[str, list[Any]] = {}
    string_column = length - 1
    for index, name in enumerate(header):
        values: list[Any] = []
        for row in rows:
            if len(row) <= index:
                continue
            value: Any = row[index]
            if index != string_column:
                try:
                    value = int(float(value))
                except ValueError:
                    pass
            values.append(value)
        result[name] = values
    return result


def _parse_config(config: str) -> tuple[int, dict[str, str]]:
    """Translate the command-line subset used by OCREngine to C API calls."""

    tokens = shlex.split(str(config or "").strip(), posix=os.name != "nt")
    psm = 3  # Tesseract CLI default.
    variables: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--psm":
            index += 1
            if index >= len(tokens):
                raise PersistentTesseractError("--psm requires a value")
            psm = int(tokens[index])
        elif token.startswith("--psm="):
            psm = int(token.split("=", 1)[1])
        elif token == "-c":
            index += 1
            if index >= len(tokens):
                raise PersistentTesseractError("-c requires name=value")
            assignment = tokens[index]
            if "=" not in assignment:
                raise PersistentTesseractError(f"unsupported Tesseract variable: {assignment!r}")
            name, value = assignment.split("=", 1)
            variables[name] = value
        elif token.startswith("-c") and "=" in token[2:]:
            name, value = token[2:].split("=", 1)
            variables[name] = value
        else:
            raise PersistentTesseractError(f"unsupported Tesseract config token: {token!r}")
        index += 1
    return psm, variables


class PersistentTesseractBackend:
    """One reusable TessBaseAPI handle per language, owned by one OCREngine.

    Tesseract documents a small set of parameters as process-global.  A
    process-wide lock therefore protects configuration and recognition across
    all adapter instances.  Parallel chunk workers run in separate processes
    and receive independent handles.
    """

    _process_lock = threading.RLock()
    _process_config_variables: set[str] = set()

    def __init__(self, tesseract_exe: str | os.PathLike[str]):
        self._tesseract_exe = Path(tesseract_exe).resolve()
        self._library_path = self._find_library(self._tesseract_exe)
        self._tessdata_path = self._find_tessdata(self._tesseract_exe)
        try:
            self._lib = ctypes.CDLL(str(self._library_path))
        except OSError as exc:
            raise PersistentTesseractError(
                f"cannot load Tesseract library {self._library_path}: {exc}"
            ) from exc
        self._configure_api()
        self._pid = os.getpid()
        self._handles: dict[str, int] = {}
        self._variables: dict[str, set[str]] = {}
        self._unavailable_languages: dict[str, str] = {}
        self._closed = False
        self.initialization_count = 0
        self.initialization_attempt_count = 0

    @staticmethod
    def _find_library(tesseract_exe: Path) -> Path:
        root = tesseract_exe.parent
        candidates = sorted(root.glob("libtesseract-*.dll"), reverse=True)
        candidates.extend([root / "libtesseract.dll"])
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        discovered = ctypes.util.find_library("tesseract")
        if discovered:
            return Path(discovered)
        raise PersistentTesseractError(
            f"native Tesseract library was not found beside {tesseract_exe}"
        )

    @staticmethod
    def _find_tessdata(tesseract_exe: Path) -> Path:
        sibling = tesseract_exe.parent / "tessdata"
        if sibling.is_dir():
            return sibling.resolve()
        configured = os.getenv("TESSDATA_PREFIX", "").strip()
        if configured:
            configured_path = Path(configured).resolve()
            nested = configured_path / "tessdata"
            if nested.is_dir():
                return nested
            if configured_path.is_dir():
                return configured_path
        raise PersistentTesseractError(
            f"tessdata directory was not found beside {tesseract_exe}"
        )

    def _configure_api(self) -> None:
        lib = self._lib
        required = (
            "TessBaseAPICreate",
            "TessBaseAPIInit3",
            "TessBaseAPISetPageSegMode",
            "TessBaseAPISetVariable",
            "TessBaseAPIClearAdaptiveClassifier",
            "TessBaseAPISetImage",
            "TessBaseAPIRecognize",
            "TessBaseAPIGetTsvText",
            "TessBaseAPIClear",
            "TessBaseAPIEnd",
            "TessBaseAPIDelete",
            "TessDeleteText",
        )
        missing = [name for name in required if not hasattr(lib, name)]
        if missing:
            raise PersistentTesseractError(
                f"Tesseract C API is missing exports: {', '.join(missing)}"
            )

        lib.TessBaseAPICreate.argtypes = []
        lib.TessBaseAPICreate.restype = ctypes.c_void_p
        lib.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.TessBaseAPIInit3.restype = ctypes.c_int
        lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPISetVariable.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.TessBaseAPISetVariable.restype = ctypes.c_bool
        lib.TessBaseAPIClearAdaptiveClassifier.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPISetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.TessBaseAPIRecognize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.TessBaseAPIRecognize.restype = ctypes.c_int
        lib.TessBaseAPIGetTsvText.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPIGetTsvText.restype = ctypes.c_void_p
        lib.TessBaseAPIClear.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPIEnd.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
        lib.TessDeleteText.argtypes = [ctypes.c_void_p]

    def _ensure_process_owner(self) -> None:
        current_pid = os.getpid()
        if current_pid == self._pid:
            return
        # Never use or destroy a native pointer inherited across fork.  The
        # child lazily initializes its own handles instead.
        self._handles = {}
        self._variables = {}
        self._unavailable_languages = {}
        self._pid = current_pid
        self._closed = False

    def _create_handle(self, language: str) -> int:
        unavailable = self._unavailable_languages.get(language)
        if unavailable is not None:
            raise PersistentTesseractError(unavailable)
        self.initialization_attempt_count += 1
        handle = self._lib.TessBaseAPICreate()
        if not handle:
            raise PersistentTesseractError("TessBaseAPICreate returned null")
        # Match pytesseract's successful-call behavior, which captures and
        # discards Tesseract stderr.  This affects diagnostics only, not OCR
        # parameters or returned TSV data.
        self._lib.TessBaseAPISetVariable(
            handle,
            b"debug_file",
            os.fsencode(os.devnull),
        )
        result = self._lib.TessBaseAPIInit3(
            handle,
            os.fsencode(self._tessdata_path),
            language.encode("utf-8"),
        )
        if result != 0:
            self._lib.TessBaseAPIEnd(handle)
            self._lib.TessBaseAPIDelete(handle)
            message = (
                f"Tesseract could not initialize language {language!r} "
                f"from {self._tessdata_path}"
            )
            self._unavailable_languages[language] = message
            raise PersistentTesseractError(message)
        self.initialization_count += 1
        self._handles[language] = int(handle)
        self._variables[language] = set()
        return int(handle)

    def image_to_data(
        self,
        image: np.ndarray,
        *,
        config: str = "",
        lang: str | None = None,
    ) -> dict[str, list[Any]]:
        """Recognize one image while retaining loaded language data."""

        if not isinstance(image, np.ndarray):
            raise PersistentTesseractError("persistent backend requires a numpy image")
        if image.dtype != np.uint8:
            raise PersistentTesseractError(
                f"persistent backend requires uint8 input, got {image.dtype}"
            )
        if image.ndim == 2:
            height, width = image.shape
            bytes_per_pixel = 1
        elif image.ndim == 3 and image.shape[2] in (3, 4):
            height, width, bytes_per_pixel = image.shape
        else:
            raise PersistentTesseractError(
                f"unsupported image shape for persistent backend: {image.shape}"
            )
        if width <= 0 or height <= 0:
            raise PersistentTesseractError("persistent backend received an empty image")

        page_seg_mode, variables = _parse_config(config)
        language = str(lang or "eng")
        contiguous = np.ascontiguousarray(image)

        with self._process_lock:
            if self._closed:
                raise PersistentTesseractError("persistent backend is closed")
            self._ensure_process_owner()
            handle = self._handles.get(language) or self._create_handle(language)
            previous_variables = self._variables.get(language, set())
            known_variables = previous_variables | type(self)._process_config_variables
            for name in sorted(known_variables - set(variables)):
                if not self._lib.TessBaseAPISetVariable(
                    handle, name.encode("utf-8"), b""
                ):
                    raise PersistentTesseractError(
                        f"Tesseract rejected reset for variable {name!r}"
                    )
            for name, value in variables.items():
                if not self._lib.TessBaseAPISetVariable(
                    handle, name.encode("utf-8"), value.encode("utf-8")
                ):
                    raise PersistentTesseractError(
                        f"Tesseract rejected variable {name!r}"
                    )
            self._variables[language] = set(variables)
            type(self)._process_config_variables.update(variables)
            self._lib.TessBaseAPISetPageSegMode(handle, page_seg_mode)
            self._lib.TessBaseAPIClearAdaptiveClassifier(handle)
            try:
                self._lib.TessBaseAPISetImage(
                    handle,
                    ctypes.c_void_p(contiguous.ctypes.data),
                    int(width),
                    int(height),
                    int(bytes_per_pixel),
                    int(contiguous.strides[0]),
                )
                if self._lib.TessBaseAPIRecognize(handle, None) != 0:
                    raise PersistentTesseractError("Tesseract recognition failed")
                text_pointer = self._lib.TessBaseAPIGetTsvText(handle, 0)
                if not text_pointer:
                    raise PersistentTesseractError("Tesseract returned no TSV result")
                try:
                    tsv_body = ctypes.string_at(text_pointer).decode("utf-8")
                finally:
                    self._lib.TessDeleteText(text_pointer)
                return _tsv_to_dict(TSV_HEADER + tsv_body)
            finally:
                self._lib.TessBaseAPIClear(handle)

    def close(self) -> None:
        with self._process_lock:
            if self._closed:
                return
            if os.getpid() == self._pid:
                for handle in self._handles.values():
                    self._lib.TessBaseAPIEnd(handle)
                    self._lib.TessBaseAPIDelete(handle)
            self._handles.clear()
            self._variables.clear()
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

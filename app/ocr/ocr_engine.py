"""OCR engine with persistent native Tesseract and subprocess fallback."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple
from pathlib import Path
import hashlib
import numpy as np
import os
import re
import time

from app.ocr.persistent_tesseract import (
    PersistentTesseractBackend,
    PersistentTesseractError,
)


# Default Tesseract path on Windows
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass
class OCRResult:
    """OCR reading result."""
    text: str = ""
    confidence: float = 0.0
    raw_text: str = ""


class OCREngine:
    """OCR engine with feature-selectable Tesseract execution backends."""

    _global_profile_rows: list[dict[str, Any]] = []
    _global_profile_seen_keys: Counter[tuple[str, str, tuple[int, ...], str, str]] = Counter()

    def __init__(self, use_stub: bool = False, tesseract_path: Optional[str] = None):
        self.use_stub = use_stub
        self._tesseract_available = False
        self._pytesseract = None
        backend_raw = os.getenv("OCR_BACKEND", "persistent").strip().lower()
        self._backend_requested = (
            backend_raw if backend_raw in {"subprocess", "persistent"} else "subprocess"
        )
        self._persistent_fallback_enabled = os.getenv(
            "OCR_PERSISTENT_FALLBACK", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._persistent_backend: Optional[PersistentTesseractBackend] = None
        self._persistent_backend_error = (
            "" if backend_raw in {"subprocess", "persistent"}
            else f"unknown OCR_BACKEND={backend_raw!r}; using subprocess"
        )
        self._tesseract_path = tesseract_path or DEFAULT_TESSERACT_PATH
        self._profile_enabled = os.getenv("ENABLE_OCR_PERF_PROFILE", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self._exact_cache_enabled = os.getenv("ENABLE_EXACT_OCR_CACHE", "1").strip().lower() in {
            "1", "true", "yes", "on"
        }
        try:
            self._exact_cache_max_entries = max(1, int(os.getenv("EXACT_OCR_CACHE_MAX_ENTRIES", "512")))
        except ValueError:
            self._exact_cache_max_entries = 512
        # The cache is byte-exact and mode-specific; misses retain the complete
        # preprocessing/variant route and therefore cannot lower OCR quality.
        self._exact_cache: OrderedDict[
            tuple[str, tuple[int, ...], str, str], OCRResult
        ] = OrderedDict()
        self._profile_entity = "unknown"
        self._profile_frame_index: Optional[int] = None
        self._profile_rows = type(self)._global_profile_rows
        self._profile_seen_keys = type(self)._global_profile_seen_keys
        self._profile_backend_calls_current = 0
        self._profile_backend_ms_current = 0.0
        self._profile_backend_latencies_current: list[float] = []
        self._profile_backend_names_current: list[str] = []
        self._profile_process_launches_current = 0
        self._profile_persistent_initializations_current = 0
        self._profile_fallback_calls_current = 0
        
        if not use_stub:
            try:
                import pytesseract
                self._pytesseract = pytesseract
                
                # Set tesseract path if provided or use default on Windows
                if Path(self._tesseract_path).exists():
                    pytesseract.pytesseract.tesseract_cmd = self._tesseract_path

                if self._backend_requested == "persistent":
                    try:
                        self._persistent_backend = PersistentTesseractBackend(
                            self._tesseract_path
                        )
                        self._tesseract_available = True
                    except Exception as exc:
                        self._persistent_backend_error = str(exc)

                # The persistent path proves availability by loading the DLL,
                # avoiding a one-off Tesseract process.  The subprocess path
                # retains the existing version probe.
                if not self._tesseract_available and (
                    self._backend_requested == "subprocess"
                    or self._persistent_fallback_enabled
                ):
                    try:
                        pytesseract.get_tesseract_version()
                        self._tesseract_available = True
                    except Exception:
                        self._tesseract_available = False
                    
            except ImportError:
                self._tesseract_available = False

    def read_text(self, image_region: np.ndarray, mode: str = "default") -> OCRResult:
        """Read text from image region.

        Args:
            image_region: BGR or grayscale image region (numpy array)
            mode: OCR mode - "default", "chat" (chat transcript), "text" (for nicknames), "numeric" (for numbers),
                "chat_lines" (chat transcript candidate with preserved line structure)

        Returns:
            OCRResult with text and confidence
        """
        if image_region is None or image_region.size == 0:
            return OCRResult(text="", confidence=0.0)

        started = time.perf_counter() if self._profile_enabled else 0.0
        cache_key = (
            self._exact_cache_key(image_region, mode)
            if (self._profile_enabled or self._exact_cache_enabled)
            else None
        )
        profile_key = (
            self._profile_entity,
            mode,
            cache_key[1] if cache_key is not None else tuple(),
            cache_key[2] if cache_key is not None else "",
            cache_key[3] if cache_key is not None else "",
        )
        repeated_exact = bool(cache_key is not None and self._profile_seen_keys[profile_key] > 0)
        if self._profile_enabled and cache_key is not None:
            self._profile_seen_keys[profile_key] += 1
        self._profile_backend_calls_current = 0
        self._profile_backend_ms_current = 0.0
        self._profile_backend_latencies_current = []
        self._profile_backend_names_current = []
        self._profile_process_launches_current = 0
        self._profile_persistent_initializations_current = 0
        self._profile_fallback_calls_current = 0

        cached = self._exact_cache.get(cache_key) if (self._exact_cache_enabled and cache_key is not None) else None
        if cached is not None:
            self._exact_cache.move_to_end(cache_key)
            result = OCRResult(text=cached.text, confidence=cached.confidence, raw_text=cached.raw_text)
            if self._profile_enabled:
                self._record_profile_row(
                    mode=mode,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    repeated_exact=repeated_exact,
                    cache_hit=True,
                )
            return result

        if self.use_stub or not self._tesseract_available:
            result = self._stub_read(image_region)
        else:
            result = self._tesseract_read(image_region, mode)

        cacheable_result = bool(result.text or not result.raw_text)
        if self._exact_cache_enabled and cache_key is not None and cacheable_result:
            self._exact_cache[cache_key] = OCRResult(
                text=result.text,
                confidence=result.confidence,
                raw_text=result.raw_text,
            )
            self._exact_cache.move_to_end(cache_key)
            while len(self._exact_cache) > self._exact_cache_max_entries:
                self._exact_cache.popitem(last=False)
        if self._profile_enabled:
            self._record_profile_row(
                mode=mode,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                repeated_exact=repeated_exact,
                cache_hit=False,
            )
        return result

    def set_profile_context(self, *, entity: str, frame_index: Optional[int]) -> None:
        """Attach opt-in diagnostic labels to the next OCR call."""

        if not self._profile_enabled:
            return
        self._profile_entity = str(entity or "unknown")
        self._profile_frame_index = int(frame_index) if frame_index is not None else None

    def clear_profile_context(self) -> None:
        if not self._profile_enabled:
            return
        self._profile_entity = "unknown"
        self._profile_frame_index = None

    def get_performance_stats(self) -> dict[str, Any]:
        """Return aggregate diagnostics without changing OCR results."""

        rows = list(self._profile_rows)

        def summarize(values: list[float]) -> dict[str, Any]:
            ordered = sorted(float(value) for value in values)
            if not ordered:
                return {"count": 0, "total_ms": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}

            def percentile(fraction: float) -> float:
                index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction))))
                return ordered[index]

            return {
                "count": len(ordered),
                "total_ms": round(sum(ordered), 3),
                "mean_ms": round(sum(ordered) / len(ordered), 3),
                "p50_ms": round(percentile(0.50), 3),
                "p95_ms": round(percentile(0.95), 3),
                "max_ms": round(ordered[-1], 3),
            }

        def grouped(field: str) -> dict[str, Any]:
            buckets: dict[str, list[float]] = {}
            for row in rows:
                buckets.setdefault(str(row.get(field) or "unknown"), []).append(float(row.get("elapsed_ms") or 0.0))
            return {name: summarize(values) for name, values in sorted(buckets.items())}

        entity_mode: dict[str, list[float]] = {}
        for row in rows:
            key = f"{row.get('entity') or 'unknown'}:{row.get('mode') or 'default'}"
            entity_mode.setdefault(key, []).append(float(row.get("elapsed_ms") or 0.0))
        frames = {int(row["frame_index"]) for row in rows if row.get("frame_index") is not None}
        backend_calls = sum(int(row.get("backend_calls") or 0) for row in rows)
        backend_ms = sum(float(row.get("backend_ms") or 0.0) for row in rows)
        backend_latencies: list[float] = []
        backend_usage: Counter[str] = Counter()
        for row in rows:
            latencies = [float(value) for value in row.get("backend_latencies_ms") or []]
            if not latencies and int(row.get("backend_calls") or 0) > 0:
                mean = float(row.get("backend_ms") or 0.0) / int(row["backend_calls"])
                latencies = [mean] * int(row["backend_calls"])
            backend_latencies.extend(latencies)
            backend_usage.update(str(value) for value in row.get("backend_names") or [])
        backend_latency = summarize(backend_latencies)
        return {
            "enabled": self._profile_enabled,
            "backend_requested": self._backend_requested,
            "persistent_backend_available": self._persistent_backend is not None,
            "persistent_backend_error": self._persistent_backend_error,
            "persistent_fallback_enabled": self._persistent_fallback_enabled,
            "cache_enabled": self._exact_cache_enabled,
            "cache_max_entries": self._exact_cache_max_entries,
            "sampled_frames": len(frames),
            "logical_ocr": summarize([float(row.get("elapsed_ms") or 0.0) for row in rows]),
            "backend_calls": backend_calls,
            "backend_total_ms": round(backend_ms, 3),
            "backend_mean_ms": round(backend_ms / backend_calls, 3) if backend_calls else 0.0,
            "backend_latency": backend_latency,
            "backend_usage": dict(sorted(backend_usage.items())),
            "backend_process_launches": sum(
                int(row.get("process_launches") or 0) for row in rows
            ),
            "persistent_engine_initializations": sum(
                int(row.get("persistent_initializations") or 0) for row in rows
            ),
            "fallback_backend_calls": sum(
                int(row.get("fallback_calls") or 0) for row in rows
            ),
            "cache_hits": sum(1 for row in rows if bool(row.get("cache_hit"))),
            "cache_misses": sum(1 for row in rows if not bool(row.get("cache_hit"))),
            "exact_repeat_calls": sum(1 for row in rows if bool(row.get("repeated_exact"))),
            "by_entity": grouped("entity"),
            "by_mode": grouped("mode"),
            "by_entity_mode": {name: summarize(values) for name, values in sorted(entity_mode.items())},
        }

    def performance_profile_cursor(self) -> int:
        """Return an opaque cursor for additive live diagnostics."""

        return len(self._profile_rows) if self._profile_enabled else 0

    def performance_rows_since(self, cursor: int) -> tuple[int, list[dict[str, Any]]]:
        """Copy profile rows added after ``cursor`` without mutating OCR state."""

        end = len(self._profile_rows) if self._profile_enabled else 0
        start = max(0, min(int(cursor), end))
        return end, [dict(row) for row in self._profile_rows[start:end]]

    @classmethod
    def reset_performance_stats(cls) -> None:
        cls._global_profile_rows.clear()
        cls._global_profile_seen_keys.clear()

    def _exact_cache_key(
        self,
        image_region: np.ndarray,
        mode: str,
    ) -> tuple[str, tuple[int, ...], str, str]:
        contiguous = np.ascontiguousarray(image_region)
        digest = hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).hexdigest()
        return (str(mode), tuple(int(value) for value in contiguous.shape), str(contiguous.dtype), digest)

    def _record_profile_row(
        self,
        *,
        mode: str,
        elapsed_ms: float,
        repeated_exact: bool,
        cache_hit: bool,
    ) -> None:
        self._profile_rows.append(
            {
                "entity": self._profile_entity,
                "mode": str(mode),
                "frame_index": self._profile_frame_index,
                "elapsed_ms": float(elapsed_ms),
                "backend_calls": int(self._profile_backend_calls_current),
                "backend_ms": float(self._profile_backend_ms_current),
                "backend_latencies_ms": list(self._profile_backend_latencies_current),
                "backend_names": list(self._profile_backend_names_current),
                "process_launches": int(self._profile_process_launches_current),
                "persistent_initializations": int(
                    self._profile_persistent_initializations_current
                ),
                "fallback_calls": int(self._profile_fallback_calls_current),
                "repeated_exact": bool(repeated_exact),
                "cache_hit": bool(cache_hit),
            }
        )

    def _run_image_to_data(self, image: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        def record_call(name: str, started: float, *, process_launches: int = 0) -> None:
            if not self._profile_enabled:
                return
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._profile_backend_calls_current += 1
            self._profile_backend_ms_current += elapsed_ms
            self._profile_backend_latencies_current.append(elapsed_ms)
            self._profile_backend_names_current.append(name)
            self._profile_process_launches_current += process_launches

        def run_subprocess() -> dict[str, Any]:
            started = time.perf_counter()
            try:
                return self._pytesseract.image_to_data(image, **kwargs)
            finally:
                record_call("subprocess", started, process_launches=1)

        if self._backend_requested != "persistent":
            return run_subprocess()

        persistent_error: Exception
        if self._persistent_backend is None:
            persistent_error = PersistentTesseractError(
                self._persistent_backend_error or "persistent backend is unavailable"
            )
        else:
            unsupported = set(kwargs) - {"output_type", "config", "lang"}
            if unsupported:
                persistent_error = PersistentTesseractError(
                    f"unsupported persistent OCR options: {sorted(unsupported)}"
                )
            else:
                started = time.perf_counter()
                initializations_before = self._persistent_backend.initialization_count
                try:
                    data = self._persistent_backend.image_to_data(
                        image,
                        config=str(kwargs.get("config") or ""),
                        lang=kwargs.get("lang"),
                    )
                except Exception as exc:
                    persistent_error = exc
                    record_call("persistent_error", started)
                else:
                    record_call("persistent", started)
                    self._persistent_backend_error = ""
                    return data
                finally:
                    if self._profile_enabled:
                        self._profile_persistent_initializations_current += (
                            self._persistent_backend.initialization_count
                            - initializations_before
                        )

        self._persistent_backend_error = str(persistent_error)
        if not self._persistent_fallback_enabled:
            raise persistent_error
        if self._profile_enabled:
            self._profile_fallback_calls_current += 1
        return run_subprocess()

    def close(self) -> None:
        """Release native OCR handles owned by this engine."""

        if self._persistent_backend is not None:
            self._persistent_backend.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _preprocess_image(self, image_region: np.ndarray, mode: str) -> np.ndarray:
        """Preprocess image for OCR based on mode."""
        import cv2
        
        # Convert to grayscale if needed
        if len(image_region.shape) == 3:
            gray = cv2.cvtColor(image_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_region.copy()
        
        # Always upscale small images for better OCR
        h, w = gray.shape
        min_width = 150
        min_height = 30
        scale = 1
        if w < min_width or h < min_height:
            scale = max(min_width / max(w, 1), min_height / max(h, 1), 3)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        
        # Mode-specific preprocessing
        if mode in {"chat", "chat_lines"}:
            # Chat log keeps dense mixed text; aggressive binarization drops blind lines.
            enhanced = cv2.convertScaleAbs(gray, alpha=1.35, beta=4)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(enhanced)
            thresh = enhanced
        elif mode == "numeric":
            # For numbers: aggressive threshold, invert if dark background
            mean_val = gray.mean()
            if mean_val < 128:
                gray = cv2.bitwise_not(gray)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif mode == "text":
            # For nicknames: gentler threshold
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        else:
            # Default: adaptive threshold
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
        
        return thresh

    def _tesseract_read(self, image_region: np.ndarray, mode: str = "default") -> OCRResult:
        """Real OCR with pytesseract."""
        try:
            import cv2

            if mode == "text":
                return self._tesseract_read_nick(image_region)

            # Preprocess
            processed = self._preprocess_image(image_region, mode)

            # Select tesseract config based on mode
            if mode == "numeric":
                # Digits and common numeric symbols
                config = "--psm 7 -c tessedit_char_whitelist=0123456789., "
            else:
                # Default: single line
                config = "--psm 6"

            lang = "eng+rus" if mode in {"chat", "chat_lines"} else "eng"

            # Run OCR with confidence
            data = self._run_image_to_data(
                processed,
                output_type=self._pytesseract.Output.DICT,
                config=config,
                lang=lang,
            )

            # Extract text and average confidence
            texts = []
            confidences = []
            line_words = {}
            line_tokens = []
            for i, txt in enumerate(data["text"]):
                if txt.strip():
                    texts.append(txt)
                    conf = data["conf"][i]
                    if conf > 0:
                        confidences.append(conf / 100.0)
                    if mode == "chat_lines":
                        block_num = int(data.get("block_num", [0])[i] or 0)
                        par_num = int(data.get("par_num", [0])[i] or 0)
                        line_num = int(data.get("line_num", [0])[i] or 0)
                        left = int(data.get("left", [0])[i] or 0)
                        top = int(data.get("top", [0])[i] or 0)
                        width = int(data.get("width", [0])[i] or 0)
                        height = int(data.get("height", [0])[i] or 0)
                        key = (block_num, par_num, line_num)
                        line_words.setdefault(key, []).append((left, txt.strip()))
                        line_tokens.append(
                            {
                                "text": txt.strip(),
                                "left": left,
                                "top": top,
                                "width": max(0, width),
                                "height": max(0, height),
                            }
                        )

            if mode == "chat_lines":
                ordered_lines = self._reconstruct_chat_lines(line_tokens)
                if not ordered_lines:
                    for key in sorted(line_words.keys()):
                        words = [w for _x, w in sorted(line_words[key], key=lambda x: x[0]) if w]
                        if words:
                            ordered_lines.append(" ".join(words).strip())
                raw_text = "\n".join([ln for ln in ordered_lines if ln]).strip()
                if not raw_text:
                    raw_text = " ".join(texts)
            else:
                raw_text = " ".join(texts)
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

            return OCRResult(
                text=raw_text.strip(),
                confidence=round(avg_conf, 2),
                raw_text=raw_text.strip()
            )
        except Exception as e:
            return OCRResult(text="", confidence=0.0, raw_text=str(e))

    def _tesseract_read_nick(self, image_region: np.ndarray) -> OCRResult:
        """Nickname-specific OCR with multiple preprocess variants."""
        import cv2

        if len(image_region.shape) == 3:
            gray = cv2.cvtColor(image_region, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_region.copy()

        h, w = gray.shape[:2]
        scale = max(1.0, 220.0 / max(w, 1), 48.0 / max(h, 1))
        if scale > 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        gray = cv2.convertScaleAbs(gray, alpha=1.45, beta=6)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        variants = []
        variants.append(("gray", gray))
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(("otsu", otsu))
        variants.append(("otsu_inv", cv2.bitwise_not(otsu)))
        adap = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
        variants.append(("adaptive", adap))

        configs = [
            "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
            "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
        ]

        best_text = ""
        best_conf = 0.0
        best_score = -1.0
        for _, img in variants:
            for cfg in configs:
                data = self._run_image_to_data(
                    img, output_type=self._pytesseract.Output.DICT, config=cfg
                )
                texts = []
                confs = []
                for i, txt in enumerate(data["text"]):
                    t = (txt or "").strip()
                    if not t:
                        continue
                    texts.append(t)
                    c = data["conf"][i]
                    if c > 0:
                        confs.append(c / 100.0)
                raw = "".join(texts).strip()
                if not raw:
                    continue
                conf = sum(confs) / len(confs) if confs else 0.0
                clean = re.sub(r"[^A-Za-z0-9_.-]+", "", raw)
                if not clean:
                    continue
                score = conf + min(len(clean), 12) * 0.035
                if len(clean) <= 2:
                    score -= 0.25
                if score > best_score:
                    best_score = score
                    best_text = clean
                    best_conf = conf

        return OCRResult(text=best_text, confidence=round(best_conf, 2), raw_text=best_text)

    def _stub_read(self, image_region: np.ndarray) -> OCRResult:
        """Stub OCR for testing without tesseract."""
        return OCRResult(
            text="",
            confidence=0.0,
            raw_text="[STUB: OCR not available]"
        )

    def _reconstruct_chat_lines(self, tokens: list[dict]) -> list[str]:
        """Row-aware reconstruction used only by candidate chat_lines mode."""
        if not tokens:
            return []
        heights = [int(t.get("height", 0) or 0) for t in tokens if int(t.get("height", 0) or 0) > 0]
        median_h = sorted(heights)[len(heights) // 2] if heights else 12
        y_threshold = max(4.0, float(median_h) * 0.55)
        ordered = sorted(tokens, key=lambda t: (int(t.get("top", 0) or 0), int(t.get("left", 0) or 0)))

        rows: list[dict] = []
        for tok in ordered:
            top = float(int(tok.get("top", 0) or 0))
            h = float(max(1, int(tok.get("height", 1) or 1)))
            y_center = top + (h / 2.0)
            best_idx = -1
            best_dist = 1e9
            for i, row in enumerate(rows):
                row_center = float(row.get("y_center", 0.0) or 0.0)
                row_h = float(max(1, row.get("h_est", 1.0) or 1.0))
                row_top = row_center - (row_h / 2.0)
                row_bottom = row_center + (row_h / 2.0)
                tok_bottom = top + h
                overlap = max(0.0, min(row_bottom, tok_bottom) - max(row_top, top))
                overlap_ratio = overlap / max(1.0, min(row_h, h))
                dist = abs(row_center - y_center)
                if dist <= y_threshold or overlap_ratio >= 0.15:
                    if dist < best_dist:
                        best_idx = i
                        best_dist = dist
            if best_idx < 0:
                rows.append({"y_center": y_center, "h_est": h, "tokens": [tok]})
            else:
                row = rows[best_idx]
                prev_count = float(len(row["tokens"]))
                row["y_center"] = ((float(row["y_center"]) * prev_count) + y_center) / (prev_count + 1.0)
                row["h_est"] = max(float(row["h_est"]), h)
                row["tokens"].append(tok)

        rows_sorted = sorted(rows, key=lambda r: float(r.get("y_center", 0.0) or 0.0))
        line_texts: list[str] = []
        for row in rows_sorted:
            row_tokens = sorted(row.get("tokens") or [], key=lambda t: int(t.get("left", 0) or 0))
            if not row_tokens:
                continue
            parts: list[str] = []
            prev_right: Optional[int] = None
            for tok in row_tokens:
                text = str(tok.get("text") or "").strip()
                if not text:
                    continue
                left = int(tok.get("left", 0) or 0)
                width = int(tok.get("width", 0) or 0)
                if prev_right is not None:
                    gap = left - prev_right
                    if gap > 1:
                        parts.append(" ")
                parts.append(text)
                prev_right = max(left, left + max(0, width))
            line = "".join(parts).strip()
            if line:
                line_texts.append(line)

        if not line_texts:
            return []
        out: list[str] = []
        ts_only_re = re.compile(r"^\[?\d{1,2}[:°]\d{2}\]?$")
        symbol_only_re = re.compile(r"^(?:[@©]+)$")
        for line in line_texts:
            txt = str(line or "").strip()
            if not txt:
                continue
            if out and (ts_only_re.fullmatch(txt) or symbol_only_re.fullmatch(txt)):
                out[-1] = f"{out[-1]} {txt}".strip()
                continue
            out.append(txt)
        return out

    def is_available(self) -> bool:
        """Check if real OCR is available."""
        return self._tesseract_available and not self.use_stub


def parse_number(text: str) -> Tuple[Optional[float], float]:
    """Parse number from OCR text.

    Returns:
        Tuple of (value, confidence)
    """
    if not text:
        return None, 0.0

    # Clean text
    cleaned = text.strip().replace(",", ".").replace(" ", "")

    # Try to extract number
    import re
    match = re.search(r"[-+]?[\d.]+", cleaned)
    if match:
        try:
            value = float(match.group())
            # Higher confidence if cleaner match
            conf = 0.9 if cleaned == match.group() else 0.7
            return value, conf
        except ValueError:
            pass

    return None, 0.0


def parse_int(text: str) -> Tuple[Optional[int], float]:
    """Parse integer from OCR text."""
    val, conf = parse_number(text)
    if val is not None:
        return int(val), conf
    return None, 0.0

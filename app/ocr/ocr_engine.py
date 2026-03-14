"""OCR Engine with real pytesseract support and stub fallback."""

from dataclasses import dataclass
from typing import Optional, Tuple
from pathlib import Path
import numpy as np
import re


# Default Tesseract path on Windows
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass
class OCRResult:
    """OCR reading result."""
    text: str = ""
    confidence: float = 0.0
    raw_text: str = ""


class OCREngine:
    """OCR engine with pytesseract backend."""

    def __init__(self, use_stub: bool = False, tesseract_path: Optional[str] = None):
        self.use_stub = use_stub
        self._tesseract_available = False
        self._pytesseract = None
        
        if not use_stub:
            try:
                import pytesseract
                self._pytesseract = pytesseract
                
                # Set tesseract path if provided or use default on Windows
                tesseract_exe = tesseract_path or DEFAULT_TESSERACT_PATH
                if Path(tesseract_exe).exists():
                    pytesseract.pytesseract.tesseract_cmd = tesseract_exe
                
                # Test if tesseract is working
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

        if self.use_stub or not self._tesseract_available:
            return self._stub_read(image_region)

        return self._tesseract_read(image_region, mode)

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
            data = self._pytesseract.image_to_data(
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
                data = self._pytesseract.image_to_data(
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

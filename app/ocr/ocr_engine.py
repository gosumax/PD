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
            mode: OCR mode - "default", "text" (for nicknames), "numeric" (for numbers)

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
        if mode == "numeric":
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

            # Run OCR with confidence
            data = self._pytesseract.image_to_data(
                processed, output_type=self._pytesseract.Output.DICT, config=config
            )

            # Extract text and average confidence
            texts = []
            confidences = []
            for i, txt in enumerate(data["text"]):
                if txt.strip():
                    texts.append(txt)
                    conf = data["conf"][i]
                    if conf > 0:
                        confidences.append(conf / 100.0)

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

"""Vision API client with OpenAI and Gemini support."""

from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
from urllib import error, request
from urllib.parse import quote

import cv2
import numpy as np
import requests


logger = logging.getLogger(__name__)


@dataclass
class VisionApiResult:
    ok: bool
    parsed_json: Optional[Dict[str, Any]]
    raw_text: str
    error: Optional[str] = None
    status_code: Optional[int] = None
    response_json: Optional[Dict[str, Any]] = None
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0


class OpenAIVisionClient:
    """Small isolated client layer for sending one ROI crop + prompt."""

    def __init__(
        self,
        api_key: str,
        model: str,
        provider: Optional[str] = None,
        timeout_sec: float = 20.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 1.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.provider = self._resolve_provider(provider, model)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

    @property
    def is_available(self) -> bool:
        return bool(self.api_key and self.model)

    def extract_json(
        self,
        image_bgr: np.ndarray,
        prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_output_tokens: int = 120,
    ) -> VisionApiResult:
        """Send one image ROI and parse structured JSON response."""
        if image_bgr is None or image_bgr.size == 0:
            return VisionApiResult(ok=False, parsed_json=None, raw_text="", error="empty_image")
        if not self.is_available:
            return VisionApiResult(ok=False, parsed_json=None, raw_text="", error="vision_not_configured")

        encoded_png, w, h = self._encode_png_base64(image_bgr)
        if not encoded_png:
            return VisionApiResult(ok=False, parsed_json=None, raw_text="", error="encode_failed")

        estimated_input_tokens = self._estimate_input_tokens(w=w, h=h, prompt=prompt)
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                if self.provider == "gemini":
                    status, response_json = self._post_gemini_with_requests(
                        encoded_png=encoded_png,
                        prompt=prompt,
                        schema=schema,
                        max_output_tokens=max_output_tokens,
                    )
                else:
                    req = self._build_openai_request(
                        encoded_png=encoded_png,
                        prompt=prompt,
                        schema_name=schema_name,
                        schema=schema,
                        max_output_tokens=max_output_tokens,
                    )
                    with request.urlopen(req, timeout=self.timeout_sec) as resp:
                        status = resp.status
                        raw = resp.read().decode("utf-8")
                        response_json = json.loads(raw)
                if status >= 400:
                    return VisionApiResult(
                        ok=False,
                        parsed_json=None,
                        raw_text="",
                        error=f"http_{status}",
                        status_code=status,
                        response_json=response_json,
                        estimated_input_tokens=estimated_input_tokens,
                    )

                raw_text = self._extract_output_text(response_json)
                parsed = self._parse_json_text(raw_text)
                if parsed is None:
                    return VisionApiResult(
                        ok=False,
                        parsed_json=None,
                        raw_text=raw_text,
                        error="invalid_json_output",
                        status_code=status,
                        response_json=response_json,
                        estimated_input_tokens=estimated_input_tokens,
                        estimated_output_tokens=self._estimate_output_tokens(raw_text),
                    )
                return VisionApiResult(
                    ok=True,
                    parsed_json=parsed,
                    raw_text=raw_text,
                    status_code=status,
                    response_json=response_json,
                    estimated_input_tokens=estimated_input_tokens,
                    estimated_output_tokens=self._estimate_output_tokens(raw_text),
                )
            except error.HTTPError as exc:
                status = getattr(exc, "code", None)
                body = ""
                try:
                    body = exc.read().decode("utf-8")
                except Exception:
                    body = str(exc)
                last_error = f"http_error_{status}: {body[:500]}"
                if status in (408, 409, 429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                logger.warning("Vision API HTTP error: %s", last_error)
                return VisionApiResult(
                    ok=False,
                    parsed_json=None,
                    raw_text="",
                    error=last_error,
                    status_code=status,
                    estimated_input_tokens=estimated_input_tokens,
                )
            except error.URLError as exc:
                last_error = f"url_error: {exc}"
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                logger.warning("Vision API URL error: %s", last_error)
                return VisionApiResult(
                    ok=False,
                    parsed_json=None,
                    raw_text="",
                    error=last_error,
                    estimated_input_tokens=estimated_input_tokens,
                )
            except requests.exceptions.RequestException as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                body = ""
                if getattr(exc, "response", None) is not None:
                    try:
                        body = exc.response.text
                    except Exception:
                        body = str(exc)
                last_error = f"request_error_{status}: {body[:500] if body else exc}"
                if status in (408, 409, 429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                if status is None and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                logger.warning("Vision API request error: %s", last_error)
                return VisionApiResult(
                    ok=False,
                    parsed_json=None,
                    raw_text="",
                    error=last_error,
                    status_code=status,
                    estimated_input_tokens=estimated_input_tokens,
                )
            except Exception as exc:
                last_error = f"unexpected_error: {exc}"
                logger.exception("Vision API unexpected error")
                return VisionApiResult(
                    ok=False,
                    parsed_json=None,
                    raw_text="",
                    error=last_error,
                    estimated_input_tokens=estimated_input_tokens,
                )

        return VisionApiResult(
            ok=False,
            parsed_json=None,
            raw_text="",
            error=last_error or "unknown_error",
            estimated_input_tokens=estimated_input_tokens,
        )

    def _encode_png_base64(self, image_bgr: np.ndarray) -> Tuple[str, int, int]:
        ok, encoded = cv2.imencode(".png", image_bgr)
        if not ok:
            return "", 0, 0
        h, w = image_bgr.shape[:2]
        return base64.b64encode(encoded.tobytes()).decode("ascii"), w, h

    def _extract_output_text(self, response_json: Dict[str, Any]) -> str:
        if self.provider == "gemini":
            return self._extract_output_text_gemini(response_json)
        return self._extract_output_text_openai(response_json)

    def _extract_output_text_openai(self, response_json: Dict[str, Any]) -> str:
        # Prefer top-level output_text when present.
        output_text = response_json.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        output = response_json.get("output")
        if isinstance(output, list):
            chunks = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    txt = c.get("text") or c.get("output_text")
                    if isinstance(txt, str) and txt.strip():
                        chunks.append(txt.strip())
            if chunks:
                return "\n".join(chunks)
        return ""

    def _extract_output_text_gemini(self, response_json: Dict[str, Any]) -> str:
        candidates = response_json.get("candidates")
        if not isinstance(candidates, list):
            return ""
        chunks = []
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content")
            if not isinstance(content, dict):
                continue
            parts = content.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                txt = part.get("text")
                if isinstance(txt, str) and txt.strip():
                    chunks.append(txt.strip())
        return "\n".join(chunks).strip()

    def _parse_json_text(self, raw_text: str) -> Optional[Dict[str, Any]]:
        if not raw_text:
            return None
        try:
            obj = json.loads(raw_text)
            if isinstance(obj, dict):
                return obj
            return None
        except json.JSONDecodeError:
            return None

    def _estimate_input_tokens(self, w: int, h: int, prompt: str) -> int:
        image_tokens = max(85, int((w * h) / 750))
        prompt_tokens = max(12, len(prompt) // 4)
        return image_tokens + prompt_tokens

    def _estimate_output_tokens(self, raw_text: str) -> int:
        if not raw_text:
            return 0
        return max(8, len(raw_text) // 4)

    def _resolve_provider(self, provider: Optional[str], model: str) -> str:
        if provider:
            return provider.strip().lower()
        m = (model or "").strip().lower()
        if m.startswith("gemini"):
            return "gemini"
        return "openai"

    def _build_request(
        self,
        encoded_png: str,
        prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_output_tokens: int,
    ) -> request.Request:
        if self.provider == "gemini":
            return self._build_gemini_request(encoded_png, prompt, schema_name, schema, max_output_tokens)
        return self._build_openai_request(encoded_png, prompt, schema_name, schema, max_output_tokens)

    def _build_openai_request(
        self,
        encoded_png: str,
        prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_output_tokens: int,
    ) -> request.Request:
        payload = {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{encoded_png}"},
                    ],
                }
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
            "max_output_tokens": max_output_tokens,
        }
        return request.Request(
            url="https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

    def _build_gemini_request(
        self,
        encoded_png: str,
        prompt: str,
        schema_name: str,
        schema: Dict[str, Any],
        max_output_tokens: int,
    ) -> request.Request:
        gemini_schema = self._to_gemini_schema(schema)
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "image/png", "data": encoded_png}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema,
                "maxOutputTokens": max_output_tokens,
            },
        }
        model_escaped = quote(self.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_escaped}:generateContent?key={self.api_key}"
        return request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )

    def _post_gemini_with_requests(
        self,
        encoded_png: str,
        prompt: str,
        schema: Dict[str, Any],
        max_output_tokens: int,
    ) -> Tuple[int, Dict[str, Any]]:
        gemini_schema = self._to_gemini_schema(schema)
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "image/png", "data": encoded_png}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema,
                "maxOutputTokens": max_output_tokens,
            },
        }
        model_escaped = quote(self.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_escaped}:generateContent?key={self.api_key}"
        connect_timeout = min(5.0, max(1.0, self.timeout_sec / 4.0))
        read_timeout = max(1.0, self.timeout_sec)
        resp = requests.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json", "Connection": "close"},
            timeout=(connect_timeout, read_timeout),
        )
        try:
            response_json = resp.json()
        except ValueError:
            response_json = {}
        if resp.status_code >= 400:
            err = requests.exceptions.HTTPError(f"http_{resp.status_code}", response=resp)
            raise err
        return int(resp.status_code), response_json

    def _to_gemini_schema(self, schema: Dict[str, Any]) -> Dict[str, Any]:
        st = schema.get("type")
        if isinstance(st, list):
            non_null = [t for t in st if t != "null"]
            if len(non_null) == 1:
                out = self._to_gemini_schema({**schema, "type": non_null[0]})
                out["nullable"] = True
                return out
            st = non_null[0] if non_null else "string"

        out: Dict[str, Any] = {}
        if isinstance(st, str):
            out["type"] = st.upper()
        if "enum" in schema and isinstance(schema["enum"], list):
            out["enum"] = schema["enum"]
        if "minimum" in schema:
            out["minimum"] = schema["minimum"]
        if st == "object":
            props_in = schema.get("properties", {})
            props_out = {}
            if isinstance(props_in, dict):
                for k, v in props_in.items():
                    if isinstance(v, dict):
                        props_out[k] = self._to_gemini_schema(v)
            out["properties"] = props_out
            req = schema.get("required")
            if isinstance(req, list):
                out["required"] = req
        if st == "array":
            items = schema.get("items")
            if isinstance(items, dict):
                out["items"] = self._to_gemini_schema(items)
        return out

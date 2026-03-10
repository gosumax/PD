"""Zone-specific Vision extractors with strict JSON schema and normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from app.vision.client import OpenAIVisionClient, VisionApiResult


STATUS_ENUM = ["ok", "empty", "uncertain", "error"]


def _status_or_default(value: Any) -> str:
    if isinstance(value, str) and value in STATUS_ENUM:
        return value
    return "uncertain"


def _parse_chips_value(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    txt = str(raw)
    digits = re.sub(r"[^\d]", "", txt)
    if not digits:
        return None
    return int(digits)


def _normalize_nick(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    txt = str(raw).strip()
    txt = re.sub(r"\s+", "", txt)
    txt = re.sub(r"[^A-Za-z0-9_.-]", "", txt)
    if len(txt) < 2:
        return None
    return txt


@dataclass
class VisionFieldResult:
    status: str
    raw_text: Optional[str]
    value: Optional[Any]
    ok: bool
    error: Optional[str] = None
    api_result: Optional[VisionApiResult] = None


class VisionExtractors:
    def __init__(self, client: OpenAIVisionClient):
        self.client = client

    def extract_nick(self, crop: np.ndarray) -> VisionFieldResult:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "nick": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": STATUS_ENUM},
            },
            "required": ["nick", "status"],
        }
        prompt = (
            "Read ONLY one player nickname nearest to crop center. "
            "Ignore border text and neighboring seats. "
            'If not exactly one centered nickname is visible return {"nick":null,"status":"uncertain"}. '
            'Return JSON only: {"nick": string|null, "status":"ok"|"empty"|"uncertain"|"error"}. '
            "No extra keys."
        )
        res = self.client.extract_json(crop, prompt, "seat_nick", schema)
        if not res.ok or not res.parsed_json:
            return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error=res.error, api_result=res)
        nick = _normalize_nick(res.parsed_json.get("nick"))
        status = _status_or_default(res.parsed_json.get("status"))
        if not nick and status == "ok":
            status = "uncertain"
        return VisionFieldResult(status=status, raw_text=nick, value=nick, ok=bool(nick), api_result=res)

    def extract_stack_chips(self, crop: np.ndarray) -> VisionFieldResult:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "stack_chips": {"type": ["integer", "null"], "minimum": 0},
                "raw_text": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": STATUS_ENUM},
            },
            "required": ["stack_chips", "raw_text", "status"],
        }
        prompt = (
            "Read ONLY one player stack number in chips nearest to crop center. "
            "Ignore neighboring numbers and labels. Do not infer BB. "
            "If ambiguous return null with status uncertain. "
            'Return JSON only: {"stack_chips": integer|null, "raw_text": string|null, '
            '"status":"ok"|"empty"|"uncertain"|"error"}.'
        )
        res = self.client.extract_json(crop, prompt, "seat_stack_chips", schema)
        if not res.ok or not res.parsed_json:
            return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error=res.error, api_result=res)
        raw_text = res.parsed_json.get("raw_text")
        chips = _parse_chips_value(res.parsed_json.get("stack_chips"))
        if chips is None:
            chips = _parse_chips_value(raw_text)
        status = _status_or_default(res.parsed_json.get("status"))
        if chips is None and status == "ok":
            status = "uncertain"
        return VisionFieldResult(status=status, raw_text=str(raw_text) if raw_text is not None else None, value=chips, ok=chips is not None, api_result=res)

    def extract_players_left(self, crop: np.ndarray) -> VisionFieldResult:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "players_left": {"type": ["integer", "null"], "minimum": 0},
                "raw_text": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": STATUS_ENUM},
            },
            "required": ["players_left", "raw_text", "status"],
        }
        prompt = (
            "Read only the players-left number for this target area; ignore any other numbers. "
            "If unclear return null with status uncertain. "
            'Return JSON only: {"players_left": integer|null, "raw_text": string|null, '
            '"status":"ok"|"empty"|"uncertain"|"error"}.'
        )
        res = self.client.extract_json(crop, prompt, "players_left", schema)
        if not res.ok or not res.parsed_json:
            return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error=res.error, api_result=res)
        raw_text = res.parsed_json.get("raw_text")
        val = _parse_chips_value(res.parsed_json.get("players_left"))
        if val is None:
            val = _parse_chips_value(raw_text)
        status = _status_or_default(res.parsed_json.get("status"))
        return VisionFieldResult(status=status, raw_text=str(raw_text) if raw_text is not None else None, value=val, ok=val is not None, api_result=res)

    def extract_pot_chips(self, crop: np.ndarray) -> VisionFieldResult:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "pot_chips": {"type": ["integer", "null"], "minimum": 0},
                "raw_text": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": STATUS_ENUM},
            },
            "required": ["pot_chips", "raw_text", "status"],
        }
        prompt = (
            "Read only the pot amount in chips from the target area center; ignore side values and decorations. "
            "If unclear return null with status uncertain. "
            'Return JSON only: {"pot_chips": integer|null, "raw_text": string|null, '
            '"status":"ok"|"empty"|"uncertain"|"error"}.'
        )
        res = self.client.extract_json(crop, prompt, "pot_chips", schema)
        if not res.ok or not res.parsed_json:
            return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error=res.error, api_result=res)
        raw_text = res.parsed_json.get("raw_text")
        val = _parse_chips_value(res.parsed_json.get("pot_chips"))
        if val is None:
            val = _parse_chips_value(raw_text)
        status = _status_or_default(res.parsed_json.get("status"))
        return VisionFieldResult(status=status, raw_text=str(raw_text) if raw_text is not None else None, value=val, ok=val is not None, api_result=res)

    def extract_chat_text(self, crop: np.ndarray) -> VisionFieldResult:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "chat_text": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": STATUS_ENUM},
            },
            "required": ["chat_text", "status"],
        }
        prompt = (
            "Transcribe visible chat text exactly as shown. "
            'Return JSON only: {"chat_text": string|null, "status":"ok"|"empty"|"uncertain"|"error"}.'
        )
        res = self.client.extract_json(crop, prompt, "chat_text", schema, max_output_tokens=260)
        if not res.ok or not res.parsed_json:
            return VisionFieldResult(status="error", raw_text=None, value=None, ok=False, error=res.error, api_result=res)
        txt = res.parsed_json.get("chat_text")
        txt_value = str(txt).strip() if txt is not None else None
        status = _status_or_default(res.parsed_json.get("status"))
        return VisionFieldResult(status=status, raw_text=txt_value, value=txt_value, ok=bool(txt_value), api_result=res)

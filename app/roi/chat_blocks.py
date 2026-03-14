"""Manual chat-block config helpers for structured chat reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import json


DEFAULT_CHAT_BLOCKS_CONFIG_PATH = Path("config/chat_blocks_8max_1920x1080.json")
DEFAULT_REFERENCE_RESOLUTION = (1920, 1080)


@dataclass(frozen=True)
class ChatBlock:
    """Single chat OCR block rectangle in reference-frame coordinates."""

    block_id: str
    x1: int
    y1: int
    x2: int
    y2: int
    order_index: int

    @property
    def width(self) -> int:
        return max(0, int(self.x2) - int(self.x1))

    @property
    def height(self) -> int:
        return max(0, int(self.y2) - int(self.y1))

    def is_valid(self) -> bool:
        return bool(self.block_id and self.width > 0 and self.height > 0)


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _normalize_rect(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int, int, int]:
    nx1, nx2 = (int(x1), int(x2)) if int(x1) <= int(x2) else (int(x2), int(x1))
    ny1, ny2 = (int(y1), int(y2)) if int(y1) <= int(y2) else (int(y2), int(y1))
    return nx1, ny1, nx2, ny2


def _to_chat_block(item: Dict[str, Any], *, fallback_idx: int) -> Optional[ChatBlock]:
    block_id = str(item.get("block_id") or "").strip() or f"block_{fallback_idx:02d}"
    x1 = _safe_int(item.get("x1"))
    y1 = _safe_int(item.get("y1"))
    x2 = _safe_int(item.get("x2"))
    y2 = _safe_int(item.get("y2"))
    order_index = _safe_int(item.get("order_index"))
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return None
    if order_index is None:
        order_index = int(fallback_idx)
    nx1, ny1, nx2, ny2 = _normalize_rect(x1, y1, x2, y2)
    block = ChatBlock(
        block_id=block_id,
        x1=int(nx1),
        y1=int(ny1),
        x2=int(nx2),
        y2=int(ny2),
        order_index=int(order_index),
    )
    if not block.is_valid():
        return None
    return block


def load_chat_blocks_config(path: str | Path) -> Dict[str, Any]:
    """Load and validate chat-block config.

    Returns normalized payload:
    {
      "schema_version": int,
      "resolution": {"width": int, "height": int},
      "chat_roi": Optional[{"x1": int, "y1": int, "x2": int, "y2": int}],
      "blocks": List[ChatBlock],
      "path": str,
      "errors": List[str],
    }
    """

    p = Path(path)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "resolution": {
            "width": int(DEFAULT_REFERENCE_RESOLUTION[0]),
            "height": int(DEFAULT_REFERENCE_RESOLUTION[1]),
        },
        "chat_roi": None,
        "blocks": [],
        "path": str(p),
        "errors": [],
    }

    if not p.exists():
        payload["errors"].append("chat_blocks_config_not_found")
        return payload

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        payload["errors"].append(f"chat_blocks_config_invalid_json:{exc.__class__.__name__}")
        return payload

    if isinstance(raw, list):
        raw = {"blocks": raw}
    if not isinstance(raw, dict):
        payload["errors"].append("chat_blocks_config_root_must_be_object")
        return payload

    schema_version = _safe_int(raw.get("schema_version"))
    if schema_version is not None and schema_version > 0:
        payload["schema_version"] = int(schema_version)

    resolution = raw.get("resolution")
    if isinstance(resolution, dict):
        rw = _safe_int(resolution.get("width"))
        rh = _safe_int(resolution.get("height"))
        if rw and rh and rw > 0 and rh > 0:
            payload["resolution"] = {"width": int(rw), "height": int(rh)}

    chat_roi = raw.get("chat_roi")
    if isinstance(chat_roi, dict):
        cx1 = _safe_int(chat_roi.get("x1"))
        cy1 = _safe_int(chat_roi.get("y1"))
        cx2 = _safe_int(chat_roi.get("x2"))
        cy2 = _safe_int(chat_roi.get("y2"))
        if None not in (cx1, cy1, cx2, cy2):
            nx1, ny1, nx2, ny2 = _normalize_rect(int(cx1), int(cy1), int(cx2), int(cy2))
            if nx2 > nx1 and ny2 > ny1:
                payload["chat_roi"] = {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2}

    blocks_raw = raw.get("blocks")
    if not isinstance(blocks_raw, list):
        payload["errors"].append("chat_blocks_missing_or_not_list")
        return payload

    blocks: List[ChatBlock] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(blocks_raw, start=1):
        if not isinstance(item, dict):
            payload["errors"].append(f"chat_block_row_invalid_type:{idx}")
            continue
        block = _to_chat_block(item, fallback_idx=idx)
        if block is None:
            payload["errors"].append(f"chat_block_invalid_rect:{idx}")
            continue
        if block.block_id in seen_ids:
            payload["errors"].append(f"chat_block_duplicate_id:{block.block_id}")
            continue
        seen_ids.add(block.block_id)
        blocks.append(block)

    blocks.sort(key=lambda b: (int(b.order_index), int(b.y1), str(b.block_id)))
    payload["blocks"] = blocks
    if not blocks:
        payload["errors"].append("chat_blocks_empty")
    return payload


def save_chat_blocks_config(
    path: str | Path,
    *,
    blocks: Iterable[ChatBlock],
    resolution: Tuple[int, int] = DEFAULT_REFERENCE_RESOLUTION,
    chat_roi: Optional[Tuple[int, int, int, int]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, int | str]] = []
    for block in sorted(list(blocks), key=lambda b: (int(b.order_index), int(b.y1), str(b.block_id))):
        if not block.is_valid():
            continue
        rows.append(
            {
                "block_id": str(block.block_id),
                "x1": int(block.x1),
                "y1": int(block.y1),
                "x2": int(block.x2),
                "y2": int(block.y2),
                "order_index": int(block.order_index),
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": 1,
        "resolution": {"width": int(resolution[0]), "height": int(resolution[1])},
        "blocks": rows,
    }
    if chat_roi is not None:
        x1, y1, x2, y2 = _normalize_rect(*chat_roi)
        payload["chat_roi"] = {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}

    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def build_chat_blocks_template(
    *,
    chat_roi: Tuple[int, int, int, int],
    block_height: int = 28,
    block_gap: int = 2,
    min_blocks: int = 10,
) -> List[ChatBlock]:
    """Generate vertical chat blocks (1-2 lines per block) inside chat ROI."""

    x1, y1, x2, y2 = _normalize_rect(*chat_roi)
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    if width <= 0 or height <= 0:
        return []

    bh = max(12, int(block_height))
    gap = max(0, int(block_gap))
    step = max(8, bh + gap)

    rows: List[ChatBlock] = []
    order = 1
    cy1 = int(y1)
    while cy1 < y2:
        cy2 = min(int(y2), int(cy1 + bh))
        if cy2 - cy1 < 8:
            break
        rows.append(
            ChatBlock(
                block_id=f"chat_block_{order:02d}",
                x1=int(x1),
                y1=int(cy1),
                x2=int(x2),
                y2=int(cy2),
                order_index=int(order),
            )
        )
        order += 1
        cy1 += step

    if len(rows) < int(min_blocks):
        rows = []
        slices = max(int(min_blocks), 1)
        for idx in range(slices):
            top = int(y1 + (height * idx) / slices)
            bottom = int(y1 + (height * (idx + 1)) / slices)
            if bottom - top < 8:
                continue
            rows.append(
                ChatBlock(
                    block_id=f"chat_block_{idx + 1:02d}",
                    x1=int(x1),
                    y1=int(top),
                    x2=int(x2),
                    y2=int(bottom),
                    order_index=int(idx + 1),
                )
            )

    return rows

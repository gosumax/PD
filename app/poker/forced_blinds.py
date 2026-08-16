"""Local, fail-closed validation and structural resolution for forced blinds."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Iterable, Mapping, Sequence


TRUSTED_CONFIDENCE = 0.85
DEFAULT_MAX_BLIND = 100_000
DEFAULT_MANTISSAS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 8.0)


@dataclass(frozen=True)
class BlindValidationConfig:
    """PokerDom blind-domain constraints, overridable by callers/config loaders."""

    max_blind: int = DEFAULT_MAX_BLIND
    mantissas: tuple[float, ...] = DEFAULT_MANTISSAS
    trusted_confidence: float = TRUSTED_CONFIDENCE


@dataclass(frozen=True)
class BlindObservation:
    kind: str
    value: int | None
    confidence: float = 0.0
    trusted: bool = False
    source: str = "unknown"
    raw_text: str | None = None
    actor: str | None = None
    source_frame_index: int | None = None
    source_roi: str | None = None
    independent_evidence: bool = False
    nearby_text: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _digits(value: Any) -> str:
    return "".join(re.findall(r"\d+", str(value or "")))


def contamination_matches(candidate: int | str | None, texts: Iterable[Any]) -> list[dict[str, str]]:
    """Return exact/strong digit-substring collisions with neighboring ROI content."""

    needle = _digits(candidate)
    if len(needle) < 3:
        return []
    matches: list[dict[str, str]] = []
    for item in texts:
        text = str(item or "")
        compact = _digits(text)
        if not compact:
            continue
        if needle in compact or (len(compact) >= 4 and compact in needle):
            matches.append({"candidate_digits": needle, "matched_text": text, "matched_digits": compact})
    return matches


def is_valid_blind_value(value: Any, config: BlindValidationConfig | None = None) -> bool:
    """Accept values on the configurable PokerDom chip-level lattice, not arbitrary integers."""

    cfg = config or BlindValidationConfig()
    try:
        amount = int(value)
    except (TypeError, ValueError):
        return False
    if amount <= 0 or amount > int(cfg.max_blind):
        return False
    exponent = math.floor(math.log10(amount))
    mantissa = amount / (10 ** exponent)
    return any(abs(mantissa - allowed) <= 1e-9 for allowed in cfg.mantissas)


def _evaluate(observation: BlindObservation, cfg: BlindValidationConfig) -> dict[str, Any]:
    value = observation.value
    valid_level = is_valid_blind_value(value, cfg)
    matches = contamination_matches(value, observation.nearby_text)
    independently_trusted = bool(
        observation.trusted
        or (
            observation.confidence >= cfg.trusted_confidence
            and observation.independent_evidence
        )
    )
    contamination_suspected = bool(matches)
    accepted = bool(
        value is not None
        and valid_level
        and independently_trusted
        and (not contamination_suspected or observation.independent_evidence)
    )
    reasons: list[str] = []
    if value is None:
        reasons.append("missing_value")
    if value is not None and not valid_level:
        reasons.append("invalid_blind_level")
    if contamination_suspected:
        reasons.append("cross_roi_contamination_suspected")
    if not independently_trusted:
        reasons.append("observation_untrusted")
    return {
        "kind": observation.kind,
        "value": value,
        "raw_text": observation.raw_text,
        "confidence": float(observation.confidence),
        "source": observation.source,
        "actor": observation.actor,
        "source_frame_index": observation.source_frame_index,
        "source_roi": observation.source_roi,
        "valid_level": valid_level,
        "trusted": independently_trusted,
        "independent_evidence": bool(observation.independent_evidence),
        "contamination_matches": matches,
        "contamination_suspected": contamination_suspected,
        "state": "observed" if accepted else "rejected",
        "reasons": reasons,
        "metadata": dict(observation.metadata),
    }


def resolve_forced_blinds(
    observations: Sequence[BlindObservation],
    *,
    config: BlindValidationConfig | None = None,
) -> dict[str, Any]:
    """Resolve SB/BB using a deterministic evidence and 2x structural hierarchy."""

    cfg = config or BlindValidationConfig()
    evaluated = [_evaluate(row, cfg) for row in observations]
    accepted = [row for row in evaluated if row["state"] == "observed"]
    sb_rows = [row for row in accepted if row["kind"] == "small_blind"]
    bb_rows = [row for row in accepted if row["kind"] == "big_blind"]

    sb = sb_rows[0] if sb_rows else None
    bb = bb_rows[0] if bb_rows else None
    resolution_state = "unresolved"
    source = None

    if sb and bb and int(bb["value"]) == 2 * int(sb["value"]):
        resolution_state = "observed"
        source = "trusted_structurally_consistent_pair"
    elif bb and (sb is None or int(bb["value"]) != 2 * int(sb["value"])):
        inferred = int(bb["value"]) // 2 if int(bb["value"]) % 2 == 0 else None
        if inferred is not None and is_valid_blind_value(inferred, cfg):
            sb = {
                "kind": "small_blind", "value": inferred, "state": "structurally_inferred",
                "trusted": True, "source": "structural_from_bb", "from_value": int(bb["value"]),
            }
            resolution_state = "structurally_inferred"
            source = "structural_from_bb"
        else:
            sb = None
    elif sb and bb is None:
        inferred = int(sb["value"]) * 2
        if is_valid_blind_value(inferred, cfg):
            bb = {
                "kind": "big_blind", "value": inferred, "state": "structurally_inferred",
                "trusted": True, "source": "structural_from_sb", "from_value": int(sb["value"]),
            }
            resolution_state = "structurally_inferred"
            source = "structural_from_sb"

    if sb and bb and int(bb["value"]) != 2 * int(sb["value"]):
        sb = None
        bb = None
        resolution_state = "unresolved"
        source = None

    return {
        "small_blind": None if sb is None else int(sb["value"]),
        "big_blind": None if bb is None else int(bb["value"]),
        "small_blind_evidence": sb,
        "big_blind_evidence": bb,
        "state": resolution_state,
        "source": source,
        "observations": evaluated,
        "rejected": [row for row in evaluated if row["state"] == "rejected"],
        "hierarchy": [
            "trusted_structurally_consistent_pair",
            "one_trusted_blind_plus_structural_inference",
            "trusted_tournament_level_evidence",
            "repeated_consistent_gated_ocr",
            "unresolved",
        ],
        "api_calls": 0,
    }


__all__ = [
    "BlindObservation", "BlindValidationConfig", "contamination_matches",
    "is_valid_blind_value", "resolve_forced_blinds",
]

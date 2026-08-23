"""Local, fail-closed validation and structural resolution for forced blinds."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Iterable, Mapping, Sequence


TRUSTED_CONFIDENCE = 0.85
DEFAULT_MAX_BLIND = 100_000
DEFAULT_MANTISSAS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5, 8.0)
POKERDOM_MTT_CONFIRMED_RATIO = (1, 2)
POKERDOM_MTT_CONFIRMED_RATIO_SOURCE = "pokerdom_mtt_confirmed_blind_profile"


@dataclass(frozen=True)
class BlindValidationConfig:
    """PokerDom blind-domain constraints, overridable by callers/config loaders."""

    max_blind: int = DEFAULT_MAX_BLIND
    mantissas: tuple[float, ...] = DEFAULT_MANTISSAS
    trusted_confidence: float = TRUSTED_CONFIDENCE
    confirmed_ratio: tuple[int, int] | None = None
    confirmed_ratio_source: str | None = None


@dataclass(frozen=True)
class BlindObservation:
    kind: str
    value: int | None
    evidence_type: str = "blind_level"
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


def pokerdom_mtt_blind_validation_config() -> BlindValidationConfig:
    """Return the explicitly confirmed PokerDom MTT blind-level profile.

    The ratio belongs to the room/product profile.  The generic resolver keeps
    its fail-closed default and therefore never assumes 1:2 on its own.
    """

    return BlindValidationConfig(
        confirmed_ratio=POKERDOM_MTT_CONFIRMED_RATIO,
        confirmed_ratio_source=POKERDOM_MTT_CONFIRMED_RATIO_SOURCE,
    )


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


def _is_structurally_valid_blind_value(
    value: Any, config: BlindValidationConfig
) -> bool:
    """Validate a value proven by an explicit room ratio, not an OCR lattice.

    ``mantissas`` is a defensive OCR-domain filter.  Once a trusted full blind
    and a configured room/product ratio prove the companion level, applying
    that OCR lattice again incorrectly rejects valid intermediate levels such
    as 6_250/12_500.  The structural proof still remains bounded and positive.
    """

    try:
        amount = int(value)
    except (TypeError, ValueError):
        return False
    return bool(0 < amount <= int(config.max_blind))


def _evaluate(observation: BlindObservation, cfg: BlindValidationConfig) -> dict[str, Any]:
    value = observation.value
    evidence_type = str(observation.evidence_type or "blind_level").strip().lower()
    valid_level = is_valid_blind_value(value, cfg)
    valid_actual_post = bool(
        value is not None and 0 < int(value) <= int(cfg.max_blind)
    )
    valid_value = (
        valid_actual_post if evidence_type == "actual_post" else valid_level
    )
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
        and valid_value
        and independently_trusted
        and (not contamination_suspected or observation.independent_evidence)
    )
    reasons: list[str] = []
    if value is None:
        reasons.append("missing_value")
    if value is not None and evidence_type == "blind_level" and not valid_level:
        reasons.append("invalid_blind_level")
    if value is not None and evidence_type == "actual_post" and not valid_actual_post:
        reasons.append("invalid_actual_post")
    if contamination_suspected:
        reasons.append("cross_roi_contamination_suspected")
    if not independently_trusted:
        reasons.append("observation_untrusted")
    return {
        "kind": observation.kind,
        "evidence_type": evidence_type,
        "value": value,
        "raw_text": observation.raw_text,
        "confidence": float(observation.confidence),
        "source": observation.source,
        "actor": observation.actor,
        "source_frame_index": observation.source_frame_index,
        "source_roi": observation.source_roi,
        "valid_level": valid_level,
        "valid_actual_post": valid_actual_post,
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
    """Resolve SB/BB; ratio derivation requires explicitly confirmed structure."""

    cfg = config or BlindValidationConfig()
    evaluated = [_evaluate(row, cfg) for row in observations]
    accepted = [row for row in evaluated if row["state"] == "observed"]
    actual_posts = [
        row for row in accepted if row.get("evidence_type") == "actual_post"
    ]
    explicit_levels = [
        row for row in accepted if row.get("evidence_type") == "blind_level"
    ]

    # A forced contribution is not a level observation.  It may corroborate a
    # level only when the caller separately proves it was a full post (for
    # example, the actor had chips remaining after posting).  Short all-ins
    # therefore stay contributions and can never shrink the nominal level.
    proven_full_posts: list[dict[str, Any]] = []
    for row in actual_posts:
        metadata = dict(row.get("metadata") or {})
        structurally_valid_full_post = bool(
            cfg.confirmed_ratio is not None
            and cfg.confirmed_ratio_source
            and _is_structurally_valid_blind_value(row.get("value"), cfg)
        )
        if not bool(metadata.get("full_level_post_proven")) or not (
            bool(row.get("valid_level")) or structurally_valid_full_post
        ):
            continue
        level_row = dict(row)
        level_row.update(
            {
                "evidence_type": "blind_level",
                "source_evidence_type": "actual_post",
                "level_proof": str(
                    metadata.get("full_level_post_proof")
                    or "independent_full_post_proof"
                ),
            }
        )
        proven_full_posts.append(level_row)

    level_rows = explicit_levels + proven_full_posts
    sb_rows = [row for row in level_rows if row["kind"] == "small_blind"]
    bb_rows = [row for row in level_rows if row["kind"] == "big_blind"]

    sb = sb_rows[0] if sb_rows else None
    bb = bb_rows[0] if bb_rows else None
    resolution_state = "unresolved"
    source = None

    ratio = cfg.confirmed_ratio
    ratio_valid = bool(
        ratio is not None
        and len(ratio) == 2
        and int(ratio[0]) > 0
        and int(ratio[1]) > 0
    )

    # Two reliable direct observations are facts even when a conventional 1:2
    # hypothesis would disagree.  A structural hypothesis never overwrites
    # direct evidence.
    if sb and bb:
        resolution_state = "observed"
        source = "trusted_direct_pair"
    elif bb and sb is None and ratio_valid:
        sb_units, bb_units = int(ratio[0]), int(ratio[1])
        numerator = int(bb["value"]) * sb_units
        inferred = numerator // bb_units if numerator % bb_units == 0 else None
        if inferred is not None and _is_structurally_valid_blind_value(inferred, cfg):
            sb = {
                "kind": "small_blind", "value": inferred, "state": "structurally_inferred",
                "trusted": True, "source": "confirmed_structure_from_bb", "from_value": int(bb["value"]),
                "confirmed_ratio": [sb_units, bb_units],
                "confirmed_ratio_source": cfg.confirmed_ratio_source,
            }
            resolution_state = "structurally_inferred"
            source = "confirmed_structure_from_bb"
        else:
            sb = None
    elif sb and bb is None and ratio_valid:
        sb_units, bb_units = int(ratio[0]), int(ratio[1])
        numerator = int(sb["value"]) * bb_units
        inferred = numerator // sb_units if numerator % sb_units == 0 else None
        if inferred is not None and _is_structurally_valid_blind_value(inferred, cfg):
            bb = {
                "kind": "big_blind", "value": inferred, "state": "structurally_inferred",
                "trusted": True, "source": "confirmed_structure_from_sb", "from_value": int(sb["value"]),
                "confirmed_ratio": [sb_units, bb_units],
                "confirmed_ratio_source": cfg.confirmed_ratio_source,
            }
            resolution_state = "structurally_inferred"
            source = "confirmed_structure_from_sb"

    return {
        "small_blind": None if sb is None else int(sb["value"]),
        "big_blind": None if bb is None else int(bb["value"]),
        "small_blind_evidence": sb,
        "big_blind_evidence": bb,
        "state": resolution_state,
        "source": source,
        "confirmed_ratio": list(ratio) if ratio_valid and ratio is not None else None,
        "confirmed_ratio_source": cfg.confirmed_ratio_source if ratio_valid else None,
        "observations": evaluated,
        "actual_post_observations": actual_posts,
        "rejected": [row for row in evaluated if row["state"] == "rejected"],
        "hierarchy": [
            "trusted_direct_pair",
            "one_trusted_blind_plus_explicitly_confirmed_structure",
            "trusted_tournament_level_evidence",
            "repeated_consistent_gated_ocr",
            "unresolved",
        ],
        "api_calls": 0,
    }


__all__ = [
    "BlindObservation", "BlindValidationConfig", "contamination_matches",
    "is_valid_blind_value", "pokerdom_mtt_blind_validation_config",
    "resolve_forced_blinds",
]

"""Parameterized grammar families used only for structural validation."""

from __future__ import annotations

from typing import Any

from .models import SemanticType


GRAMMAR_FAMILIES: dict[str, dict[str, Any]] = {
    "PREFLOP_UNOPENED_POT": {
        "street": "preflop",
        "state": "NO_VOLUNTARY_AGGRESSION",
        "allowed": ["FOLD", "CALL", "RAISE_TO", "RAISE_TO_ALL_IN", "ALL_IN"],
        "recursive": False,
    },
    "PREFLOP_FACING_AGGRESSION": {
        "street": "preflop",
        "state": "FACING_AGGRESSION",
        "allowed": ["FOLD", "CALL", "CALL_ALL_IN", "RAISE_TO", "RAISE_TO_ALL_IN", "ALL_IN"],
        "recursive": True,
    },
    "POSTFLOP_NO_BET_YET": {
        "street": "flop|turn|river",
        "state": "NO_BET_YET",
        "allowed": ["CHECK", "BET", "BET_ALL_IN", "ALL_IN"],
        "recursive": False,
    },
    "POSTFLOP_FACING_AGGRESSION": {
        "street": "flop|turn|river",
        "state": "FACING_AGGRESSION",
        "allowed": ["FOLD", "CALL", "CALL_ALL_IN", "RAISE_TO", "RAISE_TO_ALL_IN", "ALL_IN"],
        "recursive": True,
    },
}


def match_grammar_family(
    *, street: str, semantic_type: SemanticType, target_before: int
) -> dict[str, Any]:
    street_key = str(street).lower()
    if street_key == "preflop":
        family = (
            "PREFLOP_FACING_AGGRESSION"
            if int(target_before) > 0
            else "PREFLOP_UNOPENED_POT"
        )
    else:
        family = (
            "POSTFLOP_FACING_AGGRESSION"
            if int(target_before) > 0
            else "POSTFLOP_NO_BET_YET"
        )
    definition = GRAMMAR_FAMILIES[family]
    compatible = semantic_type.value in definition["allowed"]
    return {
        "family": family,
        "compatible": bool(compatible),
        "recursive": bool(definition["recursive"]),
        "reason": (
            "structurally_compatible"
            if compatible
            else "semantic_not_allowed_in_current_family"
        ),
    }


__all__ = ["GRAMMAR_FAMILIES", "match_grammar_family"]

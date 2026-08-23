"""Shadow-only formal No-Limit Hold'em rules validation."""

from .adapter import validate_authoritative_hand
from .engine import ShadowNLHERulesEngine
from .stage7_integration import (
    DEFAULT_RULES_AUTHORITY,
    NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC,
    OLD_RULES_AUTHORITY_NEW_RULES_SHADOW,
    attach_parallel_rules_validation,
    validate_parallel_rules,
)
from .models import (
    HandPhase,
    HandRulesStatus,
    RuleAction,
    RuleEvent,
    RuleReason,
    RulesStatus,
)

__all__ = [
    "HandPhase",
    "HandRulesStatus",
    "RuleAction",
    "RuleEvent",
    "RuleReason",
    "RulesStatus",
    "ShadowNLHERulesEngine",
    "DEFAULT_RULES_AUTHORITY",
    "NEW_RULES_AUTHORITY_OLD_RULES_DIAGNOSTIC",
    "OLD_RULES_AUTHORITY_NEW_RULES_SHADOW",
    "attach_parallel_rules_validation",
    "validate_parallel_rules",
    "validate_authoritative_hand",
]

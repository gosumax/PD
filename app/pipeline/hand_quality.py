from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set


PRIMARY_COMPLETE = "primary_complete_or_near_complete"
PRIMARY_PARTIAL = "primary_partial_but_structurally_coherent"
BOUNDARY_FRAGMENT = "boundary_fragment"
TRAILING_FRAGMENT = "trailing_partial_fragment"
AMBIGUOUS_FRAGMENT = "ambiguous_conflicted_fragment"

HIGH_TIER = "high"
MEDIUM_TIER = "medium"
LOW_TIER = "low"
REJECT_TIER = "reject"

QUALITY_CLASS_ORDER: List[str] = [
    PRIMARY_COMPLETE,
    PRIMARY_PARTIAL,
    BOUNDARY_FRAGMENT,
    TRAILING_FRAGMENT,
    AMBIGUOUS_FRAGMENT,
]
QUALITY_TIER_ORDER: List[str] = [HIGH_TIER, MEDIUM_TIER, LOW_TIER, REJECT_TIER]

_SEAT_ORDER_BLOCKERS: Set[str] = {
    "bb_seat_unknown",
    "sb_seat_unknown",
    "preflop_actor_seat_missing",
    "insufficient_active_seats",
}

_PREFLOP_COHERENCE_BLOCKERS: Set[str] = _SEAT_ORDER_BLOCKERS | {"preflop_unresolved_actor_lines"}

_PREFLOP_REASON_PENALTIES: Dict[str, int] = {
    "bb_seat_unknown": 18,
    "sb_seat_unknown": 18,
    "preflop_actor_seat_missing": 20,
    "insufficient_active_seats": 10,
    "preflop_unresolved_actor_lines": 8,
}

_HUMAN_VERDICT_BY_TIER: Dict[str, str] = {
    HIGH_TIER: "looks good",
    MEDIUM_TIER: "partially trustworthy",
    LOW_TIER: "needs review",
    REJECT_TIER: "likely wrong",
}


def _safe_int(value: Any) -> int:
    try:
        if value is None:
            return 0
        return int(value)
    except Exception:
        return 0


def _normalized_reason_set(payload: Any) -> Set[str]:
    out: Set[str] = set()
    for value in list(payload or []):
        reason = str(value or "").strip()
        if reason:
            out.add(reason)
    return out


def _seat_order_basis_status(
    *,
    preflop_disabled_reasons: Set[str],
    has_preflop_reason_payload: bool,
) -> Optional[bool]:
    if not has_preflop_reason_payload:
        return None
    return not any(reason in _SEAT_ORDER_BLOCKERS for reason in preflop_disabled_reasons)


def _preflop_coherence_status(
    *,
    preflop_events_count: int,
    preflop_disabled_reasons: Set[str],
    has_preflop_reason_payload: bool,
) -> Optional[bool]:
    if preflop_events_count <= 0:
        return False
    if not has_preflop_reason_payload:
        return None
    return not any(reason in _PREFLOP_COHERENCE_BLOCKERS for reason in preflop_disabled_reasons)


def classify_hand_quality(hand_row: Mapping[str, Any]) -> Dict[str, Any]:
    row = dict(hand_row or {})
    reasons: List[str] = []
    score = 100

    def penalize(points: int, code: str) -> None:
        nonlocal score
        if points <= 0:
            return
        score -= int(points)
        reasons.append(code)

    def reward(points: int, code: str) -> None:
        nonlocal score
        if points <= 0:
            return
        score += int(points)
        reasons.append(code)

    close_reason = str(row.get("close_reason") or "").strip().lower()
    structural_violations_count = _safe_int(row.get("structural_violations_count"))
    structural_violation_codes = {str(v or "").strip() for v in list(row.get("structural_violation_codes") or []) if str(v or "").strip()}

    unresolved_actor_count = _safe_int(row.get("unresolved_actor_count"))
    unresolved_actor_ambiguous_count = _safe_int(row.get("unresolved_actor_ambiguous_count"))
    unresolved_actor_no_candidate_count = _safe_int(row.get("unresolved_actor_no_candidate_count"))
    unknown_actor_structural_escalated_count = _safe_int(row.get("unknown_actor_structural_escalated_count"))
    unknown_actor_severity = str(row.get("unknown_actor_severity") or "").strip().lower()
    unresolved_amount_count = _safe_int(row.get("unresolved_amount_count"))
    stack_uncertainty_count = _safe_int(row.get("stack_state_uncertainty_count"))

    postflop_events_count = (
        _safe_int(row.get("flop_events_count"))
        + _safe_int(row.get("turn_events_count"))
        + _safe_int(row.get("river_events_count"))
    )
    unresolved_postflop_actor = bool(postflop_events_count > 0 and unresolved_actor_count > 0)

    preflop_reason_payload = row.get("preflop_inference_disabled_reasons")
    has_preflop_reason_payload = isinstance(preflop_reason_payload, list)
    preflop_disabled_reasons = _normalized_reason_set(preflop_reason_payload if has_preflop_reason_payload else [])
    preflop_events_count = _safe_int(row.get("preflop_events_count"))

    seat_order_basis = _seat_order_basis_status(
        preflop_disabled_reasons=preflop_disabled_reasons,
        has_preflop_reason_payload=has_preflop_reason_payload,
    )
    preflop_coherence = _preflop_coherence_status(
        preflop_events_count=preflop_events_count,
        preflop_disabled_reasons=preflop_disabled_reasons,
        has_preflop_reason_payload=has_preflop_reason_payload,
    )

    forced_events_count = _safe_int(row.get("forced_bets_count"))
    inferred_forced_events_count = _safe_int(row.get("inference_derived_forced_events_count"))
    coherent_forced_block = bool(
        forced_events_count > 0
        or inferred_forced_events_count > 0
    )
    if coherent_forced_block and seat_order_basis is False:
        coherent_forced_block = False

    boundary_leading = bool(row.get("range_edge_leading_partial"))
    boundary_trailing = bool(row.get("range_edge_trailing_partial"))
    excluded_from_primary = bool(row.get("excluded_from_primary_count"))

    winner_events_count = _safe_int(row.get("winner_events_count"))
    showdown_events_count = _safe_int(row.get("showdown_events_count"))
    end_stream_unsettled = bool(
        close_reason == "end_of_stream"
        and winner_events_count <= 0
        and showdown_events_count <= 0
    )

    anchor_conflicts = _safe_int(row.get("inference_table_anchor_conflict_events_count"))
    bridge_conflicts = _safe_int(row.get("inference_bridge_conflict_count"))
    # A single unresolved no-candidate actor on an otherwise coherent primary hand
    # should not auto-upgrade the hand into the fully conflicted class.
    no_candidate_conflicted = bool(
        unresolved_actor_no_candidate_count > 0
        and (
            unresolved_actor_count > 1
            or unresolved_actor_ambiguous_count > 0
            or structural_violations_count > 0
        )
    )
    unknown_severity_missing = bool(unknown_actor_severity not in {"low", "medium", "high"})
    unknown_high = bool(unknown_actor_severity == "high" or unknown_actor_structural_escalated_count > 0)
    unknown_medium = bool(unknown_actor_severity == "medium")
    unresolved_conflicted = bool(
        unknown_high
        or anchor_conflicts > 0
        or bridge_conflicts > 0
        or "unknown_actor_unresolved_ambiguous" in structural_violation_codes
        or "unknown_actor_unresolved_no_candidate" in structural_violation_codes
        or no_candidate_conflicted
        or (unknown_severity_missing and unresolved_actor_ambiguous_count > 0)
        or (
            unknown_medium
            and (
                unresolved_actor_count > 1
                or structural_violations_count > 0
                or preflop_coherence is False
            )
        )
    )
    complete_candidate = bool(
        structural_violations_count == 0
        and unresolved_actor_count == 0
        and unresolved_amount_count == 0
        and coherent_forced_block
        and seat_order_basis is True
        and preflop_coherence is True
        and not excluded_from_primary
    )
    boundary_guard_applied = bool(
        (boundary_leading or boundary_trailing)
        and not excluded_from_primary
        and complete_candidate
    )

    if unresolved_conflicted:
        hand_quality_class = AMBIGUOUS_FRAGMENT
        reasons.append("class_rule:ambiguous_conflicted_fragment")
    elif boundary_leading and not boundary_guard_applied:
        hand_quality_class = BOUNDARY_FRAGMENT
        reasons.append("class_rule:boundary_fragment")
    elif (boundary_trailing or end_stream_unsettled) and not boundary_guard_applied:
        hand_quality_class = TRAILING_FRAGMENT
        reasons.append("class_rule:trailing_partial_fragment")
    else:
        if boundary_guard_applied:
            reasons.append("class_guard:boundary_fragment_misclassification_prevented")
        if complete_candidate:
            hand_quality_class = PRIMARY_COMPLETE
            reasons.append("class_rule:primary_complete_or_near_complete")
        else:
            hand_quality_class = PRIMARY_PARTIAL
            reasons.append("class_rule:primary_partial_but_structurally_coherent")

    if structural_violations_count > 0:
        penalize(min(45, structural_violations_count * 14), f"structural_violations:{structural_violations_count}")
    if unresolved_actor_count > 0:
        penalize(min(30, unresolved_actor_count * 10), f"unresolved_actor:{unresolved_actor_count}")
        if unknown_actor_severity:
            reasons.append(f"unknown_actor_severity:{unknown_actor_severity}")
    if unresolved_actor_ambiguous_count > 0 and (unknown_actor_severity in {"medium", "high"} or unknown_severity_missing):
        penalize(min(20, unresolved_actor_ambiguous_count * 10), f"unresolved_actor_ambiguous:{unresolved_actor_ambiguous_count}")
    if unresolved_actor_no_candidate_count > 0 and (unknown_actor_severity in {"medium", "high"} or unknown_severity_missing):
        penalize(min(20, unresolved_actor_no_candidate_count * 10), f"unresolved_actor_no_candidate:{unresolved_actor_no_candidate_count}")
    if unresolved_amount_count > 0:
        penalize(min(18, unresolved_amount_count * 6), f"unresolved_amount:{unresolved_amount_count}")
    if stack_uncertainty_count > 0:
        penalize(min(12, stack_uncertainty_count * 4), f"stack_uncertainty:{stack_uncertainty_count}")
    if unresolved_postflop_actor:
        penalize(10, "unresolved_postflop_actor:present")

    if close_reason:
        reasons.append(f"close_reason:{close_reason}")
    if close_reason == "end_of_stream":
        eos_penalty = 8
        if boundary_trailing or excluded_from_primary:
            eos_penalty = 3
        elif end_stream_unsettled:
            eos_penalty = 6
        penalize(eos_penalty, "end_of_stream_closure")

    if boundary_leading:
        if boundary_guard_applied:
            penalize(2, "boundary_marker:leading_partial_soft_signal")
        else:
            leading_penalty = 22 if excluded_from_primary else 16
            penalize(leading_penalty, "boundary_marker:leading_partial")
    if boundary_trailing:
        if boundary_guard_applied:
            penalize(2, "boundary_marker:trailing_partial_soft_signal")
        else:
            trailing_penalty = 20 if excluded_from_primary else 30
            penalize(trailing_penalty, "boundary_marker:trailing_partial")
    if excluded_from_primary:
        penalize(8, "excluded_from_primary_count:true")

    for reason in sorted(preflop_disabled_reasons):
        penalty = _PREFLOP_REASON_PENALTIES.get(reason)
        if penalty is not None:
            penalize(penalty, f"preflop_disabled_reason:{reason}")

    if anchor_conflicts > 0:
        penalize(min(24, anchor_conflicts * 8), f"table_anchor_conflicts:{anchor_conflicts}")
    if bridge_conflicts > 0:
        penalize(min(20, bridge_conflicts * 6), f"bridge_conflicts:{bridge_conflicts}")

    if coherent_forced_block:
        reward(8, "forced_block:coherent")
    else:
        penalize(8, "forced_block:missing_or_incoherent")

    if seat_order_basis is True:
        reward(8, "seat_order_basis:usable")
    elif seat_order_basis is False:
        penalize(12, "seat_order_basis:not_usable")
    else:
        penalize(6, "seat_order_basis:unknown")

    if preflop_coherence is True:
        reward(8, "preflop_coherence:yes")
    elif preflop_coherence is False:
        penalize(8, "preflop_coherence:no")
    else:
        penalize(6, "preflop_coherence:unknown")

    inferred_events_count = _safe_int(row.get("inferred_events_count"))
    if inferred_events_count > 0:
        penalize(min(8, inferred_events_count * 2), f"inferred_events:{inferred_events_count}")

    derived_events_count = _safe_int(row.get("inference_derived_events_count"))
    if derived_events_count > 0:
        reward(min(6, derived_events_count), f"inference_derived_events:{derived_events_count}")

    resolved_by_exclusion_count = _safe_int(row.get("unknown_resolved_by_exclusion_count"))
    if resolved_by_exclusion_count > 0:
        reward(min(6, resolved_by_exclusion_count * 2), f"resolved_by_exclusion:{resolved_by_exclusion_count}")

    if bool(row.get("inference_table_anchor_used")):
        reward(4, "table_anchor_used:true")

    score = max(0, min(100, int(score)))

    if hand_quality_class == AMBIGUOUS_FRAGMENT:
        score = min(score, 35)
    elif hand_quality_class in {BOUNDARY_FRAGMENT, TRAILING_FRAGMENT}:
        score = min(score, 60)

    if hand_quality_class == AMBIGUOUS_FRAGMENT or score < 35:
        hand_quality_tier = REJECT_TIER
    elif score < 60:
        hand_quality_tier = LOW_TIER
    elif score < 82:
        hand_quality_tier = MEDIUM_TIER
    else:
        hand_quality_tier = HIGH_TIER

    hand_quality_reasons = list(dict.fromkeys(reasons))
    return {
        "hand_quality_class": hand_quality_class,
        "hand_quality_score": int(score),
        "hand_quality_tier": hand_quality_tier,
        "hand_quality_reasons": hand_quality_reasons,
        "hand_quality_human_verdict": _HUMAN_VERDICT_BY_TIER.get(hand_quality_tier, "needs review"),
    }


def annotate_hand_quality(hand_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for hand_row in list(hand_rows or []):
        row_copy = dict(hand_row or {})
        row_copy.update(classify_hand_quality(row_copy))
        out.append(row_copy)
    return out


def build_hand_quality_summary(hand_rows: Iterable[Mapping[str, Any]], *, top_reason_codes: int = 10) -> Dict[str, Any]:
    rows = list(hand_rows or [])
    class_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    verdict_counts: Counter[str] = Counter()

    for row in rows:
        quality_class = str(row.get("hand_quality_class") or "").strip()
        quality_tier = str(row.get("hand_quality_tier") or "").strip()
        if quality_class:
            class_counts[quality_class] += 1
        if quality_tier:
            tier_counts[quality_tier] += 1
        verdict = str(row.get("hand_quality_human_verdict") or "").strip()
        if verdict:
            verdict_counts[verdict] += 1
        for code in list(row.get("hand_quality_reasons") or []):
            reason = str(code or "").strip()
            if reason:
                reason_counts[reason] += 1

    class_payload: Dict[str, int] = {code: int(class_counts.get(code, 0)) for code in QUALITY_CLASS_ORDER}
    for code, count in sorted(class_counts.items()):
        if code not in class_payload:
            class_payload[code] = int(count)

    tier_payload: Dict[str, int] = {code: int(tier_counts.get(code, 0)) for code in QUALITY_TIER_ORDER}
    for code, count in sorted(tier_counts.items()):
        if code not in tier_payload:
            tier_payload[code] = int(count)

    def _subset_breakdown(subset_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        subset_class_counts: Counter[str] = Counter()
        subset_tier_counts: Counter[str] = Counter()
        scores: List[int] = []
        for row in subset_rows:
            quality_class = str(row.get("hand_quality_class") or "").strip()
            quality_tier = str(row.get("hand_quality_tier") or "").strip()
            if quality_class:
                subset_class_counts[quality_class] += 1
            if quality_tier:
                subset_tier_counts[quality_tier] += 1
            scores.append(_safe_int(row.get("hand_quality_score")))

        subset_class_payload: Dict[str, int] = {code: int(subset_class_counts.get(code, 0)) for code in QUALITY_CLASS_ORDER}
        for code, count in sorted(subset_class_counts.items()):
            if code not in subset_class_payload:
                subset_class_payload[code] = int(count)

        subset_tier_payload: Dict[str, int] = {code: int(subset_tier_counts.get(code, 0)) for code in QUALITY_TIER_ORDER}
        for code, count in sorted(subset_tier_counts.items()):
            if code not in subset_tier_payload:
                subset_tier_payload[code] = int(count)

        score_mean = None
        if scores:
            score_mean = round(float(sum(scores)) / float(len(scores)), 2)

        return {
            "hands_count": int(len(subset_rows)),
            "hands_by_quality_class": subset_class_payload,
            "hands_by_quality_tier": subset_tier_payload,
            "quality_score_mean": score_mean,
        }

    primary_rows = [row for row in rows if not bool(row.get("excluded_from_primary_count"))]
    excluded_rows = [row for row in rows if bool(row.get("excluded_from_primary_count"))]
    primary_breakdown = _subset_breakdown(primary_rows)
    excluded_breakdown = _subset_breakdown(excluded_rows)

    quality_score_mean = None
    if rows:
        quality_score_mean = round(float(sum(_safe_int(row.get("hand_quality_score")) for row in rows)) / float(len(rows)), 2)

    top_reasons = [{"code": code, "count": int(count)} for code, count in reason_counts.most_common(max(1, int(top_reason_codes)))]
    return {
        "hands_by_quality_class": class_payload,
        "hands_by_quality_tier": tier_payload,
        "human_verdict_counts": {k: int(v) for k, v in sorted(verdict_counts.items())},
        "top_quality_reason_codes": top_reasons,
        "hands_count": int(len(rows)),
        "quality_score_mean": quality_score_mean,
        "primary_hands_count": int(primary_breakdown.get("hands_count") or 0),
        "excluded_hands_count": int(excluded_breakdown.get("hands_count") or 0),
        "primary_hands_by_quality_class": dict(primary_breakdown.get("hands_by_quality_class") or {}),
        "primary_hands_by_quality_tier": dict(primary_breakdown.get("hands_by_quality_tier") or {}),
        "primary_quality_score_mean": primary_breakdown.get("quality_score_mean"),
        "excluded_hands_by_quality_class": dict(excluded_breakdown.get("hands_by_quality_class") or {}),
        "excluded_hands_by_quality_tier": dict(excluded_breakdown.get("hands_by_quality_tier") or {}),
        "excluded_quality_score_mean": excluded_breakdown.get("quality_score_mean"),
        "summary_metrics": {
            "hands_quality_high_count": int(tier_counts.get(HIGH_TIER, 0)),
            "hands_quality_medium_count": int(tier_counts.get(MEDIUM_TIER, 0)),
            "hands_quality_low_count": int(tier_counts.get(LOW_TIER, 0)),
            "hands_quality_reject_count": int(tier_counts.get(REJECT_TIER, 0)),
            "primary_hands_quality_reject_count": int((primary_breakdown.get("hands_by_quality_tier") or {}).get(REJECT_TIER, 0)),
            "primary_hands_quality_medium_or_better_count": int(
                (primary_breakdown.get("hands_by_quality_tier") or {}).get(HIGH_TIER, 0)
                + (primary_breakdown.get("hands_by_quality_tier") or {}).get(MEDIUM_TIER, 0)
            ),
            "primary_hands_quality_low_or_better_count": int(
                (primary_breakdown.get("hands_by_quality_tier") or {}).get(HIGH_TIER, 0)
                + (primary_breakdown.get("hands_by_quality_tier") or {}).get(MEDIUM_TIER, 0)
                + (primary_breakdown.get("hands_by_quality_tier") or {}).get(LOW_TIER, 0)
            ),
            "excluded_hands_quality_reject_count": int((excluded_breakdown.get("hands_by_quality_tier") or {}).get(REJECT_TIER, 0)),
        },
    }

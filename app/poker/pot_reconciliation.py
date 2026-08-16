"""Diagnostic reconciliation of visual PokerDom pots with the chip ledger."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping


class PotReconciliationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    DERIVED = "DERIVED"
    CONTRADICTED = "CONTRADICTED"
    UNRESOLVED = "UNRESOLVED"


class LivePotState(str, Enum):
    """Meaningful states for the physically distinct PokerDom displays."""

    LIVE_POT_SUPPORTED = "LIVE_POT_SUPPORTED"
    CENTER_SUPPORTED = "CENTER_SUPPORTED"
    OUTSTANDING_SUPPORTED = "OUTSTANDING_SUPPORTED"
    POT_SWEEP_SUPPORTED = "POT_SWEEP_SUPPORTED"
    UNCALLED_RETURN_SUPPORTED = "UNCALLED_RETURN_SUPPORTED"
    NUMERIC_CANDIDATE_CONTRADICTED = "NUMERIC_CANDIDATE_CONTRADICTED"
    UNRESOLVED = "UNRESOLVED"


class PotEvidenceSource(str, Enum):
    TOP = "TOP"
    CENTER = "CENTER"
    BOTH = "BOTH"
    MATH_ONLY = "MATH_ONLY"


def _chip_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def expected_settled_pot_chips(
    previous_settled_pot_chips: int,
    new_street_contributions_chips: Iterable[int],
    uncalled_returns_chips: Iterable[int] = (),
) -> int:
    """Apply the round-close chip equation without any display-unit conversion."""

    return int(
        int(previous_settled_pot_chips)
        + sum(max(0, int(value)) for value in new_street_contributions_chips)
        - sum(max(0, int(value)) for value in uncalled_returns_chips)
    )


def classify_live_pot_transition(
    previous: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, Any]:
    """Classify a transfer/return without ever creating a new contribution.

    The caller supplies two already reconciled snapshots.  This small, pure
    helper is intentionally diagnostic: it records a sweep or an uncalled
    return only when the chip equation is exact.
    """

    def value(row: Mapping[str, Any], key: str) -> int | None:
        return _chip_int(row.get(key))

    prior_center = value(previous, "center_collected_pot_chips")
    current_center = value(current, "center_collected_pot_chips")
    prior_outstanding = value(previous, "sum_outstanding_bets_chips")
    current_outstanding = value(current, "sum_outstanding_bets_chips")
    prior_top = value(previous, "top_live_pot_chips")
    current_top = value(current, "top_live_pot_chips")
    if None in {prior_center, current_center, prior_outstanding, current_outstanding}:
        return {"state": LivePotState.UNRESOLVED.value, "reason": "insufficient_pot_snapshots"}

    center_increase = int(current_center - prior_center)
    outstanding_decrease = int(prior_outstanding - current_outstanding)
    if (
        center_increase > 0
        and center_increase == outstanding_decrease
        and prior_top is not None
        and current_top == prior_top
    ):
        return {
            "state": LivePotState.POT_SWEEP_SUPPORTED.value,
            "swept_chips": center_increase,
            "created_contribution_chips": 0,
        }
    if (
        outstanding_decrease > 0
        and center_increase == 0
        and prior_top is not None
        and current_top is not None
        and int(prior_top - current_top) == outstanding_decrease
    ):
        return {
            "state": LivePotState.UNCALLED_RETURN_SUPPORTED.value,
            "uncalled_return_chips": outstanding_decrease,
            "payout_chips": 0,
        }
    return {"state": LivePotState.UNRESOLVED.value, "reason": "not_a_conserved_sweep_or_return"}


@dataclass(frozen=True)
class PotSourceObservation:
    raw_text: str = ""
    parsed_chips: int | None = None
    confidence: float = 0.0

    @classmethod
    def from_values(
        cls,
        *,
        raw_text: Any = "",
        parsed_chips: Any = None,
        confidence: Any = 0.0,
    ) -> "PotSourceObservation":
        try:
            conf = max(0.0, min(1.0, float(confidence or 0.0)))
        except (TypeError, ValueError):
            conf = 0.0
        return cls(
            raw_text=str(raw_text or ""),
            parsed_chips=_chip_int(parsed_chips),
            confidence=conf,
        )

    def public(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "parsed_chips": self.parsed_chips,
            "confidence": float(self.confidence),
        }


def _evidence_source(top: int | None, center: int | None) -> PotEvidenceSource:
    """Describe available observations, never whether their values are equal.

    TOP and CENTER are independent semantic sources.  Equality is only expected
    after all street chips have been swept, so using it to choose a source is a
    category error.
    """

    if top is not None and center is not None:
        return PotEvidenceSource.BOTH
    if top is not None:
        return PotEvidenceSource.TOP
    if center is not None:
        return PotEvidenceSource.CENTER
    return PotEvidenceSource.MATH_ONLY


def reconcile_pot_chips(
    *,
    pot_math_expected_chips: Any,
    top: PotSourceObservation | None = None,
    center: PotSourceObservation | None = None,
    outstanding_bets_by_seat: Mapping[Any, Any] | None = None,
    outstanding_bets_known: bool | None = None,
    betting_round_closed: bool,
    hand_id: str | None = None,
    street: str | None = None,
) -> dict[str, Any]:
    """Reconcile PokerDom's collected center pot and live top pot.

    The top display includes bets still in front of seats; the center display
    does not.  Consequently these are deliberately *not* compared directly.
    ``pot_math_expected_chips`` remains a compatibility name for the expected
    live total supplied by older callers.
    """

    top_obs = top or PotSourceObservation()
    center_obs = center or PotSourceObservation()
    math = _chip_int(pot_math_expected_chips)
    top_chips = _chip_int(top_obs.parsed_chips)
    center_chips = _chip_int(center_obs.parsed_chips)
    outstanding: dict[str, int] = {}
    for seat, value in dict(outstanding_bets_by_seat or {}).items():
        parsed = _chip_int(value)
        if parsed is not None and parsed > 0:
            outstanding[str(seat)] = int(parsed)
    outstanding_total = sum(outstanding.values())
    computed_live = (
        int(center_chips + outstanding_total) if center_chips is not None else None
    )
    source = _evidence_source(top_chips, center_chips)
    # Passing a map (including {}) declares the current outstanding state.  A
    # missing map is deliberately *unknown* during an open betting round; the
    # difference between TOP and CENTER cannot itself be called an OCR error.
    outstanding_known = (
        outstanding_bets_by_seat is not None
        if outstanding_bets_known is None
        else bool(outstanding_bets_known)
    )
    live_relation_known = bool(betting_round_closed or outstanding_known)
    visual_agree = (
        top_chips == center_chips + outstanding_total
        if live_relation_known and top_chips is not None and center_chips is not None
        else None
    )
    top_status = PotReconciliationStatus.UNRESOLVED
    center_status = PotReconciliationStatus.UNRESOLVED
    diagnostics: list[dict[str, Any]] = []

    base: dict[str, Any] = {
        "hand_id": str(hand_id) if hand_id is not None else None,
        "street": str(street).upper() if street else None,
        "betting_round_closed": bool(betting_round_closed),
        "pot_math_expected_chips": math,
        "center_collected_pot_chips": center_chips,
        "top_live_pot_chips": top_chips,
        "known_outstanding_bets_by_seat": outstanding,
        "outstanding_bets_known": outstanding_known,
        "sum_outstanding_bets_chips": outstanding_total,
        "computed_top_live_pot_chips": computed_live,
        "top_difference_chips": (
            int(top_chips - computed_live)
            if top_chips is not None and computed_live is not None
            else None
        ),
        "pot_top_observed_chips": top_chips,
        "pot_top_confidence": float(top_obs.confidence),
        "pot_top_raw_text": top_obs.raw_text,
        "pot_center_observed_chips": center_chips,
        "pot_center_confidence": float(center_obs.confidence),
        "pot_center_raw_text": center_obs.raw_text,
        "pot_evidence_source": source.value,
        "visual_sources_agree": visual_agree,
        "visual_source_conflict": bool(visual_agree is False),
        "comparison_deferred": not live_relation_known,
        "ledger_overwritten": False,
        "invented_actions": False,
        "unit": "chips",
    }

    if math is None and computed_live is not None:
        math = computed_live
        base["pot_math_expected_chips"] = math

    if visual_agree is False:
        diagnostics.append(
            {
                "code": "POT_LIVE_RELATION_CONTRADICTED",
                "status": PotReconciliationStatus.CONTRADICTED.value,
                "top_observed_chips": top_chips,
                "center_observed_chips": center_chips,
                "known_outstanding_bets_chips": outstanding_total,
                "difference_chips": int(top_chips - center_chips - outstanding_total),
            }
        )

    if math is None:
        if top_chips is None and center_chips is None:
            status = PotReconciliationStatus.UNRESOLVED
        else:
            status = PotReconciliationStatus.DERIVED
            if top_chips is not None:
                top_status = PotReconciliationStatus.DERIVED
            if center_chips is not None:
                center_status = PotReconciliationStatus.DERIVED
        return {
            **base,
            "pot_reconciliation_status": status.value,
            "live_pot_state": LivePotState.UNRESOLVED.value,
            "pot_top_status": top_status.value,
            "pot_center_status": center_status.value,
            "difference_chips": (
                int(top_chips - computed_live)
                if top_chips is not None and computed_live is not None
                else None
            ),
            "diagnostics": diagnostics,
            "reason": "mathematical_pot_unavailable",
        }

    if top_chips is None and center_chips is None:
        return {
            **base,
            "pot_reconciliation_status": PotReconciliationStatus.DERIVED.value,
            "live_pot_state": LivePotState.UNRESOLVED.value,
            "pot_top_status": top_status.value,
            "pot_center_status": center_status.value,
            "difference_chips": None,
            "diagnostics": [],
            "reason": "mathematical_ledger_only",
        }

    # TOP is compared with the live ledger.  CENTER can only be compared with
    # that ledger after a sweep or when the caller has declared every visible
    # outstanding bet; an unknown open-round difference is not a conflict.
    expected_center = int(math - outstanding_total)
    top_matches = top_chips == math if top_chips is not None else None
    center_matches = (
        center_chips == expected_center
        if center_chips is not None and live_relation_known
        else None
    )
    if top_chips is not None:
        top_status = (
            PotReconciliationStatus.SUPPORTED
            if top_matches
            else PotReconciliationStatus.CONTRADICTED
        )
    if center_chips is not None and center_matches is not None:
        center_status = (
            PotReconciliationStatus.SUPPORTED
            if center_matches
            else PotReconciliationStatus.CONTRADICTED
        )

    # A self-consistent visual relation is valuable evidence, but it cannot
    # override a supplied independent ledger.  It becomes supporting evidence
    # when ``math`` was derived from that relation above.
    supported = bool(top_matches or center_matches)
    status = (
        PotReconciliationStatus.SUPPORTED
        if supported
        else PotReconciliationStatus.CONTRADICTED
    )
    representative_visual = top_chips if top_chips is not None else computed_live
    difference = (
        int(representative_visual - math)
        if representative_visual is not None
        else None
    )

    if top_chips is not None and not top_matches:
        diagnostics.append(
            {
                "code": "POT_TOP_CONTRADICTED",
                "status": PotReconciliationStatus.CONTRADICTED.value,
                "expected_math_chips": math,
                "observed_chips": top_chips,
                "difference_chips": int(top_chips - math),
            }
        )
    if center_chips is not None and center_matches is False:
        diagnostics.append(
            {
                "code": "POT_CENTER_CONTRADICTED",
                "status": PotReconciliationStatus.CONTRADICTED.value,
                "expected_math_chips": expected_center,
                "observed_chips": center_chips,
                "difference_chips": int(center_chips - math),
            }
        )
    if not supported:
        diagnostics.append(
            {
                "code": "POT_CONTRIBUTION_CONFLICT",
                "status": PotReconciliationStatus.CONTRADICTED.value,
                "expected_math_chips": math,
                "top_observed_chips": top_chips,
                "center_observed_chips": center_chips,
                "difference_chips": difference,
                "ledger_overwritten": False,
            }
        )

    return {
        **base,
        "pot_reconciliation_status": status.value,
        "live_pot_state": (
            LivePotState.LIVE_POT_SUPPORTED.value
            if visual_agree is True and outstanding_total > 0
            else LivePotState.POT_SWEEP_SUPPORTED.value
            if visual_agree is True and bool(betting_round_closed)
            else LivePotState.CENTER_SUPPORTED.value
            if center_matches is True and top_matches is not True
            else LivePotState.UNRESOLVED.value
        ),
        "pot_top_status": top_status.value,
        "pot_center_status": center_status.value,
        "difference_chips": difference,
        "diagnostics": diagnostics,
        "reason": "visual_math_agreement" if supported else "visual_math_conflict",
    }


def reconcile_pot_mapping(
    observation: Mapping[str, Any],
    *,
    pot_math_expected_chips: Any,
    betting_round_closed: bool,
    hand_id: str | None = None,
    street: str | None = None,
) -> dict[str, Any]:
    """Mapping adapter used by hand assembly/math diagnostics."""

    return reconcile_pot_chips(
        pot_math_expected_chips=pot_math_expected_chips,
        top=PotSourceObservation.from_values(
            raw_text=observation.get("pot_top_raw_text"),
            parsed_chips=observation.get("pot_top_observed_chips"),
            confidence=observation.get("pot_top_confidence"),
        ),
        center=PotSourceObservation.from_values(
            raw_text=observation.get("pot_center_raw_text"),
            parsed_chips=observation.get("pot_center_observed_chips"),
            confidence=observation.get("pot_center_confidence"),
        ),
        outstanding_bets_by_seat=observation.get("outstanding_bets_by_seat"),
        outstanding_bets_known=observation.get("outstanding_bets_known"),
        betting_round_closed=betting_round_closed,
        hand_id=hand_id,
        street=street,
    )


__all__ = [
    "LivePotState",
    "classify_live_pot_transition",
    "PotEvidenceSource",
    "PotReconciliationStatus",
    "PotSourceObservation",
    "expected_settled_pot_chips",
    "reconcile_pot_chips",
    "reconcile_pot_mapping",
]

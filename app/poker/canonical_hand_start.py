"""One semantic hand-start projection shared by betting, math, ledger and Rules.

This module is deliberately not a forced-bet resolver.  HandAssembler resolves
the available production evidence first; this module freezes that result,
describes its stack semantics and provides one adapter for every consumer.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, MutableMapping, Sequence

from app.poker.forced_blinds import (
    BlindObservation,
    BlindValidationConfig,
    is_valid_blind_value,
    resolve_forced_blinds,
)


CANONICAL_HAND_START_VERSION = "canonical_hand_start.v1"
FORCED_BET_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}


def _clockwise_after(anchor: int, seats: Sequence[int]) -> list[int]:
    cycle = sorted({int(seat) for seat in seats})
    return [seat for seat in cycle if seat > int(anchor)] + [
        seat for seat in cycle if seat <= int(anchor)
    ]


def _derive_button_seat(
    *, active_seats: Sequence[int], sb_seat: int | None
) -> int | None:
    cycle = sorted({int(seat) for seat in active_seats})
    if sb_seat is None or len(cycle) < 2:
        return None
    if len(cycle) == 2 and int(sb_seat) in cycle:
        return int(sb_seat)
    earlier = [seat for seat in cycle if seat < int(sb_seat)]
    return int(earlier[-1] if earlier else cycle[-1])


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_keyed(value: Any) -> dict[int, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {
        int(key): row
        for key, row in value.items()
        if _safe_int(key) is not None
    }


def _semantic_fingerprint(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_hand_start_content_fingerprint(state: Mapping[str, Any]) -> str:
    """Fingerprint the semantic content using the one canonical algorithm."""

    payload = deepcopy(dict(state))
    payload.pop("fingerprint", None)
    return _semantic_fingerprint(payload)


def canonical_hand_start_integrity(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return the stored/computed fingerprint invariant for a start state."""

    stored = str(state.get("fingerprint") or "") or None
    computed = canonical_hand_start_content_fingerprint(state)
    return {
        "valid": bool(stored and stored == computed),
        "stored_fingerprint": stored,
        "computed_fingerprint": computed,
    }


def _require_canonical_hand_start_integrity(state: Mapping[str, Any]) -> None:
    integrity = canonical_hand_start_integrity(state)
    if not integrity["valid"]:
        raise ValueError(
            "canonical_hand_start_state fingerprint integrity violation: "
            f"stored={integrity['stored_fingerprint']} "
            f"computed={integrity['computed_fingerprint']}"
        )


def _blind_resolution_evidence(
    hand: Mapping[str, Any],
    event_type: str,
    amount: int | None,
) -> dict[str, Any] | None:
    if amount is None:
        return None
    resolution = (
        hand.get("blind_resolution")
        if isinstance(hand.get("blind_resolution"), Mapping)
        else {}
    )
    evidence_key = (
        "small_blind_evidence"
        if event_type == "posts_small_blind"
        else "big_blind_evidence"
    )
    evidence = resolution.get(evidence_key)
    if not isinstance(evidence, Mapping):
        return None
    value = _safe_int(evidence.get("value"))
    state = str(evidence.get("state") or "").strip().lower()
    if value != int(amount) or not bool(evidence.get("trusted")):
        return None
    if state not in {"observed", "structurally_inferred"}:
        return None
    if state == "structurally_inferred" and not (
        evidence.get("confirmed_ratio_source")
        or resolution.get("confirmed_ratio_source")
    ):
        return None
    return deepcopy(dict(evidence))


def _nested_blind_evidence(row: Mapping[str, Any]) -> dict[str, Any]:
    for key in ("blind_evidence", "blind_validation", "blind_observation"):
        value = row.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _blind_observation_verdict(
    row: Mapping[str, Any],
    *,
    event_type: str,
    amount: int,
    actor: str,
    seat_map: Mapping[int, str],
    explicit_trusted: bool = False,
    explicit_independent: bool = False,
    confidence_override: float | None = None,
) -> dict[str, Any]:
    evidence = _nested_blind_evidence(row)
    source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    raw_text = str(
        source.get("raw_line")
        or row.get("raw_line")
        or evidence.get("raw_text")
        or ""
    )
    pattern = str(row.get("pattern_name") or evidence.get("pattern_name") or "")
    confidence = confidence_override
    if confidence is None:
        confidence = _safe_float(evidence.get("confidence"))
    if confidence is None:
        confidence = _safe_float(row.get("parse_confidence"))
    confidence = float(confidence or 0.0)
    raw_amount_is_independent = bool(
        str(int(amount)) in raw_text and "contextual" not in pattern.lower()
    )
    normalized_amount_is_independent = bool(
        _safe_int(row.get("normalized_amount_candidate")) == int(amount)
        and "pattern" in str(row.get("amount_resolution_source") or "").lower()
        and "contextual" not in pattern.lower()
    )
    independent = bool(
        explicit_independent
        or evidence.get("independent_evidence")
        or row.get("independent_evidence")
        or raw_amount_is_independent
        or normalized_amount_is_independent
    )
    trusted = bool(
        explicit_trusted
        or evidence.get("trusted")
        or row.get("blind_observation_trusted")
    )
    nearby = tuple(
        str(value)
        for value in (
            list(seat_map.values())
            + list(evidence.get("nearby_text") or [])
        )
        if str(value or "").strip()
    )
    result = resolve_forced_blinds(
        [
            BlindObservation(
                kind=(
                    "small_blind"
                    if event_type == "posts_small_blind"
                    else "big_blind"
                ),
                value=int(amount),
                evidence_type="actual_post",
                confidence=confidence,
                trusted=trusted,
                source=str(evidence.get("source") or "canonical_hand_start"),
                raw_text=raw_text or None,
                actor=actor or None,
                source_frame_index=_safe_int(source.get("source_frame_index")),
                source_roi=str(
                    evidence.get("source_roi") or source.get("source_roi") or ""
                )
                or None,
                independent_evidence=independent,
                nearby_text=nearby,
            )
        ]
    )
    evaluated = list(result.get("observations") or [])
    return dict(evaluated[0]) if evaluated else {}


def _trustworthy_blind_verdict(
    verdict: Mapping[str, Any], amount: int
) -> dict[str, Any] | None:
    if verdict.get("state") == "observed":
        return deepcopy(dict(verdict))
    cfg = BlindValidationConfig()
    reasons = {str(value) for value in verdict.get("reasons") or []}
    independent = bool(verdict.get("independent_evidence"))
    independently_trusted = bool(verdict.get("trusted"))
    contamination_allowed = bool(
        not verdict.get("contamination_suspected") or independent
    )
    lattice_only_rejection = bool(reasons and reasons <= {"invalid_blind_level"})
    if not (
        0 < int(amount) <= int(cfg.max_blind)
        and independently_trusted
        and independent
        and contamination_allowed
        and lattice_only_rejection
    ):
        return None
    accepted = deepcopy(dict(verdict))
    accepted["state"] = "observed"
    accepted["trust_override"] = (
        "trusted_independent_evidence_over_defensive_level_lattice"
    )
    return accepted


def _trusted_table_roi_verdict(
    hand: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    event_type: str,
    seat: int,
    amount: int,
    actor: str,
    seat_map: Mapping[int, str],
) -> dict[str, Any] | None:
    reason = str(row.get("inferred_reason") or "").lower()
    evidence = _nested_blind_evidence(row)
    explicit_table_source = bool(
        ("anchor" in reason or "roi" in reason)
        and (
            evidence.get("independent_evidence")
            or row.get("independent_evidence")
        )
    )
    confidence = max(
        float(_safe_float(evidence.get("confidence")) or 0.0),
        float(_safe_float(row.get("parse_confidence")) or 0.0),
    )

    anchors = (
        hand.get("table_anchor_signals")
        if isinstance(hand.get("table_anchor_signals"), Mapping)
        else {}
    )
    role_seat_key = "sb_seat" if event_type == "posts_small_blind" else "bb_seat"
    role_seat = _safe_int(anchors.get(role_seat_key))
    amounts = _int_keyed(anchors.get("bet_amount_by_seat"))
    amount_confidence = _int_keyed(
        anchors.get("bet_amount_confidence_by_seat")
    )
    issues = {str(value) for value in anchors.get("issues") or []}
    matched_anchor = bool(
        role_seat == int(seat)
        and _safe_int(amounts.get(int(seat))) == int(amount)
        and not any(
            issue == f"conflicting_bet_amount_anchor:seat{int(seat)}"
            for issue in issues
        )
    )
    if matched_anchor:
        confidence = max(
            confidence,
            float(_safe_float(amount_confidence.get(int(seat))) or 0.0),
        )
    if not explicit_table_source and not matched_anchor:
        return None
    verdict = _blind_observation_verdict(
        row,
        event_type=event_type,
        amount=amount,
        actor=actor,
        seat_map=seat_map,
        explicit_trusted=bool(evidence.get("trusted")),
        explicit_independent=True,
        confidence_override=confidence,
    )
    return _trustworthy_blind_verdict(verdict, amount)


def _forced_provenance(
    hand: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    event_type: str,
    seat: int,
    amount: int | None,
    actor: str,
    seat_map: Mapping[int, str],
    compatibility_only: bool,
) -> tuple[str, int, float | None, dict[str, Any]]:
    confidence = _safe_float(row.get("parse_confidence"))
    reason = str(row.get("inferred_reason") or "").lower()
    resolution = str(row.get("blind_resolution_state") or "").lower()
    mandatory_auto_post = bool(
        event_type in {"posts_small_blind", "posts_big_blind"}
        and row.get("inferred")
        and row.get("mandatory_auto_post")
        and (
            row.get("nominal_blind_role_confirmed")
            or row.get("rotation_confirmed")
        )
        and row.get("occupied_blind_role_confirmed")
        and str(row.get("room_profile") or "").lower() == "pokerdom_mtt"
    )
    if mandatory_auto_post:
        return (
            "MANDATORY_OCCUPIED_BLIND_AUTO_POST_DERIVED",
            320,
            confidence,
            {
                "state": "confirmed",
                "mandatory_auto_post": True,
                "nominal_blind_role_confirmed": True,
                "rotation_confirmed": bool(row.get("rotation_confirmed")),
                "occupied_blind_role_confirmed": True,
                "amount_resolved": amount is not None,
            },
        )
    if event_type == "posts_ante":
        if not bool(row.get("inferred")):
            return "DIRECT_OBSERVATION", 500, confidence, {"state": "observed"}
        recovery_provenance = str(
            row.get("ante_recovery_provenance") or ""
        ).strip()
        if recovery_provenance in {
            "DERIVED_FROM_SAME_HAND_ANTE",
            "DERIVED_FROM_LEVEL",
            "DERIVED_FROM_STACK_DELTA",
            "DERIVED_FROM_ANTE_POOL",
            "DERIVED_FROM_FORCED_BET_MATH",
        }:
            return (
                recovery_provenance,
                400,
                confidence,
                {
                    "state": "derived",
                    "sources": list(row.get("ante_recovery_sources") or []),
                    "evidence_intersection": True,
                },
            )
        if "anchor" in reason or "roi" in reason:
            return "TABLE_ANCHOR_DERIVED", 400, confidence, {"state": "derived"}
        if "rotation" in reason or "actor_order" in reason:
            return "POSITION_ROTATION_DERIVED", 300, confidence, {"state": "derived"}
        if "structure" in reason:
            return "CONFIRMED_BLIND_STRUCTURE_DERIVED", 250, confidence, {"state": "derived"}
        return "MATHEMATICAL_DERIVATION", 200, confidence, {"state": "derived"}

    if amount is None:
        return "UNRESOLVED_BLIND_CLAIM", 0, confidence, {"state": "rejected"}

    resolved_evidence = _blind_resolution_evidence(hand, event_type, amount)
    if not bool(row.get("inferred")):
        verdict = _blind_observation_verdict(
            row,
            event_type=event_type,
            amount=amount,
            actor=actor,
            seat_map=seat_map,
            explicit_trusted=bool(
                resolved_evidence
                and str(resolved_evidence.get("state") or "").lower() == "observed"
            ),
        )
        trusted_verdict = _trustworthy_blind_verdict(verdict, amount)
        if trusted_verdict is not None:
            return (
                "DIRECT_OBSERVATION",
                500,
                _safe_float(trusted_verdict.get("confidence")),
                trusted_verdict,
            )
        if compatibility_only and confidence is None:
            return (
                "LEGACY_FORCED_EVENT_COMPATIBILITY_ONLY",
                100,
                None,
                {"state": "compatibility_only", "trusted": False},
            )
        return "UNTRUSTED_DIRECT_OBSERVATION", 0, confidence, verdict

    table_verdict = _trusted_table_roi_verdict(
        hand,
        row,
        event_type=event_type,
        seat=seat,
        amount=amount,
        actor=actor,
        seat_map=seat_map,
    )
    if table_verdict is not None:
        return (
            "TABLE_ANCHOR_DERIVED",
            400,
            _safe_float(table_verdict.get("confidence")),
            table_verdict,
        )

    evidence = _nested_blind_evidence(row)
    rotation_confirmed = bool(
        row.get("rotation_confirmed")
        or evidence.get("rotation_confirmed")
        or (
            reason.startswith("safe_blind_rotation_from_known_")
            and reason.endswith("_and_active_seats")
        )
    )
    if ("rotation" in reason or "actor_order" in reason) and rotation_confirmed:
        return "POSITION_ROTATION_DERIVED", 300, confidence, {"state": "confirmed"}
    if (
        resolution == "structurally_inferred"
        and resolved_evidence is not None
        and str(resolved_evidence.get("state") or "").lower()
        == "structurally_inferred"
    ):
        return (
            "CONFIRMED_BLIND_STRUCTURE_DERIVED",
            250,
            confidence,
            resolved_evidence,
        )
    if bool(
        row.get("mathematical_derivation_confirmed")
        or evidence.get("mathematical_derivation_confirmed")
    ):
        return "MATHEMATICAL_DERIVATION", 200, confidence, {"state": "confirmed"}
    if compatibility_only and confidence is None:
        return (
            "LEGACY_INFERRED_FORCED_EVENT_COMPATIBILITY_ONLY",
            100,
            None,
            {"state": "compatibility_only", "trusted": False},
        )
    return "UNRESOLVED_BLIND_CLAIM", 0, confidence, {"state": "rejected"}


def _trusted_non_event_blind_provenance(
    hand: Mapping[str, Any],
    *,
    event_type: str,
    seat: int | None,
    amount: int | None,
    seat_map: Mapping[int, str],
) -> tuple[str, float | None] | None:
    resolved_evidence = _blind_resolution_evidence(hand, event_type, amount)
    if resolved_evidence is not None:
        if (
            str(resolved_evidence.get("state") or "").lower()
            == "structurally_inferred"
        ):
            return "CONFIRMED_BLIND_STRUCTURE_DERIVED", _safe_float(
                resolved_evidence.get("confidence")
            )
        return "TRUSTED_BLIND_RESOLUTION", _safe_float(
            resolved_evidence.get("confidence")
        )
    if seat is None or amount is None:
        return None
    anchors = (
        hand.get("table_anchor_signals")
        if isinstance(hand.get("table_anchor_signals"), Mapping)
        else {}
    )
    anchor_confidence = _safe_float(
        _int_keyed(anchors.get("bet_amount_confidence_by_seat")).get(int(seat))
    )
    verdict = _trusted_table_roi_verdict(
        hand,
        {
            "inferred": True,
            "inferred_reason": "table_roi_anchor",
            "parse_confidence": anchor_confidence,
            "independent_evidence": True,
        },
        event_type=event_type,
        seat=int(seat),
        amount=int(amount),
        actor=str(seat_map.get(int(seat)) or ""),
        seat_map=seat_map,
    )
    if verdict is None:
        return None
    return "TABLE_ANCHOR_DERIVED", _safe_float(verdict.get("confidence"))


def _forced_identity(
    row: Mapping[str, Any],
    *,
    seat_by_player: Mapping[str, int],
    ordinal: int,
) -> tuple[Any, ...]:
    event_type = str(row.get("event_type") or "").strip().lower()
    actor = str(row.get("actor") or "").strip()
    seat = _safe_int(row.get("actor_seat"))
    if seat is None and actor:
        seat = _safe_int(seat_by_player.get(actor))
    if event_type in {"posts_small_blind", "posts_big_blind"}:
        return event_type, seat if seat is not None else actor or "UNBOUND"
    if seat is not None or actor:
        return event_type, seat if seat is not None else actor
    source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    occurrence = (
        source.get("chip_occurrence_id")
        or source.get("occurrence_id")
        or source.get("line_hash")
        or source.get("event_index")
        or ordinal
    )
    return event_type, "UNBOUND", str(occurrence)


def _select_forced_bets(
    hand: Mapping[str, Any],
    *,
    seat_map: Mapping[int, str],
    compatibility_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    seat_by_player = {player: seat for seat, player in seat_map.items()}
    raw_identities = (
        hand.get("identity_by_seat")
        if isinstance(hand.get("identity_by_seat"), Mapping)
        else {}
    )
    identity_by_seat: dict[int, dict[str, Any]] = {}
    for raw_seat, raw_identity in dict(raw_identities or {}).items():
        seat = _safe_int(raw_seat)
        identity = (
            dict(raw_identity)
            if isinstance(raw_identity, Mapping)
            else {"actor": raw_identity, "status": "RESOLVED"}
        )
        if (
            seat is not None
            and str(identity.get("status") or "RESOLVED").upper() == "RESOLVED"
            and str(identity.get("actor") or "").strip()
        ):
            identity_by_seat[int(seat)] = identity
    candidates: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    contradictions: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    epoch = str(
        hand.get("authoritative_epoch_id")
        or hand.get("epoch_id")
        or hand.get("hand_id")
        or "unknown"
    )

    forced_source_rows = list(hand.get("forced_bets") or [])
    if not forced_source_rows and isinstance(hand.get("hh_like_canonical_order"), list):
        forced_source_rows = [
            row.get("event")
            for row in hand.get("hh_like_canonical_order") or []
            if isinstance(row, Mapping)
            and isinstance(row.get("event"), Mapping)
            and str((row.get("event") or {}).get("event_type") or "").lower()
            in FORCED_BET_TYPES
        ]

    for ordinal, raw in enumerate(forced_source_rows):
        if not isinstance(raw, Mapping):
            continue
        row = deepcopy(dict(raw))
        event_type = str(row.get("event_type") or "").strip().lower()
        if event_type not in FORCED_BET_TYPES:
            continue
        actor = str(row.get("actor") or "").strip()
        seat = _safe_int(row.get("actor_seat"))
        if seat is None and actor:
            seat = _safe_int(seat_by_player.get(actor))
        identity = identity_by_seat.get(int(seat)) if seat is not None else None
        if not actor and identity is not None:
            actor = str(identity.get("actor") or "").strip()
            row["identity_provenance"] = str(
                identity.get("provenance") or "RESOLVED_IDENTITY"
            )
            row["identity_confidence"] = _safe_float(identity.get("confidence"))
            row["actor_resolved"] = True
        elif not actor and seat is not None:
            row["identity_provenance"] = str(
                row.get("identity_provenance") or "UNRESOLVED_IDENTITY"
            )
            row["actor_resolved"] = False
        amount = _safe_int(row.get("amount"))
        identity = _forced_identity(
            row,
            seat_by_player=seat_by_player,
            ordinal=ordinal,
        )
        mandatory_auto_post = bool(
            event_type in {"posts_small_blind", "posts_big_blind"}
            and row.get("inferred")
            and row.get("mandatory_auto_post")
            and (
                row.get("nominal_blind_role_confirmed")
                or row.get("rotation_confirmed")
            )
            and row.get("occupied_blind_role_confirmed")
            and str(row.get("room_profile") or "").lower() == "pokerdom_mtt"
        )
        accepted_physical_event = bool(
            (
                (amount is not None and amount > 0)
                or (
                    mandatory_auto_post
                    and (amount is None or amount >= 0)
                )
            )
            and seat is not None
        )
        if not accepted_physical_event:
            unresolved.append(
                {
                    "field": "forced_bet",
                    "event_type": event_type,
                    "actor": actor or None,
                    "seat": seat,
                    "amount": amount,
                    "reason": "forced_bet_actor_seat_or_amount_unresolved",
                    "source_ordinal": ordinal,
                }
            )
            continue

        if not actor:
            unresolved.append(
                {
                    "field": "forced_bet_actor_identity",
                    "event_type": event_type,
                    "actor": None,
                    "seat": int(seat),
                    "amount": amount,
                    "reason": "seat_bound_event_preserved_identity_unresolved",
                    "source_ordinal": ordinal,
                }
            )

        provenance, authority_rank, confidence, trust_evidence = _forced_provenance(
            hand,
            row,
            event_type=event_type,
            seat=int(seat),
            amount=amount,
            actor=actor or "",
            seat_map=seat_map,
            compatibility_only=compatibility_only,
        )

        stable_payload = "|".join(
            (epoch, event_type, str(int(seat)), str(amount))
        )
        candidate = {
            **row,
            "event_type": event_type,
            "actor": actor or None,
            "actor_seat": int(seat),
            "amount": amount,
            "canonical_provenance": provenance,
            "canonical_authority_rank": int(authority_rank),
            "canonical_confidence": confidence,
            "canonical_trust_state": str(
                trust_evidence.get("state") or "UNRESOLVED"
            ).upper(),
            "canonical_forced_bet_id": (
                "start-forced:"
                + hashlib.sha256(stable_payload.encode("utf-8")).hexdigest()
            ),
            "canonical_start_authoritative": bool(authority_rank >= 200),
            "_canonical_source_ordinal": ordinal,
        }
        candidates.setdefault(identity, []).append(candidate)

    selected: dict[tuple[Any, ...], dict[str, Any]] = {}
    for identity, rows in candidates.items():
        best_by_amount: dict[int | None, dict[str, Any]] = {}
        for row in rows:
            amount = _safe_int(row.get("amount"))
            strength = (
                int(row.get("canonical_authority_rank") or 0),
                float(row.get("canonical_confidence") or -1.0),
            )
            previous = best_by_amount.get(amount)
            previous_strength = (
                int(previous.get("canonical_authority_rank") or 0),
                float(previous.get("canonical_confidence") or -1.0),
            ) if previous is not None else (-1, -1.0)
            if previous is None or strength > previous_strength:
                best_by_amount[amount] = row

        ranked = sorted(
            best_by_amount.values(),
            key=lambda row: (
                int(row.get("canonical_authority_rank") or 0),
                float(row.get("canonical_confidence") or -1.0),
            ),
            reverse=True,
        )
        winner = ranked[0]
        if int(winner.get("canonical_authority_rank") or 0) <= 0:
            amounts = sorted(
                (_safe_int(row.get("amount")) for row in ranked),
                key=lambda value: (value is None, int(value or 0)),
            )
            contradictions.append(
                {
                    "field": "forced_bet_amount",
                    "identity": list(identity),
                    "accepted_amount": None,
                    "candidate_amounts": amounts,
                    "candidate_provenance": sorted(
                        {
                            str(row.get("canonical_provenance") or "UNKNOWN")
                            for row in ranked
                        }
                    ),
                    "reason": "forced_bet_claims_fail_trust_contract",
                }
            )
            unresolved.append(
                {
                    "field": "forced_bet_amount",
                    "identity": list(identity),
                    "candidate_amounts": amounts,
                    "reason": "blind_evidence_untrusted",
                }
            )
            continue
        winner_strength = (
            int(winner.get("canonical_authority_rank") or 0),
            float(winner.get("canonical_confidence") or -1.0),
        )
        equally_authoritative = [
            row
            for row in ranked
            if (
                int(row.get("canonical_authority_rank") or 0),
                float(row.get("canonical_confidence") or -1.0),
            )
            == winner_strength
        ]
        if len(equally_authoritative) > 1:
            amounts = sorted(
                (_safe_int(row.get("amount")) for row in equally_authoritative),
                key=lambda value: (value is None, int(value or 0)),
            )
            contradictions.append(
                {
                    "field": "forced_bet_amount",
                    "identity": list(identity),
                    "accepted_amount": None,
                    "candidate_amounts": amounts,
                    "candidate_provenance": sorted(
                        {
                            str(row.get("canonical_provenance") or "UNKNOWN")
                            for row in equally_authoritative
                        }
                    ),
                    "reason": "equally_authoritative_forced_bet_conflict",
                }
            )
            unresolved.append(
                {
                    "field": "forced_bet_amount",
                    "identity": list(identity),
                    "candidate_amounts": amounts,
                    "reason": "equally_authoritative_conflict_remains_unresolved",
                }
            )
            continue

        selected[identity] = winner
        for rejected in ranked[1:]:
            contradictions.append(
                {
                    "field": "forced_bet_amount",
                    "identity": list(identity),
                    "accepted_amount": _safe_int(winner.get("amount")),
                    "rejected_amount": _safe_int(rejected.get("amount")),
                    "accepted_provenance": winner.get("canonical_provenance"),
                    "rejected_provenance": rejected.get("canonical_provenance"),
                    "reason": "stronger_forced_bet_evidence_wins",
                }
            )

    forced = sorted(
        selected.values(),
        key=lambda row: (
            {"posts_ante": 0, "posts_small_blind": 1, "posts_big_blind": 2}.get(
                str(row.get("event_type") or ""), 9
            ),
            int(row.get("_canonical_source_ordinal") or 0),
        ),
    )
    for row in forced:
        row.pop("_canonical_source_ordinal", None)
    return forced, contradictions, unresolved


def build_canonical_hand_start_state(
    hand: Mapping[str, Any],
    *,
    _compatibility_only: bool = False,
) -> dict[str, Any]:
    """Project already-resolved hand-start evidence without deriving new bets."""

    seat_map = {
        int(seat): str(player).strip()
        for seat, player in dict(hand.get("seat_map") or {}).items()
        if _safe_int(seat) is not None and str(player or "").strip()
    }
    seat_by_player = {player: seat for seat, player in seat_map.items()}
    forced, contradictions, unresolved = _select_forced_bets(
        hand,
        seat_map=seat_map,
        compatibility_only=_compatibility_only,
    )
    normalization = (
        dict(hand.get("starting_stack_normalization") or {})
        if isinstance(hand.get("starting_stack_normalization"), Mapping)
        else {}
    )
    normalization_seats = {
        seat: dict(row)
        for seat, row in _int_keyed(normalization.get("seats")).items()
        if isinstance(row, Mapping)
    }
    baseline = (
        dict(hand.get("hand_start_stack_baseline") or {})
        if isinstance(hand.get("hand_start_stack_baseline"), Mapping)
        else {}
    )
    baseline_seats = {
        seat: dict(row)
        for seat, row in _int_keyed(baseline.get("seats")).items()
        if isinstance(row, Mapping)
    }
    start_values = {
        str(actor): _safe_int(value)
        for actor, value in dict(hand.get("starting_stacks") or {}).items()
        if str(actor or "").strip()
    }
    explicit_active = {
        str(player).strip()
        for player in hand.get("active_players_at_hand_start") or []
        if str(player or "").strip()
    }
    if not explicit_active:
        explicit_active = set(seat_map.values())
    sitout_players = {
        seat_map[seat]
        for seat, row in normalization_seats.items()
        if seat in seat_map
        and str(row.get("seat_state") or "").upper() == "SITOUT"
    }
    internal_start = (
        hand.get("_internal") if isinstance(hand.get("_internal"), Mapping) else {}
    )
    sitout_players.update(
        str(player).strip()
        for player in (
            hand.get("sitting_out_players_at_hand_start")
            or internal_start.get("sitting_out_players")
            or []
        )
        if str(player or "").strip() in seat_by_player
    )
    # SITOUT is an occupied hand-start seat, not an empty seat.  Keep it in
    # positional/forced-bet participants while ``voluntary_responder`` below
    # remains false.
    explicit_active.update(sitout_players)

    def blind_payload(event_type: str, legacy_key: str) -> dict[str, Any]:
        event = next(
            (row for row in forced if row.get("event_type") == event_type),
            None,
        )
        internal = hand.get("_internal") if isinstance(hand.get("_internal"), Mapping) else {}
        internal_key = "sb_seat" if event_type == "posts_small_blind" else "bb_seat"
        seat = _safe_int(event.get("actor_seat")) if event is not None else _safe_int(internal.get(internal_key))
        actual_contribution = (
            _safe_int(event.get("amount")) if event is not None else None
        )
        blinds = hand.get("blinds") if isinstance(hand.get("blinds"), Mapping) else {}
        legacy_amount = _safe_int(blinds.get(legacy_key))
        event_actor = (
            str(event.get("actor") or "").strip() if event is not None else ""
        )
        event_position = (
            next(
                (
                    index
                    for index, row in enumerate(forced)
                    if row is event
                ),
                None,
            )
            if event is not None
            else None
        )
        prior_actor_forced_contribution = bool(
            event_position is not None
            and any(
                str(row.get("actor") or "").strip() == event_actor
                for row in forced[: int(event_position)]
            )
        )
        other_actor_forced_claim = bool(
            event is not None
            and any(
                isinstance(row, Mapping)
                and str(row.get("actor") or "").strip() == event_actor
                and str(row.get("event_type") or "").strip().lower()
                in FORCED_BET_TYPES
                and str(row.get("event_type") or "").strip().lower()
                != event_type
                for row in hand.get("forced_bets") or []
            )
        )
        stack_before_blind = (
            _safe_int(event.get("stack_before_action"))
            if event is not None
            else None
        )
        stack_after_blind = (
            _safe_int(event.get("stack_after_action"))
            if event is not None
            else None
        )
        stack_proof_source = "forced_event_transactional_stack"
        if (
            event is not None
            and stack_before_blind is None
            and stack_after_blind is None
            and not prior_actor_forced_contribution
            and not other_actor_forced_claim
            and actual_contribution is not None
        ):
            # Compatibility-only equivalence for canonical callers that do not
            # carry HandAssembler ledger annotations: when this blind is the
            # actor's first forced debit, the hand-start stack is also the stack
            # immediately before the blind.  Any prior ante/forced row closes
            # this path.
            first_forced_stack = _safe_int(start_values.get(event_actor))
            if (
                first_forced_stack is not None
                and int(first_forced_stack) >= int(actual_contribution)
            ):
                stack_before_blind = int(first_forced_stack)
                stack_after_blind = int(first_forced_stack) - int(
                    actual_contribution
                )
                stack_proof_source = "hand_start_equals_first_forced_pre_stack"
        # Only the transactional state immediately around this blind can prove
        # that the debit was a full post.  A hand-start stack may still include
        # chips that an earlier ante (or another forced contribution) consumes.
        # The actual post also remains subject to the shared level validator.
        full_post_level_proven = bool(
            actual_contribution is not None
            and stack_before_blind is not None
            and stack_after_blind is not None
            and not bool(event.get("stack_update_uncertain"))
            and int(stack_before_blind) > int(actual_contribution)
            and int(stack_after_blind)
            == int(stack_before_blind) - int(actual_contribution)
            and int(stack_after_blind) > 0
            and is_valid_blind_value(actual_contribution)
        )
        level_amount: int | None = None
        level_provenance: str | None = None
        non_event_provenance: str | None = None
        non_event_confidence: float | None = None
        trusted_non_event = _trusted_non_event_blind_provenance(
            hand,
            event_type=event_type,
            seat=seat,
            amount=legacy_amount,
            seat_map=seat_map,
        )
        if trusted_non_event is not None:
            level_amount = legacy_amount
            non_event_provenance, non_event_confidence = trusted_non_event
            level_provenance = non_event_provenance
        elif full_post_level_proven:
            level_amount = int(actual_contribution)
            level_provenance = (
                "IMMEDIATE_PRE_BLIND_STACK_PROVES_FULL_POST"
                if stack_proof_source == "forced_event_transactional_stack"
                else "FIRST_FORCED_POST_HAND_START_EQUIVALENCE"
            )
        elif (
            event is not None
            and actual_contribution is not None
            and legacy_amount == actual_contribution
            and is_valid_blind_value(actual_contribution)
        ):
            # Equality is usable only after the shared blind-level validator
            # accepts the value.  The physical post remains valid evidence even
            # when its number cannot be promoted to a nominal level.
            level_amount = int(actual_contribution)
            level_provenance = "FULL_POST_MATCHES_LEVEL"
        elif legacy_amount is not None and _compatibility_only:
            level_amount = legacy_amount
            non_event_provenance = "LEGACY_BLIND_FIELD_COMPATIBILITY_ONLY"
            level_provenance = non_event_provenance
        elif legacy_amount is not None:
            unresolved.append(
                {
                    "field": f"{legacy_key}.level_amount",
                    "amount": int(legacy_amount),
                    "reason": "legacy_blind_amount_ignored_without_trust",
                }
            )
        provenance = (
            str(event.get("canonical_provenance"))
            if event is not None
            else non_event_provenance
            if non_event_provenance is not None
            else "UNRESOLVED"
        )
        confidence = (
            event.get("canonical_confidence")
            if event is not None
            else non_event_confidence
        )
        posted = bool(event is not None)
        mandatory_auto_post = bool(
            event is not None and event.get("mandatory_auto_post")
        )
        posting_actor = (
            str(event.get("actor") or "").strip() or None
            if event is not None
            else None
        )
        dead_small_blind_supported = bool(
            event_type == "posts_small_blind"
            and str(
                (hand.get("dead_small_blind_evidence") or {}).get("status")
                or ""
            ).upper()
            == "SUPPORTED"
        )
        forced_contribution = (
            int(actual_contribution)
            if actual_contribution is not None
            else 0
            if dead_small_blind_supported
            else None
        )
        posting_state = (
            "CONFIRMED_AUTO_POST_AMOUNT_UNRESOLVED"
            if posted and mandatory_auto_post and actual_contribution is None
            else "CONFIRMED_AUTO_POST"
            if posted and mandatory_auto_post
            else "POSTED"
            if posted
            else "CONFIRMED_NOT_POSTED_DEAD_SMALL_BLIND"
            if dead_small_blind_supported
            else "UNRESOLVED"
        )
        return {
            "seat": seat,
            "actor": posting_actor,
            "seat_occupant": (
                seat_map.get(int(seat)) if seat is not None else None
            ),
            # ``amount`` remains a compatibility alias for the nominal level.
            # The physical debit lives only in ``forced_contribution``.
            "amount": level_amount,
            "level_amount": level_amount,
            "posted": posted,
            "posting_state": posting_state,
            "posting_actor": posting_actor,
            "forced_contribution": forced_contribution,
            "actual_post_amount": actual_contribution,
            "provenance": provenance,
            "level_provenance": level_provenance or "UNRESOLVED",
            "confidence": confidence,
            "authoritative": bool(
                (
                    event is not None
                    and event.get("canonical_start_authoritative")
                )
                or (
                    non_event_provenance is not None
                    and non_event_provenance
                    != "LEGACY_BLIND_FIELD_COMPATIBILITY_ONLY"
                )
            ),
            "forced_bet_id": (
                event.get("canonical_forced_bet_id") if event is not None else None
            ),
        }

    small_blind = blind_payload("posts_small_blind", "small_blind")
    big_blind = blind_payload("posts_big_blind", "big_blind")

    for blind_name, blind in (
        ("small_blind", small_blind),
        ("big_blind", big_blind),
    ):
        actual = _safe_int(blind.get("actual_post_amount"))
        level = _safe_int(blind.get("level_amount"))
        if actual is not None and level is not None and actual > level:
            contradictions.append(
                {
                    "field": f"{blind_name}.forced_contribution",
                    "seat": _safe_int(blind.get("seat")),
                    "actor": blind.get("actor"),
                    "actual_contribution": int(actual),
                    "nominal_level": int(level),
                    "reason": "actual_blind_contribution_exceeds_nominal_level",
                }
            )

    contribution_by_seat: dict[int, int | None] = {seat: 0 for seat in seat_map}
    contribution_by_player: dict[str, int | None] = {
        player: 0 for player in seat_map.values()
    }
    for row in forced:
        seat = int(row["actor_seat"])
        actor = str(row.get("actor") or "").strip()
        amount = _safe_int(row.get("amount"))
        if amount is None:
            continue
        contribution_by_seat[seat] = int(contribution_by_seat.get(seat, 0)) + amount
        if actor:
            contribution_by_player[actor] = int(
                contribution_by_player.get(actor, 0)
            ) + amount
    unresolved_personal_antes: list[dict[str, Any]] = []
    for raw in hand.get("forced_bets") or []:
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("event_type") or "").strip().lower() != "posts_ante":
            continue
        if _safe_int(raw.get("amount")) is not None:
            continue
        actor = str(raw.get("actor") or "").strip()
        seat = _safe_int(raw.get("actor_seat"))
        if seat is None and actor:
            seat = _safe_int(seat_by_player.get(actor))
        if not actor or seat is None or seat_map.get(int(seat)) != actor:
            continue
        contribution_by_seat[int(seat)] = None
        contribution_by_player[actor] = None
        unresolved_row = {
            "field": "ante.forced_contribution",
            "seat": int(seat),
            "actor": actor,
            "reason": str(
                raw.get("ante_recovery_reason")
                or "personal_ante_amount_unresolved_after_local_recovery"
            ),
        }
        unresolved_personal_antes.append(unresolved_row)
        unresolved.extend(
            [
                unresolved_row,
                {
                    "field": "post_forced_stack",
                    "seat": int(seat),
                    "actor": actor,
                    "reason": "personal_ante_forced_contribution_unresolved",
                },
            ]
        )
    for blind in (small_blind, big_blind):
        blind_seat = _safe_int(blind.get("seat"))
        if (
            blind.get("forced_contribution") is not None
            or blind_seat is None
            or blind_seat not in seat_map
            or (
                blind.get("level_amount") is None
                and not bool(blind.get("posted"))
            )
        ):
            continue
        blind_actor = seat_map[int(blind_seat)]
        contribution_by_seat[int(blind_seat)] = None
        contribution_by_player[blind_actor] = None
        unresolved.extend(
            [
                {
                    "field": "forced_contribution",
                    "seat": int(blind_seat),
                    "actor": blind_actor,
                    "reason": (
                        "mandatory_auto_post_amount_unresolved"
                        if bool(blind.get("posted"))
                        else "nominal_blind_posting_unresolved"
                    ),
                },
                {
                    "field": "post_forced_stack",
                    "seat": int(blind_seat),
                    "actor": blind_actor,
                    "reason": "forced_contribution_unresolved",
                },
            ]
        )

    seats: dict[int, dict[str, Any]] = {}
    pre_forced_by_player: dict[str, int | None] = {}
    available_by_player: dict[str, int | None] = {}
    reflection_supported = bool(baseline.get("forced_bets_already_reflected"))
    for seat, player in sorted(seat_map.items()):
        baseline_row = dict(baseline_seats.get(seat) or {})
        normalization_row = dict(normalization_seats.get(seat) or {})
        raw_observed = _safe_int(baseline_row.get("observed_visual_stack"))
        if raw_observed is None:
            raw_observed = _safe_int(normalization_row.get("observed_stack"))
        start_value = _safe_int(start_values.get(player))
        baseline_source = str(baseline_row.get("baseline_source") or "")
        semantics = str(baseline_row.get("observation_semantics") or "")
        stack_provenance = (
            baseline_source
            or str(normalization_row.get("observed_source") or "")
            or ("production_starting_stacks" if start_value is not None else "UNKNOWN")
        )
        stack_confidence = (
            str(baseline_row.get("confidence") or "").upper()
            or ("HIGH" if bool(normalization_row.get("trusted")) else "UNKNOWN")
        )

        pre_forced = start_value
        if (
            reflection_supported
            and not baseline_seats
            and raw_observed is None
            and start_value is not None
        ):
            # Compatibility for pre-Stage-5 callers whose sole explicit flag
            # says the supplied stack is already post-forced.  Production
            # HandAssembler publishes per-seat baseline rows instead.
            reflected_contribution = contribution_by_player.get(player)
            if reflected_contribution is None:
                pre_forced = None
                stack_provenance = (
                    "legacy_post_forced_stack_with_unresolved_forced_contribution"
                )
            else:
                pre_forced = int(start_value) + int(reflected_contribution)
                stack_provenance = (
                    "legacy_post_forced_stack_plus_canonical_contribution"
                )
        if (
            baseline_source == "current_epoch_hand_start_snapshot"
            and raw_observed is not None
            and not reflection_supported
            and "unresolved" in semantics.lower()
        ):
            normalized_seed = _safe_int(normalization_row.get("math_seed"))
            if bool(normalization_row.get("trusted")) and normalized_seed is not None:
                pre_forced = int(normalized_seed)
                stack_provenance = "trusted_ante_normalized_snapshot"
            else:
                pre_forced = None
                unresolved.append(
                    {
                        "field": "pre_forced_stack",
                        "seat": seat,
                        "actor": player,
                        "reason": "visual_stack_forced_bet_reflection_unresolved",
                    }
                )
        contribution = contribution_by_player.get(player)
        available = (
            int(pre_forced) - int(contribution)
            if (
                pre_forced is not None
                and contribution is not None
                and int(pre_forced) >= int(contribution)
            )
            else None
        )
        if pre_forced is not None and contribution is not None and available is None:
            contradictions.append(
                {
                    "field": "starting_stack",
                    "seat": seat,
                    "actor": player,
                    "pre_forced_stack": int(pre_forced),
                    "forced_contribution": int(contribution),
                    "reason": "forced_contribution_exceeds_pre_forced_stack",
                }
            )
        if reflection_supported and raw_observed is not None and available is not None:
            if int(raw_observed) != int(available):
                contradictions.append(
                    {
                        "field": "stack_semantics",
                        "seat": seat,
                        "actor": player,
                        "raw_observed_visual_stack": int(raw_observed),
                        "computed_post_forced_stack": int(available),
                        "reason": "certified_post_forced_stack_mismatch",
                    }
                )

        active = player in explicit_active
        sitout = player in sitout_players
        seats[seat] = {
            "seat": seat,
            "occupant": player,
            "active": bool(active),
            "sitout": bool(sitout),
            "voluntary_responder": bool(active and not sitout),
            "raw_observed_visual_stack": raw_observed,
            "pre_forced_stack": pre_forced,
            "post_forced_stack": available,
            "available_for_first_voluntary_action": available,
            "forced_contribution": contribution,
            "stack_provenance": stack_provenance,
            "stack_confidence": stack_confidence,
            "stack_semantics": (
                "FORCED_CONTRIBUTION_UNRESOLVED"
                if contribution is None
                else
                "RAW_POST_FORCED_AND_PRE_FORCED_RESOLVED"
                if reflection_supported and raw_observed is not None
                else "PRE_FORCED_RESOLVED"
                if pre_forced is not None
                else "UNRESOLVED"
            ),
        }
        pre_forced_by_player[player] = pre_forced
        available_by_player[player] = available

    ante_events = [
        row for row in forced if row.get("event_type") == "posts_ante"
    ]
    ante_attributed = sum(int(row["amount"]) for row in ante_events)
    displayed_ante = _safe_int(normalization.get("displayed_ante_pool"))
    ante_total = max(int(displayed_ante or 0), int(ante_attributed))
    ante_unattributed = max(0, int(ante_total) - int(ante_attributed))
    ante_amounts = sorted({int(row["amount"]) for row in ante_events})

    active_seats = sorted(
        seat for seat, row in seats.items() if bool(row.get("active"))
    )
    button_seat = _safe_int(hand.get("button_seat"))
    if button_seat is None:
        button_seat = _derive_button_seat(
            active_seats=active_seats,
            sb_seat=_safe_int(small_blind.get("seat")),
        )
    preflop_seats = (
        _clockwise_after(int(big_blind["seat"]), active_seats)
        if _safe_int(big_blind.get("seat")) is not None
        else []
    )
    postflop_seats = (
        _clockwise_after(int(button_seat), active_seats)
        if button_seat is not None
        else []
    )
    position_by_seat: dict[int, list[str]] = {seat: [] for seat in seat_map}
    if button_seat in position_by_seat:
        position_by_seat[int(button_seat)].append("BUTTON")
    if _safe_int(small_blind.get("seat")) in position_by_seat:
        position_by_seat[int(small_blind["seat"])].append("SMALL_BLIND")
    if _safe_int(big_blind.get("seat")) in position_by_seat:
        position_by_seat[int(big_blind["seat"])].append("BIG_BLIND")
    for index, seat in enumerate(preflop_seats, start=1):
        position_by_seat[seat].append(f"PREFLOP_ORDER_{index}")
    for index, seat in enumerate(postflop_seats, start=1):
        position_by_seat[seat].append(f"POSTFLOP_ORDER_{index}")

    for field, value in (
        ("small_blind.seat", small_blind.get("seat")),
        ("small_blind.amount", small_blind.get("amount")),
        ("big_blind.seat", big_blind.get("seat")),
        ("big_blind.amount", big_blind.get("amount")),
        ("button_seat", button_seat),
    ):
        if value is None:
            unresolved.append({"field": field, "reason": "evidence_insufficient"})

    state: dict[str, Any] = {
        "version": CANONICAL_HAND_START_VERSION,
        "locked": True,
        "identity": {
            "hand_id": str(hand.get("hand_id") or "") or None,
            "epoch_id": str(
                hand.get("authoritative_epoch_id")
                or hand.get("epoch_id")
                or hand.get("hand_id")
                or ""
            )
            or None,
        },
        "seat_to_player": dict(seat_map),
        "players": [seat_map[seat] for seat in sorted(seat_map)],
        "active_players": [
            seat_map[seat] for seat in active_seats if seat in seat_map
        ],
        "sitting_out_players": sorted(sitout_players),
        "seats": seats,
        "starting_stacks_pre_forced": pre_forced_by_player,
        "available_stacks_post_forced": available_by_player,
        "forced_bets": forced,
        "forced_contribution_by_seat": contribution_by_seat,
        "forced_contribution_by_player": contribution_by_player,
        "ante": {
            "total": int(ante_total),
            "attributed": int(ante_attributed),
            "unattributed": int(ante_unattributed),
            "unit_amount": ante_amounts[0] if len(ante_amounts) == 1 else None,
            "attributed_events": deepcopy(ante_events),
            "unresolved_personal_events": deepcopy(unresolved_personal_antes),
            "fabricated_personal_events": 0,
        },
        "small_blind": small_blind,
        "big_blind": big_blind,
        "dead_small_blind_evidence": deepcopy(
            dict(hand.get("dead_small_blind_evidence") or {})
        ),
        "button_seat": button_seat,
        "blind_positions": {
            "small_blind_seat": small_blind.get("seat"),
            "big_blind_seat": big_blind.get("seat"),
        },
        "positions": {
            "position_by_seat": position_by_seat,
            "preflop_order_seats": preflop_seats,
            "preflop_order": [seat_map[seat] for seat in preflop_seats if seat in seat_map],
            "postflop_order_seats": postflop_seats,
            "postflop_order": [seat_map[seat] for seat in postflop_seats if seat in seat_map],
        },
        "contradictions": contradictions,
        "unresolved_fields": unresolved,
        "late_rewrite_policy": "CONTRADICTION_REBUILD_REQUIRED_NO_SILENT_REWRITE",
    }
    fingerprint_payload = deepcopy(state)
    state["fingerprint"] = _semantic_fingerprint(fingerprint_payload)
    _require_canonical_hand_start_integrity(state)
    return state


def get_canonical_hand_start_state(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Return the locked state, or a compatibility projection for old fixtures."""

    existing = hand.get("canonical_hand_start_state")
    if isinstance(existing, Mapping) and existing.get("fingerprint"):
        _require_canonical_hand_start_integrity(existing)
        return deepcopy(dict(existing))
    return build_canonical_hand_start_state(hand, _compatibility_only=True)


def publish_canonical_hand_start_state(
    hand: MutableMapping[str, Any],
) -> dict[str, Any]:
    """Lock the first state; later differences become rebuild diagnostics."""

    candidate = build_canonical_hand_start_state(hand)
    existing = hand.get("canonical_hand_start_state")
    if not isinstance(existing, Mapping) or not existing.get("fingerprint"):
        hand["canonical_hand_start_state"] = deepcopy(candidate)
        # Stack/roster compatibility mirrors are projections of the locked
        # state.  Raw forced rows remain evidence because legacy same-hand
        # exclusion still needs unresolved occupants; every monetary consumer
        # reads ``canonical_hand_start_state.forced_bets`` instead.
        hand["starting_stacks"] = {
            str(actor): int(value)
            for actor, value in dict(
                candidate.get("starting_stacks_pre_forced") or {}
            ).items()
            if _safe_int(value) is not None
        }
        hand["forced_bet_observations"] = deepcopy(
            list(hand.get("forced_bets") or [])
        )
        hand["active_players_at_hand_start"] = list(
            candidate.get("active_players") or []
        )
        hand["button_seat"] = candidate.get("button_seat")
        hand["blinds"] = {
            "small_blind": (candidate.get("small_blind") or {}).get(
                "level_amount"
            ),
            "big_blind": (candidate.get("big_blind") or {}).get(
                "level_amount"
            ),
        }
        hand["ante"] = (candidate.get("ante") or {}).get("unit_amount")
        return candidate
    _require_canonical_hand_start_integrity(existing)
    if str(existing.get("fingerprint")) == str(candidate.get("fingerprint")):
        return deepcopy(dict(existing))
    diagnostics = hand.setdefault("canonical_hand_start_diagnostics", [])
    if isinstance(diagnostics, list):
        row = {
            "code": "LATE_START_STATE_CONTRADICTION",
            "canonical_fingerprint": existing.get("fingerprint"),
            "candidate_fingerprint": candidate.get("fingerprint"),
            "rebuild_required": True,
            "canonical_state_rewritten": False,
        }
        if row not in diagnostics:
            diagnostics.append(row)
    return deepcopy(dict(existing))


def canonical_forced_bets(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        deepcopy(dict(row))
        for row in get_canonical_hand_start_state(hand).get("forced_bets") or []
        if isinstance(row, Mapping)
    ]


def canonical_pre_forced_stacks(
    hand: Mapping[str, Any],
) -> dict[str, int | None]:
    state = get_canonical_hand_start_state(hand)
    return {
        str(actor): _safe_int(value)
        for actor, value in dict(
            state.get("starting_stacks_pre_forced") or {}
        ).items()
        if str(actor or "").strip()
    }


def canonical_monetary_start_stacks(
    hand: Mapping[str, Any],
) -> dict[str, int | None]:
    """Return calculation seeds that fail closed on an unknown forced debit.

    The canonical pre-forced observation remains available separately.  A
    consumer that applies forced events, however, cannot keep a numeric stack
    for a player whose required blind contribution is unresolved: doing so
    would make the missing event indistinguishable from a confirmed zero post.
    """

    state = get_canonical_hand_start_state(hand)
    stacks = {
        str(actor): _safe_int(value)
        for actor, value in dict(
            state.get("starting_stacks_pre_forced") or {}
        ).items()
        if str(actor or "").strip()
    }
    for actor, contribution in dict(
        state.get("forced_contribution_by_player") or {}
    ).items():
        name = str(actor or "").strip()
        if name and contribution is None:
            stacks[name] = None
    return stacks


__all__ = [
    "CANONICAL_HAND_START_VERSION",
    "build_canonical_hand_start_state",
    "canonical_hand_start_content_fingerprint",
    "canonical_hand_start_integrity",
    "canonical_forced_bets",
    "canonical_monetary_start_stacks",
    "canonical_pre_forced_stacks",
    "get_canonical_hand_start_state",
    "publish_canonical_hand_start_state",
]

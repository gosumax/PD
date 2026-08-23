"""Evidence-gated conversion of observed hand-start stacks into math seeds."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, MutableMapping, Sequence


ANTE_RECOVERY_PROVENANCE_BY_SOURCE = {
    "same_hand_ante": "DERIVED_FROM_SAME_HAND_ANTE",
    "level": "DERIVED_FROM_LEVEL",
    "stack_delta": "DERIVED_FROM_STACK_DELTA",
    "ante_pool": "DERIVED_FROM_ANTE_POOL",
    "forced_bet_math": "DERIVED_FROM_FORCED_BET_MATH",
}

ANTE_RECOVERY_SOURCE_PRIORITY = (
    "stack_delta",
    "forced_bet_math",
    "ante_pool",
    "level",
    "same_hand_ante",
)


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _positive_int(value: Any) -> int | None:
    parsed = _safe_int(value)
    return parsed if parsed is not None and parsed > 0 else None


def _trusted_direct_ante(row: Mapping[str, Any]) -> bool:
    """Require actor-bound, independent-enough evidence for a peer ante."""

    if bool(row.get("inferred")):
        return False
    amount = _positive_int(row.get("amount"))
    actor = str(row.get("actor") or row.get("nick_resolved") or "").strip()
    if amount is None or not actor:
        return False
    confidence = row.get("parse_confidence")
    try:
        confidence_value = float(confidence) if confidence is not None else 0.0
    except (TypeError, ValueError):
        confidence_value = 0.0
    source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    raw_line = str(source.get("raw_line") or row.get("raw_line") or "")
    return bool(
        row.get("independent_evidence")
        or row.get("ante_observation_trusted")
        or (confidence_value >= 0.80 and str(amount) in raw_line)
    )


def recover_missing_ante_contributions(
    *,
    forced_bets: Sequence[MutableMapping[str, Any]],
    obligated_players: Sequence[str],
    starting_stacks: Mapping[str, Any],
    trusted_level_antes: Sequence[Any] = (),
    stack_delta_evidence: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ante_pool_evidence: Mapping[str, Any] | None = None,
    forced_bet_math_evidence: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Recover actor-bound unread antes by intersecting local evidence.

    This is intentionally limited to hand-start personal antes.  Existing
    UNKNOWN rows are upgraded in place, so a later proof cannot create a
    duplicate contribution.  No value is selected when credible sources
    disagree.
    """

    obligated = [
        str(player).strip()
        for player in obligated_players
        if str(player or "").strip()
    ]
    obligated_set = set(obligated)
    ante_rows = [
        row
        for row in forced_bets
        if str(row.get("event_type") or "").strip().lower() == "posts_ante"
    ]
    actor_rows: dict[str, list[MutableMapping[str, Any]]] = {}
    unbound_rows = 0
    for row in ante_rows:
        actor = str(row.get("actor") or row.get("nick_resolved") or "").strip()
        if not actor:
            unbound_rows += 1
            continue
        actor_rows.setdefault(actor, []).append(row)

    exact_personal_structure = bool(
        obligated
        and not unbound_rows
        and set(actor_rows) == obligated_set
        and all(len(actor_rows.get(player, ())) == 1 for player in obligated)
    )
    trusted_peer_values = sorted(
        {
            int(row["amount"])
            for row in ante_rows
            if _trusted_direct_ante(row)
        }
    )
    level_values = sorted(
        {
            int(value)
            for raw in trusted_level_antes
            if (value := _positive_int(raw)) is not None
        }
    )
    pool = dict(ante_pool_evidence or {})
    stack_by_player = dict(stack_delta_evidence or {})
    forced_math_by_player = dict(forced_bet_math_evidence or {})
    results: list[dict[str, Any]] = []

    for actor, rows in sorted(actor_rows.items()):
        for row in rows:
            if _positive_int(row.get("amount")) is not None:
                continue
            candidates: list[dict[str, Any]] = []

            def add(source: str, value: Any, details: Mapping[str, Any] | None = None) -> None:
                amount = _positive_int(value)
                if amount is None:
                    return
                candidates.append(
                    {
                        "source": source,
                        "amount": int(amount),
                        "provenance": ANTE_RECOVERY_PROVENANCE_BY_SOURCE[source],
                        "details": dict(details or {}),
                    }
                )

            if exact_personal_structure:
                for value in trusted_peer_values:
                    add(
                        "same_hand_ante",
                        value,
                        {"trusted_peer_values": trusted_peer_values},
                    )

            for value in level_values:
                add("level", value, {"trusted_level_values": level_values})

            for evidence in stack_by_player.get(actor, ()):
                evidence_row = dict(evidence or {})
                before = _safe_int(evidence_row.get("before"))
                after = _safe_int(evidence_row.get("after"))
                if not bool(evidence_row.get("trusted")):
                    continue
                if bool(evidence_row.get("other_monetary_event_between")):
                    continue
                if before is not None and after is not None and before > after:
                    add("stack_delta", before - after, evidence_row)

            if (
                exact_personal_structure
                and bool(pool.get("trusted"))
                and bool(pool.get("obligated_count_known"))
                and bool(pool.get("attribution_complete"))
                and bool(pool.get("short_all_in_absent"))
            ):
                total = _positive_int(pool.get("total"))
                count = len(obligated)
                if total is not None and count > 0 and total % count == 0:
                    unit = total // count
                    known_values = {
                        int(known["amount"])
                        for known in ante_rows
                        if _positive_int(known.get("amount")) is not None
                    }
                    if not known_values or known_values == {unit}:
                        add("ante_pool", unit, pool)

            for evidence in forced_math_by_player.get(actor, ()):
                evidence_row = dict(evidence or {})
                start = _safe_int(evidence_row.get("start"))
                final = _safe_int(evidence_row.get("final_after_forced"))
                known_other = _safe_int(evidence_row.get("known_other_forced"))
                if not bool(evidence_row.get("trusted")):
                    continue
                if bool(evidence_row.get("other_unknown_monetary_event")):
                    continue
                if start is None or final is None or known_other is None:
                    continue
                residual = start - final - known_other
                add("forced_bet_math", residual, evidence_row)

            surviving_values = sorted({int(item["amount"]) for item in candidates})
            sources_by_value = {
                str(value): sorted(
                    {
                        str(item["source"])
                        for item in candidates
                        if int(item["amount"]) == int(value)
                    }
                )
                for value in surviving_values
            }
            if len(surviving_values) == 1:
                value = int(surviving_values[0])
                sources = sources_by_value[str(value)]
                primary_source = next(
                    source
                    for source in ANTE_RECOVERY_SOURCE_PRIORITY
                    if source in sources
                )
                provenance = ANTE_RECOVERY_PROVENANCE_BY_SOURCE[primary_source]
                row.update(
                    {
                        "amount": value,
                        "inferred": True,
                        "inferred_reason": "ante_recovered_from_local_evidence_intersection",
                        "ante_recovery_provenance": provenance,
                        "ante_recovery_sources": sources,
                        "ante_recovery_status": "SUPPORTED",
                        "parse_confidence": max(
                            0.95,
                            float(row.get("parse_confidence") or 0.0),
                        ),
                    }
                )
                status = "SUPPORTED"
            elif len(surviving_values) > 1:
                value = None
                provenance = None
                status = "CONTRADICTION"
                row["ante_recovery_status"] = status
                row["ante_recovery_reason"] = "competing_credible_ante_values"
            else:
                value = None
                provenance = None
                status = "UNRESOLVED"
                row["ante_recovery_status"] = status
                row["ante_recovery_reason"] = "local_ante_evidence_exhausted"
            results.append(
                {
                    "actor": actor,
                    "status": status,
                    "amount": value,
                    "provenance": provenance,
                    "candidate_values": surviving_values,
                    "sources_by_value": sources_by_value,
                    "candidates": candidates,
                }
            )

    recovered = sum(row["status"] == "SUPPORTED" for row in results)
    contradictions = sum(row["status"] == "CONTRADICTION" for row in results)
    unresolved = sum(row["status"] == "UNRESOLVED" for row in results)
    return {
        "status": (
            "CONTRADICTION"
            if contradictions
            else "UNRESOLVED"
            if unresolved
            else "SUPPORTED"
            if recovered
            else "NOT_APPLICABLE"
        ),
        "exact_personal_ante_structure": exact_personal_structure,
        "obligated_players": obligated,
        "unbound_ante_rows": unbound_rows,
        "recovered_count": recovered,
        "contradiction_count": contradictions,
        "unresolved_count": unresolved,
        "results": results,
    }


def normalize_posted_ante_stacks(
    *,
    observed_stacks: Mapping[int, Any],
    roster: Mapping[int, str],
    snapshot_provenance: Mapping[int, Mapping[str, Any]],
    ante_roi_evidence: Mapping[str, Any],
    ante_events: Sequence[Mapping[str, Any]],
    seat_states: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Add back one ante only when an observed aggregate proves it was posted.

    The calibrated PokerDom crop displays the aggregate ante pool. It becomes a
    per-seat normalization certificate only when it exactly equals a complete,
    uniform, exactly-once ante event set for the occupied roster.
    """

    evidence = dict(ante_roi_evidence or {})
    displayed = _safe_int(evidence.get("displayed_value"))
    event_amounts = [
        amount
        for event in ante_events
        if str(event.get("event_type") or "").strip().lower() == "posts_ante"
        and (amount := _safe_int(event.get("amount"))) is not None
        and amount > 0
    ]
    roster_clean = {
        int(seat): str(nick).strip()
        for seat, nick in roster.items()
        if str(nick or "").strip()
    }
    ante_actor_counts = Counter(
        str(event.get("actor") or event.get("nick_resolved") or "").strip()
        for event in ante_events
        if str(event.get("event_type") or "").strip().lower() == "posts_ante"
        and str(event.get("actor") or event.get("nick_resolved") or "").strip()
    )
    frame_matched = bool(
        _safe_int(evidence.get("source_frame_index"))
        == _safe_int(evidence.get("snapshot_frame_index"))
    )
    visible_pool_trusted = bool(
        evidence.get("status") == "VISIBLE"
        and evidence.get("visible") is True
        and displayed is not None
        and displayed > 0
        and frame_matched
    )
    attribution_complete = bool(
        roster_clean
        and set(ante_actor_counts) == set(roster_clean.values())
        and all(ante_actor_counts[nick] == 1 for nick in roster_clean.values())
    )
    pool_unit = (
        displayed // len(roster_clean)
        if (
            visible_pool_trusted
            and attribution_complete
            and len(roster_clean) > 0
            and displayed % len(roster_clean) == 0
        )
        else None
    )
    known_amounts_match_pool = bool(
        pool_unit is not None
        and pool_unit > 0
        and all(amount == pool_unit for amount in event_amounts)
    )
    event_by_actor = {
        str(event.get("actor") or event.get("nick_resolved") or "").strip(): event
        for event in ante_events
        if str(event.get("event_type") or "").strip().lower() == "posts_ante"
        and str(event.get("actor") or event.get("nick_resolved") or "").strip()
    }
    short_all_in_absent = bool(pool_unit is not None and pool_unit > 0)
    for seat, nick in roster_clean.items():
        event = dict(event_by_actor.get(nick) or {})
        if _positive_int(event.get("amount")) is not None:
            continue
        observed = _safe_int(observed_stacks.get(seat))
        comparison = dict(snapshot_provenance.get(seat) or {})
        effective = dict(comparison.get("effective") or {})
        source = str(effective.get("stack_source") or "")
        explicitly_not_short = event.get("short_all_in") is False
        trusted_positive_post_stack = bool(
            observed is not None and observed > 0 and source.endswith("_HIGH_CONFIDENCE")
        )
        if not (explicitly_not_short or trusted_positive_post_stack):
            short_all_in_absent = False
            break
    pool_recovery_evidence = {
        "trusted": visible_pool_trusted,
        "total": displayed,
        "obligated_count_known": bool(roster_clean),
        "obligated_count": len(roster_clean),
        "attribution_complete": attribution_complete,
        "short_all_in_absent": short_all_in_absent,
        "division_exact": pool_unit is not None,
        "known_amounts_match_unit": known_amounts_match_pool,
        "unit_candidate": pool_unit,
        "source": "trusted_current_hand_ante_pool_roi",
    }
    direct_common_amount = event_amounts[0] if event_amounts else None
    direct_complete = bool(
        direct_common_amount is not None
        and len(event_amounts) == len(roster_clean)
        and all(amount == direct_common_amount for amount in event_amounts)
        and sum(event_amounts) == displayed
    )
    pool_complete = bool(
        pool_unit is not None
        and known_amounts_match_pool
        and short_all_in_absent
        and int(pool_unit) * len(roster_clean) == displayed
    )
    common_amount = direct_common_amount if direct_complete else pool_unit if pool_complete else None
    certificate_reason = (
        "trusted_ante_pool_uniquely_proves_personal_ante"
        if pool_complete and not direct_complete
        else "aggregate_ante_pool_matches_complete_exactly_once_ante_events"
    )
    certificate_ok = bool(
        visible_pool_trusted
        and common_amount is not None
        and (direct_complete or (pool_complete and attribution_complete))
    )
    if not certificate_ok:
        return {
            "applied": False,
            "reason": "ante_evidence_incomplete_or_inconsistent",
            "displayed_ante_pool": displayed,
            "ante_event_count": len(event_amounts),
            "occupied_seat_count": len(roster_clean),
            "ante_amount": common_amount,
            "ante_pool_recovery_evidence": pool_recovery_evidence,
            "seats": {},
        }

    seats: dict[int, dict[str, Any]] = {}
    seat_states = dict(seat_states or {})
    for seat, nick in roster_clean.items():
        observed = _safe_int(observed_stacks.get(seat))
        visual_state = dict(seat_states.get(seat) or {})
        sitout_hidden = bool(
            str(visual_state.get("seat_state") or "").upper() == "SITOUT"
            and visual_state.get("stack_visible") is False
        )
        if sitout_hidden:
            observed = None
        comparison = dict(snapshot_provenance.get(seat) or {})
        effective = dict(comparison.get("effective") or {})
        source = str(effective.get("stack_source") or "")
        exactly_once_actor_event = ante_actor_counts[nick] == 1
        actor_event = dict(event_by_actor.get(nick) or {})
        # A post-ante remainder may be smaller than the ante.  Non-negativity
        # validates the stack domain; the separate personal-contribution proof
        # below prevents zero/ambiguous short all-ins from becoming full antes.
        observed_anchor_trusted = bool(
            observed is not None
            and observed >= 0
            and source.endswith("_HIGH_CONFIDENCE")
            and not sitout_hidden
        )
        trusted_positive_post_stack = bool(
            observed_anchor_trusted and observed is not None and observed > 0
        )
        direct_full_ante_proven = bool(
            _positive_int(actor_event.get("amount")) == int(common_amount)
        )
        pool_full_ante_proven = bool(
            pool_complete
            and attribution_complete
            and (
                actor_event.get("short_all_in") is False
                or trusted_positive_post_stack
            )
        )
        full_personal_ante_proven = bool(
            exactly_once_actor_event
            and actor_event.get("short_all_in") is not True
            and (direct_full_ante_proven or pool_full_ante_proven)
        )
        trusted = bool(
            observed_anchor_trusted
            and full_personal_ante_proven
        )
        normalized = observed + int(common_amount) if trusted and observed is not None else observed
        row = {
            "seat_id": seat,
            "nickname": nick,
            "observed_stack": observed,
            "observed_source": source or None,
            "snapshot_frame": _safe_int(evidence.get("snapshot_frame_index")),
            "snapshot_timestamp_sec": evidence.get("snapshot_timestamp_sec"),
            "ante_displayed_pool": displayed,
            "ante_amount": int(common_amount),
            "ante_already_posted": True,
            "ante_event_actor_matched_exactly_once": exactly_once_actor_event,
            "forced_bet": "ante",
            "forced_bet_amount": int(common_amount),
            "normalization": "post_ante_to_pre_ante" if trusted else "not_applied",
            "normalization_reason": (
                certificate_reason
                if trusted
                else (
                    "ante_event_actor_not_matched_exactly_once"
                    if not exactly_once_actor_event
                    else (
                        "full_personal_ante_not_proven"
                        if not full_personal_ante_proven
                        else "observed_stack_untrusted_or_implausible"
                    )
                )
            ),
            "pre_forced_bet_starting_stack": normalized if trusted else None,
            "math_seed": normalized if trusted else (observed if observed_anchor_trusted else None),
            "trusted": trusted,
        }
        if sitout_hidden:
            row["seat_state"] = "SITOUT"
            row["stack_visible"] = False
            row["stack_reason"] = "sitout_overlay"
        seats[seat] = row
    return {
        "applied": any(row["trusted"] for row in seats.values()),
        "reason": certificate_reason,
        "displayed_ante_pool": displayed,
        "ante_event_count": len(event_amounts),
        "occupied_seat_count": len(roster_clean),
        "ante_amount": int(common_amount),
        "ante_pool_recovery_evidence": pool_recovery_evidence,
        "seats": seats,
    }


def resolve_hidden_sitout_stack(
    *,
    previous_trusted_stack: Any = None,
    later_trusted_stack: Any = None,
    known_deltas: Sequence[Any] = (),
    unknown_chip_actions: bool = False,
    identity_unchanged: bool = True,
) -> dict[str, Any]:
    """Conservative carry/backward bookkeeping for a visually hidden stack."""

    deltas = [_safe_int(value) for value in known_deltas]
    complete = bool(identity_unchanged and not unknown_chip_actions and all(value is not None for value in deltas))
    previous = _safe_int(previous_trusted_stack)
    later = _safe_int(later_trusted_stack)
    if not complete:
        return {"stack": None, "state": "unresolved", "trusted": False, "reason": "incomplete_delta_chain"}
    total_delta = sum(int(value) for value in deltas if value is not None)
    if previous is not None:
        return {
            "stack": previous + total_delta,
            "state": "carried_inferred",
            "trusted": True,
            "reason": "trusted_previous_stack_plus_complete_deltas",
            "known_delta": total_delta,
        }
    if later is not None:
        return {
            "stack": later - total_delta,
            "state": "backward_inferred",
            "trusted": True,
            "reason": "trusted_later_stack_minus_complete_deltas",
            "known_delta": total_delta,
        }
    return {
        "stack": None,
        "state": "unresolved",
        "trusted": False,
        "reason": "no_trusted_stack_anchor",
        "known_delta": total_delta,
    }


__all__ = [
    "normalize_posted_ante_stacks",
    "recover_missing_ante_contributions",
    "resolve_hidden_sitout_stack",
]

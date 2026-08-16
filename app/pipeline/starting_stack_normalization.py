"""Evidence-gated conversion of observed hand-start stacks into math seeds."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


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
    common_amount = event_amounts[0] if event_amounts else None
    ante_actor_counts = Counter(
        str(event.get("actor") or event.get("nick_resolved") or "").strip()
        for event in ante_events
        if str(event.get("event_type") or "").strip().lower() == "posts_ante"
        and str(event.get("actor") or event.get("nick_resolved") or "").strip()
    )
    certificate_ok = bool(
        evidence.get("status") == "VISIBLE"
        and evidence.get("visible") is True
        and displayed is not None
        and common_amount is not None
        and len(event_amounts) == len(roster_clean)
        and all(amount == common_amount for amount in event_amounts)
        and sum(event_amounts) == displayed
        and _safe_int(evidence.get("source_frame_index"))
        == _safe_int(evidence.get("snapshot_frame_index"))
    )
    if not certificate_ok:
        return {
            "applied": False,
            "reason": "ante_evidence_incomplete_or_inconsistent",
            "displayed_ante_pool": displayed,
            "ante_event_count": len(event_amounts),
            "occupied_seat_count": len(roster_clean),
            "ante_amount": common_amount,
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
        observed_anchor_trusted = bool(
            observed is not None
            and observed >= int(common_amount)
            and source.endswith("_HIGH_CONFIDENCE")
            and not sitout_hidden
        )
        trusted = bool(
            observed_anchor_trusted
            and exactly_once_actor_event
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
                "aggregate_ante_pool_matches_complete_exactly_once_ante_events"
                if trusted
                else (
                    "ante_event_actor_not_matched_exactly_once"
                    if not exactly_once_actor_event
                    else "observed_stack_untrusted_or_implausible"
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
        "reason": "aggregate_ante_pool_matches_complete_exactly_once_ante_events",
        "displayed_ante_pool": displayed,
        "ante_event_count": len(event_amounts),
        "occupied_seat_count": len(roster_clean),
        "ante_amount": int(common_amount),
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


__all__ = ["normalize_posted_ante_stacks", "resolve_hidden_sitout_stack"]

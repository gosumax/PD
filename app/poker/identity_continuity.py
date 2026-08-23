"""Fail-closed identity continuity for seat-bound poker facts.

Physical seats and poker events are authoritative independently of nickname
OCR.  This module may upgrade an unresolved occupant only when the same actor
is proven on both sides of a bounded, continuously occupied interval.
"""

from __future__ import annotations

from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
import re
from typing import Any, Mapping, Sequence


_UNKNOWN_ACTORS = {"", "unknown", "unresolved", "none", "null", "?"}
_BREAK_EVENTS = {
    "empty_seat",
    "occupant_changed",
    "player_joined",
    "player_left",
    "seat_became_empty",
}


def _seat_number(value: Any) -> int | None:
    try:
        seat = int(value)
    except (TypeError, ValueError):
        return None
    return seat if seat > 0 else None


def _actor(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = value.get("actor") or value.get("nickname") or value.get("name")
    text = str(value or "").strip()
    if text.casefold() in _UNKNOWN_ACTORS:
        return None
    return text or None


def _actor_key(value: Any) -> str:
    text = _actor(value)
    if text is None:
        return ""
    return "".join(re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE))


def _seat_mapping(value: Any) -> dict[int, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[int, Any] = {}
    for raw_seat, row in value.items():
        seat = _seat_number(raw_seat)
        if seat is not None:
            result[seat] = row
    return result


def _direct_identities(values: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Return already proved identities without treating occupancy as identity."""

    direct: dict[int, dict[str, Any]] = {}
    existing = _seat_mapping(values.get("identity_by_seat"))
    for seat, raw_row in existing.items():
        row = dict(raw_row) if isinstance(raw_row, Mapping) else {"actor": raw_row}
        actor = _actor(row)
        if actor is None or str(row.get("status") or "RESOLVED").upper() != "RESOLVED":
            continue
        row.update({"seat": seat, "actor": actor, "status": "RESOLVED"})
        direct[seat] = row

    for field, provenance in (
        ("authoritative_roster", "DIRECT_IDENTITY"),
        ("roster", "DIRECT_IDENTITY"),
    ):
        for seat, raw_actor in _seat_mapping(values.get(field)).items():
            actor = _actor(raw_actor)
            if actor is None or seat in direct:
                continue
            direct[seat] = {
                "seat": seat,
                "actor": actor,
                "status": "RESOLVED",
                "confidence": 1.0,
                "provenance": provenance,
            }
    return direct


def _occupied_seats(values: Mapping[str, Any], direct: Mapping[int, Any]) -> set[int]:
    occupied = {
        seat
        for raw in values.get("occupied_seats") or []
        if (seat := _seat_number(raw)) is not None
    }
    occupied.update(direct)
    for seat, state in _seat_mapping(values.get("seat_states")).items():
        state_name = str(
            state.get("seat_state") if isinstance(state, Mapping) else state
        ).strip().upper()
        if state_name == "SITOUT":
            occupied.add(seat)
    empty = {
        seat
        for raw in values.get("empty_seats") or []
        if (seat := _seat_number(raw)) is not None
    }
    return occupied - empty


def _transition_break(
    transitions: Sequence[Mapping[str, Any]],
    *,
    seat: int,
    actor_key: str,
) -> tuple[str | None, Mapping[str, Any] | None]:
    for transition in transitions:
        transition_seat = _seat_number(transition.get("seat"))
        event_type = str(
            transition.get("event_type") or transition.get("type") or ""
        ).strip().lower()
        if event_type not in _BREAK_EVENTS:
            continue
        if transition_seat is not None:
            # A physical occupant transition already bound to this seat is
            # stronger evidence than actor text attached to the transition.
            # In particular, a different joined/left actor is evidence of the
            # boundary, not a reason to ignore it.
            if transition_seat == seat:
                return event_type, transition
            continue

        # A seatless transition must never invalidate every seat.  It is
        # relevant only when its actor can be matched to this continuity
        # actor; actorless global occupancy noise therefore fails closed.
        transition_actor_key = _actor_key(transition.get("actor"))
        if transition_actor_key and transition_actor_key == actor_key:
            return event_type, transition
    return None, None


def _occupant_interval_id(
    *, source_identity: str, seat: int, anchor_epoch: str
) -> str:
    payload = f"{source_identity}|seat:{int(seat)}|epoch:{anchor_epoch}"
    return f"occupant_{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def _identity_variant_match(left: Any, right: Any) -> bool:
    left_key = _actor_key(left)
    right_key = _actor_key(right)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    return SequenceMatcher(None, left_key, right_key).ratio() >= 0.78


def _assign_occupant_intervals(
    *,
    order: Sequence[str],
    values: dict[str, dict[str, Any]],
    transitions: Mapping[str, Sequence[Mapping[str, Any]]],
    occupied_by_epoch: Mapping[str, set[int]],
    audit: dict[str, Any],
) -> None:
    """Publish seat/source/epoch-bounded occupant continuity metadata.

    This is metadata on top of the existing Stage-6 identity resolver.  It
    never promotes a nickname candidate.  Consumers may use an interval only
    when both endpoints publish the same proved interval id.
    """

    all_seats = sorted(
        {
            seat
            for epoch in order
            for seat in (
                set(occupied_by_epoch.get(epoch) or set())
                | set(_seat_mapping(values[epoch].get("identity_by_seat")))
            )
        }
    )
    previous_by_seat: dict[int, dict[str, Any]] = {}
    previous_epoch_by_seat: dict[int, str] = {}
    for epoch in order:
        occupant_by_seat: dict[int, dict[str, Any]] = {}
        identities = _seat_mapping(values[epoch].get("identity_by_seat"))
        source_identity = str(values[epoch].get("source_identity") or "").strip()
        for seat in all_seats:
            occupied = seat in set(occupied_by_epoch.get(epoch) or set())
            raw_identity = identities.get(seat)
            identity = (
                dict(raw_identity)
                if isinstance(raw_identity, Mapping)
                else {"actor": raw_identity}
                if raw_identity is not None
                else {}
            )
            actor = _actor(identity)
            actor_key = _actor_key(actor)
            current_break, current_transition = _transition_break(
                list(transitions.get(epoch) or []),
                seat=seat,
                actor_key=actor_key,
            )
            previous = previous_by_seat.get(seat)
            previous_epoch = previous_epoch_by_seat.get(seat)
            previous_break: str | None = None
            if previous is not None and previous_epoch is not None:
                previous_break, _ = _transition_break(
                    list(transitions.get(previous_epoch) or []),
                    seat=seat,
                    actor_key=str(previous.get("actor_key") or ""),
                )

            if not occupied:
                occupant_by_seat[seat] = {
                    "seat": int(seat),
                    "epoch_id": epoch,
                    "source_identity": source_identity or None,
                    "status": "EMPTY",
                    "interval_id": None,
                    "continuity_from_previous": "BROKEN",
                    "break_reason": "empty_seat",
                }
                previous_by_seat.pop(seat, None)
                previous_epoch_by_seat.pop(seat, None)
                continue

            if actor is None or not source_identity:
                occupant_by_seat[seat] = {
                    "seat": int(seat),
                    "epoch_id": epoch,
                    "source_identity": source_identity or None,
                    "actor": actor,
                    "actor_key": actor_key or None,
                    "status": "UNKNOWN",
                    "interval_id": None,
                    "continuity_from_previous": "UNKNOWN",
                    "break_reason": (
                        "identity_unresolved" if actor is None else "source_unresolved"
                    ),
                }
                audit["occupant_continuity_shadow"] += 1
                audit["occupant_continuity_blocked_no_authority"] += 1
                previous_by_seat.pop(seat, None)
                previous_epoch_by_seat.pop(seat, None)
                continue

            continuity = "NOT_APPLICABLE"
            break_reason: str | None = None
            interval_id: str
            if previous is None:
                interval_id = _occupant_interval_id(
                    source_identity=source_identity,
                    seat=seat,
                    anchor_epoch=epoch,
                )
            else:
                audit["occupant_continuity_candidates"] += 1
                if str(previous.get("source_identity") or "") != source_identity:
                    continuity = "BROKEN"
                    break_reason = "source_identity_changed"
                    audit["occupant_continuity_blocked_source_change"] += 1
                elif current_break or previous_break:
                    continuity = "BROKEN"
                    break_reason = str(current_break or previous_break)
                    audit["occupant_continuity_blocked_transition"] += 1
                elif not _identity_variant_match(previous.get("actor"), actor):
                    continuity = "BROKEN"
                    break_reason = "conflicting_occupant_identity"
                    audit["occupant_continuity_blocked_conflict"] += 1
                else:
                    continuity = "PROVEN"
                    audit["occupant_continuity_applied"] += 1

                interval_id = (
                    str(previous.get("interval_id"))
                    if continuity == "PROVEN"
                    else _occupant_interval_id(
                        source_identity=source_identity,
                        seat=seat,
                        anchor_epoch=epoch,
                    )
                )

            detail = {
                "seat": int(seat),
                "epoch_id": epoch,
                "source_identity": source_identity,
                "actor": actor,
                "actor_key": actor_key,
                "identity_provenance": identity.get("provenance"),
                "status": "PROVEN",
                "interval_id": interval_id,
                "continuity_from_previous": continuity,
                "break_reason": break_reason,
                "transition_evidence": (
                    dict(current_transition) if current_transition is not None else None
                ),
            }
            occupant_by_seat[seat] = detail
            previous_by_seat[seat] = detail
            previous_epoch_by_seat[seat] = epoch
            audit["occupant_interval_rows"].append(deepcopy(detail))
        values[epoch]["occupant_by_seat"] = occupant_by_seat
        values[epoch]["occupant_continuity_contract"] = "occupant-interval.v1"


def resolve_multi_hand_identity_continuity(
    *,
    epoch_order: Sequence[str],
    epoch_production_values: Mapping[str, Mapping[str, Any]],
    transitions_by_epoch: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    max_gap_hands: int = 4,
) -> dict[str, Any]:
    """Resolve bounded unknown occupant gaps between matching seat identities.

    The returned values are deep copies.  Direct/conflicting identities are
    never overwritten, and SITOUT is treated as occupied rather than vacant.
    """

    order = [str(epoch) for epoch in epoch_order if str(epoch) in epoch_production_values]
    values = {
        epoch: deepcopy(dict(epoch_production_values[epoch])) for epoch in order
    }
    transitions = transitions_by_epoch or {}
    direct_by_epoch: dict[str, dict[int, dict[str, Any]]] = {}
    occupied_by_epoch: dict[str, set[int]] = {}

    audit: dict[str, Any] = {
        "direct_identities": 0,
        "unresolved_identities": 0,
        "multi_hand_continuity_derived_identities": 0,
        "identities_upgraded_backward_from_future_hand": 0,
        "continuity_blocked_by_player_left": 0,
        "continuity_blocked_by_player_joined": 0,
        "continuity_blocked_by_occupant_changed": 0,
        "continuity_blocked_by_empty_seat": 0,
        "continuity_blocked_by_transition": 0,
        "continuity_blocked_by_conflicting_nickname": 0,
        "continuity_blocked_by_source_change": 0,
        "attempted_unsafe_bindings_rejected": 0,
        "occupant_continuity_candidates": 0,
        "occupant_continuity_applied": 0,
        "occupant_continuity_shadow": 0,
        "occupant_continuity_blocked_transition": 0,
        "occupant_continuity_blocked_conflict": 0,
        "occupant_continuity_blocked_source_change": 0,
        "occupant_continuity_blocked_no_authority": 0,
        "occupant_interval_rows": [],
        "derived_rows": [],
        "blocked_rows": [],
    }

    for epoch in order:
        direct = _direct_identities(values[epoch])
        direct_by_epoch[epoch] = direct
        occupied_by_epoch[epoch] = _occupied_seats(values[epoch], direct)
        identity_by_seat = _seat_mapping(values[epoch].get("identity_by_seat"))
        identity_by_seat.update(deepcopy(direct))
        values[epoch]["identity_by_seat"] = identity_by_seat
        audit["direct_identities"] += sum(
            not str(identity.get("provenance") or "").upper().startswith("DERIVED_")
            for identity in direct.values()
        )

    for left_index, left_epoch in enumerate(order):
        for seat, left_identity in direct_by_epoch[left_epoch].items():
            left_actor = str(left_identity["actor"])
            left_key = _actor_key(left_actor)
            if not left_key:
                continue

            right_index: int | None = None
            conflict_between = False
            search_stop = min(len(order), left_index + int(max_gap_hands) + 2)
            for candidate_index in range(left_index + 1, search_stop):
                candidate = direct_by_epoch[order[candidate_index]].get(seat)
                if candidate is None:
                    continue
                if _actor_key(candidate.get("actor")) == left_key:
                    right_index = candidate_index
                    break
                conflict_between = True

            if right_index is None or right_index <= left_index + 1:
                continue

            right_epoch = order[right_index]
            gap_epochs = order[left_index + 1 : right_index]
            blocked_reason: str | None = None
            blocked_epoch: str | None = None

            source_identities = {
                str(values[epoch].get("source_identity") or "").strip()
                for epoch in order[left_index : right_index + 1]
            }
            source_identities.discard("")
            if len(source_identities) > 1:
                blocked_reason = "source_identity_changed"
                audit["continuity_blocked_by_source_change"] += 1

            if blocked_reason is None and conflict_between:
                blocked_reason = "confident_different_nickname"
                audit["continuity_blocked_by_conflicting_nickname"] += 1

            for epoch in gap_epochs:
                if blocked_reason is not None:
                    break
                if seat not in occupied_by_epoch[epoch]:
                    blocked_reason = "empty_seat"
                    blocked_epoch = epoch
                    audit["continuity_blocked_by_empty_seat"] += 1
                    break
                direct_here = direct_by_epoch[epoch]
                conflicting = direct_here.get(seat)
                if conflicting is not None and _actor_key(conflicting.get("actor")) != left_key:
                    blocked_reason = "confident_different_nickname"
                    blocked_epoch = epoch
                    audit["continuity_blocked_by_conflicting_nickname"] += 1
                    break
                same_actor_elsewhere = [
                    other_seat
                    for other_seat, identity in direct_here.items()
                    if other_seat != seat and _actor_key(identity.get("actor")) == left_key
                ]
                if same_actor_elsewhere:
                    blocked_reason = "same_actor_proven_in_different_seat"
                    blocked_epoch = epoch
                    audit["attempted_unsafe_bindings_rejected"] += 1
                    break
                transition_reason, _ = _transition_break(
                    list(transitions.get(epoch) or []), seat=seat, actor_key=left_key
                )
                if transition_reason:
                    blocked_reason = transition_reason
                    blocked_epoch = epoch
                    audit["continuity_blocked_by_transition"] += 1
                    if transition_reason == "player_left":
                        audit["continuity_blocked_by_player_left"] += 1
                    elif transition_reason == "player_joined":
                        audit["continuity_blocked_by_player_joined"] += 1
                    elif transition_reason == "occupant_changed":
                        audit["continuity_blocked_by_occupant_changed"] += 1
                    elif transition_reason in {"empty_seat", "seat_became_empty"}:
                        audit["continuity_blocked_by_empty_seat"] += 1
                    else:
                        audit["attempted_unsafe_bindings_rejected"] += 1
                    break

            if blocked_reason is not None:
                audit["blocked_rows"].append(
                    {
                        "seat": seat,
                        "actor": left_actor,
                        "left_epoch": left_epoch,
                        "right_epoch": right_epoch,
                        "blocked_epoch": blocked_epoch,
                        "reason": blocked_reason,
                    }
                )
                continue

            for epoch in gap_epochs:
                if seat in direct_by_epoch[epoch]:
                    continue
                identity = {
                    "seat": seat,
                    "actor": left_actor,
                    "status": "RESOLVED",
                    "confidence": 0.9,
                    "provenance": "DERIVED_MULTI_HAND_CONTINUITY",
                    "source_epochs": [left_epoch, right_epoch],
                    "gap_epochs": list(gap_epochs),
                    "source_identity": next(iter(source_identities), None),
                }
                values[epoch]["identity_by_seat"][seat] = identity
                authoritative = _seat_mapping(values[epoch].get("authoritative_roster"))
                authoritative[seat] = left_actor
                values[epoch]["authoritative_roster"] = authoritative
                audit["multi_hand_continuity_derived_identities"] += 1
                audit["identities_upgraded_backward_from_future_hand"] += 1
                audit["derived_rows"].append({"epoch": epoch, **deepcopy(identity)})

    audit["unresolved_identities"] = sum(
        len(occupied_by_epoch[epoch] - set(values[epoch]["identity_by_seat"]))
        for epoch in order
    )
    _assign_occupant_intervals(
        order=order,
        values=values,
        transitions=transitions,
        occupied_by_epoch=occupied_by_epoch,
        audit=audit,
    )
    return {"epoch_values": values, "audit": audit}


def apply_identity_to_seat_bound_event(
    event: Mapping[str, Any], identity: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Upgrade only actor metadata while preserving the physical event."""

    upgraded = deepcopy(dict(event))
    if not identity:
        return upgraded
    event_seat = _seat_number(upgraded.get("actor_seat") or upgraded.get("seat"))
    identity_seat = _seat_number(identity.get("seat"))
    actor = _actor(identity)
    status = str(identity.get("status") or "").strip().upper()
    existing_actor = _actor(upgraded.get("actor"))
    if (
        event_seat is None
        or identity_seat is None
        or event_seat != identity_seat
        or actor is None
        or status != "RESOLVED"
        or (existing_actor is not None and _actor_key(existing_actor) != _actor_key(actor))
    ):
        upgraded["identity_provenance"] = "CONTRADICTED_IDENTITY"
        upgraded["identity_confidence"] = float(identity.get("confidence") or 0.0)
        return upgraded

    upgraded["actor"] = actor
    upgraded["actor_resolved"] = True
    upgraded["actor_unresolved"] = False
    upgraded["identity_provenance"] = str(
        identity.get("provenance") or "RESOLVED_IDENTITY"
    )
    upgraded["identity_confidence"] = float(identity.get("confidence") or 0.0)
    if identity.get("source_epochs"):
        upgraded["identity_source_epochs"] = list(identity["source_epochs"])
    return upgraded


__all__ = [
    "apply_identity_to_seat_bound_event",
    "resolve_multi_hand_identity_continuity",
]

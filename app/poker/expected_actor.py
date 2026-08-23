"""Deterministic seat-order actor resolution for assembled Hold'em hands.

The order state is authoritative structure.  Chat, calibrated action/bet ROI
changes and existing stack observations are retained as independent evidence;
none of them may silently replace a conflicting expected actor.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, MutableMapping, Sequence

from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import (
    SemanticType,
    ValidationStatus,
    canonical_semantic_type,
)


ACTION_EVENTS = {"folds", "checks", "calls", "bets", "raises_to", "is_all_in"}
MONETARY_EVENTS = {"calls", "bets", "raises_to", "is_all_in"}
STREETS = ("preflop", "flop", "turn", "river")


def _safe_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except Exception:
        return None


def _seat_map(hand: Mapping[str, Any]) -> dict[int, str]:
    return {
        int(seat): str(player)
        for seat, player in dict(hand.get("seat_map") or {}).items()
        if _safe_int(seat) is not None and str(player or "").strip()
    }


def clockwise_after(anchor: int, seats: Sequence[int]) -> list[int]:
    """Return the circular seat order beginning strictly after *anchor*."""

    cycle = sorted({int(seat) for seat in seats})
    return [seat for seat in cycle if seat > int(anchor)] + [
        seat for seat in cycle if seat <= int(anchor)
    ]


def derive_button_seat(*, active_seats: Sequence[int], sb_seat: int | None) -> int | None:
    """Derive Button from forced-bet positions, including heads-up Button/SB."""

    cycle = sorted({int(seat) for seat in active_seats})
    if sb_seat is None or int(sb_seat) not in cycle or len(cycle) < 2:
        return None
    if len(cycle) == 2:
        return int(sb_seat)
    index = cycle.index(int(sb_seat))
    return int(cycle[(index - 1) % len(cycle)])


def _forced_seat(hand: Mapping[str, Any], event_type: str) -> int | None:
    for event in hand.get("forced_bets") or []:
        if str(event.get("event_type") or "") == event_type:
            seat = _safe_int(event.get("actor_seat"))
            if seat is not None:
                return seat
    return None


def _local_visual_evidence(
    event: Mapping[str, Any],
    anchors: Mapping[int, Mapping[str, Any]],
    *,
    expected_seat: int | None,
) -> dict[str, Any]:
    source = dict(event.get("source") or {})
    merge_pos = _safe_int(source.get("merge_frame_pos"))
    rows: list[Mapping[str, Any]] = []
    if merge_pos is not None:
        # One sampled-frame neighbor is the tightest already-available timing
        # refinement.  It does not rescan video.
        for pos in (merge_pos - 1, merge_pos, merge_pos + 1):
            row = anchors.get(pos)
            if isinstance(row, Mapping):
                rows.append(row)

    changed: set[int] = set()
    deltas: dict[int, float] = {}
    stack_deltas: dict[int, int] = {}
    highlights: set[int] = set()
    for row in rows:
        for seat, flag in dict(row.get("action_bet_changed_by_seat") or {}).items():
            seat_no = _safe_int(seat)
            if seat_no is not None and bool(flag):
                changed.add(seat_no)
        for seat, value in dict(row.get("action_bet_delta_by_seat") or {}).items():
            seat_no = _safe_int(seat)
            try:
                if seat_no is not None:
                    deltas[seat_no] = max(deltas.get(seat_no, 0.0), float(value))
            except Exception:
                pass
        for seat, value in dict(row.get("stack_delta_by_seat") or {}).items():
            seat_no = _safe_int(seat)
            delta = _safe_int(value)
            if seat_no is not None and delta is not None:
                stack_deltas[seat_no] = min(stack_deltas.get(seat_no, 0), delta)
        highlight = _safe_int(row.get("action_highlight_seat"))
        if highlight is not None and float(row.get("action_highlight_confidence") or 0.0) >= 0.5:
            highlights.add(highlight)

    return {
        "window_merge_frame_positions": (
            [merge_pos - 1, merge_pos, merge_pos + 1] if merge_pos is not None else []
        ),
        "roi_actor_candidates": sorted(changed),
        "roi_multiple_changed": len(changed) > 1,
        "expected_roi_changed": bool(expected_seat is not None and expected_seat in changed),
        "expected_roi_delta": deltas.get(expected_seat) if expected_seat is not None else None,
        "stack_delta_actor_candidates": sorted(
            seat for seat, delta in stack_deltas.items() if delta < 0
        ),
        "expected_stack_delta": stack_deltas.get(expected_seat) if expected_seat is not None else None,
        "expected_stack_decreased": bool(
            expected_seat is not None and stack_deltas.get(expected_seat, 0) < 0
        ),
        "action_highlight_candidates": sorted(highlights),
        "expected_highlighted": bool(expected_seat is not None and expected_seat in highlights),
    }


def _semantic(event: Mapping[str, Any]) -> SemanticType:
    semantic = canonical_semantic_type(str(event.get("event_type") or ""))
    if str(event.get("status_flag") or "").lower() == "all_in":
        return {
            SemanticType.CALL: SemanticType.CALL_ALL_IN,
            SemanticType.BET: SemanticType.BET_ALL_IN,
            SemanticType.RAISE_TO: SemanticType.RAISE_TO_ALL_IN,
        }.get(semantic, semantic)
    return semantic


def _event_frame(event: Mapping[str, Any]) -> int | None:
    source = event.get("source")
    return _safe_int(event.get("source_frame_index")) or _safe_int(
        source.get("source_frame_index")
        if isinstance(source, Mapping)
        else None
    )


def _event_merge_pos(event: Mapping[str, Any]) -> int | None:
    source = event.get("source")
    return _safe_int(event.get("merge_frame_pos")) or _safe_int(
        source.get("merge_frame_pos") if isinstance(source, Mapping) else None
    )


def _project_primary_expected_actor_trace(
    hand: MutableMapping[str, Any],
    *,
    base_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Project PRIMARY's same-pass decisions without replaying betting state."""

    primary_report = dict(hand.get("primary_betting_report") or {})
    trace = [
        dict(step)
        for step in primary_report.get("expected_actor_flow") or []
        if isinstance(step, Mapping)
    ]
    primary_events = [
        dict(event)
        for event in hand.get("primary_betting_events") or []
        if isinstance(event, Mapping)
    ]
    report = {
        **dict(base_report),
        "version": "expected_actor_v2_same_pass_projection",
        "authority_mode": "PRIMARY_RECONSTRUCTION_PROJECTION",
        "state_owner": "PRIMARY_BettingRound",
        "actor_order_authority": (
            "BettingRound.next_actor/current_reconstruction_state"
        ),
        "late_state_rebuild": False,
        "computed_before_required_response_resolution": bool(
            (primary_report.get("expected_actor_contract") or {}).get(
                "computed_before_required_response_resolution"
            )
        ),
        "events": [],
        "disabled_reason": primary_report.get("disabled_reason"),
        "resolved_by_chat": 0,
        "resolved_by_expected_order_evidence": 0,
        "contradictions": sum(
            bool(step.get("actor_conflict")) for step in trace
        ),
        "illegal_actor_candidates_rejected": sum(
            str(step.get("action_disposition") or "") == "CONTRADICTED"
            for step in trace
        ),
        "multiple_roi_ambiguities_resolved": 0,
    }

    collections = {
        "preflop": "preflop_events",
        "flop": "flop_events",
        "turn": "turn_events",
        "river": "river_events",
    }
    unmatched_primary = set(range(len(primary_events)))
    for street, collection in collections.items():
        for event in list(hand.get(collection) or []):
            if str(event.get("event_type") or "") not in ACTION_EVENTS:
                continue
            semantic = _semantic(event).value
            frame = _event_frame(event)
            merge_pos = _event_merge_pos(event)
            candidates: list[int] = []
            for index in sorted(unmatched_primary):
                primary = primary_events[index]
                primary_semantic = str(primary.get("semantic_action") or "")
                semantic_matches = bool(
                    primary_semantic == semantic
                    or (
                        semantic == SemanticType.ALL_IN.value
                        and "ALL_IN" in primary_semantic
                    )
                )
                same_boundary = bool(
                    frame is not None
                    and frame
                    in {
                        _safe_int(primary.get("source_frame_index")),
                        _safe_int(primary.get("event_source_frame")),
                        _safe_int(primary.get("confirmation_frame")),
                    }
                ) or bool(
                    merge_pos is not None
                    and merge_pos == _safe_int(primary.get("merge_frame_pos"))
                )
                if (
                    str(primary.get("street") or "") == street
                    and semantic_matches
                    and same_boundary
                ):
                    candidates.append(index)
            matched = primary_events[candidates[0]] if len(candidates) == 1 else None
            if len(candidates) == 1:
                unmatched_primary.discard(candidates[0])

            expected_name = (
                str(matched.get("expected_actor") or "").strip() or None
                if matched is not None
                else None
            )
            expected_seat = (
                _safe_int(matched.get("expected_actor_seat"))
                if matched is not None
                else None
            )
            observed_name = str(event.get("actor") or "").strip() or None
            actor_is_resolved = bool(
                event.get("actor_resolved") and not event.get("unresolved_actor")
            )
            resolution = "UNRESOLVED"
            if matched is not None and actor_is_resolved and observed_name == expected_name:
                resolution = "SUPPORTED"
                report["resolved_by_chat"] += 1
            elif (
                matched is not None
                and actor_is_resolved
                and observed_name
                and expected_name
                and observed_name != expected_name
            ):
                resolution = "CONTRADICTED"
                report["contradictions"] += 1
            elif matched is not None and not actor_is_resolved and expected_name:
                # This is a projection of an already accepted PRIMARY action,
                # not a late order-based rewrite or a new inference family.
                event["actor"] = expected_name
                event["actor_seat"] = expected_seat
                event["actor_resolved"] = True
                event["unresolved_actor"] = False
                event["actor_resolution_mode"] = (
                    "projected_from_same_pass_primary_expected_actor"
                )
                resolution = "DERIVED"
                report["resolved_by_expected_order_evidence"] += 1

            event["expected_actor"] = expected_name
            event["expected_actor_seat"] = expected_seat
            event["actor_confidence_status"] = resolution
            event["actor_evidence"] = {
                "authority_mode": report["authority_mode"],
                "primary_event_id": (
                    matched.get("primary_event_id")
                    if matched is not None
                    else None
                ),
                "matched_same_physical_boundary": bool(matched is not None),
                "late_state_rebuild": False,
            }
            report["events"].append(
                {
                    "street": street,
                    "timestamp": (event.get("source") or {}).get("timestamp"),
                    "event_type": event.get("event_type"),
                    "expected_actor_seat": expected_seat,
                    "expected_actor": expected_name,
                    "resolved_actor_seat": event.get("actor_seat"),
                    "resolved_actor": event.get("actor"),
                    "status": resolution,
                    "evidence": dict(event["actor_evidence"]),
                }
            )

    report["same_pass_transition_trace"] = trace
    report["final_state"] = dict(primary_report.get("final_state") or {})
    hand["expected_actor_report"] = report
    return report


def apply_expected_actor_engine(
    hand: MutableMapping[str, Any],
    *,
    anchors: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Annotate and conservatively resolve action actors in one assembled hand."""

    seats = _seat_map(hand)
    active_names = {
        str(name) for name in hand.get("active_players_at_hand_start") or [] if str(name).strip()
    }
    if not active_names:
        active_names = set(seats.values())
    active_seats = sorted(seat for seat, name in seats.items() if name in active_names)
    player_to_seat = {name: seat for seat, name in seats.items()}
    sb_seat = _forced_seat(hand, "posts_small_blind")
    bb_seat = _forced_seat(hand, "posts_big_blind")
    button_seat = derive_button_seat(active_seats=active_seats, sb_seat=sb_seat)
    hand["button_seat"] = button_seat

    report: dict[str, Any] = {
        "version": "expected_actor_v1",
        "button_seat": button_seat,
        "sb_seat": sb_seat,
        "bb_seat": bb_seat,
        "active_seats_at_start": active_seats,
        "resolved_by_chat": 0,
        "resolved_by_expected_order_evidence": 0,
        "contradictions": 0,
        "illegal_actor_candidates_rejected": 0,
        "multiple_roi_ambiguities_resolved": 0,
        "events": [],
        "disabled_reason": None,
    }
    primary_report = hand.get("primary_betting_report")
    if isinstance(primary_report, Mapping) and isinstance(
        primary_report.get("expected_actor_contract"), Mapping
    ):
        return _project_primary_expected_actor_trace(hand, base_report=report)
    if len(active_seats) < 2 or bb_seat is None or button_seat is None:
        report["disabled_reason"] = "position_basis_missing"
        hand["expected_actor_report"] = report
        return report

    preflop_seats = clockwise_after(bb_seat, active_seats)
    preflop_order = [seats[seat] for seat in preflop_seats]
    model = BettingRound(
        [seats[seat] for seat in active_seats],
        street="preflop",
        stacks=dict(hand.get("starting_stacks") or {}),
        action_order=preflop_order,
        first_actor=preflop_order[0],
        enforce_action_order=True,
        minimum_open_size=int((hand.get("blinds") or {}).get("big_blind") or 0),
    )
    for forced in hand.get("forced_bets") or []:
        semantic = _semantic(forced)
        actor = str(forced.get("actor") or "").strip()
        amount = _safe_int(forced.get("amount"))
        if actor in model.players and amount is not None:
            model.observe_forced_bet(semantic, actor, amount)

    anchor_map = anchors or {}
    collections = {
        "preflop": "preflop_events",
        "flop": "flop_events",
        "turn": "turn_events",
        "river": "river_events",
    }
    for street in STREETS:
        if street != "preflop":
            postflop_seats = clockwise_after(button_seat, active_seats)
            postflop_order = [seats[seat] for seat in postflop_seats]
            first = next(
                (name for name in postflop_order if name in model.eligible_players),
                None,
            )
            model.start_new_street(
                street, action_order=postflop_order, first_actor=first
            )

        for event in list(hand.get(collections[street]) or []):
            if str(event.get("event_type") or "") not in ACTION_EVENTS:
                continue
            expected_name = model.next_actor()
            expected_seat = player_to_seat.get(expected_name) if expected_name else None
            raw_chat_actor = str(
                event.get("actor_raw") or event.get("actor") or ""
            ).strip() or None
            actor_is_resolved = bool(
                event.get("actor_resolved") and not event.get("unresolved_actor")
            )
            observed_name = (
                str(event.get("actor") or "").strip() or None
                if actor_is_resolved
                else None
            )
            observed_seat = (
                _safe_int(event.get("actor_seat")) if actor_is_resolved else None
            )
            visual = _local_visual_evidence(
                event, anchor_map, expected_seat=expected_seat
            )
            candidate_model = deepcopy(model)
            candidate = candidate_model.apply(
                _semantic(event), expected_name, _safe_int(event.get("amount"))
            )
            math_possible = bool(
                expected_name is not None
                and candidate.status is not ValidationStatus.CONTRADICTED
            )
            chat_matches = bool(observed_name and observed_name == expected_name)
            chat_conflicts = bool(observed_name and expected_name and observed_name != expected_name)
            evidence = {
                "expected_actor_seat": expected_seat,
                "expected_actor": expected_name,
                "chat_actor": observed_name,
                "chat_actor_seat": observed_seat,
                "chat_actor_raw": raw_chat_actor,
                "chat_actor_resolved": actor_is_resolved,
                **visual,
                "math_possible_actor_candidates": [expected_seat] if math_possible and expected_seat is not None else [],
                "math_contradictions": list(candidate.contradictions),
            }

            resolution = "UNRESOLVED"
            actor_to_apply = observed_name
            if chat_matches:
                resolution = "SUPPORTED"
                report["resolved_by_chat"] += 1
            elif chat_conflicts:
                resolution = "CONTRADICTED"
                report["contradictions"] += 1
                if candidate.contradictions:
                    report["illegal_actor_candidates_rejected"] += 1
            elif expected_name is not None and math_possible:
                visual_support = bool(
                    visual["expected_roi_changed"] or visual["expected_highlighted"]
                )
                stack_support = bool(visual["expected_stack_decreased"])
                non_monetary = str(event.get("event_type") or "") not in MONETARY_EVENTS
                if visual_support and (non_monetary or stack_support or visual["expected_roi_changed"]):
                    event["actor"] = expected_name
                    event["actor_seat"] = expected_seat
                    event["actor_resolved"] = True
                    event["unresolved_actor"] = False
                    event["actor_resolution_mode"] = "derived_by_expected_order_evidence"
                    resolution = "DERIVED"
                    actor_to_apply = expected_name
                    report["resolved_by_expected_order_evidence"] += 1
                    if visual["roi_multiple_changed"]:
                        report["multiple_roi_ambiguities_resolved"] += 1
                else:
                    # Advance only the internal shadow order.  The public actor
                    # remains unresolved because expected order alone is not
                    # enough evidence for attribution.
                    actor_to_apply = expected_name
                    evidence["state_advanced_without_actor_assignment"] = True

            event["expected_actor_seat"] = expected_seat
            event["expected_actor"] = expected_name
            event["actor_evidence"] = evidence
            event["actor_confidence_status"] = resolution

            if actor_to_apply in model.players:
                applied = model.apply(
                    _semantic(event), actor_to_apply, _safe_int(event.get("amount"))
                )
                illegal_codes = {
                    str(row.get("code") or "") for row in applied.contradictions
                }.intersection(
                    {
                        "action_from_folded_player",
                        "action_from_all_in_player",
                        "actor_has_no_pending_response",
                        "action_out_of_turn",
                    }
                )
                if illegal_codes:
                    report["illegal_actor_candidates_rejected"] += 1
                if applied.status is ValidationStatus.CONTRADICTED and resolution != "CONTRADICTED":
                    event["actor_confidence_status"] = "CONTRADICTED"
                    report["contradictions"] += 1

            report["events"].append(
                {
                    "street": street,
                    "timestamp": (event.get("source") or {}).get("timestamp"),
                    "event_type": event.get("event_type"),
                    "expected_actor_seat": expected_seat,
                    "expected_actor": expected_name,
                    "resolved_actor_seat": event.get("actor_seat"),
                    "resolved_actor": event.get("actor"),
                    "status": event.get("actor_confidence_status"),
                    "evidence": evidence,
                }
            )

    report["final_state"] = model.public()
    hand["expected_actor_report"] = report
    return report


__all__ = [
    "apply_expected_actor_engine",
    "clockwise_after",
    "derive_button_seat",
]

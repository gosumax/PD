"""Human-readable renderer for authoritative structured hand records."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional


def _chips(value: Any) -> str:
    if value is None:
        return "UNKNOWN"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "UNKNOWN"


def _actor(event: Mapping[str, Any]) -> str:
    return str(
        event.get("actor")
        or event.get("nick_resolved")
        or event.get("nick_raw")
        or "UNKNOWN_ACTOR"
    ).strip()


def _amount(event: Mapping[str, Any]) -> Optional[int]:
    for key in ("incremental_amount", "amount", "raise_to", "target"):
        try:
            value = event.get(key)
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _render_action(event: Mapping[str, Any]) -> str:
    actor = _actor(event)
    action = str(
        event.get("semantic_action") or event.get("event_type") or "UNRESOLVED_ACTION"
    ).strip().upper()
    amount = _amount(event)
    all_in = bool(event.get("all_in")) or "ALL_IN" in action
    if action in {"FOLD", "FOLDS"}:
        text = f"{actor} folds"
    elif action in {"CHECK", "CHECKS"}:
        text = f"{actor} checks"
    elif action in {"CALL", "CALLS", "CALL_ALL_IN"}:
        text = f"{actor} calls {_chips(amount)}"
    elif action in {"BET", "BETS", "BET_ALL_IN"}:
        text = f"{actor} bets {_chips(amount)}"
    elif action in {"RAISE", "RAISES", "RAISE_TO", "RAISES_TO", "RAISE_TO_ALL_IN"}:
        target = event.get("raise_to") or event.get("target") or event.get("total_street_contribution") or amount
        text = f"{actor} raises to {_chips(target)}"
    else:
        text = f"{actor} {action.lower()}"
        if amount is not None:
            text += f" {_chips(amount)}"
    if all_in and "all-in" not in text:
        text += " and is all-in"
    if event.get("actor_resolved") is False:
        text += " [UNRESOLVED ACTOR]"
    return text


def _board_cards(hand: Mapping[str, Any], street: str) -> List[str]:
    board = dict(hand.get("board") or {})
    if street == "flop":
        return [str(card) for card in list(board.get("flop") or [])]
    value = board.get(street)
    return [str(value)] if value else []


def _rules_verdict(hand: Mapping[str, Any]) -> str:
    for key in ("rules_verdict", "shadow_rules_verdict"):
        value = hand.get(key)
        if value:
            return str(value)
    report = dict(hand.get("shadow_nlhe_rules") or hand.get("rules_validation") or {})
    summary = dict(report.get("summary") or {})
    if summary:
        impossible = int(summary.get("impossible_count") or 0)
        return "VALID" if impossible == 0 else "INVALID"
    return "UNRESOLVED"


def _ledger_verdict(hand: Mapping[str, Any]) -> str:
    for key in ("ledger_verdict", "settlement_status"):
        value = hand.get(key)
        if value:
            return str(value)
    for key in ("primary_ledger_projection", "ledger_validation", "stack_state"):
        report = dict(hand.get(key) or {})
        for status_key in ("status", "settlement_status", "verdict"):
            if report.get(status_key):
                return str(report[status_key])
    return "UNRESOLVED"


def _render_unresolved(item: Mapping[str, Any]) -> str:
    field = item.get("field")
    if field:
        return f"{field}: {item.get('reason') or item.get('status') or 'UNRESOLVED'}"
    kind = str(item.get("kind") or item.get("code") or item.get("type") or "unresolved_fact")
    subject = str(item.get("event_type") or item.get("field") or "fact")
    context = []
    if item.get("street"):
        context.append(str(item["street"]))
    actor = item.get("actor") or item.get("actor_raw")
    if actor:
        context.append(f"actor={actor}")
    reason = (
        item.get("reason")
        or item.get("unknown_actor_reason_code")
        or item.get("exclusion_status")
        or item.get("status")
        or "UNRESOLVED"
    )
    suffix = f" ({', '.join(context)})" if context else ""
    return f"{kind}: {subject}{suffix} — {reason}"


def render_hand_history(hand: Mapping[str, Any]) -> str:
    """Render one hand without changing or filling its structured truth."""
    identity = dict(hand.get("identity") or {})
    room_number = hand.get("room_hand_number") or dict(identity.get("room_hand_number") or {}).get("value")
    local_index = hand.get("local_hand_index") or identity.get("local_hand_index") or "?"
    epoch_id = hand.get("authoritative_epoch_id") or identity.get("authoritative_epoch_id") or "UNKNOWN"
    hand_label = str(room_number) if room_number else f"LOCAL-H{local_index} / {epoch_id}"
    table = dict(hand.get("table") or {})
    seat_map = {
        int(seat): str(player)
        for seat, player in dict(hand.get("seat_map") or table.get("seat_map") or {}).items()
    }
    starting = dict(hand.get("starting_stacks") or {})
    lines: List[str] = [f"PokerDom Hand #{hand_label}"]
    lines.append(
        f"Table {table.get('table_size') or len(seat_map) or 'UNKNOWN'}-max; "
        f"Button: Seat {hand.get('button_seat') or table.get('button_seat') or 'UNKNOWN'}"
    )
    lines.append("")
    for seat, player in sorted(seat_map.items()):
        lines.append(f"Seat {seat}: {player} ({_chips(starting.get(player))})")

    forced_source = (
        hand.get("canonical_forced_bets")
        if "canonical_forced_bets" in hand
        else hand.get("forced_bets")
    )
    forced = [dict(row) for row in forced_source or [] if isinstance(row, dict)]
    antes = [row for row in forced if str(row.get("event_type") or "") == "posts_ante" and row.get("actor_resolved", True)]
    small = [row for row in forced if str(row.get("event_type") or "") == "posts_small_blind" and row.get("actor_resolved", True)]
    big = [row for row in forced if str(row.get("event_type") or "") == "posts_big_blind" and row.get("actor_resolved", True)]
    lines.append("")
    if antes:
        values = {row.get("amount") for row in antes}
        if len(values) == 1:
            lines.append(f"Ante: {_chips(next(iter(values)))}")
        else:
            lines.extend(f"Ante: {_actor(row)} {_chips(row.get('amount'))}" for row in antes)
    else:
        lines.append("Ante: UNKNOWN")
    lines.append(
        f"SB: {_actor(small[0])} {_chips(small[0].get('amount'))}"
        if small
        else "SB: UNKNOWN"
    )
    lines.append(
        f"BB: {_actor(big[0])} {_chips(big[0].get('amount'))}"
        if big
        else "BB: UNKNOWN"
    )

    actions = dict(hand.get("actions_by_street") or {})
    completion_audit = dict(
        (hand.get("primary_betting_report") or {}).get(
            "betting_round_completion_audit"
        )
        or {}
    )
    canonical_path_blocked = False
    for street in ("preflop", "flop", "turn", "river"):
        if street == "preflop":
            header = "*** PREFLOP ***"
        else:
            cards = " ".join(_board_cards(hand, street))
            physical = bool(cards)
            street_actions = list(actions.get(street) or [])
            if not physical and not street_actions:
                continue
            header = f"*** {street.upper()} *** [{cards or '??'}]"
        lines.extend(["", header])
        if street != "preflop" and canonical_path_blocked:
            lines.append(
                "PHYSICAL BOARD EVIDENCE ONLY — NOT CANONICAL: "
                "previous betting round has an unresolved required response"
            )
        street_actions = list(actions.get(street) or [])
        if street_actions:
            lines.extend(_render_action(event) for event in street_actions)
        street_state = dict(completion_audit.get(street) or {})
        blockers = [
            dict(row)
            for row in street_state.get("remaining_blockers") or []
            if isinstance(row, Mapping)
        ]
        for blocker in blockers:
            actor = str(blocker.get("actor") or "UNKNOWN_ACTOR")
            hypotheses = ", ".join(
                str(row.get("semantic_action") or "")
                for row in blocker.get("legal_action_hypotheses") or []
                if isinstance(row, Mapping)
            )
            lines.append(
                f"UNRESOLVED: {actor} required response"
                + (f" [{hypotheses}]" if hypotheses else "")
            )
        if canonical_path_blocked and not street_actions and not blockers:
            pass
        elif not street_actions and not blockers and bool(
            street_state.get("all_in_lock")
        ):
            lines.append("No betting action required (all-in lock)")
        elif not street_actions and not blockers:
            lines.append("UNRESOLVED ACTIONS")
        if blockers or (
            bool(street_state.get("reached"))
            and not bool(street_state.get("round_closed"))
        ):
            canonical_path_blocked = True

    shown_cards = [dict(row) for row in hand.get("shown_cards") or [] if isinstance(row, dict)]
    showdown_events = list(hand.get("showdown_events") or [])
    if shown_cards or showdown_events:
        lines.extend(["", "*** SHOWDOWN ***"])
        for shown in shown_cards:
            cards = " ".join(str(card) for card in list(shown.get("cards") or [])) or "?? ??"
            show_type = str(shown.get("show_type") or "SHOWN_CARDS")
            lines.append(f"{shown.get('player') or 'UNKNOWN_ACTOR'} shows [{cards}] ({show_type})")
        if not shown_cards:
            lines.append("Shown cards: UNKNOWN")

    lines.extend(["", "*** SUMMARY ***"])
    settlement = dict(hand.get("settlement") or {})
    returned_rows = (
        list(settlement.get("uncalled_returns") or [])
        if "uncalled_returns" in settlement
        else list(hand.get("uncalled_bet_returned_events") or [])
    )
    for returned in returned_rows:
        lines.append(f"Uncalled bet returned to {_actor(returned)}: {_chips(returned.get('amount'))}")
    winner_rows = (
        list(settlement.get("payouts") or [])
        if "payouts" in settlement
        else list(hand.get("winner_events") or [])
    )
    winners = [dict(row) for row in winner_rows if isinstance(row, dict)]
    if winners:
        for winner in winners:
            lines.append(f"{_actor(winner)} wins {_chips(winner.get('amount'))}")
    else:
        lines.append("Winner: UNKNOWN")
    pot = hand.get("pot_total")
    if pot is None:
        pot = settlement.get("observed_payout_total")
    if pot is None:
        pot = settlement.get("pot")
    lines.append(f"Pot: {_chips(pot)}")
    lines.append(f"Hand end: {dict(hand.get('hand_end') or {}).get('status') or 'HAND_END_PARTIAL'}")
    lines.append(f"Rules: {_rules_verdict(hand)}")
    lines.append(f"Ledger: {_ledger_verdict(hand)}")
    unresolved = list(hand.get("unresolved_facts") or hand.get("unresolved_items") or [])
    lines.append(f"Unresolved facts: {len(unresolved)}")
    for item in unresolved:
        if isinstance(item, Mapping):
            lines.append(f"- {_render_unresolved(item)}")
        else:
            lines.append(f"- {item}")
    return "\n".join(lines).rstrip() + "\n"


def render_hand_histories(hands: Iterable[Mapping[str, Any]]) -> str:
    return "\n\n".join(render_hand_history(hand).rstrip() for hand in hands) + "\n"


__all__ = ["render_hand_histories", "render_hand_history"]

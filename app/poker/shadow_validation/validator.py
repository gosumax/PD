"""Read-only validator over existing assembled canonical PokerDom events."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any, Iterable, Mapping, Sequence

from app.poker.canonical_hand_start import (
    canonical_forced_bets,
    canonical_monetary_start_stacks,
    get_canonical_hand_start_state,
)

from .archetypes import GRAMMAR_FAMILIES, match_grammar_family
from .betting import BETTING_STREETS, BettingRound, ContributionLedger
from .lexicon import LexiconContext, PokerDomLexicon
from .models import (
    ACTION_TYPES,
    ALL_IN_TYPES,
    FORCED_BET_TYPES,
    PAYOUT_TYPES,
    SERVICE_TYPES,
    STREET_TYPES,
    SemanticType,
    ShadowHandState,
    ValidationStatus,
    canonical_semantic_type,
    worst_status,
)


LAYER_NAME = "pokerdom_formal_language_shadow_validator"
LAYER_VERSION = "1.0.0"
STATE_BY_STREET = {
    "preflop": ShadowHandState.PREFLOP,
    "flop": ShadowHandState.FLOP,
    "turn": ShadowHandState.TURN,
    "river": ShadowHandState.RIVER,
}
EXPECTED_STREET_SUCCESSOR = {
    "preflop": "flop",
    "flop": "turn",
    "turn": "river",
}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clockwise_after(anchor: int, seats: Sequence[int]) -> list[int]:
    cycle = sorted({int(seat) for seat in seats})
    return [seat for seat in cycle if seat > int(anchor)] + [
        seat for seat in cycle if seat <= int(anchor)
    ]


def _derive_button_seat(active_seats: Sequence[int], sb_seat: int | None) -> int | None:
    cycle = sorted({int(seat) for seat in active_seats})
    if sb_seat is None or sb_seat not in cycle or len(cycle) < 2:
        return None
    if len(cycle) == 2:
        return int(sb_seat)
    return int(cycle[(cycle.index(int(sb_seat)) - 1) % len(cycle)])


def _source(event: Mapping[str, Any]) -> dict[str, Any]:
    source = event.get("source")
    return dict(source) if isinstance(source, Mapping) else {}


def _actor(event: Mapping[str, Any]) -> str | None:
    value = str(event.get("actor") or event.get("actor_raw") or "").strip()
    return value or None


def _event_ref(event: Mapping[str, Any], fallback: int) -> int:
    source = _source(event)
    return int(
        _safe_int(source.get("event_index"))
        if _safe_int(source.get("event_index")) is not None
        else fallback
    )


def _raw_ocr(event: Mapping[str, Any]) -> str:
    source = _source(event)
    return str(
        source.get("raw_line")
        or event.get("raw_line")
        or event.get("raw_text")
        or ""
    )


def _reconstructed(event: Mapping[str, Any]) -> str:
    source = _source(event)
    return str(
        source.get("normalized_line")
        or event.get("normalized_line")
        or event.get("normalized_text")
        or _raw_ocr(event)
    )


def _canonical_events(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
    canonical_forced = canonical_forced_bets(hand)

    def with_canonical_forced(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        non_forced = [
            deepcopy(dict(event))
            for event in events
            if str(event.get("event_type") or "").strip().lower()
            not in {"posts_ante", "posts_small_blind", "posts_big_blind"}
        ]
        return canonical_forced + non_forced

    hh_rows = hand.get("hh_like_canonical_order")
    if isinstance(hh_rows, list):
        events = [
            deepcopy(dict(row.get("event") or {}))
            for row in hh_rows
            if isinstance(row, Mapping)
            and isinstance(row.get("event"), Mapping)
            and str((row.get("event") or {}).get("event_type") or "").strip()
        ]
        if events:
            return with_canonical_forced(events)

    collections: list[Iterable[Any]] = [
        hand.get("forced_bets") or [],
        hand.get("preflop_events") or [],
        [hand.get("flop_marker")] if isinstance(hand.get("flop_marker"), Mapping) else [],
        hand.get("flop_events") or [],
        [hand.get("turn_marker")] if isinstance(hand.get("turn_marker"), Mapping) else [],
        hand.get("turn_events") or [],
        [hand.get("river_marker")] if isinstance(hand.get("river_marker"), Mapping) else [],
        hand.get("river_events") or [],
        hand.get("showdown_events") or [],
        hand.get("uncalled_bet_returned_events") or [],
        hand.get("winner_events") or [],
    ]
    events = [
        deepcopy(dict(event))
        for collection in collections
        for event in collection
        if isinstance(event, Mapping)
    ]
    return with_canonical_forced(
        sorted(events, key=lambda event: _event_ref(event, 10**9))
    )


def _participants(hand: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    canonical = get_canonical_hand_start_state(hand)
    canonical_players = [
        str(player).strip()
        for player in canonical.get("players") or []
        if str(player or "").strip()
    ]
    if canonical_players:
        return tuple(dict.fromkeys(canonical_players))
    active = [
        str(player).strip()
        for player in hand.get("active_players_at_hand_start") or []
        if str(player).strip()
    ]
    seat_map = hand.get("seat_map") or {}
    if isinstance(seat_map, Mapping):
        def seat_key(item: tuple[Any, Any]) -> tuple[int, str]:
            seat = _safe_int(item[0])
            return (seat if seat is not None else 10**9, str(item[0]))

        seated = [
            str(player).strip()
            for _, player in sorted(seat_map.items(), key=seat_key)
            if str(player).strip()
        ]
    else:
        seated = []
    observed = [_actor(event) for event in events] if not (seated or active) else []
    names = tuple(
        dict.fromkeys(
            name for name in seated + active + observed if name is not None and str(name).strip()
        )
    )
    return names


def _starting_stacks(hand: Mapping[str, Any]) -> dict[str, int | None]:
    return canonical_monetary_start_stacks(hand)


def _cards(event: Mapping[str, Any]) -> list[str]:
    value = event.get("cards") or []
    return [str(card) for card in value if str(card).strip()] if isinstance(value, list) else []


def _event_status_bucket(row: Mapping[str, Any]) -> ValidationStatus:
    try:
        return ValidationStatus(str(row.get("status")))
    except ValueError:
        return ValidationStatus.UNRESOLVED


class ShadowPokerValidator:
    """Validate canonical hand streams without mutating production artifacts."""

    def __init__(self, *, enforce_action_order: bool = True) -> None:
        self.enforce_action_order = bool(enforce_action_order)
        self.lexicon = PokerDomLexicon()

    def validate_hand(self, hand: Mapping[str, Any]) -> dict[str, Any]:
        original = deepcopy(dict(hand))
        canonical_start = get_canonical_hand_start_state(original)
        events = _canonical_events(original)
        players = _participants(original, events)
        if len(players) < 2:
            return self._empty_report(
                hand_id=str(original.get("hand_id") or ""),
                reason="frozen_roster_has_fewer_than_two_players",
            )
        seat_map = {
            int(seat): str(name)
            for seat, name in dict(
                canonical_start.get("seat_to_player") or {}
            ).items()
            if _safe_int(seat) is not None and str(name or "").strip()
        }
        active = set(canonical_start.get("active_players") or players)
        active_seats = sorted(seat for seat, name in seat_map.items() if name in active)
        sb_seat = _safe_int(
            (canonical_start.get("small_blind") or {}).get("seat")
        )
        bb_seat = _safe_int(
            (canonical_start.get("big_blind") or {}).get("seat")
        )
        button_seat = _safe_int(canonical_start.get("button_seat"))
        action_orders: dict[str, list[str]] = {}
        if bb_seat is not None:
            action_orders["preflop"] = list(
                (canonical_start.get("positions") or {}).get("preflop_order")
                or [seat_map[s] for s in _clockwise_after(bb_seat, active_seats)]
            )
        if button_seat is not None:
            postflop = list(
                (canonical_start.get("positions") or {}).get("postflop_order")
                or [seat_map[s] for s in _clockwise_after(button_seat, active_seats)]
            )
            for street in ("flop", "turn", "river"):
                action_orders[street] = list(postflop)

        return self.validate_events(
            events,
            participants=players,
            stacks=_starting_stacks(original),
            hand_id=str(original.get("hand_id") or ""),
            expected_ante_count=len(original.get("active_players_at_hand_start") or players),
            board_payload={
                "flop": list(original.get("flop_cards") or []),
                "turn": list(original.get("turn_cards") or []),
                "river": list(original.get("river_cards") or []),
            },
            action_orders=action_orders,
        )

    def validate_events(
        self,
        events: Iterable[Mapping[str, Any]],
        *,
        participants: Sequence[str],
        stacks: Mapping[str, int | None] | None = None,
        hand_id: str = "shadow_hand",
        expected_ante_count: int | None = None,
        board_payload: Mapping[str, Sequence[str]] | None = None,
        action_orders: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        source_events = [deepcopy(dict(event)) for event in events]
        players = tuple(dict.fromkeys(str(player) for player in participants if str(player).strip()))
        if len(players) < 2:
            return self._empty_report(hand_id=hand_id, reason="participants_missing")

        order_by_street = {
            str(street): tuple(str(name) for name in order if str(name) in players)
            for street, order in dict(action_orders or {}).items()
        }
        preflop_order = order_by_street.get("preflop") or players
        round_model = BettingRound(
            players,
            street="preflop",
            stacks=stacks,
            action_order=preflop_order,
            first_actor=preflop_order[0] if preflop_order else None,
            enforce_action_order=self.enforce_action_order,
        )
        ledger = ContributionLedger(players)
        state = ShadowHandState.HAND_INIT
        current_street = "preflop"
        runout_mode = False
        chronology_index = 0
        reset_count = 0
        unique_ante_actors: set[str] = set()
        forced_phase_checked = False
        reports: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        max_aggression_depth = {street: 0 for street in BETTING_STREETS}
        board: dict[str, list[str]] = {
            key: [str(card) for card in value]
            for key, value in dict(board_payload or {}).items()
            if key in {"flop", "turn", "river"}
        }

        for position, event in enumerate(source_events):
            chronology_index += 1
            event_type_raw = str(event.get("event_type") or "")
            semantic = canonical_semantic_type(event_type_raw)
            if str(event.get("status_flag") or "").strip().lower() == "all_in":
                semantic = {
                    SemanticType.CALL: SemanticType.CALL_ALL_IN,
                    SemanticType.BET: SemanticType.BET_ALL_IN,
                    SemanticType.RAISE_TO: SemanticType.RAISE_TO_ALL_IN,
                }.get(semantic, semantic)
            actor = _actor(event)
            amount = _safe_int(event.get("amount"))
            raw = _raw_ocr(event)
            reconstructed = _reconstructed(event)
            source = _source(event)
            context = LexiconContext(
                hand_state=state,
                street=current_street,
                current_target=round_model.current_target,
                pending_responders=tuple(sorted(round_model.pending_responders)),
                actor_can_act=round_model.actor_can_act(actor),
                result_possible=round_model.hand_result or round_model.closed,
                aggression_possible=(
                    actor is not None
                    and round_model.actor_can_act(actor) is True
                    and not round_model.closed
                ),
            )
            lexical = self.lexicon.classify(
                raw,
                reconstructed_row=reconstructed,
                roster=players,
                context=context,
            ) if raw or reconstructed else None
            row: dict[str, Any] = {
                "event_position": int(position),
                "event_ref": _event_ref(event, position),
                "source_frame_index": _safe_int(source.get("source_frame_index")),
                "raw_ocr": raw,
                "reconstructed_row": reconstructed,
                "semantic_candidates": (
                    [candidate.to_dict() for candidate in lexical.candidates]
                    if lexical is not None
                    else []
                ),
                "canonical_event": {
                    "event_type": event_type_raw,
                    "semantic_type": semantic.value,
                    "actor": actor,
                    "amount": amount,
                    "street": str(event.get("street") or current_street),
                    "cards": _cards(event),
                    "primary": bool(event.get("primary")),
                    "primary_event_id": event.get("primary_event_id"),
                    "projection_status": event.get("projection_status"),
                },
                "validation_evidence": [],
                "contradictions": [],
                "unresolved": [],
                "grammar_family": None,
                "status": ValidationStatus.SUPPORTED.value,
                "state_before": state.value,
                "betting_before": round_model.public(),
            }
            row_status = ValidationStatus.SUPPORTED

            if semantic is SemanticType.UNKNOWN:
                row_status = ValidationStatus.UNRESOLVED
                row["unresolved"].append(
                    {
                        "code": "canonical_semantic_unknown",
                        "message": "Event is outside the known PokerDom semantic vocabulary.",
                    }
                )
            elif lexical is not None and lexical.candidates:
                top = lexical.candidates[0]
                compatible = self._lexical_semantics_compatible(
                    canonical=semantic, candidate=top.semantic_type
                )
                if compatible:
                    row["validation_evidence"].append(
                        f"lexical_phrase_match:{top.semantic_type.value}:{top.score:.3f}"
                    )
                    if lexical.status is ValidationStatus.WEAK:
                        row_status = worst_status(row_status, ValidationStatus.WEAK)
                elif top.score >= 0.82:
                    divergence_status = (
                        ValidationStatus.WEAK
                        if {semantic, top.semantic_type}
                        <= {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN}
                        else ValidationStatus.CONTRADICTED
                    )
                    row_status = worst_status(row_status, divergence_status)
                    target = row["unresolved"] if divergence_status is ValidationStatus.WEAK else row["contradictions"]
                    target.append(
                        {
                            "code": "canonical_lexical_semantic_divergence",
                            "message": "Preserved OCR evidence favors a different semantic candidate.",
                            "canonical": semantic.value,
                            "candidate": top.semantic_type.value,
                            "candidate_score": round(top.score, 6),
                        }
                    )

            if semantic not in FORCED_BET_TYPES and not forced_phase_checked:
                forced_phase_checked = True
                missing = max(0, int(expected_ante_count or 0) - len(unique_ante_actors))
                if expected_ante_count and missing:
                    diagnostics.append(
                        {
                            "code": "expected_forced_bet_missing",
                            "status": ValidationStatus.WEAK.value,
                            "expected_antes": int(expected_ante_count),
                            "observed_unique_antes": len(unique_ante_actors),
                            "missing": int(missing),
                            "synthetic_events_created": 0,
                        }
                    )

            if semantic in FORCED_BET_TYPES:
                if actor is not None and actor not in players:
                    row_status = worst_status(row_status, ValidationStatus.UNRESOLVED)
                    row["unresolved"].append(
                        {
                            "code": "forced_bet_actor_outside_frozen_roster",
                            "message": "Forced-bet actor is not resolved to the authoritative hand-start roster.",
                            "actor": actor,
                        }
                    )
                elif actor is None or amount is None:
                    row_status = worst_status(row_status, ValidationStatus.UNRESOLVED)
                    row["unresolved"].append(
                        {
                            "code": "forced_bet_actor_or_amount_missing",
                            "message": "Forced-bet structure cannot be proven without actor and amount.",
                        }
                    )
                else:
                    if semantic is SemanticType.ANTE:
                        unique_ante_actors.add(actor)
                    ledger.record_forced(semantic, actor, amount)
                    round_model.observe_forced_bet(semantic, actor, amount)
                    state = ShadowHandState.PREFLOP
                    row["validation_evidence"].append("canonical_forced_bet_reused")
            elif semantic in ACTION_TYPES:
                grammar = match_grammar_family(
                    street=current_street,
                    semantic_type=semantic,
                    target_before=round_model.current_target,
                )
                row["grammar_family"] = grammar
                if not grammar["compatible"]:
                    row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                    row["contradictions"].append(
                        {
                            "code": "grammar_family_incompatible",
                            "message": grammar["reason"],
                            "family": grammar["family"],
                        }
                    )
                action = round_model.apply(semantic, actor, amount)
                action_payload = action.to_dict()
                row["action_validation"] = action_payload
                row_status = worst_status(row_status, action.status)
                row["validation_evidence"].extend(action.evidence)
                row["contradictions"].extend(action.contradictions)
                row["unresolved"].extend(action.unresolved)
                if actor is not None and action.contribution_after >= action.contribution_before:
                    ledger.record_action(
                        actor=actor,
                        street=current_street,
                        contribution_before=action.contribution_before,
                        contribution_after=action.contribution_after,
                        all_in=action.resolved_semantic_type in ALL_IN_TYPES,
                    )
                max_aggression_depth[current_street] = max(
                    max_aggression_depth[current_street], action.aggression_depth
                )
                if action.hand_result:
                    state = ShadowHandState.RESULT
                elif action.all_in_lock:
                    state = ShadowHandState.RUNOUT
                    runout_mode = True
                elif state is ShadowHandState.HAND_INIT:
                    state = ShadowHandState.PREFLOP
            elif semantic in STREET_TYPES:
                target_street = semantic.value.lower()
                expected = EXPECTED_STREET_SUCCESSOR.get(current_street)
                if state in {ShadowHandState.RESULT, ShadowHandState.CLOSED}:
                    row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                    row["contradictions"].append(
                        {
                            "code": "street_after_hand_result",
                            "message": "Board street appears after the hand already reached result/closed state.",
                        }
                    )
                if target_street != expected:
                    row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                    row["contradictions"].append(
                        {
                            "code": "street_chronology_conflict",
                            "message": "Street marker does not follow poker chronology.",
                            "current_street": current_street,
                            "observed_street": target_street,
                            "expected_street": expected,
                        }
                    )
                if round_model.pending_responders and not runout_mode:
                    row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                    row["contradictions"].append(
                        {
                            "code": "street_before_pending_responses_complete",
                            "message": "Betting street advanced with outstanding responders.",
                            "pending_responders": sorted(round_model.pending_responders),
                        }
                    )
                if self._validate_board_transition(
                    board=board,
                    street=target_street,
                    cards=_cards(event),
                    row=row,
                ):
                    row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                current_street = target_street
                street_order = order_by_street.get(target_street) or players
                first_actor = next(
                    (name for name in street_order if name in round_model.eligible_players),
                    None,
                )
                round_model.start_new_street(
                    target_street,
                    action_order=street_order,
                    first_actor=first_actor,
                )
                if runout_mode:
                    round_model.pending_responders.clear()
                    round_model.closed = True
                    round_model.all_in_lock = True
                    state = ShadowHandState.RUNOUT
                    row["validation_evidence"].append("street_is_all_in_runout")
                else:
                    state = STATE_BY_STREET[target_street]
            elif semantic is SemanticType.UNCALLED_RETURN:
                if actor is None or amount is None:
                    row_status = worst_status(row_status, ValidationStatus.UNRESOLVED)
                    row["unresolved"].append(
                        {
                            "code": "uncalled_return_actor_or_amount_missing",
                            "message": "Uncalled return needs actor and amount.",
                        }
                    )
                else:
                    # Settlement rows can be emitted after a later board marker
                    # while still returning chips from the preceding betting
                    # street.  The canonical event street is therefore the
                    # accounting authority; ``current_street`` is only a
                    # fallback for legacy rows that do not carry one.
                    event_street = str(event.get("street") or "").strip().lower()
                    return_street = (
                        event_street
                        if event_street in BETTING_STREETS
                        else current_street
                    )
                    validation = ledger.validate_return(actor, amount, return_street)
                    row["return_validation_street"] = return_street
                    row["return_validation"] = validation
                    if validation["supported"]:
                        row["validation_evidence"].append("uncalled_return_matches_unmatched_contribution")
                    else:
                        row_status = worst_status(row_status, ValidationStatus.CONTRADICTED)
                        row["contradictions"].append(
                            {
                                "code": "uncalled_return_mismatch",
                                "message": "Returned amount differs from the effective unmatched contribution.",
                                **validation,
                            }
                        )
                    ledger.record_return(actor, amount)
            elif semantic in PAYOUT_TYPES:
                if actor is None or amount is None:
                    row_status = worst_status(row_status, ValidationStatus.UNRESOLVED)
                    row["unresolved"].append(
                        {
                            "code": "payout_actor_or_amount_missing",
                            "message": "Payout accounting needs actor and amount.",
                        }
                    )
                else:
                    pot = "main" if semantic is SemanticType.MAIN_POT_PAYOUT else str(event.get("pot_id") or "side_1")
                    ledger.record_payout(actor=actor, amount=amount, pot=pot, event_ref=row["event_ref"])
                    row["validation_evidence"].append("payout_appended_without_single_winner_assumption")
                    state = ShadowHandState.RESULT
            elif semantic in {
                SemanticType.SHOWS_HAND,
                SemanticType.SHOWS_COMBINATION,
                SemanticType.MUCKS_HAND,
            }:
                payload_kind = (
                    SemanticType.BEST_FIVE.value
                    if semantic is SemanticType.SHOWS_COMBINATION
                    else SemanticType.HOLE_CARDS.value
                )
                row["card_payload_kind"] = payload_kind
                row["validation_evidence"].append(f"shown_cards_kept_separate:{payload_kind}")
                if state not in {ShadowHandState.RESULT, ShadowHandState.CLOSED}:
                    state = ShadowHandState.SHOWDOWN
            elif semantic in SERVICE_TYPES:
                row["validation_evidence"].append("service_event_preserves_betting_state")
            elif semantic is SemanticType.NEW_HAND:
                reset_count += 1
                ledger = ContributionLedger(players)
                round_model = BettingRound(
                    players,
                    street="preflop",
                    stacks=stacks,
                    action_order=players,
                    enforce_action_order=self.enforce_action_order,
                )
                state = ShadowHandState.HAND_INIT
                current_street = "preflop"
                runout_mode = False
                unique_ante_actors.clear()
                forced_phase_checked = False
                row["validation_evidence"].append("new_hand_resets_all_shadow_state")
            elif semantic is SemanticType.HAND_FINISHED:
                state = ShadowHandState.CLOSED
                round_model.closed = True
                round_model.pending_responders.clear()
                row["validation_evidence"].append("hand_boundary_closes_shadow_state")

            row["status"] = row_status.value
            row["state_after"] = state.value
            row["betting_after"] = round_model.public()
            row["chronology_index"] = int(chronology_index)
            reports.append(row)

        if expected_ante_count and not forced_phase_checked:
            missing = max(0, int(expected_ante_count) - len(unique_ante_actors))
            if missing:
                diagnostics.append(
                    {
                        "code": "expected_forced_bet_missing",
                        "status": ValidationStatus.WEAK.value,
                        "expected_antes": int(expected_ante_count),
                        "observed_unique_antes": len(unique_ante_actors),
                        "missing": int(missing),
                        "synthetic_events_created": 0,
                    }
                )

        accounting = ledger.public(
            folded_players=[
                name for name, player in round_model.players.items() if player.folded
            ]
        )
        if accounting["payout_total"] and not accounting["payout_matches_contributions"]:
            diagnostics.append(
                {
                    "code": "pot_accounting_mismatch",
                    "status": ValidationStatus.CONTRADICTED.value,
                    "message": "Observed payouts do not equal net contributions.",
                    "suspicious_numeric_set": [
                        accounting["total_pot"], accounting["payout_total"]
                    ],
                }
            )

        status_counts = Counter(str(row["status"]) for row in reports)
        statuses = [_event_status_bucket(row) for row in reports]
        for diagnostic in diagnostics:
            try:
                statuses.append(ValidationStatus(str(diagnostic["status"])))
            except ValueError:
                statuses.append(ValidationStatus.UNRESOLVED)
        overall = worst_status(*statuses) if statuses else ValidationStatus.UNRESOLVED
        return {
            "layer": LAYER_NAME,
            "version": LAYER_VERSION,
            "mode": "shadow_diagnostic",
            "authority": False,
            "production_mutation": False,
            "gpt_api_calls": 0,
            "hand_id": str(hand_id),
            "overall_status": overall.value,
            "status_counts": {
                status.value: int(status_counts.get(status.value, 0))
                for status in ValidationStatus
            },
            "state": {
                "hand_state": state.value,
                "current_street": current_street,
                "runout_mode": bool(runout_mode),
                "chronology_events": int(chronology_index),
                "reset_count": int(reset_count),
                "betting_round": round_model.public(),
            },
            "recursive_betting_grammar": {
                "depth_independent": True,
                "hardcoded_max_raise_depth": None,
                "max_aggression_depth_by_street": max_aggression_depth,
                "max_preflop_n_bet": (
                    max_aggression_depth["preflop"] + 1
                    if max_aggression_depth["preflop"]
                    else None
                ),
                "families": deepcopy(GRAMMAR_FAMILIES),
            },
            "accounting": accounting,
            "events": reports,
            "diagnostics": diagnostics,
            "raw_evidence_preserved": all(
                report["raw_ocr"] == _raw_ocr(source_events[index])
                for index, report in enumerate(reports)
            ),
        }

    @staticmethod
    def _lexical_semantics_compatible(
        *, canonical: SemanticType, candidate: SemanticType
    ) -> bool:
        if canonical is candidate:
            return True
        compatible_groups = (
            {SemanticType.RAISE_TO, SemanticType.RAISE_TO_ALL_IN},
            {SemanticType.CALL, SemanticType.CALL_ALL_IN},
            {SemanticType.BET, SemanticType.BET_ALL_IN},
            {SemanticType.SHOWS_HAND, SemanticType.SHOWS_COMBINATION},
        )
        return any({canonical, candidate} <= group for group in compatible_groups)

    @staticmethod
    def _validate_board_transition(
        *,
        board: dict[str, list[str]],
        street: str,
        cards: list[str],
        row: dict[str, Any],
    ) -> bool:
        contradicted = False
        if cards:
            board[street] = list(cards)
        if street == "turn" and board.get("flop") and len(board.get("turn") or []) >= 3:
            if board["turn"][:3] != board["flop"][:3]:
                contradicted = True
                row["contradictions"].append(
                    {
                        "code": "board_turn_prefix_conflict",
                        "message": "TURN first three cards differ from FLOP evidence.",
                    }
                )
        if street == "river" and board.get("turn") and len(board.get("river") or []) >= 4:
            if board["river"][:4] != board["turn"][:4]:
                contradicted = True
                row["contradictions"].append(
                    {
                        "code": "board_river_prefix_conflict",
                        "message": "RIVER first four cards differ from TURN evidence.",
                    }
                )
        return contradicted

    @staticmethod
    def _empty_report(*, hand_id: str, reason: str) -> dict[str, Any]:
        return {
            "layer": LAYER_NAME,
            "version": LAYER_VERSION,
            "mode": "shadow_diagnostic",
            "authority": False,
            "production_mutation": False,
            "gpt_api_calls": 0,
            "hand_id": hand_id,
            "overall_status": ValidationStatus.UNRESOLVED.value,
            "status_counts": {status.value: 0 for status in ValidationStatus},
            "events": [],
            "diagnostics": [{"code": reason, "status": ValidationStatus.UNRESOLVED.value}],
            "raw_evidence_preserved": True,
        }


__all__ = ["LAYER_NAME", "LAYER_VERSION", "ShadowPokerValidator"]

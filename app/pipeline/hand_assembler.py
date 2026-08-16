"""Hand assembly layer for building near-HH hand objects from canonical chat events."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.poker import NlheMttRulesValidator
from app.poker.preflop_legality import PreflopActionLegalityValidator
from app.poker.expected_actor import apply_expected_actor_engine
from app.poker.primary_betting import apply_primary_betting_reconstruction
from app.inference import run_hand_inference_layer
from app.pipeline.starting_stack_normalization import normalize_posted_ante_stacks
from app.poker.forced_blinds import (
    BlindObservation,
    contamination_matches,
    is_valid_blind_value,
    resolve_forced_blinds,
)


HAND_START_EVENT_TYPES = {"hand_start", "new_hand"}
ROSTER_EVENT_TYPES = {"player_joined", "player_left", "player_sit_out", "player_back_in", "player_time_bank"}
FORCED_BET_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
STREET_MARKER_EVENT_TO_STREET = {"street_flop": "flop", "street_turn": "turn", "street_river": "river"}
STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3, "showdown": 4, "hand_end": 5}
SHOWDOWN_EVENT_TYPES = {"shows", "shows_hand", "doesnt_show_hand"}
WINNER_EVENT_TYPES = {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}
ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
UNCALLED_EVENT_TYPES = {"uncalled_bet_returned"}
BLIND_LEVEL_EVENT_TYPES = {"blinds_set", "ante_set", "blind_level_up"}
FORCED_PHASE_STATE_AWAITING = "awaiting_forced_bets"
FORCED_PHASE_STATE_OPEN = "forced_phase_open"
FORCED_PHASE_STATE_LOCKED = "forced_phase_locked"
FORCED_PHASE_STATE_PREFLOP_OPEN = "preflop_open"
KNOWN_EVENT_TYPES = (
    HAND_START_EVENT_TYPES
    | ROSTER_EVENT_TYPES
    | FORCED_BET_EVENT_TYPES
    | set(STREET_MARKER_EVENT_TO_STREET.keys())
    | SHOWDOWN_EVENT_TYPES
    | WINNER_EVENT_TYPES
    | ACTION_EVENT_TYPES
    | UNCALLED_EVENT_TYPES
    | BLIND_LEVEL_EVENT_TYPES
    | {"hole_cards_dealt"}
)
STACK_UPDATE_EVENT_TYPES = FORCED_BET_EVENT_TYPES | ACTION_EVENT_TYPES | UNCALLED_EVENT_TYPES | WINNER_EVENT_TYPES
PREFLOP_ACTIVE_ACTION_TYPES = {"calls", "raises_to", "is_all_in", "bets", "checks", "folds"}
AMOUNT_REQUIRED_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {"calls", "raises_to", "bets", "is_all_in"} | UNCALLED_EVENT_TYPES | WINNER_EVENT_TYPES
UNKNOWN_EXCLUSION_EVENT_TYPES = FORCED_BET_EVENT_TYPES | ACTION_EVENT_TYPES | UNCALLED_EVENT_TYPES | SHOWDOWN_EVENT_TYPES | WINNER_EVENT_TYPES
ACTOR_REQUIRED_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {"calls", "raises_to", "bets", "is_all_in"} | UNCALLED_EVENT_TYPES | WINNER_EVENT_TYPES
DYNAMIC_ROSTER_BOOTSTRAP_EVENT_TYPES = FORCED_BET_EVENT_TYPES | ACTION_EVENT_TYPES | UNCALLED_EVENT_TYPES | SHOWDOWN_EVENT_TYPES | WINNER_EVENT_TYPES
STRUCTURAL_CODE_INVALID_HAND_STRUCTURE = "invalid_hand_structure"
IMPLICIT_HAND_START_EVENT_TYPES = (
    FORCED_BET_EVENT_TYPES
    | ACTION_EVENT_TYPES
    | {"hole_cards_dealt", "blinds_set", "ante_set"}
)
TAIL_ORPHAN_EVENT_TYPES = SHOWDOWN_EVENT_TYPES | WINNER_EVENT_TYPES | UNCALLED_EVENT_TYPES | set(STREET_MARKER_EVENT_TO_STREET.keys())
NOISE_LINE_CLASSES = {"system_noise", "player_chat", "unknown_noise"}
ANTE_BOUNDARY_LOOKAHEAD_EVENTS = 8
ANTE_BOUNDARY_LOOKAHEAD_SEC = 6.0
ANTE_BOUNDARY_MIN_EVENTS_SINCE_OPEN = 2
ANTE_OVERLAP_BOUNDARY_MIN_EVENTS_SINCE_OPEN = 9
ANTE_REPAIR_WEAK_BOUNDARY_MIN_EVENTS_SINCE_OPEN = 14
NON_PLAYER_ACTOR_TOKEN_HINTS = (
    "став",
    "ставк",
    "блайнд",
    "анте",
    "неуравнен",
    "получа",
    "возврат",
    "выигр",
    "пот",
    "банк",
    "карта",
    "доска",
    "show",
    "win",
    "ante",
    "blind",
    "call",
    "raise",
    "fold",
    "check",
    "bets",
    "all-in",
    "all in",
    "олл-ин",
    "оллин",
    "time bank",
)
UNKNOWN_ORDER_BASIS_BLOCKERS = {
    "bb_seat_unknown",
    "sb_seat_unknown",
    "preflop_actor_seat_missing",
    "insufficient_active_seats",
}
ORDER_BASIS_LEVEL_CONFIRMED = "confirmed_order_basis"
ORDER_BASIS_LEVEL_USABLE_DERIVED = "usable_derived_order_basis"
ORDER_BASIS_LEVEL_WEAK = "weak_order_basis"
ORDER_BASIS_LEVEL_UNUSABLE = "unusable_order_basis"
ORDER_BASIS_USABLE_LEVELS = {
    ORDER_BASIS_LEVEL_CONFIRMED,
    ORDER_BASIS_LEVEL_USABLE_DERIVED,
    ORDER_BASIS_LEVEL_WEAK,
}


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _safe_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _maybe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _event_type(event: Dict[str, Any]) -> str:
    return str(event.get("event_type") or "").strip().lower()


def _event_street(event: Dict[str, Any], default_street: str = "preflop") -> str:
    street = str(event.get("street") or "").strip().lower()
    if street in {"preflop", "flop", "turn", "river", "showdown"}:
        return street
    return default_street


def _street_rank(street: str) -> int:
    return int(STREET_RANK.get(str(street or "").strip().lower(), -1))


def _line_class(event: Dict[str, Any]) -> str:
    return str(event.get("line_class") or "").strip().lower()


def _is_noise_line_class(event: Dict[str, Any]) -> bool:
    return _line_class(event) in NOISE_LINE_CLASSES


def _extract_timestamp_anchor(event: Dict[str, Any]) -> Optional[str]:
    ts = str(event.get("timestamp") or "").strip()
    if ts:
        return ts
    text = str(event.get("raw_line") or event.get("normalized_line") or "").strip()
    if not text:
        return None
    match = re.search(r"\[(\d{1,2}[:°В°]\d{2})\]", text, flags=re.IGNORECASE)
    if match:
        return str(match.group(1) or "").strip() or None
    match = re.search(r"\b(\d{1,2}[:°В°]\d{2})\b", text, flags=re.IGNORECASE)
    if match:
        return str(match.group(1) or "").strip() or None
    return None


def _normalize_nick_key(value: str) -> str:
    out = str(value or "").strip().lower().replace("С‘", "Рµ")
    out = out.translate(
        str.maketrans(
            {
                "0": "o",
                "1": "l",
                "2": "z",
                "3": "e",
                "4": "a",
                "5": "s",
                "6": "b",
                "7": "t",
                "8": "b",
                "9": "g",
            }
        )
    )
    out = re.sub(r"[^a-zР°-СЏ0-9_.-]+", "", out, flags=re.IGNORECASE)
    return out


def _actor_candidate(raw_event: Dict[str, Any], *, override_actor: Optional[str] = None) -> str:
    if override_actor is not None:
        return str(override_actor or "").strip()
    return str(
        raw_event.get("nick_resolved")
        or raw_event.get("nick_raw")
        or raw_event.get("actor")
        or raw_event.get("actor_raw")
        or ""
    ).strip()


def _looks_like_non_player_actor(actor_raw: str) -> bool:
    raw = str(actor_raw or "").strip().lower()
    if not raw:
        return True
    if "unknown" in raw:
        return True
    if any(ch in raw for ch in ("?", "*", "[", "]", "{", "}")):
        return True
    normalized = _normalize_nick_key(raw)
    if not normalized:
        return True
    if len(normalized) == 1 and normalized.isdigit():
        return True
    if normalized in {"unknown", "unk", "na", "none", "null"}:
        return True
    if normalized.startswith("allin") or normalized.startswith("ante") or normalized.startswith("blind"):
        return True
    if normalized.startswith("stav") or normalized.startswith("fold") or normalized.startswith("call"):
        return True
    if normalized.startswith("raise") or normalized.startswith("check") or normalized.startswith("show"):
        return True
    if normalized.startswith("win") or normalized.startswith("time") or normalized.startswith("bank"):
        return True
    if normalized.startswith("neuravn") or normalized.startswith("stavk"):
        return True
    return any(token in raw for token in NON_PLAYER_ACTOR_TOKEN_HINTS)

def _alias_containment_score(actor_key: str, known_key: str) -> float:
    """Score alias matches where one nick is a noisy subset of another."""
    a = str(actor_key or "").strip()
    b = str(known_key or "").strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 4:
        return 0.0
    if a in b or b in a:
        shorter = float(min(len(a), len(b)))
        longer = float(max(len(a), len(b)))
        coverage = shorter / longer if longer > 0 else 0.0
        if coverage >= 0.45:
            return 0.90 + 0.09 * coverage
    # The real chat OCR repeatedly reads a leading Latin g as q while the
    # frozen seat nickname contains decorations (igOSUMaxme). Keep this narrow
    # to the observed head-glyph substitution plus literal containment.
    if a.startswith("q"):
        g_variant = f"g{a[1:]}"
        if g_variant in b:
            coverage = len(g_variant) / max(1, len(b))
            if coverage >= 0.45:
                return 0.90 + 0.09 * coverage
    return 0.0


def _gq_head_confusion_bonus(actor_key: str, candidate_key: str) -> float:
    """Narrow OCR bonus: allow g<->q drift when the remaining tail is near-identical."""
    a = str(actor_key or "").strip().lower()
    b = str(candidate_key or "").strip().lower()
    if not a or not b:
        return 0.0
    if len(a) != len(b) or len(a) < 5:
        return 0.0
    if a[0] == b[0]:
        return 0.0
    if {a[0], b[0]} != {"g", "q"}:
        return 0.0
    tail_ratio = SequenceMatcher(a=a[1:], b=b[1:]).ratio()
    if tail_ratio < 0.96:
        return 0.0
    head_ratio = SequenceMatcher(a=a, b=b).ratio()
    if head_ratio < 0.80:
        return 0.0
    return 0.08


class HandAssembler:
    """Assemble a sequence of canonical chat events into hand objects with inference."""

    def __init__(self, *, max_seats: int = 8) -> None:
        self.max_seats = max_seats
        self._rules_validator = NlheMttRulesValidator(max_seats=max_seats)
        self._preflop_legality_validator = PreflopActionLegalityValidator()
        self._runtime_timing: Optional[Dict[str, Any]] = None

    def _runtime_timing_start(self) -> None:
        self._runtime_timing = {
            "started_at": time.perf_counter(),
            "hands_finalized": 0,
            "stages_sec": defaultdict(float),
            "per_hand_finalize_summary": [],
        }

    def _runtime_timing_add_stage(self, stage: str, elapsed_sec: float) -> None:
        if not isinstance(self._runtime_timing, dict):
            return
        slot = self._runtime_timing.get("stages_sec")
        if isinstance(slot, dict):
            slot[str(stage)] = float(slot.get(str(stage), 0.0) or 0.0) + float(max(0.0, elapsed_sec))

    def _runtime_timing_finalize(self) -> Dict[str, Any]:
        data = dict(self._runtime_timing or {})
        started_at = float(data.get("started_at") or time.perf_counter())
        total_sec = max(0.0, float(time.perf_counter() - started_at))
        stages = {
            str(k): float(round(v, 6))
            for k, v in sorted(dict(data.get("stages_sec") or {}).items())
        }
        return {
            "hands_finalized": int(data.get("hands_finalized") or 0),
            "total_sec": float(round(total_sec, 6)),
            "stages_sec": stages,
            "per_hand_finalize_summary": list(data.get("per_hand_finalize_summary") or []),
        }

    def assemble(
        self,
        events: Iterable[Dict[str, Any]],
        *,
        seat_map: Optional[Dict[int, str]] = None,
        starting_stacks: Optional[Dict[str, int]] = None,
        room: str = "PokerDom",
        table: Optional[str] = None,
        timestamp: Optional[str] = None,
        table_anchor_stream: Optional[Dict[str, Any]] = None,
        epoch_production_values: Optional[Dict[str, Dict[str, Dict[int, Any]]]] = None,
    ) -> Dict[str, Any]:
        self._runtime_timing_start()
        ordered_events = self._prepare_events(events)
        seat_map_clean = {int(k): str(v) for k, v in (seat_map or {}).items() if str(v or "").strip()}
        stacks_clean = {
            str(player): int(value)
            for player, value in (starting_stacks or {}).items()
            if str(player or "").strip() and _safe_int(value) is not None
        }
        table_state = self._init_table_state(seat_map_clean)
        epoch_values = dict(epoch_production_values or {})
        running_stacks = dict(stacks_clean)
        seen_hand_ids: set[str] = set()
        transition_state = self._init_transition_state()

        hands: List[Dict[str, Any]] = []
        pending_seat_state_changes: List[Dict[str, Any]] = []
        orphan_events: List[Dict[str, Any]] = []
        dropped_events: List[Dict[str, Any]] = []

        hands_started_count = 0
        hands_closed_count = 0
        consumed_events_count = 0
        current_hand: Optional[Dict[str, Any]] = None
        ante_boundary_state = self._init_ante_boundary_state()
        authoritative_epoch_hands: Dict[str, str] = {}
        authoritative_trace: List[Dict[str, Any]] = []
        authoritative_counters: Counter[str] = Counter(
            {
                "epoch_authoritative_events": 0,
                "implicit_new_hand_attempts": 0,
                "implicit_new_hand_suppressed_same_epoch": 0,
                "canonical_hands_created_from_epoch_transition": 0,
                "legacy_implicit_hands_created": 0,
                "forced_bet_replays_inside_epoch": 0,
            }
        )

        for row_idx, raw_event in enumerate(ordered_events):
            et = _event_type(raw_event)
            if not et:
                dropped_events.append(dict(raw_event))
                continue
            if et == "unmatched":
                dropped_events.append(dict(raw_event))
                continue

            authoritative_epoch_id = str(
                raw_event.get("authoritative_epoch_id") or ""
            ).strip()
            if authoritative_epoch_id:
                authoritative_counters["epoch_authoritative_events"] += 1
                active_epoch_id = str(
                    (current_hand or {}).get("authoritative_epoch_id") or ""
                ).strip()
                if current_hand is None or active_epoch_id != authoritative_epoch_id:
                    if authoritative_epoch_id in authoritative_epoch_hands:
                        authoritative_counters["implicit_new_hand_attempts"] += 1
                        authoritative_counters[
                            "implicit_new_hand_suppressed_same_epoch"
                        ] += 1
                        authoritative_trace.append(
                            self._authoritative_trace_row(
                                raw_event,
                                epoch_id=authoritative_epoch_id,
                                hand_id=authoritative_epoch_hands[authoritative_epoch_id],
                                decision="SUPPRESS_IMPLICIT_NEW_HAND_SAME_EPOCH",
                                reason="epoch_id_already_has_canonical_hand",
                            )
                        )
                        continue
                    if current_hand is not None:
                        running_stacks, transition_state = self._seal_current_hand(
                            current_hand=current_hand,
                            close_event=raw_event,
                            closed_by="authoritative_epoch_transition",
                            hands=hands,
                            seen_hand_ids=seen_hand_ids,
                            running_stacks=running_stacks,
                        )
                        hands_closed_count += 1
                        authoritative_counters[
                            "canonical_hands_created_from_epoch_transition"
                        ] += 1
                    authoritative_open = dict(raw_event)
                    authoritative_open["event_type"] = "hand_start"
                    authoritative_open["hand_id"] = authoritative_epoch_id
                    preferred = dict(epoch_values.get(authoritative_epoch_id) or {})
                    epoch_roster = {
                        int(seat): str(player)
                        for seat, player in dict(preferred.get("roster") or {}).items()
                        if str(player or "").strip()
                    }
                    hand_seat_map = dict(seat_map_clean)
                    hand_seat_map.update(epoch_roster)
                    for empty_seat in preferred.get("empty_seats") or []:
                        hand_seat_map.pop(int(empty_seat), None)
                    hand_table_state = self._init_table_state(hand_seat_map)
                    previous_seat_map = {
                        int(seat): str(player)
                        for seat, player in dict(
                            transition_state.get("previous_seat_map") or {}
                        ).items()
                        if str(player or "").strip()
                    }
                    carry_by_seat: Dict[int, Dict[str, Any]] = {}
                    if not hands:
                        hand_starting_stacks = {
                            player: stack
                            for player, stack in running_stacks.items()
                            if player in set(hand_seat_map.values())
                        }
                    else:
                        # Cross-hand carry is seat-and-player bound.  A matching
                        # nickname in a different seat is not continuity proof.
                        hand_starting_stacks = {}
                        for seat, player in hand_seat_map.items():
                            if (
                                previous_seat_map.get(int(seat)) == str(player)
                                and str(player) in running_stacks
                            ):
                                value = int(running_stacks[str(player)])
                                hand_starting_stacks[str(player)] = value
                                carry_by_seat[int(seat)] = {
                                    "seat_id": int(seat),
                                    "nickname": str(player),
                                    "baseline_value": value,
                                    "observed_visual_stack": None,
                                    "baseline_source": "previous_hand_final_stack",
                                    "baseline_source_frame": None,
                                    "baseline_confirmation_frame": None,
                                    "baseline_source_epoch": transition_state.get(
                                        "last_hand_id"
                                    ),
                                    "observation_semantics": "trusted_same_seat_player_carry",
                                    "carry_from_previous_hand": True,
                                    "forced_bets_already_reflected": False,
                                    "confidence": "carried",
                                }
                    for seat, value in dict(preferred.get("initial_stacks") or {}).items():
                        player = hand_seat_map.get(int(seat))
                        if player and _safe_int(value) is not None:
                            hand_starting_stacks[str(player)] = int(value)
                    epoch_ante_events: List[Dict[str, Any]] = []
                    epoch_initial_forced_events: List[Dict[str, Any]] = []
                    ante_block_started = False
                    forced_block_started = False
                    forced_block_closed = False
                    for event in ordered_events:
                        if str(event.get("authoritative_epoch_id") or "") != authoritative_epoch_id:
                            continue
                        event_type = _event_type(event)
                        if event_type in FORCED_BET_EVENT_TYPES and not forced_block_closed:
                            epoch_initial_forced_events.append(event)
                            forced_block_started = True
                        elif forced_block_started:
                            # Replayed forced rows after action/settlement do not
                            # describe the physical opening contribution block.
                            forced_block_started = False
                            forced_block_closed = True
                        if _event_type(event) == "posts_ante":
                            epoch_ante_events.append(event)
                            ante_block_started = True
                            continue
                        if ante_block_started:
                            # A later repeated line belongs to replay/scroll evidence,
                            # not to the exactly-once initial forced-bet block.
                            break
                    ante_normalization = normalize_posted_ante_stacks(
                        observed_stacks=dict(preferred.get("initial_stacks") or {}),
                        roster=hand_seat_map,
                        snapshot_provenance=dict(preferred.get("provenance") or {}),
                        ante_roi_evidence=dict(preferred.get("ante_roi_evidence") or {}),
                        ante_events=epoch_ante_events,
                        seat_states=dict(preferred.get("seat_states") or {}),
                    )
                    for normalized in dict(ante_normalization.get("seats") or {}).values():
                        player = str(normalized.get("nickname") or "").strip()
                        math_seed = _safe_int(normalized.get("math_seed"))
                        if (
                            player
                            and str(normalized.get("seat_state") or "").upper() == "SITOUT"
                            and normalized.get("stack_visible") is False
                        ):
                            # A prior frame/cache may have seeded this player before the
                            # explicit overlay was recognized.  The current hand-start
                            # visual state is authoritative for stack visibility.
                            hand_starting_stacks.pop(player, None)
                            continue
                        if player and bool(normalized.get("trusted")) and math_seed is not None:
                            hand_starting_stacks[player] = math_seed
                    current_epoch_stack_seats = {
                        int(seat)
                        for seat, value in dict(preferred.get("initial_stacks") or {}).items()
                        if _safe_int(value) is not None
                    }
                    current_epoch_stack_seats.update(
                        int(normalized.get("seat_id"))
                        for normalized in dict(ante_normalization.get("seats") or {}).values()
                        if bool(normalized.get("trusted"))
                        and _safe_int(normalized.get("seat_id")) is not None
                        and _safe_int(normalized.get("math_seed")) is not None
                    )
                    self._quarantine_infeasible_carried_stacks(
                        starting_stacks=hand_starting_stacks,
                        carry_by_seat=carry_by_seat,
                        current_epoch_stack_seats=current_epoch_stack_seats,
                        initial_forced_events=epoch_initial_forced_events,
                    )
                    current_hand = self._open_hand(
                        open_event=authoritative_open,
                        seat_map=hand_seat_map,
                        starting_stacks=hand_starting_stacks,
                        table_state=hand_table_state,
                        room=room,
                        table=table,
                        timestamp=timestamp,
                        pending_state_changes=pending_seat_state_changes,
                        transition_context=transition_state,
                        table_anchor_stream=table_anchor_stream,
                    )
                    current_hand["authoritative_epoch_id"] = authoritative_epoch_id
                    current_hand["authoritative_epoch_partial"] = bool(
                        raw_event.get("authoritative_epoch_partial")
                    )
                    current_hand["authoritative_epoch_start_frame"] = raw_event.get(
                        "authoritative_epoch_start_frame"
                    )
                    current_hand["authoritative_epoch_end_frame"] = raw_event.get(
                        "authoritative_epoch_end_frame"
                    )
                    current_hand["hand_start_snapshot_provenance"] = dict(
                        preferred.get("provenance") or {}
                    )
                    stack_baseline = deepcopy(preferred.get("stack_baseline") or {})
                    baseline_seats = {
                        int(seat): dict(value)
                        for seat, value in dict(stack_baseline.get("seats") or {}).items()
                    }
                    for seat, value in carry_by_seat.items():
                        if int(seat) in baseline_seats:
                            baseline_seats[int(seat)]["previous_hand_carry_value"] = (
                                value.get("baseline_value")
                            )
                            baseline_seats[int(seat)]["previous_hand_carry_epoch"] = (
                                value.get("baseline_source_epoch")
                            )
                            baseline_seats[int(seat)]["previous_hand_carry_identity_stable"] = True
                        else:
                            baseline_seats[int(seat)] = dict(value)
                    stack_baseline.update(
                        {
                            "epoch_id": authoritative_epoch_id,
                            "seats": baseline_seats,
                        }
                    )
                    current_hand["hand_start_stack_baseline"] = stack_baseline
                    current_hand["starting_stack_normalization"] = ante_normalization
                    if preferred.get("initialization"):
                        current_hand["first_hand_initialization"] = dict(
                            preferred.get("initialization") or {}
                        )
                    self._validate_hand_open_transition(
                        hand=current_hand,
                        open_event=authoritative_open,
                        seen_hand_ids=seen_hand_ids,
                        transition_state=transition_state,
                    )
                    authoritative_epoch_hands[authoritative_epoch_id] = str(
                        current_hand.get("hand_id") or authoritative_epoch_id
                    )
                    hands_started_count += 1
                    pending_seat_state_changes = []
                    authoritative_trace.append(
                        self._authoritative_trace_row(
                            raw_event,
                            epoch_id=authoritative_epoch_id,
                            hand_id=str(current_hand.get("hand_id") or ""),
                            decision="OPEN_CANONICAL_HAND_FOR_EPOCH",
                            reason=(
                                "initial_authoritative_epoch"
                                if not hands
                                else "authoritative_epoch_transition"
                            ),
                        )
                    )

                lookahead_events = ordered_events[
                    row_idx + 1 : row_idx + 1 + ANTE_BOUNDARY_LOOKAHEAD_EVENTS
                ]
                forced_bet_replay = self._is_forced_bet_replay_inside_epoch(
                    current_hand, raw_event
                )
                candidate_implicit = forced_bet_replay or et in HAND_START_EVENT_TYPES or self._should_trigger_ante_cycle_boundary(
                    raw_event,
                    ante_boundary_state,
                    current_hand=current_hand,
                    lookahead_events=lookahead_events,
                )
                if candidate_implicit:
                    authoritative_counters["implicit_new_hand_attempts"] += 1
                    authoritative_counters[
                        "implicit_new_hand_suppressed_same_epoch"
                    ] += 1
                    authoritative_trace.append(
                        self._authoritative_trace_row(
                            raw_event,
                            epoch_id=authoritative_epoch_id,
                            hand_id=str((current_hand or {}).get("hand_id") or ""),
                            decision="SUPPRESS_IMPLICIT_NEW_HAND_SAME_EPOCH",
                            reason="candidate_boundary_inside_authoritative_epoch",
                        )
                    )
                if forced_bet_replay:
                    authoritative_counters["forced_bet_replays_inside_epoch"] += 1
                if et in HAND_START_EVENT_TYPES:
                    consumed_events_count += 1
                    continue
                consumed = self._consume_event(
                    current_hand, raw_event, table_state=table_state
                )
                if consumed:
                    consumed_events_count += 1
                else:
                    dropped_events.append(dict(raw_event))
                continue

            if et in HAND_START_EVENT_TYPES:
                hands_started_count += 1
                if current_hand is not None:
                    running_stacks, transition_state = self._seal_current_hand(
                        current_hand=current_hand,
                        close_event=raw_event,
                        closed_by="next_hand_start",
                        hands=hands,
                        seen_hand_ids=seen_hand_ids,
                        running_stacks=running_stacks,
                    )
                    hands_closed_count += 1
                current_hand = self._open_hand(
                    open_event=raw_event,
                    seat_map=seat_map_clean,
                    starting_stacks=running_stacks,
                    table_state=table_state,
                    room=room,
                    table=table,
                    timestamp=timestamp,
                    pending_state_changes=pending_seat_state_changes,
                    transition_context=transition_state,
                    table_anchor_stream=table_anchor_stream,
                )
                self._validate_hand_open_transition(
                    hand=current_hand,
                    open_event=raw_event,
                    seen_hand_ids=seen_hand_ids,
                    transition_state=transition_state,
                )
                pending_seat_state_changes = []
                consumed_events_count += 1
                continue

            lookahead_events = ordered_events[row_idx + 1 : row_idx + 1 + ANTE_BOUNDARY_LOOKAHEAD_EVENTS]
            if self._should_trigger_ante_cycle_boundary(
                raw_event,
                ante_boundary_state,
                current_hand=current_hand,
                lookahead_events=lookahead_events,
            ):
                authoritative_counters["legacy_implicit_hands_created"] += 1
                hands_started_count += 1
                if current_hand is not None:
                    running_stacks, transition_state = self._seal_current_hand(
                        current_hand=current_hand,
                        close_event=raw_event,
                        closed_by="closed_by_next_ante_cycle",
                        hands=hands,
                        seen_hand_ids=seen_hand_ids,
                        running_stacks=running_stacks,
                    )
                    hands_closed_count += 1
                implicit_open = dict(raw_event)
                implicit_open["event_type"] = "hand_start"
                if not str(implicit_open.get("hand_id") or "").strip():
                    implicit_open["hand_id"] = f"implicit_{int(raw_event.get('_event_index', 0))}"
                current_hand = self._open_hand(
                    open_event=implicit_open,
                    seat_map=seat_map_clean,
                    starting_stacks=running_stacks,
                    table_state=table_state,
                    room=room,
                    table=table,
                    timestamp=timestamp,
                    pending_state_changes=pending_seat_state_changes,
                    transition_context=transition_state,
                    table_anchor_stream=table_anchor_stream,
                )
                self._validate_hand_open_transition(
                    hand=current_hand,
                    open_event=implicit_open,
                    seen_hand_ids=seen_hand_ids,
                    transition_state=transition_state,
                )
                pending_seat_state_changes = []
                consumed = self._consume_event(current_hand, raw_event, table_state=table_state)
                if consumed:
                    consumed_events_count += 1
                else:
                    dropped_events.append(dict(raw_event))
                continue

            if current_hand is None:
                if et in ROSTER_EVENT_TYPES:
                    seat_event = self._build_event_payload(
                        raw_event=raw_event,
                        current_street="preflop",
                        seat_map=seat_map_clean,
                        known_dynamic_players=table_state["known_players"],
                        allow_roster_new=True,
                    )
                    pending_seat_state_changes.append(seat_event)
                    self._apply_table_state_change(table_state, seat_event)
                    consumed_events_count += 1
                    continue

                if et in STREET_MARKER_EVENT_TO_STREET:
                    # Hand-scoped boundary is source of truth for hand open/close.
                    # Street markers (including OCR hints) cannot open implicit hands.
                    self._append_orphan_event(
                        orphan_events=orphan_events,
                        raw_event=raw_event,
                        reason="orphan_street_marker_without_active_hand",
                        severity="suspicious",
                    )
                    continue

                if et in TAIL_ORPHAN_EVENT_TYPES:
                    self._append_orphan_event(
                        orphan_events=orphan_events,
                        raw_event=raw_event,
                        reason="orphan_tail_event_without_active_hand",
                        severity="suspicious",
                    )
                    continue

                if et in IMPLICIT_HAND_START_EVENT_TYPES:
                    implicit_open_deny_reason = self._implicit_open_deny_reason(raw_event, transition_state=transition_state)
                    if implicit_open_deny_reason:
                        self._append_orphan_event(
                            orphan_events=orphan_events,
                            raw_event=raw_event,
                            reason=implicit_open_deny_reason,
                            severity="suspicious",
                        )
                        continue

                    implicit_open = dict(raw_event)
                    implicit_open["event_type"] = "hand_start"
                    if not str(implicit_open.get("hand_id") or "").strip():
                        implicit_open["hand_id"] = f"implicit_{int(raw_event.get('_event_index', 0))}"
                    hands_started_count += 1
                    authoritative_counters["legacy_implicit_hands_created"] += 1
                    current_hand = self._open_hand(
                        open_event=implicit_open,
                        seat_map=seat_map_clean,
                        starting_stacks=running_stacks,
                        table_state=table_state,
                        room=room,
                        table=table,
                        timestamp=timestamp,
                        pending_state_changes=pending_seat_state_changes,
                        transition_context=transition_state,
                        table_anchor_stream=table_anchor_stream,
                    )
                    self._validate_hand_open_transition(
                        hand=current_hand,
                        open_event=implicit_open,
                        seen_hand_ids=seen_hand_ids,
                        transition_state=transition_state,
                    )
                    pending_seat_state_changes = []
                    consumed = self._consume_event(current_hand, raw_event, table_state=table_state)
                    if consumed:
                        consumed_events_count += 1
                    else:
                        dropped_events.append(dict(raw_event))
                    continue

                self._append_orphan_event(
                    orphan_events=orphan_events,
                    raw_event=raw_event,
                    reason="orphan_event_without_active_hand",
                    severity="suspicious",
                )
                continue

            consumed = self._consume_event(current_hand, raw_event, table_state=table_state)
            if consumed:
                consumed_events_count += 1
            else:
                dropped_events.append(dict(raw_event))

        if current_hand is not None:
            running_stacks, transition_state = self._seal_current_hand(
                current_hand=current_hand,
                close_event=None,
                closed_by="end_of_stream",
                hands=hands,
                seen_hand_ids=seen_hand_ids,
                running_stacks=running_stacks,
            )
            hands_closed_count += 1

        self._apply_range_edge_hand_filter(hands=hands, ordered_events=ordered_events)

        report = self._build_report(
            hands=hands,
            hands_started_count=hands_started_count,
            hands_closed_count=hands_closed_count,
            consumed_events_count=consumed_events_count,
            dropped_events=dropped_events,
            orphan_events=orphan_events,
            authoritative_counters=authoritative_counters,
            authoritative_trace=authoritative_trace,
            authoritative_epoch_hands=authoritative_epoch_hands,
        )
        report["runtime_timing"] = self._runtime_timing_finalize()
        self._runtime_timing = None

        return {
            "hands": hands,
            "report": report,
            "orphan_events": orphan_events[:100],
            "dropped_events": dropped_events[:100],
            "authoritative_trace": authoritative_trace,
        }

    @staticmethod
    def _authoritative_trace_row(
        raw_event: Dict[str, Any],
        *,
        epoch_id: str,
        hand_id: str,
        decision: str,
        reason: str,
    ) -> Dict[str, Any]:
        return {
            "event_index": _safe_int(raw_event.get("_event_index")),
            "source_frame_index": _safe_int(raw_event.get("_source_frame_index")),
            "event_type": _event_type(raw_event),
            "epoch_id": str(epoch_id),
            "hand_id": str(hand_id),
            "decision": str(decision),
            "reason": str(reason),
        }

    def _is_forced_bet_replay_inside_epoch(
        self,
        current_hand: Optional[Dict[str, Any]],
        raw_event: Dict[str, Any],
    ) -> bool:
        if current_hand is None or _event_type(raw_event) not in FORCED_BET_EVENT_TYPES:
            return False
        et = _event_type(raw_event)
        if self._is_forced_phase_locked(current_hand):
            return True
        forced = list(current_hand.get("forced_bets") or [])
        if et == "posts_ante":
            actor = str(
                raw_event.get("nick_resolved") or raw_event.get("nick_raw") or ""
            ).strip()
            return bool(
                actor
                and any(
                    _event_type(row) == et
                    and actor
                    == str(row.get("actor") or row.get("actor_raw") or "").strip()
                    for row in forced
                )
            )
        return any(_event_type(row) == et for row in forced)

    def _init_transition_state(self) -> Dict[str, Any]:
        return {
            "last_hand_id": None,
            "last_close_reason": None,
            "last_close_event_index": None,
            "last_end_timestamp": None,
            "pending_actions_from_previous_hand": [],
            "previous_known_players": [],
            "previous_seat_map": {},
            "had_showdown_or_result": False,
        }

    def _seal_current_hand(
        self,
        *,
        current_hand: Dict[str, Any],
        close_event: Optional[Dict[str, Any]],
        closed_by: str,
        hands: List[Dict[str, Any]],
        seen_hand_ids: set[str],
        running_stacks: Dict[str, int],
    ) -> Tuple[Dict[str, int], Dict[str, Any]]:
        self._close_hand(current_hand, closed_by=closed_by, close_event=close_event)
        self._finalize_hand(current_hand)
        hands.append(current_hand)

        hand_id = str(current_hand.get("hand_id") or "").strip()
        if hand_id:
            seen_hand_ids.add(hand_id)

        next_stacks = self._carry_stack_state_forward(current_hand, running_stacks)
        transition_state = self._build_transition_state_from_closed_hand(current_hand)
        return next_stacks, transition_state

    def _carry_stack_state_forward(self, hand: Dict[str, Any], running_stacks: Dict[str, int]) -> Dict[str, int]:
        out = dict(running_stacks or {})
        seat_map = {
            int(seat): str(player)
            for seat, player in dict(hand.get("seat_map") or {}).items()
            if _safe_int(seat) is not None and str(player or "").strip()
        }
        for raw_seat, raw_row in dict(
            (hand.get("hand_start_stack_baseline") or {}).get("seats") or {}
        ).items():
            seat = _safe_int(raw_seat)
            row = dict(raw_row or {}) if isinstance(raw_row, dict) else {}
            if seat is None or not row.get("quarantine_reason"):
                continue
            player = seat_map.get(int(seat))
            if player:
                out.pop(player, None)
        current = dict((hand.get("stack_state") or {}).get("current_stacks") or {})
        if not current:
            return out
        for player, value in current.items():
            iv = _safe_int(value)
            if not str(player or "").strip() or iv is None or iv < 0:
                continue
            out[str(player)] = int(iv)
        return out

    @staticmethod
    def _quarantine_infeasible_carried_stacks(
        *,
        starting_stacks: Dict[str, int],
        carry_by_seat: Dict[int, Dict[str, Any]],
        current_epoch_stack_seats: set[int],
        initial_forced_events: List[Dict[str, Any]],
    ) -> None:
        """Keep contradictory carry as evidence, never as a numeric fact.

        Forced rows contain the physical amount actually posted.  Therefore a
        genuine short all-in remains feasible when its partial forced amount is
        at most the carried stack; only an observed contribution larger than an
        otherwise unconfirmed carry creates a contradiction.
        """

        forced_by_actor: Dict[str, int] = defaultdict(int)
        forced_ids_by_actor: Dict[str, List[str]] = defaultdict(list)
        for event in initial_forced_events:
            actor = str(
                event.get("actor")
                or event.get("nick_resolved")
                or event.get("nick_raw")
                or ""
            ).strip()
            amount = _safe_int(event.get("amount"))
            if not actor or amount is None or amount <= 0:
                continue
            forced_by_actor[actor] += int(amount)
            source = dict(event.get("source") or {})
            stable_id = str(
                source.get("chip_occurrence_id")
                or source.get("occurrence_id")
                or event.get("line_hash")
                or ""
            ).strip()
            if stable_id:
                forced_ids_by_actor[actor].append(stable_id)

        for seat, row in carry_by_seat.items():
            if int(seat) in current_epoch_stack_seats:
                continue
            player = str(row.get("nickname") or "").strip()
            carried = _safe_int(row.get("baseline_value"))
            forced = int(forced_by_actor.get(player, 0))
            if not player or carried is None or forced <= int(carried):
                continue
            starting_stacks.pop(player, None)
            row.update(
                {
                    "candidate_baseline_value": int(carried),
                    "baseline_value": None,
                    "math_seed": None,
                    "authoritative": False,
                    "confidence": "unresolved",
                    "observation_semantics": "quarantined_previous_hand_carry",
                    "quarantine_reason": "carried_stack_below_observed_forced_contribution",
                    "forced_contribution_required": int(forced),
                    "forced_contribution_source_ids": list(
                        forced_ids_by_actor.get(player) or []
                    ),
                }
            )

    def _build_transition_state_from_closed_hand(self, hand: Dict[str, Any]) -> Dict[str, Any]:
        lifecycle = dict(hand.get("lifecycle") or {})
        rules_final = dict((hand.get("rules_validation") or {}).get("final_state") or {})
        pending_actions = [str(v) for v in list(rules_final.get("players_pending_action") or []) if str(v).strip()]
        return {
            "last_hand_id": str(hand.get("hand_id") or "") or None,
            "last_close_reason": str(lifecycle.get("closed_by") or "") or None,
            "last_close_event_index": _safe_int(lifecycle.get("close_event_index")),
            "last_end_timestamp": str(lifecycle.get("end_timestamp") or lifecycle.get("close_timestamp") or "") or None,
            "pending_actions_from_previous_hand": pending_actions,
            "previous_known_players": [str(v) for v in list(hand.get("active_players_at_hand_start") or []) if str(v).strip()],
            "previous_seat_map": {
                int(seat): str(player)
                for seat, player in dict(hand.get("seat_map") or {}).items()
                if str(player or "").strip()
            },
            "had_showdown_or_result": bool(
                hand.get("winner_events") or hand.get("showdown_events") or hand.get("uncalled_bet_returned_events")
            ),
        }

    def _append_orphan_event(
        self,
        *,
        orphan_events: List[Dict[str, Any]],
        raw_event: Dict[str, Any],
        reason: str,
        severity: str,
    ) -> None:
        row = dict(raw_event)
        row["orphan_reason"] = str(reason)
        row["orphan_severity"] = str(severity)
        row["orphan_line_class"] = _line_class(raw_event)
        row["orphan_timestamp"] = _extract_timestamp_anchor(raw_event)
        orphan_events.append(row)

    def _implicit_open_deny_reason(self, raw_event: Dict[str, Any], *, transition_state: Dict[str, Any]) -> Optional[str]:
        if _is_noise_line_class(raw_event):
            return "implicit_open_blocked_by_noise_or_system_line_class"

        et = _event_type(raw_event)
        timestamp_anchor = _extract_timestamp_anchor(raw_event)
        has_boundary_anchor = bool(
            str(raw_event.get("hand_id") or "").strip()
            or et in FORCED_BET_EVENT_TYPES
            or timestamp_anchor
            or self._ante_cycle_key(raw_event) is not None
        )
        if not has_boundary_anchor:
            return "implicit_open_without_hand_scope_anchor"

        pending_actions = list(transition_state.get("pending_actions_from_previous_hand") or [])
        if pending_actions and et in ACTION_EVENT_TYPES:
            return "implicit_open_blocked_by_pending_previous_hand_actions"

        if (
            et == "posts_ante"
            and bool(raw_event.get("_source_is_overlap"))
            and not str(raw_event.get("hand_id") or "").strip()
        ):
            return "implicit_open_blocked_overlap_replay_ante_cycle"

        return None

    def _validate_hand_open_transition(
        self,
        *,
        hand: Dict[str, Any],
        open_event: Dict[str, Any],
        seen_hand_ids: set[str],
        transition_state: Dict[str, Any],
    ) -> None:
        issues: List[Dict[str, Any]] = list(((hand.get("transition_validation") or {}).get("issues") or []))
        forensic_flags: List[Dict[str, Any]] = list(((hand.get("transition_validation") or {}).get("forensic_flags") or []))

        def _add_issue(*, code: str, severity: str, message: str, context: Optional[Dict[str, Any]] = None) -> None:
            row = {
                "code": str(code),
                "severity": str(severity),
                "message": str(message),
                "context": dict(context or {}),
            }
            issues.append(row)
            forensic_flags.append({"code": str(code), "severity": str(severity), "context": dict(context or {})})
            if str(severity).lower() == "impossible":
                hand["confidence_flags"]["unresolved_hand_transition"] = True
                hand["unresolved_items"].append(
                    {
                        "kind": "impossible_hand_transition",
                        "code": str(code),
                        "event_index": _safe_int(open_event.get("_event_index")),
                        "message": str(message),
                    }
                )

        hand_id = str(hand.get("hand_id") or "").strip()
        if hand_id and hand_id in seen_hand_ids:
            _add_issue(
                code="duplicate_hand_id_across_transition",
                severity="impossible",
                message="Detected duplicate hand_id at hand boundary.",
                context={"hand_id": hand_id},
            )

        if _is_noise_line_class(open_event):
            _add_issue(
                code="hand_open_from_noise_classified_line",
                severity="suspicious",
                message="Hand opened from a line pre-classified as noise/system/chat.",
                context={"line_class": _line_class(open_event)},
            )

        pending_actions = [str(v) for v in list(transition_state.get("pending_actions_from_previous_hand") or []) if str(v).strip()]
        if pending_actions:
            _add_issue(
                code="pending_actions_carried_across_hand_boundary",
                severity="suspicious",
                message="Previous hand had unresolved pending actions at next hand boundary.",
                context={"pending_actions": pending_actions[:8]},
            )

        previous_players = [str(v) for v in list(transition_state.get("previous_known_players") or []) if str(v).strip()]
        current_players = [str(v) for v in list(hand.get("active_players_at_hand_start") or []) if str(v).strip()]
        if previous_players and current_players:
            prev_norm = {_normalize_nick_key(v): v for v in previous_players}
            for curr in current_players:
                ckey = _normalize_nick_key(curr)
                if not ckey:
                    continue
                if ckey in prev_norm:
                    continue
                best_name = None
                best_score = 0.0
                for pkey, pname in prev_norm.items():
                    score = max(SequenceMatcher(a=ckey, b=pkey).ratio(), _alias_containment_score(ckey, pkey))
                    if score > best_score:
                        best_score = score
                        best_name = pname
                if best_name and best_score >= 0.92:
                    _add_issue(
                        code="alias_drift_on_hand_transition",
                        severity="suspicious",
                        message="Possible alias-drift detected between adjacent hands.",
                        context={"previous_player": best_name, "current_player": curr, "score": round(float(best_score), 3)},
                    )

        hand["transition_validation"] = {
            "issues": issues,
            "forensic_flags": forensic_flags,
        }

    def _prepare_events(self, events: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, event in enumerate(list(events or [])):
            if not isinstance(event, dict):
                continue
            row = dict(event)
            row["_event_index"] = int(idx)
            out.append(row)
        return out

    def _is_confirmed_forced_bet_start_anchor(self, raw_event: Dict[str, Any]) -> bool:
        et = _event_type(raw_event)
        if et not in FORCED_BET_EVENT_TYPES:
            return False
        if _is_noise_line_class(raw_event):
            return False
        pattern_name = str(raw_event.get("pattern_name") or "").strip().lower()
        if et == "posts_ante" and pattern_name in {"posts_ante_from_ante_set", "posts_ante_no_nick"}:
            return False
        actor = str(raw_event.get("nick_resolved") or raw_event.get("nick_raw") or raw_event.get("actor") or "").strip()
        if not actor:
            return False
        confidence = _maybe_float(raw_event.get("parse_confidence"))
        if confidence is not None and float(confidence) < 0.70:
            return False
        return True

    def _hand_has_confirmed_start_anchor(
        self,
        hand: Dict[str, Any],
        *,
        events_by_index: Dict[int, Dict[str, Any]],
    ) -> Tuple[bool, str]:
        lifecycle = dict(hand.get("lifecycle") or {})
        open_idx = _safe_int(lifecycle.get("open_event_index"))
        if open_idx is None:
            return False, "missing_open_event_index"
        open_event = dict(events_by_index.get(int(open_idx)) or {})
        open_et = _event_type(open_event)
        if open_et in HAND_START_EVENT_TYPES:
            return True, "explicit_hand_start_event"
        if self._is_confirmed_forced_bet_start_anchor(open_event):
            if open_et == "posts_ante":
                return True, "confirmed_posts_ante_open_anchor"
            return True, "confirmed_forced_bet_open_anchor"

        strong_forced_types: List[str] = []
        for ev in list(hand.get("forced_bets") or []):
            if not isinstance(ev, dict):
                continue
            source = dict(ev.get("source") or {})
            event_idx = _safe_int(source.get("event_index"))
            if event_idx is None:
                continue
            if int(event_idx) < int(open_idx):
                continue
            if (int(event_idx) - int(open_idx)) > 6:
                continue
            raw = dict(events_by_index.get(int(event_idx)) or {})
            if not raw:
                raw = {
                    "event_type": str(ev.get("event_type") or ""),
                    "nick_resolved": str(ev.get("actor") or ""),
                    "nick_raw": str(ev.get("actor_raw") or ""),
                    "parse_confidence": ev.get("parse_confidence"),
                }
            if not self._is_confirmed_forced_bet_start_anchor(raw):
                continue
            strong_forced_types.append(str(raw.get("event_type") or "").strip().lower())

        if any(et == "posts_ante" for et in strong_forced_types):
            return True, "confirmed_posts_ante_near_open"
        if len([et for et in strong_forced_types if et]) >= 2:
            return True, "confirmed_forced_bet_cycle_near_open"
        return False, "missing_confirmed_start_anchor"

    def _hand_has_reasonable_trailing_completion(self, hand: Dict[str, Any]) -> bool:
        lifecycle = dict(hand.get("lifecycle") or {})
        if bool(lifecycle.get("showdown_or_result_seen")):
            return True
        if hand.get("winner_events") or hand.get("showdown_events") or hand.get("uncalled_bet_returned_events"):
            return True
        final_state = dict((hand.get("rules_validation") or {}).get("final_state") or {})
        if bool(final_state.get("winner_resolution_seen")) or bool(final_state.get("main_pot_awarded")):
            return True
        return False

    def _apply_range_edge_hand_filter(self, *, hands: List[Dict[str, Any]], ordered_events: List[Dict[str, Any]]) -> None:
        if not hands:
            return
        events_by_index: Dict[int, Dict[str, Any]] = {}
        for row in ordered_events:
            if not isinstance(row, dict):
                continue
            idx = _safe_int(row.get("_event_index"))
            if idx is None:
                continue
            events_by_index[int(idx)] = dict(row)

        start_anchor_rows: List[Tuple[bool, str]] = []
        first_confirmed_anchor_hand_idx: Optional[int] = None
        for hand_idx, hand in enumerate(hands):
            confirmed, reason = self._hand_has_confirmed_start_anchor(hand, events_by_index=events_by_index)
            start_anchor_rows.append((bool(confirmed), str(reason)))
            if first_confirmed_anchor_hand_idx is None and confirmed:
                first_confirmed_anchor_hand_idx = int(hand_idx)

        trailing_idx = int(len(hands) - 1)
        for hand_idx, hand in enumerate(hands):
            lifecycle = dict(hand.get("lifecycle") or {})
            close_reason = str(lifecycle.get("closed_by") or "").strip().lower()
            start_anchor_confirmed, start_anchor_reason = start_anchor_rows[hand_idx]
            leading_partial = bool(
                first_confirmed_anchor_hand_idx is None or int(hand_idx) < int(first_confirmed_anchor_hand_idx)
            )

            trailing_candidate = bool(
                int(hand_idx) == trailing_idx and close_reason == "end_of_stream" and not leading_partial
            )
            trailing_reasonable_completion = bool(
                self._hand_has_reasonable_trailing_completion(hand) if trailing_candidate else True
            )
            trailing_partial = bool(trailing_candidate and not trailing_reasonable_completion)
            excluded = bool(leading_partial or trailing_partial)

            trailing_reason = "not_range_tail_end_of_stream"
            if trailing_candidate and trailing_reasonable_completion:
                trailing_reason = "resolved_before_range_end"
            elif trailing_partial:
                trailing_reason = "missing_reasonable_completion_before_range_end"

            if leading_partial:
                edge_class = "leading_partial_fragment"
            elif trailing_partial:
                edge_class = "trailing_partial_fragment"
            else:
                edge_class = "full_hand_inside_range"

            edge_payload = {
                "range_edge_class": str(edge_class),
                "range_edge_leading_partial": bool(leading_partial),
                "range_edge_trailing_partial": bool(trailing_partial),
                "excluded_from_primary_count": bool(excluded),
                "start_anchor_confirmed": bool(start_anchor_confirmed),
                "start_anchor_reason": str(start_anchor_reason),
                "first_confirmed_start_anchor_hand_index": first_confirmed_anchor_hand_idx,
                "trailing_reasonable_completion": bool(trailing_reasonable_completion),
                "trailing_decision_reason": str(trailing_reason),
            }
            hand["range_edge_filter"] = edge_payload
            hand["range_edge_leading_partial"] = bool(leading_partial)
            hand["range_edge_trailing_partial"] = bool(trailing_partial)
            hand["excluded_from_primary_count"] = bool(excluded)
            if isinstance(hand.get("lifecycle"), dict):
                hand["lifecycle"]["range_edge_class"] = str(edge_class)
                hand["lifecycle"]["range_edge_leading_partial"] = bool(leading_partial)
                hand["lifecycle"]["range_edge_trailing_partial"] = bool(trailing_partial)
                hand["lifecycle"]["excluded_from_primary_count"] = bool(excluded)

    def _init_ante_boundary_state(self) -> Dict[str, Any]:
        return {
            "seen_event_fingerprints": set(),
            "triggered_cycle_keys": set(),
            "last_trigger_event_index": None,
            "last_trigger_frame_pos": None,
        }

    def _ante_cycle_key(self, raw_event: Dict[str, Any]) -> Optional[Tuple[str, Optional[int]]]:
        if _event_type(raw_event) != "posts_ante":
            return None
        line_hash = str(raw_event.get("line_hash") or "").strip()
        raw_line = str(raw_event.get("raw_line") or raw_event.get("normalized_line") or "").strip().lower()
        content_key = line_hash or raw_line
        if not content_key:
            return None
        return (content_key, _safe_int(raw_event.get("line_index")))

    def _ante_event_fingerprint(self, raw_event: Dict[str, Any]) -> Optional[Tuple[str, Optional[int], str, Optional[int]]]:
        cycle_key = self._ante_cycle_key(raw_event)
        if cycle_key is None:
            return None
        actor = str(
            raw_event.get("nick_resolved")
            or raw_event.get("nick_raw")
            or raw_event.get("actor")
            or ""
        ).strip().lower()
        return (cycle_key[0], cycle_key[1], actor, _safe_int(raw_event.get("amount")))

    def _raw_actor_key(self, event: Dict[str, Any]) -> str:
        actor = str(
            event.get("nick_resolved")
            or event.get("nick_raw")
            or event.get("actor")
            or event.get("actor_raw")
            or ""
        ).strip()
        return _normalize_nick_key(actor)

    def _current_hand_ante_actor_keys(self, hand: Optional[Dict[str, Any]]) -> set[str]:
        if hand is None:
            return set()
        out: set[str] = set()
        for ev in list(hand.get("forced_bets") or []):
            if str(ev.get("event_type") or "").strip().lower() != "posts_ante":
                continue
            key = self._raw_actor_key(ev)
            if key:
                out.add(key)
        return out

    def _is_actor_drift_boundary_candidate(self, raw_event: Dict[str, Any], hand: Optional[Dict[str, Any]]) -> bool:
        actor_key = self._raw_actor_key(raw_event)
        if not actor_key:
            return True
        internal = dict((hand or {}).get("_internal") or {})
        known_by_key = dict(internal.get("known_players_by_key") or {})
        known_keys = {str(key) for key in known_by_key.keys() if str(key).strip()}
        if not known_keys:
            known_players = [str(v) for v in list((hand or {}).get("active_players_at_hand_start") or []) if str(v).strip()]
            known_keys = {_normalize_nick_key(name) for name in known_players if _normalize_nick_key(name)}
        if not known_keys:
            return False
        if actor_key in known_keys:
            return False
        best_score = 0.0
        for known_key in known_keys:
            score = max(SequenceMatcher(a=actor_key, b=known_key).ratio(), _alias_containment_score(actor_key, known_key))
            if score > best_score:
                best_score = score
        return best_score < 0.90

    def _trim_ante_boundary_lookahead(self, raw_event: Dict[str, Any], lookahead_events: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        base_sec = _maybe_float(raw_event.get("_source_video_sec"))
        for idx, row in enumerate(list(lookahead_events or [])):
            if idx >= ANTE_BOUNDARY_LOOKAHEAD_EVENTS:
                break
            if not isinstance(row, dict):
                continue
            if base_sec is not None:
                row_sec = _maybe_float(row.get("_source_video_sec"))
                if row_sec is not None and (float(row_sec) - float(base_sec)) > ANTE_BOUNDARY_LOOKAHEAD_SEC:
                    break
            out.append(row)
        return out

    def _collect_ante_boundary_signals(
        self,
        raw_event: Dict[str, Any],
        *,
        current_hand: Optional[Dict[str, Any]],
        lookahead_events: Iterable[Dict[str, Any]],
    ) -> Dict[str, Any]:
        trimmed = self._trim_ante_boundary_lookahead(raw_event, lookahead_events)
        ante_actor_keys: set[str] = set()
        raw_actor_key = self._raw_actor_key(raw_event)
        if raw_actor_key:
            ante_actor_keys.add(raw_actor_key)

        has_nearby_blind = False
        has_explicit_hand_start = False
        tail_or_replay_events_nearby = 0
        for row in trimmed:
            et = _event_type(row)
            if et in HAND_START_EVENT_TYPES:
                has_explicit_hand_start = True
                continue
            if et == "posts_ante":
                actor_key = self._raw_actor_key(row)
                if actor_key:
                    ante_actor_keys.add(actor_key)
                continue
            if et in {"posts_small_blind", "posts_big_blind"}:
                has_nearby_blind = True
                continue
            if et in TAIL_ORPHAN_EVENT_TYPES:
                tail_or_replay_events_nearby += 1

        pattern_name = str(raw_event.get("pattern_name") or "").strip().lower()
        previous_ante_actor_keys = self._current_hand_ante_actor_keys(current_hand)
        repeats_previous_ante_actor = bool(raw_actor_key and raw_actor_key in previous_ante_actor_keys)
        return {
            "has_nearby_blind": bool(has_nearby_blind),
            "has_explicit_hand_start": bool(has_explicit_hand_start),
            "has_second_ante_actor": len(ante_actor_keys) >= 2,
            "repeats_previous_ante_actor": bool(repeats_previous_ante_actor),
            "is_overlap_boundary_candidate": bool(raw_event.get("_source_is_overlap")),
            "is_ante_set_repair_boundary_candidate": pattern_name == "posts_ante_from_ante_set",
            "tail_or_replay_events_nearby": int(tail_or_replay_events_nearby),
        }

    def _was_hand_opened_recently_for_ante_boundary(self, hand: Optional[Dict[str, Any]], raw_event: Dict[str, Any]) -> bool:
        if hand is None:
            return False
        lifecycle = dict(hand.get("lifecycle") or {})
        open_idx = _safe_int(lifecycle.get("open_event_index"))
        event_idx = _safe_int(raw_event.get("_event_index"))
        if open_idx is None or event_idx is None:
            return False
        return (int(event_idx) - int(open_idx)) <= ANTE_BOUNDARY_MIN_EVENTS_SINCE_OPEN

    def _has_recent_street_marker_boundary_risk(self, hand: Optional[Dict[str, Any]], raw_event: Dict[str, Any]) -> bool:
        if hand is None:
            return False
        internal = dict(hand.get("_internal") or {})
        if int(internal.get("street_marker_conflict_count") or 0) > 0:
            return True
        replay_rows = list(hand.get("street_marker_replays") or [])
        if not replay_rows:
            return False
        boundary_idx = _safe_int(raw_event.get("_event_index"))
        if boundary_idx is None:
            return int(internal.get("street_marker_replay_count") or 0) > 0
        for row in replay_rows[-4:]:
            event_idx = _safe_int(dict(row.get("event") or {}).get("source", {}).get("event_index"))
            if event_idx is None:
                continue
            if abs(int(boundary_idx) - int(event_idx)) <= 8:
                return True
        return False

    def _is_tail_or_replay_phase_for_ante_boundary(self, hand: Optional[Dict[str, Any]]) -> bool:
        if hand is None:
            return False
        internal = dict(hand.get("_internal") or {})
        all_events = list(internal.get("all_events") or [])
        if not all_events:
            return False
        lifecycle = dict(hand.get("lifecycle") or {})
        recent = all_events[-6:]
        tail_like = 0
        action_count = 0
        forced_count = 0
        for row in recent:
            et = str((row or {}).get("event_type") or "").strip().lower()
            if et in TAIL_ORPHAN_EVENT_TYPES:
                tail_like += 1
            if et in ACTION_EVENT_TYPES:
                action_count += 1
            if et in FORCED_BET_EVENT_TYPES:
                forced_count += 1
        if tail_like >= 2 and action_count <= 1 and forced_count <= 1:
            return True
        if bool(lifecycle.get("showdown_or_result_seen")) and tail_like >= 1 and action_count == 0:
            return True
        return False

    def _has_confirmed_hand_progress_for_ante_boundary(self, hand: Optional[Dict[str, Any]]) -> bool:
        if hand is None:
            return True

        # Treat next-ante-cycle boundary as valid only after the current hand
        # has progressed beyond forced bets.
        for key in (
            "preflop_events",
            "flop_events",
            "turn_events",
            "river_events",
            "showdown_events",
            "winner_events",
            "uncalled_bet_returned_events",
        ):
            if list(hand.get(key) or []):
                return True

        lifecycle = dict(hand.get("lifecycle") or {})
        if bool(lifecycle.get("showdown_or_result_seen")):
            return True

        return False

    def _should_trigger_ante_cycle_boundary(
        self,
        raw_event: Dict[str, Any],
        state: Dict[str, Any],
        *,
        current_hand: Optional[Dict[str, Any]],
        lookahead_events: Iterable[Dict[str, Any]],
    ) -> bool:
        if _event_type(raw_event) != "posts_ante":
            return False
        if current_hand is None:
            return False
        if bool(raw_event.get("is_duplicate_line")):
            return False
        if _is_noise_line_class(raw_event):
            return False

        fingerprint = self._ante_event_fingerprint(raw_event)
        if fingerprint is None:
            return False

        seen_event_fingerprints = state["seen_event_fingerprints"]
        if fingerprint in seen_event_fingerprints:
            return False
        seen_event_fingerprints.add(fingerprint)

        cycle_key = (fingerprint[0], fingerprint[1])
        if cycle_key in state["triggered_cycle_keys"]:
            return False

        event_index = _safe_int(raw_event.get("_event_index"))
        merge_frame_pos = _safe_int(raw_event.get("_merge_frame_pos"))
        last_event_index = _safe_int(state.get("last_trigger_event_index"))
        last_frame_pos = _safe_int(state.get("last_trigger_frame_pos"))

        # Conservative proximity guard: avoid duplicate boundaries from same OCR block.
        if event_index is not None and last_event_index is not None and abs(event_index - last_event_index) <= 2:
            return False
        if merge_frame_pos is not None and last_frame_pos is not None and abs(merge_frame_pos - last_frame_pos) <= 1:
            return False

        if not self._has_confirmed_hand_progress_for_ante_boundary(current_hand):
            return False

        if self._was_hand_opened_recently_for_ante_boundary(current_hand, raw_event):
            return False

        boundary_signals = self._collect_ante_boundary_signals(
            raw_event,
            current_hand=current_hand,
            lookahead_events=lookahead_events,
        )
        lifecycle = dict(current_hand.get("lifecycle") or {})
        open_idx = _safe_int(lifecycle.get("open_event_index"))
        events_since_open = None
        if open_idx is not None and event_index is not None:
            events_since_open = int(event_index) - int(open_idx)

        if boundary_signals["is_overlap_boundary_candidate"] and not boundary_signals["has_explicit_hand_start"]:
            if events_since_open is not None:
                # Overlap chunks often replay ante bursts from the same hand.
                if int(events_since_open) <= ANTE_OVERLAP_BOUNDARY_MIN_EVENTS_SINCE_OPEN:
                    return False
        if (
            boundary_signals["is_ante_set_repair_boundary_candidate"]
            and not boundary_signals["has_nearby_blind"]
            and not boundary_signals["has_explicit_hand_start"]
            and boundary_signals["has_second_ante_actor"]
            and not boundary_signals["repeats_previous_ante_actor"]
            and events_since_open is not None
            and int(events_since_open) <= ANTE_REPAIR_WEAK_BOUNDARY_MIN_EVENTS_SINCE_OPEN
        ):
            return False

        has_base_confirmation = bool(
            boundary_signals["has_explicit_hand_start"]
            or boundary_signals["has_nearby_blind"]
            or boundary_signals["has_second_ante_actor"]
            or boundary_signals["repeats_previous_ante_actor"]
        )
        if not has_base_confirmation:
            return False

        has_risk_context = bool(
            boundary_signals["is_overlap_boundary_candidate"]
            or boundary_signals["is_ante_set_repair_boundary_candidate"]
            or int(boundary_signals["tail_or_replay_events_nearby"]) > 0
            or self._has_recent_street_marker_boundary_risk(current_hand, raw_event)
            or self._is_tail_or_replay_phase_for_ante_boundary(current_hand)
            or self._is_actor_drift_boundary_candidate(raw_event, current_hand)
        )
        if has_risk_context:
            has_strong_confirmation = bool(
                boundary_signals["has_explicit_hand_start"]
                or boundary_signals["has_nearby_blind"]
                or boundary_signals["has_second_ante_actor"]
            )
            if not has_strong_confirmation:
                return False

        state["triggered_cycle_keys"].add(cycle_key)
        state["last_trigger_event_index"] = event_index
        state["last_trigger_frame_pos"] = merge_frame_pos
        return True

    def _init_table_state(self, seat_map: Dict[int, str]) -> Dict[str, Any]:
        known_players = {str(player).strip() for player in seat_map.values() if str(player).strip()}
        active_players = set(known_players)
        return {"known_players": known_players, "active_players": active_players, "sitting_out": set()}

    def _open_hand(
        self,
        *,
        open_event: Dict[str, Any],
        seat_map: Dict[int, str],
        starting_stacks: Dict[str, int],
        table_state: Dict[str, Any],
        room: str,
        table: Optional[str],
        timestamp: Optional[str],
        pending_state_changes: List[Dict[str, Any]],
        transition_context: Optional[Dict[str, Any]] = None,
        table_anchor_stream: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hand_id = str(open_event.get("hand_id") or "").strip() or f"unknown_{int(open_event.get('_event_index', 0))}"
        open_timestamp = str(open_event.get("timestamp") or timestamp or _extract_timestamp_anchor(open_event) or "")
        seat_map_local = dict(seat_map)
        player_to_seat = {name: seat for seat, name in seat_map_local.items()}
        active_players = sorted(
            {
                p
                for p in table_state.get("active_players", set())
                if str(p or "").strip() and (p in player_to_seat or p in table_state.get("known_players", set()))
            }
        )
        if not active_players:
            active_players = sorted({str(v) for v in seat_map_local.values() if str(v).strip()})

        table_anchor_stream_local = dict(table_anchor_stream or {})
        table_anchor_by_merge_pos = table_anchor_stream_local.get("by_merge_frame_pos")
        if not isinstance(table_anchor_by_merge_pos, dict):
            table_anchor_by_merge_pos = {}
        table_anchor_config = table_anchor_stream_local.get("config")
        if not isinstance(table_anchor_config, dict):
            table_anchor_config = {}
        table_anchor_summary = table_anchor_stream_local.get("summary")
        if not isinstance(table_anchor_summary, dict):
            table_anchor_summary = {}

        hand: Dict[str, Any] = {
            "hand_id": hand_id,
            "source": {
                "room": room,
                "table": table,
                "timestamp": open_timestamp,
            },
            "level": None,
            "blinds": {"small_blind": None, "big_blind": None},
            "ante": None,
            "seat_map": seat_map_local,
            "active_players_at_hand_start": list(active_players),
            "starting_stacks": dict(starting_stacks),
            "forced_bets": [],
            "misplaced_forced_bet_tails": [],
            "preflop_events": [],
            "flop_marker": None,
            "flop_events": [],
            "turn_marker": None,
            "turn_events": [],
            "river_marker": None,
            "river_events": [],
            "street_marker_replays": [],
            "showdown_events": [],
            "winner_events": [],
            "uncalled_bet_returned_events": [],
            "seat_state_changes": list(deepcopy(pending_state_changes)),
            "transition_validation": {"issues": [], "forensic_flags": []},
            "unresolved_items": [],
            "deduced_by_exclusion_events": [],
            "unknown_actor_diagnostics": {},
            "structural_violations": [],
            "structural_violation_codes": [],
            "confidence_flags": {
                "has_unresolved_actor": False,
                "has_unresolved_amount": False,
                "has_inferred_events": False,
                "stack_uncertainty": False,
                "unresolved_hand_transition": False,
            },
            "lifecycle": {
                "state": "hand_open",
                "opened_by": "hand_start",
                "open_event_index": int(open_event.get("_event_index", 0)),
                "open_timestamp": open_timestamp or None,
                "hand_open": True,
                "hand_collecting": False,
                "current_street": "preflop",
                "street_transitions": [{"to": "preflop", "event_index": int(open_event.get("_event_index", 0))}],
                "showdown_or_result_seen": False,
                "closed_by": None,
                "close_event_index": None,
                "close_timestamp": None,
                "end_timestamp": open_timestamp or None,
                "hand_closed": False,
            },
            "hh_like_canonical_order": [],
            "stack_state": {},
            "preflop_inference": {},
            "table_anchor_signals": {},
            "_internal": {
                "current_street": "preflop",
                "table_state_at_open": {
                    "known_players": sorted(table_state.get("known_players", set())),
                    "active_players": sorted(table_state.get("active_players", set())),
                },
                "seat_map": seat_map_local,
                "player_to_seat": player_to_seat,
                "known_players": set(table_state.get("known_players", set())) | set(player_to_seat.keys()),
                "known_players_by_key": {
                    _normalize_nick_key(name): name for name in (set(table_state.get("known_players", set())) | set(player_to_seat.keys()))
                },
                "active_players": set(active_players),
                "folded_players": set(),
                "all_in_players": set(),
                "preflop_confirmed_events": [],
                "preflop_unresolved_actor_count": 0,
                "preflop_state_change_count": 0,
                "preflop_action_count": 0,
                "inferred_event_count": 0,
                "inferred_fold_count": 0,
                "inferred_forced_bets_count": 0,
                "inferred_bb_check_count": 0,
                "unresolved_actor_count": 0,
                "unresolved_amount_count": 0,
                "stack_updates_count": 0,
                "stack_uncertainty_count": 0,
                "bb_seat": None,
                "sb_seat": None,
                "forced_phase_state": FORCED_PHASE_STATE_AWAITING,
                "forced_phase_ante_seen": False,
                "forced_phase_sb_seen": False,
                "forced_phase_bb_seen": False,
                "forced_phase_sb_event_index": None,
                "forced_phase_bb_event_index": None,
                "forced_phase_lock_event_index": None,
                "forced_phase_lock_reason": None,
                "stack_ledger": dict(starting_stacks),
                "street_commitment": {"preflop": {}, "flop": {}, "turn": {}, "river": {}},
                "stack_ledger_actions": [],
                "all_events": [],
                "street_marker_replay_count": 0,
                "street_marker_conflict_count": 0,
                "lifecycle_notes": [],
                "transition_context_at_open": dict(transition_context or {}),
                "unknown_exclusion_resolved_count": 0,
                "unknown_exclusion_ambiguous_count": 0,
                "unknown_exclusion_no_candidate_count": 0,
                "unknown_exclusion_excludable_unresolved_count": 0,
                "unknown_exclusion_events": [],
                "table_anchor_by_merge_pos": table_anchor_by_merge_pos,
                "table_anchor_config": table_anchor_config,
                "table_anchor_summary": table_anchor_summary,
                "anchor_window_start_merge_pos": _safe_int(
                    open_event.get("_merge_frame_pos")
                ),
                "anchor_window_end_merge_pos_exclusive": None,
            },
        }

        hand_open_event = self._build_event_payload(
            raw_event=open_event,
            current_street="preflop",
            seat_map=seat_map_local,
            known_dynamic_players=hand["_internal"]["known_players"],
            allow_roster_new=False,
        )
        hand["_internal"]["all_events"].append(hand_open_event)
        return hand

    def _close_hand(
        self,
        hand: Dict[str, Any],
        *,
        closed_by: str,
        close_event: Optional[Dict[str, Any]],
    ) -> None:
        lifecycle = hand["lifecycle"]
        lifecycle["state"] = "hand_closed"
        lifecycle["closed_by"] = str(closed_by)
        lifecycle["close_event_index"] = int(close_event.get("_event_index", 0)) if isinstance(close_event, dict) else None
        close_timestamp = _extract_timestamp_anchor(close_event or {}) if isinstance(close_event, dict) else None
        if close_timestamp:
            lifecycle["close_timestamp"] = close_timestamp
            lifecycle["end_timestamp"] = close_timestamp
        if isinstance(close_event, dict):
            hand["_internal"]["anchor_window_end_merge_pos_exclusive"] = _safe_int(
                close_event.get("_merge_frame_pos")
            )
        lifecycle["hand_closed"] = True

    def _is_alias_drift_variant(self, baseline_marker: Optional[Dict[str, Any]], candidate_marker: Dict[str, Any]) -> bool:
        if not isinstance(baseline_marker, dict):
            return False
        baseline_src = dict(baseline_marker.get("source") or {})
        candidate_src = dict(candidate_marker.get("source") or {})
        baseline_hash = str(baseline_src.get("line_hash") or "").strip()
        candidate_hash = str(candidate_src.get("line_hash") or "").strip()
        if baseline_hash and candidate_hash and baseline_hash != candidate_hash:
            return True
        baseline_norm = str(baseline_src.get("normalized_line") or "").strip().lower()
        candidate_norm = str(candidate_src.get("normalized_line") or "").strip().lower()
        if baseline_norm and candidate_norm and baseline_norm != candidate_norm:
            ratio = SequenceMatcher(a=baseline_norm, b=candidate_norm).ratio()
            return ratio >= 0.75
        return False

    def _record_street_marker_replay(
        self,
        hand: Dict[str, Any],
        *,
        event: Dict[str, Any],
        code: str,
        severity: str,
        current_street: str,
        target_street: str,
        alias_drift_suspected: bool = False,
        progression_applied: bool = False,
    ) -> None:
        internal = hand["_internal"]
        if str(code) == "duplicate_street_marker_on_current_street":
            for existing in list(hand.get("street_marker_replays") or []):
                if not isinstance(existing, dict):
                    continue
                if str(existing.get("code") or "") != "duplicate_street_marker_on_current_street":
                    continue
                if str(existing.get("current_street") or "") != str(current_street):
                    continue
                if str(existing.get("target_street") or "") != str(target_street):
                    continue
                # Keep one weak duplicate marker replay per same street pair.
                return
        replay_row = {
            "code": str(code),
            "severity": str(severity),
            "progression_applied": bool(progression_applied),
            "current_street": str(current_street),
            "target_street": str(target_street),
            "alias_drift_suspected": bool(alias_drift_suspected),
            "event": dict(event),
        }
        hand["street_marker_replays"].append(replay_row)
        internal["street_marker_replay_count"] += 1
        if str(severity).lower() == "impossible":
            internal["street_marker_conflict_count"] += 1
            hand["confidence_flags"]["unresolved_hand_transition"] = True
        internal["lifecycle_notes"].append(
            {
                "kind": "street_marker_replay",
                "code": str(code),
                "severity": str(severity),
                "event_index": int((event.get("source") or {}).get("event_index", 0) or 0),
                "current_street": str(current_street),
                "target_street": str(target_street),
                "alias_drift_suspected": bool(alias_drift_suspected),
            }
        )

    def _has_betting_progress(self, hand: Dict[str, Any]) -> bool:
        for key in ("preflop_events", "flop_events", "turn_events", "river_events"):
            if list(hand.get(key) or []):
                return True
        return False

    def _should_suppress_early_showdown_tail(self, hand: Dict[str, Any], event: Dict[str, Any]) -> bool:
        if self._has_betting_progress(hand):
            return False
        if str(hand["_internal"].get("current_street") or "preflop") != "preflop":
            return False

        source = dict(event.get("source") or {})
        source_frame = _safe_int(source.get("source_frame_index"))
        epoch_start = _safe_int(hand.get("authoritative_epoch_start_frame"))
        authoritative_opening_tail = bool(
            str(hand.get("authoritative_epoch_id") or "").strip()
            and not bool(hand.get("authoritative_epoch_partial"))
            and source_frame is not None
            and epoch_start is not None
            and int(source_frame) == int(epoch_start)
            and self._forced_phase_state(hand) == FORCED_PHASE_STATE_AWAITING
        )
        if not list(hand.get("forced_bets") or []) and not authoritative_opening_tail:
            return False

        event_idx = _safe_int(source.get("event_index"))
        open_idx = _safe_int((hand.get("lifecycle") or {}).get("open_event_index"))
        if event_idx is not None and open_idx is not None and (int(event_idx) - int(open_idx)) > 5:
            return False

        raw_blob = f"{source.get('raw_line') or ''} {source.get('normalized_line') or ''}".lower()
        has_boundary_text = any(
            token in raw_blob
            for token in (
                "posts_ante",
                "posts_small_blind",
                "posts_big_blind",
                "новая рука",
                "haumnaerca",
                "haunnaerca",
                "howaa pyka",
                "pyka #",
            )
        )
        if has_boundary_text:
            return True
        if event_idx is not None and open_idx is not None and int(event_idx) <= int(open_idx) + 2:
            return True
        return False

    def _should_suppress_forced_bet_tail(self, hand: Dict[str, Any]) -> bool:
        lifecycle = dict(hand.get("lifecycle") or {})
        if bool(lifecycle.get("showdown_or_result_seen")):
            return True
        return str(hand["_internal"].get("current_street") or "preflop") != "preflop"

    def _forced_phase_state(self, hand: Dict[str, Any]) -> str:
        return str(hand["_internal"].get("forced_phase_state") or FORCED_PHASE_STATE_AWAITING)

    def _set_forced_phase_state(
        self,
        hand: Dict[str, Any],
        *,
        state: str,
        reason: str,
        event: Optional[Dict[str, Any]] = None,
    ) -> None:
        internal = hand["_internal"]
        previous = str(internal.get("forced_phase_state") or FORCED_PHASE_STATE_AWAITING)
        target = str(state or FORCED_PHASE_STATE_AWAITING)
        if previous == target:
            return
        internal["forced_phase_state"] = target
        note: Dict[str, Any] = {
            "kind": "forced_phase_state_transition",
            "from": previous,
            "to": target,
            "reason": str(reason or ""),
        }
        if isinstance(event, dict):
            note["event_index"] = _safe_int((event.get("source") or {}).get("event_index"))
            note["event_type"] = str(event.get("event_type") or "")
        internal["lifecycle_notes"].append(note)

    def _forced_phase_has_confirmed_blinds(self, hand: Dict[str, Any]) -> bool:
        internal = hand["_internal"]
        return bool(internal.get("forced_phase_sb_seen")) and bool(internal.get("forced_phase_bb_seen"))

    def _record_misplaced_forced_bet_tail(
        self,
        hand: Dict[str, Any],
        *,
        event: Dict[str, Any],
        code: str,
    ) -> None:
        state = self._forced_phase_state(hand)
        row = {
            "code": str(code),
            "forced_phase_state": str(state),
            "event": dict(event),
        }
        hand["misplaced_forced_bet_tails"].append(row)
        hand["_internal"]["lifecycle_notes"].append(
            {
                "kind": "misplaced_forced_bet_tail",
                "code": str(code),
                "event_index": _safe_int((event.get("source") or {}).get("event_index")),
                "event_type": str(event.get("event_type") or ""),
                "forced_phase_state": str(state),
            }
        )

    def _ingest_forced_bet_phase_state(self, hand: Dict[str, Any], event: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        if self._forced_phase_state(hand) == FORCED_PHASE_STATE_AWAITING:
            self._set_forced_phase_state(
                hand,
                state=FORCED_PHASE_STATE_OPEN,
                reason="first_forced_bet_seen",
                event=event,
            )

        et = str(event.get("event_type") or "").strip().lower()
        event_idx = _safe_int((event.get("source") or {}).get("event_index"))
        if et == "posts_ante":
            internal["forced_phase_ante_seen"] = True
        elif et == "posts_small_blind":
            internal["forced_phase_sb_seen"] = True
            internal["forced_phase_sb_event_index"] = event_idx
        elif et == "posts_big_blind":
            internal["forced_phase_bb_seen"] = True
            internal["forced_phase_bb_event_index"] = event_idx

    def _maybe_lock_forced_phase(
        self,
        hand: Dict[str, Any],
        *,
        trigger_event: Dict[str, Any],
        trigger_reason: str,
        open_preflop: bool,
    ) -> None:
        if self._forced_phase_state(hand) in {FORCED_PHASE_STATE_LOCKED, FORCED_PHASE_STATE_PREFLOP_OPEN}:
            return
        if not self._forced_phase_has_confirmed_blinds(hand):
            return

        internal = hand["_internal"]
        trigger_idx = _safe_int((trigger_event.get("source") or {}).get("event_index"))
        sb_idx = _safe_int(internal.get("forced_phase_sb_event_index"))
        bb_idx = _safe_int(internal.get("forced_phase_bb_event_index"))
        blind_completion_idx = max([idx for idx in (sb_idx, bb_idx) if idx is not None], default=None)
        if trigger_idx is not None and blind_completion_idx is not None and int(trigger_idx) < int(blind_completion_idx):
            return

        internal["forced_phase_lock_event_index"] = trigger_idx
        internal["forced_phase_lock_reason"] = str(trigger_reason)
        self._set_forced_phase_state(
            hand,
            state=FORCED_PHASE_STATE_LOCKED,
            reason=str(trigger_reason),
            event=trigger_event,
        )
        if open_preflop:
            self._set_forced_phase_state(
                hand,
                state=FORCED_PHASE_STATE_PREFLOP_OPEN,
                reason=f"{str(trigger_reason)}_preflop_open",
                event=trigger_event,
            )

    def _should_commit_forced_bet_to_current_hand(
        self,
        hand: Dict[str, Any],
        event: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        et = str(event.get("event_type") or "").strip().lower()
        if et not in FORCED_BET_EVENT_TYPES:
            return False, "non_forced_bet_event"

        state = self._forced_phase_state(hand)
        if state in {FORCED_PHASE_STATE_LOCKED, FORCED_PHASE_STATE_PREFLOP_OPEN}:
            return False, "misplaced_forced_bet_after_forced_phase_lock"

        internal = hand["_internal"]
        sb_seen = bool(internal.get("forced_phase_sb_seen"))
        bb_seen = bool(internal.get("forced_phase_bb_seen"))
        if et == "posts_ante" and (sb_seen or bb_seen):
            return False, "misplaced_forced_bet_after_blinds"

        return True, None

    def _is_forced_phase_locked(self, hand: Dict[str, Any]) -> bool:
        if self._forced_phase_state(hand) in {FORCED_PHASE_STATE_LOCKED, FORCED_PHASE_STATE_PREFLOP_OPEN}:
            return True
        if self._has_betting_progress(hand):
            return True
        lifecycle = dict(hand.get("lifecycle") or {})
        if bool(lifecycle.get("showdown_or_result_seen")):
            return True
        return str(hand["_internal"].get("current_street") or "preflop") != "preflop"

    def _should_suppress_late_forced_bet_in_preflop(self, hand: Dict[str, Any], event: Dict[str, Any]) -> bool:
        et = str(event.get("event_type") or "").strip().lower()
        if et not in FORCED_BET_EVENT_TYPES:
            return False
        if self._is_forced_phase_locked(hand):
            return True

        forced = [row for row in list(hand.get("forced_bets") or []) if isinstance(row, dict)]
        sb_seen = any(str(row.get("event_type") or "").strip().lower() == "posts_small_blind" for row in forced)
        bb_seen = any(str(row.get("event_type") or "").strip().lower() == "posts_big_blind" for row in forced)
        preflop_count = int(len(list(hand.get("preflop_events") or [])))
        marker_seen = bool(hand.get("flop_marker") or hand.get("turn_marker") or hand.get("river_marker"))
        if et == "posts_ante" and (sb_seen or bb_seen) and (preflop_count > 0 or marker_seen):
            return True
        if et == "posts_small_blind" and bb_seen and preflop_count > 0:
            return True
        if et == "posts_big_blind" and bb_seen and preflop_count > 0:
            return True
        return False

    def _should_suppress_action_before_valid_open_context(
        self,
        hand: Dict[str, Any],
        event: Dict[str, Any],
        *,
        street: str,
    ) -> bool:
        et = str(event.get("event_type") or "").strip().lower()
        if et not in ACTION_EVENT_TYPES:
            return False
        if street not in {"preflop", "flop", "turn", "river"}:
            return True

        forced = [row for row in list(hand.get("forced_bets") or []) if isinstance(row, dict)]
        bb_seen = any(str(row.get("event_type") or "").strip().lower() == "posts_big_blind" for row in forced)
        preflop_actions = list(hand.get("preflop_events") or [])
        flop_actions = list(hand.get("flop_events") or [])
        turn_actions = list(hand.get("turn_events") or [])

        if street == "preflop":
            if et in {"calls", "raises_to", "bets", "is_all_in"} and not bb_seen and len(forced) < 2:
                return True
            return False
        if street == "flop":
            if not bb_seen and not preflop_actions:
                return True
            return False
        if street == "turn":
            if not hand.get("flop_marker") and not flop_actions:
                return True
            return False
        if street == "river":
            if not hand.get("turn_marker") and not turn_actions:
                return True
            if not hand.get("flop_marker") and not flop_actions:
                return True
            return False
        return False

    def _should_bootstrap_actor_to_roster(self, *, raw_event: Dict[str, Any], event_type: str, actor_raw: str) -> bool:
        if event_type not in DYNAMIC_ROSTER_BOOTSTRAP_EVENT_TYPES:
            return False
        if _is_noise_line_class(raw_event):
            return False
        if _looks_like_non_player_actor(actor_raw):
            return False
        confidence = _maybe_float(raw_event.get("parse_confidence"))
        if confidence is not None and float(confidence) < 0.68:
            return False
        return True

    def _resolve_bootstrap_actor_alias(self, *, actor_raw: str, known_players: Iterable[str]) -> str:
        actor = str(actor_raw or "").strip()
        if not actor:
            return actor
        actor_key = _normalize_nick_key(actor)
        if not actor_key:
            return actor

        best_name: Optional[str] = None
        best_score = 0.0
        for known in known_players:
            known_name = str(known or "").strip()
            if not known_name:
                continue
            known_key = _normalize_nick_key(known_name)
            if not known_key:
                continue
            score = max(_alias_containment_score(actor_key, known_key), SequenceMatcher(a=actor_key, b=known_key).ratio())
            if score > best_score:
                best_score = score
                best_name = known_name
        if best_name and best_score >= 0.84:
            return best_name
        return actor

    def _infer_actor_from_line_hint(self, *, raw_event: Dict[str, Any], known_players: Iterable[str]) -> Optional[str]:
        line = str(raw_event.get("normalized_line") or raw_event.get("raw_line") or "").strip()
        if not line:
            return None
        line_key = _normalize_nick_key(line)
        if not line_key:
            return None
        tokens = [_normalize_nick_key(tok) for tok in re.split(r"[\s,;:|()\[\]{}]+", line) if tok]
        best_name: Optional[str] = None
        best_score = 0.0
        for known in known_players:
            known_name = str(known or "").strip()
            if not known_name:
                continue
            known_key = _normalize_nick_key(known_name)
            if not known_key:
                continue
            score = 0.0
            if known_key in line_key:
                score = 1.0
            else:
                for token in tokens:
                    if not token:
                        continue
                    tok_score = SequenceMatcher(a=token, b=known_key).ratio()
                    if tok_score > score:
                        score = tok_score
            if score > best_score:
                best_score = score
                best_name = known_name
        if best_name and best_score >= 0.88:
            return best_name
        return None

    def _bootstrap_actor_context_from_raw_event(
        self,
        *,
        hand: Optional[Dict[str, Any]],
        table_state: Dict[str, Any],
        raw_event: Dict[str, Any],
        event_type: str,
    ) -> None:
        actor_raw = _actor_candidate(raw_event)
        if not actor_raw:
            return
        if not self._should_bootstrap_actor_to_roster(raw_event=raw_event, event_type=event_type, actor_raw=actor_raw):
            return

        known_players = set(table_state.get("known_players") or set())
        canonical_actor = self._resolve_bootstrap_actor_alias(actor_raw=actor_raw, known_players=known_players)
        if canonical_actor == actor_raw and canonical_actor not in known_players and len(known_players) >= int(self.max_seats):
            # Keep roster bounded: do not append a new alias/noise token once we already
            # have a full table-sized candidate set.
            return

        table_state["known_players"].add(canonical_actor)
        table_state["active_players"].add(canonical_actor)

        if hand is None:
            return
        internal = dict(hand.get("_internal") or {})
        known_players = set(internal.get("known_players") or set())
        known_players_by_key = dict(internal.get("known_players_by_key") or {})
        known_players.add(canonical_actor)
        actor_key = _normalize_nick_key(canonical_actor)
        if actor_key:
            known_players_by_key[actor_key] = canonical_actor
        internal["known_players"] = known_players
        internal["known_players_by_key"] = known_players_by_key
        internal["active_players"] = set(internal.get("active_players") or set()) | {canonical_actor}
        hand["_internal"] = internal

    def _consume_street_marker(self, hand: Dict[str, Any], event: Dict[str, Any]) -> None:
        et = str(event.get("event_type") or "").strip().lower()
        marker_street = STREET_MARKER_EVENT_TO_STREET.get(et)
        if not marker_street:
            return

        internal = hand["_internal"]
        lifecycle = hand["lifecycle"]
        current_street = str(internal.get("current_street") or "preflop")
        current_rank = _street_rank(current_street)
        target_rank = _street_rank(marker_street)

        if hand.get("winner_events"):
            self._record_street_marker_replay(
                hand,
                event=event,
                code="street_marker_after_hand_close",
                severity="impossible",
                current_street=current_street,
                target_street=marker_street,
                progression_applied=False,
            )
            return

        existing_marker = hand.get(f"{marker_street}_marker")
        alias_drift = self._is_alias_drift_variant(existing_marker, event)

        if marker_street == current_street:
            self._record_street_marker_replay(
                hand,
                event=event,
                code="duplicate_street_marker_on_current_street",
                severity="suspicious",
                current_street=current_street,
                target_street=marker_street,
                alias_drift_suspected=alias_drift,
                progression_applied=False,
            )
            return

        if current_rank < 0 or target_rank < 0:
            self._record_street_marker_replay(
                hand,
                event=event,
                code="impossible_street_jump",
                severity="impossible",
                current_street=current_street,
                target_street=marker_street,
                progression_applied=False,
            )
            return

        expected_rank = current_rank + 1
        if target_rank != expected_rank:
            if marker_street == "turn" and current_street == "preflop":
                code = "street_turn_before_street_flop"
            elif marker_street == "river" and current_street in {"preflop", "flop"}:
                code = "street_river_before_street_turn"
            elif target_rank < current_rank:
                code = "stale_or_replay_street_marker_from_previous_street"
            else:
                code = "impossible_street_jump"
            self._record_street_marker_replay(
                hand,
                event=event,
                code=code,
                severity="impossible" if code != "stale_or_replay_street_marker_from_previous_street" else "suspicious",
                current_street=current_street,
                target_street=marker_street,
                progression_applied=False,
            )
            return

        if existing_marker is None:
            hand[f"{marker_street}_marker"] = event
        else:
            self._record_street_marker_replay(
                hand,
                event=event,
                code="duplicate_street_marker_on_current_street",
                severity="suspicious",
                current_street=current_street,
                target_street=marker_street,
                alias_drift_suspected=alias_drift,
                progression_applied=False,
            )
            return

        internal["current_street"] = marker_street
        lifecycle["current_street"] = marker_street
        lifecycle["street_transitions"].append(
            {"to": marker_street, "event_index": int(event["source"]["event_index"])}
        )
        if marker_street in {"flop", "turn", "river"}:
            internal["street_commitment"][marker_street] = {}

    def _consume_event(self, hand: Dict[str, Any], raw_event: Dict[str, Any], *, table_state: Dict[str, Any]) -> bool:
        et = _event_type(raw_event)
        if et not in KNOWN_EVENT_TYPES:
            hand["unresolved_items"].append(
                {
                    "kind": "unsupported_event_type",
                    "event_type": et,
                    "event_index": int(raw_event.get("_event_index", 0)),
                    "raw_line": str(raw_event.get("raw_line") or ""),
                }
            )
            hand["confidence_flags"]["unresolved_hand_transition"] = True
            return False

        self._bootstrap_actor_context_from_raw_event(
            hand=hand,
            table_state=table_state,
            raw_event=raw_event,
            event_type=et,
        )

        current_street = hand["_internal"]["current_street"]
        event = self._build_event_payload(
            raw_event=raw_event,
            current_street=current_street,
            seat_map=hand["_internal"]["seat_map"],
            known_dynamic_players=hand["_internal"]["known_players"],
            allow_roster_new=et in ROSTER_EVENT_TYPES,
            hand_context=hand,
        )
        event_timestamp = str((event.get("source") or {}).get("timestamp") or "").strip()
        if event_timestamp:
            hand["lifecycle"]["end_timestamp"] = event_timestamp
        hand["lifecycle"]["hand_collecting"] = True
        if hand["lifecycle"]["state"] == "hand_open":
            hand["lifecycle"]["state"] = "hand_collecting"

        exclusion_status = str(event.get("actor_exclusion_status") or "").strip().lower()
        if exclusion_status:
            exclusion_row = {
                "event_type": str(event.get("event_type") or ""),
                "street": str(event.get("street") or ""),
                "actor_raw": str(event.get("actor_raw") or ""),
                "actor": str(event.get("actor") or "") or None,
                "status": exclusion_status,
                "candidates": list(event.get("actor_exclusion_candidates") or []),
                "event_index": int((event.get("source") or {}).get("event_index", 0) or 0),
            }
            hand["_internal"]["unknown_exclusion_events"].append(exclusion_row)
            if exclusion_status == "resolved_by_exclusion":
                hand["_internal"]["unknown_exclusion_resolved_count"] += 1
                hand["deduced_by_exclusion_events"].append(dict(event))
            elif exclusion_status == "unresolved_ambiguous":
                hand["_internal"]["unknown_exclusion_ambiguous_count"] += 1
            elif exclusion_status == "unresolved_no_candidate":
                hand["_internal"]["unknown_exclusion_no_candidate_count"] += 1
            elif exclusion_status.startswith("unresolved") and len(list(event.get("actor_exclusion_candidates") or [])) == 1:
                hand["_internal"]["unknown_exclusion_excludable_unresolved_count"] += 1

        if et in ROSTER_EVENT_TYPES:
            hand["seat_state_changes"].append(event)
            self._apply_table_state_change(table_state, event)
            self._apply_hand_state_change(hand, event)
            if hand["_internal"]["current_street"] == "preflop":
                hand["_internal"]["preflop_state_change_count"] += 1
            hand["_internal"]["all_events"].append(event)
            return True

        if et in BLIND_LEVEL_EVENT_TYPES:
            self._update_blind_level(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        if et in STREET_MARKER_EVENT_TO_STREET:
            self._consume_street_marker(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        if et == "hole_cards_dealt":
            hand["_internal"]["current_street"] = "preflop"
            hand["lifecycle"]["current_street"] = "preflop"
            hand["lifecycle"]["street_transitions"].append(
                {"to": "preflop", "event_index": int(event["source"]["event_index"]), "reason": "hole_cards_dealt"}
            )
            self._maybe_lock_forced_phase(
                hand,
                trigger_event=event,
                trigger_reason="sb_bb_confirmed_and_hole_cards_dealt",
                open_preflop=True,
            )
            hand["_internal"]["all_events"].append(event)
            return True

        if et in FORCED_BET_EVENT_TYPES:
            if self._should_suppress_forced_bet_tail(hand):
                hand["_internal"]["all_events"].append(event)
                hand["_internal"]["lifecycle_notes"].append(
                    {
                        "kind": "suppressed_tail_event",
                        "code": "forced_bet_replay_after_progression",
                        "event_index": int(event["source"]["event_index"]),
                        "event_type": et,
                        "current_street": str(hand["_internal"].get("current_street") or "preflop"),
                    }
                )
                return True
            should_commit, reject_code = self._should_commit_forced_bet_to_current_hand(hand, event)
            if not should_commit:
                hand["_internal"]["all_events"].append(event)
                self._record_misplaced_forced_bet_tail(
                    hand,
                    event=event,
                    code=str(reject_code or "misplaced_forced_bet_tail"),
                )
                return True
            self._update_blind_level(hand, event)
            hand["forced_bets"].append(event)
            self._ingest_forced_bet_phase_state(hand, event)
            if et == "posts_small_blind" and event.get("actor_seat") is not None:
                hand["_internal"]["sb_seat"] = int(event["actor_seat"])
            if et == "posts_big_blind" and event.get("actor_seat") is not None:
                hand["_internal"]["bb_seat"] = int(event["actor_seat"])
            self._apply_stack_update(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        if et in ACTION_EVENT_TYPES:
            street = self._resolve_event_street_for_hand(hand, event)
            event["street"] = street
            if self._should_suppress_action_before_valid_open_context(hand, event, street=street):
                hand["_internal"]["all_events"].append(event)
                hand["_internal"]["lifecycle_notes"].append(
                    {
                        "kind": "suppressed_tail_event",
                        "code": "action_before_valid_open_context",
                        "event_index": int(event["source"]["event_index"]),
                        "event_type": et,
                        "street": str(street),
                    }
                )
                return True
            if street == "preflop":
                hand["preflop_events"].append(event)
                hand["_internal"]["preflop_confirmed_events"].append(event)
                hand["_internal"]["preflop_action_count"] += 1
                if event.get("unresolved_actor"):
                    hand["_internal"]["preflop_unresolved_actor_count"] += 1
                self._maybe_lock_forced_phase(
                    hand,
                    trigger_event=event,
                    trigger_reason="sb_bb_confirmed_and_valid_preflop_action",
                    open_preflop=True,
                )
            elif street == "flop":
                hand["flop_events"].append(event)
            elif street == "turn":
                hand["turn_events"].append(event)
            elif street == "river":
                hand["river_events"].append(event)
            else:
                hand["preflop_events"].append(event)
            if et == "folds" and event.get("actor"):
                hand["_internal"]["folded_players"].add(str(event["actor"]))
            if et == "is_all_in" and event.get("actor"):
                hand["_internal"]["all_in_players"].add(str(event["actor"]))
            self._apply_stack_update(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        if et in UNCALLED_EVENT_TYPES:
            street = self._resolve_event_street_for_hand(hand, event)
            event["street"] = street
            hand["uncalled_bet_returned_events"].append(event)
            self._apply_stack_update(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        if et in SHOWDOWN_EVENT_TYPES:
            if self._should_suppress_early_showdown_tail(hand, event):
                hand["_internal"]["all_events"].append(event)
                hand["_internal"]["lifecycle_notes"].append(
                    {
                        "kind": "suppressed_tail_event",
                        "code": "early_showdown_carryover_before_betting_progress",
                        "event_index": int(event["source"]["event_index"]),
                        "event_type": et,
                    }
                )
                return True
            event["street"] = "showdown"
            hand["showdown_events"].append(event)
            hand["lifecycle"]["showdown_or_result_seen"] = True
            hand["_internal"]["all_events"].append(event)
            return True

        if et in WINNER_EVENT_TYPES:
            event["street"] = "showdown"
            hand["winner_events"].append(event)
            hand["lifecycle"]["showdown_or_result_seen"] = True
            self._apply_stack_update(hand, event)
            hand["_internal"]["all_events"].append(event)
            return True

        return False

    def _resolve_event_street_for_hand(self, hand: Dict[str, Any], event: Dict[str, Any]) -> str:
        street = str(event.get("street") or "").strip().lower()
        if street in {"preflop", "flop", "turn", "river"}:
            return street
        current = str(hand["_internal"]["current_street"] or "preflop")
        if current in {"preflop", "flop", "turn", "river"}:
            return current
        return "preflop"

    def _build_event_payload(
        self,
        *,
        raw_event: Dict[str, Any],
        current_street: str,
        seat_map: Dict[int, str],
        known_dynamic_players: Iterable[str],
        allow_roster_new: bool,
        hand_context: Optional[Dict[str, Any]] = None,
        inferred: bool = False,
        inferred_reason: Optional[str] = None,
        override_event_type: Optional[str] = None,
        override_actor: Optional[str] = None,
        override_seat: Optional[int] = None,
        override_amount: Optional[int] = None,
        override_street: Optional[str] = None,
    ) -> Dict[str, Any]:
        et = str(override_event_type or _event_type(raw_event))
        known_set = {str(p) for p in known_dynamic_players if str(p).strip()}
        by_key = {_normalize_nick_key(name): name for name in known_set}
        player_to_seat = {str(name): int(seat) for seat, name in seat_map.items()}

        actor_raw = _actor_candidate(raw_event, override_actor=override_actor)
        if not actor_raw and known_set:
            hinted_actor = self._infer_actor_from_line_hint(raw_event=raw_event, known_players=known_set)
            if hinted_actor:
                actor_raw = str(hinted_actor)

        actor_name, actor_seat, actor_resolved = self._resolve_actor(
            actor_raw=actor_raw,
            event_type=et,
            known_players=known_set,
            known_by_key=by_key,
            player_to_seat=player_to_seat,
            allow_roster_new=allow_roster_new,
        )
        observed_actor_seat = _safe_int(raw_event.get("actor_seat"))
        if (
            str(raw_event.get("actor_seat_source") or "")
            == "ACTION_OCCURRENCE_KNOWN_ROSTER"
            and observed_actor_seat is not None
            and int(observed_actor_seat) in seat_map
        ):
            actor_seat = int(observed_actor_seat)
            actor_name = str(seat_map[int(observed_actor_seat)])
            actor_resolved = True
        exclusion_meta: Dict[str, Any] = {
            "status": "not_applicable",
            "candidates": [],
            "resolved_actor": None,
            "reason": "",
        }
        if hand_context is not None and et in UNKNOWN_EXCLUSION_EVENT_TYPES:
            actor_name, actor_seat, actor_resolved, exclusion_meta = self._resolve_actor_by_exclusion(
                hand=hand_context,
                event_type=et,
                actor_raw=actor_raw,
                actor_name=actor_name,
                actor_seat=actor_seat,
                actor_resolved=actor_resolved,
                seat_map=seat_map,
                known_players=known_set,
                player_to_seat=player_to_seat,
            )
        if override_seat is not None:
            actor_seat = int(override_seat)
            actor_resolved = True if actor_name else actor_resolved

        amount = _safe_int(raw_event.get("amount"))
        if override_amount is not None:
            amount = int(override_amount)

        street = str(override_street or _event_street(raw_event, default_street=current_street))
        if street not in {"preflop", "flop", "turn", "river", "showdown"}:
            street = str(current_street or "preflop")

        unresolved_actor_value: Optional[str] = None
        if not actor_resolved and et in ACTOR_REQUIRED_EVENT_TYPES:
            unresolved_actor_value = actor_raw or "[missing_actor_raw]"

        return {
            "event_type": et,
            "street": street,
            "actor": actor_name if actor_resolved else None,
            "actor_raw": actor_raw or None,
            "actor_seat": actor_seat,
            "actor_resolved": bool(actor_resolved),
            "unresolved_actor": unresolved_actor_value,
            "actor_filled_by_exclusion": bool(exclusion_meta.get("status") == "resolved_by_exclusion"),
            "actor_exclusion_status": str(exclusion_meta.get("status") or ""),
            "actor_exclusion_candidates": list(exclusion_meta.get("candidates") or []),
            "actor_resolution_mode": (
                "filled_by_exclusion"
                if exclusion_meta.get("status") == "resolved_by_exclusion"
                else ("direct_or_fuzzy" if actor_resolved else "unresolved")
            ),
            "actor_exclusion_reason": str(exclusion_meta.get("reason") or "") or None,
            "amount": amount,
            "normalized_amount_candidate": _safe_int(
                raw_event.get("normalized_amount_candidate")
            ),
            "raw_amount_candidate": _safe_int(raw_event.get("raw_amount_candidate")),
            "amount_resolution_source": str(
                raw_event.get("amount_resolution_source") or ""
            ) or None,
            "cards": list(raw_event.get("cards") or []),
            "hand_name": str(raw_event.get("hand_name") or "") or None,
            "pot_type": str(raw_event.get("pot_type") or "") or None,
            "status_flag": str(raw_event.get("status_flag") or "") or None,
            "inferred": bool(inferred),
            "inferred_reason": str(inferred_reason or "") or None,
            "canonical_action": str(raw_event.get("canonical_action") or "") or None,
            "parse_confidence": _safe_float(raw_event.get("parse_confidence")),
            **(
                {"blind_defensive_evidence": dict(raw_event.get("blind_defensive_evidence") or {})}
                if raw_event.get("blind_defensive_evidence") else {}
            ),
            "stack_before_action": None,
            "stack_after_action": None,
            "stack_update_uncertain": False,
            "source": {
                "event_index": int(raw_event.get("_event_index", 0)),
                "line_index": _safe_int(raw_event.get("line_index")),
                "line_hash": str(raw_event.get("line_hash") or "") or None,
                "raw_line": str(raw_event.get("raw_line") or ""),
                "normalized_line": str(raw_event.get("normalized_line") or ""),
                "line_class": _line_class(raw_event) or None,
                "timestamp": str(raw_event.get("timestamp") or _extract_timestamp_anchor(raw_event) or "") or None,
                "merge_frame_pos": _safe_int(raw_event.get("_merge_frame_pos")),
                "merge_event_pos": _safe_int(raw_event.get("_merge_event_pos")),
                "source_frame_index": _safe_int(raw_event.get("_source_frame_index")),
                "street_occurrence_id": str(
                    raw_event.get("street_occurrence_id") or ""
                )
                or None,
                "occurrence_id": str(raw_event.get("occurrence_id") or "") or None,
                "action_occurrence_id": str(
                    raw_event.get("action_occurrence_id") or ""
                )
                or None,
                "chip_occurrence_id": str(
                    raw_event.get("chip_occurrence_id") or ""
                )
                or None,
            },
        }

    def _resolve_actor(
        self,
        *,
        actor_raw: str,
        event_type: str,
        known_players: set[str],
        known_by_key: Dict[str, str],
        player_to_seat: Dict[str, int],
        allow_roster_new: bool,
    ) -> Tuple[Optional[str], Optional[int], bool]:
        actor = str(actor_raw or "").strip()
        if not actor:
            return None, None, False
        if actor in known_players:
            return actor, player_to_seat.get(actor), True
        key = _normalize_nick_key(actor)
        if key and key in known_by_key:
            resolved = known_by_key[key]
            return resolved, player_to_seat.get(resolved), True

        alias_candidates: List[Tuple[float, str]] = []
        for known_name in known_players:
            known_key = _normalize_nick_key(known_name)
            score = _alias_containment_score(key, known_key)
            if score > 0.0:
                alias_candidates.append((score, known_name))
        if alias_candidates:
            alias_candidates.sort(key=lambda row: row[0], reverse=True)
            top_score, top_name = alias_candidates[0]
            second_score = alias_candidates[1][0] if len(alias_candidates) > 1 else -1.0
            # Ambiguous aliases stay unresolved to avoid neighboring nick capture.
            if top_score >= 0.92 and (top_score - second_score) >= 0.03:
                return top_name, player_to_seat.get(top_name), True

        best_name: Optional[str] = None
        best_score = 0.0
        for known_name in known_players:
            ratio = SequenceMatcher(a=key, b=_normalize_nick_key(known_name)).ratio()
            if ratio > best_score:
                best_score = ratio
                best_name = known_name
        # Keep generic fuzzy fallback strict; alias cases are handled above.
        if best_name and best_score >= 0.90:
            return best_name, player_to_seat.get(best_name), True

        if allow_roster_new and event_type in ROSTER_EVENT_TYPES:
            return actor, player_to_seat.get(actor), True
        return None, None, False

    def _resolve_actor_by_exclusion(
        self,
        *,
        hand: Dict[str, Any],
        event_type: str,
        actor_raw: str,
        actor_name: Optional[str],
        actor_seat: Optional[int],
        actor_resolved: bool,
        seat_map: Dict[int, str],
        known_players: set[str],
        player_to_seat: Dict[str, int],
    ) -> Tuple[Optional[str], Optional[int], bool, Dict[str, Any]]:
        status = "not_applicable"
        reason = ""
        actor_key = str(actor_raw or "").strip()
        if actor_resolved:
            return actor_name, actor_seat, actor_resolved, {
                "status": "already_resolved",
                "candidates": [str(actor_name)] if actor_name else [],
                "resolved_actor": actor_name,
                "reason": "",
            }

        internal = dict(hand.get("_internal") or {})
        roster: List[str] = []
        roster_from_active = [str(p) for p in list(hand.get("active_players_at_hand_start") or []) if str(p).strip()]
        if roster_from_active:
            roster = roster_from_active
        else:
            roster = [str(v) for v in seat_map.values() if str(v).strip()]
        if not roster:
            roster = [str(v) for v in known_players if str(v).strip()]
        roster = sorted(set(roster))
        if len(roster) < 2:
            return actor_name, actor_seat, actor_resolved, {
                "status": "not_applicable_roster_too_small",
                "candidates": [],
                "resolved_actor": None,
                "reason": "",
            }

        candidates = [p for p in roster if str(p).strip()]
        posted_ante: set[str] = set()
        posted_blinds: set[str] = set()
        active_players: set[str] = set()
        folded_players: set[str] = set()
        all_in_players: set[str] = set()

        if event_type == "posts_ante":
            posted_ante = {
                str(ev.get("actor") or "").strip()
                for ev in list(hand.get("forced_bets") or [])
                if str(ev.get("event_type") or "").strip().lower() == "posts_ante" and str(ev.get("actor") or "").strip()
            }
            candidates = [p for p in candidates if p not in posted_ante]
            reason = "ante_missing_player_by_exclusion"
        elif event_type in {"posts_small_blind", "posts_big_blind"}:
            posted_blinds = {
                str(ev.get("actor") or "").strip()
                for ev in list(hand.get("forced_bets") or [])
                if str(ev.get("event_type") or "").strip().lower() in {"posts_small_blind", "posts_big_blind"}
                and str(ev.get("actor") or "").strip()
            }
            candidates = [p for p in candidates if p not in posted_blinds]
            reason = "blind_missing_player_by_exclusion"
        elif event_type in ACTION_EVENT_TYPES:
            active_players = {str(v) for v in list(internal.get("active_players") or []) if str(v).strip()}
            folded_players = {str(v) for v in list(internal.get("folded_players") or []) if str(v).strip()}
            all_in_players = {str(v) for v in list(internal.get("all_in_players") or []) if str(v).strip()}
            if active_players:
                candidates = [p for p in candidates if p in active_players]
            candidates = [p for p in candidates if p not in folded_players]
            if event_type != "folds":
                candidates = [p for p in candidates if p not in all_in_players]
            if str(internal.get("current_street") or "preflop") == "preflop":
                observed_preflop = {
                    str(ev.get("actor") or "").strip()
                    for ev in list(hand.get("preflop_events") or [])
                    if str(ev.get("actor") or "").strip()
                }
                remaining = [p for p in candidates if p not in observed_preflop]
                if remaining:
                    candidates = remaining
            reason = "early_action_missing_player_by_exclusion"
        elif event_type in WINNER_EVENT_TYPES | SHOWDOWN_EVENT_TYPES | UNCALLED_EVENT_TYPES:
            reason = "tail_event_missing_player_by_exclusion"
        else:
            return actor_name, actor_seat, actor_resolved, {
                "status": status,
                "candidates": [],
                "resolved_actor": None,
                "reason": "",
            }

        normalized_candidates = sorted({str(c).strip() for c in candidates if str(c).strip()})
        roster_set = set(roster)

        def _candidate_legality(candidate: str) -> Tuple[bool, bool]:
            name = str(candidate or "").strip()
            if not name:
                return False, False
            roster_ok = bool(name in roster_set)
            action_ok = True
            if event_type == "posts_ante":
                action_ok = bool(name not in posted_ante)
            elif event_type in {"posts_small_blind", "posts_big_blind"}:
                action_ok = bool(name not in posted_blinds)
            elif event_type in ACTION_EVENT_TYPES:
                action_ok = bool((not active_players or name in active_players) and name not in folded_players)
                if event_type != "folds":
                    action_ok = bool(action_ok and name not in all_in_players)
            return roster_ok, action_ok

        if len(normalized_candidates) == 1:
            deduced_actor = normalized_candidates[0]
            deduced_seat = player_to_seat.get(deduced_actor)
            return deduced_actor, deduced_seat, True, {
                "status": "resolved_by_exclusion",
                "candidates": normalized_candidates,
                "resolved_actor": deduced_actor,
                "reason": reason or ("missing_actor_raw_by_exclusion" if not actor_key else ""),
            }

        if len(normalized_candidates) >= 2:
            if actor_key:
                scored: List[Dict[str, Any]] = []
                for candidate in normalized_candidates:
                    candidate_key = _normalize_nick_key(candidate)
                    if not candidate_key:
                        continue
                    base_score = max(
                        _alias_containment_score(actor_key, candidate_key),
                        SequenceMatcher(a=actor_key, b=candidate_key).ratio(),
                    )
                    bonus = _gq_head_confusion_bonus(actor_key, candidate_key)
                    boosted_score = min(1.0, float(base_score) + float(bonus))
                    roster_ok, action_ok = _candidate_legality(candidate)
                    scored.append(
                        {
                            "candidate": candidate,
                            "base": float(base_score),
                            "bonus": float(bonus),
                            "boosted": float(boosted_score),
                            "roster_ok": bool(roster_ok),
                            "action_ok": bool(action_ok),
                        }
                    )

                if scored:
                    scored.sort(key=lambda row: (float(row["boosted"]), float(row["base"])), reverse=True)
                    top = scored[0]
                    second_boosted = float(scored[1]["boosted"]) if len(scored) > 1 else -1.0
                    margin = float(top["boosted"]) - second_boosted
                    unique_best = bool(margin >= 0.10)
                    if (
                        float(top["bonus"]) > 0.0
                        and float(top["boosted"]) >= 0.90
                        and unique_best
                        and bool(top["roster_ok"])
                        and bool(top["action_ok"])
                    ):
                        deduced_actor = str(top["candidate"])
                        deduced_seat = player_to_seat.get(deduced_actor)
                        return deduced_actor, deduced_seat, True, {
                            "status": "resolved_by_exclusion",
                            "candidates": normalized_candidates,
                            "resolved_actor": deduced_actor,
                            "reason": "gq_confusion_bonus_unique_legal_candidate",
                        }

            return actor_name, actor_seat, actor_resolved, {
                "status": "unresolved_ambiguous",
                "candidates": normalized_candidates,
                "resolved_actor": None,
                "reason": "multiple_plausible_roster_candidates"
                if actor_key
                else "missing_actor_raw_multiple_plausible_roster_candidates",
            }

        return actor_name, actor_seat, actor_resolved, {
            "status": "unresolved_no_candidate",
            "candidates": [],
            "resolved_actor": None,
            "reason": "no_plausible_roster_candidate"
            if actor_key
            else "missing_actor_raw_no_plausible_roster_candidate",
        }

    def _apply_table_state_change(self, table_state: Dict[str, Any], event: Dict[str, Any]) -> None:
        et = str(event.get("event_type") or "")
        actor = str(event.get("actor") or event.get("actor_raw") or "").strip()
        if not actor:
            return
        table_state["known_players"].add(actor)
        if et in {"player_joined", "player_back_in"}:
            table_state["active_players"].add(actor)
            table_state["sitting_out"].discard(actor)
        elif et in {"player_left", "player_sit_out"}:
            table_state["active_players"].discard(actor)
            table_state["sitting_out"].add(actor)

    def _apply_hand_state_change(self, hand: Dict[str, Any], event: Dict[str, Any]) -> None:
        et = str(event.get("event_type") or "")
        actor = str(event.get("actor") or event.get("actor_raw") or "").strip()
        if not actor:
            return
        internal = hand["_internal"]
        internal["known_players"].add(actor)
        internal["known_players_by_key"][_normalize_nick_key(actor)] = actor
        if et in {"player_joined", "player_back_in"}:
            internal["active_players"].add(actor)
            internal["folded_players"].discard(actor)
        elif et in {"player_left", "player_sit_out"}:
            internal["active_players"].discard(actor)
            internal["folded_players"].discard(actor)

    def _update_blind_level(self, hand: Dict[str, Any], event: Dict[str, Any]) -> None:
        et = str(event.get("event_type") or "")
        amount = _safe_int(event.get("amount"))
        if et == "posts_small_blind" and amount is not None:
            hand["blinds"]["small_blind"] = int(amount)
        elif et == "posts_big_blind" and amount is not None:
            hand["blinds"]["big_blind"] = int(amount)
        elif et == "posts_ante" and amount is not None:
            hand["ante"] = int(amount)
        elif et == "blinds_set":
            sb = _safe_int(event.get("blind_small"))
            bb = _safe_int(event.get("blind_big"))
            if sb is not None:
                hand["blinds"]["small_blind"] = int(sb)
            if bb is not None:
                hand["blinds"]["big_blind"] = int(bb)
        elif et == "ante_set":
            ante = _safe_int(event.get("ante"))
            if ante is not None:
                hand["ante"] = int(ante)
        elif et == "blind_level_up":
            hand["level"] = "up"

    def _apply_stack_update(self, hand: Dict[str, Any], event: Dict[str, Any]) -> None:
        et = str(event.get("event_type") or "")
        if et not in STACK_UPDATE_EVENT_TYPES:
            return

        actor = str(event.get("actor") or "").strip()
        amount = _safe_int(event.get("amount"))
        internal = hand["_internal"]
        ledger: Dict[str, Optional[int]] = internal["stack_ledger"]
        street = str(event.get("street") or "preflop")
        if street not in {"preflop", "flop", "turn", "river"}:
            street = str(internal.get("current_street") or "preflop")
        commitments = internal["street_commitment"].setdefault(street, {})

        if not actor:
            if et not in WINNER_EVENT_TYPES:
                event["stack_update_uncertain"] = True
                internal["stack_uncertainty_count"] += 1
            return

        if actor not in ledger:
            ledger[actor] = None

        before = ledger.get(actor)
        delta: Optional[int] = None
        uncertain = False

        if et == "posts_ante":
            if amount is None:
                uncertain = True
            else:
                # Antes are dead money and do not count toward a later
                # preflop raise-to target.
                delta = -int(amount)
        elif et in {"posts_small_blind", "posts_big_blind", "bets"}:
            if amount is None:
                uncertain = True
            else:
                delta = -int(amount)
                commitments[actor] = int(commitments.get(actor, 0) or 0) + int(amount)
        elif et == "calls":
            if amount is None:
                uncertain = True
            else:
                delta = -int(amount)
                commitments[actor] = int(commitments.get(actor, 0) or 0) + int(amount)
        elif et == "raises_to":
            current = int(commitments.get(actor, 0) or 0)
            if amount is None:
                uncertain = True
            elif amount >= current:
                invest = int(amount) - current
                delta = -invest
                commitments[actor] = int(amount)
            else:
                uncertain = True
        elif et == "is_all_in":
            current = int(commitments.get(actor, 0) or 0)
            if amount is None:
                uncertain = True
            elif amount > current:
                invest = int(amount) - current
                delta = -invest
                commitments[actor] = int(amount)
            else:
                delta = -int(amount)
                commitments[actor] = current + int(amount)
                uncertain = True
        elif et == "uncalled_bet_returned":
            if amount is None:
                uncertain = True
            else:
                delta = int(amount)
                current = int(commitments.get(actor, 0) or 0)
                commitments[actor] = max(0, current - int(amount))
        elif et in WINNER_EVENT_TYPES:
            if amount is None:
                uncertain = True
            else:
                delta = int(amount)

        if delta is not None:
            internal["stack_updates_count"] += 1
            if before is not None:
                after = int(before) + int(delta)
                if after < 0:
                    uncertain = True
                else:
                    ledger[actor] = after
            else:
                after = None
                uncertain = True
            event["stack_before_action"] = before
            event["stack_after_action"] = after
        else:
            event["stack_before_action"] = before
            event["stack_after_action"] = before

        if uncertain:
            event["stack_update_uncertain"] = True
            internal["stack_uncertainty_count"] += 1

        internal["stack_ledger_actions"].append(
            {
                "event_type": et,
                "street": street,
                "actor": actor,
                "amount": amount,
                "delta": delta,
                "stack_before_action": event.get("stack_before_action"),
                "stack_after_action": event.get("stack_after_action"),
                "uncertain": bool(event.get("stack_update_uncertain")),
                "inferred": bool(event.get("inferred")),
            }
        )

    def _finalize_hand(self, hand: Dict[str, Any]) -> None:
        hand_timing: Dict[str, float] = {}

        t0 = time.perf_counter()
        self._finalize_table_anchor_signals(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["finalize_table_anchor_signals_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("finalize_table_anchor_signals_sec", elapsed)

        t0 = time.perf_counter()
        self._infer_forced_bets(hand)
        self._reconcile_hand_start_stack_baseline(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["infer_forced_bets_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("infer_forced_bets_sec", elapsed)

        # This is the primary betting stream.  It consumes visual table
        # observations and poker order/math before any legacy chat-based action
        # inference runs below.  Chat can only be attached as a secondary hint.
        t0 = time.perf_counter()
        internal = hand.get("_internal") or {}
        apply_primary_betting_reconstruction(
            hand,
            anchors=internal.get("table_anchor_by_merge_pos") or {},
            start_merge_pos=_safe_int(internal.get("anchor_window_start_merge_pos")),
            end_merge_pos_exclusive=_safe_int(
                internal.get("anchor_window_end_merge_pos_exclusive")
            ),
        )
        elapsed = time.perf_counter() - t0
        hand_timing["primary_visual_math_betting_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("primary_visual_math_betting_sec", elapsed)

        t0 = time.perf_counter()
        self._infer_preflop_actions(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["infer_preflop_actions_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("infer_preflop_actions_sec", elapsed)

        t0 = time.perf_counter()
        self._apply_preflop_legality(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["apply_preflop_legality_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("apply_preflop_legality_sec", elapsed)

        t0 = time.perf_counter()
        internal = hand.get("_internal") or {}
        apply_expected_actor_engine(
            hand,
            anchors=internal.get("table_anchor_by_merge_pos") or {},
        )
        # Newly derived actors must participate in the already-existing stack
        # ledger; no separate accounting implementation is introduced.
        self._rebuild_stack_ledger(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["apply_expected_actor_engine_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("apply_expected_actor_engine_sec", elapsed)

        t0 = time.perf_counter()
        self._mark_unresolved(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["mark_unresolved_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("mark_unresolved_sec", elapsed)

        t0 = time.perf_counter()
        self._build_hh_order(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["build_hh_order_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("build_hh_order_sec", elapsed)

        t0 = time.perf_counter()
        self._apply_rules_validation(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["apply_rules_validation_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("apply_rules_validation_sec", elapsed)

        t0 = time.perf_counter()
        self._derive_structural_violations(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["derive_structural_violations_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("derive_structural_violations_sec", elapsed)

        t0 = time.perf_counter()
        self._finalize_stack_state(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["finalize_stack_state_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("finalize_stack_state_sec", elapsed)

        t0 = time.perf_counter()
        self._finalize_confidence(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["finalize_confidence_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("finalize_confidence_sec", elapsed)

        t0 = time.perf_counter()
        self._attach_inference_layer(hand)
        elapsed = time.perf_counter() - t0
        hand_timing["run_hand_inference_layer_sec"] = float(round(elapsed, 6))
        self._runtime_timing_add_stage("run_hand_inference_layer_sec", elapsed)

        hand_timing["finalize_total_sec"] = float(round(sum(hand_timing.values()), 6))
        if isinstance(self._runtime_timing, dict):
            self._runtime_timing["hands_finalized"] = int(self._runtime_timing.get("hands_finalized", 0) or 0) + 1
            per_hand = self._runtime_timing.get("per_hand_finalize_summary")
            if isinstance(per_hand, list):
                per_hand.append(
                    {
                        "hand_id": str(hand.get("hand_id") or ""),
                        "timing_sec": hand_timing,
                    }
                )
                if len(per_hand) > 200:
                    del per_hand[:-200]
        hand.pop("_internal", None)

    def _attach_inference_layer(self, hand: Dict[str, Any]) -> None:
        """Attach additive inference-layer artifact without mutating assembled events."""

        try:
            hand["inference_layer"] = run_hand_inference_layer(hand)
        except Exception as exc:
            hand["inference_layer"] = {
                "enabled": False,
                "version": "1.0.0",
                "error": f"inference_layer_failed:{exc.__class__.__name__}",
            }

    def _apply_rules_validation(self, hand: Dict[str, Any]) -> None:
        transition_forensics = list(((hand.get("transition_validation") or {}).get("forensic_flags") or []))
        try:
            rules_validation = self._rules_validator.analyze_hand(hand)
            hand["rules_validation"] = rules_validation
            hand["forensic_flags"] = transition_forensics + list(rules_validation.get("forensic_flags") or [])
        except Exception as exc:
            hand["rules_validation"] = {
                "layer": "nlhe_mtt_rules_state_validator",
                "version": "1.0.0",
                "error": f"rules_validation_failed:{exc.__class__.__name__}",
            }
            hand["forensic_flags"] = transition_forensics

    def _derive_structural_violations(self, hand: Dict[str, Any]) -> None:
        rules = dict(hand.get("rules_validation") or {})
        transitions = dict(rules.get("transitions") or {})
        impossible = [row for row in list(transitions.get("impossible_observed") or []) if isinstance(row, dict)]
        suspicious = [row for row in list(transitions.get("suspicious_observed") or []) if isinstance(row, dict)]
        forensic = [row for row in list(rules.get("forensic_flags") or []) if isinstance(row, dict)]
        lifecycle_notes = [row for row in list((hand.get("_internal") or {}).get("lifecycle_notes") or []) if isinstance(row, dict)]
        unresolved_items = [row for row in list(hand.get("unresolved_items") or []) if isinstance(row, dict)]

        rows: List[Dict[str, Any]] = []
        seen: set[Tuple[str, Optional[int], str]] = set()

        def push(
            *,
            code: str,
            severity: str,
            message: str,
            event_index: Optional[int] = None,
            context: Optional[Dict[str, Any]] = None,
            collapse_hand: bool = True,
        ) -> None:
            sig = (str(code), _safe_int(event_index), str(message))
            if sig in seen:
                return
            seen.add(sig)
            row = {
                "code": str(code),
                "severity": str(severity),
                "message": str(message),
                "event_index": _safe_int(event_index),
                "context": dict(context or {}),
                "source": "structural_layer",
                "collapse_hand": bool(collapse_hand),
            }
            rows.append(row)

        attached_event_indices: set[int] = set()
        for key in (
            "forced_bets",
            "preflop_events",
            "flop_events",
            "turn_events",
            "river_events",
            "showdown_events",
            "winner_events",
            "uncalled_bet_returned_events",
        ):
            for event in list(hand.get(key) or []):
                if not isinstance(event, dict):
                    continue
                idx = _safe_int((event.get("source") or {}).get("event_index"))
                if idx is not None:
                    attached_event_indices.add(int(idx))

        def is_attached_event_index(event_index: Any) -> bool:
            idx = _safe_int(event_index)
            return bool(idx is not None and int(idx) in attached_event_indices)

        def has_attached_trigger(items: List[Dict[str, Any]], *, codes: set[str]) -> bool:
            for row in items:
                if str(row.get("code") or "") not in codes:
                    continue
                if is_attached_event_index(row.get("event_index")):
                    return True
            return False

        def has_attached_street_marker_replay() -> bool:
            for replay in list(hand.get("street_marker_replays") or []):
                if not isinstance(replay, dict):
                    continue
                event = dict(replay.get("event") or {})
                idx = _safe_int((event.get("source") or {}).get("event_index"))
                if is_attached_event_index(idx):
                    return True
            return False

        forced_bets = sorted(
            [row for row in list(hand.get("forced_bets") or []) if isinstance(row, dict)],
            key=lambda ev: int(
                idx if (idx := _safe_int(((ev.get("source") or {}).get("event_index")))) is not None else 10**9
            ),
        )
        sb_seen = False
        bb_seen = False
        post_blind_ante_seen = False
        for ev in forced_bets:
            et = str(ev.get("event_type") or "").strip().lower()
            idx = _safe_int((ev.get("source") or {}).get("event_index"))
            if et == "posts_small_blind":
                sb_seen = True
            elif et == "posts_big_blind":
                bb_seen = True
            elif et == "posts_ante" and (sb_seen or bb_seen):
                post_blind_ante_seen = True
                push(
                    code="post_blind_ante_violation",
                    severity="impossible",
                    message="Ante posted after blind sequence was already observed in the same hand.",
                    event_index=idx,
                    context={"event_type": et},
                )

        if post_blind_ante_seen:
            push(
                code="forced_bet_sequence_violation",
                severity="impossible",
                message="Forced-bet sequence is inconsistent (late ante after blinds).",
            )
        if bb_seen and not sb_seen:
            push(
                code="forced_bet_sequence_violation",
                severity="suspicious",
                message="Big blind observed without a matching small blind event.",
            )

        impossible_codes = {str(row.get("code") or "") for row in impossible}
        suspicious_codes = {str(row.get("code") or "") for row in suspicious}
        forensic_codes = {str(row.get("code") or "") for row in forensic}

        if any(
            code in impossible_codes
            for code in {
                "check_with_open_bet",
                "call_without_open_bet",
                "bet_after_bet_already_open_on_street",
                "raise_to_without_open_bet",
                "action_from_folded_player",
                "action_from_all_in_player_without_legal_path",
            }
        ):
            push(
                code="invalid_preflop_open_sequence",
                severity="impossible",
                message="Action order/opening sequence is inconsistent with poker action flow.",
            )
            push(
                code="invalid_action_order",
                severity="impossible",
                message="Observed action order violates poker action constraints.",
            )

        if any(
            code in impossible_codes
            for code in {
                "street_turn_before_street_flop",
                "street_river_before_street_turn",
                "impossible_street_jump",
                "multiple_conflicting_street_transitions_in_one_hand",
            }
        ):
            push(
                code="invalid_street_transition_sequence",
                severity="impossible",
                message="Street marker progression violates canonical flop/turn/river order.",
            )
        street_progression_codes = {
            "duplicate_street_marker_on_same_street",
            "stale_or_replay_street_marker_from_previous_street",
            "unexpected_street_jump",
            "tail_or_replay_street_marker_near_next_hand_boundary",
        }
        if (
            has_attached_trigger(forensic, codes=street_progression_codes)
            or has_attached_street_marker_replay()
            or has_attached_trigger(suspicious, codes={"duplicate_street_marker_on_current_street"})
        ):
            push(
                code="street_marker_without_valid_progression",
                severity="suspicious",
                message="Street marker replay/duplication detected without valid progression.",
            )

        action_after_close_impossible_codes = {
            "action_after_hand_closed",
            "street_marker_after_hand_close",
            "wins_main_pot_after_hand_closed",
        }
        action_after_close_forensic_codes = {
            "action_after_closed_hand",
            "winner_after_hand_close",
            "tail_or_replay_marker_after_hand_close",
        }
        if (
            has_attached_trigger(impossible, codes=action_after_close_impossible_codes)
            or has_attached_trigger(forensic, codes=action_after_close_forensic_codes)
        ):
            push(
                code="action_after_reasonable_hand_close",
                severity="impossible",
                message="Events continue after hand closure/showdown boundary.",
            )

        if any(
            code in impossible_codes
            for code in {
                "wins_main_pot_before_reasonable_betting_conflict_resolution",
                "uncalled_bet_returned_without_uncovered_aggression",
                "wins_main_pot_after_hand_closed",
            }
        ) or any(
            code in forensic_codes
            for code in {"uncalled_return_without_aggression_context", "winner_after_hand_close"}
        ):
            push(
                code="invalid_showdown_or_winner_sequence",
                severity="impossible",
                message="Showdown/winner chain is inconsistent with betting resolution.",
            )

        preflop_info = dict(hand.get("preflop_inference") or {})
        preflop_disabled_reasons = {
            str(value)
            for value in list(preflop_info.get("disabled_reasons") or [])
            if str(value).strip()
        }
        preflop_order_basis_state = self._preflop_order_basis_state(hand)
        preflop_order_basis_usable = bool(preflop_order_basis_state.get("usable"))
        preflop_order_basis_level = str(preflop_order_basis_state.get("basis_level") or ORDER_BASIS_LEVEL_UNUSABLE)
        preflop_order_basis_true_unusable = bool(preflop_order_basis_state.get("true_unusable_context"))
        bridge_conflicted = bool(
            (_safe_int(hand.get("inference_bridge_conflict_count")) or 0) > 0
            or bool(list(hand.get("inference_bridge_conflict_reason_codes") or []))
        )
        has_attached_action_order_note = any(
            str(note.get("kind") or "") == "suppressed_tail_event"
            and str(note.get("code") or "") == "action_before_valid_open_context"
            and is_attached_event_index(note.get("event_index"))
            for note in lifecycle_notes
        )
        has_invalid_action_order_context = bool(
            any(
                code in impossible_codes
                for code in {
                    "check_with_open_bet",
                    "call_without_open_bet",
                    "bet_after_bet_already_open_on_street",
                    "raise_to_without_open_bet",
                    "action_from_folded_player",
                    "action_from_all_in_player_without_legal_path",
                }
            )
            or has_attached_action_order_note
        )
        has_hard_structural_context = bool(
            any(
                code in impossible_codes
                for code in {
                    "street_turn_before_street_flop",
                    "street_river_before_street_turn",
                    "impossible_street_jump",
                    "multiple_conflicting_street_transitions_in_one_hand",
                    "wins_main_pot_before_reasonable_betting_conflict_resolution",
                    "uncalled_bet_returned_without_uncovered_aggression",
                    "wins_main_pot_after_hand_closed",
                }
            )
            or has_attached_trigger(forensic, codes=action_after_close_forensic_codes)
        )

        unknown_attached_rows: List[Dict[str, Any]] = []
        unknown_reason_counter: Counter[str] = Counter()
        unknown_resolution_counter: Counter[str] = Counter()
        ambiguous_attached_count = 0
        no_candidate_attached_count = 0
        for row in unresolved_items:
            kind = str(row.get("kind") or "")
            if not kind.startswith("unresolved_actor"):
                continue
            unresolved_idx = _safe_int(row.get("event_index"))
            if not is_attached_event_index(unresolved_idx):
                continue
            unknown_attached_rows.append(row)
            reason_code = str(row.get("unknown_actor_reason_code") or "").strip()
            resolution_class = str(row.get("unknown_actor_resolution_class") or "").strip()
            if reason_code:
                unknown_reason_counter[reason_code] += 1
            if resolution_class:
                unknown_resolution_counter[resolution_class] += 1
            if kind == "unresolved_actor_ambiguous":
                ambiguous_attached_count += 1
            elif kind == "unresolved_actor_no_candidate":
                no_candidate_attached_count += 1

        unknown_total = int(len(unknown_attached_rows))
        repeated_unknown = bool(unknown_total >= 2)
        order_basis_broken = bool(preflop_order_basis_true_unusable)
        order_basis_broken_non_unknown = bool(
            any(reason in {"bb_seat_unknown", "sb_seat_unknown", "insufficient_active_seats"} for reason in preflop_disabled_reasons)
        )

        unknown_actor_severity = "none"
        if unknown_total > 0:
            high_guard = bool(
                order_basis_broken
                and (
                    (repeated_unknown and (has_invalid_action_order_context or bridge_conflicted or no_candidate_attached_count > 0))
                    or (no_candidate_attached_count > 0 and has_invalid_action_order_context)
                    or (unknown_total >= 1 and has_hard_structural_context)
                )
            )
            medium_guard = bool(
                not high_guard
                and (
                    no_candidate_attached_count > 0
                    or repeated_unknown
                    or (order_basis_broken and order_basis_broken_non_unknown)
                    or preflop_order_basis_level == ORDER_BASIS_LEVEL_WEAK
                    or bridge_conflicted
                )
            )
            if high_guard:
                unknown_actor_severity = "high"
            elif medium_guard:
                unknown_actor_severity = "medium"
            else:
                unknown_actor_severity = "low"

        unknown_actor_escalate_to_structural = bool(unknown_actor_severity == "high")
        unknown_diagnostics: Dict[str, Any] = {
            "version": "unknown_actor_diagnostics_v1",
            "severity": unknown_actor_severity,
            "signals_total": int(unknown_total),
            "attached_ambiguous_count": int(ambiguous_attached_count),
            "attached_no_candidate_count": int(no_candidate_attached_count),
            "reason_code_counts": {str(k): int(v) for k, v in sorted(unknown_reason_counter.items())},
            "resolution_class_counts": {str(k): int(v) for k, v in sorted(unknown_resolution_counter.items())},
            "order_basis_usable": preflop_order_basis_usable,
            "order_basis_level": str(preflop_order_basis_level),
            "order_basis_true_unusable_context": bool(preflop_order_basis_true_unusable),
            "bridge_conflicted": bool(bridge_conflicted),
            "invalid_action_order_context": bool(has_invalid_action_order_context),
            "hard_structural_context": bool(has_hard_structural_context),
            "structural_escalated": bool(unknown_actor_escalate_to_structural),
            "structural_escalated_count": 0,
            "signal_codes": [],
        }

        if unknown_total > 0:
            for row in unknown_attached_rows:
                kind = str(row.get("kind") or "")
                candidates = [str(value) for value in list(row.get("exclusion_candidates") or []) if str(value).strip()]
                unresolved_idx = _safe_int(row.get("event_index"))
                reason_code = str(row.get("unknown_actor_reason_code") or "").strip()
                if kind == "unresolved_actor" and len(candidates) == 1:
                    if unknown_actor_escalate_to_structural:
                        push(
                            code="unknown_actor_with_excludable_roster",
                            severity="suspicious",
                            message="Unknown actor remained unresolved despite one excludable roster candidate.",
                            event_index=unresolved_idx,
                            context={"candidate": candidates[0], "unknown_actor_severity": unknown_actor_severity},
                        )
                        unknown_diagnostics["structural_escalated_count"] = int(
                            unknown_diagnostics.get("structural_escalated_count") or 0
                        ) + 1
                    unknown_diagnostics["signal_codes"].append("unknown_actor_with_excludable_roster")
                    continue

                if kind == "unresolved_actor_ambiguous":
                    unknown_diagnostics["signal_codes"].append("unknown_actor_unresolved_ambiguous")
                    if unknown_actor_escalate_to_structural:
                        push(
                            code="unknown_actor_unresolved_ambiguous",
                            severity="suspicious",
                            message="Unknown actor unresolved: multiple plausible roster candidates.",
                            event_index=unresolved_idx,
                            context={
                                "candidates": candidates,
                                "unknown_actor_severity": unknown_actor_severity,
                                "unknown_actor_reason_code": reason_code or None,
                            },
                        )
                        unknown_diagnostics["structural_escalated_count"] = int(
                            unknown_diagnostics.get("structural_escalated_count") or 0
                        ) + 1
                    continue

                if kind == "unresolved_actor_no_candidate":
                    unknown_diagnostics["signal_codes"].append("unknown_actor_unresolved_no_candidate")
                    if unknown_actor_escalate_to_structural:
                        push(
                            code="unknown_actor_unresolved_no_candidate",
                            severity="suspicious",
                            message="Unknown actor unresolved: no viable roster candidates remained.",
                            event_index=unresolved_idx,
                            context={
                                "unknown_actor_severity": unknown_actor_severity,
                                "unknown_actor_reason_code": reason_code or None,
                            },
                        )
                        unknown_diagnostics["structural_escalated_count"] = int(
                            unknown_diagnostics.get("structural_escalated_count") or 0
                        ) + 1
                    continue

                unknown_diagnostics["signal_codes"].append("unknown_actor_unresolved_generic")

        unknown_diagnostics["signal_codes"] = sorted({str(v) for v in list(unknown_diagnostics.get("signal_codes") or []) if str(v).strip()})
        hand["unknown_actor_diagnostics"] = unknown_diagnostics

        for note in lifecycle_notes:
            if str(note.get("kind") or "") != "suppressed_tail_event":
                continue
            note_code = str(note.get("code") or "")
            if note_code in {
                "forced_bet_replay_after_progression",
                "late_forced_bet_after_forced_phase_lock",
            }:
                # Suppressed forced tails/replays stay as tail/noise markers and are
                # not structural forced-order breaks because they were not committed.
                continue
            if note_code == "action_before_valid_open_context":
                note_idx = _safe_int(note.get("event_index"))
                if not is_attached_event_index(note_idx):
                    continue
                push(
                    code="invalid_action_order",
                    severity="suspicious",
                    message="Action was suppressed because the hand/street open context was not valid yet.",
                    event_index=note_idx,
                    context={"note": "suppressed_tail_event"},
                )

        if any(bool(row.get("collapse_hand", True)) for row in rows):
            push(
                code=STRUCTURAL_CODE_INVALID_HAND_STRUCTURE,
                severity="impossible",
                message="Hand contains one or more structural poker-logic violations.",
            )

        hand["structural_violations"] = rows
        hand["structural_violation_codes"] = sorted({str(row.get("code") or "") for row in rows if str(row.get("code") or "")})

        existing_forensic = list(hand.get("forensic_flags") or [])
        existing_signatures = {
            (str(row.get("code") or ""), _safe_int((row.get("context") or {}).get("event_index")), str(row.get("message") or ""))
            for row in existing_forensic
            if isinstance(row, dict)
        }
        unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
        unknown_signal_codes = [str(v) for v in list(unknown_diag.get("signal_codes") or []) if str(v).strip()]
        unknown_severity = str(unknown_diag.get("severity") or "none").strip().lower()
        if unknown_signal_codes:
            forensic_severity = "info" if unknown_severity == "low" else ("suspicious" if unknown_severity in {"medium", "high"} else "suspicious")
            for code in unknown_signal_codes:
                sig = (str(code), None, "Unknown actor invariant signal observed.")
                if sig in existing_signatures:
                    continue
                existing_signatures.add(sig)
                existing_forensic.append(
                    {
                        "code": str(code),
                        "severity": forensic_severity,
                        "context": {
                            "unknown_actor_severity": unknown_severity,
                            "structural_escalated": bool(unknown_diag.get("structural_escalated")),
                        },
                        "message": "Unknown actor invariant signal observed.",
                        "source": "unknown_actor_invariant",
                    }
                )
        for row in rows:
            sig = (
                str(row.get("code") or ""),
                _safe_int((row.get("context") or {}).get("event_index")),
                str(row.get("message") or ""),
            )
            if sig in existing_signatures:
                continue
            existing_signatures.add(sig)
            existing_forensic.append(
                {
                    "code": str(row.get("code") or ""),
                    "severity": str(row.get("severity") or "suspicious"),
                    "context": dict(row.get("context") or {}),
                    "message": str(row.get("message") or ""),
                    "source": "structural_layer",
                }
            )
        hand["forensic_flags"] = existing_forensic

    def _finalize_table_anchor_signals(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        anchor_by_merge = internal.get("table_anchor_by_merge_pos")
        if not isinstance(anchor_by_merge, dict):
            anchor_by_merge = {}
        config = dict(internal.get("table_anchor_config") or {})
        config_issues = [str(v) for v in list(config.get("issues") or []) if str(v).strip()]

        merge_positions: List[int] = []
        for event in list(internal.get("all_events") or []):
            if not isinstance(event, dict):
                continue
            source = dict(event.get("source") or {})
            merge_pos = _safe_int(source.get("merge_frame_pos"))
            if merge_pos is not None:
                merge_positions.append(int(merge_pos))
        merge_positions = sorted(set(merge_positions))

        sampled_by_merge: Dict[int, Dict[str, Any]] = {}
        samples: List[Dict[str, Any]] = []
        for merge_pos in merge_positions:
            row = anchor_by_merge.get(int(merge_pos))
            if not isinstance(row, dict):
                continue
            sampled_by_merge[int(merge_pos)] = dict(row)
            samples.append(dict(row))

        # Pot checkpoints are frame-state observations and may occur on the
        # first stable frame after chips are swept, even when that sampled
        # frame emitted no new chat event.  Keep the existing event-position
        # anchor sampling above for action inference, but scan the full hand
        # window for closed-round pot evidence.
        window_start = _safe_int(internal.get("anchor_window_start_merge_pos"))
        window_end = _safe_int(
            internal.get("anchor_window_end_merge_pos_exclusive")
        )
        pot_samples = [
            dict(row)
            for merge_pos, row in sorted(anchor_by_merge.items())
            if isinstance(row, dict)
            and (window_start is None or int(merge_pos) >= int(window_start))
            and (window_end is None or int(merge_pos) < int(window_end))
            and bool(row.get("pot_observation_round_closed"))
        ]
        showdown_samples = [
            observation
            for merge_pos, row in sorted(anchor_by_merge.items())
            if isinstance(row, dict)
            and (window_start is None or int(merge_pos) >= int(window_start))
            and (window_end is None or int(merge_pos) < int(window_end))
            for observation in list(row.get("showdown_overlay_observations") or [])
            if isinstance(observation, dict)
        ]

        occurrence_by_id: Dict[str, Dict[str, Any]] = {}
        epoch_id = str(
            hand.get("authoritative_epoch_id") or hand.get("hand_id") or ""
        ).strip() or None
        seat_map = dict(internal.get("seat_map") or hand.get("seat_map") or {})
        for raw in showdown_samples:
            row = dict(raw)
            occurrence_id = str(row.get("occurrence_id") or "").strip()
            if not occurrence_id:
                continue
            row["hand_epoch_id"] = epoch_id
            seat_no = _safe_int(row.get("seat_no"))
            if not str(row.get("player") or "").strip() and seat_no is not None:
                row["player"] = seat_map.get(int(seat_no)) or seat_map.get(str(int(seat_no)))
            existing = occurrence_by_id.get(occurrence_id)
            if existing is None:
                occurrence_by_id[occurrence_id] = row
                continue
            existing["first_frame_index"] = min(
                int(_safe_int(existing.get("first_frame_index")) or 10**9),
                int(_safe_int(row.get("first_frame_index")) or 10**9),
            )
            existing["last_frame_index"] = max(
                int(_safe_int(existing.get("last_frame_index")) or -1),
                int(_safe_int(row.get("last_frame_index")) or -1),
            )
            existing["stable_frames"] = max(
                int(_safe_int(existing.get("stable_frames")) or 1),
                int(_safe_int(row.get("stable_frames")) or 1),
            )
            existing["cards_read_triggered"] = bool(
                existing.get("cards_read_triggered") or row.get("cards_read_triggered")
            )
            existing["cards_confirmed"] = bool(
                existing.get("cards_confirmed") or row.get("cards_confirmed")
            )
            if row.get("cards"):
                existing["cards"] = list(row.get("cards") or [])
            if not str(existing.get("player") or "").strip() and row.get("player"):
                existing["player"] = row.get("player")
        showdown_timeline = sorted(
            occurrence_by_id.values(),
            key=lambda row: (
                int(_safe_int(row.get("first_frame_index")) or -1),
                int(_safe_int(row.get("seat_no")) or -1),
                str(row.get("state") or ""),
            ),
        )

        out: Dict[str, Any] = {
            "enabled": True,
            "source_path": config.get("source_path"),
            "config_loaded": bool(config.get("loaded")),
            "has_required_minimum": bool(config.get("has_required_minimum")),
            "issues": list(config_issues),
            "sampled_merge_frame_positions": merge_positions,
            "samples_count": int(len(samples)),
            "bb_seat": None,
            "bb_seat_confidence": 0.0,
            "sb_seat": None,
            "sb_seat_confidence": 0.0,
            "street": None,
            "street_confidence": 0.0,
            "current_pot": None,
            "pot_confidence": 0.0,
            "pot_observations": [],
            "showdown_overlay_timeline": showdown_timeline,
            "bet_amount_by_seat": {},
            "bet_amount_confidence_by_seat": {},
            "active_seat_signals": {},
            "active_seat_confidence_by_seat": {},
            "cards_present_by_seat": {},
            "cards_present_confidence_by_seat": {},
            "action_highlight_seat": None,
            "action_highlight_confidence": 0.0,
            "by_merge_frame_pos": sampled_by_merge,
        }

        if not samples:
            if merge_positions:
                out["issues"].append("table_anchor_samples_missing_for_hand")
            hand["table_anchor_signals"] = out
            hand["pot_observations"] = []
            hand["visual_showdown_observations"] = showdown_timeline
            hand["visual_winner_evidence"] = [
                row for row in showdown_timeline if bool(row.get("winner_marker"))
            ]
            hand["visual_split_evidence"] = [
                row for row in showdown_timeline if bool(row.get("split_marker"))
            ]
            return

        def _resolve_vote(counter: Dict[Any, int], *, label: str) -> Tuple[Optional[Any], float]:
            if not counter:
                return None, 0.0
            ordered = sorted(counter.items(), key=lambda row: int(row[1]), reverse=True)
            top_value, top_count = ordered[0]
            total = int(sum(counter.values()))
            if len(ordered) >= 2 and int(ordered[1][1]) == int(top_count):
                out["issues"].append(f"conflicting_{label}_anchors")
            confidence = float(top_count) / float(max(1, total))
            return top_value, float(round(confidence, 4))

        bb_votes: Dict[int, int] = {}
        sb_votes: Dict[int, int] = {}
        street_votes: Dict[str, int] = {}
        action_votes: Dict[int, int] = {}
        pot_values: List[int] = []
        pot_conf_values: List[float] = []
        bet_votes: Dict[int, Dict[int, int]] = defaultdict(dict)
        bet_total: Dict[int, int] = defaultdict(int)
        active_votes: Dict[int, int] = defaultdict(int)
        cards_true_votes: Dict[int, int] = defaultdict(int)
        cards_total_votes: Dict[int, int] = defaultdict(int)

        for row in samples:
            bb_seat = _safe_int(row.get("bb_seat"))
            bb_conf = _safe_float(row.get("bb_confidence"))
            if bb_seat is not None and (bb_conf is None or bb_conf >= 0.5):
                bb_votes[int(bb_seat)] = int(bb_votes.get(int(bb_seat), 0) + 1)

            sb_seat = _safe_int(row.get("sb_seat"))
            sb_conf = _safe_float(row.get("sb_confidence"))
            if sb_seat is not None and (sb_conf is None or sb_conf >= 0.5):
                sb_votes[int(sb_seat)] = int(sb_votes.get(int(sb_seat), 0) + 1)

            street = str(row.get("street") or "").strip().lower()
            street_conf = _safe_float(row.get("street_confidence"))
            if street and (street_conf is None or street_conf >= 0.45):
                street_votes[street] = int(street_votes.get(street, 0) + 1)

            action_seat = _safe_int(row.get("action_highlight_seat"))
            action_conf = _safe_float(row.get("action_highlight_confidence"))
            if action_seat is not None and (action_conf is None or action_conf >= 0.5):
                action_votes[int(action_seat)] = int(action_votes.get(int(action_seat), 0) + 1)

            pot = _safe_int(row.get("current_pot"))
            if pot is not None and pot > 0:
                pot_values.append(int(pot))
                pot_conf_values.append(float(_safe_float(row.get("pot_confidence")) or 0.5))

            bet_map = dict(row.get("bet_amount_by_seat") or {})
            for seat_no, amount in bet_map.items():
                seat_idx = _safe_int(seat_no)
                chips = _safe_int(amount)
                if seat_idx is None or chips is None or chips <= 0:
                    continue
                slot = bet_votes.setdefault(int(seat_idx), {})
                slot[int(chips)] = int(slot.get(int(chips), 0) + 1)
                bet_total[int(seat_idx)] = int(bet_total.get(int(seat_idx), 0) + 1)

            active_map = dict(row.get("active_seat_signals") or {})
            for seat_no, flag in active_map.items():
                seat_idx = _safe_int(seat_no)
                if seat_idx is None:
                    continue
                if bool(flag):
                    active_votes[int(seat_idx)] = int(active_votes.get(int(seat_idx), 0) + 1)

            cards_map = dict(row.get("cards_present_by_seat") or {})
            for seat_no, flag in cards_map.items():
                seat_idx = _safe_int(seat_no)
                if seat_idx is None:
                    continue
                cards_total_votes[int(seat_idx)] = int(cards_total_votes.get(int(seat_idx), 0) + 1)
                if bool(flag):
                    cards_true_votes[int(seat_idx)] = int(cards_true_votes.get(int(seat_idx), 0) + 1)

            for issue in list(row.get("issues") or []):
                issue_text = str(issue or "").strip()
                if issue_text and issue_text not in out["issues"]:
                    out["issues"].append(issue_text)

        bb_resolved, bb_confidence = _resolve_vote(bb_votes, label="bb_seat")
        sb_resolved, sb_confidence = _resolve_vote(sb_votes, label="sb_seat")
        street_resolved, street_confidence = _resolve_vote(street_votes, label="street")
        action_resolved, action_confidence = _resolve_vote(action_votes, label="action_highlight")

        if bb_resolved is not None:
            out["bb_seat"] = int(bb_resolved)
            out["bb_seat_confidence"] = float(bb_confidence)
        if sb_resolved is not None:
            out["sb_seat"] = int(sb_resolved)
            out["sb_seat_confidence"] = float(sb_confidence)
        if street_resolved is not None:
            out["street"] = str(street_resolved)
            out["street_confidence"] = float(street_confidence)
        if action_resolved is not None:
            out["action_highlight_seat"] = int(action_resolved)
            out["action_highlight_confidence"] = float(action_confidence)

        if pot_values:
            out["current_pot"] = int(pot_values[-1])
            out["pot_confidence"] = float(round(sum(pot_conf_values) / float(len(pot_conf_values)), 4))

        for row in pot_samples:
            top_chips = _safe_int(row.get("pot_top_observed_chips"))
            center_chips = _safe_int(row.get("pot_center_observed_chips"))
            if top_chips is None and center_chips is None:
                continue
            out["pot_observations"].append(
                {
                    "source_frame_index": _safe_int(row.get("source_frame_index")),
                    "merge_frame_pos": _safe_int(row.get("merge_frame_pos")),
                    "street": str(
                        row.get("pot_observation_street")
                        or row.get("street")
                        or "preflop"
                    ).lower(),
                    "betting_round_closed": True,
                    "pot_top_raw_text": str(row.get("pot_top_raw_text") or ""),
                    "pot_top_observed_chips": top_chips,
                    "pot_top_confidence": float(
                        _safe_float(row.get("pot_top_confidence")) or 0.0
                    ),
                    "pot_center_raw_text": str(row.get("pot_center_raw_text") or ""),
                    "pot_center_observed_chips": center_chips,
                    "pot_center_confidence": float(
                        _safe_float(row.get("pot_center_confidence")) or 0.0
                    ),
                    "central_roi_semantic_mode": str(
                        row.get("central_roi_semantic_mode") or "ANTE"
                    ),
                    "central_roi_ocr_performed": bool(
                        row.get("central_roi_ocr_performed")
                    ),
                    "unit": "chips",
                }
            )

        # Preserve observations in time order.  Multiple checkpoints on one
        # street (for example return then settlement) are intentionally kept.
        out["pot_observations"] = sorted(
            list(out.get("pot_observations") or []),
            key=lambda row: (
                int(_safe_int(row.get("source_frame_index")) or -1),
                int(_safe_int(row.get("merge_frame_pos")) or -1),
            ),
        )

        for seat_no, value_votes in bet_votes.items():
            if not value_votes:
                continue
            ordered = sorted(value_votes.items(), key=lambda row: int(row[1]), reverse=True)
            top_amount, top_count = ordered[0]
            total = int(bet_total.get(int(seat_no), 0) or sum(value_votes.values()) or 1)
            out["bet_amount_by_seat"][int(seat_no)] = int(top_amount)
            out["bet_amount_confidence_by_seat"][int(seat_no)] = float(round(float(top_count) / float(max(1, total)), 4))
            if len(ordered) >= 2 and int(ordered[1][1]) == int(top_count):
                out["issues"].append(f"conflicting_bet_amount_anchor:seat{int(seat_no)}")

        if out.get("bb_seat") is None and out.get("street") == "preflop":
            bet_candidates = [
                (int(seat_no), int(amount))
                for seat_no, amount in dict(out.get("bet_amount_by_seat") or {}).items()
                if _safe_int(seat_no) is not None and _safe_int(amount) is not None and int(amount) > 0
            ]
            bet_candidates.sort(key=lambda row: int(row[1]), reverse=True)
            if len(bet_candidates) >= 2 and int(bet_candidates[0][1]) > int(bet_candidates[1][1]):
                out["bb_seat"] = int(bet_candidates[0][0])
                out["bb_seat_confidence"] = max(float(out.get("bb_seat_confidence") or 0.0), 0.56)
                if "bb_seat_inferred_from_bet_amount" not in out["issues"]:
                    out["issues"].append("bb_seat_inferred_from_bet_amount")

        if out.get("sb_seat") is None and out.get("bb_seat") is not None:
            bb_anchor = int(out.get("bb_seat"))
            active_cycle = sorted(
                {
                    int(seat_no)
                    for seat_no, flag in dict(out.get("active_seat_signals") or {}).items()
                    if _safe_int(seat_no) is not None and bool(flag)
                }
            )
            if len(active_cycle) >= 2:
                if bb_anchor in active_cycle:
                    bb_idx = active_cycle.index(bb_anchor)
                    out["sb_seat"] = int(active_cycle[(bb_idx - 1) % len(active_cycle)])
                    out["sb_seat_confidence"] = max(float(out.get("sb_seat_confidence") or 0.0), 0.52)
                    if "sb_seat_inferred_from_bet_amount" not in out["issues"]:
                        out["issues"].append("sb_seat_inferred_from_bet_amount")

        sample_count = int(len(samples))
        for seat_no, true_count in sorted(active_votes.items()):
            ratio = float(true_count) / float(max(1, sample_count))
            out["active_seat_signals"][int(seat_no)] = bool(ratio >= 0.5)
            out["active_seat_confidence_by_seat"][int(seat_no)] = float(round(ratio, 4))

        for seat_no, total_count in sorted(cards_total_votes.items()):
            true_count = int(cards_true_votes.get(int(seat_no), 0))
            ratio = float(true_count) / float(max(1, total_count))
            out["cards_present_by_seat"][int(seat_no)] = bool(ratio >= 0.5)
            out["cards_present_confidence_by_seat"][int(seat_no)] = float(round(ratio, 4))

        if internal.get("bb_seat") is None and out.get("bb_seat") is not None and float(out.get("bb_seat_confidence") or 0.0) >= 0.55:
            internal["bb_seat"] = int(out["bb_seat"])
        if internal.get("sb_seat") is None and out.get("sb_seat") is not None and float(out.get("sb_seat_confidence") or 0.0) >= 0.55:
            internal["sb_seat"] = int(out["sb_seat"])

        seat_map = dict(internal.get("seat_map") or {})
        player_to_seat = dict(internal.get("player_to_seat") or {})
        active_players_from_anchors: List[str] = []
        for seat_no, flag in sorted(dict(out.get("active_seat_signals") or {}).items()):
            if not bool(flag):
                continue
            player = seat_map.get(int(seat_no))
            if str(player or "").strip():
                active_players_from_anchors.append(str(player))
        if len(active_players_from_anchors) >= 2:
            dedup_players = sorted(set(active_players_from_anchors), key=lambda name: int(player_to_seat.get(name, 99)))
            hand["active_players_at_hand_start"] = list(dedup_players)
            internal["active_players"] = set(dedup_players)

        hand["table_anchor_signals"] = out
        hand["pot_observations"] = list(out.get("pot_observations") or [])
        hand["visual_showdown_observations"] = showdown_timeline
        hand["visual_winner_evidence"] = [
            row for row in showdown_timeline if bool(row.get("winner_marker"))
        ]
        hand["visual_split_evidence"] = [
            row for row in showdown_timeline if bool(row.get("split_marker"))
        ]

    def _infer_forced_bets(self, hand: Dict[str, Any]) -> None:
        self._resolve_blind_source_of_truth(hand)
        internal = hand["_internal"]
        seat_map = internal["seat_map"]
        player_to_seat = internal["player_to_seat"]
        table_anchor = dict(hand.get("table_anchor_signals") or {})
        active_players = [p for p in hand.get("active_players_at_hand_start", []) if p in player_to_seat]
        active_seats = sorted({player_to_seat[p] for p in active_players})
        if len(active_seats) < 2:
            return

        forced = hand["forced_bets"]
        sb_event = next((ev for ev in forced if ev.get("event_type") == "posts_small_blind" and ev.get("actor_seat") is not None), None)
        bb_event = next((ev for ev in forced if ev.get("event_type") == "posts_big_blind" and ev.get("actor_seat") is not None), None)
        sb_seat = int(sb_event["actor_seat"]) if sb_event and sb_event.get("actor_seat") is not None else internal.get("sb_seat")
        bb_seat = int(bb_event["actor_seat"]) if bb_event and bb_event.get("actor_seat") is not None else internal.get("bb_seat")
        if sb_seat is None and _safe_int(table_anchor.get("sb_seat")) is not None:
            sb_seat = int(_safe_int(table_anchor.get("sb_seat")) or 0)
            internal["sb_seat"] = int(sb_seat)
        if bb_seat is None and _safe_int(table_anchor.get("bb_seat")) is not None:
            bb_seat = int(_safe_int(table_anchor.get("bb_seat")) or 0)
            internal["bb_seat"] = int(bb_seat)

        table_bet_map = dict(table_anchor.get("bet_amount_by_seat") or {})
        if _safe_int(hand["blinds"].get("small_blind")) is None and sb_seat is not None:
            sb_anchor_amount = _safe_int(table_bet_map.get(int(sb_seat)))
            if sb_anchor_amount is not None and sb_anchor_amount > 0:
                hand["blinds"]["small_blind"] = int(sb_anchor_amount)
        if _safe_int(hand["blinds"].get("big_blind")) is None and bb_seat is not None:
            bb_anchor_amount = _safe_int(table_bet_map.get(int(bb_seat)))
            if bb_anchor_amount is not None and bb_anchor_amount > 0:
                hand["blinds"]["big_blind"] = int(bb_anchor_amount)

        if sb_seat is None and bb_seat is not None:
            inferred_sb = self._prev_seat(bb_seat, active_seats)
            if inferred_sb is not None:
                sb_amount = _safe_int(hand["blinds"].get("small_blind"))
                bb_amount = _safe_int(hand["blinds"].get("big_blind"))
                if sb_amount is None and bb_amount is not None:
                    sb_amount = max(1, int(bb_amount // 2))
                player = seat_map.get(inferred_sb)
                if player and sb_amount is not None:
                    inf = self._make_inferred_event(
                        hand=hand,
                        event_type="posts_small_blind",
                        actor=player,
                        seat_no=inferred_sb,
                        amount=sb_amount,
                        street="preflop",
                        reason="safe_blind_rotation_from_known_bb_and_active_seats",
                    )
                    forced.append(inf)
                    internal["sb_seat"] = inferred_sb
                    self._update_blind_level(hand, inf)
                    self._apply_stack_update(hand, inf)
                    internal["inferred_forced_bets_count"] += 1

        if bb_seat is None and sb_seat is not None:
            inferred_bb = self._next_seat(sb_seat, active_seats)
            if inferred_bb is not None:
                bb_amount = _safe_int(hand["blinds"].get("big_blind"))
                sb_amount = _safe_int(hand["blinds"].get("small_blind"))
                if bb_amount is None and sb_amount is not None:
                    bb_amount = int(sb_amount * 2)
                player = seat_map.get(inferred_bb)
                if player and bb_amount is not None:
                    inf = self._make_inferred_event(
                        hand=hand,
                        event_type="posts_big_blind",
                        actor=player,
                        seat_no=inferred_bb,
                        amount=bb_amount,
                        street="preflop",
                        reason="safe_blind_rotation_from_known_sb_and_active_seats",
                    )
                    forced.append(inf)
                    internal["bb_seat"] = inferred_bb
                    self._update_blind_level(hand, inf)
                    self._apply_stack_update(hand, inf)
                    internal["inferred_forced_bets_count"] += 1

        sb_amount_known = _safe_int(hand["blinds"].get("small_blind"))
        bb_amount_known = _safe_int(hand["blinds"].get("big_blind"))
        has_sb_event = any(ev.get("event_type") == "posts_small_blind" and _safe_int(ev.get("actor_seat")) is not None for ev in forced)
        has_bb_event = any(ev.get("event_type") == "posts_big_blind" and _safe_int(ev.get("actor_seat")) is not None for ev in forced)

        if not has_sb_event and sb_seat is not None and sb_amount_known is not None and sb_amount_known > 0:
            sb_player = seat_map.get(int(sb_seat))
            if sb_player and int(sb_seat) in active_seats:
                inf = self._make_inferred_event(
                    hand=hand,
                    event_type="posts_small_blind",
                    actor=sb_player,
                    seat_no=int(sb_seat),
                    amount=int(sb_amount_known),
                    street="preflop",
                    reason="missing_sb_event_filled_from_anchor_and_blind_level",
                )
                forced.append(inf)
                self._apply_stack_update(hand, inf)
                internal["inferred_forced_bets_count"] += 1

        if not has_bb_event and bb_seat is not None and bb_amount_known is not None and bb_amount_known > 0:
            bb_player = seat_map.get(int(bb_seat))
            if bb_player and int(bb_seat) in active_seats:
                inf = self._make_inferred_event(
                    hand=hand,
                    event_type="posts_big_blind",
                    actor=bb_player,
                    seat_no=int(bb_seat),
                    amount=int(bb_amount_known),
                    street="preflop",
                    reason="missing_bb_event_filled_from_anchor_and_blind_level",
                )
                forced.append(inf)
                self._apply_stack_update(hand, inf)
                internal["inferred_forced_bets_count"] += 1

        forced.sort(key=self._forced_bet_sort_key)

    def _reconcile_hand_start_stack_baseline(self, hand: Dict[str, Any]) -> None:
        """Bind current-epoch visual stacks without double-applying forced bets."""

        baseline = dict(hand.get("hand_start_stack_baseline") or {})
        if baseline.get("reconciled"):
            return
        seat_rows = {
            int(seat): dict(value)
            for seat, value in dict(baseline.get("seats") or {}).items()
            if isinstance(value, dict)
        }
        visual_rows = {
            seat: row
            for seat, row in seat_rows.items()
            if str(row.get("baseline_source") or "")
            == "current_epoch_hand_start_snapshot"
            and _safe_int(row.get("observed_visual_stack")) is not None
        }
        if not visual_rows:
            baseline["reconciled"] = True
            baseline["forced_bet_reflection_certificate"] = {
                "status": "NOT_APPLICABLE",
                "reason": "no_current_epoch_visual_stack_baseline",
            }
            hand["hand_start_stack_baseline"] = baseline
            return

        forced = [
            event
            for event in hand.get("forced_bets") or []
            if _safe_int(event.get("amount")) is not None
            and int(_safe_int(event.get("amount")) or 0) > 0
        ]
        attributed_ante = sum(
            int(_safe_int(event.get("amount")) or 0)
            for event in forced
            if str(event.get("event_type") or "") == "posts_ante"
        )
        displayed_ante = _safe_int(
            (hand.get("starting_stack_normalization") or {}).get(
                "displayed_ante_pool"
            )
        )
        unattributed_ante = max(0, int(displayed_ante or 0) - attributed_ante)
        expected_live_pot = sum(
            int(_safe_int(event.get("amount")) or 0) for event in forced
        ) + unattributed_ante

        start_frame = _safe_int(hand.get("authoritative_epoch_start_frame"))
        confirmation_frame = _safe_int(
            baseline.get("baseline_confirmation_frame")
        )
        certificate_row: Dict[str, Any] | None = None
        anchors = dict(
            (hand.get("table_anchor_signals") or {}).get("by_merge_frame_pos")
            or {}
        )
        for raw in anchors.values():
            if not isinstance(raw, dict):
                continue
            frame = _safe_int(raw.get("source_frame_index"))
            if frame is None:
                continue
            if start_frame is not None and frame < start_frame:
                continue
            if confirmation_frame is not None and frame > confirmation_frame:
                continue
            observed = _safe_int(raw.get("pot_top_observed_chips"))
            if (
                expected_live_pot > 0
                and observed == expected_live_pot
                and str(raw.get("pot_top_status") or "").upper() == "VISIBLE"
            ):
                certificate_row = dict(raw)
                break

        confirmation_merge_candidates = [
            int(merge_pos)
            for merge_pos, raw in anchors.items()
            if isinstance(raw, dict)
            and _safe_int(merge_pos) is not None
            and _safe_int(raw.get("source_frame_index")) is not None
            and (
                confirmation_frame is None
                or int(_safe_int(raw.get("source_frame_index")) or 0)
                >= confirmation_frame
            )
        ]
        baseline_confirmation_merge_pos = (
            min(confirmation_merge_candidates)
            if confirmation_merge_candidates
            else None
        )

        certified = certificate_row is not None
        blind_by_actor: Dict[str, int] = defaultdict(int)
        if certified:
            for event in forced:
                if str(event.get("event_type") or "") not in {
                    "posts_small_blind",
                    "posts_big_blind",
                }:
                    continue
                actor = str(event.get("actor") or "").strip()
                amount = _safe_int(event.get("amount"))
                if actor and amount is not None:
                    blind_by_actor[actor] += int(amount)

        starts = dict(hand.get("starting_stacks") or {})
        internal = hand.get("_internal") or {}
        ledger = internal.get("stack_ledger") or {}
        seat_map = {
            int(seat): str(player)
            for seat, player in dict(hand.get("seat_map") or {}).items()
            if str(player or "").strip()
        }
        for seat, row in visual_rows.items():
            player = seat_map.get(int(seat))
            reflected = int(blind_by_actor.get(str(player), 0)) if player else 0
            carry_value = _safe_int(row.get("previous_hand_carry_value"))
            if (
                not certified
                and not bool(row.get("stack_changed_production"))
                and bool(row.get("previous_hand_carry_identity_stable"))
                and carry_value is not None
                and player
                and player in starts
            ):
                prior_seed = int(starts[player])
                starts[player] = int(carry_value)
                if player in ledger and _safe_int(ledger.get(player)) is not None:
                    ledger[player] = int(ledger[player]) + int(carry_value) - prior_seed
                row["candidate_baseline_source"] = row.get("baseline_source")
                row["baseline_source"] = "previous_hand_final_stack"
                row["baseline_source_epoch"] = row.get(
                    "previous_hand_carry_epoch"
                )
                row["carry_from_previous_hand"] = True
            if certified and player and reflected > 0 and player in starts:
                starts[player] = int(starts[player]) + reflected
                if player in ledger and _safe_int(ledger.get(player)) is not None:
                    ledger[player] = int(ledger[player]) + reflected
            row["forced_bets_already_reflected"] = bool(certified)
            row["forced_bet_amount_reflected"] = reflected
            row["post_forced_bet_stack"] = _safe_int(
                row.get("observed_visual_stack")
            )
            row["baseline_value"] = _safe_int(starts.get(player)) if player else None
            row["math_seed"] = row.get("baseline_value")
            row["observation_semantics"] = (
                "post_unattributed_ante_pre_attributed_forced_bets_math_seed"
                if certified
                else "current_epoch_visual_stack_forced_bet_state_unresolved"
            )
            seat_rows[int(seat)] = row

        hand["starting_stacks"] = starts
        internal["stack_ledger"] = ledger
        baseline.update(
            {
                "reconciled": True,
                "seats": seat_rows,
                "forced_bets_already_reflected": bool(certified),
                "baseline_confirmation_merge_pos": baseline_confirmation_merge_pos,
                "observation_semantics": (
                    "post_forced_bet_visual_to_pre_attributed_forced_bet_math_seed"
                    if certified
                    else "current_epoch_visual_stack_forced_bet_state_unresolved"
                ),
                "forced_bet_reflection_certificate": {
                    "status": "SUPPORTED" if certified else "UNRESOLVED",
                    "reason": (
                        "visible_live_pot_equals_attributed_forced_bets_plus_unattributed_ante"
                        if certified
                        else "no_exact_visible_forced_bet_live_pot"
                    ),
                    "source_frame_index": (
                        _safe_int(certificate_row.get("source_frame_index"))
                        if certificate_row is not None
                        else None
                    ),
                    "expected_live_pot": expected_live_pot,
                    "observed_live_pot": (
                        _safe_int(certificate_row.get("pot_top_observed_chips"))
                        if certificate_row is not None
                        else None
                    ),
                    "attributed_ante": attributed_ante,
                    "unattributed_ante": unattributed_ante,
                    "attributed_blinds": sum(blind_by_actor.values()),
                },
            }
        )
        hand["hand_start_stack_baseline"] = baseline

    def _resolve_blind_source_of_truth(self, hand: Dict[str, Any]) -> None:
        forced = list(hand.get("forced_bets") or [])
        blind_events = [
            event for event in forced
            if str(event.get("event_type") or "") in {"posts_small_blind", "posts_big_blind"}
        ]
        nearby = [
            *[str(value) for value in dict(hand.get("seat_map") or {}).values()],
        ]
        observations: List[BlindObservation] = []
        for event in blind_events:
            event_type = str(event.get("event_type") or "")
            source = dict(event.get("source") or {})
            raw_line = str(source.get("raw_line") or "")
            confidence = float(event.get("parse_confidence") or 0.0)
            amount = _safe_int(event.get("amount"))
            independent = bool(
                amount is not None
                and str(amount) in raw_line
                and "contextual" not in str(event.get("pattern_name") or "")
            )
            observations.append(BlindObservation(
                kind="small_blind" if event_type == "posts_small_blind" else "big_blind",
                value=amount,
                confidence=confidence,
                trusted=bool(confidence >= 0.80 and independent and event.get("actor")),
                source="chat.chat_log",
                raw_text=raw_line,
                actor=str(event.get("actor") or event.get("actor_raw") or "") or None,
                source_frame_index=_safe_int(source.get("source_frame_index")),
                source_roi="chat.chat_log",
                independent_evidence=independent,
                nearby_text=tuple(nearby),
                metadata={"event_index": source.get("event_index")},
            ))
        if not observations:
            return
        result = resolve_forced_blinds(observations)
        defensive = [
            dict(event.get("blind_defensive_evidence") or {})
            for event in blind_events
            if event.get("blind_defensive_evidence")
        ]
        # Preserve the historical split-line failure candidate even when a
        # later parser pass has already recovered the real amount.  This is
        # diagnostic evidence only; it can never create a blind value.
        seat_map = dict(hand.get("seat_map") or {})
        for event in blind_events:
            source = dict(event.get("source") or {})
            raw_line = str(source.get("raw_line") or "")
            accepted_amount = _safe_int(event.get("amount"))
            for seat_no, nickname in seat_map.items():
                nickname = str(nickname or "")
                if not nickname or nickname not in raw_line:
                    continue
                suffix = re.search(r"(\d{4,})$", nickname)
                if not suffix:
                    continue
                candidate = int(suffix.group(1))
                if candidate == accepted_amount or is_valid_blind_value(candidate):
                    continue
                matches = contamination_matches(candidate, [nickname])
                defensive.append({
                    "raw_candidate": candidate,
                    "candidate_source": "split_left_contextual_tail",
                    "candidate_confidence": 0.78,
                    "state": "rejected",
                    "reason": "cross_roi_contamination_suspected",
                    "contamination_match": matches[0] if matches else None,
                    "accepted_amount": accepted_amount,
                    "accepted_source": "reconstructed_full_chat_line",
                    "source_frame_index": _safe_int(source.get("source_frame_index")),
                    "source_roi": "chat.chat_log",
                    "actor": nickname,
                    "actor_seat": _safe_int(seat_no),
                    "api_calls": 0,
                })
        if defensive:
            result["parser_rejected_candidates"] = defensive
        resolved_values = {
            "posts_small_blind": _safe_int(result.get("small_blind")),
            "posts_big_blind": _safe_int(result.get("big_blind")),
        }
        for event in blind_events:
            event_type = str(event.get("event_type") or "")
            resolved = resolved_values.get(event_type)
            observed = _safe_int(event.get("amount"))
            if resolved is None or observed == resolved:
                continue
            rejected_rows = [
                row for row in result.get("rejected") or []
                if row.get("kind") == ("small_blind" if event_type == "posts_small_blind" else "big_blind")
                and _safe_int(row.get("value")) == observed
            ]
            if not rejected_rows:
                continue
            event["rejected_amount"] = observed
            event["amount"] = int(resolved)
            event["inferred"] = True
            event["inferred_reason"] = str(result.get("source") or "structural_blind_resolution")
            event["blind_resolution_state"] = "structurally_inferred"
        if result.get("small_blind") is not None:
            hand["blinds"]["small_blind"] = int(result["small_blind"])
        if result.get("big_blind") is not None:
            hand["blinds"]["big_blind"] = int(result["big_blind"])
        if defensive or result.get("state") != "observed":
            hand["blind_resolution"] = result

    def _forced_bet_sort_key(self, event: Dict[str, Any]) -> Tuple[int, int, int]:
        et = str(event.get("event_type") or "")
        et_order = {"posts_ante": 0, "posts_small_blind": 1, "posts_big_blind": 2}.get(et, 9)
        src = dict(event.get("source") or {})
        event_idx = int(src.get("event_index", 0) or 0)
        seat = _safe_int(event.get("actor_seat")) or 99
        return (et_order, event_idx, seat)

    def _infer_preflop_actions(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        seat_map = internal["seat_map"]
        player_to_seat = internal["player_to_seat"]
        active_players = [p for p in hand.get("active_players_at_hand_start", []) if p in player_to_seat]
        active_seats = sorted({player_to_seat[p] for p in active_players})

        confirmed_events = [ev for ev in hand["preflop_events"] if not bool(ev.get("inferred"))]
        confirmed_active = [ev for ev in confirmed_events if str(ev.get("event_type") or "") in PREFLOP_ACTIVE_ACTION_TYPES]
        table_anchor = dict(hand.get("table_anchor_signals") or {})
        anchor_by_merge = dict(table_anchor.get("by_merge_frame_pos") or {})

        for ev in confirmed_active:
            if ev.get("actor_seat") is not None:
                continue
            src = dict(ev.get("source") or {})
            merge_pos = _safe_int(src.get("merge_frame_pos"))
            if merge_pos is None:
                continue
            anchor_row = anchor_by_merge.get(int(merge_pos))
            if not isinstance(anchor_row, dict):
                continue
            action_seat = _safe_int(anchor_row.get("action_highlight_seat"))
            action_conf = _safe_float(anchor_row.get("action_highlight_confidence"))
            if action_seat is None or action_conf is None or float(action_conf) < 0.6:
                continue
            if int(action_seat) not in active_seats:
                continue
            inferred_actor = seat_map.get(int(action_seat))
            if not str(inferred_actor or "").strip():
                continue
            ev["actor_seat"] = int(action_seat)
            if not str(ev.get("actor") or "").strip():
                ev["actor"] = str(inferred_actor)
            ev["actor_resolved"] = True
            ev["unresolved_actor"] = False
            ev["actor_resolution_mode"] = "filled_by_table_anchor"
            ev["inferred_actor_from_table_anchor"] = True

        if internal.get("bb_seat") is not None:
            self._fill_missing_preflop_actor_seats_from_order(
                events=confirmed_active,
                active_seats=active_seats,
                seat_map=seat_map,
                bb_seat=int(internal["bb_seat"]),
            )

        call_count = sum(1 for ev in confirmed_active if str(ev.get("event_type") or "") == "calls")
        raise_positions = [i for i, ev in enumerate(confirmed_active) if str(ev.get("event_type") or "") == "raises_to"]
        first_raise_pos = raise_positions[0] if raise_positions else None
        call_before_raise = bool(first_raise_pos is not None and any(i < first_raise_pos and str(ev.get("event_type")) == "calls" for i, ev in enumerate(confirmed_active)))

        disabled_reasons: List[str] = []
        if len(active_seats) < 2:
            disabled_reasons.append("insufficient_active_seats")
        if internal.get("bb_seat") is None:
            disabled_reasons.append("bb_seat_unknown")
        unresolved_with_missing_seat = any(bool(ev.get("unresolved_actor")) and ev.get("actor_seat") is None for ev in confirmed_active)
        if unresolved_with_missing_seat:
            disabled_reasons.append("preflop_unresolved_actor_lines")
        if internal.get("preflop_state_change_count", 0) > 0:
            disabled_reasons.append("preflop_player_state_noise")
        if not confirmed_active:
            disabled_reasons.append("no_confirmed_preflop_actions")
        if any(ev.get("actor_seat") is None for ev in confirmed_active):
            disabled_reasons.append("preflop_actor_seat_missing")

        inference_info = {
            "enabled": False,
            "disabled_reasons": disabled_reasons,
            "inferred_folds": 0,
            "inferred_bb_checks": 0,
            "scenario_flags": {
                "limp": bool(call_count > 0 and (first_raise_pos is None or first_raise_pos > 0)),
                "multiple_callers": bool(call_count >= 2),
                "raise_after_limpers": bool(call_before_raise),
                "player_state_noise": bool(internal.get("preflop_state_change_count", 0) > 0),
                "unresolved_actor_lines": bool(internal.get("preflop_unresolved_actor_count", 0) > 0),
            },
        }

        if disabled_reasons:
            hand["preflop_inference"] = inference_info
            return

        bb_seat = int(internal["bb_seat"])
        pointer = self._next_seat(bb_seat, active_seats)
        if pointer is None:
            inference_info["disabled_reasons"] = ["bb_rotation_cannot_start"]
            hand["preflop_inference"] = inference_info
            return

        folded = set(str(p) for p in internal.get("folded_players", set()))
        all_in = set(str(p) for p in internal.get("all_in_players", set()))
        reconstructed: List[Dict[str, Any]] = []

        for event in hand["preflop_events"]:
            et = str(event.get("event_type") or "")
            if et not in PREFLOP_ACTIVE_ACTION_TYPES:
                reconstructed.append(event)
                continue
            actor = str(event.get("actor") or "")
            actor_seat = _safe_int(event.get("actor_seat"))
            if actor_seat is None:
                reconstructed.append(event)
                continue

            loops = 0
            while pointer is not None and pointer != actor_seat and loops <= len(active_seats):
                skipped_player = seat_map.get(pointer)
                if skipped_player and skipped_player not in folded and skipped_player not in all_in:
                    inferred_fold = self._make_inferred_event(
                        hand=hand,
                        event_type="folds",
                        actor=skipped_player,
                        seat_no=pointer,
                        amount=None,
                        street="preflop",
                        reason="missing_preflop_fold_between_confirmed_active_actions",
                    )
                    reconstructed.append(inferred_fold)
                    folded.add(skipped_player)
                    internal["inferred_fold_count"] += 1
                    inference_info["inferred_folds"] = int(inference_info["inferred_folds"]) + 1
                pointer = self._next_seat(pointer, active_seats)
                loops += 1

            reconstructed.append(event)
            if et == "folds" and actor:
                folded.add(actor)
            if et == "is_all_in" and actor:
                all_in.add(actor)
            pointer = self._next_seat(actor_seat, active_seats)

        has_raise = any(str(ev.get("event_type") or "") == "raises_to" for ev in confirmed_active)
        has_flop = bool(hand.get("flop_marker"))
        bb_player = seat_map.get(bb_seat)
        bb_has_explicit_preflop_action = any(str(ev.get("actor") or "") == str(bb_player) for ev in reconstructed if str(ev.get("event_type") or "") in PREFLOP_ACTIVE_ACTION_TYPES)
        if has_flop and (not has_raise) and bb_player and (not bb_has_explicit_preflop_action) and bb_player not in folded:
            inferred_check = self._make_inferred_event(
                hand=hand,
                event_type="checks",
                actor=bb_player,
                seat_no=bb_seat,
                amount=None,
                street="preflop",
                reason="bb_option_check_when_no_raise_and_flop_marker_confirmed",
            )
            reconstructed.append(inferred_check)
            internal["inferred_bb_check_count"] += 1
            inference_info["inferred_bb_checks"] = int(inference_info["inferred_bb_checks"]) + 1

        hand["preflop_events"] = reconstructed
        inference_info["enabled"] = True
        inference_info["disabled_reasons"] = []
        hand["preflop_inference"] = inference_info

    def _apply_preflop_legality(self, hand: Dict[str, Any]) -> None:
        accepted, report = self._preflop_legality_validator.validate(
            hand.get("preflop_events") or [],
            forced_bets=hand.get("forced_bets") or [],
        )
        hand["preflop_events"] = accepted
        hand["preflop_legality"] = report
        if report.get("has_conflicts"):
            hand["confidence_flags"]["unresolved_hand_transition"] = True
        internal = hand["_internal"]
        internal["folded_players"] = {
            str(event.get("actor"))
            for event in accepted
            if event.get("event_type") == "folds" and str(event.get("actor") or "")
        }
        internal["all_in_players"] = {
            str(event.get("actor"))
            for event in accepted
            if event.get("event_type") == "is_all_in" and str(event.get("actor") or "")
        }
        self._rebuild_stack_ledger(hand)

    def _rebuild_stack_ledger(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        internal["stack_ledger"] = dict(hand.get("starting_stacks") or {})
        internal["street_commitment"] = {
            "preflop": {}, "flop": {}, "turn": {}, "river": {}
        }
        internal["stack_ledger_actions"] = []
        internal["stack_updates_count"] = 0
        internal["stack_uncertainty_count"] = 0
        ordered = [
            *(hand.get("forced_bets") or []),
            *(hand.get("preflop_events") or []),
            *(hand.get("flop_events") or []),
            *(hand.get("turn_events") or []),
            *(hand.get("river_events") or []),
            *(hand.get("uncalled_bet_returned_events") or []),
            *(hand.get("winner_events") or []),
        ]
        for event in ordered:
            event["stack_before_action"] = None
            event["stack_after_action"] = None
            event["stack_update_uncertain"] = False
            self._apply_stack_update(hand, event)

    def _fill_missing_preflop_actor_seats_from_order(
        self,
        *,
        events: List[Dict[str, Any]],
        active_seats: List[int],
        seat_map: Dict[int, str],
        bb_seat: int,
    ) -> int:
        if len(active_seats) < 2:
            return 0
        pointer = self._next_seat(int(bb_seat), active_seats)
        if pointer is None:
            return 0

        filled = 0
        folded_players: set[str] = set()
        all_in_players: set[str] = set()
        for event in list(events or []):
            event_type = str(event.get("event_type") or "")
            actor_seat = _safe_int(event.get("actor_seat"))
            actor_name = str(event.get("actor") or "")
            exclusion_status = str(event.get("actor_exclusion_status") or "").strip().lower()
            actor_resolution_mode = str(event.get("actor_resolution_mode") or "").strip().lower()
            order_fill_blocked = bool(
                bool(event.get("unresolved_actor"))
                or exclusion_status in {"unresolved_ambiguous", "unresolved_no_candidate"}
                or actor_resolution_mode == "unresolved"
            )

            if actor_seat is None and pointer is not None and not order_fill_blocked:
                candidate_seat = int(pointer)
                candidate_player = str(seat_map.get(candidate_seat) or "")
                if candidate_player and (not actor_name or actor_name == candidate_player):
                    event["actor_seat"] = candidate_seat
                    if not actor_name:
                        event["actor"] = candidate_player
                    event["actor_resolved"] = True
                    event["unresolved_actor"] = False
                    event["actor_resolution_mode"] = "filled_by_actor_order"
                    event["inferred_actor_from_order_anchor"] = True
                    actor_seat = candidate_seat
                    filled += 1

            if actor_seat is None:
                continue

            loops = 0
            while pointer is not None and int(pointer) != int(actor_seat) and loops <= len(active_seats):
                skip_player = str(seat_map.get(int(pointer)) or "")
                if skip_player:
                    folded_players.add(skip_player)
                pointer = self._next_seat(int(pointer), active_seats)
                loops += 1

            if event_type == "folds":
                player = str(seat_map.get(int(actor_seat)) or "")
                if player:
                    folded_players.add(player)
            elif event_type == "is_all_in":
                player = str(seat_map.get(int(actor_seat)) or "")
                if player:
                    all_in_players.add(player)

            pointer = self._next_seat(int(actor_seat), active_seats)
            loops = 0
            while pointer is not None and loops <= len(active_seats):
                pointer_player = str(seat_map.get(int(pointer)) or "")
                if not pointer_player:
                    break
                if pointer_player not in folded_players and pointer_player not in all_in_players:
                    break
                pointer = self._next_seat(int(pointer), active_seats)
                loops += 1

        return int(filled)

    def _preflop_order_basis_state(self, hand: Dict[str, Any]) -> Dict[str, Any]:
        preflop_info = dict(hand.get("preflop_inference") or {})
        order_status = dict(preflop_info.get("order_basis_status") or {})
        basis_level = str(
            order_status.get("basis_tier")
            or order_status.get("order_basis_level")
            or ""
        ).strip()
        if basis_level not in {
            ORDER_BASIS_LEVEL_CONFIRMED,
            ORDER_BASIS_LEVEL_USABLE_DERIVED,
            ORDER_BASIS_LEVEL_WEAK,
            ORDER_BASIS_LEVEL_UNUSABLE,
        }:
            if "usable" in order_status:
                basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED if bool(order_status.get("usable")) else ORDER_BASIS_LEVEL_UNUSABLE
            else:
                basis_level = ""
        disabled_reasons = {
            str(value)
            for value in list(preflop_info.get("disabled_reasons") or [])
            if str(value).strip()
        }
        if not basis_level:
            if {"bb_seat_unknown", "sb_seat_unknown", "insufficient_active_seats"}.intersection(disabled_reasons):
                basis_level = ORDER_BASIS_LEVEL_UNUSABLE
            elif "preflop_actor_seat_missing" in disabled_reasons:
                basis_level = ORDER_BASIS_LEVEL_WEAK
            elif disabled_reasons:
                basis_level = ORDER_BASIS_LEVEL_USABLE_DERIVED
            else:
                basis_level = ORDER_BASIS_LEVEL_CONFIRMED

        if bool(order_status.get("weak_order_state")) and basis_level == ORDER_BASIS_LEVEL_UNUSABLE:
            basis_level = ORDER_BASIS_LEVEL_WEAK
        if bool(order_status.get("missing_order_state")):
            basis_level = ORDER_BASIS_LEVEL_UNUSABLE

        usable: Optional[bool]
        if "usable" in order_status:
            usable = bool(order_status.get("usable"))
        elif not disabled_reasons:
            usable = None
        else:
            usable = not any(reason in UNKNOWN_ORDER_BASIS_BLOCKERS for reason in disabled_reasons)

        derived_usable = bool(basis_level in ORDER_BASIS_USABLE_LEVELS)
        if usable is None:
            usable = bool(derived_usable)
        elif usable and not derived_usable:
            usable = False

        return {
            "basis_level": str(basis_level or ORDER_BASIS_LEVEL_UNUSABLE),
            "usable": bool(usable),
            "true_unusable_context": bool(str(basis_level) == ORDER_BASIS_LEVEL_UNUSABLE),
            "weak_order_state": bool(str(basis_level) == ORDER_BASIS_LEVEL_WEAK),
            "missing_order_state": bool(str(basis_level) == ORDER_BASIS_LEVEL_UNUSABLE),
            "disabled_reasons": sorted(disabled_reasons),
        }

    def _preflop_order_basis_is_usable(self, hand: Dict[str, Any]) -> Optional[bool]:
        state = self._preflop_order_basis_state(hand)
        return bool(state.get("usable"))

    def _derive_unknown_actor_reason_metadata(
        self,
        *,
        hand: Dict[str, Any],
        event: Dict[str, Any],
        exclusion_status: str,
        exclusion_candidates: List[str],
    ) -> Dict[str, Any]:
        status = str(exclusion_status or "").strip().lower()
        candidates = [str(value) for value in list(exclusion_candidates or []) if str(value).strip()]
        resolution_class = "unclassified"
        if status == "unresolved_no_candidate":
            resolution_class = "no_candidate"
        elif status == "unresolved_ambiguous":
            resolution_class = "multiple_candidates"
        elif status.startswith("unresolved") and len(candidates) == 1:
            resolution_class = "single_candidate_unresolved"

        actor_raw = str(event.get("actor_raw") or "").strip()
        parse_confidence = _safe_float(event.get("parse_confidence"))
        weak_ocr_identity = bool(
            actor_raw
            and not _looks_like_non_player_actor(actor_raw)
            and parse_confidence > 0.0
            and parse_confidence <= 0.35
        )
        preflop_order_basis_state = self._preflop_order_basis_state(hand)
        preflop_order_basis = bool(preflop_order_basis_state.get("usable"))
        preflop_basis_level = str(preflop_order_basis_state.get("basis_level") or ORDER_BASIS_LEVEL_UNUSABLE)
        true_unusable_context = bool(preflop_order_basis_state.get("true_unusable_context"))
        bridge_conflicts = bool(
            (_safe_int(hand.get("inference_bridge_conflict_count")) or 0) > 0
            or bool(list(hand.get("inference_bridge_conflict_reason_codes") or []))
        )
        street = str(event.get("street") or "").strip().lower()

        reason_code = "unknown_unresolved_generic"
        if bridge_conflicts and true_unusable_context:
            reason_code = "unknown_unresolved_contaminated_basis"
        elif true_unusable_context and street == "preflop":
            reason_code = "unknown_unresolved_missing_order_state"
        elif preflop_basis_level == ORDER_BASIS_LEVEL_WEAK and street == "preflop":
            reason_code = "unknown_unresolved_weak_order_basis"
        elif weak_ocr_identity:
            reason_code = "unknown_unresolved_ocr_weak_identity_only"
        elif resolution_class == "no_candidate":
            reason_code = "unknown_unresolved_no_candidate"
        elif resolution_class == "multiple_candidates":
            reason_code = "unknown_unresolved_multiple_candidates"
        elif resolution_class == "single_candidate_unresolved":
            reason_code = "unknown_unresolved_single_candidate_excludable"

        return {
            "resolution_class": resolution_class,
            "reason_code": reason_code,
            "basis_order_usable": preflop_order_basis,
            "basis_order_level": preflop_basis_level,
            "basis_order_true_unusable_context": bool(true_unusable_context),
            "bridge_conflicted": bridge_conflicts,
            "weak_ocr_identity": weak_ocr_identity,
        }

    def _mark_unresolved(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        unresolved_items = hand["unresolved_items"]
        seen: set[int] = set()
        collections = [
            internal.get("all_events", []),
            hand.get("forced_bets", []),
            hand.get("preflop_events", []),
            hand.get("flop_events", []),
            hand.get("turn_events", []),
            hand.get("river_events", []),
            hand.get("showdown_events", []),
            hand.get("winner_events", []),
            hand.get("uncalled_bet_returned_events", []),
        ]
        for collection in collections:
            for event in collection:
                marker = id(event)
                if marker in seen:
                    continue
                seen.add(marker)
                if event.get("unresolved_actor"):
                    internal["unresolved_actor_count"] += 1
                    exclusion_status = str(event.get("actor_exclusion_status") or "").strip().lower()
                    exclusion_candidates = list(event.get("actor_exclusion_candidates") or [])
                    unknown_meta = self._derive_unknown_actor_reason_metadata(
                        hand=hand,
                        event=event,
                        exclusion_status=exclusion_status,
                        exclusion_candidates=exclusion_candidates,
                    )
                    unresolved_kind = "unresolved_actor"
                    if exclusion_status == "unresolved_ambiguous":
                        unresolved_kind = "unresolved_actor_ambiguous"
                    elif exclusion_status == "unresolved_no_candidate":
                        unresolved_kind = "unresolved_actor_no_candidate"
                    unresolved_items.append(
                        {
                            "kind": unresolved_kind,
                            "event_type": event.get("event_type"),
                            "street": event.get("street"),
                            "actor_raw": event.get("actor_raw"),
                            "exclusion_status": exclusion_status or None,
                            "exclusion_candidates": exclusion_candidates,
                            "unknown_actor_resolution_class": str(unknown_meta.get("resolution_class") or "") or None,
                            "unknown_actor_reason_code": str(unknown_meta.get("reason_code") or "") or None,
                            "unknown_actor_basis_order_usable": unknown_meta.get("basis_order_usable"),
                            "unknown_actor_basis_order_level": str(unknown_meta.get("basis_order_level") or "") or None,
                            "unknown_actor_basis_order_true_unusable_context": bool(
                                unknown_meta.get("basis_order_true_unusable_context")
                            ),
                            "unknown_actor_bridge_conflicted": bool(unknown_meta.get("bridge_conflicted")),
                            "unknown_actor_weak_ocr_identity": bool(unknown_meta.get("weak_ocr_identity")),
                            "event_index": (event.get("source") or {}).get("event_index"),
                            "raw_line": (event.get("source") or {}).get("raw_line"),
                        }
                    )
                if event.get("event_type") in AMOUNT_REQUIRED_EVENT_TYPES and event.get("amount") is None:
                    internal["unresolved_amount_count"] += 1
                    unresolved_items.append(
                        {
                            "kind": "unresolved_amount",
                            "event_type": event.get("event_type"),
                            "street": event.get("street"),
                            "actor": event.get("actor") or event.get("actor_raw"),
                            "event_index": (event.get("source") or {}).get("event_index"),
                        }
                    )
                if event.get("inferred"):
                    internal["inferred_event_count"] += 1

        if hand["lifecycle"].get("closed_by") == "end_of_stream" and not hand["winner_events"] and not hand["showdown_events"]:
            hand["confidence_flags"]["unresolved_hand_transition"] = True

        transition_issues = list((hand.get("transition_validation") or {}).get("issues") or [])
        if any(str(row.get("severity") or "").lower() == "impossible" for row in transition_issues):
            hand["confidence_flags"]["unresolved_hand_transition"] = True

    def _build_hh_order(self, hand: Dict[str, Any]) -> None:
        timeline: List[Dict[str, Any]] = []
        timeline.append(
            {
                "section": "hand_header",
                "hand_id": hand.get("hand_id"),
                "room": (hand.get("source") or {}).get("room"),
                "table": (hand.get("source") or {}).get("table"),
                "timestamp": (hand.get("source") or {}).get("timestamp"),
                "blinds": dict(hand.get("blinds") or {}),
                "ante": hand.get("ante"),
                "level": hand.get("level"),
            }
        )

        for seat_no in sorted((hand.get("seat_map") or {}).keys()):
            player = (hand.get("seat_map") or {}).get(seat_no)
            stack = (hand.get("starting_stacks") or {}).get(player)
            timeline.append(
                {
                    "section": "seat",
                    "seat_no": int(seat_no),
                    "player": player,
                    "starting_stack": stack,
                }
            )

        for ev in hand.get("forced_bets", []):
            timeline.append({"section": "forced_bet", "event": ev})

        for ev in hand.get("preflop_events", []):
            timeline.append({"section": "preflop_action", "event": ev})

        if hand.get("flop_marker"):
            timeline.append({"section": "marker", "event": hand.get("flop_marker")})
        for ev in hand.get("flop_events", []):
            timeline.append({"section": "flop_action", "event": ev})

        if hand.get("turn_marker"):
            timeline.append({"section": "marker", "event": hand.get("turn_marker")})
        for ev in hand.get("turn_events", []):
            timeline.append({"section": "turn_action", "event": ev})

        if hand.get("river_marker"):
            timeline.append({"section": "marker", "event": hand.get("river_marker")})
        for ev in hand.get("river_events", []):
            timeline.append({"section": "river_action", "event": ev})

        # Keep showdown/result tail in source order to preserve winner/uncalled chronology.
        tail_order = {"showdown": 0, "uncalled_bet_returned": 1, "winner": 2}
        tail_events: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for section, key in (
            ("showdown", "showdown_events"),
            ("winner", "winner_events"),
            ("uncalled_bet_returned", "uncalled_bet_returned_events"),
        ):
            for ev in hand.get(key, []):
                src = dict(ev.get("source") or {})
                idx = _safe_int(src.get("event_index"))
                tail_events.append((int(idx) if idx is not None else 10**9, tail_order[section], section, ev))
        tail_events.sort(key=lambda item: (item[0], item[1]))
        for _, _, section, ev in tail_events:
            timeline.append({"section": section, "event": ev})

        hand["hh_like_canonical_order"] = timeline

    def _finalize_stack_state(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        hand["stack_state"] = {
            "starting_stacks": dict(hand.get("starting_stacks") or {}),
            "current_stacks": dict(internal.get("stack_ledger") or {}),
            "updates_count": int(internal.get("stack_updates_count", 0) or 0),
            "uncertainty_count": int(internal.get("stack_uncertainty_count", 0) or 0),
            "ledger_actions": list(internal.get("stack_ledger_actions") or []),
        }

    def _finalize_confidence(self, hand: Dict[str, Any]) -> None:
        internal = hand["_internal"]
        hand["confidence_flags"]["has_unresolved_actor"] = bool(internal.get("unresolved_actor_count", 0) > 0)
        hand["confidence_flags"]["has_unresolved_amount"] = bool(internal.get("unresolved_amount_count", 0) > 0)
        hand["confidence_flags"]["has_inferred_events"] = bool(internal.get("inferred_event_count", 0) > 0)
        hand["confidence_flags"]["stack_uncertainty"] = bool(internal.get("stack_uncertainty_count", 0) > 0)
        if list(hand.get("structural_violations") or []):
            hand["confidence_flags"]["unresolved_hand_transition"] = True

    def _make_inferred_event(
        self,
        *,
        hand: Dict[str, Any],
        event_type: str,
        actor: str,
        seat_no: Optional[int],
        amount: Optional[int],
        street: str,
        reason: str,
    ) -> Dict[str, Any]:
        payload = self._build_event_payload(
            raw_event={},
            current_street=street,
            seat_map=hand["_internal"]["seat_map"],
            known_dynamic_players=hand["_internal"]["known_players"],
            allow_roster_new=False,
            inferred=True,
            inferred_reason=reason,
            override_event_type=event_type,
            override_actor=actor,
            override_seat=seat_no,
            override_amount=amount,
            override_street=street,
        )
        payload["parse_confidence"] = 0.55 if event_type in {"folds", "checks"} else 0.5
        return payload

    def _next_seat(self, seat_no: int, seat_cycle: List[int]) -> Optional[int]:
        if not seat_cycle:
            return None
        sorted_cycle = sorted(set(int(s) for s in seat_cycle))
        if seat_no not in sorted_cycle:
            return sorted_cycle[0]
        idx = sorted_cycle.index(int(seat_no))
        return sorted_cycle[(idx + 1) % len(sorted_cycle)]

    def _prev_seat(self, seat_no: int, seat_cycle: List[int]) -> Optional[int]:
        if not seat_cycle:
            return None
        sorted_cycle = sorted(set(int(s) for s in seat_cycle))
        if seat_no not in sorted_cycle:
            return sorted_cycle[-1]
        idx = sorted_cycle.index(int(seat_no))
        return sorted_cycle[(idx - 1) % len(sorted_cycle)]

    def _build_report(
        self,
        *,
        hands: List[Dict[str, Any]],
        hands_started_count: int,
        hands_closed_count: int,
        consumed_events_count: int,
        dropped_events: List[Dict[str, Any]],
        orphan_events: List[Dict[str, Any]],
        authoritative_counters: Optional[Counter[str]] = None,
        authoritative_trace: Optional[List[Dict[str, Any]]] = None,
        authoritative_epoch_hands: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        preflop_actions_count = 0
        flop_actions_count = 0
        turn_actions_count = 0
        river_actions_count = 0
        inferred_fold_count = 0
        inferred_forced_bets_count = 0
        confirmed_events_count = 0
        inferred_events_count = 0

        hands_with_hand_id_count = 0
        hands_with_unresolved_actor_count = 0
        hands_with_unresolved_amount_count = 0
        hands_with_inferred_events_count = 0
        hands_with_showdown_count = 0
        hands_with_winner_count = 0
        hands_with_starting_stacks_count = 0
        hands_with_stack_updates_count = 0
        hands_with_stack_uncertainty_count = 0
        unresolved_hand_transitions = 0
        hands_with_rules_validation_count = 0
        hands_with_rules_impossible_count = 0
        rules_impossible_total = 0
        rules_suspicious_total = 0
        rules_forensic_total = 0
        rules_impossible_total_primary = 0
        rules_suspicious_total_primary = 0
        rules_forensic_total_primary = 0
        hands_with_rules_validation_count_primary = 0
        hands_with_rules_impossible_count_primary = 0
        hands_with_structural_violations_count = 0
        structural_violations_total = 0
        structural_violations_total_primary = 0
        structural_violation_counter: Counter[str] = Counter()
        structural_violation_counter_primary: Counter[str] = Counter()
        hands_with_street_marker_replay_count = 0
        street_marker_replay_total = 0
        unknown_actor_resolved_by_exclusion_total = 0
        unknown_actor_unresolved_ambiguous_total = 0
        unknown_actor_unresolved_no_candidate_total = 0
        unknown_actor_unresolved_excludable_total = 0
        unknown_actor_structural_escalated_total = 0
        unknown_actor_severity_counter: Counter[str] = Counter()
        unknown_actor_reason_counter: Counter[str] = Counter()
        raw_hands_count = int(len(hands))
        primary_hands_count = 0
        excluded_edge_partial_hands_count = 0
        leading_partial_fragments_excluded_count = 0
        trailing_partial_fragments_excluded_count = 0

        problematic_hands: List[Dict[str, Any]] = []
        inferred_fold_examples: List[Dict[str, Any]] = []
        uncalled_examples: List[Dict[str, Any]] = []
        winner_examples: List[Dict[str, Any]] = []
        assembled_examples: List[Dict[str, Any]] = []
        rules_examples: List[Dict[str, Any]] = []

        preflop_inference_safe_count = 0
        preflop_inference_disabled_count = 0
        preflop_inference_disabled_reason_counter: Counter[str] = Counter()
        preflop_inference_scenario_counter: Counter[str] = Counter()

        for hand in hands:
            excluded_from_primary = bool(hand.get("excluded_from_primary_count"))
            leading_partial = bool(hand.get("range_edge_leading_partial"))
            trailing_partial = bool(hand.get("range_edge_trailing_partial"))
            if excluded_from_primary:
                excluded_edge_partial_hands_count += 1
            else:
                primary_hands_count += 1
            if leading_partial:
                leading_partial_fragments_excluded_count += 1
            if trailing_partial:
                trailing_partial_fragments_excluded_count += 1

            hand_id = str(hand.get("hand_id") or "")
            if hand_id and not hand_id.startswith("unknown_"):
                hands_with_hand_id_count += 1

            unresolved_actor = bool((hand.get("confidence_flags") or {}).get("has_unresolved_actor"))
            unresolved_amount = bool((hand.get("confidence_flags") or {}).get("has_unresolved_amount"))
            inferred_any = bool((hand.get("confidence_flags") or {}).get("has_inferred_events"))
            stack_uncertain = bool((hand.get("confidence_flags") or {}).get("stack_uncertainty"))
            unresolved_transition = bool((hand.get("confidence_flags") or {}).get("unresolved_hand_transition"))

            if unresolved_actor:
                hands_with_unresolved_actor_count += 1
            if unresolved_amount:
                hands_with_unresolved_amount_count += 1
            if inferred_any:
                hands_with_inferred_events_count += 1
            if stack_uncertain:
                hands_with_stack_uncertainty_count += 1
            if unresolved_transition:
                unresolved_hand_transitions += 1

            deduced_by_exclusion = [row for row in list(hand.get("deduced_by_exclusion_events") or []) if isinstance(row, dict)]
            unknown_actor_resolved_by_exclusion_total += int(len(deduced_by_exclusion))

            unresolved_items = [row for row in list(hand.get("unresolved_items") or []) if isinstance(row, dict)]
            unknown_actor_unresolved_ambiguous_total += int(
                sum(1 for row in unresolved_items if str(row.get("kind") or "") == "unresolved_actor_ambiguous")
            )
            unknown_actor_unresolved_no_candidate_total += int(
                sum(1 for row in unresolved_items if str(row.get("kind") or "") == "unresolved_actor_no_candidate")
            )
            unknown_actor_unresolved_excludable_total += int(
                sum(
                    1
                    for row in unresolved_items
                    if str(row.get("kind") or "") == "unresolved_actor"
                    and len(list(row.get("exclusion_candidates") or [])) == 1
                )
            )
            unknown_diag = dict(hand.get("unknown_actor_diagnostics") or {})
            unknown_severity = str(unknown_diag.get("severity") or "").strip().lower()
            if unknown_severity and int(_safe_int(unknown_diag.get("signals_total")) or 0) > 0:
                unknown_actor_severity_counter[unknown_severity] += 1
            unknown_actor_structural_escalated_total += int(
                _safe_int(unknown_diag.get("structural_escalated_count")) or 0
            )
            for code, count in dict(unknown_diag.get("reason_code_counts") or {}).items():
                code_text = str(code or "").strip()
                if not code_text:
                    continue
                unknown_actor_reason_counter[code_text] += int(_safe_int(count) or 0)

            structural_rows = [row for row in list(hand.get("structural_violations") or []) if isinstance(row, dict)]
            if structural_rows:
                hands_with_structural_violations_count += 1
            for row in structural_rows:
                code = str(row.get("code") or "").strip()
                if not code:
                    continue
                structural_violations_total += 1
                structural_violation_counter[code] += 1
                if not excluded_from_primary:
                    structural_violations_total_primary += 1
                    structural_violation_counter_primary[code] += 1

            if hand.get("showdown_events"):
                hands_with_showdown_count += 1
            if hand.get("winner_events"):
                hands_with_winner_count += 1

            if hand.get("starting_stacks"):
                hands_with_starting_stacks_count += 1
            if int((hand.get("stack_state") or {}).get("updates_count", 0) or 0) > 0:
                hands_with_stack_updates_count += 1

            marker_replays = list(hand.get("street_marker_replays") or [])
            if marker_replays:
                hands_with_street_marker_replay_count += 1
                street_marker_replay_total += int(len(marker_replays))

            rules_validation = dict(hand.get("rules_validation") or {})
            if rules_validation:
                hands_with_rules_validation_count += 1
                transitions = dict(rules_validation.get("transitions") or {})
                impossible_observed = list(transitions.get("impossible_observed") or [])
                suspicious_observed = list(transitions.get("suspicious_observed") or [])
                forensic_flags = list(rules_validation.get("forensic_flags") or [])
                rules_impossible_total += int(len(impossible_observed))
                rules_suspicious_total += int(len(suspicious_observed))
                rules_forensic_total += int(len(forensic_flags))
                if impossible_observed:
                    hands_with_rules_impossible_count += 1
                if not excluded_from_primary:
                    hands_with_rules_validation_count_primary += 1
                    rules_impossible_total_primary += int(len(impossible_observed))
                    rules_suspicious_total_primary += int(len(suspicious_observed))
                    rules_forensic_total_primary += int(len(forensic_flags))
                    if impossible_observed:
                        hands_with_rules_impossible_count_primary += 1
                if len(rules_examples) < 10:
                    rules_examples.append(
                        {
                            "hand_id": hand.get("hand_id"),
                            "confidence_score": (rules_validation.get("confidence") or {}).get("score"),
                            "impossible_count": len(impossible_observed),
                            "suspicious_count": len(suspicious_observed),
                            "forensic_flags_count": len(forensic_flags),
                        }
                    )

            preflop_actions_count += len(hand.get("preflop_events") or [])
            flop_actions_count += len(hand.get("flop_events") or [])
            turn_actions_count += len(hand.get("turn_events") or [])
            river_actions_count += len(hand.get("river_events") or [])

            for collection in (
                hand.get("forced_bets") or [],
                hand.get("preflop_events") or [],
                hand.get("flop_events") or [],
                hand.get("turn_events") or [],
                hand.get("river_events") or [],
                hand.get("showdown_events") or [],
                hand.get("winner_events") or [],
                hand.get("uncalled_bet_returned_events") or [],
            ):
                for ev in collection:
                    if ev.get("inferred"):
                        inferred_events_count += 1
                    else:
                        confirmed_events_count += 1

            for ev in hand.get("preflop_events") or []:
                if ev.get("inferred") and str(ev.get("event_type") or "") == "folds":
                    inferred_fold_count += 1
                    if len(inferred_fold_examples) < 10:
                        inferred_fold_examples.append(
                            {
                                "hand_id": hand.get("hand_id"),
                                "actor": ev.get("actor"),
                                "actor_seat": ev.get("actor_seat"),
                                "reason": ev.get("inferred_reason"),
                            }
                        )
            for ev in hand.get("forced_bets") or []:
                if ev.get("inferred"):
                    inferred_forced_bets_count += 1
            for ev in hand.get("uncalled_bet_returned_events") or []:
                if len(uncalled_examples) < 10:
                    uncalled_examples.append(
                        {
                            "hand_id": hand.get("hand_id"),
                            "actor": ev.get("actor") or ev.get("actor_raw"),
                            "amount": ev.get("amount"),
                            "inferred": bool(ev.get("inferred")),
                        }
                    )
            for ev in hand.get("winner_events") or []:
                if len(winner_examples) < 10:
                    winner_examples.append(
                        {
                            "hand_id": hand.get("hand_id"),
                            "actor": ev.get("actor") or ev.get("actor_raw"),
                            "amount": ev.get("amount"),
                            "pot_type": ev.get("pot_type"),
                        }
                    )

            preflop_inference = dict(hand.get("preflop_inference") or {})
            if bool(preflop_inference.get("enabled")):
                preflop_inference_safe_count += 1
            else:
                preflop_inference_disabled_count += 1
                for reason in preflop_inference.get("disabled_reasons") or []:
                    preflop_inference_disabled_reason_counter[str(reason)] += 1
            scenario_flags = dict(preflop_inference.get("scenario_flags") or {})
            for key, flag in scenario_flags.items():
                if bool(flag):
                    preflop_inference_scenario_counter[str(key)] += 1

            if len(assembled_examples) < 10:
                assembled_examples.append(
                    {
                        "hand_id": hand.get("hand_id"),
                        "blinds": hand.get("blinds"),
                        "ante": hand.get("ante"),
                        "preflop_events_count": len(hand.get("preflop_events") or []),
                        "flop_events_count": len(hand.get("flop_events") or []),
                        "turn_events_count": len(hand.get("turn_events") or []),
                        "river_events_count": len(hand.get("river_events") or []),
                        "showdown_events_count": len(hand.get("showdown_events") or []),
                        "winner_events_count": len(hand.get("winner_events") or []),
                        "inferred_events": bool((hand.get("confidence_flags") or {}).get("has_inferred_events")),
                    }
                )

            if unresolved_actor or unresolved_amount or stack_uncertain or unresolved_transition:
                if len(problematic_hands) < 10:
                    problematic_hands.append(
                        {
                            "hand_id": hand.get("hand_id"),
                            "unresolved_actor": unresolved_actor,
                            "unresolved_amount": unresolved_amount,
                            "stack_uncertainty": stack_uncertain,
                            "unresolved_hand_transition": unresolved_transition,
                            "unresolved_items_sample": (hand.get("unresolved_items") or [])[:5],
                        }
                    )

        confirmed_vs_inferred_ratio = round(
            float(confirmed_events_count / max(1, inferred_events_count)),
            3,
        )
        orphan_street_marker_without_active_hand_count = int(
            sum(
                1
                for ev in orphan_events
                if _event_type(ev) in STREET_MARKER_EVENT_TO_STREET
                or str((ev or {}).get("orphan_reason") or "") == "orphan_street_marker_without_active_hand"
            )
        )
        orphan_tail_event_without_active_hand_count = int(
            sum(
                1
                for ev in orphan_events
                if str((ev or {}).get("orphan_reason") or "") == "orphan_tail_event_without_active_hand"
            )
        )
        implicit_open_blocked_noise_count = int(
            sum(
                1
                for ev in orphan_events
                if str((ev or {}).get("orphan_reason") or "") == "implicit_open_blocked_by_noise_or_system_line_class"
            )
        )
        hands_with_transition_validation_issues_count = int(
            sum(1 for hand in hands if list((hand.get("transition_validation") or {}).get("issues") or []))
        )

        return {
            "epoch_authoritative_assembly": {
                **{
                    key: int((authoritative_counters or {}).get(key, 0))
                    for key in (
                        "epoch_authoritative_events",
                        "implicit_new_hand_attempts",
                        "implicit_new_hand_suppressed_same_epoch",
                        "canonical_hands_created_from_epoch_transition",
                        "legacy_implicit_hands_created",
                        "forced_bet_replays_inside_epoch",
                    )
                },
                "epoch_to_hand": dict(authoritative_epoch_hands or {}),
                "invariant_one_epoch_max_one_hand": (
                    len(set((authoritative_epoch_hands or {}).keys()))
                    == len(authoritative_epoch_hands or {})
                ),
                "trace": list(authoritative_trace or [])[:200],
            },
            "hand_assembly": {
                "hands_started_count": int(hands_started_count),
                "hands_closed_count": int(hands_closed_count),
                "raw_hands_count": int(raw_hands_count),
                "primary_hands_count": int(primary_hands_count),
                "full_hands_inside_range_count": int(primary_hands_count),
                "excluded_edge_partial_hands_count": int(excluded_edge_partial_hands_count),
                "leading_partial_fragments_excluded_count": int(leading_partial_fragments_excluded_count),
                "trailing_partial_fragments_excluded_count": int(trailing_partial_fragments_excluded_count),
                "hands_with_hand_id_count": int(hands_with_hand_id_count),
                "hands_with_unresolved_actor_count": int(hands_with_unresolved_actor_count),
                "hands_with_unresolved_amount_count": int(hands_with_unresolved_amount_count),
                "hands_with_inferred_events_count": int(hands_with_inferred_events_count),
                "hands_with_showdown_count": int(hands_with_showdown_count),
                "hands_with_winner_count": int(hands_with_winner_count),
            },
            "action_assembly": {
                "preflop_actions_count": int(preflop_actions_count),
                "flop_actions_count": int(flop_actions_count),
                "turn_actions_count": int(turn_actions_count),
                "river_actions_count": int(river_actions_count),
                "inferred_fold_count": int(inferred_fold_count),
                "inferred_forced_bets_count": int(inferred_forced_bets_count),
                "confirmed_vs_inferred_ratio": float(confirmed_vs_inferred_ratio),
                "confirmed_events_count": int(confirmed_events_count),
                "inferred_events_count": int(inferred_events_count),
            },
            "stack_inside_hand": {
                "hands_with_starting_stacks_count": int(hands_with_starting_stacks_count),
                "hands_with_stack_updates_count": int(hands_with_stack_updates_count),
                "hands_with_stack_uncertainty_count": int(hands_with_stack_uncertainty_count),
            },
            "chat_to_hand_coverage": {
                "matched_chat_events_consumed": int(consumed_events_count),
                "dropped_chat_events": int(len(dropped_events)),
                "orphan_events_not_attached_to_hand": int(len(orphan_events)),
                "orphan_street_marker_without_active_hand_count": int(orphan_street_marker_without_active_hand_count),
                "orphan_tail_event_without_active_hand_count": int(orphan_tail_event_without_active_hand_count),
                "implicit_open_blocked_noise_count": int(implicit_open_blocked_noise_count),
                "unresolved_hand_transitions": int(unresolved_hand_transitions),
            },
            "examples": {
                "assembled_hands": assembled_examples[:10],
                "problematic_hands": problematic_hands[:10],
                "inferred_fold_examples": inferred_fold_examples[:10],
                "uncalled_bet_returned_examples": uncalled_examples[:10],
                "winner_result_examples": winner_examples[:10],
            },
            "preflop_inference_validation": {
                "safe_enabled_hands": int(preflop_inference_safe_count),
                "disabled_hands": int(preflop_inference_disabled_count),
                "disabled_reason_counts": dict(preflop_inference_disabled_reason_counter),
                "scenario_counts": dict(preflop_inference_scenario_counter),
            },
            "structural_validation": {
                "hands_with_structural_violations_count": int(hands_with_structural_violations_count),
                "structural_violations_total": int(structural_violations_total),
                "structural_violations_total_primary": int(structural_violations_total_primary),
                "structural_violations_by_code": {k: int(v) for k, v in sorted(structural_violation_counter.items())},
                "structural_violations_by_code_primary": {
                    k: int(v) for k, v in sorted(structural_violation_counter_primary.items())
                },
            },
            "unknown_actor_resolution": {
                "resolved_by_exclusion_total": int(unknown_actor_resolved_by_exclusion_total),
                "unresolved_ambiguous_total": int(unknown_actor_unresolved_ambiguous_total),
                "unresolved_no_candidate_total": int(unknown_actor_unresolved_no_candidate_total),
                "unresolved_excludable_total": int(unknown_actor_unresolved_excludable_total),
                "unknown_actor_structural_escalated_total": int(unknown_actor_structural_escalated_total),
                "unknown_actor_severity_counts": {k: int(v) for k, v in sorted(unknown_actor_severity_counter.items())},
                "unknown_actor_reason_code_counts": {k: int(v) for k, v in sorted(unknown_actor_reason_counter.items())},
            },
            "rules_state_validation": {
                "hands_with_rules_validation_count": int(hands_with_rules_validation_count),
                "hands_with_impossible_transitions_count": int(hands_with_rules_impossible_count),
                "impossible_transitions_total": int(rules_impossible_total),
                "suspicious_transitions_total": int(rules_suspicious_total),
                "forensic_flags_total": int(rules_forensic_total),
                "hands_with_rules_validation_count_primary": int(hands_with_rules_validation_count_primary),
                "hands_with_impossible_transitions_count_primary": int(hands_with_rules_impossible_count_primary),
                "impossible_transitions_total_primary": int(rules_impossible_total_primary),
                "suspicious_transitions_total_primary": int(rules_suspicious_total_primary),
                "forensic_flags_total_primary": int(rules_forensic_total_primary),
                "hands_with_street_marker_replay_count": int(hands_with_street_marker_replay_count),
                "street_marker_replay_total": int(street_marker_replay_total),
                "hands_with_transition_validation_issues_count": int(hands_with_transition_validation_issues_count),
                "examples": rules_examples[:10],
            },
        }

